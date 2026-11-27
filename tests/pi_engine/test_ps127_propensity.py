import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.contracts import ResultsDocument
from easyicu.pi_engine.receipts import dispatch_recorded, read_analysis
from easyicu.pi_engine.registry import catalog
from easyicu.pi_engine.tools_results import _recorded_methods
from easyicu.research_agent.methods.propensity_weighting import (
    estimate_propensity_scores,
)


@pytest.fixture
def synthetic(tmp_path):
    rng = np.random.default_rng(19)
    x = rng.normal(size=240)
    arm = rng.binomial(1, 1 / (1 + np.exp(-0.9 * x)))
    frame = pd.DataFrame(dict(arm=arm, x=x, y=arm + x + rng.normal(size=len(x))))
    frame["binary"] = arm
    frame.loc[frame.index[arm == 1][:3], "binary"] = 0
    (tmp_path / "tables").mkdir()
    frame.to_parquet(tmp_path / "tables/synthetic.parquet", index=False)
    ctx = ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {"database": "synthetic"},
        EngineConfig(engine="pi"),
        tmp_path / "guard.log",
    )
    return ctx, frame


@pytest.fixture
def document():
    return ResultsDocument(
        question="Synthetic propensity analysis",
        database="synthetic",
        cohort_flow=[],
        definitions=[],
        estimates=[],
    )


def _dispatch(ctx, kind, covariates=("x",), **options):
    model = dict(
        treatment="arm",
        outcome="y",
        covariates=list(covariates),
        effect="mean_difference",
        **options,
    )
    return dispatch_recorded(
        f"pe_methods_{kind}",
        {"table_path": "tables/synthetic.parquet", "model": model},
        ctx,
    )


def _run(ctx, kind, covariates=("x",), **options):
    result = _dispatch(ctx, kind, covariates, **options)
    assert result["status"] == "ok" and result["guard"] in {"passed", "redacted"}
    return result["data"]


def test_iptw_kish_and_balance(synthetic, document):
    ctx, frame = synthetic
    data = _run(ctx, "iptw", truncate_quantiles=[0.1, 0.9])
    score = np.asarray(
        estimate_propensity_scores(frame.arm, frame[["x"]]).propensity_scores
    )
    prevalence = frame.arm.mean()
    weights = np.where(frame.arm, prevalence / score, (1 - prevalence) / (1 - score))
    weights = weights.clip(*np.quantile(weights, [0.1, 0.9]))
    weighting = data["weighting"]
    for key, subset in (
        ("ess", weights),
        ("ess_treated", weights[frame.arm == 1]),
        ("ess_control", weights[frame.arm == 0]),
    ):
        ess = subset.sum() ** 2 / (subset @ subset)
        assert weighting[key] == 10 * ((round(ess) + 5) // 10)
    balance = data["balance_summary"]
    assert 0 <= balance["max_abs_smd_after"] < balance["max_abs_smd_before"]
    receipt = read_analysis(ctx)["analyses"][-1]
    assert receipt["weighting"] == weighting
    assert receipt["balance_summary"] == balance
    methods = _recorded_methods(document, ctx, {"analysis_status": "completed"})
    assert "Kish (1992)" in methods
    assert "max abs smd after" in methods


def test_psm_auto_caliper_and_disclosure(synthetic, document):
    ctx, frame = synthetic
    data = _run(ctx, "psm", caliper="auto")
    matching = data["matching"]
    ps = np.asarray(
        estimate_propensity_scores(frame.arm, frame[["x"]]).propensity_scores
    )
    assert matching["caliper"] == pytest.approx(
        0.2 * np.std(np.log(ps / (1 - ps)), ddof=1)
    )
    receipt = read_analysis(ctx)["analyses"][-1]
    assert receipt["matching"] == matching
    assert receipt["balance_summary"] == data["balance_summary"]
    methods = _recorded_methods(document, ctx, {"analysis_status": "completed"})
    assert "Austin (2011)" in methods
    requested = _run(ctx, "psm", caliper=0.5)["matching"]
    assert requested["caliper"] == 0.5 and requested["caliper_scale"] == "probability"
    tool = next(row for row in catalog(ctx.config) if row["name"] == "pe_methods_psm")
    assert "caliper auto: 0.2*SD(logit PS)" in tool["description"]
    assert _dispatch(ctx, "psm", caliper=True)["status"] == "error"


def test_balance_keeps_small_cells_suppressed(synthetic):
    ctx, _ = synthetic
    assert _run(ctx, "iptw", ("x", "binary"))["balance_summary"] == dict(
        max_abs_smd_before=None, max_abs_smd_after=None
    )


def test_constant_scores_fail_closed_and_ess_is_coarsened(synthetic):
    ctx, frame = synthetic
    frame.iloc[:120].assign(arm=np.repeat([0, 1], [53, 67]), x=1).to_parquet(
        ctx.workspace / "tables/synthetic.parquet", index=False
    )
    assert _dispatch(ctx, "psm", caliper="auto")["status"] == "error"
    weights = _run(ctx, "iptw")["weighting"]
    assert (weights["ess_control"], weights["ess_treated"]) == (50, 70)


@pytest.mark.parametrize("options", [{"caliper": None}, {"random_state": 7}])
def test_psm_requested_controls(synthetic, options):
    ctx, _ = synthetic
    default = _run(ctx, "psm")
    requested = _run(ctx, "psm", **options)
    if "caliper" in options:
        assert requested["matching"]["caliper"] is None
        assert requested["estimates"][0]["n"] > default["estimates"][0]["n"]
    else:
        assert requested["matching"]["seed"] == 7
        assert _dispatch(ctx, "psm", random_state=-1)["status"] == "error"


@pytest.mark.parametrize(
    "field,value,invalid",
    [("stabilized", False, 1), ("C", 0.05, 0), ("eps", 0.45, 0.5)],
)
def test_iptw_requested_controls(synthetic, field, value, invalid):
    ctx, frame = synthetic
    options = {field: value}
    result = _run(ctx, "iptw", truncate_quantiles=None, **options)
    stabilized = options.get("stabilized", True)
    ps = estimate_propensity_scores(frame.arm, frame[["x"]], C=options.get("C", 1.0))
    eps = options.get("eps", 1e-6)
    scores = np.clip(ps.propensity_scores, eps, 1 - eps)
    weights = np.where(frame.arm, 1 / scores, 1 / (1 - scores))
    treated = frame.arm == 1
    expected = np.average(frame.y[treated], weights=weights[treated]) - np.average(
        frame.y[~treated], weights=weights[~treated]
    )
    diagnostics = result["weighting"]
    assert diagnostics["stabilized"] is stabilized
    assert diagnostics["truncate_low"] is diagnostics["truncate_high"] is None
    assert result["estimates"][0]["estimate"] == pytest.approx(expected)
    if not stabilized:
        assert result["estimates"][0]["method"] == "unstabilized_iptw_sandwich"
    assert _dispatch(ctx, "iptw", **{field: invalid})["status"] == "error"


def test_propensity_seed_egress_and_bounds(synthetic):
    ctx, _ = synthetic
    result = _run(ctx, "psm", random_state=99_999)
    assert result["matching"]["seed"] == 99_999
    repeat = _run(ctx, "psm", random_state=99_999)["estimates"][0]
    assert result["estimates"][0]["estimate"] == repeat["estimate"]
    for kind in ("psm", "iptw"):
        for seed in (100_000, 10**9, 2**31 - 1, 2**32 - 1, True, 7.0, None):
            assert (
                _dispatch(ctx, kind, random_state=seed)["error_code"]
                == "pe_invalid_arguments"
            )


def test_iptw_stabilization_changes_imbalanced_ess(synthetic):
    ctx, _ = synthetic
    rng = np.random.default_rng(19)
    x = rng.normal(size=300)
    arm = rng.binomial(1, 1 / (1 + np.exp(1.3 - 0.9 * x)))
    pd.DataFrame(dict(arm=arm, x=x, y=arm + x + rng.normal(size=len(x)))).to_parquet(
        ctx.workspace / "tables/synthetic.parquet", index=False
    )
    stable = _run(ctx, "iptw", truncate_quantiles=None)["weighting"]
    raw = _run(ctx, "iptw", truncate_quantiles=None, stabilized=False)["weighting"]
    assert stable["ess"] > raw["ess"]
