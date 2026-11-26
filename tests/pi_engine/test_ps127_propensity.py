import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded, read_analysis
from easyicu.pi_engine.tools_results import _recorded_methods
from easyicu.research_agent.methods.propensity_weighting import estimate_propensity_scores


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
    ctx = ToolContext("synthetic", "synthetic", tmp_path, {"database": "synthetic"}, EngineConfig(engine="pi"), tmp_path / "guard.log")
    return ctx, frame


def _run(ctx, kind, covariates=("x",), **options):
    model = dict(treatment="arm", outcome="y", covariates=list(covariates), effect="mean_difference", **options)
    result = dispatch_recorded(f"pe_methods_{kind}", {"table_path": "tables/synthetic.parquet", "model": model}, ctx)
    assert result["status"] == "ok" and result["guard"] in {"passed", "redacted"}
    return result["data"]


def test_iptw_kish_and_balance(synthetic):
    ctx, frame = synthetic
    data = _run(ctx, "iptw", truncate_quantiles=[0.1, 0.9])
    score = np.asarray(estimate_propensity_scores(frame.arm, frame[["x"]]).propensity_scores)
    prevalence = frame.arm.mean()
    weights = np.where(frame.arm, prevalence / score, (1 - prevalence) / (1 - score))
    weights = weights.clip(*np.quantile(weights, [0.1, 0.9]))
    weighting = data["weighting"]
    for key, subset in (("ess", weights), ("ess_treated", weights[frame.arm == 1]), ("ess_control", weights[frame.arm == 0])):
        assert weighting[key] == pytest.approx(subset.sum() ** 2 / (subset @ subset))
    balance = data["balance_summary"]
    assert 0 <= balance["max_abs_smd_after"] < balance["max_abs_smd_before"]
    assert read_analysis(ctx)["analyses"][-1]["weighting"] == weighting
    assert "Kish (1992)" in _recorded_methods(None, ctx, {"analysis_status": "completed"})
    assert "max abs smd after" in _recorded_methods(None, ctx, {"analysis_status": "completed"})


def test_psm_auto_caliper_and_disclosure(synthetic):
    ctx, frame = synthetic
    matching = _run(ctx, "psm", caliper="auto")["matching"]
    ps = np.asarray(estimate_propensity_scores(frame.arm, frame[["x"]]).propensity_scores)
    assert matching["caliper"] == pytest.approx(0.2 * np.std(np.log(ps / (1 - ps)), ddof=1))
    assert read_analysis(ctx)["analyses"][-1]["matching"] == matching
    assert "Austin (2011)" in _recorded_methods(None, ctx, {"analysis_status": "completed"})
    assert _run(ctx, "psm", caliper=0.5)["matching"]["caliper"] == 0.5


def test_balance_keeps_small_cells_suppressed(synthetic):
    ctx, _ = synthetic
    assert _run(ctx, "iptw", ("x", "binary"))["balance_summary"] == dict(max_abs_smd_before=None, max_abs_smd_after=None)
