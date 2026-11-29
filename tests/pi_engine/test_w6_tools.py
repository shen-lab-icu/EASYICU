"""Synthetic owner parity and guarded registry coverage for the W6 tools."""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine import guard, registry
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import _dispatch as raw_dispatch
from easyicu.pi_engine.registry import all_tools, dispatch
from easyicu.research_agent.contracts.prediction_validation import BootstrapSpec, PredictionValidationSpec
from easyicu.research_agent.execution.runners.prediction_model_executor import _bootstrap_pipeline_validation
from easyicu.research_agent.methods import (
    competing_risks, decision_curve, delong_auc, doubly_robust, gformula, prediction_validation, rmst,
)
from easyicu.research_agent.methods.gray_test import gray_test
from easyicu.research_agent.methods.multiple_testing import build_multiple_testing_report


@pytest.fixture
def case(tmp_path):
    rng = np.random.default_rng(617)
    size = 360
    arm = np.arange(size) % 2
    score = rng.normal(0.35 * arm, 1)
    other = rng.normal(size=size)
    flag = rng.binomial(1, 1 / (1 + np.exp(-score - 0.4 * arm)))
    frame = pd.DataFrame({
        "arm": arm, "score": score, "other": other, "flag": flag,
        "time": rng.uniform(1, 35, size=size),
        "cause": rng.choice([0, 1, 2], p=[0.4, 0.35, 0.25], size=size),
        "prob": 1 / (1 + np.exp(-0.7 * score - 0.25 * other)),
        "unit_key": np.arange(size), "subject_key": np.arange(size),
        "split": np.where(np.arange(size) < 120, "develop", "evaluate"),
    })
    (tmp_path / "tables").mkdir()
    frame.to_parquet(tmp_path / "tables/synthetic.parquet", index=False)
    ctx = ToolContext("synthetic", "run", tmp_path, {}, EngineConfig(engine="pi"), tmp_path / "guard.jsonl")
    return ctx, frame


def table(model):
    return {"table_path": "tables/synthetic.parquet", "model": model}


BALANCED = {"group_by": "arm", "group_levels": [0, 1], "duration": "time"}
PREDICTION = {
    "unit_id_column": "unit_key", "subject_id_column": "subject_key", "split_column": "split",
    "outcome_column": "flag", "probability_column": "prob", "evaluation_split": "evaluate",
    "analysis_unit": "subject", "thresholds": [0.45], "calibration_bins": 3,
}
TREATMENT = {"covariates": ["score", "other"], "treatment": "arm", "outcome": "flag"}
PVALUES = [
    {"p_value": 0.01, "family": "first", "role": "hypothesis"},
    {"p_value": 0.04, "family": "first", "role": "hypothesis"},
    {"p_value": 0.02, "family": "second", "role": "hypothesis"},
    {"p_value": 0.001, "family": "first", "role": "diagnostic"},
]
ARGS = {
    "competing_risks": table({
        **BALANCED, "event": "cause", "event_of_interest": 2,
        "evaluation_times": [18, 24], "difference_time": 24, "bootstrap_replicates": 12,
        "covariates": ["score", "other"],
    }),
    "rmst": table({**BALANCED, "event": "flag", "tau": 18}),
    "multiple_testing": {"tests": PVALUES},
    "delong_auc": table({"outcome": "flag", "score": "score", "paired_score": "other", "alpha": 0.1}),
    "decision_curve": table({"outcome": "flag", "probability": "prob", "thresholds": [0.45]}),
    "prediction_validation": table({
        "validation": PREDICTION, "optimism": {"covariates": ["score", "other"], "replicates": 20, "seed": 7, "development_split": "develop"},
    }),
    "doubly_robust": table(TREATMENT),
    "gformula": table({
        **TREATMENT, "bootstrap_replicates": 20,
        "require_exchangeability": True, "require_correct_specification": True,
    }),
}


ARGS.update({
    "target_trial": table({
        "inclusions": ["keep"], "time_zero": "origin", "event_time": "time",
        "treatment": "arm", "known_at_zero": "known", "regime": {
            "recommended": "rule", "outcome": "flag", "covariates": ["score", "other"], "ci_level": 0.9,
        },
    }),
    "external_validation": table({}),
    "missing_data": table({
        "outcome": "flag", "covariates": ["score", "other"],
        "imputation": {"strategy": "multiple_imputation", "m": 3, "iterations": 3, "seed": 8,
                       "variables": [{"name": "score", "method": "pmm"}]},
        "tipping_predictor": "score",
    }),
    "ipw_missing": table({
        "outcome": "flag", "exposure": "score", "estimator": "logistic",
        "model_terms": [
            {"name": "score", "role": "exposure", "coding": "continuous", "transform": "identity"},
            {"name": "other", "role": "covariate", "coding": "continuous", "transform": "identity"},
        ],
        "dependence": {"group_source": "subject_key", "group_derivation": "identity"},
        "truncate_quantiles": [0.15, 0.85],
    }),
    "time_varying_panel": table({
        "followup_path": "tables/followup.parquet", "exposure_concept": "marker",
        "stay": "stay_id", "time": "charttime", "concept": "concept", "value": "value_num",
        "state": "evidence_state", "followup_stay": "stay_id", "death": "hospital_death",
        "death_time": "death_time_hours", "followup_time": "hospital_followup_time_hours",
    }),
    "time_varying_cox": table({
        "stay": "unit_key", "cluster": "subject_key", "start": "start", "stop": "stop", "event": "event",
        "covariates": ["score", "other"],
    }),
    "fairness": table({"predictor": "score", "outcome": "flag", "subgroups": [
        {"column": "arm", "levels": [0, 1]},
    ], "multiplicity_family": "subgroups"}),
    "ordered_trends": table({
        "group_by": "arm", "group_levels": [0, 1], "binary_outcome": "flag", "continuous_outcome": "score",
        "alpha": 0.1, "alternative": "greater",
    }),
})


def _dispatch(case, tool):
    ctx, _ = case
    result = dispatch(f"pe_methods_{tool}", ARGS[tool], ctx)
    assert result["status"] == "ok", result.get("error_code")
    assert result["guard"] == "passed"
    (path,) = result["files"]
    persisted = {key: value for key, value in result["data"].items() if key != "advisories"}
    assert json.loads((ctx.workspace / path).read_text()) == persisted
    return result["data"]


@pytest.fixture
def cif_case(case):
    ctx, frame = case
    within_cell = frame.groupby(["arm", "cause"]).cumcount()
    frame["time"] = 9.5 + 10 * (within_cell % 3) + np.arange(len(frame)) / 1000
    frame.to_parquet(ctx.workspace / "tables/synthetic.parquet", index=False)
    return case


def test_competing_risks(cif_case, monkeypatch):
    case = cif_case
    guarded, calls = registry._guard_result, []

    def observe(*args, **kwargs):
        calls.append(kwargs.get("cif_grid"))
        return guarded(*args, **kwargs)

    monkeypatch.setattr(registry, "_guard_result", observe)
    got = _dispatch(case, "competing_risks")
    assert calls == [got["cif"]]
    _, f = case
    expected = competing_risks.estimate_cif(f.time[f.arm == 0], f.cause[f.arm == 0], 2, [18, 24])
    assert got["cif"]["group_1"]["time_2"]["estimate"] == pytest.approx(expected.cif[1])
    assert got["cif"]["group_1"]["time_2"]["estimate"] == round(expected.cif[1], 8)
    assert got["cif"]["group_1"]["time_2"]["time"] == 24
    difference = competing_risks.cif_difference(f.time, f.cause, f.arm, 2, 24, n_bootstrap=12)
    assert got["difference"]["estimate"] == pytest.approx(difference.diff)
    assert got["gray"]["p_value"] == pytest.approx(gray_test(f.time, f.cause, f.arm, event_of_interest=2).p_value)
    expected_fit = competing_risks.fit_fine_gray(
        f.assign(cause=f.cause.map({0: 0, 1: 2, 2: 1})), duration_col="time",
        event_col="cause", covariates=["score", "other"],
    )
    assert got["fine_gray"]["term_1"]["estimate"] == pytest.approx(expected_fit.estimates.hazard_ratio.iloc[0])


@pytest.mark.parametrize(
    "times, observed, published",
    [
        ([18, 18.001], False, ()),
        ([18, 23], False, ()),
        ([18, 30], True, ("time_1", "time_2")),
        ([18, 24, 30], False, ("time_1", "time_3")),
        ([18, 30, 36], False, ("time_1", "time_2")),
    ],
    ids=["epsilon", "spacing", "tied-events", "small-interval", "small-risk-set"],
)
def test_competing_risks_grid(case, times, observed, published):
    ctx, _ = case
    first, third = (18.0, 30.0) if observed else (15.5, 26.5)
    durations = np.repeat([first, 20.5, third, 33.5], [30, 19, 10, 30])
    causes = np.repeat(
        [0, 1, 2, 1, 2, 1, 2, 0, 1, 2], [10, 10, 10, 9, 10, 1, 9, 10, 10, 10]
    )
    frame = pd.DataFrame({"time": durations, "cause": causes})
    frame = pd.concat([frame.assign(arm=0), frame.assign(arm=1)])
    frame.to_parquet(ctx.workspace / "tables/synthetic.parquet", index=False)
    model = dict(BALANCED, event="cause", evaluation_times=times)
    model.update(difference_time=times[-1], bootstrap_replicates=10)
    result = dispatch("pe_methods_competing_risks", table(model), ctx)
    if not published:
        assert result["status"] == "error"
        assert result["error_code"] == "pe_invalid_arguments"
        assert "integer lattice" in result["data"]["invalid_fields"][0]
        assert not result["files"] and not list(
            (ctx.workspace / "results").glob("competing_risks_*.json")
        )
        return
    assert result["status"] == "ok", result.get("error_code")
    data = result["data"]
    assert all(tuple(grid) == published for grid in data["cif"].values())
    assert ("difference" in data) == (f"time_{len(times)}" in published)
    (path,) = result["files"]
    assert json.loads((ctx.workspace / path).read_text())["cif"] == data["cif"]


@pytest.mark.parametrize("times", [None, [], [""], [True], [18, 18], [24, 18]])
def test_competing_risks_invalid_declared_grid(case, times):
    ctx, _ = case
    model = ARGS["competing_risks"]["model"] | {"evaluation_times": times}
    result = dispatch("pe_methods_competing_risks", table(model), ctx)
    assert (result["error_code"], result["files"]) == ("pe_invalid_arguments", [])
    assert not list((ctx.workspace / "results").glob("competing_risks_*.json"))


@pytest.mark.parametrize(
    "coordinate",
    ("2000-01-01", 2**30, 10**5, None),
    ids=("date", "epoch", "stay-like", "observed"),
)
def test_competing_risks_blocks_unsafe_grid(case, monkeypatch, coordinate):
    ctx, frame = case
    if coordinate is None:
        coordinate = frame.loc[frame["cause"].ne(0), "time"].iat[0]
    monkeypatch.setattr(
        competing_risks,
        "estimate_cif",
        lambda *args, **kwargs: SimpleNamespace(times=(coordinate,), cif=(0.5,)),
    )
    result = dispatch("pe_methods_competing_risks", ARGS["competing_risks"], ctx)
    assert result["error_code"] == "privacy_blocked"
    assert result["guard"] == "blocked" and result["files"] == []


def test_numbered_cif_grid_blocked_outside_method(case):
    ctx, _ = case
    data = {"cif": {"group_1": {"time_1": {"time": 1, "estimate": 0.5}}}}
    out, status = guard.guard_output({"status": "ok", "data": data}, ctx)
    assert (status, out["error_code"]) == ("blocked", "timestamp_blocked")
    assert "return" in guard.guard_output.__annotations__


@pytest.mark.parametrize(
    "group,code",
    [
        ([["time_1", {"time": 18, "estimate": 0.2}]], "privacy_blocked"),
        (["ab", "cd"], "privacy_blocked"),
        ({"time_1\u0662": {"time": 18, "estimate": 0.2}}, "timestamp_blocked"),
        ({"": {"time": 18, "estimate": 0.2}}, "timestamp_blocked"),
    ],
)
def test_competing_risks_rejects_invalid_cif(case, group, code):
    ctx, _ = case
    payload = {"status": "ok", "summary": "Ok.", "data": {"cif": {"group_1": group}}}
    out, status = guard.guard_output(payload, ctx, cif_grid=True)
    assert (status, out["error_code"]) == ("blocked", code)


def cif_call(ctx, times, duration="time"):
    model = dict(BALANCED, duration=duration, event="cause", bootstrap_replicates=10)
    model.update(evaluation_times=times, difference_time=times[-1])
    return dispatch("pe_methods_competing_risks", table(model), ctx)


@pytest.mark.parametrize("sparse,end", [([1, 9], 30), ([5, 4, 1], 36)])
def test_competing_risks_grid_is_call_invariant(case, sparse, end):
    ctx, _ = case
    rows = []
    tail = 35.0 if end == 30 else 40.0
    for arm in (0, 1):
        for cause in (0, 1, 2):
            rows.extend([(10.0, cause, arm)] * 10 + [(tail, cause, arm)] * 10)
        for t, count in zip((21.0, 27.0, 33.0), sparse):
            n = count if arm == 0 else 10
            rows.extend([(t, 1, arm)] * n + [(t, 2, arm)] * 10)
    pd.DataFrame(rows, columns=["time", "cause", "arm"]).to_parquet(
        ctx.workspace / "tables/synthetic.parquet", index=False
    )
    narrow = cif_call(ctx, [12, end])["data"]["cif"]["group_1"]
    broad = cif_call(ctx, list(range(12, end + 1, 6)))["data"]["cif"]["group_1"]
    legacy = cif_call(ctx, list(range(18, end + 1, 6)))["data"]["cif"]["group_1"]
    assert [point["time"] for point in narrow.values()] == [12, end]
    assert list(narrow.values()) == list(broad.values())
    assert list(legacy.values()) == [narrow["time_2"]]
    assert cif_call(ctx, [24])["error_code"] == "privacy_blocked"


@pytest.mark.parametrize("times", [[7, 14, 28], [10, 20, 30]])
def test_competing_risks_day_grid(case, times):
    ctx, _ = case
    d = np.repeat([*(t - 0.5 for t in times), 35], 30)
    e = np.tile(np.repeat([0, 1, 2], 10), 4)
    frame = pd.DataFrame({"time_days": np.tile(d, 2), "cause": np.tile(e, 2)})
    frame["arm"] = np.repeat([0, 1], len(d))
    frame.to_parquet(ctx.workspace / "tables/synthetic.parquet", index=False)
    result = cif_call(ctx, times, duration="time_days")
    assert (result["status"], result["guard"]) == ("ok", "passed")
    for grid in result["data"]["cif"].values():
        assert [item["time"] for item in grid.values()] == times


@pytest.mark.parametrize("times", [[18, 18.001], [49, 0], [24, 18], [18, 18], [19]])
def test_cif_guard_checks_bound_hour_coordinates(case, times):
    ctx, _ = case
    grid = {f"time_{i}": {"time": t, "estimate": 0.2} for i, t in enumerate(times, 1)}
    cif = {"group_1": grid}
    payload = {"status": "ok", "data": {"cif": cif}}
    out, status = guard.guard_output(
        payload, ctx, cif_grid=guard._CifGrid("hours", cif)
    )
    assert (status, out["error_code"]) == ("blocked", "timestamp_blocked")


def test_cif_guard_requires_bound_unit(case):
    ctx, _ = case
    cif = {"group_1": {"time_1": {"time": 18.0, "estimate": 0.2}}}
    payload = {"status": "ok", "data": {"cif": cif}}
    for receipt in (cif, guard._CifGrid(None, cif), guard._CifGrid("weeks", cif)):
        out, status = guard.guard_output(payload, ctx, cif_grid=receipt)
        assert (status, out["error_code"]) == ("blocked", "timestamp_blocked")
    assert (
        guard.guard_output(payload, ctx, cif_grid=guard._CifGrid("hours", cif))[1]
        == "passed"
    )


def test_competing_risks_disabled_dispatch_cannot_enable_cif(case):
    ctx, _ = case
    ctx = replace(ctx, config=ctx.config.model_copy(update={"engine": "legacy"}))
    data = {"cif": {"group_1": {"time_1": {"time": 18, "estimate": 0.5}}}}
    payload = {"status": "ok", "summary": "Injected.", "data": data, "files": []}
    out = raw_dispatch("pe_methods_competing_risks", {}, ctx, project=lambda _: payload)
    assert out["guard"] == "blocked"


def test_rmst(case):
    got = _dispatch(case, "rmst")
    _, f = case
    expected = rmst.rmst_difference(f.time, f.flag, f.arm, 18)
    assert got["difference"]["estimate"] == pytest.approx(expected["diff"])
    assert got["difference"]["p_value"] == pytest.approx(expected["p_value"])
    assert got["groups"]["group_1"]["estimate"] == pytest.approx(expected["rmst_a"])


def test_multiple_testing(case):
    got = _dispatch(case, "multiple_testing")
    assert "advisories" not in got
    ctx, _ = case
    folder = ctx.workspace / "evidence"
    folder.mkdir()
    path = folder / "hypotheses.csv"
    pd.DataFrame([
        {"p_value": row["p_value"], "multiplicity_family_id": row["family"],
         "hypothesis_id": f"hypothesis_{i}", "analysis_role": row["role"]}
        for i, row in enumerate(PVALUES, 1)
    ]).to_csv(path, index=False)
    from hashlib import sha256

    record = SimpleNamespace(kind="table", evidence_id="tests", relative_path=path.name,
                             sha256=sha256(path.read_bytes()).hexdigest())
    expected = build_multiple_testing_report(evidence_records=[record], run_dir=ctx.workspace)
    assert len(got["hypotheses"]) == len(expected.records)
    for i, (bh, bon) in enumerate(zip(expected.bh_adjusted, expected.bonferroni_adjusted), 1):
        assert got["hypotheses"][f"hypothesis_{i}"]["bh"] == pytest.approx(bh)
        assert got["hypotheses"][f"hypothesis_{i}"]["bonferroni"] == pytest.approx(bon)


def test_delong_auc(case):
    got = _dispatch(case, "delong_auc")
    _, f = case
    expected = delong_auc.delong_auc_ci(f.flag, f.score, alpha=0.1)
    assert got["score"]["estimate"] == pytest.approx(expected.auc)
    assert got["score"]["ci_low"] == pytest.approx(expected.ci_low)
    assert got["paired"]["p_value"] == pytest.approx(delong_auc.delong_test(f.flag, f.score, f.other)[-1])


def test_decision_curve(case):
    got = _dispatch(case, "decision_curve")
    _, f = case
    expected = decision_curve.net_benefit_curve(f.flag, f.prob, [0.45]).iloc[0]
    assert got["thresholds"]["threshold_1"] == pytest.approx(expected.to_dict())


def test_prediction_validation(case):
    got = _dispatch(case, "prediction_validation")
    _, f = case
    expected = prediction_validation.evaluate_binary_predictions(f, PredictionValidationSpec(**PREDICTION))
    assert got["performance"]["auroc"] == pytest.approx(expected.summary.auroc)
    assert got["performance"]["calibration_slope"] == pytest.approx(expected.summary.calibration_slope)
    assert got["bins"]["bin_1"]["observed_event_rate"] == pytest.approx(expected.calibration_bins[0].observed_event_rate)
    development = f[f.split == "develop"].reset_index(drop=True)
    bootstrap = _bootstrap_pipeline_validation(
        development, development.flag, development.subject_key, ("score", "other"),
        BootstrapSpec(replicates=20, seed=7),
    )
    assert got["optimism"]["metrics"]["auroc"] == pytest.approx(bootstrap["metrics"]["auroc"])


def test_doubly_robust(case):
    got = _dispatch(case, "doubly_robust")
    _, f = case
    x = f[["score", "other"]]
    expected = doubly_robust.aiptw_ate(x, f.arm, f.flag)
    assert got["effect"]["estimate"] == pytest.approx(expected.ate)
    assert got["effect"]["ci_high"] == pytest.approx(expected.ci_high)
    assert got["positivity"]["ps_mean"] == pytest.approx(doubly_robust.positivity_diagnostics(x, f.arm)["ps_mean"])


def test_gformula(case):
    got = _dispatch(case, "gformula")
    _, f = case
    expected = gformula.gformula_ate(
        f[["score", "other"]], f.arm, f.flag, n_bootstrap=20,
        require_exchangeability=True, require_correct_specification=True,
    )
    assert got["effect"]["estimate"] == pytest.approx(expected.ate)
    assert got["effect"]["ci_low"] == pytest.approx(expected.ci_low)


def test_registry_groups():
    config = EngineConfig(engine="pi")
    expected = {f"pe_methods_{verb}": "methods" for verb in ARGS}
    assert {tool.name: tool.group for tool in all_tools(config) if tool.name in expected} == expected
    assert expected.keys().isdisjoint(tool.name for tool in all_tools(config.model_copy(
        update={"disabled_tool_groups": ("methods",)},
    )))


@pytest.mark.parametrize("verb", sorted(ARGS))
def test_registry_toggle_and_invalid_fields(case, verb):
    ctx, _ = case
    name = f"pe_methods_{verb}"
    assert any(spec.name == name for spec in all_tools(ctx.config))
    disabled = ctx.config.model_copy(update={"disabled_tools": (name,)})
    assert all(spec.name != name for spec in all_tools(disabled))
    unavailable = dispatch(name, ARGS[verb], replace(ctx, config=disabled))
    assert unavailable["error_code"] == "pe_tool_unavailable"
    invalid = dispatch(name, {"unexpected": "never echo"}, ctx)
    assert invalid["error_code"] == "pe_invalid_arguments"
    assert any(field.startswith("arguments:") and field.endswith("extra_forbidden")
               for field in invalid["data"]["invalid_fields"])
    assert "unexpected" not in str(invalid)
    assert not invalid["files"]


def test_missing_data(case):
    from easyicu.research_agent.contracts.model_terms import MissingDataPlan
    from easyicu.research_agent.execution.model_matrix import _pool_association
    from easyicu.research_agent.methods.missing_data import multiple_impute, tipping_point_analysis
    from easyicu.research_agent.robustness.estimators import fit_estimator

    ctx, frame = case
    rows = frame[["flag", "score", "other"]].copy()
    rows.loc[rows.index % 5 == 0, "score"] = np.nan
    rows.to_parquet(ctx.workspace / "tables/synthetic.parquet", index=False)
    model = ARGS["missing_data"]["model"]
    got = _dispatch(case, "missing_data")
    plan = MissingDataPlan.model_validate(model["imputation"])
    imputed = multiple_impute(rows, plan=plan, outcome="flag")
    fits = [fit_estimator(cohort=None, X=f[["score", "other"]], y=f.flag,
                          kind="logistic", term="score") for f in imputed.datasets]
    pooled, _ = _pool_association(fits, focal_term="score", kind="logistic")
    assert got["effect"]["estimate"] == pytest.approx(pooled.point_estimate)
    expected = tipping_point_analysis(predictor_column="score", predictor_values=rows.score,
                                      outcome=rows.flag, missing_mask=rows.score.isna())
    assert got["tipping"]["grid_2"]["estimate"] == pytest.approx(expected.or_by_imputed_value[1])


def test_ipw_missing(case):
    from easyicu.research_agent.planning.robustness_contract import RobustnessSpec
    from easyicu.research_agent.robustness.ipw_missing import fit_ipw_complete_case_sensitivity

    ctx, frame = case
    rows = frame[["flag", "score", "other", "subject_key"]].copy()
    rows.loc[rows.index % 5 == 0, "score"] = np.nan
    rows.to_parquet(ctx.workspace / "tables/synthetic.parquet", index=False)
    model = ARGS["ipw_missing"]["model"]
    got = _dispatch(case, "ipw_missing")
    spec = RobustnessSpec("declared_ipw", "missingness", "IPW complete cases",
                          missing_override={"truncate_quantiles": (0.15, 0.85)})
    source = {"primary_contract": {**model, "exposure_source": "score", "method_family": "logistic"}}
    expected = fit_ipw_complete_case_sensitivity(spec=spec, source=source, primary_data=rows)
    assert got["effect"]["estimate"] == pytest.approx(expected["row"].point_estimate)
    assert got["effect"]["ci_low"] == pytest.approx(expected["row"].ci_low)
    assert got["effective_sample_size"] == pytest.approx(expected["diagnostics"]["effective_sample_size"])


def _panels(case):
    ctx, f = case
    trajectory = pd.DataFrame({
        "stay_id": f.unit_key, "charttime": np.where(f.arm == 0, 0.0, 4.0),
        "value_num": f.score, "evidence_state": "direct_observed", "concept": "marker",
    })
    alternate = trajectory.assign(concept="alternate", charttime=0.0)
    trajectory = pd.concat([trajectory, alternate], ignore_index=True)
    followup = pd.DataFrame({
        "stay_id": f.unit_key, "hospital_death": f.flag,
        "death_time_hours": f.time.where(f.flag == 1), "hospital_followup_time_hours": f.time,
    })
    trajectory.to_parquet(ctx.workspace / "tables/synthetic.parquet", index=False)
    followup.to_parquet(ctx.workspace / "tables/followup.parquet", index=False)
    return trajectory, followup


def test_time_varying_panel(case):
    from easyicu.research_agent.acquisition.time_varying_exposure import build_early_running_max_exposure_panel

    trajectory, followup = _panels(case)
    got = _dispatch(case, "time_varying_panel")
    expected = build_early_running_max_exposure_panel(trajectory, followup, exposure_concept="marker")
    assert got["panel_rows_n"] == (len(expected.panel) + 5) // 10 * 10
    assert got["zero_time_epsilon_hours"] == expected.receipt["zero_time_event_convention"]["computational_stop_epsilon_hours"]
    ctx, _ = case
    alternate = trajectory.index[trajectory["concept"].eq("alternate")]
    trajectory.loc[alternate[: len(trajectory) // 4], "value_num"] = np.nan
    trajectory.to_parquet(ctx.workspace / "tables/synthetic.parquet", index=False)
    assert "high_missingness" not in _dispatch(case, "time_varying_panel").get("advisories", {})


def test_time_varying_cox(case):
    from easyicu.research_agent.methods.time_varying_exposure_cox import fit_cluster_robust_time_varying_cox

    ctx, frame = case
    first = frame.assign(start=0.0, stop=frame.time / 2, event=0)
    second = frame.assign(start=frame.time / 2, stop=frame.time, event=frame.flag, score=frame.score + frame.other)
    panel = pd.concat([first, second], ignore_index=True)
    panel.to_parquet(ctx.workspace / "tables/synthetic.parquet", index=False)
    got = _dispatch(case, "time_varying_cox")
    expected = fit_cluster_robust_time_varying_cox(
        panel, id_col="unit_key", group_col="subject_key", start_col="start", stop_col="stop", event_col="event",
        covariates=["score", "other"],
    )
    assert got["coefficients"]["term_1"]["estimate"] == pytest.approx(expected.estimates.hazard_ratio.iloc[0])
    assert got["coefficients"]["term_1"]["ci_high"] == pytest.approx(expected.estimates.ci_high.iloc[0])


def test_fairness(case):
    from easyicu.research_agent.methods.fairness import run_subgroup_analysis

    got = _dispatch(case, "fairness")
    _, frame = case
    expected = run_subgroup_analysis(
        cohort_df=frame, predictor="score", outcome="flag", subgroup_columns=["arm"], multiplicity_family_id="subgroups",
    )
    assert got["axes"]["axis_1"]["levels"]["level_1"]["estimate"] == pytest.approx(expected.estimates[0].odds_ratio)
    assert got["axes"]["axis_1"]["interaction_p_value"] == pytest.approx(expected.interaction_pvalues["arm"])


def test_ordered_trends(case):
    from easyicu.research_agent.methods.ordered_trends import cochran_armitage_trend, jonckheere_terpstra_trend, wilson_interval

    got = _dispatch(case, "ordered_trends")
    _, frame = case
    counts = frame.groupby("arm").flag.agg(["sum", "size"])
    wilson = wilson_interval(int(counts["sum"].iloc[0]), int(counts["size"].iloc[0]), alpha=0.1)
    assert got["wilson"]["group_1"]["ci_low"] == pytest.approx(wilson.ci_low)
    trend = cochran_armitage_trend(counts["sum"], counts["size"], alternative="greater")
    assert got["binary"]["p_value"] == pytest.approx(trend.p_value)
    trend = jonckheere_terpstra_trend(frame.score, frame.arm, group_order=[0, 1], alternative="greater")
    assert got["continuous"]["p_value"] == pytest.approx(trend.p_value)


def test_external_validation(case, monkeypatch):
    from hashlib import sha256

    from easyicu.research_agent.contracts.prediction_validation import ExternalValidationSpec, FrozenLogisticModel
    from easyicu.research_agent.methods.prediction_validation import ValidationSource, run_external_validation

    ctx, frame = case
    model = FrozenLogisticModel.model_validate({
        "development_database": "miiv", "development_source_sha256": "a" * 64,
        "outcome_concept": "flag", "outcome_meaning": "outcome", "intercept": -0.2,
        "subject_id_column": "subject_key", "predictors": [{
            "concept": "score", "meaning": "marker", "coefficient": 0.8, "median": 0,
            "center": 0, "scale": 1, "development_mean": 0, "development_sd": 1,
            "development_missing_fraction": 0,
        }],
    })
    payload = model.model_dump_json()
    spec = ExternalValidationSpec(
        development_database="miiv", validation_databases=("eicu",), predictor_concepts=("score",),
        outcome_concept="flag", frozen_model_sha256=sha256(payload.encode()).hexdigest(), recalibration="intercept_only",
    )
    pd.DataFrame({"payload": [payload]}).to_parquet(ctx.workspace / "tables/synthetic.parquet", index=False)
    (ctx.workspace / "receipts").mkdir()
    (ctx.workspace / "receipts/bindings.json").write_text(json.dumps({
        "step_id": "validation", "inputs": {"dataset:external_validation_eicu": {
            "relative_path": "tables/validation.parquet",
        }},
    }))
    source = ValidationSource("eicu", ("subject_key", "score", "flag"), {"score": "marker", "flag": "outcome"},
                              lambda: (frame.copy(), "b" * 64))
    monkeypatch.setattr("easyicu.research_agent.intake.typed_cohort_source.validation_source_from_binding",
                        lambda **kwargs: source)
    args = table({"validation": spec.model_dump(), "model_json": "payload", "binding_manifest": "receipts/bindings.json"})
    result = dispatch("pe_methods_external_validation", args, ctx)
    assert result["status"] == "ok", result.get("error_code")
    assert result["guard"] == "passed"
    assert "advisories" not in result["data"]
    (path,) = result["files"]
    persisted = {key: value for key, value in result["data"].items() if key != "advisories"}
    assert json.loads((ctx.workspace / path).read_text()) == persisted
    expected = run_external_validation(model_bytes=payload.encode(), spec=spec, sources=(source,))["databases"][0]
    got = result["data"]["cohorts"]["cohort_1"]
    assert got["transport"]["auroc"] == pytest.approx(expected["transport"]["auroc"])
    assert got["transport"]["calibration_slope"] == pytest.approx(expected["transport"]["calibration_slope"])
    assert got["recalibration"]["intercept"] == pytest.approx(expected["recalibration"]["intercept"])


def test_target_trial(case):
    from easyicu.research_agent.methods.target_trial import check_time_zero, evaluate_dynamic_regime, reconcile_eligibility

    ctx, f = case
    rows = f.assign(origin=0.0, known=True, keep=f.other > -1.0, rule=f.score > 0)
    rows.to_parquet(ctx.workspace / "tables/synthetic.parquet", index=False)
    got = _dispatch(case, "target_trial")
    eligible = reconcile_eligibility(rows, inclusions={"keep": rows.keep})
    selected = rows.iloc[list(eligible.analysis_positions)]
    expected = check_time_zero(selected, time_zero_col="origin", event_time_col="time", group_col="arm",
                               group_known_at_time_zero=selected.known)
    assert got["n"] == (expected.n + 5) // 10 * 10
    regime = evaluate_dynamic_regime(selected[["score", "other"]], selected.arm, selected.flag, selected.rule, ci_level=0.9)
    assert got["regime"]["estimate"] == pytest.approx(regime.value)
    assert got["regime"]["ci_low"] == pytest.approx(regime.ci_low)
