from math import log
import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from scipy.special import expit
from scipy.stats import norm

from easyicu.pi_engine import receipts
from easyicu.pi_engine.discovery_safeguards import _primary
from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.tools_data import LANDMARK_HOURS_METADATA
from easyicu.pi_engine.tools_results import _recorded_methods
from easyicu.research_agent.methods import msm

TOOL = "pe_methods_tte"
MODEL = dict(
    strategy="msm",
    identity="person_key",
    period="period",
    treatment="treat",
    outcome="outcome",
    confounder_history=["conf_l"],
    baseline=["base_x"],
    confounder_lags=[0, 1],
    intervals=3,
    interval_hours=24,
    assumptions_confirmed=True,
)


@pytest.fixture
def panel(tmp_path):
    rng = np.random.default_rng(11)
    rows = []
    for i, base in enumerate(rng.normal(size=240)):
        conf, previous = rng.normal(), 0
        for period in range(MODEL["intervals"]):
            conf = 0.5 * conf + 0.4 * previous + 0.3 * base + rng.normal(scale=0.7)
            treatment = int(rng.random() < expit(-0.2 + 0.7 * conf + 0.5 * previous))
            event = int(rng.random() < expit(-2 + 0.8 * treatment + 0.3 * conf))
            rows.append((f"syn_p_{i}", period, treatment, event, conf, base))
            previous = treatment
            if event:
                break
    columns = ["person_key", "period", "treat", "outcome", "conf_l", "base_x"]
    frame = pd.DataFrame(rows, columns=columns)
    rel = "tables/panel.parquet"
    (tmp_path / rel).parent.mkdir()
    cfg = EngineConfig(engine="pi")
    ctx = ToolContext("session", "run", tmp_path, {}, cfg, tmp_path / "guard.jsonl")
    frame.to_parquet(tmp_path / rel, index=False)
    return ctx, rel


def test_msm_fit_discloses_weights_and_keeps_rows_private(panel):
    ctx, rel = panel
    model = MODEL | {"truncation_quantiles": [0.05, 0.95]}
    result = receipts.dispatch_recorded(TOOL, dict(table_path=rel, model=model), ctx)
    assert result["status"] == "ok" and result["guard"] == "passed"
    data = result["data"]
    assert data["evidence_ceiling"] == "analysis_only"
    assert data["truncation_quantiles"] == "(0.05, 0.95)"
    labels = {item["label"] for item in data["estimates"]}
    assert labels == {"treatment", "treatment_lag_1"}
    primary, ref = _primary(data, model["treatment"], ctx)
    assert primary.measure == "OR" and ref.endswith("_treatment")
    for estimate in data["estimates"]:
        coefficient = log(estimate["estimate"])
        se = (log(estimate["ci_high"]) - coefficient) / norm.ppf(0.975)
        assert estimate["p_value"] == pytest.approx(
            2 * norm.sf(abs(coefficient / se)), rel=1e-10, abs=0
        )
    assert primary.p_value == data["estimates"][0]["p_value"]
    table = data["tables"][0]
    assert table["columns"] == [
        "period",
        "n",
        "weight_mean",
        "weight_min",
        "weight_max",
        "weight_ess",
        "raw_weight_ess",
        "censor_model",
        "trunc_low",
        "trunc_high",
    ]
    assert "truncated_n" in data["truncation_counts"]["interval_0"]
    assert len(table["rows"]) == MODEL["intervals"]
    journal = receipts.read_analysis(ctx)
    assert journal["analyses"][0]["tool"] == TOOL
    empty = dict(cohort_flow=[], definitions=[], estimates=[])
    document = ResultsDocument(question="Synthetic", database="synthetic", **empty)
    methods = _recorded_methods(document, ctx, {"analysis_status": "complete"})
    assert "Discrete-time event odds ratios" in methods
    assert "stabilized IPTW" in methods and "0.05, 0.95" in methods
    assert "Robins JM" in methods
    blob = json.dumps([result, journal])
    assert "syn_p_" not in blob and "analysis_weight" not in blob


def test_msm_rejects_single_interval_in_public_schema(panel):
    ctx, rel = panel
    model = MODEL | {"intervals": 1, "confounder_lags": [0]}
    result = receipts.dispatch_recorded(TOOL, dict(table_path=rel, model=model), ctx)
    assert result["status"] == "error"
    assert result["error_code"] == "pe_invalid_arguments"


def test_msm_uses_recorded_origin_and_rejects_conflicting_landmark(panel):
    ctx, rel = panel
    path = ctx.workspace / rel
    table = pq.read_table(path)
    pq.write_table(
        table.replace_schema_metadata({LANDMARK_HOURS_METADATA: b"24"}), path
    )
    args = dict(table_path=rel, model=MODEL)
    args["model"] = dict(MODEL, landmark_hours=12)
    assert (
        receipts.dispatch_recorded(TOOL, args, ctx)["error_code"]
        == "method_risk_set_mismatch"
    )
    args["model"]["landmark_hours"] = 24
    result = receipts.dispatch_recorded(TOOL, args, ctx)
    assert result["status"] == "ok"
    assert result["data"]["landmark_hours"] == 24
    assert "Time zero hours: 24" in result["data"]["tte_methods"]


@pytest.mark.parametrize(
    "update",
    [
        {"treatment_lags": [0]},
        {"ps_bounds": [0.9, 0.1]},
        {"ps_bounds": [float("nan"), 0.99]},
        {"censoring_policy": "stabilized_ipcw"},
        {"baseline": ["intercept"]},
    ],
)
def test_msm_validates_strategy_options(panel, update):
    ctx, rel = panel
    args = dict(table_path=rel, model={**MODEL, **update})
    assert (
        receipts.dispatch_recorded(TOOL, args, ctx)["error_code"]
        == "pe_invalid_arguments"
    )


def test_msm_blocks_rare_binary_baseline(panel):
    ctx, rel = panel
    path = ctx.workspace / rel
    frame = pd.read_parquet(path)
    frame["base_x"] = frame.groupby(MODEL["identity"], sort=False).ngroup() < 2
    frame.to_parquet(path, index=False)
    result = receipts.dispatch_recorded(TOOL, dict(table_path=rel, model=MODEL), ctx)
    assert result["error_code"] == "method_small_cell"


def test_msm_accepts_marginal_numerator(panel, monkeypatch):
    ctx, rel = panel
    weighting = Mock(wraps=msm.stabilized_iptw)
    monkeypatch.setattr(msm, "stabilized_iptw", weighting)
    model = dict(MODEL, baseline=[], treatment_lags=[], truncation_quantiles=None)
    result = dispatch(TOOL, dict(table_path=rel, model=model), ctx)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    assert weighting.call_count == MODEL["intervals"]
    assert all(call.args[2][0] is None for call in weighting.call_args_list)
    assert [item["label"] for item in result["data"]["estimates"]] == ["treatment"]
    assert result["data"]["truncation_quantiles"] == "none"


@pytest.mark.parametrize(("baseline", "width"), [([], 2), (["base_x"], 1)])
@pytest.mark.parametrize("score", [np.nan, np.inf, -np.inf])
def test_msm_refuses_nonfinite_fitted_propensity(
    panel, monkeypatch, baseline, width, score
):
    ctx, rel = panel
    predict = msm.LogisticRegression.predict_proba

    def predict_with_nonfinite_score(estimator, features):
        scores = predict(estimator, features)
        if features.shape[1] == width:
            scores[0, 1] = score
        return scores

    monkeypatch.setattr(
        msm.LogisticRegression, "predict_proba", predict_with_nonfinite_score
    )
    model = dict(MODEL, baseline=baseline, treatment_lags=[])
    result = dispatch(TOOL, dict(table_path=rel, model=model), ctx)
    assert (result["status"], result["guard"]) == ("error", "passed")
    assert result["error_code"] == "method_failed"
    # S2805/LB-12: The fixed reason code identifies this boundary without exception text.
    assert result["data"]["cause"] == "msm_propensity_not_finite"
