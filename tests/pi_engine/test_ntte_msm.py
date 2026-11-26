import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from scipy.special import expit

from easyicu.pi_engine import receipts
from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext
from easyicu.pi_engine.tools_data import LANDMARK_HOURS_METADATA
from easyicu.pi_engine.tools_results import _recorded_methods

TOOL = "pe_methods_msm"
MODEL = dict(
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
    assert result["status"] == "ok" and result["guard"] in {"passed", "redacted"}
    data = result["data"]
    assert data["evidence_ceiling"] == "analysis_only"
    assert data["truncation_quantiles"] == "(0.05, 0.95)"
    labels = {item["label"] for item in data["estimates"]}
    assert labels == {"treatment", "treatment_lag_1"}
    table = data["tables"][0]
    assert table["columns"] == ["period", "n", "weight_mean", "weight_ess"]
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


def test_msm_uses_recorded_origin_and_rejects_conflicting_landmark(panel, monkeypatch):
    ctx, rel = panel
    path = ctx.workspace / rel
    table = pq.read_table(path)
    pq.write_table(table.replace_schema_metadata({LANDMARK_HOURS_METADATA: b"6"}), path)
    args = dict(table_path=rel, model=MODEL)
    assert receipts.dispatch_recorded(TOOL, args, ctx)["status"] == "ok"
    context = SimpleNamespace(landmark=SimpleNamespace(time_zero_hours=12))
    monkeypatch.setattr(
        receipts, "read_population_context", lambda *_: context, raising=False
    )
    assert (
        receipts.dispatch_recorded(TOOL, args, ctx)["error_code"]
        == "method_risk_set_mismatch"
    )
    context.landmark.time_zero_hours = 6
    result = receipts.dispatch_recorded(TOOL, args, ctx)
    assert result["status"] == "ok"
    assert result["data"]["landmark_hours"] == 6
