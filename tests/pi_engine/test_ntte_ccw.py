import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext, ResultsDocument
from easyicu.pi_engine.discovery_safeguards import _primary
from easyicu.pi_engine.receipts import dispatch_recorded, read_analysis
from easyicu.pi_engine.registry import catalog, dispatch
from easyicu.pi_engine.tools_data import LANDMARK_HOURS_METADATA
from easyicu.pi_engine.tools_results import _recorded_methods


@pytest.fixture
def trial(tmp_path):
    n = 240
    rng = np.random.default_rng(7)
    severity = rng.normal(size=n)
    starts = rng.random(n) < 1 / (1 + np.exp(-severity / 3))
    event = rng.random(n) < 0.5
    frame = pd.DataFrame(
        {
            "stay_key": [f"synthetic-stay-{i}" for i in range(n)],
            "person_key": [f"synthetic-person-{i // 2}" for i in range(n)],
            "onset_h": np.where(starts, rng.integers(24, 48, n), np.nan),
            "endpoint_h": np.where(event, rng.uniform(54, 140, n), np.nan),
            "exit_h": rng.uniform(50, 180, n),
            "observed": True,
            "qualifies": np.arange(n) >= 4,
            "exclusion": np.arange(n) >= n - 16,
            "severity": severity,
        }
    )
    (tmp_path / "tables").mkdir()
    path = "tables/synthetic.parquet"
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.replace_schema_metadata({LANDMARK_HOURS_METADATA: b"24"})
    pq.write_table(table, tmp_path / path)
    config = EngineConfig(engine="pi")
    ctx = ToolContext("synthetic", "ccw", tmp_path, {}, config, tmp_path / "guard")
    model = {
        "strategy": "clone_censor",
        "onset_window_hours": [-12, 168],
        "stay_id": "stay_key",
        "group_id": "person_key",
        "onset_hours": "onset_h",
        "death_hours": "endpoint_h",
        "icu_exit_hours": "exit_h",
        "endpoint_observed": "observed",
        "covariates": ["severity"],
        "inclusions": ["qualifies"],
        "exclusions": ["exclusion"],
        "grace_period_hours": 24,
        "horizon_hours": 144,
    }
    return ctx, {"table_path": path, "model": model}


TOOL = "pe_methods_tte"


def test_ccw_catalog():
    published = catalog(EngineConfig(engine="pi"))
    assert {TOOL} <= {tool["name"] for tool in published}
    assert len(json.dumps(published, separators=(",", ":")).encode()) <= 89774


def test_ccw_eligibility_and_aggregate_receipt(trial):
    ctx, args = trial
    result = dispatch_recorded(TOOL, args, ctx)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    data = result["data"]
    assert data["evidence_ceiling"] == "analysis_only"
    assert data["time_zero_hours"] == 24
    primary, ref = _primary(data, args["model"]["onset_hours"], ctx)
    assert primary.measure == "RD" and ref.endswith("_risk_difference")
    for weight_row in data["tables"][1]["rows"]:
        if weight_row[1]:
            assert all(value is not None for value in weight_row[5:])
        else:
            assert weight_row[5:] == [None] * 3
    assert {e["label"] for e in data["estimates"]} == {
        "risk_initiate",
        "risk_defer",
        "risk_difference",
        "risk_ratio",
    }
    assert [row[:2] for row in data["tables"][0]["rows"][:2]] == [
        ["qualifies", "<10"],
        ["exclusion", 20],
    ]
    calls = read_analysis(ctx)["analyses"]
    assert len(calls) == 1 and calls[0]["tool"] == TOOL
    payload = json.dumps([result, calls])
    for marker in (
        "synthetic-stay-",
        "synthetic-person-",
        "row_weight",
        "analysis_positions",
    ):
        assert marker not in payload
    document = ResultsDocument(
        question="Synthetic study",
        database="synthetic",
        cohort_flow=[],
        definitions=[],
        estimates=[],
    )
    methods = _recorded_methods(document, ctx, {"analysis_status": "ok"})
    assert "tte_ccw_initiate_vs_defer@1" in methods
    assert "untruncated IPC weights" in methods
    assert "k182" in methods and "kwv254" in methods


def test_ccw_rejects_conflicting_time_zero(trial):
    ctx, args = trial
    args["model"]["time_zero_hours"] = 12
    result = dispatch_recorded(TOOL, args, ctx)
    assert result["status"] == "error"
    assert result["error_code"] == "method_risk_set_mismatch"
    assert "time_zero" in result["summary"] and "landmark" in result["summary"]
    assert not read_analysis(ctx)["analyses"]


@pytest.mark.parametrize(
    ("zero", "expected"),
    [(None, "method_risk_set_mismatch"), (0, "pe_invalid_arguments"), (24, None)],
)
def test_ccw_admission_origin(trial, zero, expected):
    ctx, args = trial
    path = ctx.workspace / args["table_path"]
    pq.write_table(pq.read_table(path).replace_schema_metadata(None), path)
    args["model"].update(risk_set="admission", time_zero_hours=zero)
    result = dispatch_recorded(TOOL, args, ctx)
    assert result.get("error_code") == expected
    if expected is None:
        assert result["status"] == "ok"
        assert result["data"]["time_zero_hours"] == zero


@pytest.mark.parametrize(
    "timing",
    [
        {"grace_period_hours": 25},
        {"time_zero_hours": 24, "grace_period_hours": 24, "horizon_hours": 48},
        {"time_zero_hours": 73},
    ],
)
def test_ccw_invalid_timing(trial, timing):
    ctx, args = trial
    args["model"].update(timing)
    assert dispatch_recorded(TOOL, args, ctx)["error_code"] == "pe_invalid_arguments"


def test_ccw_bad_path(trial):
    ctx, args = trial
    args["table_path"] = "results/x.json"
    assert dispatch_recorded(TOOL, args, ctx)["error_code"] == "method_failed"


def test_ccw_rare_binary_covariate(trial):
    ctx, args = trial
    path = ctx.workspace / args["table_path"]
    table = pq.read_table(path)
    flags = pa.array([False] * 4 + [True] * 4 + [False] * (table.num_rows - 8))
    pq.write_table(table.append_column("rare", flags), path)
    args["model"]["covariates"].append("rare")
    assert dispatch_recorded(TOOL, args, ctx)["error_code"] == "method_small_cell"


@pytest.mark.parametrize("exit_hours", [[30.0], [26.0, 31.0, 37.0, 43.0]])
def test_ccw_sparse_icu_exit(trial, exit_hours):
    ctx, args = trial
    path = ctx.workspace / args["table_path"]
    table = pq.read_table(path)
    frame = table.to_pandas().assign(exit_h=180.0)
    selected = slice(30, 29 + len(exit_hours))
    frame.loc[selected, "onset_h"], frame.loc[selected, "exit_h"] = np.nan, exit_hours
    updated = pa.Table.from_pandas(frame).replace_schema_metadata(table.schema.metadata)
    pq.write_table(updated, path)
    result = dispatch(TOOL, args, ctx)
    assert result["guard"] == "passed"
    data = result["data"]
    if len(exit_hours) == 1:
        assert (result["status"], result["error_code"]) == ("error", "not_estimable")
        assert data["reason"] == "separation"
        assert "separation" in data["tte_methods"] and "estimates" not in data
    else:
        assert result["status"] == "ok" and "hour terms only" in data["tte_methods"]
