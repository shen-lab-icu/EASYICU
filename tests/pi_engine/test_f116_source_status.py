import pandas as pd
import pytest

from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.workspace import EngineWorkspace


@pytest.mark.parametrize(
    ("strategy", "roles", "valid", "contradictions", "state"),
    [
        (
            "binary_event_presence",
            "count_column measured_column representative_column",
            [(0, 0, None), (1, 1, 1)],
            [(1, 0, 1), (1, 1, None), (0, 0, 1)],
            "event_absent_n",
        ),
        (
            "measurement_source_status",
            "count_column measured_column value_column",
            [(0, 0, None), (1, 1, None), (1, 1, 2)],
            [(0, 0, 2)],
            "measured_source_present_but_summary_missing_n",
        ),
        (
            "conditional_event_time",
            "event_status_column event_time_column",
            [(0, None), (1, -1), (1, 2), (1, None)],
            [(0, 2)],
            "event_time_before_origin_n",
        ),
    ],
)
def test_reconcile_and_review_recorded_source_status(
    tmp_path, strategy, roles, valid, contradictions, state
):
    ctx = EngineWorkspace(tmp_path, "project", "study").create_run(
        "session", "run", {"binding": "synthetic"}, EngineConfig(engine="pi")
    )
    tool = "pe_validators_event_semantics"
    table_path = "tables/synthetic.parquet"
    target = ctx.workspace / table_path
    names = [f"marker_{index}" for index in range(len(roles.split()))]
    summary = {
        "strategy": strategy,
        "table_path": table_path,
        "columns": dict(zip(roles.split(), names)),
    }
    pd.DataFrame(valid * 20, columns=names).to_parquet(target)
    accepted = dispatch(tool, {"summary": summary}, ctx)
    assert accepted["status"] == "ok" and accepted["data"][state] == 20
    assert accepted["guard"] in {"passed", "redacted"}
    for bad in contradictions:
        pd.DataFrame([*valid, bad] * 20, columns=names).to_parquet(target)
        rejected = dispatch(tool, {"summary": summary}, ctx)
        assert rejected["status"] == "error"
        assert rejected["error_code"] == "pe_source_status_contradiction"
        assert rejected["data"] == {}

    replay = dispatch(tool, {"from_records": True}, ctx)
    assert replay["status"] == "ok" and replay["guard"] == "passed"
    findings = replay["data"]["findings"]
    expected = ["event_time_before_origin_reported"] if len(names) == 2 else []
    assert [item["code"] for item in findings] == expected
    assert all(item["severity"] == "warning" for item in findings)
