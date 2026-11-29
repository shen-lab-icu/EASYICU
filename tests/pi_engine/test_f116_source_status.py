import json

import pandas as pd
import pytest

from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.validators_w2b import _MissingRecord, _record_inputs
from easyicu.pi_engine.workspace import EngineWorkspace


@pytest.fixture
def context(tmp_path):
    return EngineWorkspace(tmp_path, "project", "study").create_run(
        "session", "run", {"binding": "synthetic"}, EngineConfig(engine="pi")
    )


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
    context, strategy, roles, valid, contradictions, state
):
    ctx = context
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
    if len(names) == 2:
        other = "tables/other.parquet"
        pd.DataFrame({"c": [1] * 20}).to_parquet(ctx.workspace / other)
        columns = dict(count_column="c", measured_column="c", representative_column="c")
        extra = dict(
            strategy="binary_event_presence", table_path=other, columns=columns
        )
        assert dispatch(tool, {"summary": extra}, ctx)["status"] == "ok"

    replay = dispatch(tool, {"from_records": True}, ctx)
    assert replay["status"] == "ok" and replay["guard"] == "passed"
    findings = replay["data"]["findings"]
    expected = ["event_time_before_origin_reported"] if len(names) == 2 else []
    assert [item["code"] for item in findings] == expected
    assert all(item["severity"] == "warning" for item in findings)

    for bad in contradictions:
        pd.DataFrame([*valid, bad] * 20, columns=names).to_parquet(target)
        rejected = dispatch(tool, {"summary": summary}, ctx)
        assert rejected["status"] == "error"
        assert rejected["error_code"] == "pe_source_status_contradiction"
        assert rejected["data"] == {}
        replay = dispatch(tool, {"from_records": True}, ctx)
        expected = [] if len(names) == 2 else ["validator_input_missing"]
        assert [item["code"] for item in replay["data"]["findings"]] == expected


@pytest.mark.parametrize(
    ("strategy", "path"),
    [
        ("", "tables/bad.parquet"),
        (None, "tables/bad.parquet"),
        ("binary_event_presnce", "tables/bad.parquet"),
        ("binary_event_presence", 123),
        ("binary_event_presence", "tables/nope.parquet"),
        ("binary_event_presence", "tables/dir.parquet"),
    ],
)
def test_source_status_rejects_bad_input(context, strategy, path):
    (context.workspace / "tables/dir.parquet").mkdir()
    target = context.workspace / "tables/bad.parquet"
    pd.DataFrame({"c": [1], "m": [0], "r": [1]}).to_parquet(target)
    columns = dict(count_column="c", measured_column="m", representative_column="r")
    summary = dict(table_path=path, columns=columns)
    if strategy != "":
        summary["strategy"] = strategy
    result = dispatch("pe_validators_event_semantics", {"summary": summary}, context)
    assert result.get("error_code") == "pe_source_status_contradiction"


@pytest.mark.parametrize(
    "raw",
    [
        b"{bad json",
        b"[]",
        b"\xff",
        b"",
        b'{"observation_semantics_audit": {}, "observation_semantics_audit": {}}',
        b'{"table_path":"tables/good.parquet","observation_semantics_audit":{"binary_event_presence":{}}}',
    ],
    ids=["truncated", "list", "non-utf8", "empty", "duplicate-key", "partial-legacy"],
)
def test_source_status_rejects_unreadable_records(context, raw):
    (context.private_dir / "observation_semantics_audit.json").write_bytes(raw)
    tool = "pe_validators_event_semantics"
    result = dispatch(tool, {"from_records": True}, context)
    assert [item["code"] for item in result["data"]["findings"]] == [
        "validator_input_missing"
    ]

    table_path = "tables/good.parquet"
    rows = [(0, 0, None), (1, 1, 1)] * 20
    pd.DataFrame(rows, columns=["c", "m", "r"]).to_parquet(
        context.workspace / table_path
    )
    columns = dict(count_column="c", measured_column="m", representative_column="r")
    summary = dict(
        strategy="binary_event_presence", table_path=table_path, columns=columns
    )
    result = dispatch(tool, {"summary": summary}, context)
    assert result["status"] == "ok" and result["guard"] == "passed"
    assert result["data"] == {"event_present_n": 20, "event_absent_n": 20}
    replay = dispatch(tool, {"from_records": True}, context)
    assert replay["status"] == "ok" and replay["guard"] == "passed"
    assert replay["data"]["findings"] == []


def test_source_status_merges_with_cohort_flow_and_fails_closed(context):
    tool = "pe_validators_event_semantics"
    table_path = "tables/study.parquet"
    pd.DataFrame([(0, None), (1, -1.0)] * 20, columns=["s", "t"]).to_parquet(
        context.workspace / table_path
    )
    summary = {
        "strategy": "conditional_event_time",
        "table_path": table_path,
        "columns": {"event_status_column": "s", "event_time_column": "t"},
    }
    assert dispatch(tool, {"summary": summary}, context)["status"] == "ok"
    journal = context.workspace / "receipts/analysis_calls.json"
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(json.dumps({"builder_definitions": [{"path": table_path}]}))
    flow = {"n_rows": 40, "temporal_validity_audit": {"status": "blocked"}}
    (context.private_dir / "cohort_flow_study.json").write_text(json.dumps(flow))

    replay = dispatch(tool, {"from_records": True}, context)
    assert replay["status"] == "ok" and replay["data"]["review_status"] == "blocked"
    assert {item["code"] for item in replay["data"]["findings"]} == {
        "temporal_validity_blocked",
        "event_time_before_origin_reported",
    }

    for bad in ({"n_rows": -1}, {"n_rows": 40, "observation_semantics_audit": []}):
        (context.private_dir / "cohort_flow_study.json").write_text(json.dumps(bad))
        bad_flow = dispatch(tool, {"from_records": True}, context)
        assert [item["code"] for item in bad_flow["data"]["findings"]] == [
            "validator_input_missing"
        ]

    (context.private_dir / "observation_semantics_audit.json").write_bytes(b"{bad")
    with pytest.raises(_MissingRecord):
        _record_inputs("event_semantics", context, [])
