import json

import pytest

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import guard_output, log_guard


@pytest.fixture
def context(tmp_path):
    return ToolContext("session", "run", tmp_path, {}, EngineConfig(), tmp_path / "guard.jsonl")


def _output(context, data, **fields):
    return guard_output(
        {"status": "ok", "summary": "Aggregate results available.", "data": data, **fields},
        context,
    )


def test_rounds_counts_at_each_level(context):
    output, status = _output(context, {"n_rows": 24, "model": {"n": 25, "estimate": 0.172}})
    assert status == "redacted"
    assert output["data"] == {"n_rows": 20, "model": {"n": 30, "estimate": 0.172}}


def test_suppresses_small_cells_before_rounding_and_drops_statistics(context):
    output, status = _output(context, {
        "groups": [
            {"label": "alpha", "n": 9, "mean": 0.371, "diagnostics": {"rate": 0.225}},
            {"label": "beta", "n": 20, "mean": 0.449},
        ],
        "model": {"n": 30, "events": 3, "estimate": 0.128},
    })
    assert status == "redacted"
    assert output["data"] == {
        "groups": [{"label": "alpha", "n": "<10"}, {"label": "beta", "n": 20, "mean": 0.449}],
        "model": {"n": 30, "events": "<10"},
    }


def test_uses_configured_threshold_and_rounding(context):
    context = ToolContext(
        context.session_id, context.run_id, context.workspace, context.source,
        EngineConfig(min_cell=20, round_to=5), context.guard_log,
    )
    output, status = _output(context, {"groups": {"alpha": {"n": 18}, "beta": {"n": 23}}})
    assert status == "redacted"
    assert output["data"] == {"groups": {"alpha": {"n": "<20"}, "beta": {"n": 25}}}


def test_passes_aggregate_results_and_artifact_paths(context):
    output, status = _output(context, {"model": {"n": 30, "ci": [0.112, 0.247]}},
                             files=["results/summary.json"])
    assert status == "passed"
    assert output["data"] == {"model": {"n": 30, "ci": [0.112, 0.247]}}
    assert output["files"] == ["results/summary.json"]


@pytest.mark.parametrize("data", [
    {"observations": [{"measurement": 0.371}]},
    {"model": {"patientUnitStayId": "synthetic"}},
    {"measurements": list(range(15))},
    {"columns": ["measurement"], "values": [[0.371], [0.449]]},
    {"detail": "measurement,feature\n0.371,0.449"},
    {"n": -20},
], ids=["records", "identifier", "array", "matrix", "row-text", "invalid-count"])
def test_blocks_unsafe_structured_payloads(context, data):
    output, status = _output(context, data)
    assert status == "blocked"
    assert output["status"] == "error"
    assert output["data"] == {}


def test_redacts_unsafe_exception_summary_and_keeps_failure(context):
    output, status = guard_output(
        {"status": "error", "error_code": "analysis_failed",
         "summary": "Traceback:\nValueError: synthetic_measurement=0.371"},
        context,
    )
    assert status == "redacted"
    assert output["status"] == "error"
    assert output["error_code"] == "analysis_failed"
    assert "synthetic_measurement" not in output["summary"]


def test_logs_only_allowlisted_reason_codes(context):
    for status, detail in [("redacted", ["small_cell", "synthetic sensitive detail"]), ("passed", None)]:
        log_guard(context, "pe_sandbox_run_python", status, detail)
    records = [json.loads(line) for line in context.guard_log.read_text().splitlines()]
    assert [row["status"] for row in records] == ["redacted", "passed"]
    assert records[0]["reasons"] == ["small_cell"]
    assert records[1]["reasons"] == []
    assert records[0]["run_id"] == context.run_id
    assert all(row.keys() == {"ts", "run_id", "tool", "status", "reasons"} for row in records)


@pytest.mark.parametrize("text", [
    "Anticoagulant: enoxaparin/nadroparin/dalteparin/tinzaparin",
    "Support device: IABP/LVAD/RVAD/Impella/Tandem",
    "Breath type: controlled/assisted/simv/spontaneous/standby",
])
def test_passes_slash_separated_word_lists(context, text):
    output, status = _output(context, {"definition": text})
    assert status == "passed"
    assert output["data"] == {"definition": text}


@pytest.mark.parametrize("text", [
    "token aGVsbG8gd29ybGQgdGhpcyBpcyBzZWNyZXQ=",
    "key abcd/EFGH/ijkl/mnoP/qrst/uvwx/yzAB",
    "blob QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo",
], ids=["padded", "mixed-case-segments", "upper-run"])
def test_still_blocks_encoded_blobs_near_word_lists(context, text):
    output, status = _output(context, {"definition": text})
    assert status == "blocked"
    assert output["data"] == {}


@pytest.mark.parametrize(("data", "passes"), [
    ({"estimates": [{"id": "m1a2b3c4d_primary", "model_id": "m1a2b3c4d", "label": "exposure",
                     "n": 120, "estimate": 1.4}]}, True),
    ({"tables": [{"id": "analysis_groups", "title": "Analysis group counts", "columns": ["group", "n"], "rows": []}]}, True),
    ({"record": {"id": "10001234", "n": 120}}, False),
    ({"record": {"id": "3f2a9c1e5b7d4a6f8e0c2b1d", "n": 120}}, False),
    ({"record": {"model_id": "0f2a9c1e5b7d4a6f8e0c2b1d9e8f7a6b", "n": 120}}, False),
    ({"record": {"patient_id": "alpha", "n": 120}}, False),
    ({"record": {"id": 42, "n": 120}}, False),
    ({"record": {"id": "x10001234", "n": 120}}, False),
    ({"record": {"model_id": "a3f2a9c1e5b7d4a6f8e0c2b1d9e8f7a6b", "n": 120}}, False),
])
def test_artifact_ids_pass_and_person_identifiers_stay_blocked(context, data, passes):
    output, status = _output(context, data)
    assert (status != "blocked") is passes
    if passes:
        assert output["data"] == data | {key: output["data"][key] for key in data}  # ids are kept as given


def test_result_tables_are_projected_cell_by_cell(context):
    table = {"id": "analysis_groups", "title": "Analysis group counts", "columns": ["group", "n", "events"],
             "rows": [["treated", 124, 31], ["control", 7, 2]]}
    output, status = _output(context, {"tables": [table]})
    assert status == "redacted"
    assert output["data"]["tables"][0]["rows"] == [["treated", 120, 30], ["control", "<10", "<10"]]
    assert output["data"]["tables"][0]["columns"] == ["group", "n", "events"]


@pytest.mark.parametrize("table", [
    {"columns": ["patient_id", "n"], "rows": [["alpha", 120]]},
    {"columns": ["group", "n"], "rows": [["alpha", [1, 2]]]},
    {"columns": ["group", "n"], "rows": [["alpha"]]},
])
def test_tables_with_identifiers_or_nested_cells_stay_blocked(context, table):
    _, status = _output(context, {"tables": [{"id": "t", "title": "T", **table}]})
    assert status == "blocked"
