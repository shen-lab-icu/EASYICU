"""Regression tests for replay and cross-DB definition parity (s732rvx3)."""
import copy
import json
import runpy
from types import SimpleNamespace
import pytest
from pydantic import ValidationError
from easyicu.pi_engine import guard, receipts, registry, tools_replication
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.replication_artifacts import _DatabaseResult, _Effect
from easyicu.pi_engine.tools_data import ConceptColumn, Window

BASE_REC = {
    "key": "syn_x", "source_concept": "syn_x", "window": {"start_hours": 0, "end_hours": 24},
    "aggregation": "mean", "absence_semantics": "observed_absent", "absence": "as_recorded",
    "units": "u_a", "missing_components": "available_criteria",
    "rule_elements": {"window": {"value": "0-24h", "origin": "producer", "applied": True, "disclosure": ""}},
}
CASES = [
    (None, None, None), ("units", "units", "u_b"),
    ("absence_semantics", "absence_semantics", "positive_only_event"), ("missing_components", "missing_components", "coalesced"),
    ("rule_elements", "rule_elements", {"window": {"value": "0-12h"}}),
    ("window", "window", {"start_hours": 0, "end_hours": 12}), ("aggregation", "definitions", "max"),
]


@pytest.mark.parametrize(("attr", "expected", "mutated"), CASES)
def test_replay_checks_definition_fields(tmp_path, monkeypatch, attr, expected, mutated):
    monkeypatch.syspath_prepend("tools/pi_engine")
    from gateway_pi import PiGateway
    rec = {"path": "tables/syn.parquet", "definitions": [copy.deepcopy(BASE_REC)], "absence_semantics": {"syn_x": "observed_absent"}}
    rep = copy.deepcopy(rec)
    if attr is not None:
        rep["definitions"][0][attr] = mutated
    gw = SimpleNamespace(run=tmp_path, source={}, stage={}, config=EngineConfig(engine="pi"), allowed_tools={"pe_data_build_table"}, call_log=[], failed_calls=[])
    monkeypatch.setattr(receipts, "dispatch_recorded", lambda *_: {"status": "ok", "data": rec})
    assert PiGateway.dispatch_tool(gw, "pe_data_build_table", {"name": "syn"})["status"] == "ok"
    PiGateway.write_replay(gw, script := tmp_path / "code/replay.py")
    main = runpy.run_path(str(script))["main"]
    main.__globals__["dispatch_recorded"] = lambda *_: {"status": "ok", "data": rep}
    if expected is None:
        main(tmp_path / "fresh")
        assert json.loads((tmp_path / "fresh/results/replay_deviation.json").read_text())["calls"] == [{"tool": "pe_data_build_table", "passed": True}]
    else:
        with pytest.raises(SystemExit, match=f"replay_definition_mismatch.*{expected}"):
            main(tmp_path / "fresh")
        row = json.loads((tmp_path / "fresh/results/replay_deviation.json").read_text())["calls"][0]
        assert not row["passed"] and row["error"] == "replay_definition_mismatch" and expected in row["mismatched_fields"]


@pytest.mark.parametrize("froze_window", [False, True])
def test_replicate_reports_diffs_and_enforces_frozen_fields(tmp_path, monkeypatch, froze_window):
    ctx = ToolContext("s", "r", tmp_path, {"database": "db_a"}, EngineConfig(engine="pi"), tmp_path / "g.jsonl")
    target = {**copy.deepcopy(BASE_REC), "window": {"start_hours": 0, "end_hours": 12}}
    monkeypatch.setattr(tools_replication, "bind_demo_source", lambda _: {"database": "db_b"})
    monkeypatch.setattr(tools_replication, "_coverage", lambda *_: {})
    monkeypatch.setattr(tools_replication, "read_builder_definitions", lambda _: [{"path": "tables/syn.parquet", "definitions": [BASE_REC]}])
    col = ConceptColumn(key="syn_x", window=Window(start_hours=0, end_hours=24) if froze_window else None, aggregation="mean" if froze_window else None)
    monkeypatch.setattr(tools_replication, "protocol_for_estimate", lambda *_: SimpleNamespace(method=SimpleNamespace(arguments={"table_path": "tables/syn.parquet"}), endpoints=None, table=lambda: SimpleNamespace(concepts=[col])))
    eff = _Effect(n=30, estimate=1.5, ci_low=1.1, ci_high=2.0, measure="OR")
    monkeypatch.setattr(registry, "dispatch", lambda t, *_: {"status": "ok", "data": {"path": "tables/syn.parquet", "n_rows": 30, "definitions": [target]}} if t == "pe_data_build_table" else {"status": "ok", "data": {"estimates": [{"id": "m_1", "label": "syn_x", "supported": True, **eff.model_dump()}]}})
    res = tools_replication._replicate("db_b", ctx, {"table": {"name": "syn"}, "arguments": {"table_path": "tables/syn.parquet"}, "tool": "pe_methods_logistic"}, {"id": "m_1", "label": "syn_x"}, eff)
    assert res.definition_differences == {"syn_x": ["window_mismatch"]} and (res.status, res.reason) == (("not_estimable", "frozen_definition_mismatch") if froze_window else ("replicated_estimate", None))
    assert guard.guard_output({"status": "ok", "summary": "ok", "data": res.model_dump(mode="json"), "files": []}, ctx)[1] == "passed"
    with pytest.raises(ValidationError):
        _DatabaseResult(status="not_estimable", reason="x", definition_differences={"syn_x": ["invalid_reason"]})
