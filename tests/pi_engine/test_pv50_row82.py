import json
from easyicu.pi_engine.config import EngineConfig
from easyicu.pi_engine.receipts import RunReceipt
from easyicu.pi_engine.registry import _guard_result, dispatch
from easyicu.pi_engine.validators import _finding
from easyicu.pi_engine.workspace import EngineWorkspace


def test_row82_finding_classes_guard_and_receipt(tmp_path):
    ctx = EngineWorkspace(tmp_path, "p", "s").create_run(
        "s", "r", {}, EngineConfig(engine="pi")
    )
    d = {"question": "q", "database": "demo", "cohort_flow": [{"step": "a", "n": 40}]}
    d |= {"definitions": [], "estimates": []}
    (ctx.workspace / "results/result_tables.json").write_text(json.dumps(d))
    (ctx.workspace / "manuscript/manuscript.md").write_text("Mortality was 77.7%.\n")
    num = dispatch("pe_numeric_audit_manuscript", {}, ctx)
    assert (num["status"], num["guard"]) == ("ok", "passed")
    assert num["data"]["findings"][0]["finding_class"] == "integrity"
    assert num["data"]["finding_summary"] == {"integrity": 1, "editorial": 0}
    ts = {"pe_numeric_audit_manuscript"}
    rec = RunReceipt(ctx, {"provider": "t", "id": "m"}, ts, ts)
    rec.record_tool("pe_numeric_audit_manuscript", num)
    saved = json.loads((ctx.workspace / "receipts/run_receipt.json").read_text())
    assert saved["validator_findings"][0]["finding_class"] == "integrity"
    (ctx.workspace / "manuscript/manuscript.md").write_text(
        "The var_internal_code rose.\n"
    )
    lbl = {"labels": {"var_internal_code": "Score"}}
    ed = dispatch("pe_validators_reader_labels", lbl, ctx)
    assert (ed["status"], ed["guard"]) == ("ok", "passed")
    assert ed["data"]["findings"][0]["finding_class"] == "editorial"
    assert ed["data"]["finding_summary"]["editorial"] >= 1
    assert _finding("unknown_code", "m", "h", "l")["finding_class"] == "integrity"
    leak = _finding("number_unbound", "stay_id=123456", "h", "l")
    bad = {"status": "ok", "summary": "ok", "data": {"findings": [leak]}, "files": []}
    assert _guard_result(bad, ctx, advisory=True)[1] == "blocked"
