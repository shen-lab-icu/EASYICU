"""Live run-trust state tests (sandbox flags, spec sha256, meter usage, edge cases)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from easyicu.pi_engine import sandbox as pi_sandbox
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.receipts import RunReceipt
from easyicu.pi_engine.run_trust import read_run_trust
from easyicu.pi_engine.workspace import EngineWorkspace
from easyicu.webserver.pi_copilot.service import PiCopilotService
from easyicu.webserver.routes import pi_copilot


def _make_run(tmp_path: Path, config: EngineConfig | None = None):
    service = PiCopilotService(store_path=tmp_path / "copilot.json")
    service.workspace_root = tmp_path / "workspace"
    service.project_store.bind("proj", "study")
    ws = EngineWorkspace(service.workspace_root, "proj", "study")
    ctx = ws.create_run("sess", "run-1", {}, config or EngineConfig(engine="pi"))
    rec = RunReceipt(ctx, {"provider": "openai-codex", "id": "gpt-5.4"}, {"pe_results_record"})
    rec.finish("done")
    return service, ctx.workspace, json.loads((ctx.workspace / "receipts/run_receipt.json").read_text())


def test_live_trust_from_synthetic_run_and_route(tmp_path, monkeypatch):
    service, run_dir, _ = _make_run(tmp_path)
    monkeypatch.setattr(pi_copilot, "get_pi_copilot_service", lambda: service)
    spec_bytes = b'{"idea_id":"idea1","question":"synthetic"}'
    spec_sha = hashlib.sha256(spec_bytes).hexdigest()
    (run_dir / "results/specs").mkdir(parents=True)
    (run_dir / "results/specs/idea1.json").write_bytes(spec_bytes)
    (run_dir / "receipts/discovery.jsonl").write_text(
        json.dumps({"event": "freeze", "idea_id": "idea1", "sha256": spec_sha}) + "\n"
    )
    (run_dir / "receipts/meter.json").write_text(
        json.dumps({"calls": 14, "usage": {"total_tokens": 162256}, "estimated_cost_usd": 2.31})
    )
    rec_path = run_dir / "receipts/run_receipt.json"
    rec = json.loads(rec_path.read_text())
    rec["validator_findings"] = [{"code": "number_unbound", "severity": "error", "message": "unbound"}]
    rec_path.write_text(json.dumps(rec))

    app = FastAPI()
    app.include_router(pi_copilot.router)
    payload = TestClient(app).get("/api/copilot/pi/engine-runs/run-1/receipt").json()
    trust = payload["trust"]
    bwrap_ok = os.access("/usr/bin/bwrap", os.X_OK)
    assert trust["chips"]["local_compute"] is True
    assert trust["chips"]["network_off_during_analysis"] is (True if bwrap_ok else None)
    assert trust["chips"]["read_only_data"] is (True if bwrap_ok else None)
    assert trust["chips"]["spec_sha256"] == spec_sha
    assert trust["usage"] == {"calls": 14, "tokens": 162256, "cost_usd": 2.31}
    assert trust["held_back_count"] == 1
    assert str(run_dir) not in json.dumps(trust)


def test_sandbox_flags_and_mutations_drive_chips(tmp_path, monkeypatch):
    _, run_dir, rec = _make_run(tmp_path)
    orig_cmd = pi_sandbox._command
    monkeypatch.setattr(os, "access", lambda path, mode: True)
    base = read_run_trust(run_dir, rec)["chips"]
    assert base["network_off_during_analysis"] is True and base["read_only_data"] is True

    monkeypatch.setattr(
        pi_sandbox, "_command", lambda *a, **k: [x for x in orig_cmd(*a, **k) if x != "--unshare-all"]
    )
    assert read_run_trust(run_dir, rec)["chips"]["network_off_during_analysis"] is False

    monkeypatch.setattr(pi_sandbox, "_command", lambda *a, **k: [*orig_cmd(*a, **k), "--share-net"])
    assert read_run_trust(run_dir, rec)["chips"]["network_off_during_analysis"] is False

    def _rw_tables(*a, **k):
        argv = list(orig_cmd(*a, **k))
        for i in range(len(argv) - 2):
            if argv[i] == "--ro-bind" and argv[i + 2].endswith("/tables"):
                argv[i] = "--bind"
        return argv

    monkeypatch.setattr(pi_sandbox, "_command", _rw_tables)
    assert read_run_trust(run_dir, rec)["chips"]["read_only_data"] is False

    monkeypatch.setattr(pi_sandbox, "_command", orig_cmd)
    disabled = {**rec, "engine_config": {**rec["engine_config"], "disabled_tool_groups": ["sandbox"]}}
    dis = read_run_trust(run_dir, disabled)["chips"]
    assert dis["network_off_during_analysis"] is False and dis["read_only_data"] is False
    assert read_run_trust(run_dir, {**rec, "local_compute": False})["chips"]["local_compute"] is False

    monkeypatch.setattr(os, "access", lambda path, mode: False)
    no_bwrap = read_run_trust(run_dir, rec)["chips"]
    assert no_bwrap["network_off_during_analysis"] is None and no_bwrap["read_only_data"] is None


def test_tamper_symlinks_corrupt_zero_and_none_inputs(tmp_path):
    _, run_dir, rec = _make_run(tmp_path)
    # Tampered spec file fails closed to None.
    sha = hashlib.sha256(b'{"a":1}').hexdigest()
    (run_dir / "results/specs").mkdir(parents=True)
    (run_dir / "results/specs/i1.json").write_bytes(b'{"a":2}')
    (run_dir / "receipts/discovery.jsonl").write_text(
        json.dumps({"event": "freeze", "idea_id": "i1", "sha256": sha}) + "\n"
    )
    assert read_run_trust(run_dir, rec)["chips"]["spec_sha256"] is None

    # Symlinked meter and corrupt/invalid types fail closed.
    outside = tmp_path / "outside.json"
    outside.write_text('{"calls": 9, "tokens": 100, "cost_usd": 0.5}')
    (run_dir / "receipts/meter.json").symlink_to(outside)
    assert read_run_trust(run_dir, rec)["usage"] is None
    (run_dir / "receipts/meter.json").unlink()
    (run_dir / "receipts/meter.json").write_text("{truncated")
    assert read_run_trust(run_dir, rec)["usage"] is None
    (run_dir / "receipts/meter.json").write_text(json.dumps({"calls": True, "tokens": -5, "cost_usd": "bad"}))
    assert read_run_trust(run_dir, rec)["usage"] is None

    # Zero values stay distinct from None; None/corrupt inputs never crash.
    (run_dir / "receipts/meter.json").write_text(json.dumps({"calls": 0, "usage": {"input_tokens": 0, "output_tokens": 0}, "cost_usd": 0.0}))
    assert read_run_trust(run_dir, rec)["usage"] == {"calls": 0, "tokens": 0, "cost_usd": 0.0}
    empty = read_run_trust(None, None)
    assert empty == {
        "chips": {"local_compute": None, "network_off_during_analysis": None, "read_only_data": None, "spec_sha256": None},
        "usage": None,
        "held_back_count": 0,
    }
