import json
import os
from hashlib import sha256
from time import time

from fastapi import FastAPI
from fastapi.testclient import TestClient

from easyicu.pi_engine.contracts import EngineConfig
from easyicu.webserver.pi_copilot.service import PiCopilotService
from easyicu.webserver.routes import pi_copilot


def test_engine_endpoints_project_receipts_and_refuse_private_files(tmp_path, monkeypatch):
    from easyicu.pi_engine.receipts import RECEIPT_FILE, RunReceipt
    from easyicu.pi_engine.review_checkpoint import STATE
    from easyicu.pi_engine.workspace import EngineWorkspace

    service = PiCopilotService(store_path=tmp_path / "copilot.json")
    service.workspace_root = tmp_path / "workspace"
    service.project_store.bind("project", "study")
    monkeypatch.setattr(pi_copilot, "get_pi_copilot_service", lambda: service)
    monkeypatch.setenv("EASYICU_ENGINE", "legacy")
    skill_dir = tmp_path / "skills"
    skill_dir.mkdir()
    (skill_dir / "fixture.md").write_text("---\nname: registered-review\n---\nReview.\n", encoding="utf-8")
    monkeypatch.setattr("easyicu.pi_engine.config._SKILLS_DIR", skill_dir)
    app = FastAPI()
    app.include_router(pi_copilot.router)
    client = TestClient(app)
    root = "/api/copilot/pi"
    project = {"project_id": "project"}

    settings = client.get(f"{root}/engine-config", params=project)
    assert settings.json() == {**EngineConfig().model_dump(mode="json"), "available_skills": ["registered-review"]}
    enabled = client.put(f"{root}/engine-config", params=project, json={"engine": "pi", "available_skills": ["ignored"]})
    assert enabled.json()["config"]["engine"] == "pi"
    assert client.get(f"{root}/engine-config", params=project).json()["engine"] == "pi"

    workspace = EngineWorkspace(service.workspace_root, "project", "study")
    run = workspace.create_run("session", "test-run", {}, EngineConfig(engine="pi", min_cell=30))
    validator = "pe_validators_flow"
    receipt = RunReceipt(run, {"provider": "fixture", "id": "vendor/model:free"}, {validator}, {validator})
    canary = "Synthetic eligible n=43"
    (run.workspace / "results/result.json").write_text('{"status":"ok"}', encoding="utf-8")
    (run.workspace / "tables/private.json").write_text("{}", encoding="utf-8")
    receipt.record_tool(validator, {
        "status": "ok", "guard": "passed", "files": ["results/result.json", "tables/private.json"],
        "data": {"findings": [
            {"code": "flow_mismatch", "severity": "warning", "message": canary,
             "fix_hint": canary, "location": "results/result.json#" + canary},
            {"code": canary, "severity": "warning"},
            {"code": "flow_mismatch", "severity": canary},
            {"code": "number_unbound", "severity": "error", "location": "tables/private.json"},
        ]},
    })
    receipt.finish("done")
    listed = client.get(f"{root}/engine-runs", params=project).json()
    assert listed == [{
        "run_id": "test-run", "status": "done",
        "started": listed[0]["started"], "ended": listed[0]["ended"],
    }]
    receipt_url = f"{root}/engine-runs/test-run/receipt"
    urls = (receipt_url, receipt_url + "?project_id=project")
    receipt_file = run.workspace / RECEIPT_FILE
    stored = json.loads(receipt_file.read_bytes())
    document = client.get(receipt_url).json()
    assert (document["job_id"], document["min_cell"]) == ("test-run", 30)
    advisory = {"code": "flow_mismatch", "severity": "warning", "fix_hint": "Recount eligible flow."}
    finding = advisory | {"location": "results/result.json"}
    entry = dict(path="results/result.json", bytes=15, review_state="unreviewed", available=False)
    for address in urls:
        assert client.get(address).json()["validator_findings"] == [
            finding, {"code": "number_unbound", "severity": "error", "fix_hint": "Verify value, unit and precision."},
        ]
        assert client.get(address).json()["deliverables"] == [entry]
    assert document["model"] == stored["model"]
    assert document["started"] == stored["started"] and document["ended"] == stored["ended"]
    assert document["tools_called"] == stored["tools_called"]
    forged = stored | dict(status=canary, job_id=canary, run_id=canary, model={"provider": canary, "id": canary, "model": canary},
                           started=canary, ended="2026-02-30T00:00:00+00:00",
                           tools_called=[dict(tool="pe_" + canary, guard_status=canary, ts=canary)], deliverables=[])
    forged["engine_config"] = stored["engine_config"] | {"round_to": 1}
    receipt_file.write_text(json.dumps(forged))
    for address in urls:
        public = client.get(address).json()
        assert public["status"] == "unknown" and public["tools_called"] == [{"guard_status": "unknown"}]
        assert public["run_id"] == public["job_id"] == "test-run"
        assert public["model"] == {} and "started" not in public and public["ended"] is None
        assert public["replication"] == {"reports": [], "incomplete": True}
        assert public["validator_findings"][0] == advisory
        assert canary not in json.dumps(public)
    for minimum in (2**53 - 1, 2**53):
        receipt_file.write_text(json.dumps(stored | {"engine_config": stored["engine_config"] | {"min_cell": minimum}}))
        for address in urls:
            assert client.get(address).json()["min_cell"] == (minimum if minimum < 2**53 else 10)
    receipt_file.write_text(json.dumps(stored))
    url = f"{root}/engine-runs/test-run/files/results/result.json"
    assert client.get(url).status_code == 404
    (run.private_dir / STATE).write_text(json.dumps({
        "pending": None, "cohort": None, "export": {
            "expires": int(time()) + 3600,
            "files": {"results/result.json": sha256(b'{"status":"ok"}').hexdigest()},
        },
    }))
    assert client.get(url).json() == {"status": "ok"}
    for address in urls:
        assert client.get(address).json()["deliverables"] == [entry | dict(review_state="approved", available=True)]
    assert client.get(f"{root}/engine-runs/test-run/files/tables/private.json").status_code == 404
    (run.workspace / "results/result.json").write_text('{"status":"modified"}', encoding="utf-8")
    assert client.get(f"{root}/engine-runs/test-run/files/results/result.json").status_code == 404
    for address in urls:
        assert client.get(address).json()["deliverables"] == [entry | {"bytes": 21}]
    if os.name == "posix":
        result = run.workspace / "results/result.json"
        local = result.rename(tmp_path / "synthetic.json")
        for replace_file in (result.symlink_to, result.hardlink_to, lambda _: os.mkfifo(result)):
            replace_file(local)
            assert all(client.get(address).json()["deliverables"] == [] for address in urls)
            result.unlink()
