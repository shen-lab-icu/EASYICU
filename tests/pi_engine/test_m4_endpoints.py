import json
from hashlib import sha256
from time import time

from fastapi import FastAPI
from fastapi.testclient import TestClient

from easyicu.pi_engine.contracts import EngineConfig
from easyicu.webserver.pi_copilot.service import PiCopilotService
from easyicu.webserver.routes import pi_copilot


def test_engine_endpoints_project_receipts_and_refuse_private_files(tmp_path, monkeypatch):
    from easyicu.pi_engine.receipts import RunReceipt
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
    receipt = RunReceipt(run, {"provider": "fixture", "id": "model"}, {"pe_results_write"})
    (run.workspace / "results/result.json").write_text('{"status":"ok"}', encoding="utf-8")
    (run.workspace / "tables/private.json").write_text("{}", encoding="utf-8")
    receipt.record_tool("pe_results_write", {
        "status": "ok", "guard": "passed", "files": ["results/result.json", "tables/private.json"],
    })
    receipt.finish("done")
    listed = client.get(f"{root}/engine-runs", params=project).json()
    assert listed == [{
        "run_id": "test-run", "status": "done",
        "started": listed[0]["started"], "ended": listed[0]["ended"],
    }]
    receipt_url = f"{root}/engine-runs/test-run/receipt"
    document = client.get(receipt_url).json()
    assert (document["job_id"], document["min_cell"]) == ("test-run", 30)
    assert document["deliverables"] == [{"path": "results/result.json", "review_state": "unreviewed"}]
    url = f"{root}/engine-runs/test-run/files/results/result.json"
    assert client.get(url).status_code == 404
    (run.private_dir / STATE).write_text(json.dumps({
        "pending": None, "cohort": None, "export": {
            "expires": int(time()) + 3600,
            "files": {"results/result.json": sha256(b'{"status":"ok"}').hexdigest()},
        },
    }))
    assert client.get(url).json() == {"status": "ok"}
    assert client.get(receipt_url).json()["deliverables"] == [{"path": "results/result.json", "review_state": "approved"}]
    assert client.get(f"{root}/engine-runs/test-run/files/tables/private.json").status_code == 404
    (run.workspace / "results/result.json").write_text('{"status":"modified"}', encoding="utf-8")
    assert client.get(f"{root}/engine-runs/test-run/files/results/result.json").status_code == 404
