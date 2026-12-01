import json
import os
from hashlib import sha256
from time import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from easyicu.pi_engine.contracts import EngineConfig
from easyicu.webserver.pi_copilot.contracts import PiSessionRecord
from easyicu.webserver.pi_copilot.service import PiCopilotService
from easyicu.webserver.routes import pi_copilot


@pytest.mark.parametrize("case", ["projection", "model", "model_missing", "unbound", "duplicate"])
def test_engine_endpoints_project_receipts_and_refuse_private_files(tmp_path, monkeypatch, case):
    from easyicu.pi_engine.receipts import RECEIPT_FILE
    from easyicu.pi_engine.review_checkpoint import STATE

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

    model = {"provider": "openrouter", "id": "vendor/model:free"}
    marker = "Synthetic.eligible.n-43"
    monkeypatch.setattr("easyicu.webserver.pi_copilot.service.settings.load_settings", lambda: {})
    record = PiSessionRecord(session_id="session", project_id="project", binding={"study_context_id": "study"})
    receipt = service._start_engine_run(record, "test-run", EngineConfig(engine="pi", min_cell=30),
                                        {"provider": marker} if case == "model_missing" else model)
    run = receipt.run
    validator = "pe_validators_flow"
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
    if case in {"model", "model_missing"}:
        receipt_file.write_text(json.dumps(stored | {"model": dict.fromkeys(model, marker)}))
        for address in urls:
            assert client.get(address).json().get("model") == (model if case == "model" else None)
        return
    if case == "projection":
        usage = {
            "schema_version": "easyicu.pi-run-usage/1", "model": model["id"],
            "input_tokens": 7, "output_tokens": 3, "cached_input_tokens": 2,
            "estimated_cost_usd": 0.25, "cost_reason_code": None,
        }
        receipt_file.write_text(json.dumps(stored | {"model_usage": usage}))
        assert all(client.get(address).json()["model_usage"] == usage for address in urls)
        malformed = usage | {"estimated_cost_usd": float("nan"), "extra_text": "synthetic"}
        receipt_file.write_text(json.dumps(stored | {"model_usage": malformed}))
        for address in urls:
            public = client.get(address).json()
            assert public["model_usage"] == usage | {
                "estimated_cost_usd": None, "cost_reason_code": "usage_unavailable",
            }
            assert public["job_id"] == "test-run"
            assert "sha256" not in public["deliverables"][0]
        receipt_file.write_text(json.dumps(stored))
    registered, = stored["deliverables"]
    wrong = registered | {"sha256": "0" * 64}
    url = f"{root}/engine-runs/test-run/files/results/result.json"
    grant = json.dumps({"pending": None, "cohort": None, "export": {
        "expires": int(time()) + 3600, "files": {"results/result.json": registered["sha256"]},
    }})
    entry = dict(path="results/result.json", bytes=15, review_state="unreviewed", available=False)
    if case == "duplicate":
        (run.private_dir / STATE).write_text(grant)
        for ordering in ([wrong, registered], [registered, wrong]):
            receipt_file.write_text(json.dumps(stored | {"deliverables": ordering}))
            assert client.get(url).status_code == 200
            for address in urls:
                assert client.get(address).json()["deliverables"] == [entry | dict(review_state="approved", available=True)]
        return
    if case == "unbound":
        path = f"results/{marker}.json"
        (run.workspace / path).write_text("{}")
        stored["deliverables"] = [wrong | {"path": path}]
        stored["validator_findings"][0]["location"] = path
        receipt_file.write_text(json.dumps(stored))
        for address in urls:
            public = client.get(address).json()
            assert public["deliverables"] == [] and public["unavailable_deliverables"] == 1
            assert path not in json.dumps(public)
        assert client.get(f"{root}/engine-runs/test-run/files/{path}").status_code == 404
        return
    document = client.get(receipt_url).json()
    assert (document["job_id"], document["min_cell"]) == ("test-run", 30)
    advisory = {"code": "flow_mismatch", "severity": "warning", "fix_hint": "Recount eligible flow."}
    finding = advisory | {"location": "results/result.json"}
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
        assert public["model"] == stored["model"] and "started" not in public and public["ended"] is None
        assert public["replication"] == {"reports": [], "incomplete": True}
        assert public["validator_findings"][0] == advisory
        assert canary not in json.dumps(public)
    for minimum in (2**53 - 1, 2**53):
        receipt_file.write_text(json.dumps(stored | {"engine_config": stored["engine_config"] | {"min_cell": minimum}}))
        for address in urls:
            assert client.get(address).json()["min_cell"] == (minimum if minimum < 2**53 else 10)
    receipt_file.write_text(json.dumps(stored))
    assert client.get(url).status_code == 404
    assert registered["sha256"] == sha256(b'{"status":"ok"}').hexdigest()
    (run.private_dir / STATE).write_text(grant)
    assert client.get(url).json() == {"status": "ok"}
    for address in urls:
        assert client.get(address).json()["deliverables"] == [entry | dict(review_state="approved", available=True)]
    assert client.get(f"{root}/engine-runs/test-run/files/tables/private.json").status_code == 404
    (run.workspace / "results/result.json").write_text('{"status":"modified"}', encoding="utf-8")
    assert client.get(f"{root}/engine-runs/test-run/files/results/result.json").status_code == 404
    for address in urls:
        public = client.get(address).json()
        assert public["deliverables"] == [] and public["unavailable_deliverables"] == 1
        assert public["validator_findings"][0] == advisory
    if os.name == "posix":
        result = run.workspace / "results/result.json"
        local = result.rename(tmp_path / "synthetic.json")
        for replace_file in (result.symlink_to, result.hardlink_to, lambda _: os.mkfifo(result)):
            replace_file(local)
            assert all(client.get(address).json()["deliverables"] == [] for address in urls)
            result.unlink()
    receipt_file.write_text('{"model_usage":')
    assert all(client.get(address).status_code == 404 for address in urls)
