import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.receipts import RunReceipt
from easyicu.pi_engine.workspace import EngineWorkspace
from easyicu.webserver.pi_copilot.service import PiCopilotService
from easyicu.webserver.routes import pi_copilot


@pytest.mark.parametrize(
    ("case", "filename", "headers", "status"),
    [
        ("valid", "summary.csv", {"Origin": "http://testserver"}, 200),
        ("direct", "summary.csv", {}, 200),
        ("oversize", "summary.csv", {}, 413),
        ("extension", "summary.html", {}, 422),
        ("filename", "bad name.csv", {}, 422),
        ("digest", "summary.csv", {}, 404),
        ("origin", "summary.csv", {"Origin": "https://example.org"}, 403),
        ("navigation", "summary.csv", {"Sec-Fetch-Site": "cross-site"}, 403),
    ],
)
def test_engine_download(tmp_path, monkeypatch, case, filename, headers, status):
    service = PiCopilotService(store_path=tmp_path / "projects.json")
    service.workspace_root = tmp_path / "workspaces"
    engine = EngineWorkspace(service.workspace_root, "project", "study")
    run = engine.create_run("session", "csv-test", {}, EngineConfig())
    relative = f"results/{filename}"
    path = run.workspace / relative
    body = b"column\n".ljust((1 << 20) + (case == "oversize"), b"x")
    path.write_bytes(body)
    receipt = RunReceipt(run, {}, {"pe_results_write"})
    tool = {"status": "ok", "guard": "passed", "files": [relative]}
    receipt.record_tool("pe_results_write", tool)
    receipt.finish("done")
    if case == "digest":
        path.write_bytes(body.replace(b"x", b"y"))
    monkeypatch.setattr(pi_copilot, "get_pi_copilot_service", lambda: service)
    app = FastAPI()
    app.include_router(pi_copilot.router)
    url = f"/api/copilot/pi/engine-runs/csv-test/files/{relative}"
    with TestClient(app) as client:
        response = client.get(url, headers=headers)
    assert response.status_code == status
    if status == 200:
        assert response.content == body
        actual = response.headers
        assert actual["content-type"] == "text/csv; charset=utf-8"
        disposition = "attachment; filename*=UTF-8''summary.csv"
        assert actual["content-disposition"] == disposition
        assert actual["content-security-policy"] == "sandbox"
        assert actual["cache-control"] == "no-store"
        assert actual["x-content-type-options"] == "nosniff"
