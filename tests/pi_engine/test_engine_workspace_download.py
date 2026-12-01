import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.receipts import RECEIPT_FILE, RunReceipt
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
        ("receipt-missing", "summary.csv", {}, 404),
        ("receipt-null", "summary.csv", {}, 404),
        ("receipt-empty", "summary.csv", {}, 404),
        ("receipt-truncated", "summary.csv", {}, 404),
        ("receipt-partial", "summary.csv", {}, 404),
        ("origin", "summary.csv", {"Origin": "https://example.org"}, 403),
        ("navigation", "summary.csv", {"Sec-Fetch-Site": "cross-site"}, 403),
        ("allowed-site", "summary.csv", {"Sec-Fetch-Site": "SaMe-OrIGin"}, 200),
        ("boundary", "summary.csv", {"Sec-Fetch-Site": "none"}, 200),
        ("site", "summary.csv", {"Sec-Fetch-Site": "Cross-Site"}, 403),
        ("site", "summary.csv", {"Sec-Fetch-Site": "SAME-SITE"}, 403),
        ("site", "summary.csv", {"Sec-Fetch-Site": "unexpected"}, 403),
        ("site", "summary.csv", {"Sec-Fetch-Site": ""}, 403),
        ("duplicate-site", "summary.csv", {}, 403),
        ("duplicate-origin", "summary.csv", {}, 403),
        ("blank-origin", "summary.csv", {"Origin": ""}, 403),
        ("invalid-utf8", "summary.csv", {}, 404),
        ("nul", "nul.csv", {}, 404),
        ("empty", "empty.csv", {}, 404),
        ("row-level", "row_level.csv", {}, 404),
        ("small-cell", "summary.csv", {}, 404),
        ("uppercase-csv", "SUMMARY.CSV", {}, 422),
        ("snapshot", "summary.csv", {}, 200),
        ("hardlink", "summary.csv", {}, 404),
        ("long-run", "summary.csv", {}, 422),
        ("blank-run", "summary.csv", {}, 422),
    ],
)
def test_engine_download(tmp_path, monkeypatch, case, filename, headers, status):
    service = PiCopilotService(store_path=tmp_path / "projects.json")
    service.workspace_root = tmp_path / "workspaces"
    engine = EngineWorkspace(service.workspace_root, "project", "study")
    run = engine.create_run("session", "csv-test", {}, EngineConfig())
    relative = f"results/{filename}"
    path = run.workspace / relative
    body = {
        "invalid-utf8": b"group,n\n\xff,20\n",
        "nul": b"group,n\nA,\x00\n",
        "empty": b"",
        "row-level": b"subject_id,n\nSYN-001,20\n",
        "small-cell": b"group,n\nA,1\n",
    }.get(case, b"group,group-size\nControl arm,20\n")
    if case in {"boundary", "oversize"}:
        size = (1 << 20) + (case == "oversize")
        row = b"Control arm,20".ljust(65535) + b"\n"
        body += row * 15 + row[: size - len(body) - 15 * len(row) - 1] + b"\n"
    path.write_bytes(body)
    receipt = RunReceipt(run, {}, {"pe_results_write"})
    tool = {"status": "ok", "guard": "passed", "files": [relative]}
    receipt.record_tool("pe_results_write", tool)
    receipt.finish("done")
    receipt_path = run.workspace / RECEIPT_FILE
    invalid_receipt = {
        "receipt-null": b"null",
        "receipt-empty": b"{}",
        "receipt-truncated": b"{",
        "receipt-partial": b'{"deliverables": [{}]}',
    }
    if case in invalid_receipt:
        receipt_path.write_bytes(invalid_receipt[case])
    if case == "receipt-missing":
        receipt_path.unlink()
    if case == "digest":
        path.write_bytes(body.replace(b"Control", b"Changed"))
    if case == "snapshot":
        open_download = service.engine_run_file

        def change_after_check(*args):
            checked = open_download(*args)
            replacement = path.with_suffix(".new")
            replacement.write_bytes(b"group,n\nSubstitute,30\n")
            replacement.replace(path)
            return checked

        monkeypatch.setattr(service, "engine_run_file", change_after_check)
    if case == "hardlink":
        os.link(path, tmp_path / "linked.csv")
    monkeypatch.setattr(pi_copilot, "get_pi_copilot_service", lambda: service)
    app = FastAPI()
    app.include_router(pi_copilot.router)
    run_id = {"long-run": "a" * 200, "blank-run": "   "}.get(case, "csv-test")
    url = f"/api/copilot/pi/engine-runs/{run_id}/files/{relative}"
    if case == "duplicate-site":
        headers = [("Sec-Fetch-Site", "same-origin"), ("Sec-Fetch-Site", "cross-site")]
    if case == "duplicate-origin":
        headers = [("Origin", "http://testserver"), ("Origin", "https://evil.example")]
    with TestClient(app) as client:
        response = client.get(url, headers=headers)
        if case == "duplicate-origin":
            legacy = client.post(
                "/api/copilot/pi/projects/project/workspace/download-csv",
                headers=headers,
            )
            assert legacy.status_code == 403
    assert response.status_code == status
    if status == 200:
        assert response.content == body
        actual = response.headers
        assert actual["content-type"] == "text/csv; charset=utf-8"
        disposition = "attachment; filename*=UTF-8''summary.csv"
        assert actual["content-disposition"] == disposition
        assert actual["content-security-policy"] == "sandbox; default-src 'none'"
        assert actual["cache-control"] == "no-store"
        assert actual["x-content-type-options"] == "nosniff"
