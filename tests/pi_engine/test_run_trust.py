"""Synthetic launch, artifact and receipt-route contracts."""

import importlib
import json
import os

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from easyicu.pi_engine import run_trust, sandbox
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.receipts import RunReceipt, dispatch_recorded
from easyicu.pi_engine.workspace import EngineWorkspace
from easyicu.runtime.platform_compat import SecureDirectory
from easyicu.webserver.pi_copilot.service import PiCopilotService
from easyicu.webserver.routes import pi_copilot


@pytest.fixture
def run(tmp_path, monkeypatch):
    service = PiCopilotService(store_path=tmp_path / "copilot.json")
    service.workspace_root = tmp_path / "workspace"
    ctx = EngineWorkspace(service.workspace_root, "proj", "study").create_run("sess", "run-1", {"database": "miiv"}, EngineConfig(engine="pi"))
    monkeypatch.setattr(pi_copilot, "get_pi_copilot_service", lambda: service)
    monkeypatch.setenv("EASYICU_DEPLOYMENT", "desktop")
    monkeypatch.delenv("EASYICU_HOSTED", raising=False)
    app = FastAPI()
    app.include_router(pi_copilot.router)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield ctx, RunReceipt(ctx, {}, {"pe_results_record", "pe_sandbox_run_python"}), client


def _get(client, resource="receipt"):
    response = client.get(f"/api/copilot/pi/engine-runs/run-1/{resource}")
    assert response.status_code == 200
    return response.json()


@pytest.mark.parametrize("profile", ["desktop", "hosted", "server", "failed", "network", "writable", "writable_file"])
def test_launch_record_is_run_bound(run, monkeypatch, profile):
    ctx, receipt, client = run
    assert not any(_get(client)["trust"]["chips"].values())
    if profile == "hosted":
        monkeypatch.setenv("EASYICU_HOSTED", "1")
    if profile == "server":
        monkeypatch.delenv("EASYICU_DEPLOYMENT")
    command = sandbox._command
    table = ctx.workspace / "tables/synthetic.txt"
    table.write_text("Synthetic aggregate.\n")

    def build(*args):
        argv = command(*args)
        if profile == "network":
            argv.insert(3, "--share-net")
        if profile == "writable":
            index = argv.index(str(table)) - 1
            argv[index:index] = ["--bind", str(table.parent), str(table.parent)]
        if profile == "writable_file":
            argv[argv.index(str(table)) - 1] = "--bind"
        return argv

    if profile != "desktop":
        reply = (int(profile == "failed"), b'{"aggregates":{"overall":{"n":20}}}', b"")
        monkeypatch.setattr(sandbox, "_capture", lambda _: reply)
        monkeypatch.setattr(sandbox, "_command", build)
    result = dispatch_recorded("pe_sandbox_run_python", {"code": 'print(\'{"aggregates":{"overall":{"n":20}}}\')'}, ctx)
    receipt.record_tool("pe_sandbox_run_python", result)
    receipt.finish("done")
    assert result["status"] == ("error" if profile == "failed" else "ok")
    records = list((ctx.workspace / "receipts").glob("sandbox_launch*.json"))
    if profile == "failed":
        assert not records and not any(_get(client)["trust"]["chips"].values())
        return
    (path,) = records
    record = json.loads(path.read_bytes())
    read_only = profile not in {"writable", "writable_file"}
    assert record == dict(run_id="run-1", sandbox_used=True, network_unshared=profile != "network", data_read_only=read_only)
    assert _get(client)["trust"]["chips"] == dict(
        local_compute=None if profile in {"hosted", "server"} else True,
        network_off_during_analysis=profile != "network", read_only_data=read_only, spec_sha256=None,
    )
    for change in ({"run_id": "run-other"}, {"sandbox_used": 1}, {"network_unshared": []}):
        path.write_text(json.dumps(record | change))
        assert not any(_get(client)["trust"]["chips"].values())


def test_spec_is_bound_to_analysis_and_verified(run):
    ctx, _, client = run
    spec = dict(idea_id="first", discovery_db="miiv", population={}, covariates=[],
                exposure={"key": "age"}, outcome={"key": "height"},
                method={"tool": "pe_methods_linear", "arguments": {"table_path": "tables/synthetic.parquet",
                        "model": {"outcome": "height", "covariates": ["age"]}}})
    def freeze(idea):
        result = dispatch_recorded("pe_spec_freeze", spec | {"idea_id": idea}, ctx)
        assert result["status"] == "ok", result.get("error_code")
        return result["data"]["sha256"]

    digest = freeze("first")
    freeze("later")
    def sha():
        return _get(client)["trust"]["chips"]["spec_sha256"]

    assert sha() is None
    pd.DataFrame({"age": range(30, 70), "height": [150 + i % 19 for i in range(40)]}).to_parquet(ctx.workspace / "tables/synthetic.parquet")
    args = spec["method"]["arguments"] | {"idea_id": "first", "spec_hash": digest}
    assert dispatch_recorded("pe_methods_linear", args, ctx)["status"] == "ok"
    assert sha() == digest
    journal = ctx.workspace / "receipts/discovery.jsonl"
    original = journal.read_bytes()
    first, later = map(json.loads, original.splitlines())
    for invalid in (first | {"idea_id": None}, first | {"idea_id": "../first"},
                    first | {"timestamp": "2099-01-01T00:00:00+00:00"}, [first]):
        journal.write_text(json.dumps(invalid) + "\n" + json.dumps(later) + "\n")
        assert sha() is None
    journal.write_bytes(original + original)
    assert sha() is None
    journal.write_bytes(original)
    path = ctx.workspace / "results/specs/first.json"
    path.unlink()
    assert sha() is None
    path.write_text("{}")
    assert sha() is None


def test_optional_metadata_and_guarded_table_artifact(run, monkeypatch):
    ctx, receipt, client = run
    result = dispatch_recorded("pe_results_record", dict(question="Synthetic evidence", database="miiv",
        tables=[dict(id="overall", title="Synthetic", columns=["Value"], rows=[[{"html": "<em>canary</em>"}]])]), ctx)
    assert result["status"] == "ok" and result["guard"] == "passed"
    receipt.record_tool("pe_results_record", result)
    aggregate = json.loads((ctx.workspace / "results/result_tables.json").read_bytes())
    assert aggregate["tables"][0]["rows"] == [[{"html": "<em>canary</em>"}]]
    assert client.get("/api/copilot/pi/engine-runs/run-1/files/results/result_tables.json").status_code == 404
    path = ctx.workspace / "receipts/run_receipt.json"
    path.write_text(json.dumps(_get(client) | dict(spec_sha256="a" * 64, usage={"tokens": 24},
                    validator_findings=[{"code": []}], withheld={"draft": "missing"})))
    meter = ctx.workspace / "receipts/meter.json"
    launch = ctx.workspace / "receipts/sandbox_launch.local.json"
    for invalid in (b"", b"null", b"[]", b"{truncated", b'{"run_id":"run-1","run_id":"run-1"}'):
        launch.write_bytes(invalid)
        for cost in (b"0.000000001", b"1" + b"0" * 400):
            meter.write_bytes(b'{"cost_usd":' + cost + b"}")
            trust = _get(client)["trust"]
            assert set(trust) == {"chips"} and not any(trust["chips"].values())
    assert not any(run_trust.read_run_trust(None)["chips"].values())
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    importlib.reload(run_trust)
    assert _get(client)["run_id"] == "run-1"


@pytest.mark.skipif(os.name != "posix", reason="POSIX ancestor swap and FIFO")
def test_pinned_artifact_rejects_links_special_files_and_swap(run, tmp_path, monkeypatch):
    ctx, _, client = run
    path = ctx.workspace / "receipts/sandbox_launch.local.json"
    receipts = path.parent
    outside = tmp_path / "outside"
    outside.mkdir()
    (other := outside / path.name).write_text(json.dumps(dict(run_id="run-1", sandbox_used=True, network_unshared=True, data_read_only=True)))
    for make in (lambda: path.symlink_to(other), lambda: os.link(other, path), lambda: os.mkfifo(path)):
        make()
        assert not any(_get(client)["trust"]["chips"].values())
        path.unlink()
    with path.open("wb") as stream:
        stream.truncate((4 << 20) + 1)
    assert not any(_get(client)["trust"]["chips"].values())
    opener = SecureDirectory.open
    def swap(directory, name, *args):
        if name == path.name:
            receipts.rename(receipts.with_name("saved"))
            receipts.symlink_to(outside)
        return opener(directory, name, *args)
    monkeypatch.setattr(SecureDirectory, "open", swap)
    assert not any(_get(client)["trust"]["chips"].values())
    assert receipts.is_symlink()
