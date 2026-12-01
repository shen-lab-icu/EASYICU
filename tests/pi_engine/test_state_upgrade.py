"""Hosted Pi state adoption uses only records emitted by the v0.1.9 writer."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from easyicu.pi_engine import state_upgrade
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.receipts import RECEIPT_FILE, RunReceipt, dispatch_recorded
from easyicu.pi_engine.workspace import RUN_ENGINE_FILE, EngineWorkspace
from easyicu.webserver.pi_copilot.service import PiCopilotService
from easyicu.webserver.routes import pi_copilot

PROJECT = {"project_id": "project"}
SOURCE = {"database": "eicu_demo", "format": "parquet"}
STAMP = "2026-01-19T10:00:00+00:00"
JOURNAL = "receipts/analysis_calls.json"
REVIEW_URL = "/api/copilot/pi/engine-runs/archived-run/review"
REQUIRED = "pi_state_upgrade_review_required"
INVALID = "pi_state_upgrade_invalid"
APPROVED = {"error_code": None}
LIST_URL = "/api/copilot/pi/engine-runs"


def release_receipt(run_id):
    return {
        "run_id": run_id,
        "job_id": run_id,
        "engine_config": {
            "engine": "pi",
            **dict.fromkeys(
                ("disabled_tool_groups", "disabled_tools", "disabled_skills"), []
            ),
            **dict.fromkeys(
                ("raw_tables_mode", "subagents", "allow_external_figure_upload"), False
            ),
            "min_cell": 10,
            "round_to": 10,
        },
        "model": {"id": "synthetic"},
        "started": STAMP,
        "ended": STAMP,
        "status": "done",
        "tools_called": [
            {
                "tool": "pe_data_sources",
                "ts": STAMP,
                "guard_status": "passed",
            }
        ],
        "deliverables": [],
        "validator_findings": [],
        "confirmations": [
            {
                "point": "data_source",
                "confirmed_by": "system",
                "mode": "headless_auto_accept",
                "ts": 1768816800,
                "auto_accepted": True,
                "payload": {"databases": ["eicu_demo"]},
                "answers": [
                    {"id": "databases", "value": "eicu_demo", "label": "eICU demo"}
                ],
            }
        ],
    }


def write_record(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def archived_run(tmp_path, monkeypatch):
    service = PiCopilotService(store_path=tmp_path / "copilot.json")
    service.workspace_root = tmp_path / "workspace"
    service.project_store.bind("project", "study")
    service.project_store.bind("other-project", "other-study")
    run = EngineWorkspace(service.workspace_root, "project", "study").create_run(
        "session", "archived-run", SOURCE, EngineConfig(engine="pi")
    )
    (run.private_dir / RUN_ENGINE_FILE).unlink()
    write_record(run.workspace / RECEIPT_FILE, release_receipt(run.run_id))
    write_record(run.workspace / JOURNAL, {"tables": {}, "analyses": []})
    monkeypatch.setattr(pi_copilot, "get_pi_copilot_service", lambda: service)
    app = FastAPI()
    app.include_router(pi_copilot.router)
    with TestClient(app, headers={"Origin": "http://testserver"}) as client:
        yield run, client
    service.close()


def test_archive_view_writes_one_immutable_proof_per_release_record(archived_run):
    run, client = archived_run
    receipt = run.workspace / RECEIPT_FILE
    original = receipt.read_bytes()
    listed = client.get(LIST_URL, params=PROJECT)
    assert listed.json()[0]["upgrade_state"] == REQUIRED
    archive = REVIEW_URL.removesuffix("review")
    assert client.get(f"{archive}receipt", params=PROJECT).json()["status"] == "done"
    export = client.get(f"{archive}files/results/summary.json")
    assert export.json()["detail"]["error"] == REQUIRED
    proof = run.private_dir / "state_upgrade.json"
    proofs = json.loads(proof.read_bytes())
    assert set(proofs) == {RECEIPT_FILE, JOURNAL, RECEIPT_FILE + "#confirmations/0"}
    canonical = json.dumps(release_receipt(run.run_id), sort_keys=True).encode()
    assert proofs[RECEIPT_FILE] == {
        "source_format": "v0.1.9-unsealed",
        "schema_version": 1,
        "adopted_sha256": sha256(canonical).hexdigest(),
    }
    initial_inode = proof.stat().st_ino
    with ThreadPoolExecutor(max_workers=3) as readers:
        cards = list(readers.map(state_upgrade.inspect, [run.workspace] * 3))
    assert cards[0] == cards[1] == cards[2]
    assert proof.stat().st_ino == initial_inode
    assert receipt.read_bytes() == original


def test_archived_run_requires_project_review_before_resume_replay_and_export(
    archived_run,
):
    run, client = archived_run
    replay = replace(run, run_id="replay", session_id="replay", private_dir=None)
    assert dispatch_recorded("pe_export_package", {}, run)["error_code"] == REQUIRED
    refused = dispatch_recorded("pe_data_sources", {}, replay)
    assert refused["error_code"] == REQUIRED
    assert refused["guard"] == "blocked"
    assert not run.guard_log.exists()
    with pytest.raises(ValueError, match=REQUIRED):
        RunReceipt(run, {}, (), reopen=True)
    card = client.get(REVIEW_URL, params=PROJECT).json()
    assert card["error_code"] == REQUIRED
    decision = {"action": "confirm", "digest": card["digest"]}
    other = client.post(
        REVIEW_URL, params={"project_id": "other-project"}, json=decision
    )
    assert other.json()["error_code"] is not None
    for wrong in (
        {},
        {"action": "confirm"},
        decision | {"digest": "0" * 64},
        decision | {"extra": True},
    ):
        response = client.post(REVIEW_URL, params=PROJECT, json=wrong)
        assert response.json()["error_code"] == REQUIRED
    assert client.post(REVIEW_URL, params=PROJECT, json=decision).json() == APPROVED
    assert dispatch_recorded("pe_data_sources", {}, replay)["status"] == "ok"


@pytest.mark.parametrize(
    "record",
    [
        None,
        b"",
        b"null",
        b"{",
        b'{"status":"done","status":"done"}',
        {"schema_version": 2},
        {"started": " "},
        {"job_id": "other-run"},
        {"status": "paused"},
        {"tools_called": [{}]},
        {"confirmations": [{"point": "export"}]},
        {
            "deliverables": [
                {"path": "results/summary.json", "sha256": "0" * 64, "bytes": 1}
            ]
            * 2
        },
    ],
)
def test_invalid_archive_receipts_return_typed_refusal_without_proof(
    archived_run, record
):
    run, client = archived_run
    receipt = run.workspace / RECEIPT_FILE
    if record is None:
        receipt.unlink()
    elif isinstance(record, bytes):
        receipt.write_bytes(record)
    else:
        write_record(receipt, release_receipt(run.run_id) | record)
    assert client.get(REVIEW_URL, params=PROJECT).json() == {"error_code": INVALID}
    assert client.get(LIST_URL, params=PROJECT).json() == []
    assert dispatch_recorded("pe_data_sources", {}, run)["error_code"] == INVALID
    assert not (run.private_dir / "state_upgrade.json").exists()


@pytest.mark.parametrize(
    "change", ["journal", "new-analysis", "proof", "approval", "missing-proof"]
)
def test_archive_reuse_rejects_drift_from_the_reviewed_proof(archived_run, change):
    run, client = archived_run
    digest = client.get(REVIEW_URL, params=PROJECT).json()["digest"]
    decision = {"action": "confirm", "digest": digest}
    assert client.post(REVIEW_URL, params=PROJECT, json=decision).json() == APPROVED
    proof = run.private_dir / "state_upgrade.json"
    journal = run.workspace / JOURNAL
    if change == "missing-proof":
        proof.unlink()
    else:
        path, value = {
            "journal": (journal, "{"),
            "new-analysis": (
                journal,
                '{"tables":{},"analyses":[{"tool":"pe_sandbox_run_python"}]}',
            ),
            "proof": (proof, "{}"),
            "approval": (run.private_dir / "state_upgrade_approved", "0" * 64),
        }[change]
        path.write_text(value, encoding="utf-8")
    assert dispatch_recorded("pe_data_sources", {}, run)["error_code"] == INVALID


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "fifo"])
def test_adoption_reads_only_regular_anchored_archive_records(
    archived_run, tmp_path, kind
):
    run, client = archived_run
    receipt = run.workspace / RECEIPT_FILE
    target = tmp_path / "synthetic-receipt.json"
    receipt.rename(target)
    if kind == "symlink":
        receipt.symlink_to(target)
    elif kind == "hardlink":
        os.link(target, receipt)
    else:
        os.mkfifo(receipt)
    assert client.get(REVIEW_URL, params=PROJECT).json() == {"error_code": INVALID}
    assert not (run.private_dir / "state_upgrade.json").exists()


def test_current_hosted_records_keep_native_dispatch_without_an_upgrade(tmp_path):
    workspace = EngineWorkspace(tmp_path, "project", "study")
    run = workspace.create_run(
        "session", "current-run", SOURCE, EngineConfig(engine="pi")
    )
    RunReceipt(run, {"id": "synthetic"}, ()).finish("done")
    path = run.workspace / RECEIPT_FILE
    original = path.read_bytes()
    assert dispatch_recorded("pe_data_sources", {}, run)["status"] == "ok"
    assert path.read_bytes() == original
    assert not (run.private_dir / "state_upgrade.json").exists()
