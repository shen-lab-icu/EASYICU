"""Hosted Pi state adoption uses only records emitted by the v0.1.9 writer."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from easyicu.pi_engine import readiness, state_upgrade
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.receipts import (
    RECEIPT_FILE,
    RunReceipt,
    dispatch_recorded,
    record_analysis,
)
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
ARCHIVE_URL = REVIEW_URL.removesuffix("/review")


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


@pytest.mark.parametrize("label", ["", " ", "Clinical review option"])
def test_release_questionnaire_string_labels_keep_the_archive_visible(
    archived_run, label
):
    run, client = archived_run
    receipt = release_receipt(run.run_id)
    confirmation = receipt["confirmations"][0]
    confirmation.pop("payload")
    confirmation.pop("auto_accepted")
    confirmation.update(
        point="custom", answers=[dict(id="choice", value="continue", label=label)]
    )
    write_record(run.workspace / RECEIPT_FILE, receipt)
    assert client.get(LIST_URL, params=PROJECT).json()[0]["upgrade_state"] == REQUIRED


@pytest.fixture
def release_analysis_journal():
    path = "tables/synthetic.parquet"
    build = {"name": "synthetic", "concepts": [{"key": "age"}]}
    model = {
        "group_by": "group",
        "group_levels": ["usual care", "follow-up"],
        "variables": [{"column": "age"}],
    }
    arguments = {"model": model, "table_path": path}
    table = dict(id="table_one", title="Baseline", columns=["Measure"], rows=[])
    describe = {
        "tool": "pe_methods_describe",
        "arguments": arguments,
        "effective_arguments": dict(arguments, model=dict(model, missing_group="fail")),
        "table": build,
        "database": "eicu_demo",
        "builder_definition_count": 0,
        "recorded_at": STAMP,
        "estimates": [],
        "tables": [table],
    }
    # A rebuild can replace the registry entry without changing the earlier method record.
    return {
        "tables": {path: build | {"outcomes": ["synthetic_outcome"]}},
        "analyses": [
            describe,
            {"tool": "pe_sandbox_run_python", "files": ["figures/summary.png"]},
        ],
    }


def test_release_journal_preserves_prior_builds_and_sandbox_records(
    archived_run, release_analysis_journal
):
    run, client = archived_run
    write_record(run.workspace / JOURNAL, release_analysis_journal)
    assert client.get(REVIEW_URL, params=PROJECT).json()["error_code"] == REQUIRED


@pytest.mark.parametrize(
    "record",
    [
        "table value",
        "table path",
        "truncated method",
        "arguments",
        "effective_arguments",
        "table",
        "builder_definition_count",
        "estimates",
        "tables",
        "sandbox files",
        "sandbox script",
    ],
)
def test_invalid_release_journal_records_return_refusal_before_proof(
    archived_run, release_analysis_journal, record
):
    run, client = archived_run
    journal = release_analysis_journal
    path = "tables/synthetic.parquet"
    if record == "table value":
        journal["tables"][path] = []
    elif record == "table path":
        journal["tables"]["tables/other.parquet"] = journal["tables"].pop(path)
    elif record == "truncated method":
        journal["analyses"][0] = {"tool": "pe_methods_describe"}
    elif record == "sandbox files":
        journal["analyses"][1]["files"] = ["results/summary.json"]
    elif record == "sandbox script":
        journal["analyses"][1]["sandbox_script"] = "results/summary.json"
    else:
        journal["analyses"][0][record] = {}
    write_record(run.workspace / JOURNAL, journal)
    assert client.get(REVIEW_URL, params=PROJECT).json() == {"error_code": INVALID}
    assert not (run.private_dir / "state_upgrade.json").exists()


@pytest.mark.parametrize("missing", [False, True], ids=["truncated", "missing"])
def test_unreadable_archive_receipt_returns_upgrade_refusal_from_review_and_download(
    archived_run, missing
):
    run, client = archived_run
    receipt = run.workspace / RECEIPT_FILE
    if missing:
        receipt.unlink()
    else:
        receipt.write_bytes(b"{")
    assert client.get(REVIEW_URL, params=PROJECT).json() == {"error_code": INVALID}
    response = client.get(f"{ARCHIVE_URL}/files/manuscript/manuscript.md")
    assert response.status_code == 404
    assert response.json()["detail"]["error"] == INVALID


def test_approved_archive_delivers_only_the_registered_manuscript_bytes(archived_run):
    run, client = archived_run
    name = "manuscript/manuscript.md"
    body = b"# Synthetic manuscript\n\nAggregate analysis summary.\n"
    file = run.workspace / name
    file.write_bytes(body)
    receipt = release_receipt(run.run_id)
    receipt["deliverables"] = [
        dict(path=name, sha256=sha256(body).hexdigest(), bytes=len(body))
    ]
    write_record(run.workspace / RECEIPT_FILE, receipt)
    download = f"{ARCHIVE_URL}/files/{name}"
    card = client.get(REVIEW_URL, params=PROJECT).json()
    assert card["error_code"] == REQUIRED
    assert client.get(download).json()["detail"]["error"] == REQUIRED
    decision = {"action": "confirm", "digest": card["digest"]}
    assert client.post(REVIEW_URL, params=PROJECT, json=decision).json() == APPROVED
    response = client.get(download)
    assert response.status_code == 200
    assert response.content == body
    projected = client.get(f"{ARCHIVE_URL}/receipt", params=PROJECT).json()
    assert projected["deliverables"] == [
        dict(path=name, bytes=len(body), available=True, review_state="approved")
    ]
    file.write_bytes(body + b"Changed.\n")
    assert client.get(download).status_code == 404


@pytest.mark.parametrize(
    "column_field", ["concepts", "outcomes"], ids=["concept-key", "outcome-key"]
)
def test_archive_table_build_requires_native_column_keys(archived_run, column_field):
    run, client = archived_run
    build = {"name": "synthetic", column_field: [{}]}
    write_record(
        run.workspace / JOURNAL,
        {"tables": {"tables/synthetic.parquet": build}, "analyses": []},
    )
    assert client.get(REVIEW_URL, params=PROJECT).json() == {"error_code": INVALID}
    assert not (run.private_dir / "state_upgrade.json").exists()


@pytest.mark.parametrize("argument_field", ["arguments", "effective_arguments", "both"])
def test_archive_descriptive_records_require_native_method_parameters(
    archived_run, release_analysis_journal, argument_field
):
    run, client = archived_run
    describe = release_analysis_journal["analyses"][0]
    fields = (
        ("arguments", "effective_arguments")
        if argument_field == "both"
        else (argument_field,)
    )
    for field in fields:
        describe[field] = describe[field] | {"model": {}}
    write_record(run.workspace / JOURNAL, release_analysis_journal)
    assert client.get(REVIEW_URL, params=PROJECT).json() == {"error_code": INVALID}
    assert not (run.private_dir / "state_upgrade.json").exists()


@pytest.mark.parametrize(
    ("journal_field", "invalid_value"),
    [
        ("advisory_methods", None),
        ("advisory_methods", ["pe_methods_missing_data"] * 2),
        (
            "advisory_methods",
            ["pe_methods_multiple_testing", "pe_methods_missing_data"],
        ),
        (
            "advisory_bindings",
            [{"tool": "pe_methods_missing_data", "endpoint_id": " "}],
        ),
        ("builder_definitions", 42),
        ("builder_definitions", [{"path": "tables/synthetic.parquet"}]),
        ("concept_definitions", {"age": None}),
        ("failed_builds", [{}]),
        ("unknown_field", []),
    ],
)
def test_archive_journal_requires_release_metadata(
    archived_run, journal_field, invalid_value
):
    run, client = archived_run
    journal = {"tables": {}, "analyses": [], journal_field: invalid_value}
    write_record(run.workspace / JOURNAL, journal)
    assert client.get(REVIEW_URL, params=PROJECT).json() == {"error_code": INVALID}
    assert not (run.private_dir / "state_upgrade.json").exists()


def test_archive_accepts_writer_descriptive_arguments_without_inference_fields(
    archived_run, release_analysis_journal
):
    run, client = archived_run
    describe = release_analysis_journal["analyses"][0]
    record_analysis(
        run,
        describe["tool"],
        describe["arguments"],
        {"status": "ok", "guard": "passed", "data": {"tables": describe["tables"]}},
    )
    journal = json.loads((run.workspace / JOURNAL).read_bytes())
    effective = journal["analyses"][0]["effective_arguments"]["model"]
    assert "p_values_required" not in effective
    assert "test" not in effective["variables"][0]
    assert client.get(REVIEW_URL, params=PROJECT).json()["error_code"] == REQUIRED


def test_archive_lists_linear_fit_with_guarded_counts(archived_run):
    run, client = archived_run
    run = replace(run, config=EngineConfig(engine="pi", min_cell=13, round_to=10))
    marker = run.private_dir / RUN_ENGINE_FILE
    marker.write_text("pi")
    table = "tables/synthetic.parquet"
    treatment = list(range(13))
    pd.DataFrame(
        dict(treatment=treatment, response=[x + x % 3 for x in treatment])
    ).to_parquet(run.workspace / table)
    RunReceipt(run, {}, ()).finish("done")
    model = dict(outcome="response", covariates=["treatment"])
    result = dispatch_recorded(
        "pe_methods_linear", dict(table_path=table, model=model), run
    )
    assert result["data"]["estimates"][0]["n"] == "<13"
    marker.unlink()
    assert client.get(LIST_URL, params=PROJECT).json()[0]["upgrade_state"] == REQUIRED
    assert client.get(REVIEW_URL, params=PROJECT).json()["error_code"] == REQUIRED


@pytest.mark.parametrize(
    ("events", "counts"), [(12, ("suppressed", "<13")), (13, (20, 10))]
)
def test_archive_validates_guarded_estimate_without_rewriting_counts(
    archived_run, events, counts
):
    run, client = archived_run
    run = replace(run, config=EngineConfig(engine="pi", min_cell=13, round_to=10))
    RunReceipt(run, {}, ()).finish("done")
    coordinates = dict(
        id="fit_response", model_id="fit", label="Response", measure="OR"
    )
    counts_and_status = dict(n=20, events=events, method="Logistic", status="delivered")
    estimate = coordinates | counts_and_status
    data = dict(n=40, estimates=[estimate], tables=[])
    safe, guard = guard_output({"status": "ok", "data": data}, run)
    assert tuple(safe["data"]["estimates"][0][key] for key in ("n", "events")) == counts
    model = dict(outcome="response", covariates=["treatment"])
    arguments = dict(table_path="tables/synthetic.parquet", model=model)
    record_analysis(run, "pe_methods_logistic", arguments, safe | {"guard": guard})
    path = run.workspace / JOURNAL
    original = path.read_bytes()
    if events == 12:
        path.write_bytes(original.replace(b'"<13"', b'"<12"'))
        assert state_upgrade.inspect(run.workspace) == {"error_code": INVALID}
        path.write_bytes(original)
    assert client.get(REVIEW_URL, params=PROJECT).json()["error_code"] == REQUIRED
    assert path.read_bytes() == original


def test_archive_downloads_registered_readiness_with_matching_bytes(archived_run):
    run, client = archived_run
    tool = "pe_validators_flow"
    result = dict(status="ok", guard="passed", data={}, files=[])
    receipt = RunReceipt(run, {}, {tool})
    receipt.record_tool(tool, readiness.record_readiness(tool, run, lambda: result))
    receipt.finish("done")
    path = run.workspace / readiness.READINESS_FILE
    download = f"{ARCHIVE_URL}/files/{readiness.READINESS_FILE}"
    response = client.get(download)
    assert response.status_code == 200 and response.content == path.read_bytes()
    path.write_bytes(b" " + response.content)
    assert client.get(download).status_code == 404


def test_archive_lists_sandbox_run_with_only_its_script(archived_run):
    run, client = archived_run
    script = f"code/sandbox-{'a' * 32}/analysis.py"
    result = dict(status="ok", guard="passed", files=[script])
    record_analysis(run, "pe_sandbox_run_python", {}, result)
    assert client.get(LIST_URL, params=PROJECT).json()[0]["upgrade_state"] == REQUIRED


@pytest.mark.parametrize(
    "name",
    [
        JOURNAL,
        "receipts/advisory_review.json",
        "manuscript/sections.json",
        "results/replay_deviation.json",
    ],
)
def test_archive_internal_records_stay_unavailable_with_matching_digests(
    archived_run, name
):
    run, client = archived_run
    path = run.workspace / name
    if name != JOURNAL:
        write_record(path, {})
    body = path.read_bytes()
    receipt = release_receipt(run.run_id)
    receipt["deliverables"] = [
        dict(path=name, sha256=sha256(body).hexdigest(), bytes=len(body))
    ]
    write_record(run.workspace / RECEIPT_FILE, receipt)
    card = client.get(REVIEW_URL, params=PROJECT).json()
    decision = {"action": "confirm", "digest": card.get("digest", "0" * 64)}
    confirmed = client.post(REVIEW_URL, params=PROJECT, json=decision).json()
    assert client.get(f"{ARCHIVE_URL}/files/{name}").status_code == 404
    assert card == confirmed == {"error_code": INVALID}
    assert not (run.private_dir / "state_upgrade_approved").exists()
