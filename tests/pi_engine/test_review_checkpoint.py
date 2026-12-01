"""Synthetic native PI checkpoint, operator restart and refusal contracts."""

import json
import os
from dataclasses import replace

import pandas as pd
import pytest
from test_m1c_results import COMPLETE_MANUSCRIPT  # train41 disclosure checks need full sections

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine import review_checkpoint
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.pi_engine.reproducible_project import ARCHIVE
from easyicu.pi_engine.review_checkpoint import REFUSED, REQUIRED, STATE, pending, transact
from easyicu.pi_engine.tools_data import SnapshotEntry, input_hashes
from easyicu.pi_engine.tools_results import _EXPORT_RECEIPT, _EXPORT_RESULTS
from easyicu.research_agent.canonical_json import canonical_sha256

BUILD = "pe_data_build_table"
EXPORT = "pe_export_package"
ARGS = {"name": "review", "population": {"age_min": 40}, "concepts": [{"key": "age"}]}


@pytest.fixture
def context(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir(mode=0o700)
    pd.DataFrame(
        {"patientunitstayid": range(100, 144), "age": range(36, 80)}
    ).to_parquet(source / "patient.parquet", index=False)
    entry = SnapshotEntry(
        snapshot_id="review-synthetic",
        database="eicu",
        release="synthetic",
        restriction="synthetic",
        role="evolve",
        path=str(source),
        manifest=input_hashes(source),
    )
    registry = tmp_path / "snapshots.json"
    registry.write_text(json.dumps([entry.model_dump()]))
    registry.chmod(0o600)
    monkeypatch.setenv("PI_ENGINE_SNAPSHOT_REGISTRY", str(registry))
    monkeypatch.setenv("PI_ENGINE_BASELINE_ROOT", str(tmp_path / "baseline"))
    work = tmp_path / "work"
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    work.mkdir(mode=0o700)
    return ToolContext(
        "pi-synthetic-review",
        "synthetic-review",
        work,
        {
            "database": "eicu",
            "path": str(source),
            "format": "parquet",
            "binding": "evaluator_snapshot",
            "snapshot_id": entry.snapshot_id,
            "registry_entry_sha256": canonical_sha256(entry.model_dump()),
        },
        EngineConfig(engine="pi"),
        work / "guard_log.jsonl",
        private_dir=private,
        review_mode="interactive",
    )


def decide(ctx, decision):
    return {"code": transact(ctx, decision=decision).get("error_code")}


def confirm(ctx, digest):
    return decide(ctx, {"action": "confirm", "digest": digest})


def pause(ctx, tool=BUILD, args=ARGS):
    result = dispatch_recorded(tool, args, ctx)
    assert result.get("error_code") == REQUIRED
    assert result["guard"] == "passed"
    return pending(ctx.private_dir)


def flow_totals(card):
    return [row[3] for row in card["flow"]["rows"] if type(row[3]) is int]


def test_edit_changes_digest_and_reopens_exact_build(context):
    table = context.workspace / "tables/review.parquet"
    first = pause(context)
    assert not table.exists()
    assert first["kind"] == "cohort"
    assert any(item.startswith("age@") for item in first["definition"])
    assert first["tool"] == BUILD
    assert first["flow"]["rows"][1][2] == "<10"
    assert all(value % 10 == 0 for value in flow_totals(first))
    assert "patientunitstayid" not in json.dumps(first)
    assert confirm(context, "b" * 64) == {"code": REFUSED}
    assert decide(
        context,
        {
            "action": "edit",
            "digest": first["digest"],
            "changes": {"population": {"age_min": 60}},
        },
    ) == {"code": REQUIRED}
    amended = pending(context.private_dir)
    assert amended["digest"] != first["digest"]
    assert amended["eligibility"]["age_min_years"] == 60
    assert flow_totals(amended) != flow_totals(first)
    assert confirm(context, first["digest"]) == {"code": REFUSED}
    assert not table.exists()
    assert decide(replace(context), {"action": "confirm", "digest": amended["digest"]}) == {
        "code": None
    }
    assert table.is_file()
    assert pending(context.private_dir) is None
    assert confirm(context, amended["digest"]) == {"code": REFUSED}


def test_expired_and_other_workspace_approval_refused(context, monkeypatch):
    first = pause(context)
    other = context.private_dir.parent / "other"
    other.mkdir()
    (other / STATE).write_bytes((context.private_dir / STATE).read_bytes())
    assert decide(replace(context, private_dir=other), {"action": "confirm", "digest": first["digest"]}) == {
        "code": REFUSED
    }
    later = review_checkpoint.time() + 86401
    monkeypatch.setattr(review_checkpoint, "time", lambda: later)
    assert confirm(context, first["digest"]) == {"code": REFUSED}
    assert not (context.workspace / "tables/review.parquet").exists()


def test_first_dispatch_provisions_private_review_storage(context):
    context.private_dir.rmdir()
    invalid = dispatch_recorded("pe_concepts_get", {}, context)
    assert invalid["error_code"] == "pe_invalid_arguments"
    assert pause(context)["kind"] == "cohort"


def test_explicit_protocol_freeze_uses_eligibility_preview(context):
    proposal = {
        "idea_id": "review",
        "discovery_db": "eicu",
        "population": {"age_min": 40},
        "outcome": {"key": "age"},
        "covariates": [],
        "kind": "descriptive",
        "question": "Age in the synthetic cohort",
        "method": {
            "tool": "pe_methods_describe",
            "arguments": {
                "table_path": "tables/review.parquet",
                "model": {
                    "group_by": "age",
                    "group_levels": [40, 60],
                    "variables": [{"column": "age"}],
                },
            },
        },
    }
    first = pause(context, "pe_spec_freeze", proposal)
    frozen = context.workspace / "results/specs/review.json"
    assert first["kind"] == "cohort" and first["flow"]["rows"]
    assert not frozen.exists()
    assert confirm(context, first["digest"]) == {"code": None}
    assert frozen.is_file()


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"action": "confirm"},
        {"action": "confirm", "digest": ""},
        {"action": "confirm", "digest": "current", "changes": {}},
        {"action": "edit", "digest": "current"},
        {"action": "edit", "digest": "current", "changes": {}},
        {"action": "edit", "digest": "current", "changes": {"name": "other"}},
        {"action": "cancel", "digest": "current", "changes": {}},
    ],
)
def test_bad_decisions_leave_pending_untouched(context, bad):
    first = pause(context)
    assert decide(
        context,
        {
            key: first["digest"] if value == "current" else value
            for key, value in bad.items()
        },
    ) == {"code": REFUSED}
    assert pending(context.private_dir) == first
    assert not (context.workspace / "tables/review.parquet").exists()


@pytest.mark.parametrize("mode", ["json", "blank", "symlink", "fifo", "hardlink", "list", "duplicate", "nan", "inf"])
def test_bad_checkpoint_storage_refuses(context, mode):
    state = context.private_dir / STATE
    other = context.workspace / "untrusted"
    malformed = {
        "json": '{"pending":', "blank": "", "list": "[]",
        "duplicate": '{"pending": null, "cohort": null, "export": null, "export": null}',
        "nan": '{"pending":{"expires":NaN},"cohort":null,"export":null}',
        "inf": '{"pending":{"expires":1e999},"cohort":null,"export":null}',
    }
    if mode in malformed:
        state.write_text(malformed[mode])
    elif mode == "symlink":
        state.symlink_to(other)
    elif mode == "hardlink":
        other.write_text("{}")
        os.link(other, state)
    else:
        os.mkfifo(state)
    assert dispatch_recorded(BUILD, ARGS, context)["error_code"] == REFUSED
    assert pending(context.private_dir) == {"error_code": REFUSED}
    assert dispatch_recorded(BUILD, ARGS, replace(context, review_mode="off"))["status"] == "ok"


@pytest.mark.parametrize("mode", ["blank", "partial", "duplicate", "missing", "symlink", "fifo", "hardlink", "mode"])
def test_provider_checkpoint_requires_exact_private_storage(tmp_path, mode):
    store = tmp_path / review_checkpoint.PROVIDER_CONTEXT
    messages = [{"role": "user", "content": "Check a synthetic cohort."}]
    assert review_checkpoint.save_provider_context(tmp_path, [], "call_fixture") is None
    assert not store.exists()
    digest = review_checkpoint.save_provider_context(tmp_path, messages, "call_fixture")
    assert review_checkpoint.valid_provider_context(tmp_path, digest)
    raw = store.read_bytes()
    if mode == "mode":
        store.chmod(0o644)
    else:
        store.unlink()
        other = tmp_path / "other.json"
        other.write_bytes(raw)
        if mode == "symlink":
            store.symlink_to(other)
        elif mode == "hardlink":
            os.link(other, store)
        elif mode == "fifo":
            os.mkfifo(store)
        elif mode != "missing":
            invalid = {"blank": b"", "partial": raw[:-1], "duplicate": raw[:-1] + b',"messages":[]}'}
            store.write_bytes(invalid[mode])
            store.chmod(0o600)
    assert not review_checkpoint.valid_provider_context(tmp_path, digest)


def test_export_pauses_before_files_are_published(context):
    assert dispatch_recorded(EXPORT, {}, context)["error_code"] == REFUSED
    assert confirm(context, pause(context)["digest"]) == {"code": None}
    result = dispatch_recorded(
        "pe_results_record",
        {"question": "Synthetic cohort", "database": "eicu"},
        context,
    )
    assert result["status"] == "ok"
    manuscript = context.workspace / "manuscript"
    manuscript.mkdir(exist_ok=True)
    (manuscript / "manuscript.md").write_text(COMPLETE_MANUSCRIPT)
    (manuscript / "manuscript.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (manuscript / "references.bib").write_text("")
    archive = context.workspace / ARCHIVE
    archive.write_bytes(b"prior synthetic archive")
    checkpoint = pause(context, EXPORT, {})
    assert checkpoint["kind"] == "export"
    assert checkpoint["outputs"] == sorted([
        _EXPORT_RECEIPT, _EXPORT_RESULTS, "results/result_tables.json",
        "manuscript/manuscript.md", "manuscript/manuscript.pdf", "manuscript/references.bib",
    ])
    assert not (context.workspace / _EXPORT_RECEIPT).exists()
    assert not (context.workspace / _EXPORT_RESULTS).exists()
    assert archive.read_bytes() == b"prior synthetic archive"
    (manuscript / "manuscript.md").write_text(COMPLETE_MANUSCRIPT + "\nRevised synthetic cohort.\n")
    assert confirm(context, checkpoint["digest"]) == {"code": REFUSED}
    assert not (context.workspace / _EXPORT_RECEIPT).exists()
    assert archive.read_bytes() == b"prior synthetic archive"
    edited = pending(context.private_dir)
    assert edited["digest"] != checkpoint["digest"]
    assert confirm(context, edited["digest"]) == {"code": None}
    assert (context.workspace / _EXPORT_RECEIPT).is_file()
    assert (context.workspace / _EXPORT_RESULTS).is_file()


def test_export_binds_analysis_calls(context):
    from easyicu.pi_engine.receipts import _ANALYSIS_FILE

    assert confirm(context, pause(context)["digest"]) == {"code": None}
    dispatch_recorded("pe_results_record", {"question": "Synthetic", "database": "eicu"}, context)
    manuscript = context.workspace / "manuscript"
    manuscript.mkdir()
    for name in ("manuscript.md", "manuscript.pdf", "references.bib"):
        (manuscript / name).write_text(COMPLETE_MANUSCRIPT if name.endswith(".md") else "Synthetic.")
    checkpoint = pause(context, EXPORT, {})
    journal = context.workspace / _ANALYSIS_FILE
    journal.write_text(journal.read_text() + "\n")
    assert confirm(context, checkpoint["digest"]) == {"code": REFUSED}
    assert not (context.workspace / _EXPORT_RECEIPT).exists()


def test_nested_dispatch_keeps_parent_review(context, monkeypatch):
    from easyicu.pi_engine import registry
    from easyicu.pi_engine.contracts import ToolResult, ToolSpec

    assert confirm(context, pause(context)["digest"]) == {"code": None}
    saved = (context.private_dir / STATE).read_bytes()
    (work := context.workspace / "rep_work").mkdir()
    child = replace(context, workspace=work, guard_log=work / "guard_log.jsonl")
    specs = registry.all_tools

    def replicate(_, _ctx):
        result = registry.dispatch(BUILD, ARGS, child)
        return ToolResult(status=result["status"], summary="Synthetic replication.")

    build = next(spec for spec in specs(context.config) if spec.name == BUILD)
    nested = ToolSpec("pe_test_nested", "data", "Test only.", build.params, replicate)
    monkeypatch.setattr(registry, "all_tools", lambda config: [*specs(config), nested])
    assert dispatch_recorded(nested.name, ARGS, context)["status"] == "ok"
    assert (work / "tables/review.parquet").is_file()
    assert (context.private_dir / STATE).read_bytes() == saved


def test_missing_column_is_checked_before_pause_and_on_confirm(context, monkeypatch):
    from easyicu.pi_engine import tools_data

    args = ARGS | {"concepts": [{"key": "lact"}]}
    result = dispatch_recorded(BUILD, args, context)
    assert result["error_code"] == "pe_column_unavailable"
    assert pending(context.private_dir) is None

    load = tools_data._load_column

    def unavailable(column, *args, **kwargs):
        if column.key == "age":
            raise tools_data._ColumnError("Synthetic column unavailable")
        return load(column, *args, **kwargs)

    card = pause(context)
    monkeypatch.setattr(tools_data, "_load_column", unavailable)
    assert confirm(context, card["digest"]) == {"code": "pe_column_unavailable"}
    assert pending(context.private_dir) is None


def test_cancel_clears_pending_without_build(context):
    card = pause(context)
    assert decide(context, {"action": "cancel", "digest": card["digest"]}) == {"code": None}
    assert pending(context.private_dir) is None
    assert not (context.workspace / "tables/review.parquet").exists()


@pytest.mark.parametrize("interrupted", [True, False])
def test_review_dispatch_restart_state(context, tmp_path, monkeypatch, interrupted):
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from easyicu.pi_engine import receipts
    from easyicu.pi_engine.workspace import EngineWorkspace
    from easyicu.webserver.pi_copilot.contracts import (
        AuthorityBinding,
        PiSessionRecord,
        ToolExecutionContext,
    )
    from easyicu.webserver.pi_copilot.service import PiCopilotService
    from easyicu.webserver.routes import pi_copilot

    project, study = "synthetic-project", "synthetic-study"
    root = tmp_path / "copilot-workspace"
    gateway = SimpleNamespace(declared_cwd=root, close=lambda: None)
    service_args = dict(gateway=gateway, store_path=tmp_path / "copilot.json")
    service = PiCopilotService(**service_args)
    service.project_store.bind(project, study)
    record = PiSessionRecord(
        session_id=context.session_id,
        project_id=project,
        binding=AuthorityBinding(study_context_id=study),
        last_message_job_id=context.run_id,
    )
    service._save_record(record)
    workspace = EngineWorkspace(root, project, study)
    run = replace(
        workspace.create_run(
            context.session_id, context.run_id, {}, context.config,
            review_mode="interactive",
        ),
        source=context.source,
    )
    writer = receipts.RunReceipt(run, {}, {BUILD})
    card = pause(run)
    digest = review_checkpoint.save_provider_context(
        run.private_dir, [{"role": "assistant", "content": []}], "synthetic-call",
    )
    writer.finish("paused")
    released = []
    service._engine_reviews[run.run_id] = (
        writer, ToolExecutionContext(session=record), digest, lambda: True,
        released.append,
    )
    monkeypatch.setattr(pi_copilot, "get_pi_copilot_service", lambda: service)
    dispatch = receipts.dispatch_unpaused
    attempts = []

    def dispatch_once(*args):
        attempts.append(True)
        result = dispatch(*args)
        if interrupted:
            assert result["status"] == "ok"
            raise OSError("Synthetic failure after dispatch")
        return result

    monkeypatch.setattr(receipts, "dispatch_unpaused", dispatch_once)
    url = f"/api/copilot/pi/engine-runs/{run.run_id}/review?project_id={project}"
    headers = {"Origin": "http://testserver"}
    decision = {"action": "confirm", "digest": card["digest"]}
    refused = {"error_code": REFUSED}
    with TestClient(FastAPI(routes=pi_copilot.router.routes)) as client:
        assert client.post(url, json=decision | {"digest": ""}, headers=headers).json() == refused
        assert attempts == []
        response = client.post(url, json=decision, headers=headers).json()
        assert (run.workspace / "tables/review.parquet").is_file()
        if interrupted:
            assert response["error_code"] == "pi_review_resume_uncertain"
            assert response["required_action"] == "verify_prior_effects"
            assert released == []
        else:
            assert response == {"error_code": None}
            assert [result["guard"] for result in released] == ["passed"]

        restarted = PiCopilotService(**service_args)
        monkeypatch.setattr(pi_copilot, "get_pi_copilot_service", lambda: restarted)
        expected = response if interrupted else refused
        assert client.get(url).json() == expected
        assert client.post(url, json=decision, headers=headers).json() == expected
        assert client.get(url.replace(project, "other-project")).json() == refused
        record.last_message_job_id = "another-synthetic-run"
        restarted._save_record(record)
        assert client.get(url).json() == refused
        assert attempts == [True]
        restarted.close()
    service.close()


@pytest.mark.parametrize("age_min", [76, 100])
def test_small_and_empty_preview(context, age_min):
    context = replace(context, config=context.config.model_copy(update={"round_to": 1}))
    card = pause(context, args=ARGS | {"population": {"age_min": age_min}})
    assert card["flow"]["rows"][1][3] in {"<10", "suppressed"}
    assert all(value % 10 == 0 for value in flow_totals(card))


@pytest.mark.parametrize(
    "without_provenance", [False, True], ids=["pi", "missing-provenance"]
)
def test_hosted_download_requires_current_export(
    context, monkeypatch, tmp_path, without_provenance
):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from easyicu.pi_engine.receipts import RECEIPT_FILE, RunReceipt, read_receipt
    from easyicu.pi_engine.workspace import RUN_ENGINE_FILE, EngineWorkspace
    from easyicu.webserver.pi_copilot.service import PiCopilotService
    from easyicu.webserver.routes import pi_copilot

    service = PiCopilotService(store_path=tmp_path / "copilot.json")
    service.workspace_root = tmp_path / "workspaces"
    workspace = EngineWorkspace(service.workspace_root, "project", "study")
    run = workspace.create_run(context.session_id, context.run_id, {}, context.config)
    work, private = run.workspace, run.private_dir
    context = replace(context, workspace=work, private_dir=private, guard_log=run.guard_log)
    receipt = RunReceipt(context, {}, {"pe_results_record", EXPORT})
    assert confirm(context, pause(context)["digest"]) == {"code": None}
    record = dispatch_recorded("pe_results_record", {"question": "Synthetic", "database": "eicu"}, context)
    assert record["status"] == "ok"
    receipt.record_tool("pe_results_record", record)
    manuscript = work / "manuscript"
    for name in ("manuscript.md", "manuscript.pdf", "references.bib"):
        (manuscript / name).write_text(COMPLETE_MANUSCRIPT if name.endswith(".md") else "Synthetic.")
    monkeypatch.setattr(pi_copilot, "get_pi_copilot_service", lambda: service)
    name = "results/result_tables.json"
    with TestClient(FastAPI(routes=pi_copilot.router.routes)) as client:
        url = f"/api/copilot/pi/engine-runs/{context.run_id}/files/{name}"
        assert client.get(url).status_code == 404
        document = read_receipt(work)
        document["engine_config"]["engine"] = "legacy"
        (work / RECEIPT_FILE).write_text(json.dumps(document), encoding="utf-8")
        assert client.get(url).status_code == 404
        if without_provenance:
            provenance = private / RUN_ENGINE_FILE
            for invalid in (b"", b"unknown", b"legac", b"legacylegacy", b"pilegacy"):
                provenance.write_bytes(invalid)
                assert client.get(url).status_code == 404
            provenance.unlink()
            legacy_engine = tmp_path / "legacy-engine"
            legacy_engine.write_bytes(b"legacy")
            for link in (os.link, os.symlink):
                link(legacy_engine, provenance)
                assert client.get(url).status_code == 404
                provenance.unlink()
            if hasattr(os, "mkfifo"):
                os.mkfifo(provenance)
                assert client.get(url).status_code == 404
                provenance.unlink()
            assert client.get(url).status_code == 404
        card = pause(context, EXPORT, {})
        assert client.get(url).status_code == 404
        result = transact(context, decision={"action": "confirm", "digest": card["digest"]})
        assert result["status"] == "ok"
        receipt.record_tool(EXPORT, result)
        response = client.get(url)
        assert response.status_code == 200
        assert response.content == (work / name).read_bytes()
        (work / name).write_text('{"question":"Changed synthetic results"}')
        receipt.record_tool("pe_results_record", record)
        assert client.get(url).status_code == 404
    service.close()


@pytest.mark.parametrize("population, code", [
    ({"age_min": 40, "criteria": [{"key": "lact"}]}, "pe_invalid_arguments"),
    ({"age_min": 40, "los_min_hours": 48}, "pe_landmark_los"),
])
def test_invalid_design_precedes_review(context, population, code):
    args = ARGS | {"population": population, "landmark_hours": 24}
    assert dispatch_recorded(BUILD, args, context)["error_code"] == code
    assert pending(context.private_dir) is None


def test_direct_private_dispatch_does_not_open_review(context):
    from easyicu.pi_engine.registry import dispatch

    assert dispatch(BUILD, ARGS, context)["status"] == "ok"
    assert pending(context.private_dir) is None
