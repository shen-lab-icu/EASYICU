"""Production plan-lock and review checks exercised with synthetic sources."""

import hashlib
import json
import os
import runpy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.pi_engine import discovery_safeguards as safeguards, review_checkpoint as review
from easyicu.pi_engine.receipts import RECEIPT_FILE, RunReceipt, _ANALYSIS_FILE, dispatch_recorded
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.tools_data import input_hashes
from easyicu.pi_engine.tools_results import _EXPORT_RECEIPT
from easyicu.research_agent.canonical_json import canonical_sha256
from tests.pi_engine.test_review_checkpoint import (
    ARGS, BUILD, EXPORT, confirm, context as context, pause,
)
from test_m1c_results import COMPLETE_MANUSCRIPT  # train41 disclosure checks need full sections

FREEZE = "pe_spec_freeze"
METHOD = "pe_methods_describe"
LOCK = "results/specs/review.json"
BINDINGS = "receipts/discovery.jsonl"
PROPOSAL = {
    "idea_id": "review", "discovery_db": "eicu", "kind": "descriptive",
    "question": "Age in the synthetic cohort",
    "population": ARGS["population"], "outcome": {"key": "age"}, "covariates": [],
    "method": {"tool": METHOD, "arguments": {
        "table_path": "tables/review.parquet",
        "model": {"group_by": "age", "group_levels": [40, 60], "variables": [{"column": "age"}]},
    }},
}


def freeze(ctx, proposal=PROPOSAL):
    return dispatch_recorded(FREEZE, proposal, replace(ctx, review_mode="off"))


def bind_fixture(ctx):
    registry = Path(os.environ["PI_ENGINE_SNAPSHOT_REGISTRY"])
    entry, = json.loads(registry.read_bytes())
    entry["manifest"] = input_hashes(Path(ctx.source["path"]))
    registry.write_text(json.dumps([entry]))
    return replace(ctx, source=ctx.source | {"registry_entry_sha256": canonical_sha256(entry)})


def test_native_freeze_fit_export(context):
    source = Path(context.source["path"]) / "patient.parquet"
    pd.DataFrame({"patientunitstayid": range(40), "age": [40, 60] * 20,
                  "gender": ["Female"] * 20 + ["Male"] * 20}).to_parquet(source, index=False)
    ctx = replace(bind_fixture(context), review_mode="off")
    args = PROPOSAL["method"]["arguments"] | {"model": {
        "group_by": "sex", "group_levels": ["Female", "Male"], "variables": [{"column": "age"}],
    }}
    proposal = PROPOSAL | {"exposure": {"key": "sex"}, "method": {"tool": METHOD, "arguments": args}}
    result = freeze(ctx, proposal)
    assert result["status"] == "ok" and result["guard"] == "passed"
    live = (ctx.workspace / LOCK).read_bytes()
    private = ctx.private_dir / "plan_locks"
    assert (private / "review.json").read_bytes() == live
    digest = result["data"]["sha256"]
    assert json.loads((private / "index.json").read_bytes()) == {"review": digest}
    build = dispatch_recorded(BUILD, ARGS | {"concepts": [*ARGS["concepts"], {"key": "sex"}]}, ctx)
    assert build["status"] == "ok", build.get("error_code")
    fit = dispatch_recorded(METHOD, args | {"idea_id": "review", "spec_hash": digest}, ctx)
    assert fit["status"] == "ok", fit.get("error_code")
    args = {"question": "Synthetic cohort", "database": "eicu"}
    assert dispatch_recorded("pe_results_record", args, ctx)["status"] == "ok"
    (manuscript := ctx.workspace / "manuscript").mkdir()
    for name in ["manuscript.md", "references.bib", "manuscript.pdf"]:
        (manuscript / name).write_text(COMPLETE_MANUSCRIPT if name.endswith(".md") else "Synthetic manuscript.")
    assert dispatch_recorded(EXPORT, {}, ctx)["status"] == "ok"


@pytest.mark.parametrize("invalid", [
    "absent", "interactive_absent", "link", "child", "interactive_child", "parent", "alias",
])
def test_freeze_refuses_without_authority(context, invalid):
    private = None
    if invalid == "link":
        private = context.workspace.parent / "authority-link"
        private.symlink_to(context.private_dir)
    elif invalid.endswith("child"):
        private = context.workspace / "untrusted"
        if invalid == "child":
            private.mkdir()
    elif invalid == "parent":
        private = context.workspace.parent
    elif invalid == "alias":
        private = context.workspace / ".." / context.private_dir.name
    mode = "interactive" if invalid.startswith("interactive") else "off"
    before = list(context.workspace.iterdir())
    result = dispatch_recorded(FREEZE, PROPOSAL, replace(context, private_dir=private, review_mode=mode))
    assert result["error_code"] == "plan_lock_authority_unavailable"
    assert list(context.workspace.iterdir()) == before
    if invalid == "child":
        assert not list(private.iterdir())
    assert list(context.private_dir.iterdir()) == []


@pytest.mark.parametrize("call", [dispatch, dispatch_recorded])
def test_unlabelled_method_checks_all_locks(context, call):
    source = Path(context.source["path"]) / "patient.parquet"
    pd.DataFrame({"patientunitstayid": range(40), "age": [40, 60] * 20,
                  "gender": ["Female"] * 20 + ["Male"] * 20}).to_parquet(source, index=False)
    ctx = replace(bind_fixture(context), review_mode="off")
    args = PROPOSAL["method"]["arguments"] | {"model": {
        "group_by": "sex", "group_levels": ["Female", "Male"], "variables": [{"column": "age"}],
    }}
    proposal = PROPOSAL | {"exposure": {"key": "sex"}, "method": {"tool": METHOD, "arguments": args}}
    assert freeze(ctx, proposal)["status"] == "ok"
    assert freeze(ctx, proposal | {"idea_id": "other"})["status"] == "ok"
    assert dispatch_recorded(BUILD, ARGS | {"concepts": [*ARGS["concepts"], {"key": "sex"}]}, ctx)["status"] == "ok"
    result = call(METHOD, args, ctx)
    assert result["status"] == "ok", result.get("error_code")
    (ctx.private_dir / "plan_locks/other.json").unlink()
    for groups in ((), ("safeguards",)):
        config = ctx.config.model_copy(update={"disabled_tool_groups": groups})
        result = call(METHOD, args, replace(ctx, config=config))
        assert (result["error_code"], result["guard"]) == ("plan_lock_mismatch", "blocked")


@pytest.mark.parametrize("tamper", ["anchor", "blank", "duplicate", "partial"])
def test_freeze_checks_locks_before_review_preview(context, monkeypatch, tamper):
    assert freeze(context)["status"] == "ok"
    bindings = context.workspace / BINDINGS
    if tamper == "anchor":
        (context.private_dir / "plan_locks/review.json").unlink()
    else:
        bindings.write_bytes({"blank": b"\n", "duplicate": bindings.read_bytes() * 2,
                              "partial": b'{"event":"freeze"'}[tamper])

    def preview(*args, **kwargs):
        pytest.fail("Cohort preview ran on unverified plan locks")

    monkeypatch.setattr(safeguards, "_run_build_table", preview)
    result = dispatch_recorded(FREEZE, PROPOSAL | {"idea_id": "second"}, context)
    assert (result["error_code"], result["guard"]) == ("plan_lock_mismatch", "blocked")
    assert review.pending(context.private_dir) is None


@pytest.mark.parametrize("stage", [LOCK, BINDINGS, "index.json"])
def test_freeze_retries_only_matching_partial_publication(context, monkeypatch, stage):
    ctx = replace(context, review_mode="off")
    write = safeguards._write_artifact
    replace_bytes = safeguards.AnchoredDirectory.replace_bytes

    def fail_workspace(root, relative, payload):
        if relative == stage:
            raise OSError("synthetic interruption")
        write(root, relative, payload)

    def fail_index(directory, name, payload, **kwargs):
        if name == stage:
            raise OSError("synthetic interruption")
        replace_bytes(directory, name, payload, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(safeguards, "_write_artifact", fail_workspace)
        patch.setattr(safeguards.AnchoredDirectory, "replace_bytes", fail_index)
        assert freeze(ctx)["status"] == "error"
    anchor = ctx.private_dir / "plan_locks/review.json"
    original = anchor.stat().st_ino, anchor.read_bytes()
    assert not (anchor.parent / "index.json").exists()
    assert dispatch_recorded(METHOD, PROPOSAL["method"]["arguments"], ctx)["error_code"] == "plan_lock_mismatch"
    for different in ({"question": "Other synthetic question"}, {"idea_id": "other"}):
        assert freeze(ctx, PROPOSAL | different)["error_code"] == "plan_lock_mismatch"
    if stage == "index.json":
        live = ctx.workspace / LOCK
        removed = live.rename(live.with_suffix(".staged"))
        assert freeze(ctx)["error_code"] == "plan_lock_mismatch"
        removed.rename(live)
    if stage == LOCK:
        alias = anchor.with_suffix(".copy")
        os.link(anchor, alias)
        assert freeze(ctx)["error_code"] == "plan_lock_mismatch"
        alias.unlink()
    card = pause(context, FREEZE, PROPOSAL)
    assert confirm(context, card["digest"]) == {"code": None}
    assert freeze(ctx)["status"] == "ok"
    assert (anchor.stat().st_ino, anchor.read_bytes()) == original
    assert (ctx.workspace / LOCK).read_bytes() == original[1]
    receipts = (ctx.workspace / BINDINGS).read_bytes().splitlines()
    assert len(receipts) == 1 and json.loads(receipts[0])["event"] == "freeze"


@pytest.mark.parametrize("tamper", ["bytes", "symlink", "anchor", "deleted_live_and_receipt"])
def test_tampered_plan_never_dispatches(context, tamper):
    result = freeze(context)
    assert result["status"] == "ok"
    card = pause(context)
    live, bindings = (context.workspace / relative for relative in (LOCK, BINDINGS))
    if tamper == "bytes":
        content = live.read_bytes() + b" "
        live.write_bytes(content)
        rows = [json.loads(row) for row in bindings.read_text().splitlines()]
        rows[0]["sha256"] = hashlib.sha256(content).hexdigest()
        bindings.write_text("".join(json.dumps(row) + "\n" for row in rows))
        (context.private_dir / "plan_locks/index.json").write_text(
            json.dumps({"review": rows[0]["sha256"]})
        )
    elif tamper == "symlink":
        target = live.with_suffix(".copy")
        live.rename(target)
        live.symlink_to(target)
    elif tamper == "anchor":
        (context.private_dir / "plan_locks/review.json").unlink()
    else:
        live.unlink()
        bindings.unlink()
    ctx = replace(context, review_mode="off")
    args = PROPOSAL["method"]["arguments"] | {"idea_id": "review"}
    for name, arguments in [(METHOD, args), (BUILD, ARGS), (EXPORT, {})]:
        result = dispatch_recorded(name, arguments, ctx)
        assert (result["error_code"], result["guard"]) == ("plan_lock_mismatch", "blocked")
    result = review.transact(context, decision={"action": "confirm", "digest": card["digest"]})
    assert (result["error_code"], result["guard"]) == ("plan_lock_mismatch", "blocked")
    assert result["data"] == {} and result["files"] == []
    assert not (ctx.workspace / "tables/review.parquet").exists()


@pytest.mark.parametrize(
    "tampered, scope_changed, expected_code",
    [
        pytest.param(False, False, None, id="intact"),
        pytest.param(True, False, "plan_lock_mismatch", id="tampered"),
        pytest.param(True, True, "pi_review_refused", id="stale-scope-and-tampered"),
    ],
)
def test_web_review_confirm_reports_plan_lock_mismatch(
    context, tmp_path, monkeypatch, tampered, scope_changed, expected_code
):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from easyicu.webserver.pi_copilot.service import PiCopilotService
    from easyicu.webserver.routes import pi_copilot

    writer = RunReceipt(context, {}, {BUILD, FREEZE})
    assert freeze(context)["status"] == "ok"
    card = pause(context)
    messages = [{"role": "user", "content": "Review synthetic cohort."}]
    digest = review.save_provider_context(context.private_dir, messages, "call_fixture")
    writer.finish("paused")
    service = PiCopilotService(store_path=tmp_path / "copilot.json", gateway=SimpleNamespace(close=lambda: None))
    session = SimpleNamespace(
        project_id="synthetic", binding=SimpleNamespace(study_context_id=None),
        credentialed_data_in_history=False,
    )
    host = SimpleNamespace(session=session, assert_authority_fresh=lambda: None)
    released = []
    service._engine_reviews[context.run_id] = (writer, host, digest, lambda: True, released.append)
    monkeypatch.setattr(pi_copilot, "get_pi_copilot_service", lambda: service)
    if scope_changed:
        (Path(context.source["path"]) / "extra").write_text("synthetic")
    if tampered:
        (context.private_dir / "plan_locks/review.json").unlink()
    blocked = expected_code is not None
    with TestClient(FastAPI(routes=pi_copilot.router.routes), headers={"Origin": "http://testserver"}) as client:
        url = f"/api/copilot/pi/engine-runs/{context.run_id}/review?project_id=synthetic"
        body = {"action": "confirm", "digest": card["digest"]}
        assert client.post(url, json=body | {"changes": {}}).json()["error_code"] == review.REFUSED
        assert client.post(url, json=body).json() == {"error_code": expected_code}
        assert bool(released) is not blocked
        assert (context.workspace / "tables/review.parquet").exists() is not blocked
        if blocked:
            assert writer.read_paused()["status"] == "paused" and client.get(url).json() == card
    service.close()


@pytest.mark.parametrize("mode", ["manifest", "size_mtime", "extra", "missing"])
def test_review_scope_revalidates_sources(context, mode):
    source = Path(context.source["path"])
    table = source / "patient.parquet"
    if mode in {"manifest", "extra", "missing"}:
        digest = hashlib.sha256(table.read_bytes()).hexdigest()
        (source / "_manifest.json").write_text(json.dumps({"files": [
            {"file": table.name, "sha256": digest}
        ]}))
        context = bind_fixture(context)
    card = pause(context)
    if mode in {"manifest", "size_mtime"}:
        stamp = table.stat()
        data = table.read_bytes()
        table.write_bytes(data[:8] + bytes([data[8] ^ 1]) + data[9:])
        os.utime(table, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    elif mode == "extra":
        (source / "extra").write_text("synthetic")
    elif mode == "missing":
        table.unlink()
    assert confirm(context, card["digest"]) == {"code": review.REFUSED}
    assert not (context.workspace / "tables/review.parquet").exists()


@pytest.mark.parametrize("drift", ["dictionary", "code"])
def test_review_rehashes_cached_definition_files(context, monkeypatch, tmp_path, drift):
    definitions = review.definitions
    code, dictionary = tmp_path / "base.py", tmp_path / "concept-dict.json"
    code.write_text("fixture = 1\n")
    dictionary.write_text("{}\n")
    with monkeypatch.context() as patch:
        patch.setattr(definitions, "_package_root", lambda: tmp_path)
        patch.setattr(definitions, "resources", SimpleNamespace(files=lambda _: tmp_path))
        try:
            definitions.concept_code_digest()
            definitions.dictionary_files_fingerprint(None)
            path = code if drift == "code" else dictionary
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            card = pause(context)
            path.write_bytes(original)
            assert confirm(context, card["digest"]) == {"code": review.REFUSED}
            assert not (context.workspace / "tables/review.parquet").exists()
            path.write_bytes(original + b"\n")
            assert confirm(context, card["digest"]) == {"code": None}
        finally:
            definitions.concept_code_digest.cache_clear()
            definitions._packaged_dictionary_fingerprint.cache_clear()


def test_wrong_manifest_digest_cannot_open_review(context):
    manifest = {"files": [{"file": "patient.parquet", "sha256": "0" * 64}]}
    (Path(context.source["path"]) / "_manifest.json").write_text(json.dumps(manifest))
    context = bind_fixture(context)
    assert dispatch_recorded(BUILD, ARGS, context)["status"] == "error"
    assert review.pending(context.private_dir) is None


@pytest.mark.parametrize("nested_temp", [False, True])
def test_existing_generated_replay_cleans_authority(context, tmp_path, monkeypatch, nested_temp):
    from gateway_pi import PiGateway

    assert freeze(context)["status"] == "ok"
    gateway = SimpleNamespace(call_log=[{"tool": FREEZE, "arguments": PROPOSAL}], source=context.source)
    script = tmp_path / "code" / "analysis.py"
    PiGateway.write_replay(gateway, script)
    (target := tmp_path / "replay").mkdir()
    if nested_temp:
        (target / "temp").mkdir()
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("TMPDIR", str(target / "temp"))
    scratch = Path(os.environ["TMPDIR"])
    monkeypatch.setattr("tempfile.tempdir", str(scratch))
    before = set(scratch.glob("easyicu-plan-lock-*"))
    home_before = set(tmp_path.glob("easyicu-plan-lock-*"))
    runpy.run_path(str(script))["main"](target, context.source["path"])
    assert (target / LOCK).read_bytes() == (context.workspace / LOCK).read_bytes()
    assert set(scratch.glob("easyicu-plan-lock-*")) == before
    assert set(tmp_path.glob("easyicu-plan-lock-*")) == home_before
    assert not (target / "plan_locks").exists()


@pytest.mark.parametrize("messages,call_id", [([float("nan")], "call"), ([object()], "call"), ([{}], ""), ("text", "call")])
def test_provider_context_handles_invalid_inputs(tmp_path, messages, call_id):
    assert review.save_provider_context(tmp_path, messages, call_id) is None
    assert not (tmp_path / review.PROVIDER_CONTEXT).exists()


def test_receipt_records_incomplete_freeze_response(context):
    writer = RunReceipt(context, {}, {FREEZE})
    for response in ({}, {"status": "ok"}, {"status": "ok", "data": {}}):
        writer.record_tool(FREEZE, response)


@pytest.mark.parametrize("phase", ["offer", "confirm"])
@pytest.mark.parametrize("drift", ["changed_table", "missing_flow", "linked_table"])
def test_cohort_drift_refuses_export(context, phase, drift):
    assert confirm(context, pause(context)["digest"]) == {"code": None}
    assert dispatch_recorded(
        "pe_results_record", {"question": "Synthetic cohort", "database": "eicu"}, context
    )["status"] == "ok"
    (manuscript := context.workspace / "manuscript").mkdir()
    for name in ("manuscript.md", "references.bib", "manuscript.pdf"):
        (manuscript / name).write_text(COMPLETE_MANUSCRIPT if name.endswith(".md") else "Synthetic manuscript.")
    export_receipt = context.workspace / _EXPORT_RECEIPT
    if phase == "offer":
        assert confirm(context, pause(context, EXPORT, {})["digest"]) == {"code": None}
        prior = export_receipt.read_bytes()
    else:
        card = pause(context, EXPORT, {})
    table = context.workspace / "tables/review.parquet"
    if drift == "missing_flow":
        (context.workspace / "results/cohort_flow_review.json").unlink()
    elif drift == "linked_table":
        moved = table.with_suffix(".copy")
        table.rename(moved)
        table.symlink_to(moved)
    else:
        table.write_bytes(table.read_bytes() + b"synthetic drift")
    if phase == "offer":
        result = dispatch_recorded(EXPORT, {}, context)
        assert export_receipt.read_bytes() == prior
    else:
        result = review.transact(context, decision={"action": "confirm", "digest": card["digest"]})
        assert not export_receipt.exists()
    assert (result["error_code"], result["guard"]) == (review.REFUSED, "blocked")
    state = review.load(context.private_dir)
    assert state["pending"] is state["export"] is None


@pytest.mark.parametrize("change", ["receipt", "journal", "missing", "truncated", "duplicate", "no_authority"])
def test_paused_receipt_and_journal_authentication(context, change):
    writer = RunReceipt(context, {"id": "synthetic-model"}, {BUILD, FREEZE})
    confirmed = pause(context)
    assert confirm(context, confirmed["digest"]) == {"code": None}
    card = pause(context, FREEZE, PROPOSAL)
    writer.finish("paused")
    receipt, journal = (context.workspace / path for path in (RECEIPT_FILE, _ANALYSIS_FILE))
    for path in (receipt, journal):
        path.write_text(json.dumps(json.loads(path.read_bytes()), sort_keys=True))
    reopened = RunReceipt(context, {}, {BUILD, FREEZE}, reopen=True)
    assert reopened.read_paused()["model"] == {"id": "synthetic-model"}
    assert review.pending(context.private_dir) == card
    if change == "receipt":
        body = json.loads(receipt.read_bytes())
        receipt.write_text(json.dumps(body | {"model": {"id": "changed-synthetic"}}))
    elif change == "journal":
        body = json.loads(journal.read_bytes())
        journal.write_text(json.dumps(body | {"tables": {}}))
    elif change == "missing":
        journal.unlink()
    elif change == "truncated":
        journal.write_text('{"tables":')
    elif change == "duplicate":
        journal.write_text(journal.read_text()[:-1] + ',"tables":{}}')
    else:
        context = replace(context, private_dir=None)
    receipt_before = receipt.read_bytes()
    journal_before = journal.read_bytes() if journal.exists() else None
    with pytest.raises(ValueError, match="Paused PI receipts failed integrity verification"):
        RunReceipt(context, {}, {BUILD, FREEZE}, reopen=True)
    assert receipt.read_bytes() == receipt_before
    assert (journal.read_bytes() if journal.exists() else None) == journal_before
