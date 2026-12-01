"""Approved scientific inputs stay bound across native Pi continuations."""

import json
import os
import runpy
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from easyicu.pi_engine import discovery_handoff, review_checkpoint, tools_results
from easyicu.pi_engine.contracts import Estimate
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.readiness import READINESS_FILE
from easyicu.pi_engine.receipts import RunReceipt, dispatch_recorded, record_analysis
from easyicu.pi_engine.registry import dispatch
from tests.support.cohort_membership_support import (
    ARGS,
    COMPLETE_MANUSCRIPT,
    EXPORT,
    FREEZE,
    PROPOSAL,
    bind_fixture,
    confirm,
    decide,
    pause,
)
from tests.support.cohort_membership_support import context as context

RESULTS = "pe_results_record"
RESULTS_ARGS = {"question": "Synthetic cohort measurements", "database": "eicu"}
FLOW = "results/cohort_flow_review.json"
JOURNAL = "receipts/analysis_calls.json"
MISMATCH = "pi_run_input_mismatch"
MISSINGNESS = {
    "method": "missingness_audit",
    "params": {"table_path": "tables/review.parquet", "columns": ["age"]},
}


@pytest.fixture
def approved_run(context):
    assert confirm(context, pause(context)["digest"]) == {"code": None}
    return context


def assert_input_refusal(result):
    assert (result.get("error_code"), result["guard"], result["files"]) == (
        MISMATCH,
        "blocked",
        [],
    )


def test_approved_recipe_reuses_without_exposing_private_authority(approved_run):
    ctx = approved_run
    state = review_checkpoint.load(ctx.private_dir)
    seal = state["input_seal"]
    result = dispatch_recorded(RESULTS, RESULTS_ARGS, ctx)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    assert seal == review_checkpoint.load(ctx.private_dir)["input_seal"]
    assert all(
        len(seal[field]) == 64 for field in ("scope", "recipe", "cohorts", "digest")
    )
    assert seal["digest"] not in json.dumps(result)
    assert state["cohort"]["membership"]["digest"] not in json.dumps(seal)
    assert str(ctx.workspace) not in json.dumps(seal)
    assert str(ctx.source["path"]) not in json.dumps(seal)


def test_recorded_results_require_the_current_approval(approved_run):
    ctx = approved_run
    checkpoint = ctx.private_dir / review_checkpoint.STATE
    prior = checkpoint.read_bytes()
    assert confirm(ctx, pause(ctx, args=ARGS | {"name": "second"})["digest"]) == {
        "code": None
    }
    assert dispatch_recorded(RESULTS, RESULTS_ARGS, ctx)["status"] == "ok"

    checkpoint.write_bytes(prior)
    assert_input_refusal(dispatch_recorded(RESULTS, RESULTS_ARGS, ctx))


@pytest.mark.parametrize("write", ["checkpoint", "marker"])
def test_pending_approval_can_resume_after_an_authority_write_fails(
    approved_run, monkeypatch, write
):
    ctx = approved_run
    followup = pause(ctx, args=ARGS | {"name": "second"})
    store = review_checkpoint.AnchoredDirectory
    replace_bytes = store.replace_bytes
    failed = []
    filename = review_checkpoint.STATE if write == "checkpoint" else Path(
        review_checkpoint.INPUT_SEAL_MARKER
    ).name

    def write_approval(directory, name, payload, **kwargs):
        if name == filename and not failed:
            failed.append(name)
            raise OSError("Synthetic authority write failure")
        return replace_bytes(directory, name, payload, **kwargs)

    monkeypatch.setattr(store, "replace_bytes", write_approval)
    assert confirm(ctx, followup["digest"])["code"] == review_checkpoint.REFUSED
    assert review_checkpoint.pending(ctx.private_dir)["digest"] == followup["digest"]
    assert confirm(ctx, followup["digest"]) == {"code": None}
    assert failed == [filename]
    assert review_checkpoint.pending(ctx.private_dir) is None
    assert dispatch_recorded(RESULTS, RESULTS_ARGS, ctx)["status"] == "ok"


@pytest.mark.parametrize("authority", ["marker", "checkpoint"])
@pytest.mark.parametrize("expired", [False, True], ids=["live", "expired"])
def test_pending_approval_keeps_decision_rules_after_an_authority_write_fails(
    approved_run, monkeypatch, authority, expired
):
    ctx = approved_run
    marker = ctx.workspace / review_checkpoint.INPUT_SEAL_MARKER
    prior_marker = marker.read_bytes()
    digest = pause(ctx, args=ARGS | {"name": "second"})["digest"]
    filename = marker.name if authority == "marker" else review_checkpoint.STATE
    replace_bytes = review_checkpoint.AnchoredDirectory.replace_bytes

    def fail_authority_write(directory, name, payload, **kwargs):
        if name == filename:
            raise OSError("Synthetic authority write failure")
        return replace_bytes(directory, name, payload, **kwargs)

    with monkeypatch.context() as failure:
        failure.setattr(review_checkpoint.AnchoredDirectory, "replace_bytes", fail_authority_write)
        assert confirm(ctx, digest) == {"code": review_checkpoint.REFUSED}
    if expired:
        expires = review_checkpoint.load(ctx.private_dir)["pending"]["expires"]
        monkeypatch.setattr(review_checkpoint, "time", lambda: expires)
        assert confirm(ctx, digest) == {"code": review_checkpoint.REFUSED}
        assert review_checkpoint.pending(ctx.private_dir)["digest"] == digest
    assert decide(ctx, {"action": "cancel", "digest": ""}) == {"code": review_checkpoint.REFUSED}
    assert decide(ctx, {"action": "cancel", "digest": digest}) == {"code": None}
    assert review_checkpoint.pending(ctx.private_dir) is None
    assert not (ctx.private_dir / review_checkpoint.PREPARED_APPROVAL).exists()
    assert marker.read_bytes() == prior_marker
    assert dispatch_recorded(RESULTS, RESULTS_ARGS, ctx)["status"] == "ok"


@pytest.mark.parametrize(
    "change", ["source", "dictionary", "code", "configuration", "run"]
)
def test_recorded_results_require_the_approved_scientific_recipe(
    approved_run, monkeypatch, change
):
    ctx = approved_run
    if change == "configuration":
        ctx = replace(ctx, config=ctx.config.model_copy(update={"round_to": 20}))
    elif change == "run":
        ctx = replace(ctx, run_id="another-synthetic-run")
    elif change == "source":
        member = Path(ctx.source["path"]) / "patient.parquet"
        member.write_bytes(member.read_bytes() + b"synthetic change")
    else:
        owner = review_checkpoint.definitions
        if change == "code":
            monkeypatch.setattr(owner, "_code_digest", lambda _: "changed")
        else:
            monkeypatch.setattr(
                owner._packaged_dictionary_fingerprint, "__wrapped__", lambda: "changed"
            )
    assert_input_refusal(dispatch_recorded(RESULTS, RESULTS_ARGS, ctx))
    assert not (ctx.workspace / "results/result_tables.json").exists()


def test_recorded_results_require_the_live_snapshot_registration(approved_run):
    registry = Path(os.environ["PI_ENGINE_SNAPSHOT_REGISTRY"])
    (registration,) = json.loads(registry.read_bytes())
    registration["restriction"] = "updated synthetic registration"
    registry.write_text(json.dumps([registration]))
    assert_input_refusal(dispatch_recorded(RESULTS, RESULTS_ARGS, approved_run))


@pytest.mark.parametrize(
    "change",
    ["proof", "seal", "checksum", "blank", "truncated", "duplicate", "marker", "state"],
)
def test_recorded_reuse_requires_complete_private_authority(approved_run, change):
    ctx = approved_run
    checkpoint = ctx.private_dir / review_checkpoint.STATE
    if change == "marker":
        (ctx.workspace / review_checkpoint.INPUT_SEAL_MARKER).unlink()
    elif change == "state":
        checkpoint.unlink()
    elif change == "duplicate":
        checkpoint.write_bytes(checkpoint.read_bytes()[:-1] + b',"input_seal":null}')
    elif change == "truncated":
        checkpoint.write_bytes(checkpoint.read_bytes()[:-1])
    else:
        state = review_checkpoint.load(ctx.private_dir)
        if change == "proof":
            state["memberships"]["tables/review.parquet"]["membership"]["digest"] = (
                "a" * 64
            )
        elif change == "seal":
            state.pop("input_seal")
        elif change == "checksum":
            state["input_seal"]["recipe"] = "a" * 64
        else:
            state["input_seal"] = ""
        checkpoint.write_text(json.dumps(state))
    assert dispatch_recorded(RESULTS, RESULTS_ARGS, ctx)["guard"] == "blocked"
    assert not (ctx.workspace / "results/result_tables.json").exists()


@pytest.mark.parametrize(
    "change", ["missing", "changed", "symlink", "fifo", "hardlink", "private"]
)
def test_recorded_reuse_requires_the_approved_cohort_evidence(approved_run, change):
    ctx = approved_run
    flow = (
        (ctx.private_dir / Path(FLOW).name)
        if change == "private"
        else (ctx.workspace / FLOW)
    )
    if change == "missing":
        flow.unlink()
    elif change in {"changed", "private"}:
        flow.write_bytes(flow.read_bytes() + b" ")
    else:
        original = flow.with_suffix(".copy")
        flow.rename(original)
        if change == "fifo":
            os.mkfifo(flow)
        elif change == "hardlink":
            flow.hardlink_to(original)
        else:
            flow.symlink_to(original)
    assert_input_refusal(dispatch_recorded(RESULTS, RESULTS_ARGS, ctx))


def test_resumed_confirmation_checks_prior_evidence_before_claiming_dispatch(
    approved_run,
):
    ctx = approved_run
    writer = RunReceipt(ctx, {}, {FREEZE})
    card = pause(ctx, FREEZE, PROPOSAL)
    writer.finish("paused")
    reopened = RunReceipt(ctx, {}, {FREEZE}, reopen=True)
    (ctx.workspace / FLOW).unlink()
    claims = []
    result = review_checkpoint.transact(
        reopened.run,
        decision={"action": "confirm", "digest": card["digest"]},
        before_dispatch=lambda: claims.append(True),
    )
    assert_input_refusal(result)
    assert claims == []
    assert not (ctx.workspace / "results/specs/review.json").exists()


def test_recorded_replay_checks_the_original_evidence_even_with_review_off(
    approved_run,
):
    ctx = replace(approved_run, review_mode="off")
    assert dispatch_recorded(RESULTS, RESULTS_ARGS, ctx)["status"] == "ok"
    assert_input_refusal(
        dispatch_recorded(RESULTS, RESULTS_ARGS, replace(ctx, private_dir=None))
    )
    assert dispatch("pe_methods_ext", MISSINGNESS, ctx)["status"] == "ok"
    (ctx.workspace / FLOW).unlink()
    assert_input_refusal(dispatch_recorded(RESULTS, RESULTS_ARGS, ctx))
    assert (
        dispatch("pe_methods_ext", MISSINGNESS, ctx)["error_code"] == "plan_lock_mismatch"
    )


@pytest.mark.parametrize("missing", ["plan", "checkpoint", "marker", "source"])
def test_generated_replay_requires_its_originating_approval(context, tmp_path, missing):
    from gateway_pi import PiGateway

    ctx = context
    assert confirm(ctx, pause(ctx, FREEZE, PROPOSAL)["digest"]) == {"code": None}
    script = ctx.workspace / "code/pe_tool_replay.py"
    gateway = SimpleNamespace(
        call_log=[{"tool": FREEZE, "arguments": PROPOSAL}],
        source=ctx.source,
        run=ctx.workspace.parent,
    )
    PiGateway.write_replay(gateway, script)
    assert str(ctx.source["path"]) not in script.read_text()
    assert str(ctx.private_dir) not in script.read_text()
    replay = runpy.run_path(str(script))["main"]
    target = tmp_path / "first-replay"
    target.mkdir()
    replay(target, ctx.source["path"])
    assert (target / "results/specs/review.json").is_file()

    evidence = {
        "plan": ctx.workspace / "results/specs/review.json",
        "checkpoint": ctx.private_dir / review_checkpoint.STATE,
        "marker": ctx.workspace / review_checkpoint.INPUT_SEAL_MARKER,
        "source": Path(ctx.source["path"]) / "patient.parquet",
    }
    evidence[missing].unlink()
    target = tmp_path / "next-replay"
    target.mkdir()
    with pytest.raises(SystemExit, match=f"^{MISMATCH}$"):
        replay(target, ctx.source["path"])
    assert list(target.iterdir()) == []


def approved_replay(ctx, raw_directory=""):
    from gateway_pi import PiGateway

    assert confirm(ctx, pause(ctx, FREEZE, PROPOSAL)["digest"]) == {"code": None}
    script = ctx.workspace / "code/pe_tool_replay.py"
    gateway = SimpleNamespace(
        call_log=[{"tool": FREEZE, "arguments": PROPOSAL}],
        source=ctx.source,
        run=ctx.workspace.parent,
        stage={"raw_directory": raw_directory},
    )
    PiGateway.write_replay(gateway, script)
    return runpy.run_path(str(script))["main"]


@pytest.mark.parametrize("source_spelling", ["copy", "trailing_dot", "approved_trailing_dot"])
def test_replay_accepts_identical_explicit_source_bytes(context, tmp_path, source_spelling):
    source = context.source["path"]
    if source_spelling == "approved_trailing_dot":
        context = replace(context, source=context.source | {"path": source + "/."})
    replay = approved_replay(context)
    if source_spelling == "copy":
        source = str(shutil.copytree(source, tmp_path / "copied-source"))
    elif source_spelling == "trailing_dot":
        source += "/."
    target = tmp_path / "replay"
    target.mkdir()
    replay(target, source)
    assert (target / "results/specs/review.json").is_file()
    if source_spelling == "copy":
        (Path(source) / "patient.parquet").write_bytes(b"Different synthetic source")
        untouched = tmp_path / "replay-with-different-source"
        untouched.mkdir()
        with pytest.raises(SystemExit, match=f"^{MISMATCH}$"):
            replay(untouched, source)
        assert list(untouched.iterdir()) == []


def test_replay_compares_selected_bytes_to_the_verified_digest(context, tmp_path, monkeypatch):
    replay = approved_replay(context)
    original = Path(context.source["path"])
    selected = shutil.copytree(original, tmp_path / "selected-source")
    target = tmp_path / "replay"
    target.mkdir()
    verify = review_checkpoint.assert_run_input

    def verify_origin(ctx, *args, **kwargs):
        digest = verify(ctx, *args, **kwargs)
        if kwargs.get("replay_reference") is not None:
            for source in (original, selected):
                (source / "additional.txt").write_text("Additional synthetic source bytes.")
        return digest

    monkeypatch.setattr(review_checkpoint, "assert_run_input", verify_origin)
    with pytest.raises(SystemExit, match=f"^{MISMATCH}$"):
        replay(target, str(selected))
    assert (selected / "additional.txt").is_file()
    assert list(target.iterdir()) == []


def test_replay_checks_the_selected_default_staged_source(context, tmp_path):
    stage = tmp_path / "data" / "synthetic"
    stage.parent.mkdir()
    Path(context.source["path"]).rename(stage)
    registry = Path(os.environ["PI_ENGINE_SNAPSHOT_REGISTRY"])
    (entry,) = json.loads(registry.read_bytes())
    registry.write_text(json.dumps([entry | {"path": str(stage)}]))
    ctx = bind_fixture(replace(
        context,
        source=context.source | {"format": "csv.gz", "path": str(stage)},
    ))
    replay = approved_replay(ctx, "synthetic")
    target = tmp_path / "replay" / "work"
    target.mkdir(parents=True)
    selected = shutil.copytree(stage, target.parent / "data" / "synthetic")
    replay(target)
    assert (target / "results/specs/review.json").is_file()

    (selected / "patient.parquet").write_bytes(b"Different synthetic source")
    untouched = target.with_name("next-work")
    untouched.mkdir()
    with pytest.raises(SystemExit, match=f"^{MISMATCH}$"):
        replay(untouched)
    assert list(untouched.iterdir()) == []


def test_frozen_run_keeps_the_handoff_evidence_that_supplied_its_plan(context):
    candidate = {
        "candidate": "synthetic-idea",
        "state": "ready",
        "draft": {
            "discovery_db": "eicu",
            "kind": "descriptive",
            "exposure": None,
            "outcome": {"key": "age"},
            "covariates": [],
        },
    }
    handoffs = discovery_handoff.publish(
        context, "synthetic-evidence", {"summary": "Synthetic evidence"}, [candidate]
    )
    idea = handoffs["handoffs"]["synthetic-idea"]
    assert (
        dispatch_recorded("pe_idea_register", {"idea_id": idea}, context)["status"]
        == "ok"
    )
    assert confirm(
        context, pause(context, FREEZE, PROPOSAL | {"idea_id": idea})["digest"]
    ) == {"code": None}
    evidence = context.workspace / "results/ideas/synthetic-evidence.json"
    assert dispatch_recorded(RESULTS, RESULTS_ARGS, context)["status"] == "ok"
    evidence.unlink()
    assert_input_refusal(dispatch_recorded(RESULTS, RESULTS_ARGS, context))


def prepare_synthetic_delivery(ctx, bibliography=""):
    assert dispatch_recorded(RESULTS, RESULTS_ARGS, ctx)["status"] == "ok"
    manuscript = ctx.workspace / "manuscript"
    manuscript.mkdir()
    (manuscript / "manuscript.md").write_text(COMPLETE_MANUSCRIPT)
    (manuscript / "manuscript.pdf").write_text("Synthetic manuscript.")
    (manuscript / "references.bib").write_text(bibliography)


def approve_synthetic_delivery(ctx):
    prepare_synthetic_delivery(ctx)
    assert confirm(ctx, pause(ctx, EXPORT, {})["digest"]) == {"code": None}


@pytest.fixture
def approved_export(approved_run):
    approve_synthetic_delivery(approved_run)
    return approved_run


@pytest.mark.parametrize(
    "path", ["receipts/analysis_calls.json", "manuscript/manuscript.md"]
)
def test_approved_export_reuse_checks_its_recorded_evidence(approved_export, path):
    ctx = approved_export
    assert dispatch_recorded(RESULTS, RESULTS_ARGS, ctx)["status"] == "ok"
    evidence = ctx.workspace / path
    evidence.write_bytes(evidence.read_bytes() + b" ")
    assert_input_refusal(dispatch_recorded(RESULTS, RESULTS_ARGS, ctx))


def test_later_recorded_analyses_preserve_reuse_and_need_export_approval(approved_export):
    ctx = approved_export
    assert dispatch_recorded("pe_methods_ext", MISSINGNESS, ctx)["status"] == "ok"
    assert dispatch_recorded(RESULTS, RESULTS_ARGS, ctx)["status"] == "ok"
    assert_input_refusal(dispatch_recorded(EXPORT, {}, replace(ctx, review_mode="off")))
    assert confirm(ctx, pause(ctx, EXPORT, {})["digest"]) == {"code": None}
    assert dispatch_recorded(RESULTS, RESULTS_ARGS, ctx)["status"] == "ok"


def record_multiplicity_advice(ctx, endpoint):
    result = dispatch_recorded(
        "pe_methods_multiple_testing",
        {"tests": [{"family": "clinical_summary", "p_value": 0.04}], "endpoint_id": endpoint},
        ctx,
    )
    assert (result["status"], result["guard"]) == ("ok", "passed")


def test_recorded_results_require_the_approved_empty_journal_file(context):
    assert confirm(context, pause(context, FREEZE, PROPOSAL)["digest"]) == {"code": None}
    path = context.workspace / JOURNAL
    path.write_text(json.dumps({"tables": {}, "analyses": []}) + "\n")
    approve_synthetic_delivery(context)
    path.unlink()
    assert_input_refusal(dispatch_recorded(RESULTS, RESULTS_ARGS, context))
    assert not path.exists()


def test_approved_absent_journal_accepts_a_later_verified_append(context):
    assert confirm(context, pause(context, FREEZE, PROPOSAL)["digest"]) == {"code": None}
    approve_synthetic_delivery(context)
    path = context.workspace / JOURNAL
    assert not path.exists()
    record_multiplicity_advice(context, "primary")
    assert path.is_file()
    assert dispatch_recorded(RESULTS, RESULTS_ARGS, context)["status"] == "ok"
    assert_input_refusal(dispatch_recorded(EXPORT, {}, replace(context, review_mode="off")))


def test_advisory_membership_is_opaque_and_survives_a_later_binding(approved_run):
    ctx = approved_run
    record_multiplicity_advice(ctx, "primary")
    approve_synthetic_delivery(ctx)
    analysis = review_checkpoint.load(ctx.private_dir)["input_seal"]["export"]["analysis"]
    methods = analysis["limits"]["advisory_methods"]
    assert methods == [review_checkpoint.canonical_sha256("pe_methods_multiple_testing")]
    record_multiplicity_advice(ctx, "secondary")
    assert dispatch_recorded(RESULTS, RESULTS_ARGS, ctx)["status"] == "ok"


@pytest.mark.parametrize(
    ("tool", "args"),
    [(RESULTS, RESULTS_ARGS), ("pe_concepts_get", {"key": "age"})],
)
@pytest.mark.parametrize("entry", [None, {"tool": "pe_methods_ext", "arguments": {}}])
def test_recorded_calls_require_complete_appended_analysis_receipts(
    approved_export, tool, args, entry
):
    path = approved_export.workspace / JOURNAL
    journal = json.loads(path.read_bytes())
    journal["analyses"].append(entry)
    path.write_text(json.dumps(journal, allow_nan=False) + "\n")
    for ctx in (approved_export, replace(approved_export, review_mode="off")):
        assert_input_refusal(dispatch_recorded(tool, args, ctx))


@pytest.mark.parametrize("review_mode", ["interactive", "off"])
@pytest.mark.parametrize("estimate", [None, {}], ids=["null", "incomplete"])
def test_recorded_calls_require_valid_appended_estimates(approved_export, review_mode, estimate):
    ctx = replace(approved_export, review_mode=review_mode)
    assert dispatch_recorded("pe_methods_ext", MISSINGNESS, ctx)["status"] == "ok"
    path = ctx.workspace / JOURNAL
    journal = json.loads(path.read_bytes())
    journal["analyses"][-1]["estimates"].append(estimate)
    path.write_text(json.dumps(journal, allow_nan=False) + "\n")
    assert_input_refusal(dispatch_recorded("pe_concepts_get", {"key": "age"}, ctx))


@pytest.mark.parametrize("review_mode", ["interactive", "off"])
@pytest.mark.parametrize(
    ("field", "value"),
    [("files", None), ("files", ["results/summary.json"]), ("endpoint_id", []), ("variant_id", " ")],
    ids=["figure-list", "figure-path", "endpoint-label", "variant-label"],
)
def test_recorded_calls_require_native_analysis_metadata(approved_export, review_mode, field, value):
    ctx = replace(approved_export, review_mode=review_mode)
    assert dispatch_recorded("pe_methods_ext", MISSINGNESS, ctx)["status"] == "ok"
    path = ctx.workspace / JOURNAL
    journal = json.loads(path.read_bytes())
    journal["analyses"][-1][field] = value
    path.write_text(json.dumps(journal, allow_nan=False) + "\n")
    assert_input_refusal(dispatch_recorded("pe_concepts_get", {"key": "age"}, ctx))


@pytest.mark.parametrize(
    ("field", "entries"),
    [
        ("advisory_bindings", [{"tool": "pe_methods_multiple_testing", "endpoint_id": []}]),
        ("advisory_methods", ["pe_methods_unregistered"]),
        ("advisory_methods", ["pe_methods_multiple_testing"] * 2),
        ("advisory_methods", ["pe_methods_multiple_testing", "pe_methods_missing_data"]),
    ],
    ids=["endpoint-label", "registered-method", "distinct-methods", "ordered-methods"],
)
def test_fresh_export_requires_native_journal_entries(approved_export, field, entries):
    ctx = approved_export
    path = ctx.workspace / JOURNAL
    journal = json.loads(path.read_bytes())
    journal[field] = entries
    path.write_text(json.dumps(journal, allow_nan=False) + "\n")
    marker = ctx.workspace / review_checkpoint.INPUT_SEAL_MARKER
    delivery = ctx.workspace / "deliverables/result_tables.json"
    before = [artifact.read_bytes() for artifact in (marker, delivery)]
    assert confirm(ctx, pause(ctx, EXPORT, {})["digest"]) == {"code": review_checkpoint.REFUSED}
    assert [artifact.read_bytes() for artifact in (marker, delivery)] == before


@pytest.mark.parametrize("count", [0, 30], ids=["suppressed", "reportable"])
def test_recorded_calls_accept_guarded_appended_estimates(approved_export, count):
    ctx = approved_export
    estimate = Estimate(
        id="fit_age", model_id="fit", label="Synthetic age", method="Mean",
        measure="mean", estimate=42, n=count,
    )
    result, guard = guard_output(
        {"status": "ok", "data": {"estimates": [estimate.model_dump()], "tables": []}},
        ctx,
    )
    assert guard == ("passed" if count else "redacted")
    record_analysis(ctx, "pe_methods_ext", MISSINGNESS, result | {"guard": guard})
    assert dispatch_recorded("pe_concepts_get", {"key": "age"}, ctx)["status"] == "ok"


@pytest.mark.parametrize("payload", ["", '{"tables":{},"tables":{},"analyses":[]}', "{"])
def test_recorded_calls_require_well_formed_journal(approved_export, payload):
    ctx = approved_export
    (ctx.workspace / JOURNAL).write_text(payload)
    assert_input_refusal(dispatch_recorded("pe_concepts_get", {"key": "age"}, ctx))


@pytest.mark.parametrize("receipt", ["sandbox", "analysis"])
def test_export_approval_preserves_historical_receipt_prefixes(approved_run, receipt):
    ctx = approved_run
    if receipt == "analysis":
        assert dispatch_recorded("pe_methods_ext", MISSINGNESS, ctx)["status"] == "ok"
    path = ctx.workspace / JOURNAL
    journal = json.loads(path.read_bytes())
    if receipt == "sandbox":
        journal["analyses"].append({"tool": "pe_sandbox_run_python"})
    else:
        for field in ("recorded_at", "effective_arguments", "builder_definition_count"):
            journal["analyses"][-1].pop(field)
    path.write_text(json.dumps(journal, allow_nan=False) + "\n")
    approve_synthetic_delivery(ctx)
    assert dispatch_recorded("pe_methods_ext", MISSINGNESS, ctx)["status"] == "ok"
    assert dispatch_recorded("pe_concepts_get", {"key": "age"}, ctx)["status"] == "ok"


def test_changed_delivery_summary_requires_fresh_export_approval(approved_export):
    ctx = approved_export
    review_off = replace(ctx, review_mode="off")
    delivery = ctx.workspace / "deliverables/result_tables.json"
    original = delivery.read_bytes()
    changed = {
        "exposure_summaries": {
            "baseline_lab": {"denominator": 30, "statistics": {"mean": 12}}
        }
    }
    assert_input_refusal(dispatch_recorded(EXPORT, changed, review_off))
    assert delivery.read_bytes() == original
    assert confirm(ctx, pause(ctx, EXPORT, changed)["digest"]) == {"code": None}
    assert delivery.read_bytes() != original


@pytest.mark.parametrize("write", ["prepared", "marker", "checkpoint"])
@pytest.mark.parametrize("action", ["cancel", "confirm"])
def test_prepared_export_preserves_prior_delivery_until_approval_commits(
    approved_export, monkeypatch, write, action
):
    ctx = approved_export
    paths = [
        ctx.workspace / path
        for path in ("deliverables/result_tables.json", "receipts/deliverables.json")
    ]
    original = [path.read_bytes() for path in paths]
    changed = {"exposure_summaries": {"baseline_lab": {"denominator": 30}}}
    digest = pause(ctx, EXPORT, changed)["digest"]
    checkpoint = review_checkpoint
    filename = {
        "prepared": checkpoint.PREPARED_APPROVAL,
        "marker": Path(checkpoint.INPUT_SEAL_MARKER).name,
        "checkpoint": checkpoint.STATE,
    }[write]
    replace_bytes = checkpoint.AnchoredDirectory.replace_bytes

    def fail_authority_write(directory, name, payload, **kwargs):
        if name == filename:
            raise OSError("Synthetic authority write failure")
        return replace_bytes(directory, name, payload, **kwargs)

    with monkeypatch.context() as failure:
        failure.setattr(checkpoint.AnchoredDirectory, "replace_bytes", fail_authority_write)
        assert confirm(ctx, digest) == {"code": checkpoint.REFUSED}
    assert [path.read_bytes() for path in paths] == original
    assert decide(ctx, {"action": action, "digest": digest}) == {"code": None}
    assert not (ctx.private_dir / checkpoint.PREPARED_APPROVAL).exists()
    review_off = replace(ctx, review_mode="off")
    if action == "cancel":
        assert [path.read_bytes() for path in paths] == original
        assert_input_refusal(dispatch_recorded(EXPORT, changed, review_off))
        assert dispatch_recorded(EXPORT, {}, review_off)["status"] == "ok"
    else:
        assert all(path.read_bytes() != before for path, before in zip(paths, original, strict=True))
        assert dispatch_recorded(EXPORT, changed, review_off)["status"] == "ok"


def test_committed_export_can_resume_an_interrupted_delivery(approved_export, monkeypatch):
    ctx = approved_export
    args = {"exposure_summaries": {"baseline_lab": {"denominator": 30}}}
    digest = pause(ctx, EXPORT, args)["digest"]
    checkpoint = review_checkpoint
    replace_bytes = checkpoint.AnchoredDirectory.replace_bytes

    def fail_delivery_write(directory, name, payload, **kwargs):
        if name == "deliverables.json":
            raise OSError("Synthetic delivery write failure")
        return replace_bytes(directory, name, payload, **kwargs)

    with monkeypatch.context() as failure:
        failure.setattr(checkpoint.AnchoredDirectory, "replace_bytes", fail_delivery_write)
        assert confirm(ctx, digest) == {"code": checkpoint.REFUSED}
    assert checkpoint.load(ctx.private_dir)["pending"] is None
    review_off = replace(ctx, review_mode="off")
    assert_input_refusal(dispatch_recorded(EXPORT, args, review_off))
    assert decide(ctx, {"action": "cancel", "digest": digest}) == {"code": checkpoint.REFUSED}
    assert confirm(ctx, digest) == {"code": None}
    assert not (ctx.private_dir / checkpoint.PREPARED_APPROVAL).exists()
    assert dispatch_recorded(EXPORT, args, review_off)["status"] == "ok"


def require_export_delivery_storage(storage):
    write_artifact = tools_results._write_artifact

    def write_delivery(workspace, path, payload):
        if path == tools_results._EXPORT_RESULTS:
            raise OSError("Synthetic delivery write failure")
        return write_artifact(workspace, path, payload)

    storage.setattr(tools_results, "_write_artifact", write_delivery)


def test_hosted_export_reopens_after_delivery_recovers(approved_run, monkeypatch, tmp_path):
    from easyicu.webserver.pi_copilot import contracts
    from easyicu.webserver.pi_copilot.service import PiCopilotService

    context = approved_run
    prepare_synthetic_delivery(context)
    card = pause(context, EXPORT, {})
    decision = {"action": "confirm", "digest": card["digest"]}
    service = PiCopilotService(
        gateway=SimpleNamespace(declared_cwd=context.workspace, close=lambda: None),
        store_path=tmp_path / "copilot.json",
    )
    project = "synthetic-project"
    record = contracts.PiSessionRecord(session_id=context.session_id, project_id=project)
    writer = RunReceipt(context, {}, {EXPORT})
    writer.finish("paused")
    provider = review_checkpoint.save_provider_context(
        context.private_dir, [{"role": "assistant", "content": []}], "synthetic-call"
    )
    released = []
    service._engine_reviews[context.run_id] = (
        writer, contracts.ToolExecutionContext(session=record), provider, lambda: True, released.append,
    )
    with monkeypatch.context() as storage:
        require_export_delivery_storage(storage)
        response = service.engine_review(context.run_id, project, decision)
    service.close()
    assert response == {"error_code": review_checkpoint.REFUSED}
    assert [result["status"] for result in released] == ["error"]
    assert pause(context, EXPORT, {})["kind"] == "export"
    assert (context.workspace / tools_results._EXPORT_RESULTS).is_file()
    assert not (context.private_dir / review_checkpoint.PREPARED_APPROVAL).exists()


def test_export_readiness_passes_after_delivery(approved_run, monkeypatch):
    context = approved_run
    prepare_synthetic_delivery(context, "@misc{synthetic, title={Synthetic}}")
    card = pause(context, EXPORT, {})
    coverage = {"analysis_status": "completed", "endpoints": {"delivered": ["response"]}}
    monkeypatch.setattr(tools_results, "_analysis_status", lambda *_: coverage)
    readiness = context.workspace / READINESS_FILE
    with monkeypatch.context() as storage:
        require_export_delivery_storage(storage)
        assert confirm(context, card["digest"])["code"] is not None
    assert not (context.workspace / tools_results._EXPORT_RESULTS).exists()
    assert json.loads(readiness.read_bytes())["gates"]["export_scan"] == "pending"
    assert confirm(context, card["digest"]) == {"code": None}
    assert json.loads(readiness.read_bytes())["gates"]["export_scan"] == "passed"

@pytest.mark.parametrize(
    "call", [None, {"tool": "pe_concepts_get", "ts": " ", "guard_status": "passed"}],
    ids=["missing-call", "blank-timestamp"],
)
def test_run_receipt_keeps_last_valid_body_when_tool_metadata_is_invalid(context, call):
    tool = "pe_concepts_get"
    writer = RunReceipt(context, {}, {tool})
    writer.record_tool(tool, dispatch_recorded(tool, {"key": "age"}, context))
    path = context.workspace / "receipts/run_receipt.json"
    original = path.read_bytes()
    assert json.loads(original)["tools_called"][0]["guard_status"] == "passed"
    writer._tools.append(call)
    with pytest.raises(ValueError, match="Invalid native run receipt"):
        writer.finish("paused")
    assert path.read_bytes() == original
    assert not (context.private_dir / "paused_receipts.json").exists()


@pytest.mark.parametrize("group", ["exposure_summaries", "outcomes"])
def test_reporting_a_previously_omitted_numerator_needs_fresh_export_approval(approved_export, group):
    ctx = approved_export
    review_off = replace(ctx, review_mode="off")
    summary = {"denominator": 30, "statistics": {"mean": 12}}
    approved = {group: {"baseline_lab": summary}}
    null_numerator = {group: {"baseline_lab": summary | {"numerator": None}}}
    assert confirm(ctx, pause(ctx, EXPORT, approved)["digest"]) == {"code": None}
    delivery = ctx.workspace / "deliverables/result_tables.json"
    original = delivery.read_bytes()
    assert "numerator" not in json.loads(original)[group]["baseline_lab"]
    assert dispatch_recorded(EXPORT, approved, review_off)["status"] == "ok"
    assert_input_refusal(dispatch_recorded(EXPORT, null_numerator, review_off))
    assert delivery.read_bytes() == original
    assert confirm(ctx, pause(ctx, EXPORT, null_numerator)["digest"]) == {"code": None}
    assert json.loads(delivery.read_bytes())[group]["baseline_lab"]["numerator"] is None
    assert dispatch_recorded(EXPORT, null_numerator, review_off)["status"] == "ok"


def test_export_reuses_approval_with_explicit_argument_defaults(approved_export):
    result = dispatch_recorded(
        EXPORT,
        {"outcomes": {}, "interval_metadata": {}, "exposure_summaries": {}},
        replace(approved_export, review_mode="off"),
    )
    assert result["status"] == "ok"


@pytest.mark.parametrize("group", ["exposure_summaries", "outcomes"])
@pytest.mark.parametrize("reported", [False, True], ids=["omitted", "explicit-null"])
def test_legacy_export_reuses_only_the_approved_numerator_presence(
    approved_export, monkeypatch, group, reported
):
    from easyicu.pi_engine.tools_results import ExportPackageParams

    ctx = approved_export
    review_off = replace(ctx, review_mode="off")
    summary = {"denominator": 30, "statistics": {"mean": 12}}
    omitted, explicit_null = [{group: {"baseline_lab": entry}} for entry in (summary, summary | {"numerator": None})]
    approved, changed = (explicit_null, omitted) if reported else (omitted, explicit_null)

    def legacy_digest(args):
        return review_checkpoint.canonical_sha256(ExportPackageParams.model_validate(args).model_dump(mode="json"))

    digest = pause(ctx, EXPORT, approved)["digest"]
    with monkeypatch.context() as legacy:
        legacy.setattr(review_checkpoint, "_export_arguments_digest", legacy_digest)
        assert confirm(ctx, digest) == {"code": None}
    delivery = ctx.workspace / "deliverables/result_tables.json"
    original = delivery.read_bytes()
    assert_input_refusal(dispatch_recorded(EXPORT, changed, review_off))
    assert delivery.read_bytes() == original
    assert dispatch_recorded(EXPORT, approved, review_off)["status"] == "ok"


@pytest.mark.parametrize("change", ["truncated", "reordered", "edited"])
def test_recorded_results_require_the_approved_journal_prefix(approved_export, change):
    ctx = approved_export
    for _ in range(2):
        assert dispatch_recorded("pe_methods_ext", MISSINGNESS, ctx)["status"] == "ok"
    assert confirm(ctx, pause(ctx, EXPORT, {})["digest"]) == {"code": None}
    assert dispatch_recorded("pe_methods_ext", MISSINGNESS, ctx)["status"] == "ok"
    path = ctx.workspace / "receipts/analysis_calls.json"
    journal = json.loads(path.read_bytes())
    entries = journal["analyses"]
    if change == "truncated":
        del entries[1:]
    elif change == "reordered":
        entries[0], entries[1] = entries[1], entries[0]
    else:
        entries[0]["recorded_at"] = entries[-1]["recorded_at"]
    path.write_text(json.dumps(journal, allow_nan=False) + "\n")
    assert_input_refusal(dispatch_recorded(RESULTS, RESULTS_ARGS, ctx))


def test_reuse_checks_the_recorded_builder_recipe(approved_run):
    ctx = approved_run
    journal = ctx.workspace / "receipts/analysis_calls.json"
    saved = json.loads(journal.read_bytes())
    saved["tables"]["tables/review.parquet"]["population"]["age_min"] += 1
    journal.write_text(json.dumps(saved))
    assert_input_refusal(dispatch_recorded(RESULTS, RESULTS_ARGS, ctx))


@pytest.mark.parametrize("missing", ["anchor", "index", "receipt"])
def test_reuse_requires_the_frozen_plan_authority(context, missing):
    assert confirm(context, pause(context, FREEZE, PROPOSAL)["digest"]) == {
        "code": None
    }
    paths = {
        "anchor": context.private_dir / "plan_locks/review.json",
        "index": context.private_dir / "plan_locks/index.json",
        "receipt": context.workspace / "receipts/discovery.jsonl",
    }
    paths[missing].unlink()
    assert_input_refusal(dispatch_recorded(RESULTS, RESULTS_ARGS, context))
