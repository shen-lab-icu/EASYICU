"""Synthetic contracts for manuscript replay's post-binding prose and sealed reports."""

import json
from pathlib import Path

import pytest

from easyicu.research_agent.audits.envelope_consumers import (
    RegisteredOutputAuthorityError,
    RegisteredOutputEnvelopeConsumer,
)
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.authority.registration import step_owned_artifact_evidence_id
from easyicu.research_agent.authority.result_envelope_sidecar import publish_terminal_step_result_envelope_sidecar
from easyicu.research_agent.contracts.result_envelope import normalize_step_result_shadow
from easyicu.research_agent.reporting.manuscript_sections import disclose_executed_models
from tools import replay_manuscript_gates as replay


@pytest.fixture
def archive(tmp_path):
    return EvidenceStore(tmp_path / "archive", enforcement_mode="strict")


@pytest.mark.parametrize(("language", "heading", "origin"), [
    ("en", "Methods", "bound"),
    ("zh", "方法", "draft_json_bound"),
], ids=["en", "zh"])
def test_numeric_replay_matches_host_disclosure_wording(archive, language, heading, origin):
    body = f"## {heading}\n\nA widget was measured.\n"
    saved = disclose_executed_models(body, ["test/widget-3.7", "test/gadget-4.9"], language=language)

    text, _, codes = replay._numeric_replay(saved, origin, evidence=archive, steps=[], literature=None)

    assert codes == set()
    assert text == saved
    assert saved != body


@pytest.mark.parametrize("variant", ["wording", "same-paragraph", "later", "second-heading", "duplicate", "scaffold"])
def test_numeric_replay_keeps_non_host_disclosures(archive, variant):
    heading = "## Methods\n\n"
    body = "A widget was measured.\n"
    saved = disclose_executed_models(heading + body, ["test/widget-3.7"])
    paragraph = saved.removeprefix(heading).split("\n\n", 1)[0]
    candidates = {
        "wording": saved.replace("recorded for", "used for"),
        "same-paragraph": saved.replace(".\n\n", ". More prose follows.\n\n", 1),
        "later": heading + body + "\n" + paragraph + "\n",
        "second-heading": heading + body + "\n" + saved,
        "duplicate": saved + "\n## Results\n\n" + paragraph + "\n",
        "scaffold": saved,
    }
    options = {"evidence": archive, "steps": [], "literature": None}

    _, _, host_codes = replay._numeric_replay(saved, "bound", **options)
    _, _, candidate_codes = replay._numeric_replay(
        candidates[variant], "scaffold" if variant == "scaffold" else "bound", **options,
    )

    assert host_codes == set()
    assert candidate_codes == {"untraced_numerics_present"}


def _sealed_report(archive, *, filename="report.md", payload=b"# Aggregate widget summary\n", product_kind="report"):
    step_id, script_id = "widget_report", "widget_script"
    output = archive.root / "steps" / step_id / "outputs" / filename
    output.parent.mkdir(parents=True)
    output.write_bytes(payload)
    summary = {"output_files": {f"{product_kind}:widget": filename}}
    envelope = normalize_step_result_shadow(step_id=step_id, step_summary=summary, output_dir=output.parent, status="ok")
    record = archive.register_file(
        source_path=output, kind="log", description="Synthetic aggregate report", produced_by_step=step_id,
        script_evidence_id=script_id, evidence_id=step_owned_artifact_evidence_id(
            kind="log", step_id=step_id, source_name=filename,
            artifact_sha256=envelope.artifacts[0].sha256, script_evidence_id=script_id,
        ),
    )
    sidecar = publish_terminal_step_result_envelope_sidecar(
        snapshot_envelope=envelope, step_id=step_id, attempt_id="widget_attempt", checkpoint_id="widget_checkpoint",
        script_evidence_id=script_id, terminal_status="ok", evidence_store=archive,
    )
    archive.publish_success_aliases(sidecar.evidence_id, aliases=[sidecar.alias])
    step = {
        "step_id": step_id, "status": "ok", "evidence_ids": [record.evidence_id, sidecar.evidence_id],
        "step_summary": summary, "script_evidence_id": script_id, "attempt_id": "widget_attempt",
        "checkpoint_id": "widget_checkpoint",
    }
    return output, record, step


def _report_snapshot(archive, target, step):
    (archive.root / "manifest.json").write_text(json.dumps({"per_step_records": [step]}), encoding="utf-8")
    snapshot = replay._snapshot(archive.root, target)
    replay._replay_snapshot(archive.root, target, snapshot, set(), {}, proofs=None)
    return snapshot


@pytest.mark.parametrize("filename", ["report.md", "widget_summary.md"], ids=["conventional", "alternate"])
def test_replay_copies_only_immutable_report_bytes_for_writer(archive, tmp_path, filename):
    output, record, step = _sealed_report(archive, filename=filename)
    output.write_text("# Later step report\n", encoding="utf-8")
    (archive.root / "results_report.md").write_text("# Pipeline summary\n", encoding="utf-8")

    snapshot = _report_snapshot(archive, tmp_path / "snapshot", step)
    assert (snapshot.root / record.relative_path).is_file()
    projected = RegisteredOutputEnvelopeConsumer().authoritative_writer_records([step], evidence_store=snapshot)

    assert projected[0]["writer_artifact_bindings"]["report:widget"]["evidence_relative_path"] == record.relative_path
    assert not (snapshot.root / output.relative_to(archive.root)).exists()
    assert not (snapshot.root / "results_report.md").exists()


@pytest.mark.parametrize("reason", ["wrong-role", "inactive"])
def test_replay_leaves_unproven_markdown_out_of_snapshot(archive, tmp_path, reason):
    output, record, step = _sealed_report(archive, product_kind="log" if reason == "wrong-role" else "report")
    if reason == "inactive":
        step["evidence_ids"].remove(record.evidence_id)

    snapshot = _report_snapshot(archive, tmp_path / "snapshot", step)

    assert not (snapshot.root / record.relative_path).exists()
    assert not (snapshot.root / output.relative_to(archive.root)).exists()


def test_replay_does_not_substitute_live_report_for_missing_evidence(archive, tmp_path):
    output, record, step = _sealed_report(archive)
    (archive.root / record.relative_path).unlink()

    snapshot = _report_snapshot(archive, tmp_path / "snapshot", step)

    assert not (snapshot.root / output.relative_to(archive.root)).exists()
    with pytest.raises(RegisteredOutputAuthorityError, match="failed immutable evidence verification"):
        RegisteredOutputEnvelopeConsumer().authoritative_writer_records([step], evidence_store=snapshot)


@pytest.mark.parametrize(("damage", "code"), [
    ("digest", "replay_registered_aggregate_digest_mismatch"),
    ("size", "replay_registered_aggregate_size_mismatch"),
    ("row-marker", "replay_unsafe_archive_file"),
])
def test_replay_refuses_invalid_sealed_report(archive, tmp_path, damage, code):
    payload = b"# Aggregate widgets\n\n| `subject_id` | Widget |\n" if damage == "row-marker" else b"# Widgets\n"
    _, record, step = _sealed_report(archive, payload=payload)
    blob = archive.root / Path(record.relative_path)
    if damage == "digest":
        blob.write_bytes(b"# Gadgets\n")
    elif damage == "size":
        blob.write_bytes(payload + b"\n")

    target = tmp_path / "snapshot"
    with pytest.raises(replay.ReplayError, match=code):
        _report_snapshot(archive, target, step)

    assert not (target / record.relative_path).exists()
