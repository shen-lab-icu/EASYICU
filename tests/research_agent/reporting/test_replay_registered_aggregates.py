"""Synthetic contracts for replay inputs consumed by strict manuscript binding."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.authority.registration import step_owned_artifact_evidence_id
from easyicu.research_agent.authority.runtime_artifacts import verified_run_evidence_path
from easyicu.research_agent.contracts.continuous_outcome_summary import CONTINUOUS_OUTCOME_OUTPUT
from easyicu.research_agent.contracts.prediction_execution import (
    PREDICTION_MODEL_ANALYSIS_KIND,
    PREDICTION_PERFORMANCE_PRODUCT,
)
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from tools import replay_manuscript_gates as replay


@pytest.fixture
def archive(tmp_path):
    return EvidenceStore(tmp_path / "archive", enforcement_mode="strict")


def _register(archive, name, payload, *, kind="log", step="widgets", canonical_log=False, evidence_id=None):
    path = archive.root / name
    path.write_bytes(payload)
    if canonical_log:
        evidence_id = step_owned_artifact_evidence_id(
            kind="log", step_id="widgets", source_name=name,
            artifact_sha256=hashlib.sha256(payload).hexdigest(), script_evidence_id="widget_script",
        )
    return archive.register_file(
        source_path=path, kind=kind, description="Synthetic aggregate", evidence_id=evidence_id,
        produced_by_step=step, script_evidence_id="widget_script", generation_mode="deterministic_standard",
    )


def _note(archive):
    return _register(archive, "widget_notes.txt", b"Aggregate widget notes\n", canonical_log=True)


def _assert_verified(snapshot, record):
    path = verified_run_evidence_path(snapshot.root, record)
    assert path == snapshot.root / record.relative_path


@pytest.mark.parametrize("name,payload", [
    ("widget_notes.txt", b"Aggregate widget notes\nA patient-level bootstrap estimated uncertainty.\n"),
    ("widget_notes.json", b'{"widget_summary": {"total": 40}}'),
], ids=["text", "json"])
def test_step_log_is_copied_at_its_verified_evidence_path(archive, tmp_path, name, payload):
    record = _register(archive, name, payload, canonical_log=True)

    snapshot = replay._snapshot(archive.root, tmp_path / "snapshot")

    artifact = SimpleNamespace(
        kind="log", relative_path=name, sha256=record.sha256, byte_size=len(payload), product_id="log:widget_notes",
    )
    bindings = RegisteredOutputEnvelopeConsumer._writer_artifact_bindings(
        record={"evidence_ids": [record.evidence_id], "script_evidence_id": record.script_evidence_id},
        envelope=SimpleNamespace(step_id="widgets", artifacts=[artifact]), evidence_store=snapshot,
    )
    assert bindings[artifact.product_id]["evidence_relative_path"] == record.relative_path


def test_step_log_digest_mismatch_refuses_snapshot(archive, tmp_path):
    record = _note(archive)
    # Same length, different contents. Size alone cannot establish authority.
    (archive.root / record.relative_path).write_bytes(b"Aggregate gizmos notes\n")
    target = tmp_path / "snapshot"

    with pytest.raises(replay.ReplayError, match="replay_registered_aggregate_digest_mismatch"):
        replay._snapshot(archive.root, target)

    assert not (target / record.relative_path).exists()


def test_step_log_without_registered_digest_is_refused_before_open(archive, tmp_path, monkeypatch):
    record = _note(archive)
    load_snapshot = replay.load_current_evidence_snapshot

    def without_digest(path):
        snapshot = load_snapshot(path)
        return SimpleNamespace(records=[{**entry, "sha256": ""} for entry in snapshot.records])

    monkeypatch.setattr(replay, "load_current_evidence_snapshot", without_digest)
    with pytest.raises(replay.ReplayError, match="replay_registered_aggregate_digest_missing"):
        replay._snapshot(archive.root, tmp_path / "snapshot")

    assert not (tmp_path / "snapshot" / record.relative_path).exists()


def test_step_log_with_inconsistent_read_size_is_refused(archive, tmp_path, monkeypatch):
    record = _note(archive)
    read_fd = replay.os.fdopen

    def shorten(fd, *args, **kwargs):
        stream = read_fd(fd, *args, **kwargs)
        if replay.os.fstat(fd).st_size == len(b"Aggregate widget notes\n") and kwargs.get("buffering") == 0:
            stream.readline = lambda *args: b""
            stream.read = lambda *args: b""
        return stream

    monkeypatch.setattr(replay.os, "fdopen", shorten)
    with pytest.raises(replay.ReplayError, match="replay_registered_aggregate_size_mismatch"):
        replay._snapshot(archive.root, tmp_path / "snapshot")

    assert not (tmp_path / "snapshot" / record.relative_path).exists()


@pytest.mark.parametrize("name,kind,step,canonical_log", [
    ("widget-patient-rows.txt", "log", "widgets", True),
    ("widget_notes.txt", "statistic", "widgets", True),
    ("widget_notes.txt", "log", None, True),
    ("widget_notes.txt", "log", "widgets", False),
], ids=["row-name", "wrong-kind", "no-step", "wrong-pattern"])
def test_log_candidates_require_safe_names_step_role_and_registration(
    archive, tmp_path, name, kind, step, canonical_log,
):
    control = _note(archive)
    rejected = _register(archive, name, b"Ineligible synthetic log\n", kind=kind, step=step, canonical_log=canonical_log)
    orphan = archive.root / "evidence" / "log_step_artifact_0000000000000000__orphan.txt"
    orphan.write_bytes(b"Unregistered synthetic log\n")

    snapshot = replay._snapshot(archive.root, tmp_path / "snapshot")

    assert not (snapshot.root / rejected.relative_path).exists()
    assert not (snapshot.root / orphan.relative_to(archive.root)).exists()
    _assert_verified(snapshot, control)


@pytest.mark.parametrize("name,payload", [
    ("widget_notes.txt", b"subject_id,widget\n"),
    ("widget_notes.json", b'{"widget": [{"subject\\u005fid": null}]}'),
], ids=["text-header", "nested-json-field"])
def test_step_log_with_row_marked_fields_is_refused(archive, tmp_path, name, payload):
    _register(archive, name, payload, canonical_log=True)

    with pytest.raises(replay.ReplayError, match="replay_unsafe_archive_file"):
        replay._snapshot(archive.root, tmp_path / "snapshot")


@pytest.mark.parametrize("filename,payload,summary,statement", [
    ("prediction_performance.csv", b"auroc\n0.731\n", {
        "deterministic_standard_analysis": PREDICTION_MODEL_ANALYSIS_KIND,
        "output_files": {PREDICTION_PERFORMANCE_PRODUCT: "prediction_performance.csv"},
    }, "The validation AUROC was 0.731"),
    ("continuous_outcome_summary.csv", b"variable,row_role,group,group_n,n_nonmissing,missing_n,median,q25,q75\n"
     b"widget,overall,Overall,40,40,0,13,11,15\n", {
         "interpretation_class": "continuous_outcome_summary", "analysis_role": "secondary",
         "interpretation_ceiling": "descriptive_unadjusted_not_causal", "outcome_variables": ["widget"],
         "output_files": {CONTINUOUS_OUTCOME_OUTPUT: "continuous_outcome_summary.csv"},
     }, "The overall median widget was 13"),
], ids=["prediction", "continuous"])
def test_aggregate_table_keeps_the_live_numeric_binding(archive, tmp_path, filename, payload, summary, statement):
    table = _register(archive, filename, payload, kind="table")
    summary = {**summary, "status": "ok"}
    registered = _register(archive, "step_summary.json", json.dumps(summary).encode(), kind="statistic")
    steps = [{
        "step_id": "widgets", "status": "ok", "step_summary": summary,
        "step_summary_evidence_id": registered.evidence_id, "evidence_ids": [registered.evidence_id, table.evidence_id],
    }]
    raw = archive.bind_manuscript(f"## Results\n\n{statement} {{evidence:{table.evidence_id}}}.")
    bound, bindings, _ = bind_numeric_values(raw, evidence=archive, per_step_records=steps)
    snapshot = replay._snapshot(archive.root, tmp_path / "snapshot")

    assert replay._numeric_replay(bound, "bound", evidence=snapshot, steps=steps, literature=None) == (
        bound, bindings, set(),
    )


def test_replay_uses_registered_writer_literature(archive, tmp_path):
    payload = {
        "research_question": "What is a widget?",
        "citations": [{"key": "Widgets", "title": "Widget definition", "year": "2018", "doi": "10.0000/test"}],
        "screening_decisions": [{
            "citation_key": "Widgets", "disposition": "include", "source": "synthetic",
            "evidence_role": "definition", "rationale": "Synthetic definition",
        }],
    }
    _register(archive, "literature_bundle.json", json.dumps(payload).encode(), step=None, evidence_id="literature_bundle")
    raw = "## Methods\n\nWe used the 2018 Widget definition [@Widgets]."
    (archive.root / "manuscript_scaffold_bound.md").write_text(raw, encoding="utf-8")

    result = replay.replay_run(archive.root, scratch=tmp_path / "scratch")

    assert result["input"] == "bound"
    assert "untraced_numerics_present" not in {reason["code"] for reason in result["blocking_reasons"]}


def test_replay_refuses_tampered_registered_preplan_literature(archive, tmp_path):
    record = _register(
        archive, "preplan_literature_bundle.json", b"{}", step=None, evidence_id="preplan_literature_bundle",
    )
    (archive.root / record.relative_path).write_bytes(b"[]")

    with pytest.raises(replay.ReplayError, match="replay_registered_aggregate_digest_mismatch"):
        replay._snapshot(archive.root, tmp_path / "snapshot")


@pytest.mark.parametrize("post_bind", [False, True], ids=["binder-footnote", "host-footnote"])
def test_explain_reports_typed_binding_failure_with_suppressed_section_count(archive, tmp_path, post_bind):
    source = _note(archive)
    archive.register_numeric_claim(
        value="321", canonical=321.0, evidence_id=source.evidence_id, step_id="widgets", source_field="widget_count",
    )
    steps = [{"step_id": "widgets", "status": "ok", "evidence_ids": [source.evidence_id]}]
    scaffold = archive.bind_manuscript(f"## Results\n\nThe widget count was 321 {{evidence:{source.evidence_id}}}.")
    bound, _, _ = bind_numeric_values(scaffold, evidence=archive, per_step_records=steps)
    if post_bind:
        bound = bound.replace("claim_1", "host_widget_count")
    (archive.root / "manifest.json").write_text(json.dumps({"per_step_records": steps}), encoding="utf-8")
    (archive.root / "manuscript_scaffold_bound.md").write_text(bound, encoding="utf-8")
    (archive.root / Path(source.relative_path)).unlink()

    result = replay.replay_run(archive.root, scratch=tmp_path / "scratch", explain=True)

    assert result["outcome"] == "blocked"
    assert result["explanation"]["numeric_binding"] == {
        "exception_class": "EvidenceEnforcementError",
        "products": [{"evidence_id": source.evidence_id, "product_name": "widget_notes.txt", "role": "log"}],
        "untraced_by_section": {"Results": "suppressed"},
    }
