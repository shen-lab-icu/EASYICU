"""Integrity stops preserve the audited candidate and its authority coordinates."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementError, EvidenceStore
from easyicu.research_agent.pipeline import _pipeline_run___write_invoker
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.manuscript_labels import RAW_READER_LABEL, ReaderLabelFinding
from easyicu.research_agent.reporting.manuscript_state import is_not_generated
from easyicu.research_agent.schema import AnalysisPlan, CritiqueReport


def _read_receipt(run_dir):
    return json.loads((run_dir / "manuscript_audit_repair.json").read_text())


def _read_blocked_body(run_dir, receipt):
    body = receipt["integrity_stop"]["blocked_body"]
    path = run_dir / body["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == body["sha256"]
    return path.read_text()


def test_early_contradictions_name_each_sentence_and_plan_record(tmp_path):
    evidence = EvidenceStore(tmp_path, enforcement_mode="strict")
    plan = AnalysisPlan(
        research_question="How does monitoring relate to the recorded event?",
        analysis_type="association_study",
        steps=[{"step_id": "analyse", "intent": "Evaluate the association."}],
    )
    source = tmp_path / "analysis_plan.json"
    source.write_text(plan.model_dump_json())
    evidence.register_file(
        kind="log", description="Synthetic plan", source_path=source,
        evidence_id="analysis_plan", producer="planner", generation_mode="llm",
    )
    sentence = "This study was a randomized trial."
    candidate = f"# Synthetic study\n\n## Methods\n\n{sentence}\n\n{sentence}\n"
    with pytest.raises(EvidenceEnforcementError):
        write_phase._audit_registered_sentences(candidate, evidence, (), tmp_path)

    receipt = _read_receipt(tmp_path)
    assert receipt["attempts"] == [] and receipt["max_attempts"] > 0
    stop = receipt["integrity_stop"]
    assert "analysis_plan" in stop["forward_action"]
    assert [finding["sentence_index"] for finding in stop["findings"]] == [1, 2]
    for finding in stop["findings"]:
        assert finding["code"] == "MANUSCRIPT_METHOD_RECORD_CONTRADICTION"
        assert finding["section"] == "methods" and finding["excerpt"] == sentence
        assert finding["comparison"] == {
            "coordinate": "design", "claimed_value": "randomized_trial",
            "registered_values": ["association_study"],
            "record": {"kind": "analysis_plan", "id": "analysis_plan", "field": "analysis_type"},
        }
    assert _read_blocked_body(tmp_path, receipt) == candidate
    assert not (tmp_path / "manuscript_scaffold.md").exists()


def test_bound_label_leak_preserves_attempts_and_quarantines_audited_body(tmp_path):
    sentence = "The analysis reported hidden_signal in the principal model."
    long_sentence = " ".join(["The analysis reported hidden_signal"] + ["in the principal model"] * 20) + "."
    body = f"# Synthetic study\n\n## Results\n\n{sentence}\n\n{long_sentence}\n"
    path = tmp_path / "manuscript_scaffold_bound.md"
    path.write_text(body)
    preview = tmp_path / "manuscript_reader.md"
    preview.write_text(body)
    attempts = [{"attempt": 1, "status": "unresolved"}]
    (tmp_path / "manuscript_audit_repair.json").write_text(json.dumps({
        "attempts": attempts, "max_attempts": 3, "status": "exhausted",
    }))
    binding = write_phase._BindingStageResult(
        bound=body, bound_path=path, manuscript_critique=CritiqueReport(status="blocked", reviewer="Host"),
        integrity_codes=(RAW_READER_LABEL,),
        reader_label_findings=(ReaderLabelFinding("prose", "hidden_signal", RAW_READER_LABEL),),
    )
    def fail_delivery(**_kwargs):
        write_phase._prepare_manuscript_delivery(
            SimpleNamespace(), binding=binding, draft=None, context=None, plan=None, evidence=None,
            run_dir=tmp_path, findings=[], literature=None, per_step_records=(), language="en",
        )

    result = _pipeline_run___write_invoker(
        SimpleNamespace(findings=[]), object(), self=SimpleNamespace(_run_write_phase=fail_delivery),
        run_dir=tmp_path, run_id="synthetic", run_language="en", _emit_progress=lambda *args, **kwargs: None,
        stop_after_analysis=False, force_writer_probe=False, manuscript_authors=None, manuscript_title=None,
    )
    assert result.bound_path == path

    receipt = _read_receipt(tmp_path)
    assert receipt["attempts"] == attempts
    stop = receipt["integrity_stop"]
    rows = stop["findings"]
    assert [(f["section"], f["sentence_index"], f["leaked_codes"]) for f in rows] == [
        ("results", 1, ["hidden_signal"]), ("results", 2, ["hidden_signal"]),
    ]
    assert rows[0]["excerpt"] == sentence
    assert len(rows[1]["excerpt"]) <= 300 and rows[1]["excerpt"].endswith("...")
    assert _read_blocked_body(tmp_path, receipt) == body
    assert is_not_generated(path.read_text())
    assert not preview.exists()
    assert not (tmp_path / "manuscript_scaffold.pdf").exists()
