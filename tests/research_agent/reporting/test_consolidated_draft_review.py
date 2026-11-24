"""Synthetic coverage for the draft review shared by repair and delivery."""

import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.agents.roles import CriticAgent
from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementMode, EvidenceStore
from easyicu.research_agent.gates.visual_qa_classes import has_open_layout_visual_qa_findings
from easyicu.research_agent.reporting import manuscript_audit_repair, manuscript_sections, write_phase
from easyicu.research_agent.reporting.manuscript_draft_delivery import evaluate_editorial_draft_eligibility
from easyicu.research_agent.schema import AnalysisPlan, CritiqueReport, ValidationFinding


@pytest.mark.parametrize("check", ["quality-audit", "identical-critique"])
def test_draft_reuses_the_bound_review_for_section_repair(tmp_path, monkeypatch, check):
    evidence = EvidenceStore(tmp_path, enforcement_mode="strict")
    evidence.register_json(
        kind="statistic", description="Synthetic source receipt", payload={},
        filename="observations.json", evidence_id="observations",
    )
    plan = AnalysisPlan(research_question="How was the synthetic signal recorded?", steps=[])
    draft = write_phase._DraftStageResult(
        (), ("observations",), None, None,
        "# Synthetic signal recording\n\n## Methods\n\n"
        "We reviewed the recording protocol {evidence:observations}.",
    )
    audits = []
    critiques = []
    original = write_phase.audit_manuscript_quality

    def audit(text, **kwargs):
        audits.append(True)
        return original(text, **kwargs)

    class CountingCritic(CriticAgent):
        def review_manuscript(self, **kwargs):
            critiques.append(True)
            return super().review_manuscript(**kwargs)

    from easyicu.research_agent.reporting import manuscript_quality

    monkeypatch.setattr(write_phase, "audit_manuscript_quality", audit)
    monkeypatch.setattr(manuscript_quality, "audit_manuscript_quality", audit)
    monkeypatch.setattr(write_phase, "_draft_manuscript", lambda *_, **_kw: draft)
    repair_projections = []
    project = manuscript_sections.quality_repair_section_errors

    def section_errors(*args, **kwargs):
        before = len(audits)
        result = project(*args, **kwargs)
        repair_projections.append(len(audits) - before)
        return result

    monkeypatch.setattr(manuscript_sections, "quality_repair_section_errors", section_errors)

    def inspect_review(*, draft, bind, section_errors, **_kwargs):
        candidate = draft(None)
        binding = bind(candidate)
        assert section_errors(candidate, binding)["results"]
        if check == "identical-critique":
            binding = bind(candidate)
        return candidate, binding

    monkeypatch.setattr(manuscript_audit_repair, "run_manuscript_audit_repair", inspect_review)
    write_phase._draft_bind_and_repair_manuscript(
        SimpleNamespace(_evidence_enforcement_mode=EvidenceEnforcementMode.STRICT),
        context=None, agent_context=None, evidence=evidence, findings=[], literature=None,
        per_step_records=[], plan_result=SimpleNamespace(resume_state=None),
        execute_result=SimpleNamespace(plan=plan), critic=CountingCritic(),
        role_resolver=lambda _: None, prompt_version="synthetic", runtime_state=None,
        run_dir=tmp_path, run_id="synthetic", run_language="en", writer_probe_mode=False,
        writer_probe_failed_steps=(), emit_progress=lambda *_args, **_kwargs: None,
    )
    if check == "quality-audit":
        assert repair_projections == [0]
        assert len(audits) == 1
    else:
        assert len(critiques) == 1
    assert json.loads((tmp_path / "manuscript_quality_audit.json").read_text())["findings"]


def _style_warning():
    return ValidationFinding(
        validator="manuscript_quality", severity="warning", message="Repeated sentence",
        detail={"findings": [{
            "code": "MANUSCRIPT_REPEATED_SENTENCE", "section": "Discussion",
            "severity": "warning", "excerpts": ["The protocol was reviewed."],
        }]},
    )


def _evaluate(binding=None, extra=(), run_dir=None):
    binding = binding or SimpleNamespace(
        bound="The protocol was reviewed [source](evidence/source.json).",
        manuscript_critique=CritiqueReport(status="pass", reviewer="fixture"),
    )
    return evaluate_editorial_draft_eligibility(
        binding=binding, prior_feedback=(), findings=[_style_warning(), *extra], run_dir=run_dir,
    )


def test_repeated_sentence_warning_is_an_actionable_advisory():
    review = _evaluate()
    assert review.eligible
    assert [(item.code, item.section) for item in review.open_items] == [
        ("MANUSCRIPT_REPEATED_SENTENCE", "Discussion"),
    ]


def test_layout_warning_is_an_actionable_advisory():
    finding = ValidationFinding(
        validator="visual_qa", severity="warning", message="The figure canvas is small.",
        detail={"reason": "figure_canvas_too_small"},
    )
    review = _evaluate(extra=(finding,))
    assert review.eligible
    assert [(item.code, item.section) for item in review.open_items] == [
        ("figure_canvas_too_small", "Figures"),
        ("MANUSCRIPT_REPEATED_SENTENCE", "Discussion"),
    ]
    assert has_open_layout_visual_qa_findings([finding])


@pytest.mark.parametrize(
    ("attribute", "failure", "reason"),
    [
        ("untraced_numerics", ("440",), "untraced_numerics_present"),
        ("integrity_codes", ("MANUSCRIPT_UNVERIFIED_EVIDENCE",), "integrity_finding_present"),
        ("integrity_codes", ("MANUSCRIPT_CAUSAL_ASSOCIATIONAL_CLAIM",), "integrity_finding_present"),
        ("integrity_codes", ("MANUSCRIPT_SOURCE_RECORD_CONTRADICTION",), "integrity_finding_present"),
        ("integrity_codes", ("MANUSCRIPT_DEFINITION_NOT_FROM_DICTIONARY",), "integrity_finding_present"),
    ],
    ids=["numeric-binding", "evidence-binding", "causal-ceiling", "wrong-source", "wrong-definition"],
)
def test_integrity_finding_still_blocks_an_otherwise_advisory_draft(attribute, failure, reason):
    binding = SimpleNamespace(bound="The protocol was reviewed [source](evidence/source.json).")
    assert _evaluate(binding).eligible
    setattr(binding, attribute, failure)
    blocked = _evaluate(binding)
    assert not blocked.eligible
    assert blocked.reason == reason


def test_unanswered_question_still_blocks_an_otherwise_advisory_draft():
    binding = SimpleNamespace(bound="The protocol was reviewed [source](evidence/source.json).")
    assert _evaluate(binding).eligible
    binding.question_coverage_findings = [ValidationFinding(
        validator="writer_question_coverage", severity="error", message="A planned answer is missing.",
        detail={"reason_code": "writer_question_part_uncovered"},
    )]
    blocked = _evaluate(binding)
    assert not blocked.eligible
    assert blocked.blocking_findings[0].reason == "missing_host_repair_facts"


def test_style_warning_cannot_supersede_an_integrity_audit():
    assert _evaluate().eligible
    mismatch = ValidationFinding(
        validator="manuscript_quality", severity="error", message="The methods contradict the registered source.",
        detail={"findings": [{
            "code": "MANUSCRIPT_METHOD_RECORD_CONTRADICTION", "section": "Methods", "severity": "error",
        }]},
    )
    binding = SimpleNamespace(bound="The protocol was reviewed [source](evidence/source.json).")
    blocked = evaluate_editorial_draft_eligibility(
        binding=binding, prior_feedback=(), findings=[mismatch, _style_warning()],
    )
    assert not blocked.eligible
    assert blocked.blocking_findings[0].code == "MANUSCRIPT_METHOD_RECORD_CONTRADICTION"


def test_disk_drift_still_blocks_an_otherwise_advisory_draft(tmp_path):
    path = tmp_path / "bound.md"
    bound = "The protocol was reviewed [source](evidence/source.json)."
    binding = SimpleNamespace(bound=bound, bound_path=path)
    path.write_text(bound, encoding="utf-8")
    assert _evaluate(binding, run_dir=tmp_path).eligible
    path.write_text("The draft bytes changed.", encoding="utf-8")
    blocked = _evaluate(binding, run_dir=tmp_path)
    assert not blocked.eligible
    assert blocked.reason == "bound_manuscript_disk_mismatch"


@pytest.mark.parametrize(
    ("validator", "reason"),
    [
        ("vlm_visual_qa", "figure_egress_denied"),
        ("runtime_isolation_backend_unavailable", "execution_image_identity_mismatch"),
        ("runtime_code_origin", "execution_kernel_identity_mismatch"),
        ("runtime_replan_human_review", "human_review_required"),
        ("pdf_render", "restricted_compilation_failed"),
    ],
    ids=["privacy-egress", "runtime-image", "kernel", "authority-approval", "restricted-compilation"],
)
def test_hard_gate_failure_still_blocks_an_otherwise_advisory_draft(validator, reason):
    assert _evaluate().eligible
    failure = ValidationFinding(
        validator=validator, severity="error", message="The gate refused the draft.",
        detail={"reason_code": reason},
    )
    blocked = _evaluate(extra=(failure,))
    assert not blocked.eligible
    assert blocked.reason == f"blocking_validator:{validator}"
