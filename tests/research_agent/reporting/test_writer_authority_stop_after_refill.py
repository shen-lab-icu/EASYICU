from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementError
from easyicu.research_agent.reporting import manuscript_audit_repair
from easyicu.research_agent.reporting.manuscript_audit_repair import run_manuscript_audit_repair
from easyicu.research_agent.reporting.manuscript_draft_delivery import stop_for_integrity_codes
from easyicu.research_agent.reporting.manuscript_labels import (
    DEFINITION_NOT_FROM_DICTIONARY,
    DefinitionAuditFinding,
)
from easyicu.research_agent.reporting.write_phase import _DraftStageResult


def test_failed_host_refill_keeps_the_original_writer_authority_stop():
    original = "## Results\n\nThe recorded endpoint was summarized {evidence:study_summary}.\n"
    candidate = "## Results\n\nThe recorded endpoint was summarized for the whole study cohort.\n"

    def draft(request):
        return _DraftStageResult((), (), None, None, candidate if request else original)

    def bind(draft_result):
        if draft_result.host_refill_sections:
            raise EvidenceEnforcementError("MANUSCRIPT_UNVERIFIED_EVIDENCE")
        return SimpleNamespace(bound=draft_result.scaffold)

    def section_errors(draft_result, _binding):
        if draft_result.scaffold == original:
            return {"results": ("MANUSCRIPT_REQUIRED_SECTION_INCOMPLETE: Add result interpretation.",)}
        return {}

    with pytest.raises(EvidenceEnforcementError, match="^MANUSCRIPT_REPAIR_AUTHORITY_CHANGED") as stop:
        run_manuscript_audit_repair(
            draft=draft, bind=bind, section_errors=section_errors, findings=[], run_dir=None, evidence=None,
        )
    assert stop.value.detail["check"] == "section_tokens"


def test_typed_binding_stop_recovers_a_verified_definition_through_rebinding(monkeypatch):
    unsupported = "The threshold was drawn from a different definition."
    recorded = "Recorded definition for the study index: elevated relative to the baseline reading."
    required = recorded + " {evidence:study_dictionary}."
    original = f"## Methods\n\n{unsupported}\n"
    corrected = f"## Methods\n\n{required}\n"
    finding = DefinitionAuditFinding(
        kind="paraphrase", section="methods", concept_name="study_index", reader_label="study index",
        offending_sentence=unsupported, recorded_definition=recorded, required_sentence=required,
        code=DEFINITION_NOT_FROM_DICTIONARY, reason="different source wording",
    )
    monkeypatch.setattr(
        manuscript_audit_repair, "audit_recorded_definitions",
        lambda text, *_args, **_kwargs: (finding,) if text == original else (),
    )
    bound_candidates = []

    def draft(request):
        return _DraftStageResult((), (), None, None, corrected if request else original)

    def bind(draft_result):
        bound_candidates.append(draft_result.scaffold)
        if draft_result.scaffold == original:
            raise stop_for_integrity_codes(
                ("MANUSCRIPT_UNSUPPORTED_RESULT_CLAIM",),
                {"unsupported_scientific_claim_sentences": [unsupported]},
            )
        assert draft_result.scaffold == corrected
        return SimpleNamespace(bound=recorded)

    _, binding = run_manuscript_audit_repair(
        draft=draft, bind=bind, section_errors=lambda *_: {}, findings=[], run_dir=None,
        evidence=None, context=SimpleNamespace(variables=[]),
    )
    assert bound_candidates == [original, corrected]
    assert binding.bound == recorded
