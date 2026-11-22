"""Publication-authority-only findings automatically emit deduplicated Limitations sentences.

Synthetic reviews and manuscript scaffolds only.
"""

from __future__ import annotations

from pathlib import Path
import re

from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementMode,
    EvidenceStore,
)
from easyicu.research_agent.planning.scientific_review import (
    PUBLICATION_AUTHORITY_ONLY_FINDINGS,
    PlanScientificFinding,
    PlanScientificReview,
)
from easyicu.research_agent.reporting.manuscript_method_facts import (
    place_manuscript_method_facts,
)
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.manuscript_quality import audit_manuscript_quality
from easyicu.research_agent.reporting.plan_review_limitations import (
    PLAN_REVIEW_LIMITATION_UNMAPPED,
    PUBLICATION_AUTHORITY_LIMITATION_SENTENCES,
    audit_bound_plan_review_limitations,
    states_a_manuscript_limitation,
    writer_plan_review_limitations,
)

REVIEW_ID = "scientific_plan_review"
CLINICAL_DEF_CODES = (
    "CLINICAL_DEFINITION_INDEPENDENT_REVIEW_PENDING",
    "CLINICAL_DEFINITION_DATABASE_CONFORMANCE_NOT_ESTABLISHED",
)
BASE_MANUSCRIPT = (
    "# Synthetic ICU cohort analysis\n\n"
    "## Introduction\n\n"
    "Observational cohort design context.\n\n"
    "## Methods\n\n"
    "A synthetic cohort design was prespecified.\n\n"
    "## Discussion\n\n"
    "Interpretation remains bounded by the study design.\n\n"
    "## Limitations\n\n"
    "The study is observational.\n\n"
    "## Conclusion\n"
)


def _major_finding(
    code: str,
    *,
    dimension: str = "literature",
    remediation_route: str = "external_evidence",
) -> PlanScientificFinding:
    return PlanScientificFinding(
        code=code,
        severity="major",
        dimension=dimension,
        message=f"Synthetic publication-authority finding for {code}.",
        remediation="Obtain independent evidence before publication claims.",
        remediation_route=remediation_route,
    )


def _store(tmp_path: Path, findings: list[PlanScientificFinding]) -> EvidenceStore:
    review = PlanScientificReview(
        status="analysis_only",
        approval_allowed=True,
        top_journal_candidate=False,
        score=72,
        dimension_scores={},
        findings=findings,
        context_sha256="a" * 64,
        plan_sha256="b" * 64,
        literature_sha256="c" * 64,
        figure_strategy_sha256="d" * 64,
        generated_at="2026-11-22T00:00:00Z",
    )
    source = tmp_path / "scientific_plan_review.json"
    source.write_text(review.model_dump_json(indent=2), encoding="utf-8")
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    store.register_file(
        kind="log",
        source_path=source,
        description="Pre-execution scientific review of the exact synthetic plan.",
        evidence_id=REVIEW_ID,
        producer="plan_scientific_review",
        generation_mode="deterministic_skill",
    )
    return store


def test_every_publication_authority_code_has_a_plain_non_numeric_sentence() -> None:
    for code in CLINICAL_DEF_CODES:
        assert code in PUBLICATION_AUTHORITY_ONLY_FINDINGS

    assert PUBLICATION_AUTHORITY_ONLY_FINDINGS <= set(
        PUBLICATION_AUTHORITY_LIMITATION_SENTENCES
    )
    for code in sorted(PUBLICATION_AUTHORITY_ONLY_FINDINGS):
        sentence = PUBLICATION_AUTHORITY_LIMITATION_SENTENCES[code]
        assert isinstance(sentence, str) and sentence.strip()
        assert not re.search(r"\d", sentence), f"numeric digit found in {code}: {sentence}"
        assert states_a_manuscript_limitation(_major_finding(code)) is True


def test_clinical_definition_codes_produce_distinct_limitations_once_each(
    tmp_path: Path,
) -> None:
    findings = [
        _major_finding(
            CLINICAL_DEF_CODES[0],
            dimension="icu_clinical_design",
            remediation_route="independent_review",
        ),
        _major_finding(
            CLINICAL_DEF_CODES[0],
            dimension="icu_clinical_design",
            remediation_route="independent_review",
        ),
        _major_finding(
            CLINICAL_DEF_CODES[1],
            dimension="icu_clinical_design",
            remediation_route="independent_review",
        ),
    ]
    store = _store(tmp_path, findings)

    limitations, failure = writer_plan_review_limitations(store)

    assert failure is None
    assert [item.code for item in limitations] == list(CLINICAL_DEF_CODES)
    assert len({item.text for item in limitations}) == 2

    placed, _ = place_manuscript_method_facts(BASE_MANUSCRIPT, limitations)
    safe, removed = store.enforce_evidence_bound_scaffold(placed, per_step_records=[])
    assert not removed
    bound = store.bind_manuscript(safe, per_step_records=[])
    _, _, untraced = bind_numeric_values(bound, evidence=store, per_step_records=[])
    assert not untraced
    assert (
        audit_bound_plan_review_limitations(bound, evidence=store, per_step_records=[])
        is None
    )
    for item in limitations:
        assert bound.count(item.text) == 1


def test_all_class_b_codes_yield_deduplicated_bounded_list_and_pass_quality_audit(
    tmp_path: Path,
) -> None:
    findings = [
        _major_finding(code) for code in sorted(PUBLICATION_AUTHORITY_ONLY_FINDINGS)
    ]
    store = _store(tmp_path, findings)

    limitations, failure = writer_plan_review_limitations(store)

    assert failure is None
    assert len(limitations) >= 2
    assert len(limitations) < len(PUBLICATION_AUTHORITY_ONLY_FINDINGS)
    assert len(limitations) <= 10
    texts = [item.text for item in limitations]
    assert len(texts) == len(set(texts)), "identical sentences must be emitted once"

    placed, _ = place_manuscript_method_facts(BASE_MANUSCRIPT, limitations)
    safe, removed = store.enforce_evidence_bound_scaffold(placed, per_step_records=[])
    assert not removed
    bound = store.bind_manuscript(safe, per_step_records=[])
    _, _, untraced = bind_numeric_values(bound, evidence=store, per_step_records=[])
    assert not untraced
    assert (
        audit_bound_plan_review_limitations(bound, evidence=store, per_step_records=[])
        is None
    )

    quality = audit_manuscript_quality(bound, require_administrative_sections=False)
    limitation_findings = [
        f
        for f in quality.findings
        if f.code in {"MANUSCRIPT_REPEATED_SENTENCE", "MANUSCRIPT_REPEATED_PARAGRAPH"}
        or f.section == "Limitations"
    ]
    assert limitation_findings == []


def test_unmapped_non_blocking_code_outside_registry_still_raises_typed_error(
    tmp_path: Path,
) -> None:
    store = _store(
        tmp_path,
        [
            _major_finding(
                "UNMAPPED_SYNTHETIC_AUTHORITY_LIMITATION",
                dimension="statistical_design",
                remediation_route="study_authority_change",
            )
        ],
    )

    limitations, failure = writer_plan_review_limitations(store)

    assert limitations == ()
    assert failure is not None and failure.severity == "error"
    assert failure.detail["reason_code"] == PLAN_REVIEW_LIMITATION_UNMAPPED
    assert failure.detail["finding_codes"] == ["UNMAPPED_SYNTHETIC_AUTHORITY_LIMITATION"]
