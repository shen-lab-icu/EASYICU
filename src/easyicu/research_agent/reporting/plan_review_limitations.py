"""State in Limitations what the approved plan's scientific review left to the study.

A run whose plan the researcher approved carries the scientific review of that
plan (``scientific_plan_review.json``), bound into the approval by its digest.
A ``major`` finding the review routes to ``study_authority_change`` is a
design limitation the study kept instead of revising: approving the plan does
not repair it, so the manuscript states it.  The Writer is not asked to.  The
host places one fixed sentence per such finding code at the top of
``## Limitations``, after the source method facts, and fails closed after the
provenance filters when one did not survive.

The sentences are manuscript prose, not the reviewer's message, which
addresses the researcher and may quote a criterion with numbers no evidence
registers.  Each sentence holds for every way its code is raised, states no
number and no window, and avoids the vocabulary the claim policy reads as a
scientific assertion, so the unchanged policy keeps it as context prose that
cites the review.  A code that reaches the manuscript without a sentence stops
the manuscript with a typed reason; it is never skipped.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence

from pydantic import ValidationError

from ..authority.evidence_store import EvidenceStore
from ..authority.runtime_artifacts import verified_run_evidence_path
from ..orchestration.scientific_plan_review_gate import (
    SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID,
)
from ..planning.adjustment_authority import COVARIATE_OPERATIONALIZATION_LIMITATION
from ..planning.scientific_review import (
    PUBLICATION_AUTHORITY_ONLY_FINDINGS,
    PlanScientificFinding,
    PlanScientificReview,
    remediation_route_for_finding,
)
from ..schema import ValidationFinding
from .manuscript_method_facts import missing_bound_method_facts

#: The sentence that states each finding the manuscript must carry.
PLAN_REVIEW_LIMITATION_SENTENCES: Mapping[str, str] = MappingProxyType(
    {
        COVARIATE_OPERATIONALIZATION_LIMITATION: (
            "The adjustment set omitted covariates that could not be operationalized "
            "on the bound data, so residual confounding from those variables cannot "
            "be ruled out"
        ),
        "POPULATION_CRITERION_NOT_APPLIED": (
            "A population criterion in the analysis plan was not applied to the "
            "analysed data, so the analysed cohort is broader than the "
            "population the plan describes"
        ),
        "POPULATION_SCOPE_AMENDMENT_DECLARED": (
            "A descriptive result is reported for a population that differs from "
            "the one the study first specified for it; the change was declared "
            "and reviewed before the analysis, so that result does not describe "
            "the originally specified population"
        ),
        "UNADJUSTED_ASSOCIATION_NOT_ARTICLE_GRADE": (
            "The primary comparison was not adjusted for confounding; it "
            "describes crude differences in outcomes between the compared groups "
            "and does not estimate an association independent of other patient "
            "characteristics"
        ),
        "ADJUSTMENT_RATIONALE_OR_TIMING_UNBOUND": (
            "Not every covariate in the adjustment set had a reviewed clinical "
            "rationale and a confirmed baseline timing, so residual confounding, "
            "and adjustment for variables measured after baseline, cannot be "
            "ruled out"
        ),
        "COHORT_SELECTS_ON_OUTCOME": (
            "Inclusion in the cohort depended on the outcome or on a variable "
            "used to define it, so the reported outcomes are conditional on that "
            "selection, are subject to selection bias, and do not describe all "
            "eligible patients"
        ),
        "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE": (
            "No sensitivity analysis distinct from the primary specification "
            "was available on the supplied data; this run was authorized for "
            "analysis results with that limitation recorded rather than "
            "independent robustness evaluation"
        ),
        "ROBUSTNESS_AXES_TOO_NARROW": (
            "The analysis plan covered fewer distinct robustness dimensions "
            "than the study family calls for; this run was authorized for "
            "analysis results with that narrower robustness coverage recorded"
        ),
        "SCIENTIFIC_CAPABILITY_DOWNGRADED_TO_ANALYSIS_ONLY": (
            "This run was downgraded to analysis results only because the "
            "selected capability has no reportable claim ceiling"
        ),
    }
)

_LITERATURE_SOURCE_VERIFICATION_SENTENCE = (
    "A cited literature reference in the analysis plan did not pass "
    "source-integrity verification, so literature-backed design and "
    "novelty claims remain unverified and withheld"
)
_LITERATURE_SEARCH_COMPARATOR_SENTENCE = (
    "Reproducible current literature retrieval or screened comparator "
    "coverage was not established before execution, so prior-art and "
    "novelty claims are withheld"
)
_LITERATURE_METHOD_BINDING_SENTENCE = (
    "Not every planned analytical method or design element was explicitly "
    "bound to a verified literature source, so publication-grade "
    "methodological positioning is withheld"
)
_NOVELTY_POSITIONING_SENTENCE = (
    "Independent novelty positioning against comparable published studies "
    "was not established, so novelty and publication claims are withheld"
)
_ARTICLE_ASSEMBLY_ROLES_SENTENCE = (
    "Planned figure or article content roles required for a formal "
    "manuscript were incomplete, so publication readiness is withheld"
)

#: Sentences for Class-B publication/literature/novelty/clinical-definition
#: authority findings that do not block analysis-only approval but must still
#: be stated automatically in Limitations.
PUBLICATION_AUTHORITY_LIMITATION_SENTENCES: Mapping[str, str] = MappingProxyType(
    {
        "LITERATURE_SOURCE_INTEGRITY_INVALID": _LITERATURE_SOURCE_VERIFICATION_SENTENCE,
        "LITERATURE_SOURCE_EVIDENCE_UNVERIFIED": _LITERATURE_SOURCE_VERIFICATION_SENTENCE,
        "TOP_JOURNAL_LITERATURE_SEARCH_NOT_ESTABLISHED": _LITERATURE_SEARCH_COMPARATOR_SENTENCE,
        "LITERATURE_SEARCH_QUERY_NOT_RECORDED": _LITERATURE_SEARCH_COMPARATOR_SENTENCE,
        "DIRECT_COMPARATOR_NOT_ESTABLISHED": _LITERATURE_SEARCH_COMPARATOR_SENTENCE,
        "DESIGN_ANALOGUE_NOT_ESTABLISHED": _LITERATURE_SEARCH_COMPARATOR_SENTENCE,
        "RECENT_DIRECT_COMPARATOR_NOT_ESTABLISHED": _LITERATURE_SEARCH_COMPARATOR_SENTENCE,
        "RECENT_DESIGN_ANALOGUE_NOT_ESTABLISHED": _LITERATURE_SEARCH_COMPARATOR_SENTENCE,
        "DIRECT_COMPARATOR_NOT_BOUND_TO_PRIMARY_PLAN": _LITERATURE_METHOD_BINDING_SENTENCE,
        "DESIGN_ANALOGUE_NOT_BOUND_TO_PRIMARY_PLAN": _LITERATURE_METHOD_BINDING_SENTENCE,
        "SCIENTIFIC_STEP_METHOD_SOURCE_NOT_BOUND": _LITERATURE_METHOD_BINDING_SENTENCE,
        "METHOD_SOURCE_DESIGN_ELEMENT_UNSUPPORTED": _LITERATURE_METHOD_BINDING_SENTENCE,
        "APPLICABLE_METHOD_LAYERS_NOT_BOUND": _LITERATURE_METHOD_BINDING_SENTENCE,
        "LITERATURE_DESIGN_ROUTE_NOT_EXPLICIT": _LITERATURE_METHOD_BINDING_SENTENCE,
        "NOVELTY_NOT_ESTABLISHED": _NOVELTY_POSITIONING_SENTENCE,
        "NOVELTY_POSITIONING_REVIEW_REQUIRED": _NOVELTY_POSITIONING_SENTENCE,
        "FIGURE_ROLE_COVERAGE_INCOMPLETE": _ARTICLE_ASSEMBLY_ROLES_SENTENCE,
        "ARTICLE_CONTENT_ROLES_INCOMPLETE": _ARTICLE_ASSEMBLY_ROLES_SENTENCE,
        "CLINICAL_DEFINITION_INDEPENDENT_REVIEW_PENDING": (
            "Independent clinician review of a clinical definition used in the "
            "analysis plan remains pending, so publication claims relying on "
            "that definition are withheld"
        ),
        "CLINICAL_DEFINITION_DATABASE_CONFORMANCE_NOT_ESTABLISHED": (
            "Algorithm-level conformance of a clinical definition in the "
            "analysis database has not been established, so publication claims "
            "relying on that phenotype definition are withheld"
        ),
        "BASELINE_SEVERITY_CONFOUNDER_UNAVAILABLE": (
            "No pre-exposure baseline illness severity score was available in "
            "the bound dataset for default confounding adjustment, so residual "
            "confounding by baseline illness severity cannot be excluded"
        ),
        "COMORBIDITY_CONFOUNDER_UNAVAILABLE": (
            "No pre-exposure comorbidity index was available in the bound "
            "dataset for default confounding adjustment, so residual "
            "confounding by chronic comorbidity burden cannot be excluded"
        ),
        "EXPLICIT_ADJUSTMENT_OMITS_MENU_CONFOUNDER_CATEGORIES": (
            "The prespecified adjustment roster was preserved as specified "
            "and omits available baseline severity or comorbidity confounder "
            "categories, so residual confounding from those omitted domains "
            "cannot be excluded"
        ),
    }
)

PLAN_REVIEW_LIMITATION_UNMAPPED = "writer_plan_review_limitation_unmapped"
PLAN_REVIEW_UNVERIFIED = "writer_plan_review_unverified"
PLAN_REVIEW_LIMITATIONS_MISSING = "writer_plan_review_limitations_missing"


class PlanReviewLimitationError(ValueError):
    """The approved review's limitations cannot be stated."""

    def __init__(
        self, reason_code: str, message: str, *, codes: Sequence[str] = ()
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.codes = tuple(codes)


@dataclass(frozen=True)
class PlanReviewLimitation:
    """One limitation the approved review left to the study, as Limitations states it."""

    code: str
    text: str
    #: The digest of the review the sentence was read from.
    source_sha256: str
    section: str = "limitations"

    @property
    def source_field(self) -> str:
        return f"{SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID}.findings.{self.code}"

    @property
    def scaffold(self) -> str:
        return f"{self.text} {{evidence:{SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID}}}."


def states_a_manuscript_limitation(finding: PlanScientificFinding) -> bool:
    """Whether the study kept this finding as a limitation of its design."""

    return (
        finding.severity == "major"
        and (
            remediation_route_for_finding(finding) == "study_authority_change"
            or finding.code == "DESCRIPTIVE_INTERVALS_WITHHELD_WITHOUT_PATIENT_GROUPING"
            or finding.code in PUBLICATION_AUTHORITY_ONLY_FINDINGS
            or finding.code in PUBLICATION_AUTHORITY_LIMITATION_SENTENCES
        )
    )


def load_plan_review_limitations(
    *, root: Path, records: Sequence[Any]
) -> tuple[PlanReviewLimitation, ...]:
    """The limitations of the run's bound plan review; none without a review."""

    record = next(
        (
            item
            for item in records
            if getattr(item, "evidence_id", None) == SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID
        ),
        None,
    )
    if record is None:
        return ()
    path = verified_run_evidence_path(root, record)
    if path is None:
        raise PlanReviewLimitationError(
            PLAN_REVIEW_UNVERIFIED,
            "The plan review's bytes no longer match the review the plan was "
            "approved with.",
        )
    try:
        review = PlanScientificReview.model_validate_json(
            Path(path).read_text(encoding="utf-8")
        )
    except (OSError, UnicodeDecodeError, ValidationError) as exc:
        raise PlanReviewLimitationError(
            PLAN_REVIEW_UNVERIFIED, "The plan review could not be read."
        ) from exc
    codes = tuple(
        dict.fromkeys(
            finding.code
            for finding in review.findings
            if states_a_manuscript_limitation(finding)
        )
    )
    sentences = {
        **PLAN_REVIEW_LIMITATION_SENTENCES,
        **PUBLICATION_AUTHORITY_LIMITATION_SENTENCES,
    }
    for finding in review.findings:
        if (finding.code == "DESCRIPTIVE_INTERVALS_WITHHELD_WITHOUT_PATIENT_GROUPING"
                and finding.descriptive_interval_limitation is not None):
            sentences[finding.code] = finding.descriptive_interval_limitation.text
    unmapped = [code for code in codes if code not in sentences]
    if unmapped:
        raise PlanReviewLimitationError(
            PLAN_REVIEW_LIMITATION_UNMAPPED,
            "The approved plan review left limitations the manuscript has no "
            f"sentence for: {', '.join(unmapped)}.",
            codes=unmapped,
        )
    seen_texts: set[str] = set()
    limitations: list[PlanReviewLimitation] = []
    for code in codes:
        text = sentences[code]
        if text in seen_texts:
            continue
        seen_texts.add(text)
        limitations.append(
            PlanReviewLimitation(
                code=code,
                text=text,
                source_sha256=str(record.sha256),
            )
        )
    return tuple(limitations)


def _finding(error: PlanReviewLimitationError) -> ValidationFinding:
    return ValidationFinding(
        validator="evidence_bound_writer",
        severity="error",
        message=str(error),
        detail={"reason_code": error.reason_code, "finding_codes": list(error.codes)},
    )


def writer_plan_review_limitations(
    evidence: EvidenceStore,
) -> tuple[tuple[PlanReviewLimitation, ...], Optional[ValidationFinding]]:
    """The limitations the Writer's Limitations carries, or why none can be stated."""

    try:
        return (
            load_plan_review_limitations(
                root=evidence.root, records=evidence.records()
            ),
            None,
        )
    except PlanReviewLimitationError as exc:
        return (), _finding(exc)


def audit_bound_plan_review_limitations(
    bound: str,
    *,
    evidence: EvidenceStore,
    per_step_records: Sequence[Mapping[str, Any]],
) -> Optional[ValidationFinding]:
    """Fail closed when a stated limitation did not survive provenance validation.

    A review that cannot be read, or a limitation without a sentence, was
    already reported where the limitations are placed, as an error.
    """

    limitations, failure = writer_plan_review_limitations(evidence)
    if failure is not None:
        return None
    missing = missing_bound_method_facts(
        bound,
        limitations,
        lambda text: evidence.bind_manuscript(
            text, per_step_records=per_step_records, reader_labels=None
        ),
    )
    if not missing:
        return None
    return ValidationFinding(
        validator="evidence_bound_writer",
        severity="error",
        message=(
            "A limitation the approved plan review left to the study did not "
            "survive manuscript provenance validation."
        ),
        detail={
            "reason_code": PLAN_REVIEW_LIMITATIONS_MISSING,
            "source_fields": list(missing),
        },
    )


__all__ = [
    "PLAN_REVIEW_LIMITATIONS_MISSING",
    "PLAN_REVIEW_LIMITATION_SENTENCES",
    "PLAN_REVIEW_LIMITATION_UNMAPPED",
    "PLAN_REVIEW_UNVERIFIED",
    "PUBLICATION_AUTHORITY_LIMITATION_SENTENCES",
    "PlanReviewLimitation",
    "PlanReviewLimitationError",
    "audit_bound_plan_review_limitations",
    "load_plan_review_limitations",
    "states_a_manuscript_limitation",
    "writer_plan_review_limitations",
]
