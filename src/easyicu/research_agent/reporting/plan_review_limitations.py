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

import math
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, ValidationError

from ..authority.evidence_store import EvidenceStore
from ..authority.runtime_artifacts import verified_run_evidence_path
from ..orchestration.scientific_plan_review_gate import (
    SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID,
)
from ..planning.adjustment_authority import COVARIATE_OPERATIONALIZATION_LIMITATION
from ..planning.outcome_requirements import OUTCOME_REQUIREMENTS_FACT, RequestedOutcomeRequirement
from ..planning.question_quote import QuestionQuoteMatcher
from ..planning.question_requirements import UNANSWERED_REQUIREMENTS_FACT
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
PLAN_REVIEW_ABSTRACT_SCOPE = "writer_plan_review_abstract_scope"
PLAN_REVIEW_OUTCOME_RESULT_MISSING = "writer_requested_outcome_result_missing"


class _UnansweredRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    quote: str
    disposition: Literal["not_covered", "capability_gap", "adopted_default_with_limitation"]
    design_gap: dict[str, Any] | None = None


def _reviewed_outcomes(review: PlanScientificReview) -> tuple[RequestedOutcomeRequirement, ...]:
    return tuple(
        RequestedOutcomeRequirement.model_validate(row)
        for row in review.facts.get(OUTCOME_REQUIREMENTS_FACT, ())
    )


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
    fact_field: str | None = None
    omitted_outcome_aliases: tuple[str, ...] = ()
    design_clause_unmet: bool = False

    @property
    def source_field(self) -> str:
        if self.fact_field:
            return f"{SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID}.facts.{self.fact_field}"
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


def _load_plan_review(
    *, root: Path, records: Sequence[Any]
) -> tuple[PlanScientificReview, str] | None:
    record = next(
        (
            item
            for item in records
            if getattr(item, "evidence_id", None) == SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID
        ),
        None,
    )
    if record is None:
        return None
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
    return review, str(record.sha256)


def load_plan_review_limitations(
    *, root: Path, records: Sequence[Any]
) -> tuple[PlanReviewLimitation, ...]:
    """The limitations of the run's bound plan review; none without a review."""
    loaded = _load_plan_review(root=root, records=records)
    if loaded is None:
        return ()
    review, source_sha256 = loaded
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
                source_sha256=source_sha256,
            )
        )
    try:
        outcomes = _reviewed_outcomes(review)
        omissions = tuple(
            _UnansweredRequirement.model_validate(row)
            for row in review.facts.get(UNANSWERED_REQUIREMENTS_FACT, ())
        )
    except (TypeError, ValidationError) as exc:
        raise PlanReviewLimitationError(
            PLAN_REVIEW_UNVERIFIED, "The approved question scope could not be read."
        ) from exc

    for index, outcome in enumerate(outcomes):
        if not outcome.owner_step_ids:
            limitations.append(PlanReviewLimitation(
                code="question_requirement_capability_gap",
                text=outcome.limitation,
                source_sha256=source_sha256,
                fact_field=f"{OUTCOME_REQUIREMENTS_FACT}.{index}",
                omitted_outcome_aliases=(*outcome.aliases, outcome.label),
            ))
    for index, omission in enumerate(omissions):
        quote = " ".join(omission.quote.split()).rstrip(".?!。？！")
        gap = omission.design_gap
        is_design_gap = bool(gap and gap.get("reason_code") == "design_clause_unsatisfiable_under_design"
                             and gap.get("clause") == omission.quote
                             and gap.get("design_family") == "landmark_survival")
        if gap and not is_design_gap:
            raise PlanReviewLimitationError(PLAN_REVIEW_UNVERIFIED, "The approved design gap could not be verified.")
        text = f"This study partially answers the research question because the requested item (“{quote}”) was not carried out as specified"
        if is_design_gap:
            try:
                cutoff, start = float(gap["prevalent_exposure_cutoff_hours"]), float(gap["followup_start_hours"])
                if not (math.isfinite(cutoff) and math.isfinite(start) and cutoff < start):
                    raise ValueError("invalid cutoff")
            except (KeyError, TypeError, ValueError) as exc:
                raise PlanReviewLimitationError(PLAN_REVIEW_UNVERIFIED, "The approved design gap timing could not be verified.") from exc
            text = (f"This study partially answers the research question: the requested clause (“{quote}”) was not met; "
                    "the landmark design retains exposure occurring between the prevalent-exposure cutoff "
                    "and the landmark, where follow-up starts; alternatives include time-varying exposure analysis "
                    "or clone-censor-weight target-trial emulation, "
                    "subject to their required inputs and reviewed authority")
        limitations.append(PlanReviewLimitation(
            code=f"question_requirement_{omission.disposition}",
            text=text,
            source_sha256=source_sha256,
            fact_field=f"{UNANSWERED_REQUIREMENTS_FACT}.{index}",
            design_clause_unmet=is_design_gap,
        ))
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
    """Fail closed when a stated limitation did not survive provenance validation."""

    limitations, failure = writer_plan_review_limitations(evidence)
    if failure is not None:
        return failure
    return audit_plan_review_scope(
        bound,
        limitations,
        lambda text: evidence.bind_manuscript(
            text, per_step_records=per_step_records, reader_labels=None
        ),
    )


def audit_plan_review_scope(
    manuscript: str, limitations: Sequence[PlanReviewLimitation], bind: Callable[[str], str],
) -> Optional[ValidationFinding]:
    """Verify the scope of a release candidate against its review-bound sentences."""
    missing = missing_bound_method_facts(manuscript, limitations, bind)
    if not missing:
        return _abstract_scope_finding(manuscript, limitations)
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


def _abstract_scope_finding(
    bound: str, limitations: Sequence[PlanReviewLimitation],
) -> Optional[ValidationFinding]:
    omitted = [item for item in limitations if item.omitted_outcome_aliases]
    abstract = re.search(r"^##[ \t]+(?:Abstract|摘要)[ \t]*\n(.*?)(?=^##[ \t]+|\Z)", bound, re.M | re.S | re.I)
    design_gaps = [item for item in limitations if item.design_clause_unmet]
    if not (omitted or design_gaps) or abstract is None:
        return None
    abstract_text = re.sub(r"<!--.*?(?:-->|\Z)", "", abstract.group(1), flags=re.S)
    abstract_text = re.sub(r"[_\-‐‑–—]+", " ", abstract_text)
    matcher = QuestionQuoteMatcher(abstract_text)
    affected = [
        item.source_field for item in omitted
        if _unqualified_outcome_mention(matcher, item.omitted_outcome_aliases)
    ]
    # Explicit positive assertions of the excluded-prevalent-exposure clause
    # contradict this approved scope. Negative statements remain permissible.
    for sentence in re.split(r"(?<=[.!?。！？])\s*|\n+", abstract_text):
        positive = re.search(
            r"\b(?:exclud(?:e|ed|ing)|remov(?:e|ed|ing))\b.{0,100}\b(?:prevalent|pre[- ]existing)\s+(?:exposure|cases|users)\b.{0,80}\b(?:follow[- ]?up|landmark)\b"
            r"|\b(?:prevalent|pre[- ]existing)\s+(?:exposure|cases|users)\b.{0,80}\b(?:exclud(?:e|ed)|remov(?:e|ed))\b.{0,80}\b(?:follow[- ]?up|landmark)\b"
            r"|\b(?:exclud(?:e|ed|ing)|remov(?:e|ed|ing))\b.{0,80}\bexposures?\b.{0,40}\bbefore\s+(?:the\s+)?(?:follow[- ]?up|landmark)\b"
            r"|\bexposures?\b.{0,40}\bbefore\s+(?:the\s+)?(?:follow[- ]?up|landmark)\b.{0,80}\b(?:exclud(?:e|ed)|remov(?:e|ed))\b"
            r"|(?:排除|剔除).{0,50}(?:现患|既往)暴露.{0,40}(?:随访|地标|界标)", sentence, re.I)
        negative = positive and re.search(
            r"\b(?:not|never|did not|didn't|cannot|could not|unable to|failed to)\b|未能|没有|不能|未排除|并未",
            sentence[max(0, positive.start() - 24):positive.start() + 24], re.I)
        if positive and not negative:
            affected.extend(item.source_field for item in design_gaps)
    if re.search(
        r"\b(?:both|all)\s+(?:(?:requested|study|clinical)\s+)?(?:outcomes|endpoints)\b"
        r"|(?:两个|两项|全部|所有)(?:研究)?(?:结局|终点)",
        abstract_text, re.I,
    ):
        affected.extend(item.source_field for item in omitted)
    if not affected:
        return None
    return ValidationFinding(
        validator="evidence_bound_writer",
        severity="error",
        message="The Abstract must describe the approved partial scope without claiming an unmet requirement was satisfied.",
        detail={"reason_code": PLAN_REVIEW_ABSTRACT_SCOPE, "source_fields": affected},
    )


def _unqualified_outcome_mention(matcher: QuestionQuoteMatcher, aliases: Sequence[str]) -> bool:
    for alias in aliases:
        term = re.sub(r"[_\-‐‑–—]+", " ", alias)
        span = matcher.find(term)
        while span is not None:
            suffix = matcher.question[span.end:]
            if not re.match(r"\)?(?:\s+(?:was|were)\s+not\s+analy[sz]ed\b|\s*未(?:被)?分析)", suffix, re.I):
                return True
            span = matcher.find(term, offset=span.end)
    return False


def audit_reported_review_outcomes(
    manuscript: str, *, root: Path, review_records: Sequence[Any],
    verified_result_records: Callable[[], Sequence[Any]],
) -> Optional[ValidationFinding]:
    """Require a visible Results paragraph citing an executing owner for each covered outcome."""
    try:
        loaded = _load_plan_review(root=root, records=review_records)
        outcomes = [outcome for outcome in _reviewed_outcomes(loaded[0]) if outcome.owner_step_ids] if loaded else []
    except (PlanReviewLimitationError, TypeError, ValidationError):
        # The limitation audit reports the underlying review integrity error.
        return None
    if not outcomes:
        return None
    results = re.search(r"^##[ \t]+(?:Results|结果)[ \t]*\n(.*?)(?=^##[ \t]+|\Z)", manuscript, re.M | re.S | re.I)
    visible = re.sub(r"<!--.*?(?:-->|\Z)|```.*?(?:```|\Z)|~~~.*?(?:~~~|\Z)", "", results.group(1), flags=re.S) if results else ""
    citations_by_owner: dict[str, list[str]] = {}
    for record in verified_result_records():
        if record.kind in {"statistic", "table", "figure"} and record.produced_by_step:
            citations_by_owner.setdefault(record.produced_by_step, []).append(
                f'({record.relative_path} "sha256={record.sha256[:8]}")'
            )
    paragraphs = re.split(r"\n\s*\n", visible)
    missing = [
        outcome.label for outcome in outcomes
        if not any(
            any(citation in paragraph for owner in outcome.owner_step_ids
                for citation in citations_by_owner.get(owner, ()))
            and _result_names_outcome(paragraph, outcome)
            for paragraph in paragraphs
        )
    ]
    if not missing:
        return None
    return ValidationFinding(
        validator="writer_question_coverage",
        severity="error",
        message="The Results lack an evidence-bound result for the requested outcomes: " + ", ".join(missing) + ".",
        detail={"reason_code": PLAN_REVIEW_OUTCOME_RESULT_MISSING, "outcomes": missing, "repair_facts": []},
    )


def _result_names_outcome(paragraph: str, outcome: RequestedOutcomeRequirement) -> bool:
    prose = re.sub(r"\[[^\]]*\]\([^\n]*?\)", "", paragraph)
    matcher = QuestionQuoteMatcher(re.sub(r"[_\-‐‑–—]+", " ", prose))
    return _unqualified_outcome_mention(matcher, (*outcome.aliases, outcome.label))


__all__ = [
    "PLAN_REVIEW_LIMITATIONS_MISSING",
    "PLAN_REVIEW_LIMITATION_SENTENCES",
    "PLAN_REVIEW_LIMITATION_UNMAPPED",
    "PLAN_REVIEW_UNVERIFIED",
    "PUBLICATION_AUTHORITY_LIMITATION_SENTENCES",
    "PlanReviewLimitation",
    "PlanReviewLimitationError",
    "audit_bound_plan_review_limitations",
    "audit_plan_review_scope",
    "audit_reported_review_outcomes",
    "load_plan_review_limitations",
    "states_a_manuscript_limitation",
    "writer_plan_review_limitations",
]
