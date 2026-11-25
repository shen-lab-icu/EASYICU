"""What a question explicitly asks its plan to answer, and whether the plan does.

Owner
-----
A question can ask for more than its design: a comparison of the model it
builds with an existing score or model, a named subgroup, a named estimand,
another named analysis.  The family-spec Planner states each such requirement
in the words that state it (``FamilyPlanSpec.question_requirements``).  This
module holds that statement to the question's words and to the run's
concepts, judges after the plan is compiled whether the plan answers each
requirement, and names every one it does not, so a requirement is never
dropped silently.

What the host can verify, it verifies:

* compound methods requests are judged clause by clause against recorded plan
  statements and defaults with provenance; a missing clause alone is reported;
* a question-named exposure needs an analysis owner, rather than a definition.
  A single-exposure family leaves an explicit choice for the plan review;
* typed delivery requirements use the browser's product-file contract and
  require matching typed owners in the plan. Old untyped records use a
  conservative reader for complete delivery clauses;
* the quote matches a contiguous span of the question (``planning.question_quote``);
* every concept is one the run offers;
* a benchmark is answered only by a step whose action compares models on the
  same rows (``BENCHMARK_ACTIONS``) and reads the benchmark's concept.  A
  concept read as a predictor answers no benchmark.  On the family route only
  the prediction template drafts such a step, for an existing score or
  probability the host offers; without one a benchmark is a capability gap
  there, whatever the Planner claims;
* a subgroup is answered only by a subgroup-capable step (``SUBGROUP_ACTIONS``)
  that reads its concept, with the same rule for a family template, or by an
  analysis step that reports the outcome in each level of that very grouping
  (its exposure-outcome distribution's exposure);
* a requirement of any other kind (an estimand, another analysis) is
  unanswered when no analysis step reads one of its concepts.  A sealed
  owner that analyses concepts through its authority rather than naming them
  in its inputs (the signed trajectory candidate owner fits the sealed
  coordinates' representation) reads them, as the authority's disclosure
  says (``sealed_owner_concepts``).

What it cannot verify, it shows as a claim, never as verified, and a note is
not evidence: an estimand or analysis whose concepts analysis steps read, or
that names none, is attested by the plan (reading a concept is not doing the
analysis the question names); a concept stated only to define another element
is shown with what it defines.

A gap is the capability-gap shape every Planner route declares
(``progressive_contract.ProgressiveCapabilityGap``), here with the element it
concerns and why.  The host checks a declared gap against the study
(``planning.capability_gap``, injected as ``check_gap``): the spec parser
returns one the context contradicts to the Planner, and the record states how
each gap was checked.  A gap the host decides itself is verified by the
method sets above.

Every concept the question names (``NamedQuestionConcept``: the Web reader's
reading, bound to the source's columns, with every column the same name or
the concept dictionary relates to it) must be accounted for by a stated
requirement on the family route, where the spec is refused until it is.  The
outline route states no requirements yet, so there each named concept other
than a sealed coordinate is a visible warning naming the steps that read it.

The coverage rows are the requirement-coverage owner's
(``planning.requirement_coverage``), one per requirement and concept.

The conversation's host-verified ``stated_subgroups`` bind every route through
``stated_subgroup_coverage`` in scientific review, even when the outline states
no requirements. Each needs a subgroup-capable analysis reading the concept;
source gaps and families without a subgroup owner remain explicit stops.

The pipeline shapes a plan after planning (measurement companions, product
references, compiled steps, the step cap), so the plan a review request
offers is judged again (:func:`question_requirements_on_plan_under_review`),
from the planning record alone: it carries everything a judgment reads of the
study.  That judgment is a second record, bound to the digest of the plan it
judged; the planning record stays as written.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import (
    Any,
    Callable,
    Collection,
    Iterable,
    Literal,
    Mapping,
    Optional,
    Sequence,
    get_args,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

from easyicu.official_demo_sources import SOURCE_BY_ID

from ..canonical_json import canonical_sha256
from ..contracts.association_execution import primary_binary_effect_measure
from ..contracts.cohort_product_keys import sole_typed_cohort_input
from ..contracts.descriptive_execution import exposure_outcome_distribution_execution_verdict
from ..contracts.phenotype_comparison import is_host_comparison_step
from ..contracts.scientific_runtime_ownership import declared_runtime_outcomes
from ..contracts.model_tokens import BinaryEffectMeasure
from ..contracts.primary_cohort import is_host_bound_cohort_publisher
from ..contracts.product_files import (
    DeliverableKind, HOST_DELIVERY_CLARIFICATION, HOST_DELIVERY_CLARIFICATION_MESSAGE, HOST_DELIVERY_KINDS,
    HOST_DELIVERY_REASON, MANUSCRIPT_DOCUMENT_KINDS, RUN_DELIVERABLES, manuscript_request_only,
    neutral_delivery_kinds,
)
from ..research_context.question_abbreviations import (
    ph_diagnostics_requested,
    statistical_only_clinical_alias,
)
from ..research_context.export_selection import source_identity_provenance
from ..schema import AnalysisPlan, AnalysisStep, ResearchContext, ValidationFinding
from .analysis_types import canonical_analysis_family
from .outcome_requirements import RequestedOutcomeRequirement
from .progressive_contract import (
    CapabilityGapElement,
    CapabilityGapRequirement,
    ProgressiveCapabilityGap,
    fit_explanatory_text,
)
from .question_quote import (
    QUESTION_QUOTE_RULE as QUESTION_QUOTE_RULE,
    QUOTE_NOT_IN_QUESTION,
    QuestionQuoteMatcher,
    QuestionQuoteSpan,
    normalize_question_quote,
    question_sentence_spans,
)
from .requirement_coverage import (
    ANALYSIS_ROLES,
    SUBGROUP_ACTIONS,
    PlanRequirementCoverage,
    PlanRequirementCoverageRecord,
    RequirementCoverageStatus,
    cohort_accounting_owner_steps,
    concept_relatives,
    landmark_survival_design_evidence,
    measurement_audit_owner_steps,
    phenotyping_owner_steps,
    planned_delivery_evidence,
    planned_run_delivery_evidence,
    prediction_model_owner_steps,
    requested_plan_deliverables,
    sensitivity_analysis_owner_steps,
    source_population_owner_steps,
    survival_ph_diagnostics_owner_steps,
)
from .requirement_typing.source import has_source_alternatives

QUESTION_REQUIREMENTS_SCHEMA_VERSION = "easyicu.question_requirements/1"
QUESTION_REQUIREMENTS_FILENAME = "question_requirements.json"
#: The judgment of the plan a review request offers.
QUESTION_REQUIREMENTS_REVIEW_SCHEMA_VERSION = "easyicu.question_requirements_review/1"
QUESTION_REQUIREMENTS_REVIEW_FILENAME = "question_requirements_review.json"
UNANSWERED_REQUIREMENTS_FACT = "unanswered_question_requirements"
MAX_QUESTION_REQUIREMENTS = 6
# One requirement can describe the whole selected design. Its roster can
# include up to 24 variables (including fit coordinates and an endpoint).
MAX_REQUIREMENT_CONCEPTS = 24
MAX_NAMED_QUESTION_CONCEPTS = 8
#: The columns one named concept may denote, the dictionary's relatives included.
MAX_DENOTED_COLUMNS = 8

GenericRequirementKind = Literal[
    "design_rationale",
    "data_description",
    "reproducibility",
    "data_handling_statement",
    "data_source_statement",
]
RequirementKind = Literal[
    "benchmark",
    "subgroup",
    "estimand",
    "analysis",
    "cohort_accounting",
    "measurement_audit",
    "sensitivity_analysis",
    "prediction_model",
    "phenotyping",
    "definition",
    "delivery",
    "claim_boundary_statement",
    "design_rationale",
    "data_description",
    "reproducibility",
    "data_handling_statement",
    "data_source_statement",
]
KNOWN_REQUIREMENT_KINDS: frozenset[str] = frozenset(get_args(RequirementKind))
#: Closed host mapping of non-deliverable study-character requirement kinds to
#: the default manuscript sections that carry them without blocking approval.
DEFAULT_SECTION_BY_KIND: Mapping[str, str] = MappingProxyType(
    {
        "design_rationale": "Methods — Study Design and Literature Grounding",
        "data_description": "Methods & Results — Data Source and Population Description",
        "reproducibility": "Methods — Reproducibility and Statistical Software",
        "data_handling_statement": "Methods — Missing Data and Repeated-Stay Handling",
        "data_source_statement": "Methods — Data Source Statement",
    }
)
DEFAULT_SECTION_REQUIREMENT_KINDS: frozenset[str] = frozenset(DEFAULT_SECTION_BY_KIND)
CoverageClaim = Literal["plan", "capability_gap", "definition_only", "needs_choice"]
RequirementAimRole = Literal["primary", "secondary"]
_PRIMARY_KIND_BY_FAMILY = {"trajectory_clustering": "phenotyping", "prediction_model": "prediction_model"}
_DEFINITION_CONCEPTS_RULE = "For kind='definition', include at least one offered concept in concepts."
Disposition = Literal[
    "covered",
    "covered_by_default_section",
    "adopted_default_with_limitation",
    "not_covered",
    "capability_gap",
    "attested",
    "definition_only",
    "not_requested",
    "needs_clarification",
]

#: Actions that compare the study's model with another model or score on the same rows.
BENCHMARK_ACTIONS = frozenset(
    {
        "prediction.benchmark_comparison",
        "prediction.delong_ci",
        "prediction.reclassification",
    }
)
#: Why a plan cannot be approved, one code per remedy: a requirement the plan
#: could answer and does not, and one it cannot answer.  Stable: a published
#: code never changes.
QUESTION_REQUIREMENT_APPROVAL_STOPS: Mapping[str, str] = MappingProxyType(
    {
        "not_covered": "question_requirement_not_covered",
        "capability_gap": "question_requirement_capability_gap",
    }
)
#: Visible, non-blocking records.  Stable codes.
ATTESTED_REASON = "question_requirement_attested"
DEFINITION_REASON = "question_requirement_definition_stated"
DEFAULT_SECTION_REASON = "question_requirement_covered_by_default_section"
DEFAULT_HANDLING_LIMITATION_REASON = (
    "question_requirement_adopted_default_with_limitation"
)
UNKNOWN_KIND_REASON = "question_requirement_kind_unknown"
QUESTION_REQUIREMENT_NOT_COVERED_DECISION = "QUESTION_REQUIREMENT_NOT_COVERED"
QUESTION_REQUIREMENT_CAPABILITY_GAP_DECISION = "QUESTION_REQUIREMENT_CAPABILITY_GAP"
DEFAULT_HANDLING_OPTION_ID = "adopt_default_record_limitation"
DEFAULT_HANDLING_CONFIRMATION_KEY = "plan_question_requirement_default_adopted"
UNSTATED_REASON = "question_named_concept_unstated"
#: The family spec is refused until each named concept is accounted for.
UNACCOUNTED_REASON = "question_named_concept_unaccounted"
#: The run's record of the named concepts is the host's defect.
MALFORMED_REASON = "question_named_concepts_malformed"
#: The planning record cannot be read where the plan is offered for review, so
#: that plan is not judged: a fresh plan is the remedy.  Stable.
UNREADABLE_REASON = "question_requirements_unreadable"
#: Every code this owner refuses approval with.
QUESTION_REQUIREMENT_STOP_CODES: tuple[str, ...] = (
    *QUESTION_REQUIREMENT_APPROVAL_STOPS.values(),
    HOST_DELIVERY_CLARIFICATION,
    UNREADABLE_REASON,
)

#: The rule the Planner is given, case-neutral.
QUESTION_REQUIREMENTS_GUIDE = (
    "Question requirements: state every analysis or delivery the research question explicitly asks "
    "for beyond the sealed design as one question_requirements entry, quoting the "
    "question's own words: a comparison of the model or estimate with an existing score, "
    "model or estimate (benchmark), a named subgroup (subgroup), a named estimand or "
    "performance measure (estimand), counts of included/excluded rows by eligibility "
    "reason (cohort_accounting), a missingness or measurement audit (measurement_audit), "
    "a complete-case or missing-data sensitivity variant (sensitivity_analysis), "
    "a static prediction model (prediction_model), clinical subtype or trajectory "
    "clustering (phenotyping), or any other named analysis (analysis). Cohort "
    "accounting is an explicit count-reporting requirement, not definition_only; "
    "it is answered by the typed cohort/attrition owner, not an outcome model. Name the "
    "concepts each one reads. Set coverage to plan when the plan answers it, to "
    "capability_gap with the gap when this plan cannot, and use kind definition with "
    "coverage definition_only for a concept the question names only to define another "
    "element, saying in its note which element. A comparison of the model with another score or model is a benchmark, "
    "never a predictor: do not add the benchmark's concept to the model. Every concept "
    "the question names (question_named_concepts) must appear in some entry, unless it "
    "is the sealed exposure or outcome. Return [] when the question asks for nothing "
    "beyond the sealed design. Copy one contiguous span from the question for each quote, "
    "or use an offered @q anchor for the full source span. Write clauses against the source wording."
    " Delivery-only requests use kind delivery and deliverable_kinds from the host "
    "delivery contract: " + ", ".join(RUN_DELIVERABLES) + ". "
    "Quote only the requested outputs, keeping scientific requirements "
    "separate. For PDF, online preview and bibliography, the host binds owners to the "
    "confirmed Deliverables field on the plan review card. "
    "Quote a standalone instruction to reserve or withhold conclusions the evidence "
    "cannot support as kind claim_boundary_statement (concepts=[], coverage=plan). "
    "The manuscript Limitations and evidence claim policy carry that instruction. "
    "Quote generic diagnostics and sensitivity analyses as analysis; the host "
    "checks for both typed owners when both are requested. "
    "For other requirements use deliverable_kinds=[]. Quote generic requests for study design, "
    "methods and reporting separately from named scientific methods or data. Use the closed "
    "generic kinds when a clause states study character or default manuscript sections rather "
    "than a separate executable analysis step: design_rationale (literature-grounded study "
    "design rationale), data_description (data and population description), reproducibility "
    "(reproducible analysis or code/software reporting), data_handling_statement (missing-value "
    "or repeated-stay handling policy), or data_source_statement (naming the configured data "
    "source). Generic kinds must use concepts=[], deliverable_kinds=[], clauses=[], "
    "analysis_exposures=[], and coverage=plan; the host maps them to default report sections. "
    "Never classify a named clinical analysis, model, subtype, comparison, table, figure, "
    "subgroup, benchmark, or clinical concept as a generic kind. The host checks "
    "each non-generic request against the typed owners actually present in this plan."
    " Set aim_role to primary for a core objective of the research question, secondary "
    "for supporting requirements, or null when the question does not determine the role."
    " Split compound analysis requirements into clauses, each quoting a distinct part of "
    "the requirement's quote; use clauses=[] for an atomic requirement. "
    "Only kind=analysis may carry non-empty clauses; all other kinds use clauses=[]. "
    "Non-empty clauses tile the complete quote in order, with only whitespace or CJK/ASCII punctuation between or after them. "
    "For an analysis whose quote explicitly names two or more competing exposures, list every "
    "exposure in analysis_exposures and concepts, including the primary. Never set "
    "analysis_exposures or coverage needs_choice on design, alignment, missingness, stability, "
    "or methods requirements that do not name competing exposures. A definition "
    "does not replace an exposure analysis. If this family cannot carry them "
    "together, use coverage needs_choice: the review will ask whether to analyse "
    "both, keep the current primary with the other secondary, or keep only the "
    "primary. Never choose a narrower question for the user. For other items "
    "use analysis_exposures=[]."
)


#: A primary that reports a measure the question names answers it; a measure
#: the question names that no primary reports, and a risk ratio the question
#: does not name, stop approval as ``question_requirement_not_covered``.  The
#: row's reason says which.  Stable codes.
EFFECT_MEASURE_NOT_REPORTED_REASON = "question_effect_measure_not_reported"
EFFECT_MEASURE_UNREQUESTED_REASON = "question_effect_measure_unrequested"


@dataclass(frozen=True)
class StatedEffectMeasure:
    """A binary effect measure the question explicitly asks for, in its words."""

    measure: BinaryEffectMeasure
    quote: str

    def row(self) -> dict[str, str]:
        return {"measure": self.measure, "quote": self.quote}


# The words that name a measure.  A full name counts wherever it stands, except
# the Chinese names that are also everyday phrases: 风险比 is "risk than" in
# 死亡风险比对照组高, 相对风险 is "relatively risky" in 相对风险较高; those count
# only where they read as a measure.  风险比 next to HR names a hazard ratio.
_MEASURE_NAMES: tuple[tuple[BinaryEffectMeasure, "re.Pattern[str]", bool], ...] = (
    ("risk_ratio", re.compile(r"risk[\s\-]+ratios?|relative[\s\-]+risks?", re.IGNORECASE), False),
    ("risk_ratio", re.compile(r"相对危险度"), False),
    ("risk_ratio", re.compile(r"风险比|相对风险|相对危险"), True),
    ("odds_ratio", re.compile(r"odds[\s\-]+ratios?", re.IGNORECASE), False),
    ("odds_ratio", re.compile(r"比值比|优势比|比数比"), False),
)
# An abbreviation counts only as an uppercase token in a measure's context:
# "or" is a conjunction, "RR" a respiratory rate, "OR" an operating room.
_MEASURE_ABBREVIATION = re.compile(r"(?<![A-Za-z0-9])a?(RR|OR)s?(?![A-Za-z0-9])")
_ABBREVIATED = {"RR": "risk_ratio", "OR": "odds_ratio"}
_CJK_OR_FULLWIDTH = re.compile(r"[、-】㐀-鿿！-？]")
_CLAUSE_END = re.compile(r"[。；;！!？?\n]")
_NEGATED = re.compile(
    r"(?:(?:不|非|勿|别|无需|无须|不必|不需要?|不要|不用|而不是|而非|并非|不是|代替|取代|替代|除了?)"
    r"\s*(?:用|以|采用|使用|选用|报告|计算|估计|表示|给出|呈现)?"
    r"|(?:\bnot|n't|\bno|\bnever|\bwithout|\binstead\s+of|\brather\s+than|\bother\s+than"
    r"|\bavoid(?:ing)?|\bexclud(?:e|ing)|\bexcept)"
    r"(?:\s+(?:an?|the|any|use|using|report|reporting|express|expressing|as|in|terms|of|by|via))*)"
    r"\s*$",
    re.IGNORECASE,
)
_COMPARATIVE_AFTER = re.compile(r"\s*(?:较|更|越|高|低|大|小|增|升|降|减|多|少)")
_HAZARD_NEAR = re.compile(r"^\s*[（(]\s*(?:HR|hazard)", re.IGNORECASE)
_HAZARD_BEFORE = re.compile(r"(?:HR|hazard\s+ratio)\s*[（(]\s*$", re.IGNORECASE)
_MEASURE_CN_BEFORE = re.compile(
    r"(?:用|以|按|计算|报告|估计|给出|呈现|表示为|(?:校正|调整)后?的?|及|和|与|或|、|（|\()\s*$"
)
_MEASURE_CN_AFTER = re.compile(
    r"^\s*(?:$|[（()），,。.；;：:、？?！!]|RR|OR|及|和|与|或|为|是|值|估计|表示|作为)"
)
_RESPIRATORY_BEFORE = re.compile(r"respirat|呼吸", re.IGNORECASE)
_RESPIRATORY_AFTER = re.compile(
    r"^\s*(?:[<>=≤≥＜＞≦≧]|\d|次|breaths?|/\s*min|bpm|间期|间隔|interval)", re.IGNORECASE
)
_OPERATING_ROOM_BEFORE = re.compile(
    r"operating|手术室|(?:\bfrom|\bto|\bin|\binto|\bleaving|\bleft|\bentering|\bentered)\s+(?:the\s+|an?\s+)?$",
    re.IGNORECASE,
)
_ENGLISH_MEASURE_BEFORE = re.compile(
    r"(?:\badjusted|\bunadjusted|\bcrude|\breport(?:ed|ing|s)?|\bexpress(?:ed|ing)?|\bpresent(?:ed|ing)?"
    r"|\bestimat(?:e|ed|es|ing)|\bcalculat(?:e|ed|es|ing)|\bcomput(?:e|ed|es|ing)|\bas|\ban|\bthe"
    r"|\busing|\bwith|\bterms\s+of)\s*$|[(\[]\s*$",
    re.IGNORECASE,
)
_ENGLISH_MEASURE_AFTER = re.compile(
    r"^\s*(?:[)\]]|,?\s*\(?\s*95\s*%|with\s+(?:its\s+)?(?:95|confidence|CI)|and\s+(?:its\s+)?(?:95|confidence|CI)"
    r"|of\b|for\b|value|=)",
    re.IGNORECASE,
)
_MEASURE_JOINER = re.compile(r"^\s*(?:/|,|、|and|or|vs\.?|versus|和|与|或|及)\s*$", re.IGNORECASE)


def _clause_before(text: str, start: int) -> str:
    head = text[max(0, start - 40):start]
    ends = list(_CLAUSE_END.finditer(head))
    return head[ends[-1].end():] if ends else head


def _neighbour(text: str, index: int, step: int) -> str:
    while 0 <= index < len(text) and text[index].isspace():
        index += step
    return text[index] if 0 <= index < len(text) else ""


def _abbreviation_reads_as_measure(text: str, match: "re.Match[str]") -> bool:
    letters = match.group(1)
    before = _clause_before(text, match.start())
    after = text[match.end():match.end() + 24]
    if letters == "RR" and (_RESPIRATORY_BEFORE.search(before) or _RESPIRATORY_AFTER.match(after)):
        return False
    if letters == "OR" and _OPERATING_ROOM_BEFORE.search(before):
        return False
    return bool(
        _CJK_OR_FULLWIDTH.match(_neighbour(text, match.start() - 1, -1))
        or _CJK_OR_FULLWIDTH.match(_neighbour(text, match.end(), 1))
        or _ENGLISH_MEASURE_BEFORE.search(before)
        or _ENGLISH_MEASURE_AFTER.match(after)
    )


def _effect_measure_name(value: Any) -> BinaryEffectMeasure:
    if value not in get_args(BinaryEffectMeasure):
        raise ValueError(f"{value!r} is not a binary effect measure")
    return value


def question_effect_measures(question: str) -> tuple[StatedEffectMeasure, ...]:
    """The binary effect measures a question explicitly asks for, in text order.

    Deterministic and case-neutral; the host reads it from the question itself,
    never from a Planner's statement.  One reading per measure: the first
    mention that is not negated ("not", "rather than", "instead of", 不要,
    而不是, 代替 ...).  A question that names both measures asks for both.
    """

    text = str(question or "")
    found: list[tuple[int, int, BinaryEffectMeasure]] = []
    for measure, pattern, everyday in _MEASURE_NAMES:
        for match in pattern.finditer(text):
            after = text[match.end():match.end() + 24]
            before = _clause_before(text, match.start())
            if everyday and (
                _COMPARATIVE_AFTER.match(after)
                or not (_MEASURE_CN_BEFORE.search(before) or _MEASURE_CN_AFTER.match(after))
            ):
                continue
            if _HAZARD_NEAR.match(after) or _HAZARD_BEFORE.search(before):
                continue
            found.append((match.start(), match.end(), measure))
    candidates = [
        (match.start(), match.end(), _ABBREVIATED[match.group(1)], match)
        for match in _MEASURE_ABBREVIATION.finditer(text)
    ]
    for start, end, measure, match in candidates:
        if _abbreviation_reads_as_measure(text, match):
            found.append((start, end, measure))
    # An abbreviation joined to a measure already read ("OR or RR", "RR/OR")
    # is read as one too.
    for start, end, measure, match in candidates:
        if (start, end, measure) in found:
            continue
        if match.group(1) == "RR" and _RESPIRATORY_AFTER.match(text[end:end + 24]):
            continue
        if any(
            _MEASURE_JOINER.match(text[other_end:start]) or _MEASURE_JOINER.match(text[end:other_start])
            for other_start, other_end, _ in found
        ):
            found.append((start, end, measure))
    readings: dict[str, StatedEffectMeasure] = {}
    for start, end, measure in sorted(found, key=lambda item: (item[0], -item[1])):
        if measure in readings or _NEGATED.search(_clause_before(text, start)):
            continue
        readings[measure] = StatedEffectMeasure(measure, text[start:end])
    return tuple(readings.values())


#: How the host checked a gap: ``planning.capability_gap``'s verdicts.
GapVerification = Literal["verified", "unverified", "unverifiable"]
#: Checks one declared gap against the study: (verification, what the study shows).
GapCheck = Callable[[ProgressiveCapabilityGap], tuple[GapVerification, str]]


def _words(value: str) -> str:
    return " ".join(str(value or "").split())


class QuestionRequirementsError(ValueError):
    """A typed refusal of this owner's inputs; ``reason_code`` names it."""

    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(f"{reason_code}: {message}")
        self.reason_code = reason_code


INVALID_REQUIREMENT_CLAUSES = "question_requirement_clauses_invalid"
_CLAUSE_EXTRACTION_LIMITATION = (
    "The planner could not validate the breakdown of this request into source clauses. "
    "This requirement remains unanswered."
)
_QUOTE_ANCHOR = re.compile(r"(@q[1-9][0-9]*)(?::.*)?", re.DOTALL)


def requirement_quote_anchors(question: str) -> dict[str, str]:
    """Offer bounded, unique source spans as alternatives to transcribing them."""
    matcher = QuestionQuoteMatcher(question)
    return {
        f"@q{index}": span
        for index, span in enumerate(question_sentence_spans(question), 1)
        if matcher.find_unique(span) is not None
    }


def bind_requirement_quotes(
    rows: Any, question: str
) -> tuple[Any, list[tuple[int, str]]]:
    """Replace transport anchors and locate ungrounded or ambiguous quotations."""
    if not isinstance(rows, list):
        return rows, []
    matcher = QuestionQuoteMatcher(question)
    anchors: dict[str, str] | None = None
    bound = list(rows)
    unbound = []
    for index, row in enumerate(rows):
        quote = row.get("quote") if isinstance(row, Mapping) else None
        if not isinstance(quote, str):
            continue
        anchor = _QUOTE_ANCHOR.fullmatch(quote.strip())
        if anchor:
            if anchors is None:
                anchors = requirement_quote_anchors(question)
            if source := anchors.get(anchor[1]):
                bound[index] = {**row, "quote": source}
                continue
        elif matcher.find_unique(quote) is not None:
            continue
        unbound.append((index, quote))
    return bound, unbound


class QuestionRequirement(BaseModel):
    """One explicit analysis or delivery requirement, in the question's words."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^r[1-6]$")
    kind: RequirementKind
    quote: str = Field(min_length=2, max_length=240)
    aim_role: RequirementAimRole | None = Field(default=None, exclude_if=lambda value: value is None)
    concepts: list[str] = Field(
        default_factory=list, max_length=MAX_REQUIREMENT_CONCEPTS
    )
    coverage: CoverageClaim
    gap: Optional[ProgressiveCapabilityGap] = None
    note: Optional[str] = Field(default=None, max_length=300)
    #: The full note when it was cut to fit; never offered to a Planner.
    note_full: SkipJsonSchema[Optional[str]] = Field(
        default=None, max_length=4_000, exclude_if=lambda value: value is None,
    )
    #: The binary effect measure an estimand asks for; the host judges it by
    #: the measure the plan's primary reports.  Omitted when absent.
    effect_measure: Optional[BinaryEffectMeasure] = Field(
        default=None, exclude_if=lambda value: value is None
    )
    deliverable_kinds: list[DeliverableKind] = Field(
        default_factory=list, max_length=5, exclude_if=lambda value: not value
    )
    clauses: list[str] = Field(
        default_factory=list, max_length=12, exclude_if=lambda value: not value
    )
    analysis_exposures: list[str] = Field(
        default_factory=list, max_length=MAX_REQUIREMENT_CONCEPTS,
        exclude_if=lambda value: not value,
    )
    extraction_issue: SkipJsonSchema[Literal["question_requirement_clauses_invalid"] | None] = Field(
        default=None, exclude_if=lambda value: value is None,
    )

    @model_validator(mode="before")
    @classmethod
    def _fit_note(cls, data: Any) -> Any:
        # A note explains a declaration; a Planner that writes a long one has not
        # changed what it declared, so the note is cut and kept whole beside it.
        if isinstance(data, Mapping) and isinstance(data.get("note"), str) and "note_full" not in data:
            fitted, full = fit_explanatory_text(data["note"], 300)
            if full is not None:
                return {**data, "note": fitted, "note_full": full}
        return data

    @field_validator("quote")
    @classmethod
    def _collapse_quote(cls, value: str) -> str:
        return _words(value)

    @field_validator("clauses")
    @classmethod
    def _collapse_clauses(cls, values: list[str]) -> list[str]:
        return [_words(value) for value in values]

    @field_validator("note")
    @classmethod
    def _collapse_note(cls, value: Optional[str]) -> Optional[str]:
        return _words(value) or None if value is not None else None

    @model_validator(mode="after")
    def _consistent(self) -> "QuestionRequirement":
        def invalid_field(field: str, message: str, *, code: str | None = None) -> None:
            err = ValueError(message)
            if code is not None:
                err.easyicu_safe_diagnostic = {
                    "owner": "easyicu.schema_validation_v1",
                    "reason_code": code,
                }
            raise ValidationError.from_exception_data(type(self).__name__, [{
                "type": "value_error", "loc": tuple(field.split(".")),
                "input": getattr(self, field.split(".", 1)[0]),
                "ctx": {"error": err},
            }])

        def invalid_clauses(message: str) -> None:
            invalid_field("clauses", message, code=INVALID_REQUIREMENT_CLAUSES)

        concepts = [str(item).strip() for item in self.concepts]
        if any(not item for item in concepts) or len(set(concepts)) != len(concepts):
            invalid_field("concepts", "a question requirement names distinct concepts")
        if (self.coverage == "capability_gap") != (self.gap is not None):
            invalid_field(
                "gap", "a requirement states a gap exactly when its coverage is capability_gap",
            )
        if self.gap is not None and (
            self.gap.element is None or self.gap.detail is None
        ):
            # The stop shows the researcher which part of the design and why.
            field = "element" if self.gap.element is None else "detail"
            invalid_field(f"gap.{field}", "name the design element and say why")
        if (self.kind == "definition") != (self.coverage == "definition_only"):
            invalid_field(
                "coverage",
                "kind=definition requires coverage=definition_only; all other kinds require another coverage value",
                code="question_requirement_definition_coverage_invalid",
            )
        if self.kind == "definition" and not concepts:
            invalid_field(
                "concepts",
                _DEFINITION_CONCEPTS_RULE,
                code="question_requirement_definition_concepts_required",
            )
        if self.kind == "definition" and not self.note:
            invalid_field("note", "a definition says in its note which element it defines")
        if self.effect_measure is not None and self.kind != "estimand":
            invalid_field("effect_measure", "only an estimand requirement names an effect measure")
        if self.deliverable_kinds and (
            self.kind != "delivery" or len(set(self.deliverable_kinds)) != len(self.deliverable_kinds)
        ):
            invalid_field("deliverable_kinds", "only a delivery requirement names distinct deliverable kinds")
        if self.kind == "delivery" and (concepts or (self.gap and self.gap.concept)):
            invalid_field("concepts" if concepts else "gap", "a delivery requirement names outputs, not scientific concepts")
        if (self.kind in DEFAULT_SECTION_BY_KIND or self.kind == "claim_boundary_statement") and (
            concepts or (self.gap and self.gap.concept)
        ):
            invalid_field(
                "concepts" if concepts else "gap",
                "a default-section requirement names no clinical concepts; "
                "use a verifiable scientific requirement kind for clinical concepts"
            )
        if self.clauses:
            matcher = QuestionQuoteMatcher(self.quote)
            if (
                self.kind != "analysis"
                or len({normalize_question_quote(clause) for clause in self.clauses}) != len(self.clauses)
                or any(matcher.find(clause) is None for clause in self.clauses)
            ):
                invalid_clauses("analysis clauses must quote distinct parts of their requirement; use distinct verbatim parts of quote for kind=analysis, otherwise []")
            cursor = 0
            gaps = []
            for clause in self.clauses:
                match = matcher.find(clause, offset=cursor)
                if match is None:
                    invalid_clauses("clauses must account for the complete requirement quote in order; use [] for an atomic analysis")
                gaps.append(self.quote[cursor:match.start])
                cursor = match.end
            gaps.append(self.quote[cursor:])
            for index, gap in enumerate(gaps):
                # Keep the established connective/method-request allowance;
                # punctuation itself is Unicode-defined, not an incomplete list.
                gap = _METHOD_REQUEST.sub("", gap.strip()) if index == 0 else gap
                gap = re.sub(r"\b(?:and|or|the|also)\b|以及|及|与|并", "", gap, flags=re.IGNORECASE)
                if any(not char.isspace() and not unicodedata.category(char).startswith("P") for char in gap):
                    if index == 0:
                        location = "before the first clause"
                    elif index == len(self.clauses):
                        location = "after the last clause"
                    else:
                        location = f"between clauses {index} and {index + 1}"
                    invalid_clauses(
                        "clauses must account for the complete requirement quote. "
                        f"Include the missing source text {location} in an adjacent clause."
                    )
        if self.analysis_exposures and (
            self.kind != "analysis"
            or len(set(self.analysis_exposures)) != len(self.analysis_exposures)
            or not set(self.analysis_exposures) <= set(concepts)
        ):
            invalid_field("analysis_exposures", "analysis exposures must be distinct concepts of that analysis")
        if self.coverage == "needs_choice" and (
            self.kind != "analysis" or len(self.analysis_exposures) < 2
        ):
            invalid_field("analysis_exposures", "an exposure choice names at least two analysis exposures")
        if (
            self.kind in {"benchmark", "subgroup", "cohort_accounting"}
            and self.coverage == "plan"
            and not concepts
        ):
            invalid_field(
                "concepts", f"a {self.kind} the plan answers names the concept it reads",
            )
        return self


class NamedQuestionConcept(BaseModel):
    """A concept the question names: the columns it can denote and the words that name it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    concepts: list[str] = Field(min_length=1, max_length=MAX_DENOTED_COLUMNS)
    evidence: str = Field(min_length=1, max_length=120)

    @field_validator("concepts")
    @classmethod
    def _distinct(cls, values: list[str]) -> list[str]:
        cleaned = [str(value or "").strip() for value in values]
        if any(not value for value in cleaned) or len(set(cleaned)) != len(cleaned):
            raise ValueError("a named concept denotes distinct non-empty columns")
        return cleaned


EXPOSURE_DECISIONS_KEY = "exposure_arrangement_decisions"
EXPOSURE_DECISION_REASON = "question_exposure_arrangement_decided"
_COLUMN = r"^[A-Za-z][A-Za-z0-9_]{0,127}$"


class ExposureArrangementDecision(BaseModel):
    """A host-recorded choice of exposure arrangement.

    The source distinguishes a researcher's choice from a driver confirmation
    of the card's default. It answers the choice only for the same exposures
    (:meth:`answers`), so a plan that names other exposures is asked again.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["easyicu.exposure-arrangement-decision/1"] = (
        "easyicu.exposure-arrangement-decision/1"
    )
    source: Literal["researcher_choice", "system"] = "researcher_choice"
    option: Literal["analyse_both", "primary_and_secondary", "only_primary"]
    primary: str = Field(pattern=_COLUMN)
    additional: tuple[str, ...] = Field(min_length=1, max_length=MAX_REQUIREMENT_CONCEPTS)
    source_run_id: str = Field(min_length=1, max_length=160)

    @field_validator("additional")
    @classmethod
    def _distinct_additional(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(values)) != len(values) or not all(re.fullmatch(_COLUMN, value) for value in values):
            raise ValueError("additional exposures are distinct column names")
        return values

    @model_validator(mode="after")
    def _primary_apart(self) -> "ExposureArrangementDecision":
        if self.primary in self.additional:
            raise ValueError("the primary exposure is not also an additional one")
        if self.source == "system" and self.option == "only_primary":
            raise ValueError("a system confirmation must preserve the requested exposures")
        return self

    def answers(self, exposures: Sequence[str]) -> bool:
        return len(exposures) == len(self.additional) + 1 and set(exposures) == {
            self.primary, *self.additional
        }

    def primary_for(
        self, exposures: Sequence[str], relatives: Callable[[str], frozenset[str]],
    ) -> str | None:
        """Match a recorded choice through unambiguous lineage in the revised plan."""
        if self.answers(exposures):
            return self.primary
        if len(exposures) != len(self.additional) + 1:
            return None
        columns = (self.primary, *self.additional)
        matches = [
            (column,) if column in exposures else tuple(
                exposure for exposure in exposures if column in relatives(exposure)
            )
            for column in columns
        ]
        if all(len(group) == 1 for group in matches) and len({group[0] for group in matches}) == len(columns):
            return matches[0][0]
        return None


def exposure_arrangement_decisions(
    context: ResearchContext,
) -> tuple[ExposureArrangementDecision, ...]:
    """The researcher's recorded exposure-arrangement answers, from the run's data constraints.

    A malformed record is the host's defect and is refused with
    :data:`MALFORMED_REASON`, never read as "nothing decided".
    """

    raw = (
        getattr(context.user_preferences, "data_constraints", None)
        if context.user_preferences
        else None
    )
    if not raw:
        return ()
    try:
        constraints = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError as exc:
        raise QuestionRequirementsError(
            MALFORMED_REASON, "the run's data constraints are not JSON"
        ) from exc
    entries = constraints.get(EXPOSURE_DECISIONS_KEY) if isinstance(constraints, Mapping) else None
    if entries is None:
        return ()
    try:
        if not isinstance(entries, list):
            raise ValueError(f"{EXPOSURE_DECISIONS_KEY} is not a list")
        return tuple(ExposureArrangementDecision.model_validate(entry) for entry in entries)
    except (ValueError, ValidationError) as exc:
        raise QuestionRequirementsError(
            MALFORMED_REASON, "an exposure arrangement decision is not a researcher decision"
        ) from exc


@dataclass(frozen=True)
class RequirementProblem:
    """Why a stated requirement list is refused, with the field it is about."""

    code: str
    path: str
    message: str


def question_requirement_problems(
    requirements: Sequence[QuestionRequirement],
    *,
    question: str,
    roster: Collection[str],
    named: Sequence[NamedQuestionConcept],
    sealed: Collection[str] = (),
) -> tuple[RequirementProblem, ...]:
    """Every way a family spec's requirements fail the question and the run.

    ``named`` concepts already list every column the name or the dictionary
    relates to them (``bind_named_question_concepts``), so a named concept is
    accounted for when a requirement, or a sealed coordinate, reads any of
    them.
    """

    problems: list[RequirementProblem] = []
    if len(requirements) > MAX_QUESTION_REQUIREMENTS:
        problems.append(
            RequirementProblem(
                "question_requirement_count_exceeded",
                "question_requirements",
                f"State at most {MAX_QUESTION_REQUIREMENTS} question requirements.",
            )
        )
    ids = [item.id for item in requirements]
    quotes = [normalize_question_quote(item.quote) for item in requirements]
    if len(set(ids)) != len(ids) or len(set(quotes)) != len(quotes):
        problems.append(
            RequirementProblem(
                "question_requirement_duplicate",
                "question_requirements",
                "Each question requirement has its own id and its own quote.",
            )
        )
    offered = set(roster)
    matcher = QuestionQuoteMatcher(question) if requirements else None
    for index, item in enumerate(requirements):
        path = f"question_requirements[{index}]"
        if matcher is not None and matcher.find(item.quote) is None:
            problems.append(
                RequirementProblem(
                    QUOTE_NOT_IN_QUESTION,
                    f"{path}.quote",
                    f"{path}.quote: {item.quote!r} does not match a question span.",
                )
            )
        # A gap's concept is the host check's (``planning.capability_gap``).
        unknown = [concept for concept in item.concepts if concept not in offered]
        if unknown:
            problems.append(
                RequirementProblem(
                    "question_requirement_concept_unknown",
                    f"{path}.concepts",
                    f"{item.id} names {unknown}, which the run does not offer.",
                )
            )
    for concept in unaccounted_named_concepts(named, requirements, sealed=sealed):
        problems.append(
            RequirementProblem(
                UNACCOUNTED_REASON,
                "question_requirements",
                f"The question names {concept.evidence!r} ({', '.join(concept.concepts)}). "
                "State what it asks of the plan as a question requirement, or that it only "
                "defines another element (kind definition).",
            )
        )
    return tuple(problems)


def unaccounted_named_concepts(
    named: Iterable[NamedQuestionConcept],
    requirements: Iterable[QuestionRequirement],
    *,
    sealed: Collection[str] = (),
) -> tuple[NamedQuestionConcept, ...]:
    """The named concepts no requirement and no sealed coordinate reads."""

    read = {concept for item in requirements for concept in item.concepts}
    read.update(
        item.gap.concept
        for item in requirements
        if item.gap is not None and item.gap.concept
    )
    read.update(str(value) for value in sealed if str(value or "").strip())
    return tuple(item for item in named if not read.intersection(item.concepts))


def bind_named_question_concepts(
    named: Iterable[NamedQuestionConcept],
    *,
    roster: Collection[str],
    relatives: Callable[[str], frozenset[str]],
) -> tuple[NamedQuestionConcept, ...]:
    """Each named concept as the run's columns it can denote, the dictionary's relatives included.

    A name that denotes no offered column is dropped: the plan cannot read it.
    """

    offered = set(roster)
    bound: list[NamedQuestionConcept] = []
    seen: set[frozenset[str]] = set()
    for item in named:
        columns = [
            column
            for column in dict.fromkeys(
                relative
                for concept in item.concepts
                for relative in sorted(relatives(concept))
            )
            if column in offered
        ][:MAX_DENOTED_COLUMNS]
        key = frozenset(columns)
        if not columns or key in seen:
            continue
        seen.add(key)
        bound.append(NamedQuestionConcept(concepts=columns, evidence=item.evidence))
    return tuple(bound[:MAX_NAMED_QUESTION_CONCEPTS])


def named_question_concepts(
    context: ResearchContext,
) -> tuple[NamedQuestionConcept, ...]:
    """The concepts the Web reader read in the question, from the run's data constraints.

    Absent on a run the Web did not launch.  A malformed record is the host's
    defect and is refused with :data:`MALFORMED_REASON`, never read as
    "nothing named".
    """

    raw = (
        getattr(context.user_preferences, "data_constraints", None)
        if context.user_preferences
        else None
    )
    if not raw:
        return ()
    try:
        constraints = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError as exc:
        raise QuestionRequirementsError(
            MALFORMED_REASON, "the run's data constraints are not JSON"
        ) from exc
    if not isinstance(constraints, Mapping):
        return ()
    entries = constraints.get("question_named_concepts")
    if entries is None:
        return ()
    if not isinstance(entries, list):
        raise QuestionRequirementsError(
            MALFORMED_REASON, "question_named_concepts is not a list"
        )
    try:
        return tuple(NamedQuestionConcept.model_validate(entry) for entry in entries)
    except ValidationError as exc:
        raise QuestionRequirementsError(
            MALFORMED_REASON, "a question_named_concepts entry is not a named concept"
        ) from exc


@dataclass(frozen=True)
class JudgedRequirement:
    """One requirement's disposition in the compiled plan."""

    requirement: QuestionRequirement
    disposition: Disposition
    reason_code: str
    owner_step_ids: tuple[str, ...] = ()
    #: The host decided it, whatever the Planner claimed.
    host_judged: bool = False
    #: The gap that stops the plan (the host's, when the host decided it) and
    #: how the host checked it.
    gap: Optional[ProgressiveCapabilityGap] = None
    verification: Optional[GapVerification] = None
    fact: Optional[str] = None
    #: The analysis steps that read its concepts: what an attested claim rests
    #: on, never an owner.
    reading_step_ids: tuple[str, ...] = ()
    delivery: Optional[Mapping[str, Any]] = None
    clauses: tuple[Mapping[str, Any], ...] = ()
    exposure_choice: Optional[Mapping[str, Any]] = None
    quote_span: QuestionQuoteSpan | None = None
    default_section: Optional[str] = None
    limitation: Optional[str] = None
    missing_exposure_owners: tuple[str, ...] = ()

    @property
    def quoted_text(self) -> str:
        return self.quote_span.text if self.quote_span is not None else self.requirement.quote

    @property
    def verified_by_host(self) -> bool:
        """Whether the disposition rests on what the host checked, not on a claim."""

        if self.disposition == "capability_gap":
            return self.verification == "verified"
        return self.disposition in {
            "covered",
            "covered_by_default_section",
            "adopted_default_with_limitation",
            "not_covered",
        }

    def row(self) -> dict[str, Any]:
        item = self.requirement
        deliverable_kinds = requirement_delivery_kinds(item)
        return {
            "id": item.id,
            "kind": item.kind,
            "quote": self.quoted_text,
            **({"aim_role": item.aim_role} if item.aim_role else {}),
            **({"analysis_exposures": list(item.analysis_exposures)} if item.analysis_exposures else {}),
            **({"quote_span": {"start": self.quote_span.start, "end": self.quote_span.end}}
               if self.quote_span is not None else {}),
            "concepts": list(item.concepts),
            "claimed_coverage": item.coverage,
            "disposition": self.disposition,
            "reason_code": self.reason_code,
            "owner_step_ids": list(self.owner_step_ids),
            "reading_step_ids": list(self.reading_step_ids),
            "host_judged": self.host_judged,
            "verified_by_host": self.verified_by_host,
            "gap": self.gap.model_dump(mode="json") if self.gap is not None else None,
            "gap_verification": self.verification,
            "gap_fact": self.fact,
            "note": item.note,
            # Only a requirement that names a measure carries it, so the rows
            # of every other requirement keep their recorded bytes.
            **({"effect_measure": item.effect_measure} if item.effect_measure else {}),
            **({"deliverable_kinds": list(deliverable_kinds)} if deliverable_kinds else {}),
            **({"delivery": dict(self.delivery)} if self.delivery is not None else {}),
            **({"clauses": list(self.clauses)} if self.clauses else {}),
            **({"exposure_choice": dict(self.exposure_choice)} if self.exposure_choice else {}),
            **({"default_section": self.default_section} if self.default_section else {}),
            **({"limitation": self.limitation} if self.limitation else {}),
            **({"missing_exposure_owners": list(self.missing_exposure_owners)} if self.missing_exposure_owners else {}),
        }


#: The kinds a step's method verifies, and the methods that answer each.
_METHOD_SETS: Mapping[str, frozenset[str]] = MappingProxyType(
    {"benchmark": BENCHMARK_ACTIONS, "subgroup": SUBGROUP_ACTIONS}
)
#: Why a family template cannot answer one of them, as its gap says.
_TEMPLATE_GAPS: Mapping[str, tuple[CapabilityGapElement, str]] = MappingProxyType(
    {
        "benchmark": (
            "comparison",
            "This plan's family template drafted no step that compares the model with "
            "this existing score or model on the same rows.",
        ),
        "subgroup": (
            "analysis",
            "This plan's family template has no step that analyses a named subgroup.",
        ),
    }
)


_METHOD_REQUEST = re.compile(
    r"^(?:明确|说明|列明|写明|定义|交代|(?:specify|state|document|define|clarify)\b)\s*",
    re.IGNORECASE,
)
_METHOD_FACETS = {
    "window": (
        r"时间窗|测量窗|观察窗|前\s*\d+\s*小时|"
        r"\bwindow\b|\btime zero\b|\bfirst[- ]?\d+[- ]?h(?:our)?s?\b|\b0\s*[-–—]\s*\d+\s*h(?:our)?s?\b"
    ),
    "unit": r"单位|\bunits?\b",
    "grading": r"分级|评分规则|\bgrading\b|\bthresholds?\b",
    "covariates": r"协变量|调整集|\bcovariates?\b|\badjustment set\b",
    "repeated_stays": r"重复入住|重复入院|\brepeat(?:ed)?[ -](?:icu[ -])?(?:stay|admission)s?\b",
}
_DEFAULT_CLAIM = re.compile(r"\b(?:host|system)(?:'s)?\s+defaults?\b|(?:宿主|系统)(?:默认|缺省)", re.IGNORECASE)
_PREDICTION_CLAUSE_RE = re.compile(
    r"\bprediction\s+model\b|\bpredict(?:ive|ion)\b|预测模型|风险预测", re.IGNORECASE
)
_PH_DIAGNOSTIC_EVIDENCE = "Sealed survival suite declares PH diagnostics and a nonconstant-effect policy."
_FOLLOWUP_START = r"随访(?:起点|起始|开始)(?:时间)?|(?:follow[- ]?up (?:start|entry)|start of follow[- ]?up)"
_SURVIVAL_DESIGN_CLAUSES = {
    "alignment": (
        r"(?:预先)?(?:对齐|统一|明确|规定)时间零(?:点)?[,、]暴露(?:定义|界定|判定)"
        rf"(?:[,、]|和|与|及)(?:{_FOLLOWUP_START})"
        r"|(?:pre[- ]?)?align time (?:zero|origin),? (?:the )?exposure definition,? and "
        rf"(?:the )?(?:{_FOLLOWUP_START})"
    ),
    "no_backfill": (
        r"(?:不|不要|不得|禁止)(?:按|用|使用|依据|根据)(?:未来|后续)事件(?:回填|反推)基线(?:组别|分组)"
        r"|(?:do not|never) back[- ]?fill baseline (?:groups|assignments) (?:using|from|with) (?:future|later) events"
        r"|(?:do not assign|never assign|avoid assigning) baseline (?:groups|group membership)"
        r" (?:based on|using|from) (?:future|later) events"
    ),
    "prevalence": (
        rf"(?:区分并排除|排除并区分|排除)(?:(?:在)?(?:{_FOLLOWUP_START})前(?:已)?(?:发生|出现)(?:暴露)?的)?"
        r"(?:现患暴露|现患病例|既往暴露)"
        rf"|(?:(?:distinguish|separate) and )?exclude prevalent (?:exposure|cases)"
        rf"(?: (?:with )?exposure (?:already )?(?:present|occurring) before (?:{_FOLLOWUP_START})s?"
        rf"| before (?:{_FOLLOWUP_START})s?)?"
        rf"|exclude exposures? (?:(?:that|which) (?:occurred|arose|was present)|occurring|present) before (?:the )?(?:{_FOLLOWUP_START})s?(?:\s*\(prevalent exposure\))?"
    ),
    "risk_set": (
        r"排除(?:在)?(?:地标|界标)(?:时点|时间)?(?:及以前|时或之前|前)(?:发生的)?(?:事件|结局)(?:或|及|和|与)删失"
        r"|exclude (?:events|outcomes) (?:or|and) censoring (?:at or )?before (?:the )?landmark"
    ),
    "endpoint": (
        r"(?:明确|说明|定义|处理)(?:如何处理)?(?:死亡[,、](?:出院(?:[,、]|和|与|及))?删失|事件(?:[,、]|和|与|及)删失)"
        r"|(?:(?:specify|state|document) how )?(?:death, (?:discharge,? )?and censoring|events? and censoring) are handled"
        r"|(?:define|prespecify|handle) (?:death, (?:discharge,? )?and censoring|events? and censoring)"
    ),
}
_SURVIVAL_DESIGN_FACT = "landmark_survival_runtime"
_SURVIVAL_DESIGN_REASON = "typed_survival_design_present"
DESIGN_CLAUSE_UNSATISFIABLE = "design_clause_unsatisfiable_under_design"
_SOURCE_ICU_POPULATION_FACT = "source_icu_population"
_SOURCE_ICU_POPULATION = re.compile(
    r"(?:(?:study )?population\s*:?\s*|研究人群[:：]?)?"
    r"(?:(?:(?:in|among) )?(?P<before>.+?)\s+icu(?:\s+(?:stays|admissions|patients))?"
    r"|icu (?:stays|admissions) (?:from|in) (?P<after>.+)"
    r"|(?:在)?(?P<zh>.+?)(?:数据(?:库|集)?)?的?\s*icu\s*(?:(?:住院|入住)(?:记录|病例)?|(?:患者|病人|人群)(?:中)?))"
)
_SOURCE_PREFIX = re.compile(
    r"^(?P<scope>在.+?中)[,，\s]*(?=评估|估计|描述|报告|计算)"
    r"|^(?P<english>(?:in|among) .+?),\s*",
)
_SOURCE_DATASET = re.compile(r"在(?:官方(?=.+演示数据))?(?P<name>.+?)(?P<demo>演示)?(?:数据(?:库|集)?)?中")
_OCCURRENCE_ASK = re.compile(
    r"(?:评估|估计|描述|报告|计算)\s*(?P<zh>.+?)(?:在\s*icu\s*(?:人群|患者|病人)中)?的?"
    r"(?:发生比例|发生率|患病率)"
    r"|(?:estimate|describe|report|calculate) (?:the )?(?:prevalence|occurrence|proportion) of (?P<english>.+)",
)
_OUTCOME_CONTRAST = re.compile(
    r"(?:并)?比较\s*(?P<group>.+?)\s*(?:与|和|及)\s*(?:非|无|未发生)(?P=group)\s*"
    r"(?:患者|人群|组)(?:之间|间)?的\s*(?P<outcome>.+?)(?:情况)?",
)
_JOIN_OUTCOME_CONTRAST = re.compile(r"[,，]?\s*(?=并比较)")
_ASSOCIATION_LEAD = re.compile(r"^(?:and |with |(?:the )?(?:association|relationship) (?:of|between|with) |与|和|及|以及)")
_ASSOCIATION_TAIL = re.compile(r"(?:的?(?:有什么|有何)?(?:关联|关系)|\s+(?:association|relationship))$")
_ASSOCIATION_JOIN = re.compile(r"\s+(?:with|and)\s+|与|和|及|以及")
_REPORT_LEAD = re.compile(
    r"^(?:(?:please )?(?:provide|include|report|show|present) (?:the )?"
    r"|(?:请|并|计划)?(?:提供|包含|包括|报告|展示|给出|输出))"
)
_REPORT_JOIN = re.compile(r"\s*,\s*(?:and )?|\s+and\s+|以及|和|及")
_STANDARD_REPORT_SURFACES = {
    "baseline": re.compile(r"(?:table\s*1|表\s*1|基线特征表)(?:\s*\((?:baseline characteristics|基线特征)\))?"),
    "km": re.compile(r"(?:kaplan-meier|km)(?:\s+(?:survival )?(?:curves?|plots?))?(?:生存)?(?:曲线)?图?"),
    "cox": re.compile(r"cox(?:\s+(?:model|regression))?(?:\s+(?:summary|results|effect))?(?:\s+(?:figures?|plots?))?(?:模型)?(?:结果|汇总)?(?:图表?|森林图)?"),
}
_MEASUREMENT_AUDIT_CLAUSE_RE = re.compile(
    r"\b(?:missing(?:ness)?|measurement)\s+audit\b|\baudit\s+missing(?:ness)?\b|缺失审计|审计缺失|测量审计",
    re.IGNORECASE,
)
_UNSCOPED_MISSINGNESS_AUDIT = re.compile(
    r"(?:(?:please )?(?:audit missingness|(?:perform |run )?(?:a )?missingness audit)"
    r"|(?:请|并)?(?:重点)?(?:审计缺失|缺失审计))"
)
_SENSITIVITY_CLAUSE_RE = re.compile(
    r"\b(?:complete[- ]case|missing[- ]data)\s+sensitivity\b|\bsensitivity\s+analy(?:sis|ses)\b|缺失(?:处理|值)?敏感性|完整病例敏感性",
    re.IGNORECASE,
)
_COHORT_ATTRITION_CLAUSE_RE = re.compile(
    r"\b(?:sample\s+shrinkage|cohort\s+(?:flow|attrition)|excluded\s+(?:rows|counts|stays))\b|样本缩减|排除人数|队列流程",
    re.IGNORECASE,
)
_PHENOTYPING_CLAUSE_RE = re.compile(
    r"\b(?:clinical\s+)?(?:subtypes?|phenotypes?|clusters?)\b|临床亚型|表型|聚类分型",
    re.IGNORECASE,
)
_PHENOTYPE_CHARACTERISTICS = re.compile(
    r"(?:(?:and |please )?compar(?:e|ing) (?:the )?clinical characteristics "
    r"(?:across|between|by) (?:the )?(?:subtypes|phenotypes|clusters)"
    r"|(?:请|并)?比较各(?:临床)?(?:亚型|表型|聚类)的临床特征)"
    r"(?P<outcome>(?: and | with |与|和|及|以及).+)?"
)
_PHENOTYPE_OUTCOME_LEAD = re.compile(r"^(?:and |with |与|和|及|以及)")
_MORTALITY_LABEL = re.compile(
    r"(?:(?:(?:in[- ]hospital|icu|hospital) )?(?:death|mortality)|(?:院内|住院|icu)?死亡)"
)
_ALTERNATIVE_CONJUNCTION_RE = re.compile(
    r"\b(?:or|vs\.?|versus)\b|或者|还是|或", re.IGNORECASE
)
_MULTI_EXPOSURE_PHRASE_RE = re.compile(
    r"\b(?:two|both|multiple)\s+(?:\w+\s+){0,2}(?:exposures?|signals?|markers?|treatments?|interventions?|measures?)\b"
    r"|两种暴露|两个暴露|双重暴露|两者(?:均|都)",
    re.IGNORECASE,
)
_EXPOSURE_SUFFIXES = (
    "_first", "_last", "_min", "_max", "_mean", "_sum",
    "_duration", "_status", "_flag", "_ind", "_24h", "_48h",
)

# These are whole editorial instructions. A scientific method, named claim,
# or additional command in the same clause leaves it outside this policy.
_CLAIM_BOUNDARY_STATEMENT = re.compile(
    r"(?:(?:请|并|但)\s*)?(?:"
    r"(?:对|对于)\s*(?:证据)?(?:无法|不能|不足以)支持的(?:结论|主张|推断)"
    r"\s*(?:应|须|必须)?\s*(?:明确|显式)?\s*(?:保留(?:意见)?|搁置|不作(?:出)?)"
    r"|(?:应|须|必须)?\s*(?:明确|显式)?\s*(?:保留|搁置|不作(?:出)?)"
    r"\s*(?:证据)?(?:无法|不能|不足以)支持的(?:结论|主张|推断)"
    r")"
    r"|(?:(?:please|and|but)\s+)?(?:explicitly\s+)?"
    r"(?:reserve|withhold|omit|flag|qualify|avoid|do not (?:draw|make|state))\s+"
    r"(?:any\s+)?(?:unsupported\s+(?:conclusions?|claims?|inferences?)"
    r"|(?:conclusions?|claims?|inferences?)\s+(?:unsupported|not supported)\s+by\s+(?:the\s+)?evidence)"
    r"(?:\s+in\s+(?:the\s+)?limitations(?:\s+section)?)?"
)


def _states_claim_boundary(quote: str) -> bool:
    return _CLAIM_BOUNDARY_STATEMENT.fullmatch(
        normalize_question_quote(quote).rstrip(".。?!？！")
    ) is not None


def requirement_clauses(item: QuestionRequirement) -> tuple[str, ...]:
    """Read explicit clause spans; conservatively support older methods lists.

    Scientific conjunctions are never inferred to be methods statements. An
    unknown member of a methods list is retained, so a familiar clause cannot
    hide an unanswered one. A single-element clause list that merely repeats
    an atomic non-methods quote is treated as atomic rather than compound.
    """
    if item.kind not in {"analysis", "delivery"} or item.gap:
        return ()
    # Legacy exposure claims recorded no aim role. Their clause list describes
    # the assigned exposure design and was adjudicated as a single claim.
    if item.analysis_exposures and item.aim_role is None:
        return ()
    if not item.clauses and not item.concepts:
        # Older records can quote an entire delivery list and editorial policy
        # as one item. Keep every sentence or semicolon-delimited span, including
        # an unrecognized clause that still needs an answer.
        fragments = tuple(
            clause for part in re.split(r"[;；。?!？！]|\.(?=\s|$)", item.quote)
            if (clause := part.strip())
        )
        if len(fragments) > 1 and not neutral_delivery_kinds(item.quote):
            deliveries = {kind for clause in fragments for kind in neutral_delivery_kinds(clause)}
            if deliveries and (not item.deliverable_kinds or deliveries == set(item.deliverable_kinds)):
                return fragments
    if item.kind != "analysis":
        return ()
    match = _METHOD_REQUEST.match(item.quote)
    if not match or not any(re.search(p, item.quote, re.IGNORECASE) for p in _METHOD_FACETS.values()):
        if not item.clauses and _PHENOTYPE_CHARACTERISTICS.fullmatch(
            normalize_question_quote(item.quote).rstrip(".?!")
        ):
            return (item.quote,)
        if (
            len(item.clauses) == 1
            and normalize_question_quote(item.clauses[0]) == normalize_question_quote(item.quote)
        ):
            return ()
        return tuple(item.clauses)
    text = item.quote[match.end():]
    return tuple(
        clause for part in re.split(r"[、,，;；]|以及|与|及|\band\b", text, maxsplit=11)
        if (clause := part.strip(" 。.;；"))
    )


def default_handling_limitation_adopted(context: ResearchContext | None) -> bool:
    """Whether the study context carries the researcher's adopt-default decision."""
    preferences = getattr(context, "user_preferences", None)
    raw_constraints = getattr(preferences, "data_constraints", None) if preferences else None
    if isinstance(raw_constraints, str):
        try:
            constraints = json.loads(raw_constraints or "{}")
        except (ValueError, TypeError):
            constraints = {}
    elif isinstance(raw_constraints, Mapping):
        constraints = raw_constraints
    else:
        constraints = {}
    confirmations = constraints.get("confirmations") if isinstance(constraints, Mapping) else None
    return (
        isinstance(confirmations, Mapping)
        and confirmations.get(DEFAULT_HANDLING_CONFIRMATION_KEY) is True
    )


def _has_adopted_default_fact(host_facts: Sequence[Mapping[str, Any]]) -> bool:
    for fact in host_facts:
        if (
            isinstance(fact, Mapping)
            and fact.get("facet") == DEFAULT_HANDLING_CONFIRMATION_KEY
            and fact.get("source") == "researcher_decision"
        ):
            statement = fact.get("statement")
            if isinstance(statement, Mapping) and statement.get("adopted") is True:
                return True
    return False


def question_requirement_can_adopt_default(
    *, disposition: str | None, kind: str | None, aim_role: str | None,
    reason_code: str | None, quote_span: object, exposure_choice: object,
    missing_exposure_owners: object, analysis_type: str | None = None,
) -> bool:
    """Allow a limitation for an uncovered supporting requirement eligible for default handling.

    A clause-extraction placeholder has a source span but no validated breakdown
    of the requested methods. Its partial-answer route records that extraction gap.
    """
    return (
        disposition == "not_covered"
        and not question_requirement_is_primary(kind, aim_role, analysis_type)
        and exposure_choice is None
        and not missing_exposure_owners
        and reason_code != UNKNOWN_KIND_REASON
        and (quote_span is None or reason_code == INVALID_REQUIREMENT_CLAUSES)
    )


def _adopt_default_limitation(entry: JudgedRequirement) -> JudgedRequirement:
    """Clear an eligible not_covered requirement to adopted_default_with_limitation."""
    item = entry.requirement
    if not question_requirement_can_adopt_default(
        disposition=entry.disposition, kind=item.kind, aim_role=item.aim_role,
        reason_code=entry.reason_code, quote_span=entry.quote_span,
        exposure_choice=entry.exposure_choice, missing_exposure_owners=entry.missing_exposure_owners,
    ):
        return entry
    limitation = (
        f"Default handling adopted for {item.id} ({entry.quoted_text!r}); "
        + (_CLAUSE_EXTRACTION_LIMITATION if item.extraction_issue else
           "this requirement was not executed by a dedicated plan step and is recorded as a study limitation.")
    )
    return JudgedRequirement(
        item,
        "adopted_default_with_limitation",
        DEFAULT_HANDLING_LIMITATION_REASON,
        owner_step_ids=entry.owner_step_ids,
        host_judged=True,
        reading_step_ids=entry.reading_step_ids,
        clauses=entry.clauses,
        quote_span=entry.quote_span,
        fact=limitation,
        limitation=limitation,
    )


def question_requirement_host_facts(
    *, context: ResearchContext, plan: AnalysisPlan,
    requirements: Sequence[QuestionRequirement],
    runtime_authority: Any = None,
) -> tuple[dict[str, Any], ...]:
    """Snapshot declared methods and registered defaults with their provenance.

    These are plan-review facts, not permission to execute a clinical rule.
    A later review needs no mutable context or registry: the source and the
    exact plan on which the default was recorded travel in the planning record.
    """
    adopted_default = default_handling_limitation_adopted(context)
    has_clauses = any(requirement_clauses(item) for item in requirements)
    has_survival_design = any(
        item.kind == "analysis" and not item.gap
        and any(_survival_design_facet(clause) for clause in (requirement_clauses(item) or (item.quote,)))
        for item in requirements
    )
    has_source_population = any(
        source_icu_population_database(clause) or _analysis_source_prefix(clause)[0]
        for item in requirements if item.kind in {"definition", "analysis"} and not item.gap
        for clause in (requirement_clauses(item) or (item.quote,))
    )
    if not (has_clauses or adopted_default or has_survival_design or has_source_population):
        return ()
    facts: list[dict[str, Any]] = []
    digest = analysis_plan_sha256(plan)
    if adopted_default:
        facts.append({
            "facet": DEFAULT_HANDLING_CONFIRMATION_KEY,
            "concepts": [],
            "source": "researcher_decision",
            "source_ref": (
                "research_context.json.user_preferences.data_constraints."
                f"confirmations.{DEFAULT_HANDLING_CONFIRMATION_KEY}"
            ),
            "statement": {
                "decision_code": QUESTION_REQUIREMENT_NOT_COVERED_DECISION,
                "option_id": DEFAULT_HANDLING_OPTION_ID,
                "adopted": True,
            },
            "plan_sha256": digest,
        })
    def add(
        facet: str, concepts: Sequence[str], source_ref: str, statement: Any, *,
        source: str = "host_default",
    ) -> None:
        facts.append({
            "facet": facet, "concepts": list(concepts), "source": source,
            "source_ref": source_ref, "statement": statement, "plan_sha256": digest,
        })

    if has_survival_design:
        from ..authority.current_case_scientific_runtime import LandmarkSurvivalRuntimeAuthority
        from ..authority.landmark_continuous_survival_runtime import LandmarkContinuousSurvivalRuntimeAuthority

        if isinstance(runtime_authority, (LandmarkSurvivalRuntimeAuthority, LandmarkContinuousSurvivalRuntimeAuthority)):
            add(_SURVIVAL_DESIGN_FACT, [], "scientific_runtime_authority",
                runtime_authority.model_dump(mode="json"), source="host_verified")
    if has_source_population:
        from easyicu.databases.profiles import get_database_profile

        try:
            profile = get_database_profile(context.cohort.database)
        except KeyError:
            profile = None
        if profile is not None:
            granularity = context.cohort.provenance
            declared = {profile.stay_id_col}
            stay_columns = granularity.get("stay_id_columns")
            if granularity.get("analysis_unit") == "icu_stay" and isinstance(stay_columns, list):
                declared.update(column for column in stay_columns if isinstance(column, str))
            scoped = sorted(declared.intersection(context.cohort.id_columns))
            if scoped:
                identity = source_identity_provenance(context.user_preferences).get("source_identity", {})
                demo = SOURCE_BY_ID.get(identity.get("source_id"))
                add(_SOURCE_ICU_POPULATION_FACT, [], "research_context.json.cohort", {
                    "database": profile.key, "stay_id_columns": scoped,
                    **({"official_demo": True} if (
                        demo is not None and demo.database == profile.key == identity.get("database")
                        and demo.version == identity.get("version")
                        and identity.get("archive_sha256")
                        and (demo.archive_sha256 is None or demo.archive_sha256 == identity["archive_sha256"])
                    ) else {}),
                }, source="host_verified")
    if not has_clauses:
        return tuple(facts)

    for variable in context.variables:
        source = f"research_context.json.variables[{variable.name}]"
        if variable.unit:
            add("unit", [variable.name], source + ".unit", variable.unit)
        if variable.analysis_window:
            add("window", [variable.name], source + ".analysis_window", variable.analysis_window)
        definition = getattr(variable, "clinical_definition", None)
        if definition and definition.source_id and definition.contract_id:
            add("grading", [variable.name], source + ".clinical_definition", {
                "contract_id": definition.contract_id, "version": definition.version,
                "definition": definition.definition, "source_id": definition.source_id,
                "validation_status": definition.validation_status,
            })
    preferences = context.user_preferences
    if preferences:
        for spec in preferences.sensitivity_specs:
            if spec.strategy == "landmark" and spec.landmark_hours is not None:
                add("window", [context.primary_exposure] if context.primary_exposure else [],
                    f"research_context.json.user_preferences.sensitivity_specs[{spec.spec_id}]",
                    {"landmark_hours": spec.landmark_hours, "strategy": spec.strategy})
        try:
            constraints = json.loads(preferences.data_constraints or "{}")
        except (ValueError, TypeError):
            constraints = {}
        if isinstance(constraints, Mapping):
            design = constraints.get("analysis_design")
            grouping = constraints.get("verified_patient_grouping")
            if (
                isinstance(design, Mapping) and isinstance(grouping, Mapping)
                and design.get("analysis_unit") == "icu_stay"
                and design.get("cluster_unit") == "patient"
                and design.get("variance_estimator") == "cluster_robust"
                and grouping.get("authority_ref")
                and re.fullmatch(r"[0-9a-f]{64}", str(grouping.get("mapping_sha256", "")))
            ):
                add("repeated_stays", [],
                    "research_context.json.user_preferences.data_constraints.analysis_design", {
                    "analysis_design": dict(design), "grouping": dict(grouping),
                    "policy": "retain_each_stay_cluster_by_patient",
                })
    proposal = plan.adjustment_proposal
    if proposal and proposal.source_step_id in {step.step_id for step in plan.steps}:
        add("covariates", [], "analysis_plan.json.adjustment_proposal", proposal.model_dump(mode="json"))
    # Read the existing clinical owner registry, never recreate score thresholds.
    grading_concepts = {
        concept for item in requirements
        if re.search(_METHOD_FACETS["grading"], item.quote, re.IGNORECASE)
        for concept in item.concepts
    }
    recorded_grading = {name for fact in facts if fact["facet"] == "grading" for name in fact["concepts"]}
    if grading_concepts - recorded_grading:
        from easyicu.clinical_contracts import load_clinical_contracts

        for contract in load_clinical_contracts().values():
            columns = [
                variable.name for variable in context.variables
                if variable.name in grading_concepts
                and variable.name not in recorded_grading
                and (variable.source_concept or variable.name) in contract.concepts
            ]
            if columns and contract.source_id and contract.reference_implementation:
                add("grading", columns, f"clinical_contract:{contract.contract_id}@{contract.version}", {
                    "definition": contract.definition, "source_id": contract.source_id,
                    "source_table": contract.source_table,
                    "reference_implementation": contract.reference_implementation,
                    "validation_status": contract.validation_status,
                    "contract_id": contract.contract_id,
                    "depends_on_contracts": list(contract.depends_on_contracts),
                })
    return tuple(facts)


def _survival_design_facet(clause: str) -> str | None:
    text = normalize_question_quote(clause).rstrip(".。?!？！")
    return next((facet for facet, pattern in _SURVIVAL_DESIGN_CLAUSES.items() if re.fullmatch(pattern, text)), None)


def source_icu_population_database(quote: str) -> str | None:
    """Resolve a whole dataset/ICU scope phrase through the database registry."""
    from easyicu.databases.profiles import normalize_database_key

    match = _SOURCE_ICU_POPULATION.fullmatch(normalize_question_quote(quote).rstrip(".?,;"))
    if match is None:
        return None
    try:
        return normalize_database_key(next(value for value in match.groups() if value is not None))
    except KeyError:
        return None


def _analysis_source_prefix(clause: str) -> tuple[str | None, str, bool]:
    text = normalize_question_quote(clause).rstrip(".。?？！")
    match = _SOURCE_PREFIX.match(text)
    if match is None:
        return None, text, False
    scope = match["scope"] or match["english"]
    database = source_icu_population_database(scope)
    demo = False
    if database is None and (dataset := _SOURCE_DATASET.fullmatch(scope)):
        from easyicu.databases.profiles import normalize_database_key

        try:
            database = normalize_database_key(dataset["name"].strip("\"'* "))
        except KeyError:
            return None, text, False
        demo = bool(dataset["demo"])
    return (database, text[match.end():], demo) if database else (None, text, False)


def _source_population_owners(
    database: str, *, plan: AnalysisPlan, source: Mapping[str, Any] | None,
    denoted: Sequence[frozenset[str]] = (),
) -> tuple[str, ...]:
    if source is None or source.get("database") != database:
        return ()
    from easyicu.databases.profiles import get_database_profile

    profile = get_database_profile(database)
    columns = source.get("stay_id_columns", [source.get("stay_id_column")])
    if not isinstance(columns, list):
        return ()
    terms = {database, profile.display_name, *profile.aliases, profile.stay_id_col, *columns}
    normalized = {normalize_question_quote(term) for term in terms if isinstance(term, str)}
    if not all(any(normalize_question_quote(column) in normalized for column in group) for group in denoted):
        return ()
    return next((owners for column in columns if isinstance(column, str)
                 and (owners := source_population_owner_steps(plan, column))), ())


def _recorded_host_statement(
    facet: str, facts: Sequence[Mapping[str, Any]], valid_digests: set[str],
) -> Mapping[str, Any] | None:
    return next((fact["statement"] for fact in facts if (
        fact.get("facet") == facet and fact.get("source") == "host_verified"
        and isinstance(fact.get("plan_sha256"), str)
        and fact.get("plan_sha256") in valid_digests
        and isinstance(fact.get("statement"), Mapping)
    )), None)


def _survival_clause_evidence(
    facet: str, clause: str, *, design: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    if design is None:
        return None
    statement = design["statement"]
    if facet in {"no_backfill", "prevalence"} and not statement.get("exposure_onset_column"):
        return None
    if facet == "prevalence" and re.search(_FOLLOWUP_START, clause, re.IGNORECASE):
        # A cutoff preceding the landmark leaves incident exposures in the
        # window. It does not exclude exposure throughout that window.
        if statement["prevalent_exposure_cutoff_hours"] < statement["followup_start_hours"]:
            return None
    if facet == "endpoint":
        rule = statement["censoring_rule"]
        if re.search(r"\bdeath\b|死亡", clause, re.IGNORECASE) and not re.search(r"\bdeath\b|死亡", rule, re.IGNORECASE):
            return None
        if re.search(r"\bdischarge\b|出院", clause, re.IGNORECASE) and not (
            statement.get("discharge_policy")
            or re.search(
                r"(?:^|[.!?。]\s*)(?:discharge does not end follow[- ]?up|出院不(?:终止|结束)随访)[.!?。]?$",
                rule, re.IGNORECASE,
            )
        ):
            return None
    return design


def _survival_design_gap(facet: str, clause: str, design: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Explain only the mismatch proved by the signed landmark owner."""
    if facet != "prevalence" or design is None or not re.search(_FOLLOWUP_START, clause, re.IGNORECASE):
        return None
    statement = design["statement"]
    if not statement.get("exposure_onset_column"):
        return None
    cutoff = statement.get("prevalent_exposure_cutoff_hours")
    start = statement.get("followup_start_hours")
    if cutoff is None or start is None or cutoff >= start:
        return None
    return {
        "reason_code": DESIGN_CLAUSE_UNSATISFIABLE,
        "clause": clause,
        "design_family": "landmark_survival",
        "prevalent_exposure_cutoff_hours": cutoff,
        "followup_start_hours": start,
        "explanation": (f"The landmark design retains exposure occurring between the prevalent-exposure "
                        f"cutoff ({cutoff} hours) and the landmark ({start} hours), where follow-up starts."),
        "alternatives": [
            {"design": "time_varying_exposure", "label": "time-varying exposure analysis", "executable": True,
             "qualification": "Requires a separately reviewed signed owner and suitable longitudinal inputs."},
            {"design": "clone_censor_weight", "label": "clone-censor-weight target-trial emulation", "executable": True,
             "qualification": "Requires a separately reviewed signed trial and eligible treatment and endpoint inputs."},
            {"design": "sequential_trial", "label": "sequential-trial emulation", "executable": False,
             "qualification": "Suggested, not executable here."},
        ],
    }


def _survival_clause_row(facet: str, clause: str, design: Mapping[str, Any] | None) -> dict[str, Any]:
    evidence = _survival_clause_evidence(facet, clause, design=design)
    gap = _survival_design_gap(facet, clause, design) if evidence is None else None
    return {
        "quote": clause, "disposition": "covered" if evidence else "not_covered", "evidence": evidence,
        **({"reason_code": _SURVIVAL_DESIGN_REASON} if evidence else {}),
        **({"reason_code": DESIGN_CLAUSE_UNSATISFIABLE, "design_gap": gap} if gap else {}),
    }


def _fact_matches_clause(fact: Mapping[str, Any], clause: str, facet: str) -> bool:
    """A generic default does not override a value or restriction the user stated."""
    statement = json.dumps(fact["statement"], ensure_ascii=False).casefold()
    if facet == "repeated_stays" and re.search(r"\bfirst\b|首次|首住|第一次", clause, re.IGNORECASE):
        if not isinstance(fact["statement"], Mapping) or fact["statement"].get("policy") != "first_stay_only":
            return False
    values = {float(value) for value in re.findall(r"\d+(?:\.\d+)?", clause)}
    recorded = {float(value) for value in re.findall(
        r"\d+(?:\.\d+)?", statement + " " + " ".join(fact.get("concepts", ())),
    )}
    if not values <= recorded:
        return False
    if facet == "unit":
        unit = r"[a-zµμ]+/[a-zµμ]+"
        requested_units = set(re.findall(unit, clause.casefold()))
        if not requested_units <= set(re.findall(unit, statement)):
            return False
    return True


def _measurement_audit_owners(
    quote: str, *, plan: AnalysisPlan, denoted: Sequence[frozenset[str]],
) -> tuple[str, ...]:
    if not _UNSCOPED_MISSINGNESS_AUDIT.fullmatch(normalize_question_quote(quote).rstrip(".?!")):
        return measurement_audit_owner_steps(plan, denoted)
    owners = set(measurement_audit_owner_steps(plan))
    return tuple(
        step.step_id for step in plan.steps if step.step_id in owners
        and any(product.audit in {"measurement_missingness", "missingness_profile"}
                for product in step.measurement_audit_spec.products)
    )


def _typed_clause_owner_evidence(
    clause: str,
    *,
    plan: AnalysisPlan,
    denoted: Sequence[frozenset[str]],
    sealed_owner_concepts: Mapping[str, Collection[str]],
) -> dict[str, Any] | None:
    """Verify a clause only when a typed host owner on ``plan`` actually produces it."""

    checks: tuple[tuple[re.Pattern[str], Callable[[], tuple[str, ...]], str], ...] = (
        (
            _PREDICTION_CLAUSE_RE,
            lambda: prediction_model_owner_steps(plan, denoted),
            "Typed static prediction primary step covers the requested model and inputs.",
        ),
        (
            _MEASUREMENT_AUDIT_CLAUSE_RE,
            lambda: _measurement_audit_owners(clause, plan=plan, denoted=denoted),
            "Typed measurement-audit step covers the requested missingness/measurement audit.",
        ),
        (
            _SENSITIVITY_CLAUSE_RE,
            lambda: sensitivity_analysis_owner_steps(plan, denoted),
            "Typed sensitivity/robustness step covers the requested sensitivity variant.",
        ),
        (
            _COHORT_ATTRITION_CLAUSE_RE,
            lambda: cohort_accounting_owner_steps(plan, denoted),
            "Typed cohort-definition step covers cohort attrition accounting.",
        ),
        (
            _PHENOTYPING_CLAUSE_RE,
            lambda: phenotyping_owner_steps(
                plan, denoted, sealed_owner_concepts=sealed_owner_concepts
            ),
            "Typed phenotyping/trajectory primary step covers subtype identification.",
        ),
    )
    for pattern, finder, statement in checks:
        if not pattern.search(clause):
            continue
        owners = finder()
        if owners:
            return {
                "source": "host_verified",
                "source_ref": f"analysis_plan.json.steps[{owners[0]}]",
                "owner_step_ids": list(owners),
                "statement": statement,
            }
    return None


def _analysis_role_columns(step: AnalysisStep, *, plan: AnalysisPlan, sealed: Sequence[str]) -> set[str]:
    from ..authority.ordered_stratified_step_spec import ordered_stratified_spec_for_step

    if not isinstance(step, AnalysisStep) or step.planned_analysis_role not in ANALYSIS_ROLES:
        return set()
    columns = {
        name for model in step.model_requirements
        if model.required_for_step_success and model.analysis_role == step.planned_analysis_role
        for name in (model.exposure_source, model.outcome)
    }
    if ordered := ordered_stratified_spec_for_step(step, plan=plan):
        columns.update(filter(None, (ordered.ordered_exposure, ordered.binary_outcome, ordered.continuous_outcome)))
    if outcomes := declared_runtime_outcomes(step):
        columns.update(outcomes)
        if sealed and sealed[0] in step.inputs and step.planned_analysis_role == "primary":
            columns.add(sealed[0])
    return columns


def _concept_names(column: str, plan: AnalysisPlan) -> tuple[str, ...]:
    from easyicu.concept.catalog import CONCEPT_DICTIONARY

    return tuple(filter(None, (
        column, column.replace("_", " "), getattr(plan, "display_labels", {}).get(column),
        *(CONCEPT_DICTIONARY.get(column) or ())[:2],
    )))


def _phenotype_comparison_evidence(
    clause: str, previous: str, *, plan: AnalysisPlan, inputs: Sequence[frozenset[str]],
) -> dict[str, Any] | None:
    """Bind clinical characteristics and their linked outcome to the frozen-group roster."""
    text = normalize_question_quote(clause).rstrip(".?!")
    features = _PHENOTYPE_CHARACTERISTICS.fullmatch(text)
    outcome = features["outcome"] if features else (
        text if _PHENOTYPE_OUTCOME_LEAD.match(text) and _PHENOTYPE_CHARACTERISTICS.fullmatch(
            normalize_question_quote(previous)
        ) else None
    )
    if features is None and outcome is None:
        return None
    target = _PHENOTYPE_OUTCOME_LEAD.sub("", (outcome or "").strip()).removesuffix("情况")
    if features is None and not _MORTALITY_LABEL.fullmatch(target) and not any(
        target == normalize_question_quote(label)
        for group in inputs for column in group for label in _concept_names(column, plan)
    ):
        return None
    owners = []
    for step in plan.steps:
        if not is_host_comparison_step(step):
            continue
        spec = step.phenotype_comparison_spec
        roster = {variable.name for variable in spec.variables}
        outcomes = set(spec.outcome_columns)
        if any(not group.intersection(roster) for group in inputs) or (features and not roster - outcomes):
            continue
        if target:
            labels = {normalize_question_quote(name) for column in outcomes for name in _concept_names(column, plan)}
            if target not in labels and not (
                target in {"死亡", "death", "mortality"} and any(_MORTALITY_LABEL.fullmatch(label) for label in labels)
            ):
                continue
        owners.append(step.step_id)
    return {
        "quote": clause, "disposition": "covered" if owners else "not_covered",
        "evidence": {
            "source": "host_verified", "source_ref": "analysis_plan.json",
            "owner_step_ids": owners,
            "statement": "The typed comparison describes the registered variables by frozen subtype.",
        } if owners else None,
    }


def _analysis_role_clause_evidence(
    clause: str, *, plan: AnalysisPlan, denoted: Sequence[frozenset[str]], sealed: Sequence[str],
) -> dict[str, Any] | None:
    """Match an unqualified analysis coordinate to the step declaring its role."""
    text = _ASSOCIATION_TAIL.sub("", _ASSOCIATION_LEAD.sub("", normalize_question_quote(clause).rstrip(".?!")))
    names = [name.strip() for name in _ASSOCIATION_JOIN.split(text)]
    eligible = set().union(*denoted)
    owners = []
    for step in plan.steps:
        columns = _analysis_role_columns(step, plan=plan, sealed=sealed).intersection(step.inputs)
        aliases = {
            normalize_question_quote(alias)
            for column in columns if not eligible or column in eligible
            for alias in _concept_names(column, plan)
        }
        if text in aliases or all(name in aliases for name in names):
            owners.append(step.step_id)
    if owners:
        return {
            "source": "host_verified", "source_ref": f"analysis_plan.json.steps[{owners[0]}]",
            "owner_step_ids": owners, "statement": "The plan registers the stated analysis roles.",
        }
    return None


def _descriptive_analysis_owners(
    clauses: Sequence[str], *, plan: AnalysisPlan, denoted: Sequence[frozenset[str]],
    source_population: Mapping[str, Any] | None,
) -> dict[str, tuple[str, ...]]:
    """Bind occurrence and binary group comparisons to the same typed distribution."""
    if len(denoted) != 2:
        return {}
    portions = {
        clause: (database, demo, _JOIN_OUTCOME_CONTRAST.split(text, maxsplit=1))
        for clause in clauses
        for database, text, demo in [_analysis_source_prefix(clause)]
    }
    occurrences = {
        clause: (database, next(value for value in match.groups() if value is not None), demo)
        for clause, (database, demo, parts) in portions.items()
        if (match := _OCCURRENCE_ASK.fullmatch(parts[0]))
    }
    contrasts = {
        clause: match for clause, (_, _, parts) in portions.items()
        if (match := _OUTCOME_CONTRAST.fullmatch(parts[-1]))
    }
    owners: dict[str, tuple[str, ...]] = {}
    for step in plan.steps:
        spec = step.exposure_outcome_distribution_spec
        if spec is None or not exposure_outcome_distribution_execution_verdict(step).claimed:
            continue
        if not {spec.exposure, spec.outcome}.issubset(step.inputs):
            continue
        if not any(spec.exposure in first and spec.outcome in second for first, second in (
            denoted, denoted[::-1],
        )):
            continue
        labels = {normalize_question_quote(label) for label in _concept_names(spec.outcome, plan)}
        terms = {
            normalize_question_quote(term)
            for term in _exposure_surface_terms(spec.exposure, requirements=(), plan=plan, named=())
        }
        comparison_labels = {
            match["group"] for match in contrasts.values() if match["outcome"] in labels
        }
        matched_occurrences = set()
        subjects: dict[str, tuple[str, ...]] = {}
        for clause, (database, subject, demo) in occurrences.items():
            if demo and not (source_population and source_population.get("official_demo") is True):
                continue
            scope: tuple[str, ...] = ()
            if database:
                if source_population is None or source_population.get("database") != database:
                    continue
                primary_owners = _source_population_owners(database, plan=plan, source=source_population)
                cohort_input = sole_typed_cohort_input(step)
                producers = [owner for owner in plan.steps if cohort_input in owner.expected_outputs]
                if len(producers) != 1:
                    continue
                producer = producers[0]
                if producer.step_id not in primary_owners and not is_host_bound_cohort_publisher(producer):
                    continue
                scope = (producer.step_id,)
            evidence = (*scope, step.step_id)
            if subject in terms:
                subjects[subject] = evidence
            else:
                # A bilingual label can put the registered name before its local name.
                bilingual = re.fullmatch(r"([a-z][a-z0-9 -]*?)([\u3400-\u9fff]+)", subject)
                if (
                    bilingual is None or bilingual[1].strip() not in terms
                    or bilingual[2] not in comparison_labels
                ):
                    continue
                subjects[bilingual[2]] = evidence
            matched_occurrences.add(clause)
            if len(portions[clause][2]) == 1:
                owners[clause] = evidence
        for clause, match in contrasts.items():
            database, _, parts = portions[clause]
            has_scope = database or (len(parts) == 2 and parts[0])
            if (
                match["group"] in subjects and match["outcome"] in labels
                and (not has_scope or clause in matched_occurrences)
            ):
                owners[clause] = subjects[match["group"]]
    return owners


def _standard_report_clause(clause: str, *, plan: AnalysisPlan) -> dict[str, Any] | None:
    """Credit a standard report surface only where its typed product is planned."""
    text = _REPORT_LEAD.sub("", normalize_question_quote(clause).strip(" ,.;?!"))
    parts = _REPORT_JOIN.split(text)
    requested = {
        kind for kind, pattern in _STANDARD_REPORT_SURFACES.items()
        if any(pattern.fullmatch(part) for part in parts)
    }
    if not requested or any(
        not any(_STANDARD_REPORT_SURFACES[kind].fullmatch(part) for kind in requested) for part in parts
    ):
        return None
    outputs = {output for step in plan.steps for output in step.expected_outputs}
    available = {
        "baseline": any(step.table_one_spec is not None or (
            declared_runtime_outcomes(step) and (
                {"table:landmark_table_one", "table:landmark_continuous_table_one"} & set(step.expected_outputs)
            )
        ) for step in plan.steps),
        "km": any(
            panel.chart_type == "kaplan_meier_curve" and panel.figure_output in step.expected_outputs
            and set(panel.source_products) <= outputs
            for step in plan.steps for panel in step.figure_panels
        ),
        "cox": any(
            panel.article_role == "survival_effect" and panel.figure_output in step.expected_outputs
            and {"table:landmark_cox_summary", "table:landmark_continuous_cox_summary"}.intersection(panel.source_products, outputs)
            for step in plan.steps for panel in step.figure_panels
        ),
    }
    covered = all(available[kind] for kind in requested)
    return {
        "quote": clause, "disposition": "covered_by_default_section" if covered else "not_covered",
        "reason_code": DEFAULT_SECTION_REASON if covered else QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"],
        "evidence": None,
        **({"default_section": "Results — Baseline Characteristics and Survival Results"} if covered else {}),
    }


def _measured_input_groups(
    denoted: Sequence[frozenset[str]], *, matcher: QuestionQuoteMatcher,
    plan: AnalysisPlan, named_only: bool = True,
) -> tuple[frozenset[str], ...]:
    if not denoted:
        return ()
    statistical_aliases = {
        statistical_only_clinical_alias(matcher.question, term)
        for term in ("proportional_hazards", "hazard_ratio", "positive_likelihood_ratio")
    }
    return tuple(
        columns for columns in denoted if not statistical_aliases.intersection(columns)
        and (not named_only or any(matcher.find(alias) for column in columns for alias in _concept_names(column, plan)))
    )


def _ph_diagnostics_owners(
    quote: str,
    *,
    matcher: QuestionQuoteMatcher,
    plan: AnalysisPlan,
    inputs: Sequence[frozenset[str]],
    registered: Mapping[str, set[str]],
    offset: int = 0,
) -> tuple[str, ...] | None:
    """Return the PH owners, or None when the quote requests a different analysis."""

    span = matcher.find(quote, offset=offset)
    if span is None:
        requested = ph_diagnostics_requested(quote)
    else:
        requested = ph_diagnostics_requested(matcher.question, start=span.start, end=span.end)
    if not requested:
        return None
    return tuple(
        owner for owner in survival_ph_diagnostics_owner_steps(plan)
        if all(columns & registered[owner] for columns in inputs)
    )


def _judge_clauses(
    item: QuestionRequirement, *, requirements: Sequence[QuestionRequirement],
    plan: AnalysisPlan, host_facts: Sequence[Mapping[str, Any]],
    matcher: QuestionQuoteMatcher,
    denoted: Sequence[frozenset[str]],
    registered: Mapping[str, set[str]],
    missing_named_input: bool,
    sealed_owner_concepts: Mapping[str, Collection[str]] | None = None,
    compiled_plan_sha256: str | None = None,
    survival_design: Mapping[str, Any] | None = None,
    source_population: Mapping[str, Any] | None = None,
    sealed: Sequence[str] = (),
) -> tuple[dict[str, Any], ...]:
    clauses = requirement_clauses(item)
    if not clauses:
        return ()
    rows = []
    digest = analysis_plan_sha256(plan) if host_facts else ""
    valid_digests = {value for value in (digest, compiled_plan_sha256) if value}
    step_ids = {step.step_id for step in plan.steps}
    proposal = getattr(plan, "adjustment_proposal", None)
    proposal_present = bool(proposal and proposal.source_step_id in step_ids)
    registered_columns = set().union(*registered.values())
    quote_span = matcher.find(item.quote)
    descriptive_owners = _descriptive_analysis_owners(
        clauses, plan=plan, denoted=denoted, source_population=source_population,
    ) if item.kind == "analysis" else {}
    for index, clause in enumerate(clauses):
        # A compound item can carry coordinates from its other clauses.
        local_inputs = _measured_input_groups(denoted, matcher=QuestionQuoteMatcher(clause), plan=plan)
        if item.kind == "analysis" and (survival_facet := _survival_design_facet(clause)):
            rows.append(_survival_clause_row(survival_facet, clause, survival_design))
            continue
        if item.kind == "analysis" and (database := source_icu_population_database(clause)):
            owners = _source_population_owners(database, plan=plan, source=source_population, denoted=local_inputs)
            rows.append({
                "quote": clause, "disposition": "covered" if owners else "not_covered",
                "evidence": {
                    "source": "host_verified", "source_ref": "research_context.json.cohort",
                    "owner_step_ids": list(owners),
                    "statement": "The cohort owner binds the selected database's ICU stays.",
                } if owners else None,
            })
            continue
        if any(not columns & registered_columns for columns in local_inputs):
            rows.append({"quote": clause, "disposition": "not_covered", "evidence": None})
            continue
        if item.kind == "analysis" and (comparison := _phenotype_comparison_evidence(
            clause, clauses[index - 1] if index else "", plan=plan, inputs=local_inputs,
        )) is not None:
            rows.append(comparison)
            continue
        if owners := descriptive_owners.get(clause):
            rows.append({
                "quote": clause, "disposition": "covered",
                "evidence": {"source": "host_verified", "source_ref": "analysis_plan.json",
                             "owner_step_ids": list(owners),
                             "statement": "The typed distribution reports the named groups and outcome."},
            })
            continue
        if (report := _standard_report_clause(clause, plan=plan)) is not None:
            rows.append({"quote": clause, "disposition": "not_covered", "evidence": None} if missing_named_input else report)
            continue
        ph_owners = _ph_diagnostics_owners(
            clause, matcher=matcher, plan=plan, inputs=local_inputs, registered=registered,
            offset=quote_span.start if quote_span else 0,
        )
        if ph_owners is not None:
            if missing_named_input:
                ph_owners = ()
            rows.append({
                "quote": clause,
                "disposition": "covered" if ph_owners else "not_covered",
                "evidence": {
                    "source": "host_verified",
                    "source_ref": f"analysis_plan.json.steps[{ph_owners[0]}]",
                    "owner_step_ids": list(ph_owners),
                    "statement": _PH_DIAGNOSTIC_EVIDENCE,
                } if ph_owners else None,
            })
            continue
        delivery_only = bool(neutral_delivery_kinds(clause) or manuscript_request_only(clause))
        if not item.concepts or delivery_only:
            atom = item.model_copy(update={
                "quote": clause, "clauses": [], "deliverable_kinds": [],
                "concepts": [], "analysis_exposures": [],
            })
            judgment = _judge_claim_boundary(atom) or _judge_run_delivery(atom, plan=plan)
            if judgment is not None:
                rows.append({
                    "quote": clause, "disposition": judgment.disposition,
                    "reason_code": judgment.reason_code,
                    "evidence": (
                        {**judgment.delivery, "source_ref": "analysis_plan.json"}
                        if judgment.delivery else None
                    ),
                    **({"default_section": judgment.default_section} if judgment.default_section else {}),
                    **({"fact": judgment.fact} if judgment.fact else {}),
                })
                continue
        # Exact, subject-free checks name no clinical inputs. The concepts the
        # Planner attached to their parent do not narrow their stated scope.
        planned = requested_plan_deliverables(clause, checks_only=bool(item.concepts))
        if planned:
            delivery = None if missing_named_input else planned_delivery_evidence(planned, plan=plan)
            rows.append({
                "quote": clause, "disposition": "covered" if delivery else "not_covered",
                "evidence": {**delivery, "source_ref": "analysis_plan.json"} if delivery else None,
                **({"reason_code": HOST_DELIVERY_REASON} if delivery and item.kind == "delivery" else {}),
            })
            continue
        if item.kind == "delivery":
            rows.append({"quote": clause, "disposition": "not_covered", "evidence": None})
            continue
        # A bare "units" inherits the previous window's subject; another
        # variable's unit statement must not accidentally answer this clause.
        sources = [
            other for other in requirements if other.id != item.id and not other.gap
            and len(other.quote) < len(item.quote)
            and other.note and other.coverage in {"plan", "definition_only"}
            and _words(clause).casefold() in _words(other.quote).casefold()
            and (not index or clause.casefold() not in {"unit", "units", "单位"}
                 or not other.concepts
                 or _words(clauses[index - 1]).casefold() in _words(other.quote).casefold())
        ]
        concepts = {concept for source in sources for concept in source.concepts} or set(item.concepts)
        facet = next((key for key, pattern in _METHOD_FACETS.items()
                      if re.search(pattern, clause, re.IGNORECASE)), None)
        candidates = [dict(value) for value in host_facts if (
            facet is not None and value.get("facet") == facet
            and isinstance(value.get("source_ref"), str) and value["source_ref"].strip()
            and value.get("statement") and value.get("plan_sha256") in valid_digests
            and (
                facet != "covariates"
                or value.get("plan_sha256") == digest
                or proposal_present
            )
            and (not value.get("concepts") or concepts.intersection(value["concepts"]))
            and _fact_matches_clause(value, clause, facet)
        )]
        if facet == "grading":
            # Prefer a component's own rule over an aggregate that depends on
            # that same component, without naming any particular score.
            contract_ids = {value["statement"].get("contract_id") for value in candidates
                            if isinstance(value["statement"], Mapping)}
            candidates = [value for value in candidates if not (
                isinstance(value["statement"], Mapping)
                and contract_ids.intersection(value["statement"].get("depends_on_contracts", ()))
            )]
        fact = next(iter(candidates), None)
        stated = next((source for source in sources if not _DEFAULT_CLAIM.search(source.note or "")), None)
        evidence = (
            fact
            or (
                {
                    "source": "plan_declared",
                    "source_ref": f"question_requirements.json.stated[{stated.id}]",
                    "statement": stated.note,
                }
                if stated
                else _plan_clause_statement(plan, clause)
            )
            or _typed_clause_owner_evidence(
                clause,
                plan=plan,
                denoted=denoted,
                sealed_owner_concepts=sealed_owner_concepts or {},
            )
            or _analysis_role_clause_evidence(clause, plan=plan, denoted=denoted, sealed=sealed)
        )
        rows.append({
            "quote": clause, "disposition": "covered" if evidence else "not_covered",
            "evidence": evidence,
        })
    return tuple(rows)


def _plan_clause_statement(plan: AnalysisPlan, clause: str) -> dict[str, str] | None:
    """Credit an actual plan statement, retaining the field it was read from."""
    statements = [(f"analysis_plan.json.steps[{step.step_id}].intent", getattr(step, "intent", "")) for step in plan.steps]
    if getattr(plan, "design_selection", None):
        statements.extend(
            (f"analysis_plan.json.design_selection.candidates[{candidate.design_id}].reviewable_plan[{index}]", text)
            for candidate in plan.design_selection.candidates if candidate.disposition == "selected"
            for index, text in enumerate(candidate.reviewable_plan or ())
        )
    for source, statement in statements:
        if _words(clause).casefold() in _words(statement).casefold() and not _DEFAULT_CLAIM.search(statement) and not re.search(
            r"\b(?:no|not|never|cannot|without|unsupported)\b|不(?:做|进行|支持|可)|未(?:计划|安排)",
            statement, re.IGNORECASE,
        ):
            return {"source": "plan_declared", "source_ref": source, "statement": statement}
    return None


def _strip_exposure_suffix(name: str) -> str:
    lowered = name.casefold()
    for suffix in _EXPOSURE_SUFFIXES:
        if lowered.endswith(suffix) and len(lowered) > len(suffix) + 1:
            return lowered[:-len(suffix)]
    return lowered


_CJK_LEADING_QUALIFIERS = ("总", "血浆", "血清", "动脉", "静脉", "血", "尿")
_CJK_TRAILING_QUALIFIERS = (
    "时间窗", "评分", "分项", "指标", "模式", "状态", "水平", "浓度",
    "计数", "测定", "检查", "数值", "值", "量",
)
_EN_QUALIFIER_WORDS = re.compile(
    r"^(?:total|serum|plasma|blood|arterial|venous)\s+|"
    r"\s+(?:score|subscore|component|level|concentration|count|status|mode|windows?|duration)$",
    re.IGNORECASE,
)


def _compact_cjk(text: str) -> str:
    """Remove whitespace adjacent to CJK characters so 'X 肝脏' matches 'X肝脏'."""
    collapsed = _words(text).casefold()
    collapsed = re.sub(r"(?<=[\u3400-\u9fff])\s+|\s+(?=[\u3400-\u9fff])", "", collapsed)
    return collapsed


def _term_variants(raw: str) -> set[str]:
    clean = _words(raw).strip(" ()（）[]【】")
    if not clean:
        return set()
    variants: set[str] = {clean}
    if re.search(r"[\u3400-\u9fff]", clean):
        compact = _compact_cjk(clean)
        variants.add(compact)
        frontier = {compact}
        while frontier:
            next_frontier: set[str] = set()
            for candidate in frontier:
                for suffix in _CJK_TRAILING_QUALIFIERS:
                    if candidate.endswith(suffix) and len(candidate) - len(suffix) >= 2:
                        stem = candidate[:-len(suffix)]
                        if stem not in variants:
                            variants.add(stem)
                            next_frontier.add(stem)
                for prefix in _CJK_LEADING_QUALIFIERS:
                    if candidate.startswith(prefix) and len(candidate) - len(prefix) >= 2:
                        stem = candidate[len(prefix):]
                        if stem not in variants:
                            variants.add(stem)
                            next_frontier.add(stem)
            frontier = next_frontier
    else:
        trimmed = _EN_QUALIFIER_WORDS.sub("", clean).strip()
        if trimmed and trimmed != clean:
            variants.add(trimmed)
    return variants


def _term_matches_quote(term: str, quote_folded: str, quote_compact: str) -> bool:
    clean = _words(term).casefold().strip(" ()（）[]【】")
    if len(clean) < 2:
        return False
    if re.search(r"[\u3400-\u9fff]", clean):
        return _compact_cjk(clean) in quote_compact
    if len(clean) < 3 and not re.search(r"[_0-9]", clean):
        return False
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(clean)}(?![a-z0-9])", quote_folded))


def _exposure_surface_terms(
    exposure: str,
    *,
    requirements: Sequence[QuestionRequirement],
    plan: AnalysisPlan | None,
    named: Sequence[NamedQuestionConcept],
) -> set[str]:
    raw_terms: set[str] = {exposure, exposure.replace("_", " ")}
    base = _strip_exposure_suffix(exposure)
    if base:
        raw_terms.add(base)
        raw_terms.add(base.replace("_", " "))
        prefix = base.split("_", 1)[0]
        if len(prefix) >= 4:
            raw_terms.add(prefix)
    if plan is not None:
        labels = getattr(plan, "display_labels", None)
        if isinstance(labels, Mapping):
            label = labels.get(exposure)
            if isinstance(label, str) and label.strip():
                raw_terms.add(label.strip())
    for item in named:
        if exposure in item.concepts or base in item.concepts:
            if item.evidence:
                raw_terms.add(item.evidence)
    for other in requirements:
        if len(other.concepts) == 1 and other.concepts[0] == exposure and other.quote:
            raw_terms.add(other.quote)
    try:
        from easyicu.concept.catalog import CONCEPT_DICTIONARY
    except Exception:
        CONCEPT_DICTIONARY = {}
    for key in (exposure, base):
        entry = CONCEPT_DICTIONARY.get(key)
        if not entry:
            continue
        for label in entry[:2]:
            text = str(label or "").strip()
            if not text:
                continue
            raw_terms.add(text)
            for part in re.split(r"[/()（）—:,，、]+", text):
                piece = part.strip()
                if len(piece) >= 2:
                    raw_terms.add(piece)
    expanded: set[str] = set()
    for term in raw_terms:
        expanded.update(_term_variants(term))
    return expanded


def quote_names_competing_exposures(
    quote: str,
    exposures: Sequence[str],
    *,
    requirements: Sequence[QuestionRequirement] = (),
    plan: AnalysisPlan | None = None,
    named: Sequence[NamedQuestionConcept] = (),
) -> bool:
    """Whether ``quote`` explicitly names two or more competing exposures to arrange.

    Design, alignment, missingness, stability, and methods requirements that do
    not name competing exposures return ``False`` even when multiple clinical
    concepts are attached to the requirement.
    """
    unique = tuple(dict.fromkeys(str(value).strip() for value in exposures if str(value or "").strip()))
    if len(unique) < 2:
        return False
    text = _words(quote)
    if not text or _METHOD_REQUEST.match(text):
        return False
    folded = text.casefold()
    compact = _compact_cjk(text)
    if _MULTI_EXPOSURE_PHRASE_RE.search(text):
        return True
    matched_by_exposure: dict[str, set[str]] = {}
    for exposure in unique:
        terms = _exposure_surface_terms(
            exposure, requirements=requirements, plan=plan, named=named
        )
        hits = {
            _compact_cjk(term) if re.search(r"[\u3400-\u9fff]", term) else _words(term).casefold()
            for term in terms
            if _term_matches_quote(term, folded, compact)
        }
        if hits:
            matched_by_exposure[exposure] = hits
    if len(matched_by_exposure) < 2:
        return False
    # Distinct surface mentions (e.g. "sig_alpha and sig_beta") always name
    # competing exposures. When two exposure columns share the same stem
    # (e.g. status vs duration of one intervention), require an explicit
    # alternative operationalization conjunction ("or" / "vs" / "或").
    distinct_terms = set().union(*matched_by_exposure.values())
    if len(distinct_terms) >= 2 and any(
        len(left - right) > 0 and len(right - left) > 0
        for index, left in enumerate(matched_by_exposure.values())
        for right in list(matched_by_exposure.values())[index + 1:]
    ):
        return True
    return bool(_ALTERNATIVE_CONJUNCTION_RE.search(text))


def question_analysis_exposures(
    item: QuestionRequirement, requirements: Sequence[QuestionRequirement],
    *, sealed: Sequence[str],
    plan: AnalysisPlan | None = None,
    named: Sequence[NamedQuestionConcept] = (),
) -> tuple[str, ...]:
    """The exposures this analysis asks to study, retaining old definition demotions.

    New specs name their exposure roles explicitly. Only requirements whose own
    quote names two or more competing exposure candidates trigger an exposure
    arrangement choice; design/methods/single-exposure requirements never do.
    """
    if item.kind != "analysis" or item.gap:
        return ()
    if len(item.analysis_exposures) > 1:
        candidates = tuple(item.analysis_exposures)
        if quote_names_competing_exposures(
            item.quote, candidates, requirements=requirements, plan=plan, named=named,
        ):
            return candidates
        return ()
    if len(sealed) != 2 or not set(sealed) <= set(item.concepts):
        return ()
    if not re.search(r"association|relationship|against|关联|关系", item.quote, re.IGNORECASE):
        return ()
    defined = {concept for other in requirements if other.kind == "definition" for concept in other.concepts}
    additional = [concept for concept in item.concepts if concept in defined and concept not in sealed]
    if not additional:
        return ()
    candidates = (sealed[0], *additional)
    if quote_names_competing_exposures(
        item.quote, candidates, requirements=requirements, plan=plan, named=named,
    ):
        return candidates
    return ()


def _judge_exposures(
    item: QuestionRequirement, exposures: Sequence[str], *, plan: AnalysisPlan,
    sealed: Sequence[str], relatives: Callable[[str], frozenset[str]],
    decision: ExposureArrangementDecision | None = None,
    decided_primary: str | None = None,
) -> JudgedRequirement:
    if decision is not None and decided_primary is not None:
        # The researcher answered this choice (B29): only the chosen exposures
        # need an owner, and a model's renewed "needs_choice" claim does not
        # reopen it.  The choice is never offered again for these exposures.
        chosen = (decided_primary,) if decision.option == "only_primary" else tuple(exposures)
        owners = _exposure_owners(chosen, plan=plan, sealed=sealed, relatives=relatives)
        missing = [exposure for exposure, steps in owners.items() if not steps]
        answer = (
            f"The researcher chose {decision.option} for {decision.primary} "
            f"and {', '.join(decision.additional)}"
        )
        if not missing:
            return JudgedRequirement(
                item, "covered", EXPOSURE_DECISION_REASON,
                tuple(dict.fromkeys(owner for group in owners.values() for owner in group)),
                host_judged=True, fact=f"{answer}; the plan analyses the chosen exposures.",
            )
        return JudgedRequirement(
            item, "not_covered", QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"], host_judged=True,
            fact=f"{answer}; the plan has no analysis owner for {', '.join(missing)}.",
            missing_exposure_owners=tuple(missing),
        )
    owners = _exposure_owners(exposures, plan=plan, sealed=sealed, relatives=relatives)
    if item.coverage != "needs_choice" and all(owners.values()):
        return JudgedRequirement(item, "covered", "typed_plan_owner_present",
                                 tuple(dict.fromkeys(owner for group in owners.values() for owner in group)),
                                 host_judged=True)
    primary = sealed[0] if sealed and sealed[0] in exposures else exposures[0]
    return JudgedRequirement(
        item, "not_covered", "question_named_exposure_choice_required", host_judged=True,
        exposure_choice={
            "primary_exposure": primary,
            "additional_exposures": [name for name in exposures if name != primary],
            "options": ["analyse_both", "primary_and_secondary", "only_primary"],
            "question": "Analyse both, keep the current primary and the other secondary, or analyse only the current primary?",
        },
    )


def _exposure_owners(
    exposures: Sequence[str], *, plan: AnalysisPlan,
    sealed: Sequence[str], relatives: Callable[[str], frozenset[str]],
) -> dict[str, tuple[str, ...]]:
    """The analysis steps that own each exposure's analysis of the sealed outcome."""

    outcome = sealed[1] if len(sealed) == 2 else (plan.endpoint.name if plan.endpoint else "")
    owners: dict[str, tuple[str, ...]] = {}
    lineages = {exposure: relatives(exposure) for exposure in exposures}
    for exposure, lineage in lineages.items():
        # One shared source column must not satisfy two distinct exposures.
        columns = {exposure} | (lineage - {
            column for other, related in lineages.items() if other != exposure for column in related
        })
        owners[exposure] = tuple(step.step_id for step in plan.steps if (
            step.planned_analysis_role in ANALYSIS_ROLES
            and any(req.exposure_source in columns and req.outcome == outcome
                    and req.analysis_role == step.planned_analysis_role
                    and req.exposure_source in step.inputs and req.outcome in step.inputs
                    and req.required_for_step_success
                    for req in step.model_requirements)
        ) or (
            len(sealed) == 2 and sealed[0] in columns
            and step.planned_analysis_role == "primary" and step.runtime_outcome_contract is not None
            and step.runtime_outcome_contract.owner_ref in step.icu_rule_refs
            and outcome in step.runtime_outcome_contract.outcomes
            and str(step.method or "").startswith("signed_")
            and sealed[0] in step.inputs
        ))
    return owners


def question_requirement_is_primary(kind: str | None, aim_role: str | None, analysis_type: str | None) -> bool:
    """Read the stated aim role, with a family binding for older typed records."""
    if aim_role is not None:
        return aim_role == "primary"
    return kind is not None and kind == _PRIMARY_KIND_BY_FAMILY.get(canonical_analysis_family(analysis_type))


def judge_question_requirements(
    requirements: Iterable[QuestionRequirement],
    *,
    plan: AnalysisPlan,
    family_template: bool,
    relatives: Callable[[str], frozenset[str]],
    check_gap: GapCheck,
    sealed_owner_concepts: Mapping[str, Collection[str]] | None = None,
    host_facts: Sequence[Mapping[str, Any]] = (),
    sealed: Sequence[str] = (),
    question: str | None = None,
    decisions: Sequence[ExposureArrangementDecision] = (),
    adopt_default_limitation: bool = False,
    compiled_plan_sha256: str | None = None,
    named: Sequence[NamedQuestionConcept] = (),
    recorded_quote_spans: Mapping[str, QuestionQuoteSpan] | None = None,
) -> tuple[JudgedRequirement, ...]:
    """Decide how the compiled plan answers each stated requirement.

    ``sealed_owner_concepts`` maps a sealed owner's method to the concepts it
    analyses through its authority, which its inputs do not name. Methods
    clauses read recorded statements and digest-bound ``host_facts``; they
    never grant an analysis owner to a scientific claim.
    """

    # Infer a legacy role only when the caller supplies the source question.
    # The candidate's copy alone cannot establish what the researcher asked.
    analysis_type = getattr(plan, "analysis_type", None)
    requirements = tuple(
        item.model_copy(update={"aim_role": "primary"})
        if question is not None and item.aim_role is None
        and question_requirement_is_primary(item.kind, None, analysis_type)
        else item
        for item in requirements
    )
    matcher = QuestionQuoteMatcher(question if question is not None else plan.research_question)
    valid_digests = {value for value in (analysis_plan_sha256(plan) if host_facts else None, compiled_plan_sha256) if value}
    contract = _recorded_host_statement(_SURVIVAL_DESIGN_FACT, host_facts, valid_digests)
    survival_design = landmark_survival_design_evidence(plan, contract) if contract is not None else None
    source_population = _recorded_host_statement(_SOURCE_ICU_POPULATION_FACT, host_facts, valid_digests)
    registered = {
        step.step_id: set(step.inputs) | _analysis_role_columns(step, plan=plan, sealed=sealed)
        | set((sealed_owner_concepts or {}).get(str(getattr(step, "method", None) or "").strip(), ()))
        for step in plan.steps
    }
    registered_columns = set().union(*registered.values())
    judged = tuple(
        _judge(
            item,
            plan=plan,
            family_template=family_template,
            relatives=relatives,
            check_gap=check_gap,
            sealed_owner_concepts=sealed_owner_concepts or {},
            requirements=requirements, host_facts=host_facts, sealed=sealed,
            decisions=decisions,
            compiled_plan_sha256=compiled_plan_sha256,
            named=named,
            matcher=matcher,
            survival_design=survival_design,
            source_population=source_population,
            registered=registered,
            registered_columns=registered_columns,
        )
        for item in requirements
    )
    if question is not None or recorded_quote_spans:
        spans = recorded_quote_spans or {}
        judged = tuple(
            replace(entry, quote_span=(
                spans.get(entry.requirement.id)
                or (matcher.find(entry.requirement.quote) if question is not None else None)
            )) for entry in judged
        )
    if adopt_default_limitation or _has_adopted_default_fact(host_facts):
        judged = tuple(_adopt_default_limitation(entry) for entry in judged)
    return judged


def _judge_claim_boundary(item: QuestionRequirement) -> JudgedRequirement | None:
    if (
        item.kind in {"claim_boundary_statement", "analysis", "delivery"}
        and not (item.concepts or item.analysis_exposures or item.deliverable_kinds or item.gap)
        and _states_claim_boundary(item.quote)
    ):
        # The Writer states evidence-backed limits in Limitations, and the
        # manuscript claim policy checks unsupported scientific statements.
        return JudgedRequirement(
            item,
            "covered_by_default_section",
            DEFAULT_SECTION_REASON,
            host_judged=True,
            fact="The manuscript states evidence-backed claim boundaries in Limitations.",
            default_section="Limitations",
        )
    return None


def _judge_run_delivery(item: QuestionRequirement, *, plan: AnalysisPlan) -> JudgedRequirement | None:
    stated_deliveries = requirement_delivery_kinds(item)
    if (
        not stated_deliveries and item.kind in {"analysis", "delivery"}
        and not (item.concepts or item.analysis_exposures or item.clauses or item.gap)
        and manuscript_request_only(item.quote)
    ):
        # 「写成论文」 alone asks for the paper: the card's manuscript documents answer it.
        stated_deliveries = MANUSCRIPT_DOCUMENT_KINDS
    selection = getattr(plan, "deliverables", None)
    host_kinds = set(stated_deliveries).intersection(HOST_DELIVERY_KINDS)
    needs_document_choice = bool(selection and host_kinds and not selection.confirmed)
    needs_result_choice = (
        item.kind in {"analysis", "delivery"} and not item.gap and not item.concepts and not item.clauses
        and has_source_alternatives(item.quote)
        and set(neutral_delivery_kinds(item.quote)) == {"figures", "result_tables"}
        and not (selection and selection.source == "system_default" and selection.recommended_default
                 and {"figures", "result_tables"}.issubset(selection.recommended_default.outputs))
    )
    if needs_document_choice or needs_result_choice:
        return JudgedRequirement(
            item, "needs_clarification", HOST_DELIVERY_CLARIFICATION, host_judged=True,
            gap=item.gap, verification="unverified" if item.gap else None,
            fact=HOST_DELIVERY_CLARIFICATION_MESSAGE if needs_document_choice else
            "Choose which result products to include in the conversation.",
        )
    delivery_kinds = tuple(
        kind for kind in stated_deliveries
        if kind not in host_kinds or selection is None or kind in selection.requested
    )
    if not stated_deliveries:
        return None
    if not delivery_kinds:
        return JudgedRequirement(
            item, "not_requested", "question_deliverable_explicitly_excluded", host_judged=True,
            gap=item.gap, verification="unverified" if item.gap else None,
        )
    delivery = planned_run_delivery_evidence(delivery_kinds, plan=plan)
    if delivery is not None:
        return JudgedRequirement(
            item, "covered", HOST_DELIVERY_REASON, host_judged=True,
            gap=item.gap, verification="unverified" if item.gap else None,
            fact=str(delivery["reason"]), delivery=delivery,
        )
    return JudgedRequirement(
        item, "not_covered", QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"], host_judged=True,
        gap=item.gap, verification="unverified" if item.gap else None,
        fact="The plan lacks a typed owner for at least one requested deliverable.",
    )


def _judge(
    item: QuestionRequirement,
    *,
    plan: AnalysisPlan,
    family_template: bool,
    relatives: Callable[[str], frozenset[str]],
    check_gap: GapCheck,
    sealed_owner_concepts: Mapping[str, Collection[str]],
    requirements: Sequence[QuestionRequirement],
    host_facts: Sequence[Mapping[str, Any]],
    sealed: Sequence[str],
    matcher: QuestionQuoteMatcher,
    registered: Mapping[str, set[str]],
    registered_columns: set[str],
    decisions: Sequence[ExposureArrangementDecision] = (),
    compiled_plan_sha256: str | None = None,
    named: Sequence[NamedQuestionConcept] = (),
    survival_design: Mapping[str, Any] | None = None,
    source_population: Mapping[str, Any] | None = None,
) -> JudgedRequirement:
    if item.extraction_issue:
        return JudgedRequirement(
            item, "not_covered", item.extraction_issue, host_judged=True,
            fact=_CLAUSE_EXTRACTION_LIMITATION,
        )
    if item.kind not in KNOWN_REQUIREMENT_KINDS:
        return JudgedRequirement(
            item,
            "not_covered",
            UNKNOWN_KIND_REASON,
            host_judged=True,
            fact=f"Requirement kind {item.kind!r} is not a recognized requirement kind.",
        )
    default_section = DEFAULT_SECTION_BY_KIND.get(item.kind)
    if default_section is not None and not item.concepts and not (item.gap and item.gap.concept):
        return JudgedRequirement(
            item,
            "covered_by_default_section",
            DEFAULT_SECTION_REASON,
            host_judged=True,
            fact=f"Covered by default report section: {default_section}.",
            default_section=default_section,
        )
    denoted = [relatives(concept) for concept in item.concepts]
    missing_named_input = any(
        not columns & registered_columns
        for columns in _measured_input_groups(denoted, matcher=matcher, plan=plan)
    )
    if item.kind in {"analysis", "delivery"} and not item.gap and not requirement_clauses(item):
        if (surface := _standard_report_clause(item.quote, plan=plan)) is not None:
            if missing_named_input:
                return JudgedRequirement(
                    item, "not_covered", QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"], host_judged=True,
                )
            return JudgedRequirement(
                item, surface["disposition"], surface["reason_code"], host_judged=True,
                default_section=surface.get("default_section"),
            )
    judgment = _judge_claim_boundary(item) or _judge_run_delivery(item, plan=plan)
    if judgment is not None:
        return judgment
    # A generic checks quote cannot name competing exposures. Some saved
    # drafts attached the primary coordinates anyway; the complete quote
    # must match the closed checks grammar before that metadata is set aside.
    planned = (
        requested_plan_deliverables(item.quote, checks_only=bool(item.concepts))
        if item.kind in {"analysis", "delivery"}
        and (item.gap is None or (not item.concepts and item.gap.concept is None)) else ()
    )
    delivery = planned_delivery_evidence(planned, plan=plan) if planned and not missing_named_input else None
    if delivery is not None:
        return JudgedRequirement(
            item, "covered", HOST_DELIVERY_REASON, host_judged=True,
            gap=item.gap, verification="unverified" if item.gap else None,
            fact=str(delivery["reason"]), delivery=delivery,
        )
    exposures = question_analysis_exposures(
        item, requirements, sealed=sealed, plan=plan, named=named,
    )
    if exposures:
        decision, primary = next(
            ((row, primary) for row in decisions if (primary := row.primary_for(exposures, relatives)) is not None),
            (None, None),
        )
        return _judge_exposures(
            item, exposures, plan=plan, sealed=sealed, relatives=relatives, decision=decision,
            decided_primary=primary,
        )
    if survival_design is not None and not any(
        step.step_id in survival_design["owner_step_ids"]
        and all(columns.intersection(step.inputs) for columns in denoted)
        for step in plan.steps
    ):
        survival_design = None
    clauses = _judge_clauses(
        item,
        requirements=requirements,
        plan=plan,
        host_facts=host_facts,
        matcher=matcher,
        denoted=denoted,
        registered=registered,
        missing_named_input=missing_named_input,
        sealed_owner_concepts=sealed_owner_concepts,
        compiled_plan_sha256=compiled_plan_sha256,
        survival_design=survival_design,
        source_population=source_population,
        sealed=sealed,
    )
    if clauses:
        pending = next((row for row in clauses if row["disposition"] == "needs_clarification"), None)
        if pending is not None:
            return JudgedRequirement(
                item, "needs_clarification", HOST_DELIVERY_CLARIFICATION,
                host_judged=True, clauses=clauses, fact=pending["fact"],
            )
        if any(row["disposition"] == "not_covered" for row in clauses):
            return JudgedRequirement(
                item, "not_covered", QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"],
                host_judged=True, clauses=clauses,
            )
        return JudgedRequirement(
            item, "covered", "question_methods_clauses_covered",
            owner_step_ids=tuple(dict.fromkeys(
                owner for row in clauses
                for owner in (row.get("evidence") or {}).get("owner_step_ids", ())
            )), host_judged=True, clauses=clauses,
        )
    if planned and item.gap is None:
        return JudgedRequirement(
            item, "not_covered", QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"], host_judged=True,
        )
    if item.kind == "analysis" and item.gap is None:
        if survival_facet := _survival_design_facet(item.quote):
            evidence = _survival_clause_evidence(survival_facet, item.quote, design=survival_design)
            return JudgedRequirement(
                item, "covered" if evidence else "not_covered",
                _SURVIVAL_DESIGN_REASON if evidence else QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"],
                host_judged=True,
                owner_step_ids=tuple(evidence["owner_step_ids"]) if evidence else (),
                fact="Signed landmark survival authority declares this design." if evidence else None,
                clauses=(_survival_clause_row(survival_facet, item.quote, survival_design),),
            )
    if item.kind in {"analysis", "claim_boundary_statement"} and item.gap is None:
        # An atomic diagnostic inherits its attached inputs from the whole question.
        inputs = _measured_input_groups(denoted, matcher=matcher, plan=plan, named_only=False)
        ph_owners = _ph_diagnostics_owners(item.quote, matcher=matcher, plan=plan, inputs=inputs, registered=registered)
        if ph_owners is not None:
            return JudgedRequirement(
                item, "covered" if ph_owners else "not_covered",
                "typed_plan_owner_present" if ph_owners else QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"],
                owner_step_ids=ph_owners, reading_step_ids=ph_owners, host_judged=True,
                fact=_PH_DIAGNOSTIC_EVIDENCE if ph_owners else None,
            )
    analysing = [
        step for step in plan.steps if step.planned_analysis_role in ANALYSIS_ROLES
    ]

    def reads(step: Any) -> set[str]:
        method = str(getattr(step, "method", None) or "").strip()
        return {*step.inputs, *sealed_owner_concepts.get(method, ())}

    reading = tuple(
        step.step_id
        for step in analysing
        if any(columns & reads(step) for columns in denoted)
    )
    if item.kind == "definition":
        if database := source_icu_population_database(item.quote):
            owners = _source_population_owners(database, plan=plan, source=source_population, denoted=denoted)
            return JudgedRequirement(
                item, "covered" if owners else "not_covered",
                "typed_plan_owner_present" if owners else QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"],
                owner_step_ids=owners, host_judged=True,
                fact="Typed cohort owner binds the selected database's ICU stays." if owners else None,
            )
        if not reading and not _defines_the_population(plan, denoted, relatives):
            # A question word that defines nothing the plan reads or selects
            # (a target population such as "septic patients" over an
            # all-row cohort) would be silently dropped: the plan answers
            # another population.  Not covered, so the plan goes back.
            return JudgedRequirement(
                item, "not_covered", QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"],
                host_judged=True,
            )
        return JudgedRequirement(
            item, "definition_only", DEFINITION_REASON, reading_step_ids=reading
        )
    if item.effect_measure is not None:
        return _judge_effect_measure(
            item, plan=plan, family_template=family_template,
            check_gap=check_gap, reading=reading,
        )
    if item.kind == "cohort_accounting" and item.gap is None:
        # Attrition is produced by the unique typed cohort owner, often an
        # auxiliary step. Keep ordinary auxiliary reads, models and figures
        # outside this authority; neither prose nor an input alone grants it.
        # Its typed row identity is also a consumed concept: accounting does
        # not require treating the identity as an ordinary clinical variable.
        owners = cohort_accounting_owner_steps(plan, denoted) if denoted else ()
        return JudgedRequirement(
            item, "covered" if owners else "not_covered",
            "typed_plan_owner_present" if owners else QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"],
            owner_step_ids=owners, host_judged=bool(owners), reading_step_ids=owners,
        )
    if item.kind in {"measurement_audit", "sensitivity_analysis", "prediction_model", "phenotyping"} and item.gap is None:
        if item.kind == "measurement_audit":
            owners = _measurement_audit_owners(item.quote, plan=plan, denoted=denoted)
        elif item.kind == "sensitivity_analysis":
            owners = sensitivity_analysis_owner_steps(plan, denoted)
        elif item.kind == "prediction_model":
            owners = prediction_model_owner_steps(plan, denoted)
        else:
            owners = phenotyping_owner_steps(
                plan, denoted, sealed_owner_concepts=sealed_owner_concepts
            )
        return JudgedRequirement(
            item,
            "covered" if owners else "not_covered",
            "typed_plan_owner_present" if owners else QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"],
            owner_step_ids=owners,
            host_judged=True,
            reading_step_ids=owners,
        )
    actions = _METHOD_SETS.get(item.kind)
    if actions is not None:
        # One comparing (or subgroup) step reads every concept it names.
        owners = tuple(
            step.step_id
            for step in plan.steps
            if denoted
            and step.scientific_action_id in actions
            and all(columns & set(step.inputs) for columns in denoted)
        )
        if owners:
            return JudgedRequirement(
                item, "covered", "typed_plan_owner_present", owners
            )
        if item.kind == "subgroup":
            # "Describe the outcome by age group": the subgroup is the grouping
            # an analysis step reports the outcome in, level by level, and
            # every concept it names denotes that grouping ("age" and its
            # "age_group_x1" alike).
            owners = tuple(
                step.step_id
                for step in analysing
                if denoted
                and step.exposure_outcome_distribution_spec is not None
                and all(
                    step.exposure_outcome_distribution_spec.exposure in columns
                    for columns in denoted
                )
            )
            if owners:
                return JudgedRequirement(
                    item, "covered", "typed_plan_owner_present", owners
                )
        if family_template:
            element, detail = _TEMPLATE_GAPS[item.kind]
            return JudgedRequirement(
                item,
                "capability_gap",
                f"question_{item.kind}_step_unavailable_in_family_template",
                host_judged=True,
                gap=ProgressiveCapabilityGap(
                    requirement="design_element_unsupported",
                    element=element,
                    detail=detail,
                ),
                verification="verified",
                fact=(
                    f"no step of the plan uses {', '.join(sorted(actions))}, "
                    "and its family template drafts none"
                ),
                reading_step_ids=reading,
            )
    if item.gap is not None:
        return _declared_gap_verdict(item, check_gap=check_gap, reading=reading, plan=plan)
    if item.kind in {"analysis", "estimand"} and actions is None and all(
        any(columns & reads(step) for step in analysing) for columns in denoted
    ):
        # Reading its concepts is not doing the analysis the question names.
        return JudgedRequirement(
            item, "attested", ATTESTED_REASON, reading_step_ids=reading
        )
    return JudgedRequirement(
        item,
        "not_covered",
        QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"],
        reading_step_ids=reading, host_judged=item.kind in {"delivery", "claim_boundary_statement"},
    )


def _declared_gap_verdict(
    item: QuestionRequirement,
    *,
    check_gap: GapCheck,
    reading: tuple[str, ...],
    plan: AnalysisPlan | None = None,
) -> JudgedRequirement:
    assert item.gap is not None
    verification, fact = check_gap(item.gap)
    if (
        verification == "unverifiable"
        and plan is not None
        and item.gap.requirement == "estimand_unsupported"
        and item.gap.element == "outcome"
        and getattr(plan, "endpoint", None) is None
        and not any(
            step.scientific_action_id == "phenotyping.outcome_by_cluster"
            or any(req.outcome for req in step.model_requirements)
            for step in plan.steps
        )
    ):
        verification = "verified"
        fact = (
            "This plan binds no endpoint and includes no outcome-association step, "
            "confirming the declared outcome-estimand capability gap."
        )
    verified = verification == "verified"
    return JudgedRequirement(
        item,
        "capability_gap" if verified else "not_covered",
        "question_requirement_capability_gap_declared" if verified else QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"],
        host_judged=True, gap=item.gap, verification=verification, fact=fact, reading_step_ids=reading,
    )


def requirement_delivery_kinds(
    item: QuestionRequirement, *, ignore_gap_concept: bool = False,
) -> Sequence[DeliverableKind]:
    """Identify a delivery-only claim so the current plan can be checked."""
    if item.concepts or item.analysis_exposures:
        return ()
    if not ignore_gap_concept and item.gap is not None and item.gap.concept is not None:
        return ()
    if item.kind not in {"analysis", "delivery"} or item.clauses:
        return ()
    kinds = neutral_delivery_kinds(item.quote)
    # The Planner's kind is a claim. A mixed quote must stay with science.
    if item.deliverable_kinds and set(item.deliverable_kinds) != set(kinds):
        return ()
    return kinds


def _judge_effect_measure(
    item: QuestionRequirement,
    *,
    plan: AnalysisPlan,
    family_template: bool,
    check_gap: GapCheck,
    reading: tuple[str, ...],
) -> JudgedRequirement:
    """An effect measure is answered by a primary step that reports it.

    The host reads the measure from the primary's typed model contract
    (``primary_binary_effect_measure``), never from a claim.  On the family
    route the spec contract admits a gap only for a family whose primary
    cannot report the measure, so a gap there is the host's verdict.
    """

    owners = tuple(
        step.step_id
        for step in plan.steps
        if step.planned_analysis_role == "primary"
        and primary_binary_effect_measure(step) == item.effect_measure
    )
    if owners:
        return JudgedRequirement(
            item, "covered", "typed_plan_owner_present", owners,
            host_judged=True, reading_step_ids=owners,
        )
    if item.gap is not None:
        if family_template:
            measure = str(item.effect_measure).replace("_", " ")
            return JudgedRequirement(
                item,
                "capability_gap",
                "question_effect_measure_unavailable_in_family_template",
                host_judged=True,
                gap=ProgressiveCapabilityGap(
                    requirement="estimand_unsupported",
                    element="analysis",
                    detail=(
                        f"This plan's family template has no primary model that reports a {measure}."
                    ),
                ),
                verification="verified",
                fact=(
                    f"no primary step of the plan reports a {item.effect_measure}, and "
                    "its family template's primary cannot"
                ),
                reading_step_ids=reading,
            )
        return _declared_gap_verdict(item, check_gap=check_gap, reading=reading)
    return JudgedRequirement(
        item,
        "not_covered",
        QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"],
        host_judged=True,
        reading_step_ids=reading,
    )


@dataclass(frozen=True)
class EffectMeasureJudgment:
    """The host's judgment of a binary effect measure on the plan.

    Read from the question (``question_effect_measures``) and from the plan's
    typed primary estimators (``primary_binary_effect_measure``), never from a
    Planner's claim: a measure the question names that no primary reports, and
    a risk ratio the question does not name, stop approval.
    """

    measure: BinaryEffectMeasure
    #: The question's words; ``None`` for a measure the question does not name.
    quote: Optional[str]
    disposition: Literal["covered", "not_covered"]
    reason_code: str
    owner_step_ids: tuple[str, ...] = ()
    #: The question names both measures, and a primary reports one.
    both_named: bool = False

    def row(self) -> dict[str, Any]:
        """A row of the record's ``judged`` table, in a requirement row's shape."""

        return {
            "id": "measure",
            "kind": "estimand",
            "quote": self.quote or "",
            "concepts": [],
            "claimed_coverage": None,
            "disposition": self.disposition,
            "reason_code": self.reason_code,
            "owner_step_ids": list(self.owner_step_ids),
            "reading_step_ids": [],
            "host_judged": True,
            "verified_by_host": True,
            "gap": None,
            "gap_verification": None,
            "gap_fact": None,
            "note": None,
            "effect_measure": self.measure,
            "read_from_question": self.quote is not None,
        }

    def sentence(self) -> str:
        name = self.measure.replace("_", " ")
        if self.reason_code == EFFECT_MEASURE_UNREQUESTED_REASON:
            return (
                f"Primary step {', '.join(self.owner_step_ids)} reports a {name}, which the "
                "question does not ask for; a binary primary reports the odds ratio unless "
                "the question names the risk ratio."
            )
        return (
            f"The question asks for a {name} ({self.quote!r}), but no primary step reports one"
            + (
                "; a primary model reports one measure, so ask for one of the two."
                if self.both_named
                else "."
            )
        )


def judge_stated_effect_measures(
    stated: Sequence[StatedEffectMeasure],
    *,
    plan: AnalysisPlan,
    requirements: Sequence[QuestionRequirement],
) -> tuple[EffectMeasureJudgment, ...]:
    """Hold the plan's binary primary to the effect measure the question names.

    Only a plan whose primary reports a binary measure is judged: the outcome
    type is the study's.  A measure the question names is answered by a primary
    that reports it; a Planner requirement naming that measure is judged on its
    own (covered, a host-verified gap, or not covered), so it is not judged
    twice.  Otherwise it stops approval.  A risk ratio the question does not
    name stops approval too: the odds ratio is the default and the Planner does
    not switch the estimator on its own.
    """

    reported: dict[str, str] = {}
    for step in plan.steps:
        if step.planned_analysis_role != "primary":
            continue
        measure = primary_binary_effect_measure(step)
        if measure is not None:
            reported[step.step_id] = measure
    if not reported:
        return ()
    named = {item.measure: item for item in stated}
    stated_by_planner = {item.effect_measure for item in requirements if item.effect_measure}
    judged: list[EffectMeasureJudgment] = []
    for measure, item in named.items():
        owners = tuple(step_id for step_id, value in reported.items() if value == measure)
        if owners:
            judged.append(EffectMeasureJudgment(
                measure, item.quote, "covered", "typed_plan_owner_present", owners,
            ))
        elif measure not in stated_by_planner:
            judged.append(EffectMeasureJudgment(
                measure, item.quote, "not_covered", EFFECT_MEASURE_NOT_REPORTED_REASON,
                both_named=len(named) > 1,
            ))
    risk_ratio_owners = tuple(
        step_id for step_id, value in reported.items() if value == "risk_ratio"
    )
    if risk_ratio_owners and "risk_ratio" not in named:
        judged.append(EffectMeasureJudgment(
            "risk_ratio", None, "not_covered", EFFECT_MEASURE_UNREQUESTED_REASON,
            risk_ratio_owners,
        ))
    return tuple(judged)


@dataclass(frozen=True)
class UnstatedConcept:
    """A named concept a route that states no requirements leaves to review."""

    named: NamedQuestionConcept
    #: The steps that read it, as an analysis input or otherwise.
    reading_step_ids: tuple[str, ...]
    #: Whether a cohort criterion reads it.
    cohort_criterion: bool

    def row(self) -> dict[str, Any]:
        return {
            **self.named.model_dump(mode="json"),
            "reading_step_ids": list(self.reading_step_ids),
            "cohort_criterion": self.cohort_criterion,
        }


def outline_route_unstated(
    named: Iterable[NamedQuestionConcept],
    *,
    plan: AnalysisPlan,
    sealed: Collection[str] = (),
) -> tuple[UnstatedConcept, ...]:
    """On a route that states no requirements: every named concept but a sealed coordinate.

    What a step reads says nothing of what the question asks of it (a
    benchmark read as a predictor is read), so each one is a visible warning
    with the steps and cohort criteria that read it, until that route states
    requirements.
    """

    sealed_columns = {str(value) for value in sealed if str(value or "").strip()}
    cohort = getattr(plan, "cohort", None)
    criteria = {
        str(getattr(predicate, "concept_id", None) or "")
        for predicate in (
            *(getattr(cohort, "inclusion", None) or ()),
            *(getattr(cohort, "exclusion", None) or ()),
        )
    }
    return tuple(
        UnstatedConcept(
            named=item,
            reading_step_ids=tuple(
                step.step_id
                for step in plan.steps
                if set(item.concepts) & {str(value) for value in step.inputs}
            ),
            cohort_criterion=bool(set(item.concepts) & criteria),
        )
        for item in named
        if not set(item.concepts) & sealed_columns
    )


def question_requirement_coverage(
    judged: Iterable[JudgedRequirement],
    *,
    context: ResearchContext,
    plan: AnalysisPlan,
    measures: Sequence[EffectMeasureJudgment] = (),
) -> PlanRequirementCoverage:
    """The requirement-coverage rows: one per verifiable requirement and concept."""

    from .requirement_coverage import with_requirement_data_availability

    return with_requirement_data_availability(
        _coverage(
            judged, context_sha256=_sha256(context.model_dump(mode="json")), plan=plan,
            measures=measures,
        ),
        context,
    )


def _coverage(
    judged: Iterable[JudgedRequirement],
    *,
    context_sha256: str,
    plan: AnalysisPlan,
    measures: Sequence[EffectMeasureJudgment] = (),
) -> PlanRequirementCoverage:
    status: Mapping[str, RequirementCoverageStatus] = {
        "covered": "covered",
        "not_covered": "missing",
        "needs_clarification": "missing",
        "capability_gap": "unsupported",
    }
    records: list[PlanRequirementCoverageRecord] = []
    for entry in judged:
        if entry.disposition not in status:
            continue
        item = entry.requirement
        if entry.clauses:
            for index, clause in enumerate(entry.clauses, 1):
                disposition = clause["disposition"]
                if disposition not in status:
                    continue
                identity = f"{item.id}:clause:{index}"
                evidence = clause["evidence"]
                reason = clause.get("reason_code")
                if reason == HOST_DELIVERY_REASON and evidence:
                    records.extend(
                        PlanRequirementCoverageRecord(
                            requirement_id=f"question:{identity}:{kind}",
                            kind="question", question_kind=item.kind, concept_identity=kind,
                            source_ref="research_context.json.research_question",
                            status="covered", owner_step_ids=tuple(owners),
                            reason_code=reason, delivery_kind=kind,
                        )
                        for kind, owners in evidence["owner_step_ids_by_kind"].items()
                    )
                    continue
                records.append(PlanRequirementCoverageRecord(
                    requirement_id=f"question:{identity}",
                    kind="question", question_kind=item.kind,
                    concept_identity=identity,
                    source_ref="research_context.json.research_question",
                    status=status[disposition],
                    owner_step_ids=tuple(evidence.get("owner_step_ids", ())) if evidence else (),
                    statement_ref=str(evidence["source_ref"]) if evidence and not evidence.get("owner_step_ids") else None,
                    reason_code=reason or (
                        "question_method_clause_stated" if evidence else QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"]
                    ),
                ))
            continue
        delivery_owners = entry.delivery["owner_step_ids_by_kind"] if entry.delivery else {}
        for concept in delivery_owners or item.concepts or [item.id]:
            records.append(
                PlanRequirementCoverageRecord(
                    requirement_id=f"question:{item.id}:{concept}",
                    kind="question",
                    question_kind=(
                        item.kind if item.kind in KNOWN_REQUIREMENT_KINDS else "unknown"
                    ),
                    concept_identity=concept,
                    source_ref="research_context.json.research_question",
                    status=status[entry.disposition],
                    owner_step_ids=tuple(delivery_owners.get(concept, entry.owner_step_ids))
                    if entry.disposition == "covered"
                    else (),
                    reason_code=entry.reason_code,
                    **({"delivery_kind": concept} if delivery_owners else {}),
                )
            )
    for measure in measures:
        records.append(
            PlanRequirementCoverageRecord(
                requirement_id=f"question:effect_measure:{measure.measure}",
                kind="question",
                question_kind="estimand",
                concept_identity=measure.measure,
                source_ref="research_context.json.research_question",
                status=status[measure.disposition],
                owner_step_ids=measure.owner_step_ids if measure.disposition == "covered" else (),
                reason_code=measure.reason_code,
            )
        )
    return PlanRequirementCoverage(
        context_sha256=context_sha256,
        # The digest a review request's authority binds, as the record's.
        plan_sha256=analysis_plan_sha256(plan),
        records=tuple(records),
        complete=all(record.status == "covered" for record in records),
    )


def question_requirement_findings(
    judged: Sequence[JudgedRequirement],
    *,
    unstated: Sequence[UnstatedConcept] = (),
    measures: Sequence[EffectMeasureJudgment] = (),
) -> list[ValidationFinding]:
    """The approval stops, then the visible records: claims, definitions, unstated names."""

    findings: list[ValidationFinding] = []
    pending = [entry for entry in judged if entry.disposition == "needs_clarification"]
    if pending:
        findings.append(ValidationFinding(
            validator="question_requirements",
            severity="error",
            message=pending[0].fact or HOST_DELIVERY_CLARIFICATION_MESSAGE,
            detail={
                "reason": HOST_DELIVERY_CLARIFICATION, "human_review_required": True,
                "approval_allowed": False, "requirements": [entry.row() for entry in pending],
            },
        ))
    causes = {
        "not_covered": "no step of the plan answers",
        "capability_gap": "this plan cannot answer",
    }
    unrequested = [
        entry for entry in measures if entry.reason_code == EFFECT_MEASURE_UNREQUESTED_REASON
    ]
    for disposition, reason in QUESTION_REQUIREMENT_APPROVAL_STOPS.items():
        rows: list[JudgedRequirement | EffectMeasureJudgment] = [
            entry for entry in judged if entry.disposition == disposition
        ]
        rows += [
            entry for entry in measures
            if entry.disposition == disposition and entry not in unrequested
        ]
        if not rows:
            continue
        findings.append(
            ValidationFinding(
                validator="question_requirements",
                severity="error",
                message=(
                    "This plan cannot be approved: the research question asks for "
                    + ("an analysis " if len(rows) == 1 else "analyses ")
                    + f"that {causes[disposition]}. "
                    + " ".join(
                        entry.sentence()
                        if isinstance(entry, EffectMeasureJudgment)
                        else _stated(entry)
                        for entry in rows
                    )
                ),
                evidence_ids=["analysis_plan"],
                detail={
                    "reason": reason,
                    "human_review_required": True,
                    "approval_allowed": False,
                    "requirements": [row for entry in rows for row in _unanswered_rows(entry)],
                },
            )
        )
    if unrequested:
        # The plan answers with a measure the question did not ask for: the
        # same remedy as an unanswered requirement, a fresh plan.
        findings.append(
            ValidationFinding(
                validator="question_requirements",
                severity="error",
                message=(
                    "This plan cannot be approved: its primary model reports an effect "
                    "measure the research question does not ask for. "
                    + " ".join(entry.sentence() for entry in unrequested)
                ),
                evidence_ids=["analysis_plan"],
                detail={
                    "reason": QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"],
                    "reason_code": EFFECT_MEASURE_UNREQUESTED_REASON,
                    "human_review_required": True,
                    "approval_allowed": False,
                    "requirements": [entry.row() for entry in unrequested],
                },
            )
        )
    adopted = [
        entry for entry in judged if entry.disposition == "adopted_default_with_limitation"
    ]
    if adopted:
        findings.append(
            ValidationFinding(
                validator="question_requirements",
                severity="warning",
                message=(
                    "Default handling was adopted for the following question requirements "
                    "and recorded as study limitations: "
                    + "; ".join(
                        entry.limitation
                        or f"{entry.requirement.id} {entry.quoted_text!r}"
                        for entry in adopted
                    )
                ),
                evidence_ids=["analysis_plan"],
                detail={
                    "reason_code": DEFAULT_HANDLING_LIMITATION_REASON,
                    "verified_by_host": True,
                    "limitation_recorded": True,
                    "requirements": [entry.row() for entry in adopted],
                },
            )
        )
    attested = [entry for entry in judged if entry.disposition == "attested"]
    if attested:
        findings.append(
            ValidationFinding(
                validator="question_requirements",
                severity="warning",
                message=(
                    "The plan states that it answers what the question asks, which the "
                    "host cannot verify: "
                    + "; ".join(
                        f"{entry.requirement.id} {entry.quoted_text!r} "
                        + (
                            f"(read by {', '.join(entry.reading_step_ids)})"
                            if entry.reading_step_ids
                            else "(names no concept)"
                        )
                        for entry in attested
                    )
                    + "."
                ),
                evidence_ids=["analysis_plan"],
                detail={
                    "reason_code": ATTESTED_REASON,
                    "verified_by_host": False,
                    "requirements": [entry.row() for entry in attested],
                },
            )
        )
    defined = [entry for entry in judged if entry.disposition == "definition_only"]
    if defined:
        findings.append(
            ValidationFinding(
                validator="question_requirements",
                severity="warning",
                message=(
                    "The plan states that the question names these only to define "
                    "another element, which the host cannot verify: "
                    + "; ".join(
                        f"{entry.requirement.id} {entry.quoted_text!r} "
                        f"({', '.join(entry.requirement.concepts)}): "
                        f"{entry.requirement.note}"
                        for entry in defined
                    )
                ),
                evidence_ids=["analysis_plan"],
                detail={
                    "reason_code": DEFINITION_REASON,
                    "verified_by_host": False,
                    "requirements": [entry.row() for entry in defined],
                },
            )
        )
    if unstated:
        findings.append(
            ValidationFinding(
                validator="question_requirements",
                severity="warning",
                message=(
                    "This plan states no requirements of the question; check what the "
                    "question asks of each concept it names: "
                    + "; ".join(
                        f"{item.named.evidence!r} ({', '.join(item.named.concepts)}), "
                        + (
                            f"read by {', '.join(item.reading_step_ids)}"
                            if item.reading_step_ids
                            else "read by no step"
                        )
                        + (" and a cohort criterion" if item.cohort_criterion else "")
                        for item in unstated
                    )
                    + "."
                ),
                evidence_ids=["analysis_plan"],
                detail={
                    "reason_code": UNSTATED_REASON,
                    "verified_by_host": False,
                    "named_concepts": [item.row() for item in unstated],
                },
            )
        )
    return findings


def _defines_the_population(
    plan: AnalysisPlan,
    denoted: Sequence[frozenset[str]],
    relatives: Callable[[str], frozenset[str]],
) -> bool:
    """Whether the plan's population leaves room for the definition's words.

    Only a plan that claims every input row as its population can drop a
    population word silently (leg 3, S1713: "septic patients" over an
    all-row cohort).  There, a predicate on one of the concepts, applied or
    kept as documentation of what the source already applied, states it, and
    a criterion the plan cannot apply is on the card as not applied.  A plan
    that selects rows by predicates is judged as before.
    """

    cohort = getattr(plan, "cohort", None)
    if cohort is None or getattr(cohort, "selection_mode", None) != "all_input_rows":
        return True
    if getattr(cohort, "unapplied_population_criteria", ()):
        return True
    named = [
        relatives(str(predicate.concept_id)) | {str(predicate.concept_id)}
        for predicate in (*cohort.inclusion, *cohort.exclusion)
    ]
    return any(columns & selected for columns in denoted for selected in named)


def _stated(entry: JudgedRequirement) -> str:
    item = entry.requirement
    if item.extraction_issue:
        return f"{item.id} {entry.quoted_text!r}: {_CLAUSE_EXTRACTION_LIMITATION}"
    if entry.clauses:
        return " ".join(
            f"{item.id} {clause['quote']!r}: no recorded statement or host default answers this clause."
            for clause in entry.clauses if clause["disposition"] == "not_covered"
        )
    if entry.exposure_choice:
        choice = entry.exposure_choice
        return (f"{item.id} {entry.quoted_text!r}: {choice['question']} "
                f"Primary: {choice['primary_exposure']}; additional: "
                + ", ".join(choice["additional_exposures"]) + ".")
    if entry.reason_code == UNKNOWN_KIND_REASON:
        why_unknown = entry.fact or f"requirement kind {item.kind!r} is not recognized"
        return f"{item.id} {entry.quoted_text!r} ({item.kind}): {why_unknown.rstrip(' .。')}."
    why = (
        (entry.fact or "the host did not verify the declared capability gap")
        if entry.gap is not None and entry.verification != "verified"
        else entry.gap.detail
        if entry.gap is not None and entry.gap.detail
        else f"no primary step reports a {item.effect_measure.replace('_', ' ')}"
        if item.effect_measure is not None
        else (
            f"no analysis step reads {', '.join(item.concepts)} and no population "
            "condition selects on it, so the plan would study another population than "
            "the question names; state it as a population condition"
            if item.kind == "definition"
            else f"no step that compares models on the same rows reads {', '.join(item.concepts)}"
            if item.kind == "benchmark"
            else (
                f"no subgroup step reads {', '.join(item.concepts)}"
                if item.kind == "subgroup"
                else f"no typed measurement-audit owner covers {', '.join(item.concepts) or 'this audit'}"
                if item.kind == "measurement_audit"
                else f"no typed sensitivity-analysis owner covers {', '.join(item.concepts) or 'this variant'}"
                if item.kind == "sensitivity_analysis"
                else f"no typed prediction-model primary owns {', '.join(item.concepts) or 'this model'}"
                if item.kind == "prediction_model"
                else f"no typed phenotyping primary owns {', '.join(item.concepts) or 'this clustering'}"
                if item.kind == "phenotyping"
                else f"no analysis step reads {', '.join(item.concepts)}"
            )
        )
    )
    # A gap's detail is a sentence of its own: the line ends with one full stop.
    return f"{item.id} {entry.quoted_text!r} ({item.kind}): {why.rstrip(' .。')}."


def _unanswered_rows(entry: JudgedRequirement | EffectMeasureJudgment) -> list[dict[str, Any]]:
    row = entry.row()
    if isinstance(entry, JudgedRequirement) and entry.clauses:
        if "quote_span" in row:
            row["parent_quote_span"] = row.pop("quote_span")
        return [
            {**row, "quote": clause["quote"], "parent_quote": entry.quoted_text,
             **({"reason_code": clause["reason_code"], "design_gap": clause["design_gap"]}
                if clause.get("design_gap") else {})}
            for clause in entry.clauses if clause["disposition"] == "not_covered"
        ]
    return [row]


def analysis_plan_sha256(plan: AnalysisPlan) -> str:
    """The plan's digest as a review request's authority binds it (``PlanReviewAuthority``)."""

    return canonical_sha256(plan.model_dump(mode="json"))


def question_requirements_record(
    *,
    route: Literal["family_template", "outline"],
    plan: AnalysisPlan,
    requirements: Sequence[QuestionRequirement],
    named: Sequence[NamedQuestionConcept],
    judged: Sequence[JudgedRequirement],
    unstated: Sequence[UnstatedConcept],
    coverage: PlanRequirementCoverage,
    denoted: Mapping[str, Collection[str]],
    sealed: Sequence[str],
    stated_measures: Sequence[StatedEffectMeasure] = (),
    measures: Sequence[EffectMeasureJudgment] = (),
    sealed_owner_concepts: Mapping[str, Collection[str]] | None = None,
    host_facts: Sequence[Mapping[str, Any]] = (),
    question: str | None = None,
    decisions: Sequence[ExposureArrangementDecision] = (),
) -> dict[str, Any]:
    """The run's record of what the question asked and how the compiled plan answers it.

    It carries everything the judgment read of the study (the columns each
    concept denotes, the sealed coordinates, the concepts a sealed owner
    analyses, how each declared gap was checked, the study's digest), so
    another plan is judged from it alone.
    """

    owner_concepts = {
        str(method): sorted({str(concept) for concept in concepts})
        for method, concepts in sorted((sealed_owner_concepts or {}).items())
    }
    return {
        "schema_version": QUESTION_REQUIREMENTS_SCHEMA_VERSION,
        "route": route,
        "compiled_plan_sha256": analysis_plan_sha256(plan),
        "question": question or plan.research_question,
        "stated": [item.model_dump(mode="json") for item in requirements],
        "named_concepts": [item.model_dump(mode="json") for item in named],
        "denoted_columns": {
            str(concept): sorted(str(column) for column in columns)
            for concept, columns in sorted(denoted.items())
        },
        "sealed": [str(value) for value in sealed],
        # Only a run with a sealed owner carries it, so every other record
        # keeps its bytes; a record without it credits no sealed owner.
        **({"sealed_owner_concepts": owner_concepts} if owner_concepts else {}),
        **({"host_facts": [dict(fact) for fact in host_facts]} if host_facts else {}),
        # Only a run whose researcher answered an exposure choice carries it (B29).
        **(
            {"exposure_decisions": [row.model_dump(mode="json") for row in decisions]}
            if decisions else {}
        ),
        # Always present on a record this owner writes, so a plan under review
        # is judged on it; a record written before it was read lacks it.
        "question_effect_measures": [item.row() for item in stated_measures],
        "judged": [
            *(entry.row() for entry in judged),
            *(entry.row() for entry in measures),
        ],
        "unstated": [item.row() for item in unstated],
        "coverage": coverage.model_dump(mode="json"),
    }


@dataclass(frozen=True)
class RecordedJudgment:
    """A planning record's requirements judged on one plan, and the record of it."""

    judged: tuple[JudgedRequirement, ...]
    unstated: tuple[UnstatedConcept, ...]
    record: dict[str, Any]
    measures: tuple[EffectMeasureJudgment, ...] = ()

    def omissions(self, accepted_outcomes: Collection[str]) -> list[dict[str, Any]]:
        return [
            {"id": entry.requirement.id, "quote": clause["quote"], "disposition": entry.disposition,
             **({"design_gap": clause["design_gap"]} if clause.get("design_gap") else {})}
            for entry in self.judged
            if entry.disposition in {"not_covered", "capability_gap", "adopted_default_with_limitation"}
            and not _confirmed_outcome_gap(entry, accepted_outcomes)
            for clause in (
                tuple(clause for clause in entry.clauses if clause["disposition"] == "not_covered")
                or ({"quote": entry.quoted_text},)
            )
        ]

    def findings(self) -> list[ValidationFinding]:
        return question_requirement_findings(
            self.judged, unstated=self.unstated, measures=self.measures
        )


def recorded_requirement_omissions(
    run_dir: Path, plan: AnalysisPlan, *, accepted_outcomes: Collection[str] = (),
) -> list[dict[str, Any]]:
    """Answer scope to bind into the scientific review before approval."""
    judgment = read_recorded_requirement_judgment(run_dir, plan)
    return judgment.omissions(accepted_outcomes) if judgment is not None else []


def read_recorded_requirement_judgment(run_dir: Path, plan: AnalysisPlan) -> RecordedJudgment | None:
    """Rejudge the saved requirements against the exact candidate plan."""
    source = run_dir / QUESTION_REQUIREMENTS_FILENAME
    if not source.is_file():
        return None
    try:
        return judge_recorded_requirements(
            json.loads(source.read_text(encoding="utf-8")), plan=plan,
        )
    except (OSError, ValueError):
        # The question approval gate refuses an unreadable planning record.
        return None


def _confirmed_outcome_gap(entry: JudgedRequirement, accepted: Collection[str]) -> bool:
    """Only the matching outcome gap is superseded by the host's confirmed scope row."""
    return (
        entry.disposition in QUESTION_REQUIREMENT_APPROVAL_STOPS
        and entry.gap is not None
        and entry.gap.element == "outcome"
        and entry.gap.concept in accepted
        and all(concept in accepted for concept in entry.requirement.concepts)
    )


def _gap_key(gap: ProgressiveCapabilityGap) -> str:
    return json.dumps(gap.model_dump(mode="json"), sort_keys=True)


def recorded_exposure_decisions(
    record: Mapping[str, Any],
) -> tuple[ExposureArrangementDecision, ...]:
    """The exposure-arrangement answers a planning record carries; raises ValueError if malformed."""

    entries = record.get("exposure_decisions", [])
    if not isinstance(entries, list):
        raise ValueError("its exposure decisions are not a list")
    try:
        return tuple(ExposureArrangementDecision.model_validate(entry) for entry in entries)
    except ValidationError as exc:
        raise ValueError("an exposure decision is not a researcher decision") from exc


def judge_recorded_requirements(
    record: Mapping[str, Any],
    *,
    plan: AnalysisPlan,
    question: str | None = None,
    adopt_default_limitation: bool = False,
) -> RecordedJudgment:
    """Judge a planning record's requirements on another plan, from the record alone.

    The same rules judge it, reading nothing of the study but what the record
    carries, so the judgment cannot drift with later changes to the study.  A
    scientific gap keeps the host's recorded verdict. The judgment also reads
    the current plan's own delivery owners and the export contract, including
    for older records that declared delivery infeasible.
    A record that cannot be read is refused with
    :data:`UNREADABLE_REASON`.
    """

    try:
        if not isinstance(record, Mapping):
            raise ValueError("it is not an object")
        if record.get("schema_version") != QUESTION_REQUIREMENTS_SCHEMA_VERSION:
            raise ValueError("it is not a record of this owner's schema")
        route = record["route"]
        if route not in ("family_template", "outline"):
            raise ValueError(f"route {route!r} is not a planning route")
        requirements = tuple(
            QuestionRequirement.model_validate(item) for item in record["stated"]
        )
        named = tuple(
            NamedQuestionConcept.model_validate(item)
            for item in record["named_concepts"]
        )
        denoted = {
            str(concept): frozenset({str(concept), *(str(c) for c in columns)})
            for concept, columns in dict(record["denoted_columns"]).items()
        }
        sealed = tuple(str(value) for value in record["sealed"])
        host_facts = record.get("host_facts", [])
        if not isinstance(host_facts, list) or not all(isinstance(fact, Mapping) for fact in host_facts):
            raise ValueError("its host facts are not a list of recorded statements")
        owner_concepts = record.get("sealed_owner_concepts", {})
        if not isinstance(owner_concepts, Mapping) or not all(
            isinstance(concepts, list) for concepts in owner_concepts.values()
        ):
            raise ValueError("its sealed owners' concepts are not lists by method")
        sealed_owner_concepts = {
            str(method): frozenset(str(concept) for concept in concepts)
            for method, concepts in owner_concepts.items()
        }
        decisions = recorded_exposure_decisions(record)
        verdicts = {
            str(row["id"]): (row["gap_verification"], row["gap_fact"])
            for row in record["judged"]
        }
        quote_spans = {
            row["id"]: QuestionQuoteSpan(text=row["quote"], **row["quote_span"])
            for row in record["judged"] if "quote_span" in row
        }
        read_measures = record.get("question_effect_measures")
        stated_measures = (
            None
            if read_measures is None
            else tuple(
                StatedEffectMeasure(
                    _effect_measure_name(item["measure"]), str(item["quote"])
                )
                for item in read_measures
            )
        )
        context_sha256 = str(record["coverage"]["context_sha256"])
        if not re.fullmatch(r"[0-9a-f]{64}", context_sha256):
            raise ValueError("its study digest is not a digest")
        record_sha256 = canonical_sha256(dict(record))
        missing = sorted(
            {concept for item in requirements for concept in item.concepts}
            - set(denoted)
        )
        if missing:
            raise ValueError(f"it does not say which columns {missing} denote")
        recorded_question = record.get("question")
        if recorded_question is not None and not isinstance(recorded_question, str):
            raise ValueError("its research question is not text")
        checks: dict[str, tuple[GapVerification, str]] = {}
        for item in requirements:
            if item.gap is None or item.kind in DEFAULT_SECTION_BY_KIND:
                continue
            verification, fact = verdicts.get(item.id, (None, None))
            if verification not in get_args(GapVerification):
                raise ValueError(f"it does not say how {item.id}'s gap was checked")
            checks[_gap_key(item.gap)] = (verification, str(fact or ""))
    except (KeyError, TypeError, ValueError) as exc:
        raise QuestionRequirementsError(
            UNREADABLE_REASON, f"the planning record cannot be read: {exc}"
        ) from exc
    raw_compiled_sha = record.get("compiled_plan_sha256")
    compiled_plan_sha256 = (
        raw_compiled_sha
        if isinstance(raw_compiled_sha, str) and re.fullmatch(r"[0-9a-f]{64}", raw_compiled_sha)
        else None
    )
    # Only reading the record is refused as unreadable: a defect in judging
    # is not the record's, and a fresh plan would meet it again.
    judged = judge_question_requirements(
        requirements,
        plan=plan,
        family_template=route == "family_template",
        relatives=lambda column: denoted[column],
        check_gap=lambda gap: checks[_gap_key(gap)],
        sealed_owner_concepts=sealed_owner_concepts,
        host_facts=host_facts, sealed=sealed,
        question=recorded_question or question,
        decisions=decisions,
        adopt_default_limitation=adopt_default_limitation,
        compiled_plan_sha256=compiled_plan_sha256,
        named=named,
        recorded_quote_spans=quote_spans,
    )
    # Preserve the quote representation of legacy rows during replay.
    judged = tuple(
        replace(entry, quote_span=quote_spans.get(entry.requirement.id)) for entry in judged
    )
    unstated = (
        ()
        if route == "family_template"
        else outline_route_unstated(named, plan=plan, sealed=sealed)
    )
    # A record written before the question's measures were read judges none.
    measures = (
        ()
        if stated_measures is None
        else judge_stated_effect_measures(
            stated_measures, plan=plan, requirements=requirements
        )
    )
    coverage = _coverage(judged, context_sha256=context_sha256, plan=plan, measures=measures)
    return RecordedJudgment(
        judged=judged,
        unstated=unstated,
        measures=measures,
        record={
            "schema_version": QUESTION_REQUIREMENTS_REVIEW_SCHEMA_VERSION,
            "plan_sha256": analysis_plan_sha256(plan),
            "planning_record_sha256": record_sha256,
            "route": route,
            "question": recorded_question or question or plan.research_question,
            "judged": [
                *(entry.row() for entry in judged),
                *(entry.row() for entry in measures),
            ],
            "unstated": [item.row() for item in unstated],
            "coverage": coverage.model_dump(mode="json"),
        },
    )


def question_requirements_on_plan_under_review(
    findings: Iterable[ValidationFinding],
    *,
    plan: AnalysisPlan,
    run_dir: Path,
    question: str | None = None,
    adopt_default_limitation: bool = False,
    outcomes: Sequence[RequestedOutcomeRequirement] = (),
    context_sha256: str | None = None,
) -> list[ValidationFinding]:
    """The plan phase's findings, with this owner's judged again on the plan offered for review.

    Without a planning record nothing was judged and the findings stand.  With
    one, its requirements are judged on ``plan`` and that judgment, in either
    direction, replaces the findings this owner made on the compiled plan; it
    is written beside the planning record, bound to the plan's digest
    (:data:`QUESTION_REQUIREMENTS_REVIEW_FILENAME`).  The same record and plan
    give the same bytes, so deriving the requests again writes nothing new.  A
    planning record that cannot be read refuses approval
    (:data:`UNREADABLE_REASON`).
    """

    given = list(findings)
    kept = [
        finding
        for finding in given
        if getattr(finding, "validator", None) != "question_requirements"
    ]
    source = Path(run_dir) / QUESTION_REQUIREMENTS_FILENAME
    if not source.is_file():
        # The plan phase records whatever it judges; a judgment whose record
        # is gone cannot be made on this plan.
        if len(kept) < len(given):
            return [*kept, _unreadable_finding("the planning record is missing")]
        if not outcomes:
            return given
        review = {
            "schema_version": QUESTION_REQUIREMENTS_REVIEW_SCHEMA_VERSION,
            "plan_sha256": analysis_plan_sha256(plan),
            "route": "outline",
            "question": question or plan.research_question,
            "judged": [],
            "unstated": [],
            "coverage": _coverage((), context_sha256=context_sha256, plan=plan).model_dump(mode="json"),
        }
    else:
        try:
            record = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return [*kept, _unreadable_finding(f"the planning record cannot be read: {exc}")]
        try:
            judgment = judge_recorded_requirements(
                record,
                plan=plan,
                question=question,
                adopt_default_limitation=adopt_default_limitation,
            )
        except QuestionRequirementsError as exc:
            return [*kept, _unreadable_finding(str(exc))]
        review = judgment.record
        accepted = {outcome.concept for outcome in outcomes if outcome.omission_accepted}
        remaining = tuple(
            entry for entry in judgment.judged
            if not _confirmed_outcome_gap(entry, accepted)
        )
        if remaining == judgment.judged:
            kept.extend(judgment.findings())
        else:
            suppressed = {entry.requirement.id for entry in judgment.judged if entry not in remaining}
            review["judged"] = [row for row in review["judged"] if row["id"] not in suppressed]
            kept.extend(question_requirement_findings(
                remaining, unstated=judgment.unstated, measures=judgment.measures,
            ))
    kept.extend(_project_outcome_requirements(review, outcomes))
    _write_record(run_dir, QUESTION_REQUIREMENTS_REVIEW_FILENAME, review)
    return kept


def _project_outcome_requirements(
    review: dict[str, Any], outcomes: Sequence[RequestedOutcomeRequirement],
) -> list[ValidationFinding]:
    """Add the host's endpoint rows to the plan-review card and approval stops."""
    if not outcomes:
        return []
    rows = [outcome.question_row(index) for index, outcome in enumerate(outcomes, 1)]
    review["judged"].extend(rows)
    coverage = review["coverage"]
    coverage["records"].extend(
        PlanRequirementCoverageRecord(
            requirement_id=f"outcome:{outcome.concept}",
            kind="outcome",
            concept_identity=outcome.concept,
            source_ref="research_context.json.cohort.requested_outcome_columns",
            status="covered" if outcome.owner_step_ids else "unsupported",
            owner_step_ids=outcome.owner_step_ids,
            reason_code=row["reason_code"],
        ).model_dump(mode="json")
        for outcome, row in zip(outcomes, rows)
    )
    pending = [row for row in rows if not row["owner_step_ids"] and not row.get("omission_accepted")]
    coverage["complete"] = coverage["complete"] and all(outcome.owner_step_ids for outcome in outcomes)
    if not pending:
        return []
    return [ValidationFinding(
        validator="question_requirements",
        severity="error",
        message="The reviewed plan has no executable analysis owner for these requested outcomes: "
                + ", ".join(row["quote"] for row in pending) + ".",
        evidence_ids=["analysis_plan"],
        detail={
            "reason": QUESTION_REQUIREMENT_APPROVAL_STOPS["capability_gap"],
            "human_review_required": True,
            "approval_allowed": False,
            "requirements": pending,
        },
    )]


def _unreadable_finding(cause: str) -> ValidationFinding:
    return ValidationFinding(
        validator="question_requirements",
        severity="error",
        message=(
            "This plan cannot be approved: the run's record of what the research "
            "question asks cannot be read, so the plan offered for review is not "
            "judged against it. Generate the plan again."
        ),
        evidence_ids=["analysis_plan"],
        detail={
            "reason": UNREADABLE_REASON,
            "human_review_required": True,
            "approval_allowed": False,
            "cause": _words(cause)[:300],
        },
    )


def write_question_requirements(run_dir: Path, record: Mapping[str, Any]) -> Path:
    """Write the planning record beside the plan.  It is a run fact, not evidence."""

    return _write_record(run_dir, QUESTION_REQUIREMENTS_FILENAME, record)


def _write_record(run_dir: Path, filename: str, record: Mapping[str, Any]) -> Path:
    target = Path(run_dir) / filename
    target.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def question_requirements_schema(
    concepts: Sequence[str], *, effect_measures: Sequence[str] = ()
) -> dict[str, Any]:
    """The strict transport shape of the requirement list over the offered concepts.

    ``effect_measures`` are offered to an estimand only where a binary primary
    reports one; elsewhere the field is not offered at all.
    """

    names = list(dict.fromkeys(str(value) for value in concepts if str(value))) or [
        "__no_concept__"
    ]
    concept = {"type": "string", "enum": names}
    # The capability-gap shape: its concept is checked by the host, not enumerated.
    gap = {
        "type": "object",
        "additionalProperties": False,
        "required": ["requirement", "concept", "element", "detail"],
        "properties": {
            "requirement": {
                "type": "string",
                "enum": list(get_args(CapabilityGapRequirement)),
            },
            "concept": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "element": {"type": "string", "enum": list(get_args(CapabilityGapElement))},
            "detail": {"type": "string"},
        },
    }
    return {
        "type": "array",
        "items": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "id", "kind", "quote", "concepts", "coverage", "gap", "note",
                "deliverable_kinds", "clauses", "analysis_exposures", "aim_role",
                *(["effect_measure"] if effect_measures else []),
            ],
            "properties": {
                "id": {
                    "type": "string",
                    "enum": [
                        f"r{index}" for index in range(1, MAX_QUESTION_REQUIREMENTS + 1)
                    ],
                },
                "kind": {
                    "type": "string",
                    "enum": list(get_args(RequirementKind)),
                },
                "quote": {
                    "type": "string",
                    "description": "A unique contiguous question span or its offered @q anchor.",
                },
                "aim_role": {"anyOf": [
                    {"type": "string", "enum": list(get_args(RequirementAimRole))}, {"type": "null"},
                ]},
                "concepts": {
                    "type": "array", "items": concept, "maxItems": MAX_REQUIREMENT_CONCEPTS,
                    "description": _DEFINITION_CONCEPTS_RULE,
                },
                "deliverable_kinds": {
                    "type": "array", "items": {"type": "string", "enum": list(get_args(DeliverableKind))},
                },
                "clauses": {
                    "type": "array", "items": {"type": "string"},
                    "description": "For kind=analysis only: clauses tile the complete quote in order, with only whitespace or CJK/ASCII punctuation between or after them; otherwise [].",
                },
                "analysis_exposures": {"type": "array", "items": concept, "maxItems": MAX_REQUIREMENT_CONCEPTS},
                "coverage": {
                    "type": "string",
                    "enum": list(get_args(CoverageClaim)),
                },
                "gap": {"anyOf": [gap, {"type": "null"}]},
                "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                **(
                    {
                        "effect_measure": {
                            "anyOf": [
                                {"type": "string", "enum": list(effect_measures)},
                                {"type": "null"},
                            ]
                        }
                    }
                    if effect_measures
                    else {}
                ),
            },
        },
    }


def question_requirements_shape(
    concepts: Sequence[str], *, effect_measures: Sequence[str] = ()
) -> str:
    """The same shape in words, for a route without a schema."""

    measure = (
        ', "effect_measure": null or one of '
        + json.dumps(list(effect_measures))
        + " (an estimand that asks for one)"
        if effect_measures
        else ""
    )
    kind_union = "|".join(f'"{value}"' for value in get_args(RequirementKind))
    return (
        '- "question_requirements": array of 0-6 objects, each exactly {"id": "r1".."r6", '
        f'"kind": {kind_union}, "quote": "<the '
        f'question\'s own words, 2-240 characters, or an offered @q anchor>", "concepts": [0-{MAX_REQUIREMENT_CONCEPTS} distinct names from '
        + json.dumps(list(concepts), ensure_ascii=False)
        + '], "deliverable_kinds": [0-5 distinct kinds from '
        + json.dumps(list(get_args(DeliverableKind)))
        + '], "clauses": [distinct quoted parts of this requirement, or []], '
        '"analysis_exposures": [distinct exposure names from concepts, or []], '
        '"aim_role": "primary"|"secondary"|null, '
        '"coverage": "plan"|"capability_gap"|"definition_only"|"needs_choice", "gap": null or '
        '{"requirement": <one of '
        + ", ".join(get_args(CapabilityGapRequirement))
        + '>, "concept": "<the threshold variable or stated adjustment>" or null, "element": <one '
        "of "
        + ", ".join(get_args(CapabilityGapElement))
        + '>, "detail": "<why this plan cannot, 8-300 characters>"}, "note": null or "<at '
        'most 300 characters>"'
        + measure
        + '}. "gap" is set exactly when coverage is capability_gap, and '
        "its concept only for levels_from_thresholds_unavailable or a stated adjustment's "
        "design_element_unsupported; kind definition goes with "
        "coverage definition_only and a note saying which element it defines; a benchmark "
        "or subgroup answered by the plan names its concept; default-section generic kinds "
        "(design_rationale, data_description, reproducibility, data_handling_statement, "
        "data_source_statement) use concepts=[] and coverage=plan. "
        "A standalone instruction to reserve evidence-unsupported conclusions uses "
        "kind claim_boundary_statement with concepts=[] and coverage=plan. "
        "Only kind=analysis may carry non-empty clauses; otherwise clauses=[]. "
        "Clauses tile the complete quote in order, with only whitespace or CJK/ASCII punctuation between or after them. "
        + _DEFINITION_CONCEPTS_RULE
    )


def _sha256(payload: Any) -> str:
    raw = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


__all__ = [
    "ANALYSIS_ROLES",
    "ATTESTED_REASON",
    "BENCHMARK_ACTIONS",
    "DEFAULT_HANDLING_CONFIRMATION_KEY",
    "DEFAULT_HANDLING_LIMITATION_REASON",
    "DEFAULT_HANDLING_OPTION_ID",
    "DEFAULT_SECTION_BY_KIND",
    "DEFAULT_SECTION_REASON",
    "DEFAULT_SECTION_REQUIREMENT_KINDS",
    "DEFINITION_REASON",
    "KNOWN_REQUIREMENT_KINDS",
    "MALFORMED_REASON",
    "MAX_NAMED_QUESTION_CONCEPTS",
    "MAX_QUESTION_REQUIREMENTS",
    "QUESTION_REQUIREMENTS_FILENAME",
    "QUESTION_REQUIREMENTS_GUIDE",
    "QUESTION_REQUIREMENTS_REVIEW_FILENAME",
    "QUESTION_REQUIREMENTS_REVIEW_SCHEMA_VERSION",
    "QUESTION_REQUIREMENTS_SCHEMA_VERSION",
    "QUESTION_REQUIREMENT_APPROVAL_STOPS",
    "QUESTION_REQUIREMENT_CAPABILITY_GAP_DECISION",
    "QUESTION_REQUIREMENT_NOT_COVERED_DECISION",
    "QUESTION_REQUIREMENT_STOP_CODES",
    "EFFECT_MEASURE_NOT_REPORTED_REASON",
    "EXPOSURE_DECISIONS_KEY",
    "EXPOSURE_DECISION_REASON",
    "ExposureArrangementDecision",
    "EFFECT_MEASURE_UNREQUESTED_REASON",
    "SUBGROUP_ACTIONS",
    "UNACCOUNTED_REASON",
    "UNKNOWN_KIND_REASON",
    "UNREADABLE_REASON",
    "UNSTATED_REASON",
    "GapCheck",
    "GapVerification",
    "JudgedRequirement",
    "NamedQuestionConcept",
    "QuestionRequirement",
    "QuestionRequirementsError",
    "EffectMeasureJudgment",
    "RecordedJudgment",
    "RequirementProblem",
    "StatedEffectMeasure",
    "UnstatedConcept",
    "analysis_plan_sha256",
    "bind_named_question_concepts",
    "concept_relatives",
    "default_handling_limitation_adopted",
    "exposure_arrangement_decisions",
    "judge_question_requirements",
    "judge_recorded_requirements",
    "judge_stated_effect_measures",
    "named_question_concepts",
    "outline_route_unstated",
    "question_requirement_can_adopt_default",
    "question_requirement_coverage",
    "question_requirement_findings",
    "question_requirement_host_facts",
    "source_icu_population_database",
    "question_analysis_exposures",
    "requirement_clauses",
    "question_effect_measures",
    "question_requirement_problems",
    "question_requirements_on_plan_under_review",
    "question_requirements_record",
    "question_requirements_schema",
    "question_requirements_shape",
    "quote_names_competing_exposures",
    "recorded_exposure_decisions",
    "requirement_delivery_kinds",
    "unaccounted_named_concepts",
    "write_question_requirements",
]
