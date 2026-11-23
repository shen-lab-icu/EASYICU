"""Typed integrity vs editorial classification for manuscript audit findings.

This module is the single owner of finding classes for draft-delivery gating.
Modules that emit or repair finding codes may import this module, never the
reverse. Unknown or newly introduced codes default conservatively to
``integrity`` (blocking).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import re
from types import MappingProxyType
from typing import Any, Literal

from ..authority.evidence_store import _NUMERIC_IN_PROSE_RE
from ..schema import CritiqueReport, ValidationFinding
from .manuscript_surface import RESEARCHER_COMPLETION_PLACEHOLDER_RE
from .writer_stop import WRITER_FAILURE_CODES, WRITER_REWRITE_ACTION
from ..authority.manuscript_claim_policy import _looks_qualitative_scientific_assertion
from easyicu.databases.profiles import get_database_profile

from ..contracts.manuscript_sentence_context import SENTENCE_CITATIONS_RE
from ..contracts.model_tokens import (
    ASSOCIATION_GLM_BINOMIAL_ESTIMATOR,
    ASSOCIATION_LOGIT_ESTIMATOR,
    ASSOCIATION_OLS_ESTIMATOR,
    ASSOCIATION_RR_ESTIMATOR,
    SURVIVAL_COX_ESTIMATOR,
    canonical_association_method,
    canonical_survival_estimator,
)
from ..planning.analysis_types import canonical_analysis_family
from ..planning.sensitivity_authority import EXECUTABLE_METHODS_BY_STRATEGY

from .manuscript_state import CoordinateComparison, CoordinateValue, RegisteredRecord

FindingClass = Literal["integrity", "editorial"]

REQUIRED_SECTION_INCOMPLETE = "MANUSCRIPT_REQUIRED_SECTION_INCOMPLETE"
UNSUPPORTED_NONNUMERIC_PROSE_REMOVED = "MANUSCRIPT_UNSUPPORTED_NONNUMERIC_PROSE_REMOVED"
REGISTERED_LABEL_REPLACED = "MANUSCRIPT_REGISTERED_LABEL_REPLACED"
CRITIC_REVIEW_UNAVAILABLE = "MANUSCRIPT_CRITIC_REVIEW_UNAVAILABLE"
CRITIC_RESULT_CONCERN = "Some result-like sentences were filtered or remain unsupported."
UNSUPPORTED_RESULT_CLAIM = "MANUSCRIPT_UNSUPPORTED_RESULT_CLAIM"
UNVERIFIED_EVIDENCE = "MANUSCRIPT_UNVERIFIED_EVIDENCE"
CRITIQUE_UNCLASSIFIED = "MANUSCRIPT_CRITIQUE_UNCLASSIFIED"
CAUSAL_ASSOCIATIONAL_CLAIM = "MANUSCRIPT_CAUSAL_ASSOCIATIONAL_CLAIM"
NUMERIC_PROVENANCE_FAILED = "MANUSCRIPT_UNBINDABLE_NUMERIC_SENTENCE"
FINDING_INTEGRITY_BREACH = "MANUSCRIPT_FINDING_INTEGRITY_BREACH"
UNREGISTERED_READER_CODE = "MANUSCRIPT_UNREGISTERED_READER_CODE"
WRITER_FALLBACK_LITERATURE_PENDING = "writer_fallback_literature_pending"
METHOD_SENTENCE_REWRITTEN = "method_sentence_rewritten_from_record"
METHOD_SENTENCE_REMOVED = "method_sentence_removed_unsupported"
METHOD_RECORD_CONTRADICTION = "MANUSCRIPT_METHOD_RECORD_CONTRADICTION"
SOURCE_RECORD_CONTRADICTION = "MANUSCRIPT_SOURCE_RECORD_CONTRADICTION"
COHORT_RECORD_CONTRADICTION = "MANUSCRIPT_COHORT_RECORD_CONTRADICTION"
OUTCOME_RECORD_CONTRADICTION = "MANUSCRIPT_OUTCOME_RECORD_CONTRADICTION"
CLINICAL_RECOMMENDATION = "MANUSCRIPT_CLINICAL_RECOMMENDATION"
PRIMARY_AIM_RESULT_UNAVAILABLE = "MANUSCRIPT_PRIMARY_AIM_RESULT_UNAVAILABLE"
TIMING_AUDIT_RESULT_UNAVAILABLE = "MANUSCRIPT_TIMING_AUDIT_RESULT_UNAVAILABLE"
TIMING_HANDLING_UNRECORDED = "MANUSCRIPT_TIMING_HANDLING_UNRECORDED"
LANDMARK_REGISTRATION_MISSING = "MANUSCRIPT_LANDMARK_REGISTRATION_MISSING"
LANDMARK_POPULATION_REPORT_MISSING = "MANUSCRIPT_LANDMARK_POPULATION_REPORT_MISSING"
COHORT_COUNT_ROLE_REPAIRED = "MANUSCRIPT_COHORT_COUNT_ROLE_REPAIRED"

PER_CHANGE_EDITORIAL_CODES = frozenset({
    UNSUPPORTED_NONNUMERIC_PROSE_REMOVED, REGISTERED_LABEL_REPLACED,
    METHOD_SENTENCE_REWRITTEN, METHOD_SENTENCE_REMOVED,
})

# Quality/prose findings that a researcher can complete in a delivered DRAFT
# provided the draft passes every unchanged numeric and evidence check and the
# finding facts contain no integrity breach.
EDITORIAL_FINDING_CODES: frozenset[str] = frozenset(
    {
        *WRITER_FAILURE_CODES,
        WRITER_FALLBACK_LITERATURE_PENDING,
        "MANUSCRIPT_TITLE_MISSING",
        "MANUSCRIPT_KEYWORDS_MISSING",
        "MANUSCRIPT_SECTION_MISSING",
        "MANUSCRIPT_SECTION_EMPTY",
        REQUIRED_SECTION_INCOMPLETE,
        UNSUPPORTED_NONNUMERIC_PROSE_REMOVED,
        METHOD_SENTENCE_REWRITTEN,
        METHOD_SENTENCE_REMOVED,
        REGISTERED_LABEL_REPLACED,
        CRITIC_REVIEW_UNAVAILABLE,
        PRIMARY_AIM_RESULT_UNAVAILABLE,
        TIMING_AUDIT_RESULT_UNAVAILABLE,
        TIMING_HANDLING_UNRECORDED,
        LANDMARK_REGISTRATION_MISSING,
        LANDMARK_POPULATION_REPORT_MISSING,
        COHORT_COUNT_ROLE_REPAIRED,
        "MANUSCRIPT_SUBSECTION_MISSING_OR_EMPTY",
        "MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY",
        "MANUSCRIPT_ABSTRACT_LABEL_MISSING_OR_EMPTY",
        "MANUSCRIPT_ABSTRACT_CONCLUSION_DUPLICATES_RESULTS",
        "MANUSCRIPT_CONCLUSION_WITHOUT_INTERPRETATION",
        "MANUSCRIPT_BASELINE_METHODS_INCOMPLETE",
        "MANUSCRIPT_BASELINE_VARIABLE_ABSENT_FROM_TABLE_ONE",
        "MANUSCRIPT_UNVERIFIED_CITATION_DROPPED",
        "MANUSCRIPT_SECTION_TRUNCATED",
        "MANUSCRIPT_INTERNAL_TERM_EXPOSED",
        "MANUSCRIPT_DISPLAY_LABEL_MISSING",
        "MANUSCRIPT_VARIABLE_DEFINITION_CONTEXT_MISSING",
        "MANUSCRIPT_DEFINITION_ABSENT_FROM_DICTIONARY",
        "MANUSCRIPT_DISPLAY_NOT_CALLED_OUT",
        "MANUSCRIPT_REPEATED_PARAGRAPH",
        "MANUSCRIPT_REGISTERED_DEMO_SOURCE_MISSING",
        "MANUSCRIPT_REPEATED_SENTENCE",
        "MANUSCRIPT_METRIC_UNNAMED",
        "MANUSCRIPT_ESTIMATE_WITHOUT_VALUE",
        "MANUSCRIPT_NUMERIC_OVERPRECISION",
        "MANUSCRIPT_METHODS_PROMISED_DIAGNOSTIC_UNREGISTERED",
        "MANUSCRIPT_HOST_REMOVED_UNSUPPORTED_CLAIM",
        "MANUSCRIPT_HOST_REMOVED_UNBINDABLE_NUMERIC",
        "MANUSCRIPT_HOST_REPLACED_RECORDED_DEFINITION",
        "MANUSCRIPT_HOST_DEDUPLICATED_REPEATED_SENTENCE",
        "writer_question_part_uncovered",
    }
)

# Findings representing scientific, numeric, citation, or authority breaches.
# Any code not present in EDITORIAL_FINDING_CODES also defaults to "integrity".
INTEGRITY_FINDING_CODES: frozenset[str] = frozenset(
    {
        NUMERIC_PROVENANCE_FAILED,
        UNSUPPORTED_RESULT_CLAIM,
        UNVERIFIED_EVIDENCE,
        CRITIQUE_UNCLASSIFIED,
        CAUSAL_ASSOCIATIONAL_CLAIM,
        FINDING_INTEGRITY_BREACH,
        "MANUSCRIPT_REGISTERED_LABEL_LEAK",
        UNREGISTERED_READER_CODE,
        METHOD_RECORD_CONTRADICTION,
        SOURCE_RECORD_CONTRADICTION,
        COHORT_RECORD_CONTRADICTION,
        OUTCOME_RECORD_CONTRADICTION,
        CLINICAL_RECOMMENDATION,
        "MANUSCRIPT_DISPLAY_LANGUAGE_MISMATCH",
        "MANUSCRIPT_UNREGISTERED_EVIDENCE_PLACEHOLDER_REMOVED",
        "MANUSCRIPT_BINDING_DEPENDENT_SENTENCE_REMOVED",
        "MANUSCRIPT_BINDING_FILTER_LOSS_STOP",
        "MANUSCRIPT_BINDING_FILTER_REPAIR_EXHAUSTED",
        "MANUSCRIPT_AUDIT_NON_REPAIRABLE",
        "MANUSCRIPT_AUDIT_REPAIR_FAILED",
        "MANUSCRIPT_REPAIR_AUTHORITY_CHANGED",
        "MANUSCRIPT_DEFINITION_NOT_FROM_DICTIONARY",
        "MANUSCRIPT_ADJUSTMENT_SET_CONFLICT",
        "MANUSCRIPT_REPORTED_RESULT_DISCLAIMED",
        "MANUSCRIPT_EMPTY_SENSITIVITY_CROSS_REFERENCE",
        "MANUSCRIPT_PREDICTION_TIME_CONFLICT",
        "MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE",
        "OWNER_CLAIM_TARGET_ABSENT",
        "MANUSCRIPT_REPAIR_REGRESSION",
        "MANUSCRIPT_SECTION_REPAIR_INTERRUPTED",
        "MANUSCRIPT_REPAIR_CANDIDATE_INCOMPLETE",
        "MANUSCRIPT_LITERATURE_REQUIREMENT",
        "MANUSCRIPT_EXACT_LITERATURE_BINDING_INCOMPLETE",
        "MANUSCRIPT_EDITORIAL_FINDING",
        "population_statement_not_host_cited",
        "writer_draft_lacks_owner_claim_target",
    }
)

assert EDITORIAL_FINDING_CODES.isdisjoint(INTEGRITY_FINDING_CODES)

# Repair-loop / binding-filter history codes that describe past deterministic
# sentence removal rather than a remaining defect once host removal has cleaned
# the manuscript and the full unchanged re-audit passes with zero active
# integrity findings.
FILTER_HISTORY_FINDING_CODES: frozenset[str] = frozenset(
    {
        "MANUSCRIPT_BINDING_FILTER_REPAIR_EXHAUSTED",
        "MANUSCRIPT_BINDING_DEPENDENT_SENTENCE_REMOVED",
    }
)

RESEARCHER_COMPLETION_PLACEHOLDER_PREFIX = "[to be completed by the researcher:"

# Exact host-appended audit footer (write_phase.py) recording removed unbindable
# sentence count. Excluded from prose numeric scanning so a cleaned draft whose
# surviving prose has no numbers is not falsely rejected as having an unbound
# prose number.
_HOST_AUDIT_REMOVAL_FOOTER_RE = re.compile(
    r"(?ms)\n*^##[ \t]+Audit[ \t]*\n+\d+[ \t]+sentence\(s\)[ \t]+were[ \t]+removed[ \t]+for[ \t]+unbindable[ \t]+values\.[ \t]*$"
)

FINDING_CLASS_BY_CODE: Mapping[str, FindingClass] = MappingProxyType(
    {
        **{code: "editorial" for code in EDITORIAL_FINDING_CODES},
        **{code: "integrity" for code in INTEGRITY_FINDING_CODES},
    }
)

# Bounded, single-line researcher-facing instructions. None contains digits or
# prose excerpts from the manuscript.
EDITORIAL_OPEN_ITEM_INSTRUCTIONS: Mapping[str, str] = MappingProxyType(
    {
        **dict.fromkeys(WRITER_FAILURE_CODES, WRITER_REWRITE_ACTION + " and review the open sections."),
        WRITER_FALLBACK_LITERATURE_PENDING: "Add the verified literature support required by the manuscript sections.",
        "MANUSCRIPT_DISPLAY_LABEL_MISSING": "Add a reader display label for each unnamed category.",
        "MANUSCRIPT_TITLE_MISSING": "Add a concise study title before review.",
        "MANUSCRIPT_KEYWORDS_MISSING": "Add a Keywords line naming the clinical concepts and study design.",
        "MANUSCRIPT_SECTION_MISSING": "Add the missing manuscript section using only registered study evidence.",
        "MANUSCRIPT_SECTION_EMPTY": "Complete the empty section using only registered study evidence.",
        REQUIRED_SECTION_INCOMPLETE: "Section {section} needs researcher completion.",
        UNSUPPORTED_NONNUMERIC_PROSE_REMOVED: "Verify the omitted methodological or limitation statement before restoring it.",
        METHOD_SENTENCE_REWRITTEN: "Review the method statement rewritten from the registered study record.",
        METHOD_SENTENCE_REMOVED: "Verify the omitted method statement against the study record before restoring it.",
        REGISTERED_LABEL_REPLACED: "Confirm the registered display labels in the revised prose.",
        CRITIC_REVIEW_UNAVAILABLE: "Complete the independent manuscript review before submission.",
        PRIMARY_AIM_RESULT_UNAVAILABLE: "State the missing primary aim result in {section} using its registered estimate and denominator.",
        TIMING_AUDIT_RESULT_UNAVAILABLE: "Report the flagged primary timing results in Methods using the registered audit counts.",
        TIMING_HANDLING_UNRECORDED: "Register and report how the primary comparison handled flagged timestamps and any shortened observation windows.",
        LANDMARK_REGISTRATION_MISSING: "Register the executed eligibility landmark and observation clock for the reader displays.",
        LANDMARK_POPULATION_REPORT_MISSING: "State the missing landmark population count or exclusions using the registered ledger.",
        COHORT_COUNT_ROLE_REPAIRED: "Review the cohort label corrected from the registered population count.",
        "MANUSCRIPT_SUBSECTION_MISSING_OR_EMPTY": "Complete the missing or empty subsection using only registered study evidence.",
        "MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY": "Add a brief evidence-bound summary sentence beside the table or figure callout.",
        "MANUSCRIPT_ABSTRACT_LABEL_MISSING_OR_EMPTY": "Complete every required structured Abstract label using verified study results.",
        "MANUSCRIPT_ABSTRACT_CONCLUSION_DUPLICATES_RESULTS": "Rewrite the Abstract Conclusions line to interpret rather than repeat the Results line.",
        "MANUSCRIPT_CONCLUSION_WITHOUT_INTERPRETATION": "Add a brief study-specific interpretation grounded in the reported findings.",
        "MANUSCRIPT_BASELINE_METHODS_INCOMPLETE": "State how the baseline predictors were summarized and handled in Methods.",
        "MANUSCRIPT_BASELINE_VARIABLE_ABSENT_FROM_TABLE_ONE": "Align the baseline variables listed in Methods with the executed baseline table, or remove uncomputed variable names from Methods.",
        "MANUSCRIPT_UNVERIFIED_CITATION_DROPPED": "Verify and supply complete bibliographic metadata for the dropped reference, or revise the claim that depended on it.",
        "MANUSCRIPT_SECTION_TRUNCATED": "Complete the truncated sentence or paragraph using only registered study evidence.",
        "MANUSCRIPT_INTERNAL_TERM_EXPOSED": "Replace internal system phrasing with standard clinical prose.",
        "MANUSCRIPT_VARIABLE_DEFINITION_CONTEXT_MISSING": "State the operational variable definitions clearly in Methods.",
        "MANUSCRIPT_DEFINITION_ABSENT_FROM_DICTIONARY": "Supply the verified clinical definition from the variable dictionary and replace the researcher placeholder.",
        "MANUSCRIPT_DISPLAY_NOT_CALLED_OUT": "Reference the registered table or figure in the corresponding Results subsection.",
        "MANUSCRIPT_REPEATED_PARAGRAPH": "Remove or rewrite the duplicated paragraph so each section contributes distinct prose.",
        "MANUSCRIPT_REGISTERED_DEMO_SOURCE_MISSING": "Restore the data source statement from the registered demo release.",
        "MANUSCRIPT_REPEATED_SENTENCE": "Remove or rephrase the duplicated sentence across sections.",
        "MANUSCRIPT_METRIC_UNNAMED": "Name the statistical metric explicitly alongside the reported value.",
        "MANUSCRIPT_ESTIMATE_WITHOUT_VALUE": "Verify and include the registered numeric estimate or remove the unsupported mention.",
        "MANUSCRIPT_NUMERIC_OVERPRECISION": "Round the reported decimal precision to match standard clinical reporting conventions.",
        "MANUSCRIPT_METHODS_PROMISED_DIAGNOSTIC_UNREGISTERED": "Either register statistics for the diagnostic or sensitivity analysis promised in Methods, remove the unexecuted promise from Methods, or note its absence in Limitations.",
        "MANUSCRIPT_HOST_REMOVED_UNSUPPORTED_CLAIM": "Review the section where the host deleted an unsupported scientific-claim sentence and add verified prose if needed.",
        "MANUSCRIPT_HOST_REMOVED_UNBINDABLE_NUMERIC": "Review the section where the host deleted an unbindable numeric sentence and cite registered outputs if needed.",
        "MANUSCRIPT_HOST_REPLACED_RECORDED_DEFINITION": "Review the host-inserted dictionary definition or placeholder and confirm wording before external review.",
        "MANUSCRIPT_HOST_DEDUPLICATED_REPEATED_SENTENCE": "Review the section where the host removed a verbatim repeated sentence to ensure smooth transitions.",
        "writer_question_part_uncovered": "Place the host-verified result statement for this planned question part in Results.",
    }
)

_INTEGRITY_FACT_KEYS: frozenset[str] = frozenset(
    {
        "untraced_numerics",
        "unbound_numbers",
        "unbound_numerics",
        "missing_evidence_ids",
        "missing_claim_refs",
        "unsupported_scientific_claim_sentences",
        "removed_sentences",
        "tbd_sentences",
        "number_ids",
        "authority_failure",
        "integrity_breach",
        "evidence_id",
        "missing_tokens",
        "binding_filter_stop",
        "losses",
        "removals",
    }
)

_EXCERPT_FACT_KEYS: tuple[str, ...] = (
    "excerpts",
    "excerpt",
    "sentence",
    "sentences",
    "offending_text",
)
_READER_CODE_EXCERPT = re.compile(r"`?[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+`?")

_UNRESOLVED_PLACEHOLDER_RE = re.compile(
    r"\[evidence\s+missing:[^\]]+\]"
    r"|<!--\s*evidence\s+missing:[^>]+-->"
    r"|\{(?:evidence|claim):[^{}\s]+\}"
    r"|\[(?:TBD|TODO|TK)\b[^\]]*\]",
    flags=re.IGNORECASE,
)

_FOOTNOTE_DEFINITION_RE = re.compile(r"(?m)^\s*\[\^[A-Za-z0-9_-]+\]:.*$")
_MD_LINK_TARGET_RE = re.compile(r"(\[[^\]]*\])\([^)\n]+\)")
_LITERATURE_CITE_RE = re.compile(r"\[@[A-Za-z0-9_.:-]+(?:\s*;\s*@[A-Za-z0-9_.:-]+)*\]")
_INLINE_CLAIM_MARKER_RE = re.compile(r"[ \t]*\[\^(?P<claim>claim_\d+)\]")
_BOUND_CLAIM_LITERAL_RE = re.compile(
    r"(?P<literal>[+−-]?(?:"
    r"(?:\d+(?:\.\d+)?|\.\d+)\s*[×x]\s*10[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+"
    r"|(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?))"
    r"(?P<pct>%?)[ \t]*\[\^(?P<claim>claim_\d+)\]"
)

_CANONICAL_SECTIONS: Mapping[str, str] = MappingProxyType(
    {
        "title": "Title",
        "abstract": "Abstract",
        "摘要": "Abstract",
        "introduction": "Introduction",
        "background": "Introduction",
        "背景": "Introduction",
        "引言": "Introduction",
        "methods": "Methods",
        "method": "Methods",
        "materials and methods": "Methods",
        "methods and analysis": "Methods",
        "方法": "Methods",
        "results": "Results",
        "findings": "Results",
        "结果": "Results",
        "研究结果": "Results",
        "discussion": "Discussion",
        "讨论": "Discussion",
        "limitations": "Limitations",
        "strengths and limitations": "Limitations",
        "局限性": "Limitations",
        "conclusion": "Conclusion",
        "conclusions": "Conclusion",
        "结论": "Conclusion",
        "data and code availability": "Data and code availability",
        "funding": "Funding",
        "ethics approval": "Ethics approval",
        "conflicts of interest": "Conflicts of interest",
        "supplementary artifact release": "Supplementary artifact release",
        "methods/results": "Methods/Results",
        "manuscript": "Manuscript",
    }
)


@dataclass(frozen=True, slots=True)
class FindingClassification:
    """Typed decision on whether one audit finding blocks draft delivery."""

    code: str
    finding_class: FindingClass
    reason: str

    @property
    def blocking(self) -> bool:
        return self.finding_class != "editorial"


def classify_finding_code(code: str) -> FindingClass:
    """Return ``editorial`` only for explicitly listed editorial codes."""

    return FINDING_CLASS_BY_CODE.get(str(code or "").strip(), "integrity")


def is_writer_fallback_literature_pending(detail: Any) -> bool:
    """Recognize the host fallback's missing citation coverage with verified keys."""
    return (
        isinstance(detail, Mapping)
        and detail.get("reason_code") == WRITER_FALLBACK_LITERATURE_PENDING
        and detail.get("unknown_keys") == []
    )


@dataclass(frozen=True)
class StudyCoordinate:
    kind: str
    value: CoordinateValue | None = None
    roster_role: str | None = None


@dataclass(frozen=True)
class CovariateRoster:
    ids: frozenset[str]
    ids_by_alias: Mapping[str, str]
    role: str = "adjustment"

    def matches(self, names: frozenset[str]) -> bool:
        return frozenset(self.ids_by_alias.get(name) for name in names) == self.ids


@dataclass(frozen=True)
class RecordedCoordinate:
    values: frozenset[CoordinateValue]
    template: str | None = None
    subsection: str | None = None
    covariate_roster: CovariateRoster | None = None
    record: RegisteredRecord | None = None
    host_template: str | None = None


@dataclass
class RegisteredSentenceFacts:
    coordinates: dict[str, RecordedCoordinate]
    source_names: frozenset[str] = frozenset()
    source_version: str | None = None
    registered: bool = False
    outcome_aliases: frozenset[str] = frozenset()
    source_record: RegisteredRecord | None = None
    version_record: RegisteredRecord | None = None
    verified_evidence_ids: frozenset[str] = frozenset()

    def matches(self, claimed: StudyCoordinate) -> bool | None:
        fact = self.coordinates.get(claimed.kind)
        if fact and fact.values and claimed.value is not None:
            if fact.covariate_roster and claimed.roster_role != fact.covariate_roster.role:
                return False
            if claimed.value in fact.values:
                return True
            if fact.covariate_roster is not None and isinstance(claimed.value, frozenset):
                return fact.covariate_roster.matches(claimed.value)
            if claimed.kind == "outcome":
                return False if claimed.value in self.outcome_aliases else None
            if claimed.kind in {"inclusion", "exclusion"} and isinstance(claimed.value, frozenset):
                other = "exclusion" if claimed.kind == "inclusion" else "inclusion"
                opposite = self.coordinates.get(other)
                if opposite is not None and any(
                    isinstance(roster, frozenset) and claimed.value & roster for roster in opposite.values
                ):
                    return False
                return None
            return False
        return None


def _words(value: str) -> str:
    return " ".join(value.casefold().replace("_", " ").replace("–", "-").split())


def _database_key(name: str) -> str:
    try:
        return get_database_profile(name).key
    except KeyError:
        return _words(name)


_MODELS = {
    ASSOCIATION_LOGIT_ESTIMATOR: "logistic regression",
    ASSOCIATION_GLM_BINOMIAL_ESTIMATOR: "binomial logistic regression",
    ASSOCIATION_OLS_ESTIMATOR: "linear regression",
    ASSOCIATION_RR_ESTIMATOR: "modified Poisson regression",
    SURVIVAL_COX_ESTIMATOR: "Cox proportional hazards",
    "statsmodels_quantreg": "quantile regression",
    "statsmodels_quantreg_median_vcov_robust": "median quantile regression",
    "random_forest": "random forest",
}


def _model(value: str) -> str | None:
    value = re.sub(r"\s+models?$", "", _words(value))
    by_label = {_words(label): key for key, label in _MODELS.items()}
    canonical = by_label.get(value) or canonical_survival_estimator(canonical_association_method(value))
    return canonical if canonical in _MODELS else None


_ANCHOR = r"icu admission|hospital admission|event onset|first intensive or intermediate care transfer"
_NUMBER = r"-?\d+(?:\.\d+)?"
_WINDOW = re.compile(
    rf"^(?:the )?(?P<name>[\w -]*?)\s*window (?:was|spanned|ran from) "
    rf"(?:from )?(?P<start>{_NUMBER})\s*(?:to|–|-)\s*(?P<end>{_NUMBER}) hours? "
    rf"(?:after|relative to) (?P<anchor>{_ANCHOR})$", re.I,
)
_WINDOW_MENTION = re.compile(r"^(?:the )?(?P<name>[\w -]*?)\s*window (?:was|spanned|ran from)\b", re.I)
_LANDMARK = re.compile(
    rf"^(?:the )?(?:prediction |analysis )?landmark (?:was|occurred|was set) (?:at )?"
    rf"(?P<hours>{_NUMBER})(?: |-)?hours? after (?P<anchor>{_ANCHOR})$", re.I,
)
_TIME_ZERO = re.compile(r"^(?:the )?(?:time (?:zero|origin)|follow-up) (?:was|started|began|was set) (?:at )?(.+)$", re.I)
_PRIMARY_MODEL = re.compile(
    r"^(?:(?:the )?(?:primary |main )?(?:statistical )?(?:model|estimator) "
    r"(?:was fitted using|was|used)|we (?:fitted|fit|used|applied)) (?:an? )?(.+)$", re.I,
)
_ROSTER = re.compile(
    r"^(?:(?:the )?(?:primary )?adjustment set (?:was restricted to|was limited to|was|comprised|consisted of|included)|"
    r"(?:the )?(?:registered )?primary (?:analysis|model) adjusted for|we adjusted for|"
    r"(?:the )?(?:primary )?covariates (?:were limited to|were|included)|"
    r"(?P<predictors>(?:the )?(?:primary )?predictors? (?:were limited to|were|included)|"
    r"(?:the )?(?:primary )?predictor (?:set|roster) (?:was|included|comprised|consisted of))) (?P<value>.+)$",
    re.I,
)
_ROSTER_CONTRACT_SUFFIX = re.compile(
    r",\s+as (?:specified|defined|documented|listed) (?:by|in) (?:the )?(?:[a-z]+ )*"
    r"(?:plan|protocol|contract|record)$", re.I,
)
_NON_ROSTER_VALUE = re.compile(
    r"^(?:not (?:included|used|adjusted|measured|available|recorded|entered|considered)\b|"
    r"(?:summari[sz]ed|derived|computed|collected|measured|recorded|constructed) "
    r"(?:from|over|within|using|during|at|after|before)\b)", re.I,
)
_PREDICTOR_MEASUREMENT_SCOPE = re.compile(
    r"\s+from\s+(?=(?:the\s+)?(?:first|initial|preceding|previous)\b[^.;]*\b(?:hours?|days?|minutes?)\b)", re.I,
)


def predictor_measurement_clause(text: str) -> tuple[str, str]:
    """Keep an adjoining measurement window under its original citation."""
    if match := _PREDICTOR_MEASUREMENT_SCOPE.search(text):
        return text[:match.start()], "The measurement summaries used observations " + text[match.start():].lstrip()
    return text, ""
_POPULATION = re.compile(
    r"^(?:(?:the )?(?:study |analysis )?cohort|we) "
    r"(?P<verb>included|excluded|was restricted to|was defined as) (?P<only>only )?(?P<value>.+)$",
    re.I,
)
_OUTCOME = re.compile(
    r"^(?:the )?(?:primary (?:outcome|endpoint)|outcome) (?:was defined as|was|was a measure of) (.+)$", re.I,
)
_OUTCOME_TYPES = {
    "binary": "binary", "continuous": "continuous", "time to event": "time_to_event",
    "time-to-event": "time_to_event", "ordinal": "ordinal", "count": "count",
}
_DESIGN = re.compile(r"^(?:this|the) (?:study|analysis) (?:was|used|followed) (?:an? )?(.+)$", re.I)
_MISSING = re.compile(r"\b(?:missing (?:values|data)|complete.case|imput\w+)\b", re.I)
_SENSITIVITY = re.compile(r"\bsensitivity (?:analysis|analyses|refit)\b", re.I)
_METHOD_PROCEDURE = re.compile(
    r"\b(?:assess(?:ed)?|audit(?:ed)?|check(?:ed)?|inspect(?:ed)?|examin(?:e|ed)|"
    r"evaluat(?:e|ed)|calculat(?:e|ed)|fit(?:ted)?|includ(?:e|ed)|exclud(?:e|ed)|"
    r"restrict(?:ed)?|adjust(?:ed)?|defin(?:e|ed)|collect(?:ed)?|select(?:ed)?|imput(?:e|ed))\b", re.I,
)
_SOURCE = re.compile(
    r"^(?:\*{0,2}(?:data source|database|数据来源)\*{0,2}[:：]\*{0,2}\s*|"
    r"(?:(?:the )?(?:study |source )?(?:data|records|export) (?:were (?:obtained|drawn|extracted|derived|sourced)|"
    r"came)|we (?:obtained|extracted|used|analyzed) (?:the )?(?:data|records)|"
    r"(?:this|the) study used (?:data|records)) from (?:the )?)(.+)$", re.I,
)
_VERSION = re.compile(r"\s+(?:version\s+|release\s+|v)(\d+(?:\.\d+)*(?:[-.][a-z0-9]+)?)$", re.I)
_SOURCE_DESCRIPTOR = re.compile(r"\s+(?:registry|database|dataset|release)$", re.I)
_RECOMMENDATION = re.compile(
    r"\b(?:should|must|ought to|recommend(?:s|ed)?(?: that)?)\b[^.!?]*"
    r"\b(?:administer|prescribe|initiate|start|discontinue|withhold|treat|screen|"
    r"monitor|diagnose|implement|adopt|use|avoid|offer|receive)(?:s|d|ing)?\b", re.I,
)
_STUDY_INFERENCE = re.compile(
    r"\b(?:our|this study(?:'s)?|these) (?:results|findings|data|study)\b|\bbased on this study\b", re.I,
)
_RESEARCH_ADVICE = re.compile(r"\b(?:future|further) (?:stud(?:y|ies)|research|trials?|validation)\b", re.I)


def _names(value):
    return frozenset(_words(item) for item in re.split(r"\s*(?:,\s*(?:and\s+)?|\band\b)\s*", value) if item.strip())


def _source_coordinates(value: str) -> tuple[StudyCoordinate, ...]:
    name = value.strip("“”\"")
    version = _VERSION.search(name)
    if version:
        name = name[:version.start()]
    candidate = _SOURCE_DESCRIPTOR.sub("", name)
    if not re.fullmatch(r"[\w -]+", candidate) or re.search(
        r"\b(?:and|or|registered|available|from|were)\b", candidate, re.I,
    ):
        return ()
    key = _database_key(name)
    if key == _words(name):
        key = _database_key(candidate)
    coordinates = (StudyCoordinate("source", key),)
    return (*coordinates, StudyCoordinate("version", version[1])) if version else coordinates


def _missing_strategy(prose: str) -> str | None:
    for pattern, strategy in (
        (r"\bmultiple imputation\b", "multiple imputation"),
        (r"\bcomplete[- ]cas(?:e|es)\b", "complete case"),
        (r"\b(?:median|mode) imput", "median/mode imputation"),
    ):
        if re.search(pattern, prose, re.I):
            return strategy
    return None


def _sensitivity_strategies(prose: str) -> frozenset[str] | None:
    match = re.fullmatch(
        r"(?:the )?sensitivity analyses (?:were|comprised|consisted of) (.+)", prose, re.I,
    )
    if match:
        proposed = _names(match[1].replace("-", " "))
        known = {_words(strategy) for strategy in EXECUTABLE_METHODS_BY_STRATEGY}
        if proposed <= known:
            return proposed
    return None


def _method_coordinates(prose: str) -> tuple[StudyCoordinate, ...]:
    if match := _WINDOW.fullmatch(prose):
        span = (_words(match["anchor"]), float(match["start"]), float(match["end"]))
        name = _words(match["name"])
        return (StudyCoordinate("window_" + name if name else "window", span),)
    if match := _WINDOW_MENTION.match(prose):
        name = _words(match["name"])
        return (StudyCoordinate("window_" + name if name else "window"),)
    if match := _LANDMARK.fullmatch(prose):
        hour = float(match["hours"])
        return (StudyCoordinate("landmark", (_words(match["anchor"]), hour, hour)),)
    if match := _TIME_ZERO.fullmatch(prose):
        value = None
        if re.fullmatch(_ANCHOR, match[1], re.I):
            value = (_words(match[1]), 0.0, 0.0)
        elif timed := re.fullmatch(rf"({_NUMBER}) hours? after ({_ANCHOR})", match[1], re.I):
            hour = float(timed[1])
            value = (_words(timed[2]), hour, hour)
        return (StudyCoordinate("time_zero", value),)
    if re.match(r"^(?:the )?(?:prediction |analysis )?landmark (?:was|occurred)", prose, re.I):
        return (StudyCoordinate("landmark"),)
    if match := _ROSTER.fullmatch(prose):
        names = _ROSTER_CONTRACT_SUFFIX.sub("", match["value"])
        role = "prediction" if match["predictors"] else "adjustment"
        if _NON_ROSTER_VALUE.match(names):
            return ()
        if role == "prediction":
            names, _ = predictor_measurement_clause(names)
        value = None if re.search(r"\b(?:such as|including|prespecified|relevant|selected)\b", names, re.I) else _names(names)
        return (StudyCoordinate("covariates", value, role),)
    if match := _PRIMARY_MODEL.fullmatch(prose):
        model = _model(match[1])
        if model or re.search(r"\b(?:regression|model|estimator|classifier)\b", prose, re.I):
            return (StudyCoordinate("model", model),)
    if match := _POPULATION.fullmatch(prose):
        kind = "exclusion" if match["verb"].lower() == "excluded" else "inclusion"
        closed = bool(match["only"]) or match["verb"].lower().startswith("was ")
        value = _names(match["value"]) if closed else None
        return (StudyCoordinate(kind, value),)
    if match := _OUTCOME.fullmatch(prose):
        value = match[1].strip("“”\"")
        kind = re.sub(r"^(?:an? )| (?:endpoint|outcome|variable)$", "", _words(value))
        if kind in _OUTCOME_TYPES:
            return (StudyCoordinate("outcome_type", _OUTCOME_TYPES[kind]),)
        if not re.fullmatch(r"[\w -]+", value) or re.search(r"\b(?:recorded|registered|prespecified|measured)\b", value, re.I):
            value = None
        return (StudyCoordinate("outcome", _words(value) if value else None),)
    if _SENSITIVITY.search(prose):
        return (StudyCoordinate("sensitivity", _sensitivity_strategies(prose)),)
    if _MISSING.search(prose):
        return (StudyCoordinate("missing", _missing_strategy(prose)),)
    if match := _DESIGN.fullmatch(prose):
        design = match[1]
        if family := canonical_analysis_family(design):
            return (StudyCoordinate("design", family),)
        if re.fullmatch(r"randomi[sz]ed (?:(?:controlled|clinical) )?trial", design, re.I):
            return (StudyCoordinate("design", "randomized_trial"),)
        if re.search(r"\b(?:study|trial|design|retrospective|prospective)\b", design, re.I):
            return (StudyCoordinate("design"),)
    return (StudyCoordinate("procedure"),) if _METHOD_PROCEDURE.search(prose) else ()


def sentence_coordinates(text: str, section: str) -> tuple[StudyCoordinate, ...]:
    prose = SENTENCE_CITATIONS_RE.sub("", text).strip().rstrip(".。!?").rstrip()
    if (section == "conclusion" or _STUDY_INFERENCE.search(prose)) and (
        _RECOMMENDATION.search(prose) and not _RESEARCH_ADVICE.search(prose)
    ):
        return (StudyCoordinate("clinical_recommendation"),)
    if section not in {"title", "introduction", "methods", "abstract", "discussion", "limitations", "results", "conclusion"}:
        return ()
    if match := _SOURCE.fullmatch(prose):
        return _source_coordinates(match[1])
    if section in {"methods", "results", "discussion", "limitations"}:
        facts = _method_coordinates(prose)
        if section == "methods":
            return facts
        return tuple(fact for fact in facts if fact.kind not in {"procedure", "missing", "sensitivity"})
    return ()


@dataclass(frozen=True)
class RegisteredSentenceDecision:
    code: str
    replacement: str = ""
    subsection: str | None = None
    comparison: CoordinateComparison | None = None


_EDITORIAL_UNSAFE = re.compile(
    r"[\d%\[\]{}<>]|\b(?:significan\w*|associated|correlat\w*|caus\w*|effects?|"
    r"estimate|odds|hazard|increas\w*|decreas\w*|reduc\w*|improv\w*|outperform\w*|"
    r"higher|lower|showed|found|confirmed|demonstrated|percent|half|zero|one|two|three|"
    r"four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
    r"seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|million)\b",
    re.I,
)
_GENERIC_METHOD = re.compile(r"\b(?:recorded|registered|prespecified) (?:cohort|protocol|software|procedure)\b", re.I)
_BACKGROUND = frozenset({"introduction", "discussion", "limitations"})


def classify_registered_sentence(
    text: str, section: str, facts: RegisteredSentenceFacts, *, preserve_model_rosters: bool = False,
) -> RegisteredSentenceDecision | None:
    """Classify explicit coordinates before considering an editorial change."""
    coordinates = sentence_coordinates(text, section)
    for claimed in coordinates:
        if claimed.kind == "clinical_recommendation":
            return RegisteredSentenceDecision(CLINICAL_RECOMMENDATION)
        if claimed.kind == "source":
            if facts.source_names and claimed.value not in facts.source_names:
                return RegisteredSentenceDecision(SOURCE_RECORD_CONTRADICTION, comparison=CoordinateComparison(
                    claimed.kind, claimed.value, facts.source_names, facts.source_record,
                ))
        elif claimed.kind == "version":
            if facts.source_version and claimed.value != facts.source_version:
                return RegisteredSentenceDecision(SOURCE_RECORD_CONTRADICTION, comparison=CoordinateComparison(
                    claimed.kind, claimed.value, frozenset({facts.source_version}), facts.version_record,
                ))
        elif facts.matches(claimed) is False:
            record = facts.coordinates[claimed.kind]
            code = METHOD_RECORD_CONTRADICTION
            if claimed.kind in {"inclusion", "exclusion"}:
                code = COHORT_RECORD_CONTRADICTION
            elif claimed.kind in {"outcome", "outcome_type"}:
                code = OUTCOME_RECORD_CONTRADICTION
            return RegisteredSentenceDecision(code, comparison=CoordinateComparison(
                claimed.kind, claimed.value, record.values, record.record,
            ))
    nonnumeric_text = re.sub(r"\btime zero\b", "time origin", text, flags=re.I)
    if (
        not facts.registered or _EDITORIAL_UNSAFE.search(nonnumeric_text)
        or _READER_CODE_EXCERPT.search(text) or _looks_qualitative_scientific_assertion(text)
    ):
        return None
    prose = SENTENCE_CITATIONS_RE.sub("", text).strip().rstrip(".。!?").rstrip()
    if (roster := _ROSTER.fullmatch(prose)) and _NON_ROSTER_VALUE.match(roster["value"]):
        return None
    if coordinates and section in {*_BACKGROUND, "methods"}:
        claimed = coordinates[0]
        if claimed.kind in {"source", "version"} or _GENERIC_METHOD.search(text) and claimed.kind == "procedure":
            return None
        record = facts.coordinates.get(claimed.kind)
        if preserve_model_rosters and record and record.host_template and claimed.kind == "covariates":
            return None
        if record and record.template:
            return RegisteredSentenceDecision(METHOD_SENTENCE_REWRITTEN, record.template, record.subsection)
        return RegisteredSentenceDecision(METHOD_SENTENCE_REMOVED)
    if facts.registered and section in _BACKGROUND:
        return RegisteredSentenceDecision(UNSUPPORTED_NONNUMERIC_PROSE_REMOVED)
    return None


def canonical_section_label(section: str | None) -> str:
    """Return a clean, digit-free section name for appendix and UI display."""

    raw = str(section or "").strip()
    if not raw:
        return "Manuscript"
    mapped = _CANONICAL_SECTIONS.get(raw.casefold())
    if mapped is not None:
        return mapped
    return "Manuscript"


def editorial_open_item_instruction(code: str, *, section: str | None = None) -> str:
    """Return the bounded one-line researcher instruction for an editorial code."""

    normalized = str(code or "").strip()
    if normalized not in EDITORIAL_OPEN_ITEM_INSTRUCTIONS:
        raise KeyError(f"not_an_editorial_finding_code: {normalized!r}")
    return EDITORIAL_OPEN_ITEM_INSTRUCTIONS[normalized].format(section=canonical_section_label(section))


def _normalize_numeric_tokens(literal: str) -> set[str]:
    clean = str(literal or "").strip()
    if not clean:
        return set()
    no_commas = clean.replace(",", "")
    no_pct = no_commas.rstrip("%")
    tokens = {clean, no_commas, no_pct}
    if no_pct and not no_commas.endswith("%"):
        tokens.add(no_pct + "%")
    return {token for token in tokens if token}


def extract_bound_numeric_literals(
    bound_text: str,
    numeric_binding_map: Mapping[str, Any] | None = None,
) -> frozenset[str]:
    """Collect numeric literals explicitly bound with verified ``[^claim_N]`` markers."""

    literals: set[str] = set()
    body = _FOOTNOTE_DEFINITION_RE.sub("", str(bound_text or ""))
    for match in _BOUND_CLAIM_LITERAL_RE.finditer(body):
        claim_id = match.group("claim")
        if numeric_binding_map is not None and claim_id not in numeric_binding_map:
            continue
        raw = match.group("literal") + match.group("pct")
        literals.update(_normalize_numeric_tokens(raw))
    if numeric_binding_map:
        for claim in numeric_binding_map.values():
            val = getattr(claim, "value", None)
            if val is None and isinstance(claim, Mapping):
                val = claim.get("value")
            if val is not None:
                literals.update(_normalize_numeric_tokens(str(val)))
    return frozenset(literals)


def is_researcher_completion_placeholder(text: str) -> bool:
    """Return True if ``text`` carries the host editorial completion placeholder."""

    return bool(RESEARCHER_COMPLETION_PLACEHOLDER_RE.search(str(text or "")))


def _sanitize_for_numeric_scan(text: str) -> str:
    sanitized = _FOOTNOTE_DEFINITION_RE.sub("", str(text or ""))
    sanitized = _HOST_AUDIT_REMOVAL_FOOTER_RE.sub("", sanitized)
    sanitized = _MD_LINK_TARGET_RE.sub(r"\1", sanitized)
    sanitized = _LITERATURE_CITE_RE.sub("", sanitized)
    return sanitized


def has_unbound_prose_numbers(
    text: str,
    *,
    numeric_binding_map: Mapping[str, Any] | None = None,
    bound_literals: Collection[str] | None = None,
    untraced_numerics: Collection[str] | None = None,
    require_inline_markers: bool = False,
) -> bool:
    """Return True if any prose number requiring provenance lacks verified binding."""

    sanitized = _sanitize_for_numeric_scan(text)
    bound_set: set[str] | None = None
    if bound_literals is not None:
        bound_set = set()
        for item in bound_literals:
            bound_set.update(_normalize_numeric_tokens(str(item)))
    untraced_set: set[str] = set()
    for item in untraced_numerics or ():
        untraced_set.update(_normalize_numeric_tokens(str(item)))

    for match in _NUMERIC_IN_PROSE_RE.finditer(sanitized):
        literal = match.group("value").strip()
        literal_tokens = _normalize_numeric_tokens(literal)
        if untraced_set and (literal_tokens & untraced_set):
            return True
        trailing = _INLINE_CLAIM_MARKER_RE.match(sanitized, match.end())
        if trailing is not None:
            claim_id = trailing.group("claim")
            if numeric_binding_map is not None and claim_id not in numeric_binding_map:
                return True
            continue
        if require_inline_markers:
            return True
        if bound_set is None or not (literal_tokens & bound_set):
            return True
    return False


def _collect_excerpts(
    facts: Mapping[str, Any], extra_excerpts: Sequence[str] = (),
) -> list[str]:
    collected: list[str] = []
    for item in extra_excerpts:
        if isinstance(item, str) and item.strip():
            collected.append(item)
    for key in _EXCERPT_FACT_KEYS:
        value = facts.get(key)
        if isinstance(value, str) and value.strip():
            collected.append(value)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for entry in value:
                if isinstance(entry, str) and entry.strip():
                    collected.append(entry)
    return collected


def editorial_excerpt_hash(excerpts: Any) -> str | None:
    """Identify an editorial excerpt without including its text in the receipt."""
    if isinstance(excerpts, str):
        excerpts = (excerpts,)
    if not isinstance(excerpts, (tuple, list)):
        return None
    text = "\n".join(" ".join(excerpt.split()) for excerpt in excerpts if isinstance(excerpt, str) and excerpt.strip())
    return hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None


_ACTIVE_INTEGRITY_FACT_KEYS_FOR_HISTORY: frozenset[str] = (
    _INTEGRITY_FACT_KEYS - frozenset({"number_ids"})
)


def classify_finding(
    code: str,
    facts: Mapping[str, Any] | None = None,
    *,
    bound_literals: Collection[str] | None = None,
    untraced_numerics: Collection[str] | None = None,
    excerpts: Sequence[str] = (),
    cleaned_by_host_removal: bool = False,
) -> FindingClassification:
    """Classify an audit finding using both its code and its structured facts.

    Unknown codes default to ``integrity``. Even an editorial code becomes
    ``integrity`` (blocking) if its facts reveal an integrity breach, an
    unresolved evidence/TBD placeholder, missing host repair facts for
    ``writer_question_part_uncovered``, or an unbound prose number in an excerpt.

    When ``cleaned_by_host_removal`` is True, filter-loop history codes in
    ``FILTER_HISTORY_FINDING_CODES`` stop blocking delivery by themselves so
    long as their facts and excerpts contain no surviving integrity breach or
    unbound number.
    """

    normalized = str(code or "").strip()
    facts_map: Mapping[str, Any] = facts if isinstance(facts, Mapping) else {}
    if cleaned_by_host_removal and normalized in FILTER_HISTORY_FINDING_CODES:
        for key in _ACTIVE_INTEGRITY_FACT_KEYS_FOR_HISTORY:
            if facts_map.get(key):
                return FindingClassification(normalized, "integrity", "integrity_fact_present")
        for excerpt in _collect_excerpts(facts_map, excerpts):
            if _UNRESOLVED_PLACEHOLDER_RE.search(excerpt):
                return FindingClassification(
                    normalized, "integrity", "unresolved_placeholder_in_excerpt"
                )
            if has_unbound_prose_numbers(
                excerpt,
                bound_literals=bound_literals,
                untraced_numerics=untraced_numerics,
                require_inline_markers=False,
            ):
                return FindingClassification(
                    normalized, "integrity", "unbound_number_in_excerpt"
                )
        return FindingClassification(normalized, "editorial", "resolved_filter_history")

    if classify_finding_code(normalized) == "integrity":
        reason = "classified_integrity" if normalized in FINDING_CLASS_BY_CODE else "unknown_code"
        return FindingClassification(normalized, "integrity", reason)

    if normalized == "writer_question_part_uncovered":
        repair_facts = facts_map.get("repair_facts")
        if not (
            isinstance(repair_facts, Sequence)
            and not isinstance(repair_facts, (str, bytes))
            and len(repair_facts) > 0
        ):
            return FindingClassification(normalized, "integrity", "missing_host_repair_facts")

    for key in _INTEGRITY_FACT_KEYS:
        if facts_map.get(key):
            return FindingClassification(normalized, "integrity", "integrity_fact_present")

    for excerpt in _collect_excerpts(facts_map, excerpts):
        if normalized == "MANUSCRIPT_INTERNAL_TERM_EXPOSED" and _READER_CODE_EXCERPT.fullmatch(excerpt):
            return FindingClassification(UNREGISTERED_READER_CODE, "integrity", "unregistered_reader_code")
        if _UNRESOLVED_PLACEHOLDER_RE.search(excerpt):
            return FindingClassification(
                normalized, "integrity", "unresolved_placeholder_in_excerpt"
            )
        if has_unbound_prose_numbers(
            excerpt,
            bound_literals=bound_literals,
            untraced_numerics=untraced_numerics,
            require_inline_markers=False,
        ):
            return FindingClassification(
                normalized, "integrity", "unbound_number_in_excerpt"
            )

    return FindingClassification(normalized, "editorial", "classified_editorial")


__all__ = [
    "EDITORIAL_FINDING_CODES",
    "EDITORIAL_OPEN_ITEM_INSTRUCTIONS",
    "FILTER_HISTORY_FINDING_CODES",
    "FINDING_CLASS_BY_CODE",
    "FindingClass",
    "FindingClassification",
    "INTEGRITY_FINDING_CODES",
    "RESEARCHER_COMPLETION_PLACEHOLDER_PREFIX",
    "RESEARCHER_COMPLETION_PLACEHOLDER_RE",
    "canonical_section_label",
    "classify_finding",
    "classify_finding_code",
    "editorial_open_item_instruction",
    "extract_bound_numeric_literals",
    "has_unbound_prose_numbers",
    "is_researcher_completion_placeholder",
]


def _blocked_critique(
    critique: CritiqueReport,
    *,
    unsupported_claims: Sequence[str] | None = None,
    concerns: Sequence[str] | None = None,
    suggested_repairs: Sequence[str] | None = None,
) -> CritiqueReport:
    """Block a critique and append the deterministic reasons to the named lists."""

    update: dict[str, Any] = {"status": "blocked"}
    for field, extra in (
        ("unsupported_claims", unsupported_claims),
        ("concerns", concerns),
        ("suggested_repairs", suggested_repairs),
    ):
        if extra is not None:
            update[field] = list(getattr(critique, field)) + list(extra)
    return critique.model_copy(update=update)


def apply_binding_findings_to_critique(
    critique: CritiqueReport,
    *,
    manuscript_output_blockers: Sequence[str],
    caveat_finding: ValidationFinding | None,
    manuscript_numeric_findings: Sequence[ValidationFinding],
    reader_label_blocked: bool,
    manuscript_quality_repairs: Sequence[str],
    question_coverage_findings: Sequence[ValidationFinding],
) -> CritiqueReport:
    """Keep review blocked when any deterministic binding check failed."""
    if manuscript_output_blockers:
        critique = _blocked_critique(
            critique,
            unsupported_claims=manuscript_output_blockers,
            concerns=[
                "The writer did not produce a usable evidence-bound manuscript; "
                "the run must remain analysis-only until writer output is regenerated."
            ],
        )
    if caveat_finding is not None:
        manifest_comment_counts = caveat_finding.detail["manifest_comment_counts"]
        critique = _blocked_critique(
            critique,
            unsupported_claims=[
                "Bound manuscript contains unresolved manifest caveat comments "
                f"({manifest_comment_counts['error']} error, "
                f"{manifest_comment_counts['warning']} warning)."
            ],
            concerns=[
                "Manuscript cites records that are not manuscript-facing clean "
                "because their evidence records carry active warning/error caveats."
            ],
        )
    if manuscript_numeric_findings:
        critique = _blocked_critique(
            critique,
            unsupported_claims=[finding.message for finding in manuscript_numeric_findings],
            concerns=["Manuscript numeric claims disagree with registered step_summary values."],
        )
    if reader_label_blocked:
        critique = _blocked_critique(
            critique,
            concerns=["Replace internal codes with their registered display labels before delivery."],
        )
    if manuscript_quality_repairs:
        critique = _blocked_critique(
            critique,
            concerns=[
                "The deterministic manuscript quality audit found structural, "
                "terminology, or cross-section consistency errors."
            ],
            suggested_repairs=manuscript_quality_repairs,
        )
    if question_coverage_findings:
        critique = _blocked_critique(
            critique,
            concerns=["writer_question_coverage found unanswered planned result parts."],
            suggested_repairs=[item.message for item in question_coverage_findings[:8]],
        )
    return critique
