"""Typed integrity vs editorial classification for manuscript audit findings.

This module is the single owner of finding classes for draft-delivery gating.
Modules that emit or repair finding codes may import this module, never the
reverse. Unknown or newly introduced codes default conservatively to
``integrity`` (blocking).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
import re
from types import MappingProxyType
from typing import Any, Literal

from ..authority.evidence_store import _NUMERIC_IN_PROSE_RE
from ..schema import CritiqueReport, ValidationFinding
from .writer_stop import WRITER_FAILURE_CODES, WRITER_REWRITE_ACTION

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
        REGISTERED_LABEL_REPLACED,
        CRITIC_REVIEW_UNAVAILABLE,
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
RESEARCHER_COMPLETION_PLACEHOLDER_RE = re.compile(
    r"\[to be completed by the researcher:\s*[^\]\n]+\]",
    flags=re.IGNORECASE,
)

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
        REGISTERED_LABEL_REPLACED: "Confirm the registered display labels in the revised prose.",
        CRITIC_REVIEW_UNAVAILABLE: "Complete the independent manuscript review before submission.",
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
