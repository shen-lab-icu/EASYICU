"""Bounded final manuscript audit repair with immutable scientific authority.

The normal Writer owns section dispatch; the normal binding stage owns STRICT
numeric/evidence checks. This owner only feeds repairable audit findings back
to those owners, records the attempt, and refuses changes to existing facts.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterator
from contextlib import contextmanager
import copy
from dataclasses import dataclass, is_dataclass, replace
from functools import partial
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

from ..authority.evidence_store import EvidenceEnforcementError, prose_requires_numeric_provenance
from ..authority.manuscript_claim_policy import _looks_qualitative_scientific_assertion
from ..bounded_repair import BoundedRepair, RepairFeedback, bound_feedback_excerpts
from ..contracts.manuscript_sentence_context import (
    AUDIT_SENTENCE_CITATIONS_RE, SENTENCE_CITATIONS_RE, manuscript_regions,
)
from .cohort_and_diagnostic_facts import registered_cohort_result_replacement
from .descriptive_report_facts import (
    fill_baseline_cohort_subsection_from_facts,
    insert_question_fact_tokens,
)
from .manuscript_baseline import (
    apply_host_recorded_definition_repairs,
    baseline_reporting_mentions,
    extract_baseline_mentions_from_feedback,
    fill_missing_baseline_methods_statement,
)
from .manuscript_finding_classes import (
    CAUSAL_ASSOCIATIONAL_CLAIM, CLINICAL_RECOMMENDATION, METHOD_RECORD_CONTRADICTION,
    METHOD_SENTENCE_REMOVED, METHOD_SENTENCE_REWRITTEN,
    NUMERIC_PROVENANCE_FAILED, REQUIRED_SECTION_INCOMPLETE, RESULT_CLAIM_REMOVED,
    UNSUPPORTED_RESULT_CLAIM, UNVERIFIED_EVIDENCE,
    RegisteredSentenceDecision, classify_finding_code,
    classify_registered_sentence, editorial_excerpt_hash, predictor_measurement_clause, sentence_coordinates,
)
from .manuscript_post import repair_source_cohort_count_label
from .manuscript_sentence_context import (
    LOSS_STOP, NUMERIC_REMOVAL, SentenceSpan, _heading_owner, _normalized_text,
    _sentence_evidence_names, delete_spans, sentence_deletion_edits, sentence_key, sentence_spans,
)
from .manuscript_sentence_context import SentenceDeletionEdit as SentenceDeletionEdit
from .manuscript_state import BlockedBody, IntegrityFinding
from .manuscript_labels import (
    DEFINITION_ABSENT_FROM_DICTIONARY,
    DEFINITION_NOT_FROM_DICTIONARY,
    RAW_READER_LABEL,
    UNREGISTERED_READER_CODE,
    audit_recorded_definitions,
    format_definition_repair_instruction,
    recorded_definition_section_errors,
)
from .manuscript_method_facts import (
    has_method_fact_section, place_registered_method_lines, registered_sentence_facts,
)
from .manuscript_quality import (
    fill_descriptive_baseline_conclusion,
    fill_missing_abstract_labels_from_bound_sections,
)
from .manuscript_sections import (
    MANUSCRIPT_SECTION_SPECS,
    ManuscriptSectionContractError,
    ManuscriptSectionTruncatedError,
    manuscript_binding_tokens,
    manuscript_repair_feedback,
    manuscript_repair_regressions,
    manuscript_section_key,
)
from .writer_repair_decision import coerce_writer_repair_decisions


_TEXT_REPAIR_ROUNDS = 2
_LABEL_REPAIR_CODES = frozenset({RAW_READER_LABEL, UNREGISTERED_READER_CODE})
_CLAIM_REPAIR_CODES = frozenset({UNSUPPORTED_RESULT_CLAIM, NUMERIC_PROVENANCE_FAILED, CAUSAL_ASSOCIATIONAL_CLAIM})
_TEXT_REPAIR_CODES = _LABEL_REPAIR_CODES | _CLAIM_REPAIR_CODES | {CLINICAL_RECOMMENDATION}
EVIDENCE_REMOVAL = "MANUSCRIPT_UNREGISTERED_EVIDENCE_PLACEHOLDER_REMOVED"
DEPENDENT_REMOVAL = "MANUSCRIPT_BINDING_DEPENDENT_SENTENCE_REMOVED"
FILTER_FINDING_CODES = frozenset((NUMERIC_REMOVAL, EVIDENCE_REMOVAL, DEPENDENT_REMOVAL))

REPAIRABLE_MANUSCRIPT_CODES = frozenset({
    "MANUSCRIPT_TITLE_MISSING", "MANUSCRIPT_KEYWORDS_MISSING",
    "MANUSCRIPT_SECTION_MISSING", "MANUSCRIPT_SECTION_EMPTY",
    "MANUSCRIPT_SUBSECTION_MISSING_OR_EMPTY", "MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY",
    "MANUSCRIPT_ABSTRACT_LABEL_MISSING_OR_EMPTY", "MANUSCRIPT_ABSTRACT_CONCLUSION_DUPLICATES_RESULTS",
    "MANUSCRIPT_CONCLUSION_WITHOUT_INTERPRETATION", "MANUSCRIPT_BASELINE_METHODS_INCOMPLETE",
    "MANUSCRIPT_SECTION_TRUNCATED", "MANUSCRIPT_INTERNAL_TERM_EXPOSED",
    "MANUSCRIPT_VARIABLE_DEFINITION_CONTEXT_MISSING", "MANUSCRIPT_ADJUSTMENT_SET_CONFLICT",
    "MANUSCRIPT_DISPLAY_NOT_CALLED_OUT", "MANUSCRIPT_REPEATED_PARAGRAPH", "MANUSCRIPT_REPEATED_SENTENCE",
    "MANUSCRIPT_METRIC_UNNAMED", "MANUSCRIPT_ESTIMATE_WITHOUT_VALUE",
    "MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE", "MANUSCRIPT_REPORTED_RESULT_DISCLAIMED",
    "OWNER_CLAIM_TARGET_ABSENT", REQUIRED_SECTION_INCOMPLETE,
})
_CODE = re.compile(r"\b(?:MANUSCRIPT_[A-Z0-9_]+|OWNER_CLAIM_TARGET_ABSENT|writer_question_part_uncovered)\b")
_MARKER = re.compile(
    r"(?P<literal>[+−-]?(?:"
    r"(?:\d+(?:\.\d+)?|\.\d+)\s*[×x]\s*10[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+"
    r"|(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?))"
    r"(?:%?[ \t]*)\[\^(?P<claim>claim_\d+)\]"
)


_H2 = re.compile(r"(?m)^##[ \t]+([^\r\n]+)")
_SECTION_ORDER = {spec.key: i for i, spec in enumerate(MANUSCRIPT_SECTION_SPECS)}


def _section_blocks(text: str) -> list[tuple[str, str]]:
    headings = list(_H2.finditer(text))
    starts = [0, *(match.start() for match in headings), len(text)]
    keys = ["title", *(manuscript_section_key(match[1]) for match in headings)]
    return [(key, text[start:stop]) for key, start, stop in zip(keys, starts, starts[1:])]


def splice_manuscript_sections(before: str, after: str, keys: Sequence[str]) -> tuple[str, list[str]]:
    """Replace only the requested Writer sections, preserving the other bytes."""
    original = _section_blocks(before)
    replacements: dict[str, str] = {}
    for key, block in _section_blocks(after):
        if key not in keys or not block.strip():
            continue
        if key in replacements:
            raise ManuscriptSectionContractError(
                section_name=key, missing_subsections=("a single section with this heading",),
            )
        replacements[key] = block
    spliced = [key for key in keys if key in replacements]
    original_keys = {key for key, _ in original}
    insertions = [key for key in _SECTION_ORDER if key in replacements and key not in original_keys]
    output = []
    for key, block in original:
        if key in replacements:
            block = replacements.pop(key)
        elif key in spliced:
            continue
        while insertions and _SECTION_ORDER[insertions[0]] < _SECTION_ORDER.get(key, len(_SECTION_ORDER)):
            output.append(replacements.pop(insertions.pop(0)))
        output.append(block)
    output.extend(replacements[key] for key in insertions)

    chunks: list[str] = []
    for block in output:
        if block and chunks and not chunks[-1].endswith("\n"):
            chunks.append("\n")
        if block:
            chunks.append(block)
    return "".join(chunks), spliced


def require_preserved_section_tokens(
    before: str, after: str, keys: Sequence[str], *,
    protected_tokens: Mapping[str, Collection[str]] | None = None,
) -> None:
    original, candidate = _section_blocks(before), _section_blocks(after)
    for section in keys:
        prior_tokens = Counter(t for key, block in original if key == section for t in manuscript_binding_tokens(block))
        if protected_tokens is not None:
            prior_tokens = Counter({token: prior_tokens[token] for token in protected_tokens[section]})
        next_tokens = Counter(t for key, block in candidate if key == section for t in manuscript_binding_tokens(block))
        if missing := prior_tokens - next_tokens:
            detail = {"check": "section_tokens", "section": section, "missing_tokens": dict(missing)}
            if protected_tokens is not None:
                detail["code"] = "MANUSCRIPT_REPAIR_AUTHORITY_CHANGED"
            raise EvidenceEnforcementError(
                "MANUSCRIPT_REPAIR_AUTHORITY_CHANGED: an existing evidence or claim binding changed.",
                detail=detail,
            )


def _codes(errors: Mapping[str, Sequence[str]]) -> list[str]:
    return sorted({
        code
        for rows in errors.values()
        for row in rows
        for code in _CODE.findall(row) or ["MANUSCRIPT_EDITORIAL_FINDING"]
    })


def _claim_payload(claim: Any) -> dict[str, Any]:
    return claim.to_dict() if callable(getattr(claim, "to_dict", None)) else dict(claim)


def _numeric_authority(binding: Any) -> Counter:
    """Ignore footnote renumbering, retain section, value and source identity."""
    claims = getattr(binding, "numeric_binding_map", {})
    result: Counter = Counter()
    for section, text in _section_blocks(binding.bound):
        for match in _MARKER.finditer(text):
            claim = claims.get(match["claim"])
            if claim is not None:
                payload = _claim_payload(claim)
                result[(section, match["literal"], json.dumps(payload, sort_keys=True, default=str))] += 1
    return result


def _sentence_numeric_occurrences(
    binding: Any,
) -> list[tuple[tuple[str, str, str], tuple[str, str, frozenset[str], str, Any], str]]:
    """Map every bound numeric marker to its exact authority and verbatim sentence context."""
    claims = getattr(binding, "numeric_binding_map", {})
    bound = getattr(binding, "bound", "")
    if not bound or not claims:
        return []
    occurrences = []
    for span in sentence_spans(bound, include_structural=True):
        fragment = bound[span.start:span.end]
        if "[^claim_" not in fragment:
            continue
        plain_sentence = _normalized_text(re.sub(r"\[\^claim_\d+\]", "", fragment))
        for match in _MARKER.finditer(fragment):
            claim = claims.get(match["claim"])
            if claim is None:
                continue
            payload = _claim_payload(claim)
            exact_key = (
                span.section,
                match["literal"],
                json.dumps(payload, sort_keys=True, default=str),
            )
            sentence_context = (
                span.section,
                plain_sentence,
                span.evidence_ids,
                match["literal"],
                payload.get("canonical"),
            )
            occurrences.append((exact_key, sentence_context, str(payload.get("step_id") or "")))
    return occurrences


def _is_definition_authority_payload(payload_json: str) -> bool:
    try:
        payload = json.loads(payload_json)
    except (ValueError, TypeError):
        return False
    eid = str(payload.get("evidence_id") or "")
    return eid in {"research_context", "analysis_plan"} or eid.startswith(
        "approved_executable_plan_revision_"
    )


def _numeric_authority_changed(
    before_binding: Any,
    after_binding: Any,
    *,
    ignore_definition_claims: bool = False,
    deduped_sections: Collection[str] = (),
) -> bool:
    """Return True if any bound literal or source changed beyond a cross-step tie-break shift.

    Inserting a verified host fact (such as an exposure-distribution sentence)
    earlier in Results updates ``bind_numeric_values``'s ``previous_step_id``
    cursor. An unmodified existing sentence that already cited both steps and
    still binds the exact same literal and canonical value under STRICT mode
    must not be rejected as a fabricated authority change. Any altered literal,
    display format, citation, prose context, canonical value, or same-step
    field reassignment remains strictly rejected.
    """
    before_exact = _numeric_authority(before_binding)
    after_exact = _numeric_authority(after_binding)
    if ignore_definition_claims:
        before_exact = Counter({
            key: count for key, count in before_exact.items()
            if not _is_definition_authority_payload(key[2])
        })
        after_exact = Counter({
            key: count for key, count in after_exact.items()
            if not _is_definition_authority_payload(key[2])
        })
    missing = before_exact - after_exact
    dedup_secs = {str(s).strip().casefold() for s in deduped_sections if str(s).strip()}
    if dedup_secs and missing:
        # Host deduplication only removes verbatim duplicate sentences/claims in
        # ``dedup_secs`` without adding or altering any bound value. Allow a
        # multiplicity drop only when no new bound value appeared in that section
        # and an identical (literal, payload) copy still survives in a non-Abstract
        # reader section.
        added_in_dedup_sec = {
            sec
            for (sec, _lit, _payload), cnt in (after_exact - before_exact).items()
            if cnt > 0 and sec in dedup_secs
        }
        non_abstract_surviving = {
            (literal, payload_json)
            for (sec, literal, payload_json), count in after_exact.items()
            if count > 0
            and sec in {"introduction", "methods", "results", "discussion", "limitations", "conclusion"}
        }
        missing = Counter({
            key: count
            for key, count in missing.items()
            if not (
                key[0] in dedup_secs
                and key[0] not in added_in_dedup_sec
                and (key[1], key[2]) in non_abstract_surviving
            )
        })
    if not missing:
        return False
    added = after_exact - before_exact
    added_step_ids = {
        str(json.loads(payload_json).get("step_id") or "")
        for (_section, _literal, payload_json) in added
        if payload_json
    }
    added_step_ids.discard("")
    if not added_step_ids:
        return True

    before_by_exact: dict[tuple[str, str, str], list[tuple[tuple[str, str, frozenset[str], str, Any], str]]] = {}
    for exact_key, sentence_ctx, step_id in _sentence_numeric_occurrences(before_binding):
        before_by_exact.setdefault(exact_key, []).append((sentence_ctx, step_id))

    after_added_by_ctx: dict[tuple[str, str, frozenset[str], str, Any], list[str]] = {}
    remaining_added = Counter(added)
    for exact_key, sentence_ctx, step_id in _sentence_numeric_occurrences(after_binding):
        if remaining_added[exact_key] > 0:
            remaining_added[exact_key] -= 1
            after_added_by_ctx.setdefault(sentence_ctx, []).append(step_id)

    for exact_key, needed in missing.items():
        prior_entries = list(before_by_exact.get(exact_key) or ())
        if len(prior_entries) < needed:
            return True
        matched = 0
        for sentence_ctx, old_step_id in prior_entries:
            if matched >= needed:
                break
            candidates = after_added_by_ctx.get(sentence_ctx)
            if not candidates:
                continue
            replacement_idx = next(
                (
                    idx
                    for idx, new_step_id in enumerate(candidates)
                    if new_step_id and new_step_id != old_step_id and new_step_id in added_step_ids
                ),
                None,
            )
            if replacement_idx is not None:
                candidates.pop(replacement_idx)
                matched += 1
        if matched < needed:
            return True
    return False


def _authority_failed(findings: Sequence[Any], binding: Any) -> bool:
    """A numeric or evidence failure on its own."""
    if getattr(binding, "untraced_numerics", ()):
        return True
    return any(
        finding.validator in {"manuscript_numeric_auditor", "evidence_bound_writer"}
        and (finding.severity == "error"
             or (finding.detail or {}).get("missing_evidence_ids")
             or (finding.detail or {}).get("reason_code") == "unregistered_evidence_placeholder_removed")
        for finding in findings
    )


def _binding_invariant_failed(findings: Sequence[Any], binding: Any) -> bool:
    """Reject binding failures and legacy findings without repair coordinates."""
    return _authority_failed(findings, binding) or any(
        finding.validator == "manuscript_numeric_auditor"
        and (finding.detail or {}).get("removed_sentences")
        for finding in findings
    )


def _persist(run_dir: Path | None, evidence: Any, receipt: dict[str, Any]) -> None:
    if run_dir is None:
        return
    path = run_dir / "manuscript_audit_repair.json"
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    evidence.register_file(
        kind="log", description="Bounded final manuscript audit repair attempts and authority checks.",
        source_path=path, evidence_id="manuscript_audit_repair", producer="pipeline",
        generation_mode="system", on_sha_change="new_id",
    )


def _coverage_findings(binding: Any) -> Sequence[Any]:
    return getattr(binding, "question_coverage_findings", ())


def _record_unresolved_coverage(receipt, binding):
    if coverage := _coverage_findings(binding):
        receipt["unresolved_question_parts"] = [finding.detail for finding in coverage]


def _filter_instruction(item: RepairFeedback) -> str:
    if item.code == NUMERIC_REMOVAL and "registered" in item.facts:
        total = item.facts["registered"]
        if total is None:
            instruction = f"{item.code}: The registered grid total is unavailable. Omit the unsupported count."
        else:
            noun = "variant" if total == 1 else "variants"
            instruction = (
                f"{item.code}: The registered grid contains {total} independent sensitivity {noun}. "
                "Revise the reported subset using verified evidence, or omit the unsupported claim."
            )
        if rejected := bound_feedback_excerpts(item.facts.get("excerpts", ())):
            instruction += " Rejected sentence: " + " | ".join(rejected)
        return instruction
    ids = [*item.facts.get("number_ids", ())]
    if evidence_id := item.facts.get("evidence_id"):
        ids.append(evidence_id)
    return (
        f"{item.code}: Binding rejected {', '.join(ids)} in {item.path}. "
        "Rewrite the section without that claim, or cite only bound values."
    )


def _discard_candidate_findings(findings, start):
    findings[start:] = [
        finding for finding in findings[start:]
        if (finding.detail or {}).get("reason_code") in FILTER_FINDING_CODES
    ]


def _blocking_filter_losses(binding: Any) -> tuple[RepairFeedback, ...]:
    """Hard-stop filter losses: headline results or >50% of Results prose.

    Non-Results sections (e.g. Abstract or Discussion) whose sentences were all
    unbindable can still enter bounded repair and deterministic host
    convergence with explicit researcher completion placeholders.
    """

    losses = getattr(binding, "filter_loss", ())
    return tuple(
        item
        for item in losses
        if item.facts.get("headline_result_removed")
        or (item.facts.get("more_than_half_removed") and item.path == "results")
    )


def _filter_stop(binding):
    losses = _blocking_filter_losses(binding)
    feedback = getattr(binding, "filter_feedback", ())
    unknown_owner = any(item.path not in _SECTION_ORDER for item in feedback)
    if losses or unknown_owner:
        explanations = []
        if any(item.facts["more_than_half_removed"] for item in losses):
            explanations.append("the filter removed more than half the sentences in a section")
        if any(item.facts["headline_result_removed"] for item in losses):
            explanations.append("the filter removed a pre-declared primary result")
        if unknown_owner:
            explanations.append("a removal has no Writer section owner")
        raise EvidenceEnforcementError(
            f"{LOSS_STOP}: " + " and ".join(explanations) + ".",
            detail={
                "code": LOSS_STOP, "losses": [item.as_dict() for item in losses],
                "removals": [item.as_dict() for item in feedback],
            },
        )


def _repair_targets(draft, binding, section_errors):
    if draft.writer_error_message:
        return {}, ()
    errors = dict(section_errors(draft, binding))
    feedback = list(manuscript_repair_feedback(errors))
    for finding in _coverage_findings(binding):
        detail = finding.detail
        if not detail["repair_facts"]:
            continue
        code = detail["reason_code"]
        feedback.append(RepairFeedback(code, "results", detail))
        text = " ".join(
            f'Under ### {fact["subsection"]}, add {fact["claim_placeholder"]} alone on its own line '
            f'(emit only this token, not prose or diagnostic markers). The verified host fact reads "{fact["text"]}".'
            for fact in detail["repair_facts"]
        )
        errors["results"] = (*errors.get("results", ()), f"{code}: {finding.message} {text}")
    filter_instructions: dict[str, list[str]] = {}
    for item in getattr(binding, "filter_feedback", ()):
        feedback.append(item)
        filter_instructions.setdefault(item.path, []).append(_filter_instruction(item))
    for section, instructions in filter_instructions.items():
        errors[section] = (*errors.get(section, ()), "\n".join(instructions))
    return errors, tuple(feedback)


def _remaining_codes(errors, binding, rejection=()):
    return sorted(
        set(_codes(errors))
        | {finding.detail["reason_code"] for finding in _coverage_findings(binding)}
        | {item.code for item in rejection}
    )


def _check_candidate(
    candidate,
    bind,
    findings,
    start,
    before_binding,
    context,
    *,
    evidence: Any = None,
    allow_definition_numeric_shift: bool = False,
    deduped_sections: Collection[str] = (),
    prior_host_evidence_removals: Sequence[RepairFeedback] = (),
):
    binding = bind(candidate)
    if definition_errors := recorded_definition_section_errors(
        binding.bound,
        context,
        evidence=evidence,
        allowed_evidence_ids=_verified_evidence_ids(candidate, evidence),
    ):
        raise EvidenceEnforcementError(
            f"{DEFINITION_NOT_FROM_DICTIONARY}: prose changes the sealed definition.",
            detail={
                "sections": sorted(definition_errors),
                "section_errors": {key: list(msgs) for key, msgs in definition_errors.items()},
            },
        )
    _filter_stop(binding)
    if _binding_invariant_failed(findings[start:], binding):
        raise EvidenceEnforcementError("MANUSCRIPT_AUDIT_NON_REPAIRABLE: repaired evidence or numeric checks failed.")
    if prior_host_evidence_removals:
        binding = _reconcile_host_evidence_removals(binding, prior_host_evidence_removals)
    if (
        before_binding is not None
        and not getattr(binding, "filter_feedback", ())
        and _numeric_authority_changed(
            before_binding,
            binding,
            ignore_definition_claims=allow_definition_numeric_shift,
            deduped_sections=deduped_sections,
        )
    ):
        raise EvidenceEnforcementError("MANUSCRIPT_REPAIR_AUTHORITY_CHANGED: an existing bound number or source changed.")
    return binding


def _reconcile_host_evidence_removals(binding, prior_feedback):
    """A fresh STRICT bind can retire repeated feedback for a host-removed token."""
    def key(item):
        return item.path, item.facts.get("evidence_id")

    recorded = Counter(key(item) for item in prior_feedback if item.code == EVIDENCE_REMOVAL)
    active = []
    feedback = getattr(binding, "filter_feedback", ())
    for item in feedback:
        coordinate = key(item)
        if (item.code == EVIDENCE_REMOVAL and item.path in _SECTION_ORDER
                and item.facts.get("sentence_removed") is False and recorded[coordinate]):
            recorded[coordinate] -= 1
        else:
            active.append(item)
    return replace(binding, filter_feedback=tuple(active)) if len(active) != len(feedback) else binding


def _accept_binding(findings, binding):
    # Each successful binding checks the complete planned coverage again.
    # Attempt receipts retain the previous coordinates, including on resume.
    if hasattr(binding, "question_coverage_findings"):
        current = {id(finding) for finding in binding.question_coverage_findings}
        findings[:] = [
            finding for finding in findings
            if finding.validator != "writer_question_coverage" or id(finding) in current
        ]

    if hasattr(binding, "reader_label_findings"):
        active_codes = {finding.code for finding in binding.reader_label_findings}
        latest = {
            finding.detail.get("reason_code"): id(finding)
            for finding in findings
            if finding.validator == "manuscript_reader_labels"
            and finding.detail.get("reason_code") in active_codes
        }
        findings[:] = [
            finding for finding in findings
            if finding.validator != "manuscript_reader_labels" or id(finding) in latest.values()
        ]


def _scope_evidence_enforcement_rejections(
    scaffold: str,
    codes: Sequence[str],
    detail: Mapping[str, Any],
    message: str,
) -> tuple[RepairFeedback, ...]:
    """Scope STRICT evidence-enforcement rejections to their owning section(s)."""

    if mismatches := detail.get("numeric_mismatches"):
        return tuple(
            RepairFeedback(
                NUMERIC_REMOVAL, finding["detail"]["section"],
                {
                    "metric": finding["detail"]["metric"],
                    "claimed": finding["detail"]["claimed"],
                    "registered": finding["detail"]["registered"],
                    "excerpts": bound_feedback_excerpts((finding["detail"]["sentence"],)),
                },
            )
            for finding in mismatches
        )
    explicit_section = detail.get("section")
    raw_rejected = (
        *(detail.get("removed_sentences") or ()),
        *(detail.get("unsupported_scientific_claim_sentences") or ()),
    )
    has_unsupported_claims = bool(raw_rejected)
    missing_tokens = detail.get("missing_tokens") if detail.get("check") == "section_tokens" else None
    if explicit_section in _SECTION_ORDER or not raw_rejected:
        rejected = bound_feedback_excerpts(raw_rejected)
        rejection_facts: dict[str, Any] = {"message": message}
        if rejected:
            rejection_facts["excerpts"] = list(rejected)
        if has_unsupported_claims:
            rejection_facts["repair_action"] = "delete_unsupported_claim"
        if isinstance(missing_tokens, Mapping) and missing_tokens:
            rejection_facts["missing_tokens"] = dict(missing_tokens)
        target_path = explicit_section if explicit_section in _SECTION_ORDER else "manuscript"
        return tuple(
            RepairFeedback(code, target_path, dict(rejection_facts))
            for code in codes
        )

    spans = sentence_spans(scaffold, include_structural=True)
    by_norm: dict[str, list[str]] = {}
    by_key: dict[str, list[str]] = {}
    for span in spans:
        owner = _section_owner(span.section)
        if owner == "manuscript":
            continue
        raw_norm = _normalized_text(scaffold[span.start:span.end]).casefold()
        if raw_norm:
            by_norm.setdefault(raw_norm, []).append(owner)
        if span.key:
            by_key.setdefault(span.key, []).append(owner)

    scoped: dict[str, list[str]] = {}
    for sentence in raw_rejected:
        text = str(sentence or "").strip()
        if not text:
            continue
        norm = _normalized_text(text).casefold()
        key = sentence_key(text)
        owners = by_norm.get(norm) or by_key.get(key) or ()
        if owners:
            for owner in dict.fromkeys(owners):
                scoped.setdefault(owner, []).append(text)
        else:
            scoped.setdefault("manuscript", []).append(text)

    items: list[RepairFeedback] = []
    for owner, sentences in scoped.items():
        rejected = bound_feedback_excerpts(sentences)
        rejection_facts = {"message": message, "repair_action": "delete_unsupported_claim"}
        if rejected:
            rejection_facts["excerpts"] = list(rejected)
        for code in codes:
            items.append(RepairFeedback(code, owner, dict(rejection_facts)))
    if not items:
        return tuple(RepairFeedback(code, "manuscript", {"message": message}) for code in codes)
    return tuple(items)


def _format_rejection_feedback_instruction(item: RepairFeedback) -> str | None:
    """Format one rejected-attempt feedback item into a concrete Writer directive."""

    names = item.facts.get("missing_subsections", ())
    if names:
        detail = ", ".join(names)
    elif item.code == "MANUSCRIPT_SECTION_TRUNCATED":
        detail = (
            f"Previous repair of {item.path} was truncated "
            f"({item.facts.get('finish_reason', 'length')}, "
            f"max_tokens={item.facts.get('max_tokens', 'unknown')}). "
            "Finish every required label and subsection in complete sentences."
        )
    elif item.code in FILTER_FINDING_CODES:
        return _filter_instruction(item)
    elif finding := item.facts.get("finding"):
        detail = f"Last attempt introduced {finding} in {item.path}. Preserve sections that passed."
    elif item.code == "MANUSCRIPT_REPAIR_AUTHORITY_CHANGED" and isinstance(
        item.facts.get("missing_tokens"), Mapping
    ):
        missing = ", ".join(
            f"{tok} (missing {cnt})"
            for tok, cnt in sorted(item.facts["missing_tokens"].items())
        )
        base = str(
            item.facts.get("message") or "An existing evidence or claim binding changed."
        ).strip()
        detail = (
            f"{base} Retain every required evidence and claim token verbatim; "
            f"missing in {item.path}: {missing}."
        )
    elif item.facts.get("repair_action") == "delete_unsupported_claim" or (
        item.code == "MANUSCRIPT_AUDIT_NON_REPAIRABLE"
        and (
            item.facts.get("excerpts")
            or "lacks deterministic evidence or scientific claim authority"
            in str(item.facts.get("message") or "")
        )
    ):
        base = str(
            item.facts.get("message")
            or "STRICT evidence mode: manuscript prose lacks deterministic evidence or scientific claim authority."
        ).strip()
        detail = (
            f"{base} DELETE these sentences rather than rewriting them when no registered "
            "evidence or exact host {claim:<step>.<claim>} token supports them; do not reword "
            "an unsupported scientific claim into new free-form prose."
        )
        if rejected := bound_feedback_excerpts(item.facts.get("excerpts", ())):
            detail += " Rejected sentences: " + " | ".join(rejected)
    else:
        detail = item.facts.get("message", "Check the reported section against the previous draft.")
        if rejected := bound_feedback_excerpts(item.facts.get("excerpts", ())):
            detail += " Rejected sentences: " + " | ".join(rejected)
    return f"{item.code}: {detail}"


def _verified_evidence_ids(current: Any, evidence: Any) -> tuple[str, ...]:
    names: list[str] = []
    for raw in getattr(current, "current_evidence_names", ()) or ():
        eid = str(raw or "").strip()
        if eid and eid not in names:
            names.append(eid)
    for rec in getattr(current, "current_verified_evidence_records", ()) or ():
        eid = str(getattr(rec, "evidence_id", "") or "").strip()
        if eid and eid not in names:
            names.append(eid)
    if not names and evidence is not None and callable(getattr(evidence, "records", None)):
        for rec in evidence.records():
            eid = str(getattr(rec, "evidence_id", "") or "").strip()
            if eid and eid not in names:
                names.append(eid)
    return tuple(names)


def _is_descriptive_baseline_study(
    scaffold: str,
    *,
    primary_result_facts: Sequence[Any],
    verified_ids: Sequence[str],
    expected_baseline_mentions: Mapping[str, Sequence[str]],
) -> bool:
    """True only when registered evidence confirms a descriptive/baseline-only study."""

    if "{claim:" in scaffold:
        return False
    inferential_headings = (
        "### Model performance",
        "### Primary association",
        "### Primary survival comparison",
        "### Primary outcome",
        "### Trajectory",
    )
    if any(re.search(rf"(?mi)^{re.escape(h)}\s*$", scaffold) for h in inferential_headings):
        return False
    has_cohort_fact = any(
        getattr(fact, "subsection", None) == "Cohort characteristics"
        for fact in (primary_result_facts or ())
    )
    has_table_one = "table_one" in verified_ids
    return bool(has_cohort_fact or (has_table_one and expected_baseline_mentions))


def _host_structural_evidence_fallback(
    current: Any,
    binding: Any,
    bind: Callable[[Any], Any],
    section_errors: Callable[[Any, Any], Mapping[str, tuple[str, ...]]],
    findings: list[Any],
    context: Any,
    evidence: Any,
    errors: Mapping[str, Sequence[str]],
    prior_feedback: Sequence[RepairFeedback],
    receipt: dict[str, Any],
    *,
    require_full_resolution: bool,
) -> tuple[Any, Any, dict[str, tuple[str, ...]]] | None:
    """Apply deterministic, evidence-bound host fills after Writer attempts exhaust.

    Only uses registered evidence and policy-admitted baseline boundaries. Re-runs
    the full unchanged STRICT evidence, numeric binding, and regression checks;
    rejects and discards any candidate that fails them.
    """

    scaffold = str(current.scaffold or "")
    applied_fills: list[dict[str, Any]] = []
    changed_sections: list[str] = []
    verified_ids = _verified_evidence_ids(current, evidence)
    primary_facts = tuple(getattr(binding, "primary_result_facts", ()) or ())

    # 1. Results / Cohort characteristics from verified Table 1 / cohort facts
    results_err = "\n".join(errors.get("results", ()))
    if any(
        code in results_err
        for code in ("MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY", "MANUSCRIPT_SUBSECTION_MISSING_OR_EMPTY")
    ):
        updated, fills = fill_baseline_cohort_subsection_from_facts(
            scaffold, primary_facts, evidence=evidence, context=context,
        )
        if fills and updated != scaffold:
            scaffold = updated
            applied_fills.extend(dict(item) for item in fills)
            changed_sections.append("results")

    # 2. Methods / Variables baseline statement from accepted baseline mentions + verified evidence
    methods_msgs = tuple(errors.get("methods", ()))
    methods_err = "\n".join(methods_msgs)
    expected_baseline = extract_baseline_mentions_from_feedback(methods_msgs)
    if context is not None:
        for key, aliases in baseline_reporting_mentions(context).items():
            expected_baseline.setdefault(key, aliases)
    if "MANUSCRIPT_BASELINE_METHODS_INCOMPLETE" in methods_err:
        updated, fills = fill_missing_baseline_methods_statement(
            scaffold,
            expected_mentions=expected_baseline,
            context=context,
            allowed_evidence_ids=verified_ids,
        )
        if fills and updated != scaffold:
            scaffold = updated
            applied_fills.extend(dict(item) for item in fills)
            changed_sections.append("methods")

    descriptive_baseline = _is_descriptive_baseline_study(
        scaffold,
        primary_result_facts=primary_facts,
        verified_ids=verified_ids,
        expected_baseline_mentions=expected_baseline,
    )

    # 3. Conclusion (baseline-only studies with policy-admitted scope sentence)
    conclusion_err = "\n".join(errors.get("conclusion", ()))
    if descriptive_baseline and any(
        code in conclusion_err
        for code in ("MANUSCRIPT_CONCLUSION_WITHOUT_INTERPRETATION", "MANUSCRIPT_SECTION_EMPTY")
    ):
        updated, fills = fill_descriptive_baseline_conclusion(
            scaffold, allow_descriptive_baseline_conclusion=True,
        )
        if fills and updated != scaffold:
            scaffold = updated
            applied_fills.extend(dict(item) for item in fills)
            changed_sections.append("conclusion")

    # 4. Abstract labels from bound sections + verified primary result facts
    abstract_err = "\n".join(errors.get("abstract", ()))
    if any(
        code in abstract_err
        for code in (
            "MANUSCRIPT_ABSTRACT_LABEL_MISSING_OR_EMPTY",
            "MANUSCRIPT_CONCLUSION_WITHOUT_INTERPRETATION",
            "MANUSCRIPT_SECTION_TRUNCATED",
        )
    ):
        updated, fills = fill_missing_abstract_labels_from_bound_sections(
            scaffold,
            primary_result_facts=primary_facts,
            allow_descriptive_baseline_conclusion=descriptive_baseline,
        )
        if fills and updated != scaffold:
            scaffold = updated
            applied_fills.extend(dict(item) for item in fills)
            changed_sections.append("abstract")

    if not applied_fills:
        return None

    unique_sections = tuple(dict.fromkeys(changed_sections))
    prior_row = receipt.get("host_fallback")
    row = dict(prior_row) if isinstance(prior_row, Mapping) else {}
    row["fills"] = applied_fills
    receipt["host_fallback"] = row
    start = len(findings)
    candidate = _with_scaffold(current, scaffold)
    try:
        require_preserved_section_tokens(current.scaffold, scaffold, unique_sections)
        checked = _check_candidate(candidate, bind, findings, start, binding, context)
        next_errors, next_feedback = _repair_targets(candidate, checked, section_errors)
    except EvidenceEnforcementError as exc:
        row.update(
            status="rejected",
            codes=_codes({"manuscript": (str(exc),)}) or ["MANUSCRIPT_AUDIT_NON_REPAIRABLE"],
        )
        _discard_candidate_findings(findings, start)
        if require_full_resolution:
            return None
        raise

    non_filter_prior = tuple(item for item in prior_feedback if item.code not in FILTER_FINDING_CODES)
    non_filter_next = tuple(item for item in next_feedback if item.code not in FILTER_FINDING_CODES)
    regressions = manuscript_repair_regressions(non_filter_prior, non_filter_next)
    unresolved_coverage = any(
        finding.detail["repair_facts"] for finding in _coverage_findings(checked)
    )
    if (
        getattr(checked, "filter_feedback", ())
        or regressions
        or unresolved_coverage
        or (require_full_resolution and next_errors)
    ):
        row.update(status="rejected", regressions=[item.as_dict() for item in regressions])
        _discard_candidate_findings(findings, start)
        return None

    row.update(
        status="pass",
        numeric_checks="pass",
        evidence_checks="pass",
        output_sha256=hashlib.sha256(scaffold.encode()).hexdigest(),
        output_bound_sha256=hashlib.sha256(checked.bound.encode()).hexdigest(),
    )
    if next_feedback:
        row["remaining_findings"] = [item.as_dict() for item in next_feedback]
    else:
        row.pop("remaining_findings", None)
    return candidate, checked, next_errors


def _host_question_repair(current, binding, bind, section_errors, findings, context, prior_feedback, receipt):
    slots = [
        {**fact, **{key: finding.detail[key] for key in ("step_id", "product_id", "outcome")}}
        for finding in _coverage_findings(binding) for fact in finding.detail["repair_facts"]
    ]
    scaffold, inserted = insert_question_fact_tokens(current.scaffold, slots)
    if not inserted:
        return None
    row = receipt["host_fallback"] = {"inserted": inserted}
    start = len(findings)
    candidate = _with_scaffold(current, scaffold)
    try:
        require_preserved_section_tokens(current.scaffold, scaffold, ("results",))
        checked = _check_candidate(candidate, bind, findings, start, binding, context)
        errors, feedback = _repair_targets(candidate, checked, section_errors)
    except EvidenceEnforcementError as exc:
        row.update(status="rejected", codes=_codes({"results": (str(exc),)}) or ["MANUSCRIPT_AUDIT_NON_REPAIRABLE"])
        _discard_candidate_findings(findings, start)
        raise
    regressions = manuscript_repair_regressions(prior_feedback, feedback)
    if (getattr(checked, "filter_feedback", ()) or regressions
            or any(finding.detail["repair_facts"] for finding in _coverage_findings(checked))):
        row.update(status="rejected", regressions=[item.as_dict() for item in regressions])
        _discard_candidate_findings(findings, start)
        raise EvidenceEnforcementError(
            "writer_question_part_uncovered: the host fallback failed final manuscript checks.",
            detail={"code": "writer_question_part_uncovered", "regressions": row["regressions"]},
        )
    row.update(status="pass", numeric_checks="pass", evidence_checks="pass",
               output_sha256=hashlib.sha256(scaffold.encode()).hexdigest(),
               output_bound_sha256=hashlib.sha256(checked.bound.encode()).hexdigest())
    if feedback:
        row["remaining_findings"] = [item.as_dict() for item in feedback]
    return candidate, checked, errors


def _with_scaffold(draft_obj: Any, scaffold: str) -> Any:
    """Return a shallow copy of a draft object (dataclass or stub) with updated scaffold."""
    if is_dataclass(draft_obj) and not isinstance(draft_obj, type):
        return replace(draft_obj, scaffold=scaffold)
    clone = copy.copy(draft_obj)
    clone.scaffold = scaffold
    return clone


def _host_recorded_definition_fallback(
    source_scaffold: str,
    current: Any,
    binding: Any,
    bind: Callable[[Any], Any],
    section_errors: Callable[[Any, Any], Mapping[str, tuple[str, ...]]],
    findings: list[Any],
    context: Any,
    evidence: Any,
    prior_feedback: Sequence[RepairFeedback],
    receipt: dict[str, Any],
) -> tuple[Any, Any, dict[str, tuple[str, ...]], tuple[RepairFeedback, ...]] | None:
    """Replace flagged definition paraphrases or contradictions with host dictionary prose."""

    if context is None:
        return None
    verified_ids = _verified_evidence_ids(current, evidence)
    def_findings = tuple(
        item
        for item in audit_recorded_definitions(
            source_scaffold,
            context,
            evidence=evidence,
            allowed_evidence_ids=verified_ids,
        )
        if item.code == DEFINITION_NOT_FROM_DICTIONARY
    )
    if not def_findings:
        return None
    updated_scaffold, fills, _changed_sections = apply_host_recorded_definition_repairs(
        source_scaffold,
        context=context,
        findings=def_findings,
        allowed_evidence_ids=verified_ids,
        evidence=evidence,
        only_kinds=("paraphrase", "contradiction", "positive_only_diagnosis"),
    )
    if not fills or updated_scaffold == source_scaffold:
        return None

    prior_row = receipt.get("host_fallback")
    row = dict(prior_row) if isinstance(prior_row, Mapping) else {}
    existing_fills = list(row.get("fills") or ())
    existing_fills.extend(dict(item) for item in fills)
    row["fills"] = existing_fills
    receipt["host_fallback"] = row

    start = len(findings)
    candidate = _with_scaffold(current, updated_scaffold)
    try:
        checked = _check_candidate(
            candidate,
            bind,
            findings,
            start,
            binding,
            context,
            evidence=evidence,
            allow_definition_numeric_shift=True,
        )
        next_errors, next_feedback = _repair_targets(candidate, checked, section_errors)
    except EvidenceEnforcementError as exc:
        row.update(
            status="rejected",
            codes=_codes({"manuscript": (str(exc),)}) or [DEFINITION_NOT_FROM_DICTIONARY],
        )
        _discard_candidate_findings(findings, start)
        return None

    non_filter_prior = tuple(
        item
        for item in prior_feedback
        if item.code not in FILTER_FINDING_CODES and item.code != DEFINITION_NOT_FROM_DICTIONARY
    )
    non_filter_next = tuple(item for item in next_feedback if item.code not in FILTER_FINDING_CODES)
    regressions = manuscript_repair_regressions(non_filter_prior, non_filter_next)
    if getattr(checked, "filter_feedback", ()) or regressions:
        row.update(status="rejected", regressions=[item.as_dict() for item in regressions])
        _discard_candidate_findings(findings, start)
        return None

    row.update(
        status="pass",
        numeric_checks="pass",
        evidence_checks="pass",
        output_sha256=hashlib.sha256(updated_scaffold.encode()).hexdigest(),
        output_bound_sha256=hashlib.sha256(checked.bound.encode()).hexdigest(),
    )
    if next_feedback:
        row["remaining_findings"] = [item.as_dict() for item in next_feedback]
    else:
        row.pop("remaining_findings", None)
    return candidate, checked, next_errors, next_feedback


_REAUDITED_ERROR_VALIDATORS = frozenset(
    {
        "manuscript_quality",
        "critic_agent",
        "writer_question_coverage",
        "manuscript_result_sufficiency",
        "manuscript_literature",
        "manuscript_provenance",
        "manuscript_reader_labels",
        "manuscript_numeric_auditor",
        "evidence_bound_writer",
    }
)
_HARD_AUTHORITY_STOP_CODES = frozenset(
    {
        "MANUSCRIPT_REPAIR_AUTHORITY_CHANGED",
        LOSS_STOP,
        DEFINITION_NOT_FROM_DICTIONARY,
    }
)


def _prune_superseded_findings(findings: list[Any], start: int, boundary: int) -> None:
    """Drop stale pre-convergence error findings replaced by a fresh full re-audit.

    Always preserves ``FILTER_FINDING_CODES`` audit history and all warning/info
    findings.
    """

    if boundary <= start:
        return
    kept_prefix = [
        finding
        for finding in findings[start:boundary]
        if (finding.detail or {}).get("reason_code") in FILTER_FINDING_CODES
        or getattr(finding, "severity", None) != "error"
        or getattr(finding, "validator", None) not in _REAUDITED_ERROR_VALIDATORS
    ]
    findings[start:boundary] = kept_prefix


def _has_hard_authority_rejection(last_rejection: Sequence[RepairFeedback]) -> bool:
    return any(item.code in _HARD_AUTHORITY_STOP_CODES for item in last_rejection)


def _bound_disk_is_stale(run_dir: Path | None, binding: Any) -> bool:
    if run_dir is None:
        return False
    bound_path = getattr(binding, "bound_path", None)
    if bound_path is None or not Path(bound_path).is_file():
        return False
    try:
        return Path(bound_path).read_text(encoding="utf-8") != str(getattr(binding, "bound", "") or "")
    except OSError:
        return False


def _required_refill_sections(errors: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    primary_coverage = "MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE"
    eligible = {
        "abstract": {REQUIRED_SECTION_INCOMPLETE, "MANUSCRIPT_SECTION_MISSING", "MANUSCRIPT_ABSTRACT_LABEL_MISSING_OR_EMPTY",
                     "MANUSCRIPT_ABSTRACT_CONCLUSION_DUPLICATES_RESULTS", "MANUSCRIPT_CONCLUSION_WITHOUT_INTERPRETATION",
                     "MANUSCRIPT_SECTION_TRUNCATED", primary_coverage},
        "results": {REQUIRED_SECTION_INCOMPLETE, primary_coverage},
        "conclusion": {REQUIRED_SECTION_INCOMPLETE, "MANUSCRIPT_CONCLUSION_WITHOUT_INTERPRETATION"},
    }
    return tuple(section for section, codes in eligible.items()
                 if codes.intersection(_codes({section: errors.get(section, ())})))


def _host_post_exhaustion_convergence(
    *,
    current: Any,
    binding: Any,
    bind: Callable[[Any], Any],
    section_errors: Callable[[Any, Any], Mapping[str, tuple[str, ...]]],
    findings: list[Any],
    start: int,
    run_dir: Path | None,
    context: Any,
    evidence: Any,
    errors: Mapping[str, Sequence[str]],
    prior_feedback: Sequence[RepairFeedback],
    receipt: dict[str, Any],
    initial_rejected_sentences: Sequence[str] = (),
    initial_def_findings: Sequence[Any] = (),
) -> tuple[Any, Any, dict[str, tuple[str, ...]], tuple[RepairFeedback, ...], tuple[RepairFeedback, ...]] | None:
    """Deterministic post-exhaustion convergence steps (a)-(e).

    (a) Delete sentences that failed unchanged evidence/numeric binding
        (unsupported scientific claims or unbindable numbers).
    (b) Replace/remove non-dictionary definitions (U22 tools) and replace or
        delete an adjustment-set conflict sentence.
    (c) Deduplicate verbatim repeated prose and repeated standalone claim tokens
        across reader sections.
    (d) Fill removed required Abstract labels / subsections / sections with
        evidence-bound host prose or explicit researcher placeholders.
    (e) Re-run the FULL unchanged binding, numeric, definition, and quality
        audit on the converged scaffold.
    """

    from .manuscript_draft_delivery import forward_action_for_delivery_stop
    from .manuscript_host_convergence import (
        deduplicate_repeated_sentences,
        delete_failed_binding_sentences,
        fill_removed_required_slots_for_bind,
        repair_adjustment_set_conflict,
        repair_non_dictionary_definitions,
    )

    working_scaffold = str(
        (getattr(binding, "repair_scaffold", None) if binding is not None else None)
        or current.scaffold
        or ""
    )
    verified_ids = _verified_evidence_ids(current, evidence)
    primary_facts = tuple(getattr(binding, "primary_result_facts", ()) or ()) if binding is not None else ()
    prior_filter_feedback = tuple(getattr(binding, "filter_feedback", ()) or ()) if binding is not None else ()
    had_filter_removals = bool(
        prior_filter_feedback or (getattr(binding, "filter_loss", ()) if binding is not None else ())
    )
    disk_stale = _bound_disk_is_stale(run_dir, binding) if binding is not None else False

    active_codes = set(_codes(errors)) | {item.code for item in prior_feedback}
    actions: list[dict[str, Any]] = []
    convergence_open_feedback: list[RepairFeedback] = []
    definition_repaired = False
    deduped_sections: set[str] = set()

    can_refill = hasattr(current, "host_refill_sections")
    refill_sections = _required_refill_sections(errors) if can_refill else ()
    for section in refill_sections:
        actions.append({"step": "d_fill_required_slot", "section": section, "action": "rebind_registered_results"})
    if had_filter_removals:
        actions.append({"step": "a_delete_failed_binding", "action": "retained_filtered_repair_scaffold"})
        for item in prior_filter_feedback:
            if item.code in (NUMERIC_REMOVAL, DEPENDENT_REMOVAL):
                convergence_open_feedback.append(
                    RepairFeedback(
                        "MANUSCRIPT_HOST_REMOVED_UNBINDABLE_NUMERIC",
                        item.path,
                        {"host_removed": True},
                    )
                )

    # Step (b-def): Replace or remove non-dictionary definitions with host U22 prose/placeholder
    # before raw claim deletion so non-dictionary definition sentences receive verbatim host
    # prose or an explicit researcher placeholder rather than silent deletion.
    if context is not None:
        working_scaffold, def_actions, def_open = repair_non_dictionary_definitions(
            working_scaffold,
            context=context,
            evidence=evidence,
            allowed_evidence_ids=verified_ids,
            allow_placeholder_fallback=True,
        )
        if def_actions:
            definition_repaired = True
            actions.extend(dict(item) for item in def_actions)
            convergence_open_feedback.extend(def_open)
    if initial_def_findings and not definition_repaired and had_filter_removals:
        # The offending non-dictionary definition sentence was removed together with its
        # unbindable number by the numeric filter; allow definition-claim shift on rebind.
        definition_repaired = True

    # Step (a): Delete unsupported scientific-claim sentences rejected by initial STRICT binding.
    if initial_rejected_sentences:
        working_scaffold, del_actions = delete_failed_binding_sentences(
            working_scaffold,
            [str(s) for s in initial_rejected_sentences],
            ops=_SENTENCE_EDITING,
        )
        if del_actions:
            actions.extend(dict(item) for item in del_actions)
            for item in del_actions:
                convergence_open_feedback.append(
                    RepairFeedback(
                        "MANUSCRIPT_HOST_REMOVED_UNSUPPORTED_CLAIM",
                        _section_owner(str(item.get("section") or "manuscript")),
                        {"host_removed": True},
                    )
                )

    # Step (b-adj): Adjustment-set conflict replacement or deletion.
    working_scaffold, adj_actions = repair_adjustment_set_conflict(
        working_scaffold,
        context=context,
        evidence=evidence,
        force="MANUSCRIPT_ADJUSTMENT_SET_CONFLICT" in active_codes,
        ops=_SENTENCE_EDITING,
    )
    actions.extend(dict(item) for item in adj_actions)

    # Step (c): Deduplicate repeated prose sentences and standalone claim tokens.
    working_scaffold, dedup_actions = deduplicate_repeated_sentences(
        working_scaffold, ops=_SENTENCE_EDITING
    )
    if dedup_actions:
        actions.extend(dict(item) for item in dedup_actions)
        for item in dedup_actions:
            sec = _section_owner(str(item.get("section") or "manuscript"))
            deduped_sections.add(sec)
            convergence_open_feedback.append(
                RepairFeedback(
                    "MANUSCRIPT_HOST_DEDUPLICATED_REPEATED_SENTENCE",
                    sec,
                    {"host_removed": True},
                )
            )

    # Step (d) pre-bind: Evidence-bound fills + unrestricted editorial placeholders.
    methods_msgs = tuple(errors.get("methods", ()))
    expected_baseline = extract_baseline_mentions_from_feedback(methods_msgs)
    if context is not None:
        for key, aliases in baseline_reporting_mentions(context).items():
            expected_baseline.setdefault(key, aliases)
    descriptive_baseline = _is_descriptive_baseline_study(
        working_scaffold,
        primary_result_facts=primary_facts,
        verified_ids=verified_ids,
        expected_baseline_mentions=expected_baseline,
    )
    working_scaffold, fill_actions, placeholder_feedback = fill_removed_required_slots_for_bind(
        working_scaffold,
        errors=errors,
        primary_result_facts=primary_facts,
        verified_ids=verified_ids,
        context=context,
        evidence=evidence,
        descriptive_baseline=descriptive_baseline,
    )
    actions.extend(dict(item) for item in fill_actions)

    needs_rebind = (
        binding is None
        or working_scaffold != str(current.scaffold or "")
        or had_filter_removals
        or bool(actions)
        or disk_stale
    )
    if not needs_rebind:
        return None

    # Step (e): Full unchanged re-audit. Bound repeated cleanup independently of
    # the one-time refill attempt for each section with a newly exposed gap.
    conv_row: dict[str, Any] = {"actions": actions}
    receipt["host_convergence"] = conv_row

    candidate_scaffold = working_scaffold
    all_placeholder_feedback: list[RepairFeedback] = [
        *placeholder_feedback,
        *convergence_open_feedback,
    ]
    cleanup_retries = 3
    while True:
        conv_start = len(findings)
        candidate = _with_scaffold(current, candidate_scaffold)
        if refill_sections:
            candidate = replace(candidate, host_refill_sections=refill_sections)
        try:
            require_stale_citation_section_tokens(
                current.scaffold, candidate.scaffold, getattr(current, "unregistered_evidence", ()),
            )
            checked = _check_candidate(
                candidate,
                bind,
                findings,
                conv_start,
                binding,
                context,
                evidence=evidence,
                allow_definition_numeric_shift=definition_repaired,
                deduped_sections=deduped_sections,
                prior_host_evidence_removals=prior_filter_feedback,
            )
        except EvidenceEnforcementError as exc:
            _discard_candidate_findings(findings, conv_start)
            detail = exc.detail if isinstance(exc.detail, Mapping) else {}
            codes = _CODE.findall(str(exc)) or ["MANUSCRIPT_AUDIT_NON_REPAIRABLE"]
            # Protected-position loss stop or delivered registered-authority mutation
            # must always fail closed immediately without retry.
            if detail.get("code") == LOSS_STOP or LOSS_STOP in codes:
                conv_row.update(
                    status="rejected",
                    codes=[LOSS_STOP],
                    stop_reason="binding_filter_loss_stop",
                    forward_action=forward_action_for_delivery_stop(
                        "binding_filter_loss_stop", (LOSS_STOP,)
                    ),
                )
                return None
            if "MANUSCRIPT_REPAIR_AUTHORITY_CHANGED" in codes:
                conv_row.update(
                    status="rejected",
                    codes=codes,
                    stop_reason="repair_authority_changed",
                    forward_action=forward_action_for_delivery_stop(
                        "repair_authority_changed", codes
                    ),
                )
                return None
            rejected_sentences = (
                *(detail.get("removed_sentences") or ()),
                *(detail.get("unsupported_scientific_claim_sentences") or ()),
            )
            if rejected_sentences and cleanup_retries:
                pruned, del_actions = delete_failed_binding_sentences(
                    candidate_scaffold,
                    [str(s) for s in rejected_sentences],
                    ops=_SENTENCE_EDITING,
                )
                if del_actions and pruned != candidate_scaffold:
                    actions.extend(dict(item) for item in del_actions)
                    for item in del_actions:
                        all_placeholder_feedback.append(
                            RepairFeedback(
                                "MANUSCRIPT_HOST_REMOVED_UNSUPPORTED_CLAIM",
                                _section_owner(str(item.get("section") or "manuscript")),
                                {"host_removed": True},
                            )
                        )
                    pruned, extra_fills, extra_ph = fill_removed_required_slots_for_bind(
                        pruned,
                        errors=errors,
                        primary_result_facts=primary_facts,
                        verified_ids=verified_ids,
                        context=context,
                        evidence=evidence,
                        descriptive_baseline=descriptive_baseline,
                    )
                    actions.extend(dict(item) for item in extra_fills)
                    all_placeholder_feedback.extend(extra_ph)
                    candidate_scaffold = pruned
                    cleanup_retries -= 1
                    continue
            if (
                DEFINITION_NOT_FROM_DICTIONARY in codes
                and context is not None
                and cleanup_retries
            ):
                repaired_def, def_actions, def_open = repair_non_dictionary_definitions(
                    candidate_scaffold,
                    context=context,
                    evidence=evidence,
                    allowed_evidence_ids=verified_ids,
                    allow_placeholder_fallback=True,
                )
                if def_actions and repaired_def != candidate_scaffold:
                    definition_repaired = True
                    actions.extend(dict(item) for item in def_actions)
                    all_placeholder_feedback.extend(def_open)
                    candidate_scaffold = repaired_def
                    cleanup_retries -= 1
                    continue
            reason = (
                "definition_not_from_dictionary"
                if DEFINITION_NOT_FROM_DICTIONARY in codes
                else "host_convergence_integrity_stop"
            )
            conv_row.update(
                status="rejected",
                codes=codes,
                stop_reason=reason,
                forward_action=forward_action_for_delivery_stop(reason, codes),
            )
            return None

        if getattr(checked, "filter_feedback", ()):
            _discard_candidate_findings(findings, conv_start)
            next_repair = getattr(checked, "repair_scaffold", None)
            if next_repair and next_repair != candidate_scaffold and cleanup_retries:
                actions.append(
                    {"step": "a_delete_failed_binding", "action": "deleted_remaining_unbindable_sentences"}
                )
                for item in getattr(checked, "filter_feedback", ()):
                    if item.code in (NUMERIC_REMOVAL, DEPENDENT_REMOVAL):
                        all_placeholder_feedback.append(
                            RepairFeedback(
                                "MANUSCRIPT_HOST_REMOVED_UNBINDABLE_NUMERIC",
                                item.path,
                                {"host_removed": True},
                            )
                        )
                next_repair, extra_dedup = deduplicate_repeated_sentences(
                    next_repair, ops=_SENTENCE_EDITING
                )
                if extra_dedup:
                    actions.extend(dict(item) for item in extra_dedup)
                    for item in extra_dedup:
                        sec = _section_owner(str(item.get("section") or "manuscript"))
                        deduped_sections.add(sec)
                        all_placeholder_feedback.append(
                            RepairFeedback(
                                "MANUSCRIPT_HOST_DEDUPLICATED_REPEATED_SENTENCE",
                                sec,
                                {"host_removed": True},
                            )
                        )
                next_repair, extra_fills, extra_ph = fill_removed_required_slots_for_bind(
                    next_repair,
                    errors=errors,
                    primary_result_facts=primary_facts,
                    verified_ids=verified_ids,
                    context=context,
                    evidence=evidence,
                    descriptive_baseline=descriptive_baseline,
                )
                actions.extend(dict(item) for item in extra_fills)
                all_placeholder_feedback.extend(extra_ph)
                candidate_scaffold = next_repair
                cleanup_retries -= 1
                continue
            conv_row.update(
                status="rejected",
                stop_reason="binding_filter_removals_present",
                forward_action=forward_action_for_delivery_stop("binding_filter_removals_present"),
            )
            return None

        if getattr(checked, "untraced_numerics", ()):
            _discard_candidate_findings(findings, conv_start)
            conv_row.update(
                status="rejected",
                stop_reason="untraced_numerics_present",
                forward_action=forward_action_for_delivery_stop("untraced_numerics_present"),
            )
            return None

        next_errors, next_feedback = _repair_targets(candidate, checked, section_errors)
        if cleanup_retries and "MANUSCRIPT_REPEATED_SENTENCE" in _codes(next_errors):
            re_deduped, extra_dedup = deduplicate_repeated_sentences(
                candidate_scaffold, ops=_SENTENCE_EDITING
            )
            if extra_dedup and re_deduped != candidate_scaffold:
                _discard_candidate_findings(findings, conv_start)
                actions.extend(dict(item) for item in extra_dedup)
                for item in extra_dedup:
                    sec = _section_owner(str(item.get("section") or "manuscript"))
                    deduped_sections.add(sec)
                    all_placeholder_feedback.append(
                        RepairFeedback(
                            "MANUSCRIPT_HOST_DEDUPLICATED_REPEATED_SENTENCE",
                            sec,
                            {"host_removed": True},
                        )
                    )
                candidate_scaffold = re_deduped
                cleanup_retries -= 1
                continue

        # A clean bind after sentence removal can expose a gap for the first time.
        remaining_refill_sections = _required_refill_sections(next_errors) if can_refill else ()
        new_refill_sections = tuple(section for section in remaining_refill_sections if section not in refill_sections)
        if new_refill_sections:
            _discard_candidate_findings(findings, conv_start)
            binding = checked
            refill_sections += new_refill_sections
            actions.extend(
                {"step": "d_fill_required_slot", "section": section, "action": "rebind_registered_results"}
                for section in new_refill_sections
            )
            continue

        _prune_superseded_findings(findings, start, conv_start)
        _accept_binding(findings, checked)
        conv_row.update(
            status="converged",
            numeric_checks="pass",
            evidence_checks="pass",
            output_sha256=hashlib.sha256(candidate.scaffold.encode()).hexdigest(),
            output_bound_sha256=hashlib.sha256(checked.bound.encode()).hexdigest(),
        )
        if next_feedback:
            conv_row["remaining_findings"] = [item.as_dict() for item in next_feedback]
        deduped_placeholders: list[RepairFeedback] = []
        seen_placeholders: set[tuple[str, str, str]] = set()
        for item in all_placeholder_feedback:
            key = (item.code, item.path, json.dumps(dict(item.facts), sort_keys=True, default=str))
            if key not in seen_placeholders:
                seen_placeholders.add(key)
                deduped_placeholders.append(item)
        return (
            candidate,
            checked,
            next_errors,
            next_feedback,
            tuple(deduped_placeholders),
        )


def _merge_definition_errors(
    errors: dict[str, tuple[str, ...]],
    prior_feedback: tuple[RepairFeedback, ...],
    def_findings: Sequence[Any],
) -> tuple[dict[str, tuple[str, ...]], tuple[RepairFeedback, ...]]:
    merged_errors = dict(errors)
    merged_feedback = list(prior_feedback)
    for finding in def_findings:
        if finding.code != DEFINITION_NOT_FROM_DICTIONARY:
            continue
        msg = format_definition_repair_instruction(finding)
        existing = merged_errors.get(finding.section, ())
        if msg not in existing:
            merged_errors[finding.section] = (*existing, msg)
        fb = RepairFeedback(
            DEFINITION_NOT_FROM_DICTIONARY,
            finding.section,
            {"reason": finding.reason, "concept": finding.concept_name},
        )
        if fb not in merged_feedback:
            merged_feedback.append(fb)
    return merged_errors, tuple(merged_feedback)


def _repairable_initial_rejection(
    scaffold: str, detail: Mapping[str, Any], rejected: Sequence[str], definition_keys: set[str],
) -> bool:
    """Retry typed STRICT rejections of verified definitions or tentative background."""
    if (
        not rejected
        or set(detail["reason_codes"]) - {NUMERIC_REMOVAL, UNSUPPORTED_RESULT_CLAIM}
        or set(detail) - {
            "reason_codes", "stop_reason", "forward_action",
            "removed_sentences", "unsupported_scientific_claim_sentences",
        }
    ):
        return False
    abstract = next((block for section, block in _section_blocks(scaffold) if section == "abstract"), "")
    repairable = set(definition_keys)
    for span in sentence_spans(abstract, inline_sections=True):
        raw = abstract[span.start:span.end]
        if (
            span.section == "introduction"  # The Abstract Background label maps to this owner.
            and _BACKGROUND_UNCERTAINTY.match(raw)
            and not _SCIENTIFIC_ASSERTION.search(raw)
        ):
            repairable.add(span.key)
    rejected_keys = {sentence_key(sentence) for sentence in rejected}
    if not rejected_keys <= repairable:
        return False
    # The same text can also occur in a protected result position.
    return not any(
        span.section in {"results", "conclusion"} and span.key in rejected_keys
        and span.key not in definition_keys
        for span in sentence_spans(scaffold, inline_sections=True, include_structural=True)
    )


def _text_integrity_targets(scaffold, detail, project_text):
    """Resolve typed excerpts to exact editable Writer sentences."""
    codes = set(detail.get("reason_codes", ()))
    if not codes or codes - _TEXT_REPAIR_CODES or set(detail) - {
        "reason_codes", "stop_reason", "forward_action", "removed_sentences",
        "unsupported_scientific_claim_sentences", "text_integrity_sentences", "integrity_findings",
    }:
        return ()

    def key(sentence):
        return re.sub(r"^(?:#{1,6}|>|[-*])\s+", "", sentence_key(sentence))

    def projected_key(sentence):
        return key(project_text(sentence)) if project_text is not None else key(sentence)

    wanted = {}
    exact_excerpts = detail.get("text_integrity_sentences") or {}
    for code, excerpts in (
        *exact_excerpts.items(),
        (UNSUPPORTED_RESULT_CLAIM, detail.get("unsupported_scientific_claim_sentences") or ()),
        (NUMERIC_PROVENANCE_FAILED if NUMERIC_PROVENANCE_FAILED in codes else UNSUPPORTED_RESULT_CLAIM,
         detail.get("removed_sentences") or ()),
    ):
        if code not in codes:
            continue
        for excerpt in excerpts:
            # Result authority takes precedence when the same sentence also leaks a label.
            wanted[key(excerpt)] = code
    found = set()
    targets = []
    for span in sentence_spans(scaffold, include_structural=True):
        raw = scaffold[span.start:span.end]
        matched = {key(raw), projected_key(raw)} & wanted.keys()
        if not matched:
            continue
        if re.search(r"\{(?:claim|question_fact):|\[\^claim_", raw):
            return ()
        code = min((wanted[item] for item in matched), key=lambda item: (item in _LABEL_REPAIR_CODES, item))
        targets.append((span, code))
        found.update(matched)
    return tuple(targets) if found == wanted.keys() else ()


def _apply_text_integrity_repair(scaffold, targets, decisions, allowed_refs):
    """Replace exact rejected spans with registered claim tokens or delete them."""
    by_index = {decision.index: decision for decision in coerce_writer_repair_decisions(decisions)}
    if len(decisions) != len(targets) or set(by_index) != set(range(len(targets))):
        raise ValueError("Each rejected result requires one Writer decision.")
    edits = []
    drops = []
    for index, (span, code) in enumerate(targets):
        decision = by_index[index]
        if decision.action == "drop":
            drops.append((span, code))
        elif (decision.action == "claim" and code in _CLAIM_REPAIR_CODES
              and decision.claim_ref in allowed_refs and not span.structural):
            edits.append((span.start, span.end, "\n\n{claim:" + decision.claim_ref + "}\n\n"))
        elif decision.action == "rephrase" and code in _LABEL_REPAIR_CODES and not span.structural:
            replacement = decision.replacement.strip()
            if (
                re.search(r"[\d%{}\[\]<>\\|#`_*\r\n]", replacement)
                or _SCIENTIFIC_ASSERTION.search(replacement)
                or len(sentence_spans(replacement)) != 1
            ):
                raise ValueError("Reader-label repair requires plain nonnumeric clinical prose.")
            original = scaffold[span.start:span.end]
            citations = tuple(match[0] for match in SENTENCE_CITATIONS_RE.finditer(original))
            edits.append((span.start, span.end, " ".join((replacement, *citations))))
        else:
            raise ValueError("Writer decision does not match the sentence finding.")
    edits.extend((edit.start, edit.end, edit.replacement)
                 for edit in sentence_deletion_edits(scaffold, [span for span, _ in drops]))
    for start, end, replacement in sorted(edits, reverse=True):
        scaffold = scaffold[:start] + replacement + scaffold[end:]
    return scaffold, tuple(drops)


def _text_integrity_removals(scaffold, targets):
    return tuple(
        RepairFeedback(RESULT_CLAIM_REMOVED, _section_owner(span.section), {
            "host_removed": True,
            "excerpt_hash": editorial_excerpt_hash((str(span.start), scaffold[span.start:span.end])),
            "reason_code": code,
            "claim_kind": (
                "reader terminology" if code in _LABEL_REPAIR_CODES else
                "clinical recommendation" if code == CLINICAL_RECOMMENDATION else
                "causal interpretation" if code == CAUSAL_ASSOCIATIONAL_CLAIM else
                "numeric result" if re.search(r"\d|%", AUDIT_SENTENCE_CITATIONS_RE.sub(
                    "", scaffold[span.start:span.end],
                )) else "qualitative result"
            ),
        })
        for span, code in targets
    )


def _previous_result_removals(scaffold, evidence):
    """Carry forward removed-claim items only for the same verified Writer body."""
    from .manuscript_provenance import verified_evidence_json

    records = getattr(evidence, "records", None)
    if not callable(records):
        return ()
    record = next((
        record for record in reversed(records())
        if record.evidence_id == "manuscript_audit_repair"
        or (record.metadata or {}).get("resume_supersedes") == "manuscript_audit_repair"
    ), None)
    if record is None:
        return ()
    try:
        receipt = verified_evidence_json(evidence, record.evidence_id, expected_kind="log", expected_producer="pipeline")
    except (RuntimeError, ValueError, OSError):
        return ()
    delivered = receipt.get("delivered_with_open_items") or {}
    if delivered.get("result_cleanup_scaffold_sha256") != hashlib.sha256(scaffold.encode()).hexdigest():
        return ()
    return tuple(
        RepairFeedback(RESULT_CLAIM_REMOVED, item["section"], {
            "host_removed": True, "claim_kind": item["slot"], "excerpt_hash": item.get("excerpt_hash"),
            "reason_code": item["reason_code"],
        })
        for item in delivered.get("items", ())
        if item.get("code") == RESULT_CLAIM_REMOVED and item.get("slot")
        and item.get("reason_code") in _TEXT_REPAIR_CODES
    )


def run_manuscript_audit_repair(
    *, draft: Callable[[Any], Any], bind: Callable[[Any], Any],
    section_errors: Callable[[Any, Any], Mapping[str, tuple[str, ...]]],
    findings: list[Any], run_dir: Path | None, evidence: Any, skip_repair: bool = False,
    context: Any = None,
    write_editorial_body: Callable[[Any, str], None] | None = None,
    repair_text: Callable | None = None,
    project_text: Callable[[str], str] | None = None,
) -> tuple[Any, Any]:
    """Repair section-owned findings and persist diagnostics only for terminal stops."""
    from .manuscript_draft_delivery import (
        confirmed_plan_review_items, is_delivered_with_open_items,
        maybe_deliver_editorial_draft, persist_integrity_error,
    )

    repair = BoundedRepair()
    candidate = None
    binding = None
    audit_start = finding_start = len(findings)

    def checked_bind(current):
        nonlocal candidate, binding, finding_start
        candidate, binding, finding_start = current, None, len(findings)
        binding = bind(current)
        return binding

    try:
        plan_items = confirmed_plan_review_items(evidence) if not skip_repair else ()
        current, binding = _run_manuscript_audit_repair(
            draft=draft, bind=checked_bind, section_errors=section_errors, findings=findings,
            run_dir=run_dir, evidence=evidence, skip_repair=skip_repair, context=context, repair=repair,
            write_editorial_body=write_editorial_body,
            repair_text=repair_text, project_text=project_text,
        )
        if plan_items and not is_delivered_with_open_items(run_dir, binding.bound):
            delivered, binding = maybe_deliver_editorial_draft(
                current=current, binding=binding, prior_feedback=(), last_rejection=(),
                findings=findings, start=audit_start, run_dir=run_dir, evidence=evidence,
                receipt=repair.receipt, context=context, write_body=write_editorial_body,
                delivered_authority_changed=(
                    (repair.receipt.get("host_convergence") or {}).get("stop_reason")
                    == "repair_authority_changed"
                ),
            )
            if not delivered:
                raise EvidenceEnforcementError(
                    "The partial plan's manuscript could not be delivered with its open items.",
                    detail={"stop_reason": repair.receipt.get("stop_reason"),
                            "forward_action": repair.receipt.get("forward_action")},
                )
        return current, binding
    except EvidenceEnforcementError as exc:
        body = getattr(exc, "blocked_body", None) or blocked_body_for_binding(binding)
        if body is None and candidate is not None:
            body = BlockedBody(candidate.scaffold, "writer_scaffold")
        diagnostics = integrity_diagnostics(
            body.text if body else "", exc.detail,
            label_findings=getattr(binding, "reader_label_findings", ()),
            audit_findings=findings[finding_start:],
        )
        persist_integrity_error(
            exc, run_dir=run_dir, evidence=evidence, receipt=repair.receipt,
            body=body, diagnostics=diagnostics,
        )
        raise


def _run_manuscript_audit_repair(
    *, draft, bind, section_errors, findings, run_dir, evidence, skip_repair, context,
    repair: BoundedRepair, write_editorial_body, repair_text, project_text,
):
    from .manuscript_draft_delivery import maybe_deliver_editorial_draft
    from .manuscript_finding_classes import ADVISORY_STYLE_CODES

    deliver_editorial_draft = partial(maybe_deliver_editorial_draft, write_body=write_editorial_body)
    start = len(findings)
    receipt = repair.receipt
    receipt.update(schema_version="easyicu.manuscript_audit_repair/1", status="not_needed")
    current = draft(None)

    if not skip_repair and getattr(current, "writer_failure", None) and current.host_refill_sections:
        binding = bind(current)
        receipt["status"] = "writer_failed"
        delivered, binding = deliver_editorial_draft(
            current=current, binding=binding, prior_feedback=(), last_rejection=(),
            findings=findings, start=start, run_dir=run_dir, evidence=evidence,
            receipt=receipt, context=context,
        )
        if not delivered:
            _persist(run_dir, evidence, receipt)
        return current, binding

    persistent_open_feedback = (
        _previous_result_removals(current.scaffold, evidence)
        if repair_text is not None and not skip_repair else ()
    )
    initial_dict_findings: tuple[Any, ...] = ()
    if not skip_repair and context is not None and not getattr(current, "writer_error_message", None):
        initial_verified_ids = _verified_evidence_ids(current, evidence)
        initial_def_findings = audit_recorded_definitions(
            current.scaffold,
            context,
            evidence=evidence,
            allowed_evidence_ids=initial_verified_ids,
        )
        absent_findings = tuple(f for f in initial_def_findings if f.kind == "absent_from_dictionary")
        initial_dict_findings = tuple(f for f in initial_def_findings if f.kind != "absent_from_dictionary")
        if absent_findings:
            cleaned_scaffold, absent_receipts, _ = apply_host_recorded_definition_repairs(
                current.scaffold,
                context=context,
                findings=absent_findings,
                allowed_evidence_ids=initial_verified_ids,
                evidence=evidence,
                only_kinds=("absent_from_dictionary",),
            )
            if absent_receipts and cleaned_scaffold != current.scaffold:
                current = _with_scaffold(current, cleaned_scaffold)
                persistent_open_feedback += tuple(
                    RepairFeedback(
                        DEFINITION_ABSENT_FROM_DICTIONARY,
                        f.section,
                        {"concept": f.concept_name, "placeholder_inserted": True},
                    )
                    for f in absent_findings
                )
                receipt["host_definition_actions"] = [dict(item) for item in absent_receipts]

    pre_filter_scaffold = current.scaffold
    binding = None
    initial_converged = None
    initial_section_tokens_exc: EvidenceEnforcementError | None = None
    initial_bind_start = len(findings)
    try:
        binding = bind(current)
    except EvidenceEnforcementError as initial_bind_exc:
        from .manuscript_draft_delivery import forward_action_for_delivery_stop

        init_detail = initial_bind_exc.detail if isinstance(initial_bind_exc.detail, Mapping) else {}
        text_targets = (
            _text_integrity_targets(current.scaffold, init_detail, project_text)
            if repair_text is not None and not skip_repair else ()
        )
        repairable_initial = tuple(f for f in initial_dict_findings if f.required_sentence)
        initial_rejected_claims = tuple(
            str(sentence).strip()
            for sentence in (
                *(init_detail.get("removed_sentences") or ()),
                *(init_detail.get("unsupported_scientific_claim_sentences") or ()),
            )
            if str(sentence).strip()
        )
        definition_keys = {sentence_key(f.offending_sentence) for f in repairable_initial}
        matches_def_only = bool(initial_rejected_claims) and all(
            sentence_key(sentence) in definition_keys for sentence in initial_rejected_claims
        )
        reason_codes = set(init_detail.get("reason_codes") or ())
        numeric_mismatches = reason_codes == {NUMERIC_REMOVAL} and bool(init_detail.get("numeric_mismatches"))
        repairable_legacy = bool(reason_codes) and _repairable_initial_rejection(
            current.scaffold, init_detail, initial_rejected_claims, definition_keys,
        )
        if matches_def_only or repairable_legacy:
            text_targets = ()
        if text_targets:
            _discard_candidate_findings(findings, initial_bind_start)
        if reason_codes and not text_targets and not numeric_mismatches and not repairable_legacy:
            receipt.update(
                status="non_repairable", remaining_codes=init_detail["reason_codes"],
            )
            raise
        if init_detail.get("code") == LOSS_STOP:
            receipt.update(
                status="non_repairable",
                remaining_codes=[LOSS_STOP],
                binding_filter_stop=dict(init_detail),
                stop_reason="binding_filter_loss_stop",
                forward_action=forward_action_for_delivery_stop(
                    "binding_filter_loss_stop", (LOSS_STOP,)
                ),
            )
            _persist(run_dir, evidence, receipt)
            raise
        if (
            skip_repair
            or init_detail.get("tbd_sentences")
            or init_detail.get("missing_scientific_claim_ids")
            or (not matches_def_only and not initial_rejected_claims and not numeric_mismatches and not text_targets)
        ):
            raise
        # Initial STRICT binding rejected unsupported scientific-claim sentences and/or a
        # writer definition paraphrase/contradiction; run bounded repair with explicit
        # delete-not-rewrite / dictionary feedback, then fall back to deterministic host
        # convergence (steps a-e) if LLM repair exhausts.
        init_errors: dict[str, tuple[str, ...]] = {}
        init_feedback_list: list[RepairFeedback] = []
        if repairable_initial:
            init_errors, merged_fb = _merge_definition_errors(init_errors, (), repairable_initial)
            init_feedback_list.extend(merged_fb)
        init_def_sections = {f.section for f in repairable_initial}
        if text_targets:
            init_feedback_list.extend(
                RepairFeedback(code, _section_owner(span.section)) for span, code in text_targets
            )
        elif initial_rejected_claims or numeric_mismatches:
            scoped_init = _scope_evidence_enforcement_rejections(
                current.scaffold,
                ["MANUSCRIPT_AUDIT_NON_REPAIRABLE"],
                init_detail,
                str(initial_bind_exc),
            )
            for item in scoped_init:
                if item not in init_feedback_list:
                    init_feedback_list.append(item)
                target_sec = item.path if item.path in _SECTION_ORDER else "abstract"
                msg = _format_rejection_feedback_instruction(item)
                if msg and msg not in init_errors.get(target_sec, ()):
                    init_errors[target_sec] = (*init_errors.get(target_sec, ()), msg)
        init_feedback = tuple(init_feedback_list)
        init_last_rejection: tuple[RepairFeedback, ...] = ()
        init_llm_stopped = False
        provider_unavailable = False
        while binding is None and (repair.available or text_targets):
            if text_targets and (provider_unavailable or not repair.available
                                 or len(receipt["attempts"]) >= _TEXT_REPAIR_ROUNDS):
                cleaned = delete_spans(current.scaffold, [span for span, _ in text_targets])
                if len(cleaned) >= len(current.scaffold):
                    raise initial_bind_exc
                candidate = _with_scaffold(current, cleaned)
                persistent_open_feedback += _text_integrity_removals(current.scaffold, text_targets)
                attempt_start = len(findings)
                try:
                    binding = _check_candidate(candidate, bind, findings, attempt_start, None, context, evidence=evidence)
                except EvidenceEnforcementError as exc:
                    _discard_candidate_findings(findings, attempt_start)
                    text_targets = _text_integrity_targets(cleaned, exc.detail or {}, project_text)
                    if not text_targets:
                        raise
                current = candidate
                pre_filter_scaffold = cleaned
                continue
            req = dict(init_errors)
            for item in init_last_rejection:
                keys = (item.path,) if item.path in req else tuple(req)
                formatted = _format_rejection_feedback_instruction(item)
                if formatted:
                    for key in keys:
                        if formatted not in req.get(key, ()):
                            req[key] = (*req.get(key, ()), formatted)
            row = repair.begin(
                (*init_feedback, *init_last_rejection),
                section_keys=list(dict.fromkeys(item.path for item in init_feedback)) if text_targets else list(req),
                audit_codes=sorted({code for _, code in text_targets}) if text_targets else _codes(req),
                input_sha256=hashlib.sha256(current.scaffold.encode()).hexdigest(),
                numeric_checks="pending",
                evidence_checks="pending",
            )
            receipt["status"] = "running"
            _persist(run_dir, evidence, receipt)
            attempt_start = len(findings)
            try:
                if text_targets:
                    sentences = tuple(current.scaffold[span.start:span.end] for span, _ in text_targets)
                    decision_result = repair_text(sentences, tuple(code for _, code in text_targets), init_feedback)
                    if decision_result is None:
                        repair.finish("rejected", findings=init_feedback, provider_unavailable=True)
                        provider_unavailable = True
                        continue
                    decisions, allowed_refs = decision_result
                    edited, dropped = _apply_text_integrity_repair(
                        current.scaffold, text_targets, decisions, allowed_refs,
                    )
                    candidate = _with_scaffold(current, edited)
                    checked = _check_candidate(candidate, bind, findings, attempt_start, None, context, evidence=evidence)
                    persistent_open_feedback += _text_integrity_removals(current.scaffold, dropped)
                    repair.finish("resolved", evidence_checks="pass", numeric_checks="pass")
                    current, binding = candidate, checked
                    pre_filter_scaffold = current.scaffold
                    receipt.update(status="pass", remaining_codes=[])
                    continue
                candidate = draft((current.scaffold, req))
                if candidate.writer_error_message:
                    init_last_rejection = (RepairFeedback("MANUSCRIPT_AUDIT_REPAIR_FAILED", "manuscript"),)
                    repair.finish("rejected", findings=init_last_rejection)
                else:
                    spliced, keys = splice_manuscript_sections(
                        current.scaffold, candidate.scaffold, tuple(req)
                    )
                    row["spliced_section_keys"] = keys
                    non_def_keys = tuple(k for k in req if k not in init_def_sections)
                    if non_def_keys:
                        require_preserved_section_tokens(current.scaffold, spliced, non_def_keys)
                    if spliced != candidate.scaffold:
                        candidate = _with_scaffold(candidate, spliced)
                    checked = _check_candidate(
                        candidate, bind, findings, attempt_start, None, context,
                        evidence=evidence, allow_definition_numeric_shift=bool(repairable_initial),
                    )
                    repair.finish(
                        "resolved",
                        findings=(),
                        numeric_checks="pass",
                        evidence_checks="pass",
                        output_sha256=hashlib.sha256(candidate.scaffold.encode()).hexdigest(),
                        output_bound_sha256=hashlib.sha256(checked.bound.encode()).hexdigest(),
                    )
                    current, binding = candidate, checked
                    pre_filter_scaffold = current.scaffold
                    row["status"] = "pass"
                    receipt.update(status="pass", remaining_codes=[])
            except ManuscriptSectionTruncatedError as exc:
                _discard_candidate_findings(findings, attempt_start)
                init_last_rejection = (
                    RepairFeedback(
                        "MANUSCRIPT_SECTION_TRUNCATED",
                        manuscript_section_key(exc.section_name),
                        {
                            "finish_reason": exc.finish_reason or "truncated_ending",
                            "max_tokens": exc.max_tokens,
                            "message": str(exc),
                        },
                    ),
                )
                repair.finish("rejected", findings=init_last_rejection, error_type=type(exc).__name__)
            except ManuscriptSectionContractError as exc:
                _discard_candidate_findings(findings, attempt_start)
                init_last_rejection = (
                    RepairFeedback(
                        "MANUSCRIPT_SUBSECTION_MISSING_OR_EMPTY",
                        manuscript_section_key(exc.section_name),
                        {"missing_subsections": list(exc.missing_subsections)},
                    ),
                )
                repair.finish("rejected", findings=init_last_rejection)
            except EvidenceEnforcementError as exc:
                _discard_candidate_findings(findings, attempt_start)
                if text_targets:
                    repair.finish("rejected", findings=init_feedback, error_type=type(exc).__name__)
                    _persist(run_dir, evidence, receipt)
                    continue
                exc_detail = dict(exc.detail or {})
                if "spliced_section_keys" in exc_detail:
                    row["spliced_section_keys"] = exc_detail.pop("spliced_section_keys")
                if exc_detail:
                    row["authority_failure"] = exc_detail
                codes = _CODE.findall(str(exc)) or [
                    DEFINITION_NOT_FROM_DICTIONARY if matches_def_only else "MANUSCRIPT_AUDIT_NON_REPAIRABLE"
                ]
                init_last_rejection = _scope_evidence_enforcement_rejections(
                    candidate.scaffold
                    if "candidate" in locals() and getattr(candidate, "scaffold", None)
                    else current.scaffold,
                    codes,
                    exc_detail,
                    str(exc),
                )
                if exc_detail.get("check") == "section_tokens":
                    repair.finish("hard_stop", findings=init_last_rejection, error_type=type(exc).__name__)
                    row.update(status="rejected", invariant_stop=True)
                    initial_section_tokens_exc = exc
                    init_llm_stopped = True
                    _persist(run_dir, evidence, receipt)
                    break
                repair.finish(
                    "rejected",
                    findings=init_last_rejection,
                    error_type=type(exc).__name__,
                )
            except ValueError as exc:
                if not text_targets:
                    raise
                _discard_candidate_findings(findings, attempt_start)
                repair.finish("rejected", findings=init_feedback, error_type=type(exc).__name__)
            _persist(run_dir, evidence, receipt)
        if binding is None:
            # First try U22 recorded-definition fallback alone when initial failure was
            # strictly a dictionary paraphrase/contradiction (keeps U22 pass-path exact).
            only_def_rejected = matches_def_only
            if only_def_rejected:
                fallback = _host_recorded_definition_fallback(
                    current.scaffold, current, None, bind, section_errors, findings,
                    context, evidence, init_feedback, receipt,
                )
                if fallback is not None:
                    current, binding, _next_errs, _next_fb = fallback
                    pre_filter_scaffold = current.scaffold
                    receipt.update(
                        status="pass" if not _next_errs else "exhausted",
                        remaining_codes=_remaining_codes(_next_errs, binding),
                    )
            if binding is None:
                initial_converged = _host_post_exhaustion_convergence(
                    current=current,
                    binding=None,
                    bind=bind,
                    section_errors=section_errors,
                    findings=findings,
                    start=start,
                    run_dir=run_dir,
                    context=context,
                    evidence=evidence,
                    errors=init_errors,
                    prior_feedback=init_feedback,
                    receipt=receipt,
                    initial_rejected_sentences=initial_rejected_claims,
                    initial_def_findings=initial_dict_findings,
                )
                if initial_converged is None:
                    conv_meta = receipt.get("host_convergence") or {}
                    stop_reason = str(
                        conv_meta.get("stop_reason")
                        or (
                            "definition_not_from_dictionary"
                            if only_def_rejected
                            else "binding_authority_failure"
                        )
                    )
                    stop_codes = list(
                        conv_meta.get("codes")
                        or (
                            [DEFINITION_NOT_FROM_DICTIONARY]
                            if only_def_rejected
                            else ["MANUSCRIPT_AUDIT_NON_REPAIRABLE"]
                        )
                    )
                    receipt.update(
                        status="non_repairable",
                        remaining_codes=stop_codes,
                        stop_reason=stop_reason,
                        forward_action=str(
                            conv_meta.get("forward_action")
                            or forward_action_for_delivery_stop(stop_reason, stop_codes)
                        ),
                    )
                    _persist(run_dir, evidence, receipt)
                    if stop_reason == "binding_filter_loss_stop":
                        raise EvidenceEnforcementError(
                            f"{LOSS_STOP}: host convergence stopped on protected-position loss.",
                            detail={"code": LOSS_STOP, "stop_reason": stop_reason},
                        ) from initial_bind_exc
                    raise EvidenceEnforcementError(
                        f"{stop_codes[0]}: initial manuscript checks failed after host convergence.",
                        detail={"sections": sorted(init_errors), "stop_reason": stop_reason},
                    ) from initial_bind_exc
                current, binding, conv_errors, conv_feedback, conv_placeholders = initial_converged
                pre_filter_scaffold = current.scaffold
                merged_prior = (*conv_feedback, *persistent_open_feedback, *conv_placeholders)
                _record_unresolved_coverage(receipt, binding)
                delivered, delivered_binding = deliver_editorial_draft(
                    current=current,
                    binding=binding,
                    prior_feedback=merged_prior,
                    last_rejection=init_last_rejection,
                    findings=findings,
                    start=start,
                    run_dir=run_dir,
                    evidence=evidence,
                    receipt=receipt,
                    context=context,
                    cleaned_by_host_removal=True,
                    placeholder_open_feedback=conv_placeholders,
                )
                if delivered:
                    return current, delivered_binding
                if (
                    not conv_errors
                    and not persistent_open_feedback
                    and not conv_placeholders
                    and not _coverage_findings(binding)
                ):
                    receipt.update(status="pass", remaining_codes=[])
                    _persist(run_dir, evidence, receipt)
                    return current, binding
                _persist(run_dir, evidence, receipt)
                if initial_section_tokens_exc is not None:
                    raise initial_section_tokens_exc
                raise EvidenceEnforcementError(
                    f"MANUSCRIPT_AUDIT_REPAIR_FAILED: {', '.join(_remaining_codes(conv_errors, binding))}",
                    detail={
                        "stop_reason": receipt.get("stop_reason"),
                        "forward_action": receipt.get("forward_action"),
                    },
                ) from initial_bind_exc

    if filter_feedback := getattr(binding, "filter_feedback", ()):
        receipt["binding_filter_removals"] = [item.as_dict() for item in filter_feedback]
    if skip_repair:
        _record_unresolved_coverage(receipt, binding)
        _persist(run_dir, evidence, receipt)
        return current, binding
    errors, prior_feedback = _repair_targets(current, binding, section_errors)

    verified_ids = _verified_evidence_ids(current, evidence)
    bound_def_findings = (
        audit_recorded_definitions(
            binding.bound,
            context,
            evidence=evidence,
            allowed_evidence_ids=verified_ids,
        )
        if context is not None
        else ()
    )
    # Catch any absent-dictionary finding that appeared only after binding/label projection.
    late_absent = tuple(f for f in bound_def_findings if f.kind == "absent_from_dictionary")
    if late_absent:
        cleaned_late, late_receipts, _ = apply_host_recorded_definition_repairs(
            current.scaffold,
            context=context,
            findings=late_absent,
            allowed_evidence_ids=verified_ids,
            evidence=evidence,
            only_kinds=("absent_from_dictionary",),
        )
        if late_receipts and cleaned_late != current.scaffold:
            candidate = _with_scaffold(current, cleaned_late)
            late_start = len(findings)
            checked = _check_candidate(
                candidate, bind, findings, late_start, binding, context,
                evidence=evidence, allow_definition_numeric_shift=True,
            )
            _accept_binding(findings, checked)
            current, binding = candidate, checked
            pre_filter_scaffold = current.scaffold
            persistent_open_feedback = (
                *persistent_open_feedback,
                *(
                    RepairFeedback(
                        DEFINITION_ABSENT_FROM_DICTIONARY,
                        f.section,
                        {"concept": f.concept_name, "placeholder_inserted": True},
                    )
                    for f in late_absent
                ),
            )
            receipt.setdefault("host_definition_actions", []).extend(dict(item) for item in late_receipts)
            errors, prior_feedback = _repair_targets(current, binding, section_errors)
            bound_def_findings = audit_recorded_definitions(
                binding.bound, context, evidence=evidence, allowed_evidence_ids=verified_ids,
            )

    active_dict_findings = tuple(
        f for f in bound_def_findings if f.code == DEFINITION_NOT_FROM_DICTIONARY
    )
    if not active_dict_findings and getattr(binding, "filter_feedback", ()) and initial_dict_findings:
        active_dict_findings = tuple(
            f for f in initial_dict_findings if f.code == DEFINITION_NOT_FROM_DICTIONARY
        )
    definition_repair_sections: set[str] = set()
    if active_dict_findings:
        repairable_def = tuple(f for f in active_dict_findings if f.required_sentence)
        if not repairable_def:
            receipt.update(status="non_repairable", remaining_codes=[DEFINITION_NOT_FROM_DICTIONARY])
            _record_unresolved_coverage(receipt, binding)
            _persist(run_dir, evidence, receipt)
            raise EvidenceEnforcementError(
                f"{DEFINITION_NOT_FROM_DICTIONARY}: prose changes the sealed definition.",
                detail={"sections": sorted({f.section for f in active_dict_findings})},
            )
        errors, prior_feedback = _merge_definition_errors(errors, prior_feedback, repairable_def)
        definition_repair_sections.update(f.section for f in repairable_def)
    if persistent_open_feedback:
        prior_feedback = (*prior_feedback, *persistent_open_feedback)

    filter_only_in_def_sections = bool(
        definition_repair_sections
        and getattr(binding, "filter_feedback", ())
        and all(item.path in definition_repair_sections for item in getattr(binding, "filter_feedback", ()))
    )
    if not filter_only_in_def_sections:
        try:
            _filter_stop(binding)
        except EvidenceEnforcementError as exc:
            from .manuscript_draft_delivery import forward_action_for_delivery_stop

            receipt.update(
                status="non_repairable",
                remaining_codes=sorted({LOSS_STOP, *_codes(errors)}),
                binding_filter_stop=exc.detail,
                stop_reason="binding_filter_loss_stop",
                forward_action=forward_action_for_delivery_stop(
                    "binding_filter_loss_stop", (LOSS_STOP,)
                ),
            )
            _record_unresolved_coverage(receipt, binding)
            _persist(run_dir, evidence, receipt)
            raise
    if errors and _binding_invariant_failed(findings[start:], binding):
        from .manuscript_draft_delivery import forward_action_for_delivery_stop, stop_for_integrity_codes

        if codes := getattr(binding, "integrity_codes", ()):
            raise stop_for_integrity_codes(codes, body=blocked_body_for_binding(binding),
                                           diagnostics=integrity_diagnostics_for_binding(binding, findings[start:]))

        stop_reason = (
            "untraced_numerics_present"
            if getattr(binding, "untraced_numerics", ())
            else "binding_authority_failure"
        )
        receipt.update(
            status="non_repairable",
            remaining_codes=["MANUSCRIPT_AUDIT_NON_REPAIRABLE", *_codes(errors)],
            stop_reason=stop_reason,
            forward_action=forward_action_for_delivery_stop(
                stop_reason, ("MANUSCRIPT_AUDIT_NON_REPAIRABLE",)
            ),
        )
        _record_unresolved_coverage(receipt, binding)
        _persist(run_dir, evidence, receipt)
        raise EvidenceEnforcementError("MANUSCRIPT_AUDIT_NON_REPAIRABLE: numeric or evidence checks failed.")
    _accept_binding(findings, binding)
    if not errors and not persistent_open_feedback:
        if (getattr(binding, "editorial_feedback", ())
                or getattr(getattr(binding, "manuscript_critique", None), "status", None) == "blocked"
                or any(item.code in ADVISORY_STYLE_CODES for item in getattr(binding, "quality_findings", ()) or ())):
            delivered, binding = deliver_editorial_draft(
                current=current, binding=binding, prior_feedback=prior_feedback,
                last_rejection=(), findings=findings, start=start, run_dir=run_dir,
                evidence=evidence, receipt=receipt, context=context,
            )
            if delivered:
                return current, binding
        if _coverage_findings(binding):
            receipt.update(status="non_repairable", remaining_codes=_remaining_codes(errors, binding))
            _record_unresolved_coverage(receipt, binding)
        _persist(run_dir, evidence, receipt)
        return current, binding

    if (repair_scaffold := getattr(binding, "repair_scaffold", None)) is not None and not definition_repair_sections:
        current = _with_scaffold(current, repair_scaffold)
    last_rejection: tuple[RepairFeedback, ...] = ()
    section_tokens_exc: EvidenceEnforcementError | None = None
    llm_repair_stopped = False
    while errors and repair.available:
        request = dict(errors)
        for item in last_rejection:
            keys = (item.path,) if item.path in errors else tuple(errors)
            if item.code in FILTER_FINDING_CODES:
                if item not in prior_feedback:
                    instr = _filter_instruction(item)
                    for key in keys:
                        request[key] = (*request[key], instr)
                continue
            formatted = _format_rejection_feedback_instruction(item)
            if formatted:
                for key in keys:
                    request[key] = (*request[key], formatted)
        protected = _numeric_authority(binding)
        row = repair.begin(
            (*prior_feedback, *last_rejection),
            section_keys=list(errors), audit_codes=_codes(errors),
            input_sha256=hashlib.sha256(current.scaffold.encode()).hexdigest(),
            input_bound_sha256=hashlib.sha256(binding.bound.encode()).hexdigest(),
            protected_numeric_occurrences=sum(protected.values()),
            numeric_checks="pending", evidence_checks="pending",
        )
        receipt["status"] = "running"
        _persist(run_dir, evidence, receipt)
        candidate_start = len(findings)
        try:
            candidate = draft((current.scaffold, request))
            if candidate.writer_error_message:
                last_rejection = (RepairFeedback("MANUSCRIPT_AUDIT_REPAIR_FAILED", "manuscript"),)
                repair.finish("rejected", findings=last_rejection)
            else:
                spliced, keys = splice_manuscript_sections(current.scaffold, candidate.scaffold, tuple(errors))
                row["spliced_section_keys"] = keys
                non_def_keys = tuple(key for key in errors if key not in definition_repair_sections)
                if non_def_keys:
                    require_preserved_section_tokens(current.scaffold, spliced, non_def_keys)
                if spliced != candidate.scaffold:
                    candidate = _with_scaffold(candidate, spliced)
                checked = _check_candidate(
                    candidate, bind, findings, candidate_start, binding, context,
                    evidence=evidence,
                    allow_definition_numeric_shift=bool(definition_repair_sections),
                )
                next_errors, next_feedback = _repair_targets(candidate, checked, section_errors)
                candidate_removals = getattr(checked, "filter_feedback", ())
                regressions = manuscript_repair_regressions(
                    prior_feedback, tuple(item for item in next_feedback if item.code not in FILTER_FINDING_CODES),
                )
                last_rejection = (*candidate_removals, *regressions)
                disposition = "unresolved" if _remaining_codes(next_errors, checked) else "resolved"
                if repair.finish(
                    "rejected" if candidate_removals else disposition,
                    findings=next_feedback, regressions=regressions,
                    numeric_checks="filtered" if any(item.code != EVIDENCE_REMOVAL for item in candidate_removals) else "pass",
                    evidence_checks="filtered" if any(item.code == EVIDENCE_REMOVAL for item in candidate_removals) else "pass",
                    output_sha256=hashlib.sha256(candidate.scaffold.encode()).hexdigest(),
                    output_bound_sha256=hashlib.sha256(checked.bound.encode()).hexdigest(),
                ):
                    _accept_binding(findings, checked)
                    current, binding, errors, prior_feedback = candidate, checked, next_errors, next_feedback
                    if persistent_open_feedback:
                        prior_feedback = (*prior_feedback, *persistent_open_feedback)
        except ManuscriptSectionTruncatedError as exc:
            last_rejection = (RepairFeedback(
                "MANUSCRIPT_SECTION_TRUNCATED",
                manuscript_section_key(exc.section_name),
                {
                    "finish_reason": exc.finish_reason or "truncated_ending",
                    "max_tokens": exc.max_tokens,
                    "message": str(exc),
                },
            ),)
            repair.finish("rejected", findings=last_rejection, error_type=type(exc).__name__)
        except ManuscriptSectionContractError as exc:
            last_rejection = (RepairFeedback(
                "MANUSCRIPT_SUBSECTION_MISSING_OR_EMPTY", manuscript_section_key(exc.section_name),
                {"missing_subsections": list(exc.missing_subsections)},
            ),)
            repair.finish("rejected", findings=last_rejection)
        except EvidenceEnforcementError as exc:
            detail = dict(exc.detail or {})
            if "spliced_section_keys" in detail:
                row["spliced_section_keys"] = detail.pop("spliced_section_keys")
            codes = _CODE.findall(str(exc)) or ["MANUSCRIPT_AUDIT_NON_REPAIRABLE"]
            if detail:
                row["authority_failure"] = detail
            if isinstance(detail.get("section_errors"), Mapping) and detail["section_errors"]:
                last_rejection = tuple(
                    RepairFeedback(
                        DEFINITION_NOT_FROM_DICTIONARY,
                        sec,
                        {"message": " ".join(str(m) for m in msgs)},
                    )
                    for sec, msgs in detail["section_errors"].items()
                )
            else:
                last_rejection = _scope_evidence_enforcement_rejections(
                    candidate.scaffold if "candidate" in locals() and getattr(candidate, "scaffold", None) else current.scaffold,
                    codes,
                    detail,
                    str(exc),
                )
            if detail.get("code") == LOSS_STOP:
                loss_removals = detail.get("removals") or ()
                loss_only_in_def_sections = bool(
                    definition_repair_sections
                    and loss_removals
                    and all(
                        isinstance(item, Mapping) and item.get("path") in definition_repair_sections
                        for item in loss_removals
                    )
                )
                if not loss_only_in_def_sections:
                    repair.finish("hard_stop", findings=last_rejection, error_type=type(exc).__name__)
                    _discard_candidate_findings(findings, candidate_start)
                    receipt.update(status="non_repairable", remaining_codes=codes, binding_filter_stop=detail)
                    _record_unresolved_coverage(receipt, binding)
                    _persist(run_dir, evidence, receipt)
                    raise
            if detail.get("check") == "section_tokens":
                repair.finish("hard_stop", findings=last_rejection, error_type=type(exc).__name__)
                row.update(status="rejected", invariant_stop=True)
                _discard_candidate_findings(findings, candidate_start)
                section_tokens_exc = exc
                llm_repair_stopped = True
                receipt.update(status="rejected", remaining_codes=codes)
                _record_unresolved_coverage(receipt, binding)
                _persist(run_dir, evidence, receipt)
                break
            repair.finish("rejected", findings=last_rejection, error_type=type(exc).__name__)
        except ValueError as exc:
            codes = _CODE.findall(str(exc)) or ["MANUSCRIPT_AUDIT_REPAIR_FAILED"]
            if "MANUSCRIPT_REPAIR_AUTHORITY_CHANGED" in codes:
                last_rejection = (RepairFeedback(
                    "MANUSCRIPT_REPAIR_AUTHORITY_CHANGED",
                    "manuscript",
                    {
                        "message": (
                            f"{exc}. Preserve every {{manuscript_value:...}} marker verbatim, "
                            "never copy {{audit_value:...}} diagnostic markers, and emit only "
                            "exact {{claim:...}} placeholders for host facts."
                        ),
                    },
                ),)
                repair.finish("rejected", findings=last_rejection, error_type=type(exc).__name__)
            else:
                repair.finish("rejected", findings=tuple(RepairFeedback(code, "manuscript") for code in codes),
                              error_type=type(exc).__name__)
                receipt.update(status="rejected", remaining_codes=codes)
                _record_unresolved_coverage(receipt, binding)
                _persist(run_dir, evidence, receipt)
                raise
        except Exception as exc:
            codes = _CODE.findall(str(exc)) or ["MANUSCRIPT_AUDIT_REPAIR_FAILED"]
            repair.finish("rejected", findings=tuple(RepairFeedback(code, "manuscript") for code in codes),
                          error_type=type(exc).__name__)
            receipt.update(status="rejected", remaining_codes=codes)
            _record_unresolved_coverage(receipt, binding)
            _persist(run_dir, evidence, receipt)
            raise
        if last_rejection:
            _discard_candidate_findings(findings, candidate_start)
        remaining = _remaining_codes(errors, binding, last_rejection)
        if not remaining:
            row["status"] = "pass"
        receipt.update(status="exhausted" if errors and not repair.available else row["status"],
                       remaining_codes=remaining)
        _persist(run_dir, evidence, receipt)
    host_fallback_error: EvidenceEnforcementError | None = None
    llm_exhausted = (not repair.available) or llm_repair_stopped
    filter_unresolved = any(item.code in FILTER_FINDING_CODES for item in (*prior_feedback, *last_rejection))
    if errors and llm_exhausted and definition_repair_sections:
        def_fallback = _host_recorded_definition_fallback(
            pre_filter_scaffold if filter_unresolved else current.scaffold,
            current,
            binding,
            bind,
            section_errors,
            findings,
            context,
            evidence,
            prior_feedback,
            receipt,
        )
        if def_fallback:
            current, binding, errors, next_feedback = def_fallback
            _accept_binding(findings, binding)
            prior_feedback = (*next_feedback, *persistent_open_feedback) if persistent_open_feedback else next_feedback
            if not getattr(binding, "filter_feedback", ()):
                filter_unresolved = False
            if not errors:
                last_rejection = ()
            remaining = _remaining_codes(errors, binding, last_rejection)
            receipt.update(status="exhausted" if remaining else "pass", remaining_codes=remaining)
    if errors and llm_exhausted and _coverage_findings(binding) and not filter_unresolved:
        try:
            fallback = _host_question_repair(
                current, binding, bind, section_errors, findings, context, prior_feedback, receipt,
            )
        except EvidenceEnforcementError as exc:
            if (exc.detail or {}).get("code") == "writer_question_part_uncovered":
                host_fallback_error = exc
                fallback = None
            else:
                _record_unresolved_coverage(receipt, binding)
                _persist(run_dir, evidence, receipt)
                raise
        if fallback:
            current, binding, errors = fallback
            _accept_binding(findings, binding)
            if not errors:
                last_rejection = ()
            remaining = _remaining_codes(errors, binding, last_rejection)
            receipt.update(status="exhausted" if remaining else "pass", remaining_codes=remaining)
    if errors and llm_exhausted:
        try:
            structural_fallback = _host_structural_evidence_fallback(
                current,
                binding,
                bind,
                section_errors,
                findings,
                context,
                evidence,
                errors,
                prior_feedback,
                receipt,
                require_full_resolution=filter_unresolved,
            )
        except EvidenceEnforcementError:
            _record_unresolved_coverage(receipt, binding)
            _persist(run_dir, evidence, receipt)
            raise
        if structural_fallback:
            current, binding, errors = structural_fallback
            _accept_binding(findings, binding)
            if not errors:
                last_rejection = ()
                filter_unresolved = False
            remaining = _remaining_codes(errors, binding, last_rejection)
            receipt.update(status="exhausted" if remaining else "pass", remaining_codes=remaining)

    had_filter_unresolved = filter_unresolved
    cleaned_by_host_removal = False
    placeholder_open_feedback: tuple[RepairFeedback, ...] = ()
    if (
        (errors or filter_unresolved or last_rejection)
        and llm_exhausted
        and host_fallback_error is None
    ):
        converged = _host_post_exhaustion_convergence(
            current=current,
            binding=binding,
            bind=bind,
            section_errors=section_errors,
            findings=findings,
            start=start,
            run_dir=run_dir,
            context=context,
            evidence=evidence,
            errors=errors,
            prior_feedback=prior_feedback,
            receipt=receipt,
            initial_def_findings=initial_dict_findings,
        )
        if converged is not None:
            current, binding, errors, next_feedback, placeholder_open_feedback = converged
            prior_feedback = (*next_feedback, *persistent_open_feedback, *placeholder_open_feedback)
            cleaned_by_host_removal = True
            filter_unresolved = False
            if (
                not errors
                and not persistent_open_feedback
                and not placeholder_open_feedback
                and not getattr(binding, "editorial_feedback", ())
                and not _coverage_findings(binding)
            ):
                last_rejection = ()
                receipt.update(status="pass", remaining_codes=[])
                _record_unresolved_coverage(receipt, binding)
                _persist(run_dir, evidence, receipt)
                return current, binding
            remaining = _remaining_codes(errors, binding)
            receipt.update(status="exhausted" if remaining else "pass", remaining_codes=remaining)

    conv_stop_reason = str((receipt.get("host_convergence") or {}).get("stop_reason") or "")
    delivered_authority_changed = conv_stop_reason == "repair_authority_changed"

    _record_unresolved_coverage(receipt, binding)
    if (
        errors
        or last_rejection
        or host_fallback_error is not None
        or persistent_open_feedback
        or placeholder_open_feedback
        or getattr(binding, "editorial_feedback", ())
    ) and not filter_unresolved:
        delivered, binding = deliver_editorial_draft(
            current=current, binding=binding, prior_feedback=prior_feedback,
            last_rejection=last_rejection, findings=findings, start=start,
            run_dir=run_dir, evidence=evidence, receipt=receipt, context=context,
            cleaned_by_host_removal=cleaned_by_host_removal,
            placeholder_open_feedback=placeholder_open_feedback,
            delivered_authority_changed=delivered_authority_changed,
        )
        if delivered:
            return current, binding
    if host_fallback_error is not None:
        _persist(run_dir, evidence, receipt)
        raise host_fallback_error
    if codes := getattr(binding, "integrity_codes", ()):
        from .manuscript_draft_delivery import stop_for_integrity_codes

        raise stop_for_integrity_codes(codes, body=blocked_body_for_binding(binding),
                                           diagnostics=integrity_diagnostics_for_binding(binding, findings[start:]))
    if any(item.code == RESULT_CLAIM_REMOVED for item in persistent_open_feedback):
        _persist(run_dir, evidence, receipt)
        raise EvidenceEnforcementError(
            "The revised manuscript could not be delivered with its removal record.",
            detail={"stop_reason": receipt.get("stop_reason"), "forward_action": receipt.get("forward_action")},
        )
    if not errors and not last_rejection and _coverage_findings(binding):
        receipt["status"] = "non_repairable"
    if delivered_authority_changed:
        from .manuscript_draft_delivery import forward_action_for_delivery_stop

        conv_codes = list((receipt.get("host_convergence") or {}).get("codes") or ["MANUSCRIPT_REPAIR_AUTHORITY_CHANGED"])
        receipt.update(
            status="rejected",
            remaining_codes=sorted(set(receipt.get("remaining_codes") or ()) | set(conv_codes)),
            stop_reason="repair_authority_changed",
            forward_action=str(
                (receipt.get("host_convergence") or {}).get("forward_action")
                or forward_action_for_delivery_stop("repair_authority_changed", conv_codes)
            ),
        )
        _persist(run_dir, evidence, receipt)
        raise EvidenceEnforcementError(
            "MANUSCRIPT_REPAIR_AUTHORITY_CHANGED: delivered manuscript changed registered authority.",
            detail={
                "code": "MANUSCRIPT_REPAIR_AUTHORITY_CHANGED",
                "stop_reason": receipt["stop_reason"],
                "forward_action": receipt["forward_action"],
            },
        )
    if section_tokens_exc is not None:
        from .manuscript_draft_delivery import forward_action_for_delivery_stop

        code = "MANUSCRIPT_REPAIR_AUTHORITY_CHANGED"
        receipt.update(
            status="rejected",
            stop_reason="repair_authority_changed",
            forward_action=forward_action_for_delivery_stop("repair_authority_changed", (code,)),
        )
        _persist(run_dir, evidence, receipt)
        raise section_tokens_exc
    if last_rejection or REQUIRED_SECTION_INCOMPLETE in _codes(errors):
        from .manuscript_draft_delivery import forward_action_for_delivery_stop

        receipt["remaining_codes"] = _remaining_codes(errors, binding, last_rejection)
        filter_stop = filter_unresolved or had_filter_unresolved
        code = "MANUSCRIPT_BINDING_FILTER_REPAIR_EXHAUSTED" if filter_stop else "MANUSCRIPT_AUDIT_REPAIR_FAILED"
        if filter_stop:
            receipt["stop_code"] = code
        if not receipt.get("stop_reason"):
            receipt["stop_reason"] = (
                conv_stop_reason
                or (
                    "repair_authority_changed"
                    if _has_hard_authority_rejection(last_rejection)
                    else ("binding_filter_removals_present" if filter_stop else "integrity_finding_present")
                )
            )
        if not receipt.get("forward_action"):
            receipt["forward_action"] = forward_action_for_delivery_stop(
                str(receipt["stop_reason"]),
                receipt.get("remaining_codes") or (),
            )
        _persist(run_dir, evidence, receipt)
        raise EvidenceEnforcementError(
            f"{code}: " + ", ".join(receipt["remaining_codes"]),
            detail={
                "code": code,
                "audit_codes": receipt["remaining_codes"],
                "stop_reason": receipt["stop_reason"],
                "forward_action": receipt["forward_action"],
            },
        )
    _persist(run_dir, evidence, receipt)
    return current, binding


_ID = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")


def _repair_writer_model_roster(raw, span, decision, facts, stale_citations):
    roster = facts.coordinates.get("covariates")
    if (not roster or not roster.host_template or decision.code != METHOD_RECORD_CONTRADICTION
            or not decision.comparison or decision.comparison.coordinate != "covariates"
            or span.key in stale_citations or not span.evidence_ids <= facts.verified_evidence_ids):
        return decision
    replaced, retained = predictor_measurement_clause(raw) if roster.covariate_roster.role == "prediction" else (raw, "")
    prose = SENTENCE_CITATIONS_RE.sub("", replaced)
    if (prose_requires_numeric_provenance(prose) or _looks_qualitative_scientific_assertion(prose)
            or "{claim:" in raw or "[^claim_" in raw or "[@" in replaced):
        return decision
    replacement = " ".join(filter(None, (roster.host_template, retained)))
    return RegisteredSentenceDecision(METHOD_SENTENCE_REWRITTEN, replacement, comparison=decision.comparison)


def adjudicate_registered_sentences(
    text: str, *, evidence, per_step_records, run_dir: Path | None, audit_only: bool = False,
    unregistered_evidence: Sequence[UnregisteredEvidence] = (),
    host_model_rosters: bool = False, plan=None,
) -> tuple[str, tuple[RepairFeedback, ...]]:
    """Apply the classification against current authority before Writer prose is replaced."""
    from .manuscript_finding_classes import COHORT_COUNT_ROLE_REPAIRED
    from .manuscript_tables import source_landmark_table_one_counts

    facts = registered_sentence_facts(evidence, per_step_records)
    source_table_one_ids = source_landmark_table_one_counts(plan, evidence, per_step_records) if not audit_only else ()
    integrity = []
    edits = []
    feedback = []
    drops = []
    registered_lines = []
    stale_citations = {item.sentence_key for item in unregistered_evidence}
    roster = facts.coordinates.get("covariates") if host_model_rosters else None
    methods = re.search(r"(?ms)^## Methods[ \t]*$.*?(?=^## |\Z)", text) if roster and roster.host_template else None
    roster_placed = bool(methods and roster.host_template in methods[0])
    for index, span in enumerate(sentence_spans(text, inline_sections=True), start=1):
        raw = text[span.start:span.end]
        decision = classify_registered_sentence(raw, span.section, facts, preserve_model_rosters=host_model_rosters)
        in_methods = bool(methods and methods.start() <= span.start < methods.end())
        if decision is None and in_methods and roster.record.id in span.evidence_ids:
            roster_placed |= any(claim.kind == "covariates" and facts.matches(claim) is True
                                 for claim in sentence_coordinates(raw, span.section))
        if decision is not None and roster and roster.host_template:
            decision = _repair_writer_model_roster(raw, span, decision, facts, stale_citations)
            if in_methods and decision.code == METHOD_SENTENCE_REWRITTEN and decision.comparison:
                roster_placed = True
        if decision is None and not audit_only and span.section in {"abstract", "results"}:
            replacement_text = repair_source_cohort_count_label(
                raw, evidence=evidence, records=per_step_records, source_table_one_ids=source_table_one_ids,
            )
            if replacement_text is not None:
                decision = RegisteredSentenceDecision(COHORT_COUNT_ROLE_REPAIRED, replacement_text)
        if decision is None and not audit_only and span.section == "results":
            replacement = registered_cohort_result_replacement(raw, evidence=evidence, records=per_step_records)
            if replacement and (not replacement[1] or has_method_fact_section(text, replacement[1])):
                decision = RegisteredSentenceDecision(METHOD_SENTENCE_REWRITTEN, *replacement)
        if decision is None:
            continue
        if classify_finding_code(decision.code) == "integrity":
            integrity.append(IntegrityFinding(decision.code, span.section, index, raw, decision.comparison))
        elif not audit_only and span.key not in stale_citations:
            code = decision.code
            if decision.subsection:
                drops.append(span)
                if has_method_fact_section(text, decision.subsection):
                    registered_lines.append((decision.replacement, decision.subsection))
                else:
                    code = METHOD_SENTENCE_REMOVED
            elif decision.replacement:
                edits.append((span.start, span.end, decision.replacement))
            else:
                drops.append(span)
            feedback.append(RepairFeedback(code, span.section, {"excerpt_hash": editorial_excerpt_hash(raw)}))
    if integrity:
        from .manuscript_draft_delivery import stop_for_integrity_codes

        raise stop_for_integrity_codes(
            (finding.code for finding in integrity),
            {"text_integrity_sentences": {CLINICAL_RECOMMENDATION: [item.sentence for item in integrity]}}
            if all(item.code == CLINICAL_RECOMMENDATION for item in integrity) else None,
            run_dir=run_dir, evidence=evidence,
            diagnostics=integrity, body=BlockedBody(text, "writer_scaffold"),
        )
    edits.extend((edit.start, edit.end, edit.replacement) for edit in sentence_deletion_edits(text, drops))
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    if not audit_only and methods and not roster_placed:
        registered_lines.append((roster.host_template, "variables"))
        feedback.append(RepairFeedback(METHOD_SENTENCE_REWRITTEN, "methods"))
    return place_registered_method_lines(text, registered_lines), tuple(feedback)


_PROCEDURE = re.compile(r"\b(?:audit(?:ed)?|assess(?:ed)?|check(?:ed)?|review(?:ed)?|inspect(?:ed)?|examin(?:e|ed))\b", re.I)
_LIMITATION = re.compile(r"\b(?:may|might|could|cannot)\b.*\b(?:limit\w*|generalizab\w*|generalisab\w*|applicab\w*)\b", re.I)
_IMPUTATION_DISCLOSURE = re.compile(r"\b(?:with no|without) (?:silent|undocumented|unreported) imputation\b", re.I)
_BACKGROUND_UNCERTAINTY = re.compile(
    r"^(?:uncertainty remains|it (?:is|remains) (?:unclear|uncertain|unknown))\b", re.I,
)
_SCIENTIFIC_ASSERTION = re.compile(
    r"[\d%\[\]{}<>]|\b(?:significan\w*|associated|correlat\w*|caus\w*|effect|estimate|odds|hazard|"
    r"increas\w*|decreas\w*|reduc\w*|improv\w*|outperform\w*|guarantee\w*|"
    r"higher|lower|greater|fewer|similar|differ\w*|remained|showed|found|confirmed|demonstrated|"
    r"imput\w*|randomi\w*|blinded|complete.case|defined|diagnosed|adjusted for|unadjusted|all|none|never|only|without|"
    r"percent|half|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|"
    r"seventy|eighty|ninety|hundred|thousand|million)\b|"
    r"\b(?:is|are|was|were|proved)\s+(?:\w+\s+){0,2}(?:robust|consistent|positive|negative|predictive|high|low)\b",
    re.I,
)


def remove_unsupported_editorial_prose(
    text: str, rejected: Sequence[str],
) -> tuple[str, tuple[RepairFeedback, ...]]:
    """Remove exact unsupported procedure/limitation sentences with no authority tokens."""
    from .manuscript_finding_classes import UNSUPPORTED_NONNUMERIC_PROSE_REMOVED

    wanted = Counter(_normalized_text(sentence) for sentence in rejected)
    drops = []
    for span in sentence_spans(text):
        raw = text[span.start:span.end]
        key = _normalized_text(raw)
        owner = _section_owner(span.section)
        method = owner == "methods" and _PROCEDURE.search(raw)
        limitation = owner in {"discussion", "limitations"} and _LIMITATION.search(raw)
        prose = _IMPUTATION_DISCLOSURE.sub("", raw) if method else raw
        if wanted[key] and (method or limitation) and not _SCIENTIFIC_ASSERTION.search(prose):
            drops.append(span)
            wanted[key] -= 1
    if any(wanted.values()):
        return text, ()
    return delete_spans(text, drops), tuple(
        RepairFeedback(UNSUPPORTED_NONNUMERIC_PROSE_REMOVED, _section_owner(span.section), {
            "host_removed": True, "excerpt_hash": editorial_excerpt_hash(text[span.start:span.end]),
        })
        for span in drops
    )


def clean_strict_editorial_prose(
    text: str, enforce: Callable[[str], tuple[str, list[str]]],
) -> tuple[str, str, list[str], tuple[RepairFeedback, ...]]:
    """Retry the original STRICT gate after an editorial-only rejection."""
    try:
        checked, removed = enforce(text)
    except EvidenceEnforcementError as exc:
        detail = exc.detail or {}
        if set(detail) - {"removed_sentences", "unsupported_scientific_claim_sentences"} or detail.get(
            "unsupported_scientific_claim_sentences"
        ):
            raise
        cleaned, changes = remove_unsupported_editorial_prose(text, detail.get("removed_sentences") or ())
        if not changes:
            raise
        checked, removed = enforce(cleaned)
        return cleaned, checked, removed, changes
    return text, checked, removed, ()


# Sentence editing handed to the host convergence module, which stays a leaf of this loop.
_SENTENCE_EDITING = SimpleNamespace(
    delete_spans=delete_spans, sentence_key=sentence_key, sentence_spans=sentence_spans,
)


def rejected_bound_manuscript(
    text: str, message: str, *, detail: dict[str, Any],
) -> EvidenceEnforcementError:
    from .manuscript_draft_delivery import ManuscriptIntegrityError

    return ManuscriptIntegrityError(message, detail=detail, body=BlockedBody(text, "bound"))


@contextmanager
def preserve_bound_on_error(text: str) -> Iterator[None]:
    """Carry the exact evidence-bound input if its check raises before returning."""
    try:
        yield
    except EvidenceEnforcementError as exc:
        raise rejected_bound_manuscript(text, str(exc), detail=exc.detail) from exc


def blocked_body_for_binding(binding: Any) -> BlockedBody | None:
    if text := getattr(binding, "bound", ""):
        return BlockedBody(text, "bound")
    return None


def integrity_diagnostics_for_binding(binding: Any, findings: Sequence[Any] = ()) -> tuple[IntegrityFinding, ...]:
    return integrity_diagnostics(
        binding.bound, {"reason_codes": getattr(binding, "integrity_codes", ())},
        label_findings=getattr(binding, "reader_label_findings", ()), audit_findings=findings,
    )


def _label_occurs(sentence: str, key: str) -> bool:
    if not key:
        return False
    if re.search(rf"(?<!\w){re.escape(key)}(?!\w)", sentence, re.I):
        return True
    scope, separator, level = key.partition("=")
    if not separator:
        return False
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", level):
        return bool(re.search(rf"(?<!\w){re.escape(level)}(?!\w)", sentence, re.I))
    aliases = "|".join(re.escape(name) for name in (scope, scope.replace("_", " "), "group"))
    return bool(re.search(rf"(?<!\w)(?:{aliases})[\s=:：]+(?:group |level |category )?[\"']?"
                          rf"{re.escape(level)}(?!\w|\.\d)", sentence, re.I))


def reader_label_excerpts(text, findings):
    """Locate blocking prose findings using the same coordinates as the diagnostic."""
    spans = sentence_spans(text, include_structural=True)
    excerpts = {}
    for finding in findings:
        if finding.code not in _LABEL_REPAIR_CODES or finding.surface != "prose":
            continue
        if finding.excerpt:
            excerpts.setdefault(finding.code, []).append(finding.excerpt)
            continue
        matching = [
            text[span.start:span.end] for span in spans
            if _label_occurs(AUDIT_SENTENCE_CITATIONS_RE.sub("", text[span.start:span.end]), finding.key)
        ]
        if matching:
            excerpts.setdefault(finding.code, []).extend(matching)
    return excerpts


def integrity_diagnostics(
    text: str, detail: Mapping[str, Any], *, label_findings: Sequence[Any] = (),
    audit_findings: Sequence[Any] = (),
) -> tuple[IntegrityFinding, ...]:
    """Resolve reported excerpts and code leaks against the audited document."""
    spans = tuple(enumerate(sentence_spans(text, inline_sections=True), start=1))
    result: list[IntegrityFinding] = []

    def add_excerpt(code: str, excerpt: str, section: str = "manuscript") -> None:
        if not isinstance(excerpt, str) or not excerpt.strip():
            return
        key = sentence_key(excerpt).strip(" .。!?")
        if not key:
            return
        matches = [
            IntegrityFinding(code, span.section, index, text[span.start:span.end])
            for index, span in spans if key in span.key
        ]
        result.extend(matches or [IntegrityFinding(code, section, sentence=excerpt)])

    for item in label_findings:
        if not item.blocking:
            continue
        leaked = (item.key,) if item.key else ()
        if item.excerpt:
            result.append(IntegrityFinding(
                item.code, item.section or item.surface, item.sentence_index, item.excerpt, leaked_codes=leaked,
            ))
            continue
        matches = [
            IntegrityFinding(item.code, span.section, index, raw, leaked_codes=leaked)
            for index, span in spans
            if item.surface == "prose" and _label_occurs(
                AUDIT_SENTENCE_CITATIONS_RE.sub("", raw := text[span.start:span.end]), item.key,
            )
        ]
        result.extend(matches or [IntegrityFinding(item.code, item.surface, leaked_codes=leaked)])

    reason_codes = detail.get("reason_codes") or (detail.get("code") or "MANUSCRIPT_AUDIT_NON_REPAIRABLE",)
    for occurrence in detail.get("untraced_occurrences") or ():
        if not isinstance(occurrence, Mapping) or not isinstance(occurrence.get("start"), int):
            continue
        for index, span in spans:
            if span.start <= occurrence["start"] < span.end:
                result.append(IntegrityFinding(NUMERIC_REMOVAL, span.section, index, text[span.start:span.end]))
                break
    for code in reason_codes:
        for key in ("removed_sentences", "unsupported_scientific_claim_sentences", "tbd_sentences",
                    "forbidden_terms", "side_finding_leak"):
            for excerpt in detail.get(key) or ():
                add_excerpt(code, excerpt)
        for hit in detail.get("hits") or ():
            if isinstance(hit, Mapping):
                add_excerpt(code, hit.get("sentence", ""))
        for removal in detail.get("removals") or ():
            if isinstance(removal, Mapping):
                section = str(removal.get("path") or "manuscript")
                for excerpt in (removal.get("facts") or {}).get("excerpts", ()):
                    add_excerpt(code, excerpt, section)
    for finding in audit_findings:
        if getattr(finding, "severity", None) != "error":
            continue
        info = getattr(finding, "detail", None) or {}
        if claim := info.get("unresolved_numeric_claim"):
            coordinates = {key: claim[key] for key in ("claim_id", "cited_field", "authority")}
            for index, span in spans:
                if span.start <= claim["start"] < span.end:
                    result.append(IntegrityFinding(
                        UNVERIFIED_EVIDENCE, span.section, index, text[span.start:span.end], **coordinates,
                    ))
                    break
            else:
                start = text.rfind("\n", 0, claim["start"]) + 1
                line = text[start:].split("\n", 1)[0]
                result.append(IntegrityFinding(UNVERIFIED_EVIDENCE, _section_at(text, start),
                                               sentence=line, **coordinates))
        for row in info.get("findings") or ():
            if isinstance(row, Mapping) and row.get("code"):
                for excerpt in row.get("excerpts") or ():
                    add_excerpt(row["code"], excerpt, str(row.get("section") or "manuscript"))
        for excerpt in info.get("untraced_numerics") or ():
            add_excerpt(NUMERIC_REMOVAL, excerpt)
    return tuple(dict.fromkeys(result))


def _section_at(text: str, position: int) -> str:
    section = "title"
    for region in manuscript_regions(text):
        if region.start > position:
            break
        if region.heading is not None:
            section = _heading_owner(region.heading)[0]
    return section


def _section_owner(section: str) -> str:
    return section if section in _SECTION_ORDER else "manuscript"


def scaffold_without_removed_sentences(scaffold: str, removed: Sequence[SentenceSpan]) -> str:
    """Delete the removed prose occurrences from the Writer's repair input."""
    wanted = Counter((span.section, span.key, span.evidence_ids, span.structural) for span in removed)
    selected = []
    for span in sentence_spans(scaffold, include_structural=True):
        coordinate = (span.section, span.key, span.evidence_ids, span.structural)
        if wanted[coordinate]:
            selected.append(span)
            wanted[coordinate] -= 1
    return delete_spans(scaffold, selected)


@dataclass(frozen=True)
class UnregisteredEvidence:
    section: str
    sentence_key: str
    evidence_id: str

    def feedback(self, *, removed: bool) -> RepairFeedback:
        return RepairFeedback(EVIDENCE_REMOVAL, _section_owner(self.section), {
            "evidence_id": self.evidence_id,
            "sentence_removed": removed,
        })


def unregistered_evidence_feedback(
    scaffold: str, locations: Sequence[tuple[int, str]],
) -> tuple[UnregisteredEvidence, ...]:
    sentences = sentence_spans(scaffold)
    items = []
    for ordinal, (position, evidence_id) in enumerate(locations, 1):
        span = next((s for s in sentences if s.start <= position < s.end), None)
        items.append(UnregisteredEvidence(
            span.section if span else _section_at(scaffold, position),
            span.key if span else "",
            evidence_id if _ID.fullmatch(evidence_id) else f"unregistered_evidence_{ordinal}",
        ))
    return tuple(items)


def require_stale_citation_section_tokens(
    before: str, after: str, stale: Sequence[UnregisteredEvidence],
) -> None:
    """Keep every occurrence of surviving authority on a stale-citation sentence."""
    if not stale or before == after:
        return
    affected = {(item.section, item.sentence_key) for item in stale}
    protected: dict[str, set[str]] = {}
    for span in sentence_spans(before):
        if (span.section, span.key) in affected:
            tokens = manuscript_binding_tokens(before[span.start:span.end])
            if tokens:
                protected.setdefault(span.section, set()).update(tokens)
    require_preserved_section_tokens(before, after, tuple(protected), protected_tokens=protected)


def enforce_after_evidence_removals(
    scaffold: str, stale: Sequence[UnregisteredEvidence],
    enforce: Callable[[str], tuple[str, list[str]]],
) -> tuple[str, list[str], tuple[SentenceSpan, ...], tuple[RepairFeedback, ...]]:
    """Remove stale-citation sentences only when the strict gate rejects them."""
    sentence_drops: tuple[SentenceSpan, ...] = ()
    try:
        checked, removed = enforce(scaffold)
    except EvidenceEnforcementError as exc:
        if not stale:
            raise
        rejected = Counter(
            _normalized_text(sentence)
            for key in ("removed_sentences", "unsupported_scientific_claim_sentences")
            for sentence in (exc.detail or {}).get(key, ())
        )
        affected = {(item.section, item.sentence_key) for item in stale}
        drops = []
        for span in sentence_spans(scaffold):
            raw = _normalized_text(scaffold[span.start:span.end])
            if rejected[raw] and (span.section, span.key) in affected:
                drops.append(span)
                rejected[raw] -= 1
        sentence_drops = tuple(drops)
        if not sentence_drops:
            raise
        cleaned = delete_spans(scaffold, sentence_drops)
        require_stale_citation_section_tokens(scaffold, cleaned, stale)
        checked, removed = enforce(cleaned)
    dropped_keys = {(span.section, span.key) for span in sentence_drops}
    feedback = tuple(item.feedback(removed=(item.section, item.sentence_key) in dropped_keys) for item in stale)
    return checked, removed, sentence_drops, feedback


def enforce_outside_stale_evidence(
    stale: Sequence[UnregisteredEvidence],
    enforce: Callable[[str], tuple[str, list[str]]],
) -> Callable[[str], tuple[str, list[str]]]:
    """Apply STRICT to every sentence except those whose stale citation the binder owns.

    A sentence that lost an unregistered evidence placeholder stays for
    :func:`enforce_after_evidence_removals`, so its loss reaches the binding
    guard. Every other rejected sentence still gets the draft's bounded repair.
    """
    if not stale:
        return enforce
    affected = {(item.section, item.sentence_key) for item in stale}

    def check(scaffold: str) -> tuple[str, list[str]]:
        try:
            return enforce(scaffold)
        except EvidenceEnforcementError as exc:
            owned = Counter(
                _normalized_text(scaffold[span.start:span.end])
                for span in sentence_spans(scaffold) if (span.section, span.key) in affected
            )
            detail = dict(exc.detail or {})
            for key in ("removed_sentences", "unsupported_scientific_claim_sentences"):
                kept = []
                for sentence in detail.get(key) or ():
                    raw = _normalized_text(str(sentence))
                    if owned[raw]:
                        owned[raw] -= 1
                    else:
                        kept.append(sentence)
                detail[key] = kept
            if detail["removed_sentences"] or detail["unsupported_scientific_claim_sentences"]:
                raise EvidenceEnforcementError(str(exc), detail=detail) from exc
            return scaffold, []

    return check


def numeric_removal_feedback(
    manuscript: str, spans: Sequence[tuple[int, int, tuple[int, ...]]],
) -> tuple[list[SentenceSpan], list[SentenceSpan], tuple[RepairFeedback, ...]]:
    """Describe the exact numeric deletions without carrying the literals."""
    candidates = sentence_spans(manuscript, include_structural=True)
    before = [span for span in candidates if not span.structural]
    removed = []
    feedback = []
    ordinal = 0
    observed: set[SentenceSpan] = set()
    for start, end, positions in spans:
        # An adjacent heading can fall inside the numeric deletion window.
        # Count a Markdown line only when it contains a rejected occurrence.
        affected = [
            span for span in candidates
            if start < span.end and end > span.start and span not in observed
            and (not span.structural or any(span.start <= offset < span.end for offset in positions))
        ]
        before.extend(span for span in affected if span.structural)
        if not affected:
            # A number in a heading can be rejected by STRICT too.
            raw = manuscript[start:end]
            span = SentenceSpan(
                _section_at(manuscript, start + 1), start, end, sentence_key(raw), _sentence_evidence_names(raw),
            )
            before.append(span)
            affected.append(span)
        removed.extend(affected)
        observed.update(affected)
        numbered = [(position, f"number_{i}") for i, position in enumerate(positions, ordinal + 1)]
        ordinal += len(positions)
        for span in affected:
            ids = [ident for offset, ident in numbered if span.start <= offset < span.end]
            code = NUMERIC_REMOVAL if ids else DEPENDENT_REMOVAL
            feedback.append(RepairFeedback(code, _section_owner(span.section), {
                "number_ids": ids or [ident for _, ident in numbered],
            }))
    return before, removed, tuple(feedback)


def removal_losses(
    before: Sequence[SentenceSpan], removed: Sequence[SentenceSpan], headline_keys: Sequence[str],
) -> tuple[RepairFeedback, ...]:
    totals = Counter(span.section for span in before)
    losses = Counter(span.section for span in removed)
    headline_sections = {
        span.section for span in removed
        if any(key and key in span.key for key in headline_keys)
    }
    return tuple(
        RepairFeedback(LOSS_STOP, _section_owner(section), {
            "sentences_before": totals[section],
            "sentences_removed": count,
            "more_than_half_removed": count * 2 > totals[section],
            "headline_result_removed": section in headline_sections,
        })
        for section, count in losses.items()
        if count * 2 > totals[section] or section in headline_sections
    )
