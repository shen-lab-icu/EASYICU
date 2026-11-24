"""Post-processing helpers for the bound manuscript.

These functions run between ``EvidenceStore.bind_manuscript`` and the
final report. They are pure-text rewrites that:

* demote unresolved ``[evidence missing: <id>]`` markers to HTML
  comments so the bound markdown still renders cleanly (while the
  pre-demotion text is preserved on disk for reviewers);
* drop sentences carrying ``[TBD]`` / ``[TODO]`` / ``[TK]`` writer
  placeholders that small/local models occasionally leak into the
  bound output;
* repair an ordinally drifted step placeholder only when its semantic suffix
  names exactly one registered step, plus common prediction-task aliases while
  keeping outcome-rate aliases gated to binary/event-style targets.

They were originally inline in :mod:`pipeline`. They are module-level
pure functions with no pipeline state, so isolating them here cuts
``pipeline.py`` down without changing any class surface.
"""

from __future__ import annotations

import re
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation, localcontext
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .manuscript_method_facts import NumericSourceFact
    from ..literature import LiteratureBundle
    from .manuscript_labels import RegisteredLabelSpans
    from .report_fact import DescriptiveReportFact

from ..audits.manuscript_claims import PredictionMetricId, registered_prediction_metric_id
from ..authority.evidence_store import (
    EvidenceEnforcementError,
    EvidenceEnforcementMode,
    EvidenceStore,
    NumericEffectScale,
    NumericEstimand,
    NumericClaim,
    _NUMERIC_IN_PROSE_RE,
)
from ..authority.numeric_claim_identity import (
    NUMERIC_FACT_IDENTITY_NOT_NAMED,
    NumericQuantityKind,
    prose_quantity_kind,
    quantity_kind_refuses_claim,
    unnamed_fact_identity,
)
from ..authority.provenance import RUN_REPRODUCIBILITY_EVIDENCE_ID
from ..contracts.exposure_group_rules import EXPOSURE_GROUP_LABELS_KEY
from ..schema import AnalysisPlan, ResearchContext, ValidationFinding
from .manuscript_sentence_context import (
    LOSS_STOP, SentenceSpan, contextual_sentence_deletion, sentence_deletion_edits, sentence_spans,
)
from .writer_repair_decision import coerce_writer_repair_decisions
from .manuscript_surface import (
    claim_token_stands_in_block,
    indefinite_article as _indefinite_article,
)
from .manuscript_bibliographic_years import bibliographic_year_spans
from .manuscript_method_facts import is_verbatim_method_fact, released_fact_lines
from .manuscript_definition_numerics import (
    DefinitionSpan, definition_claim, definition_number_matches, registered_definition_spans,
)
from .robustness_consistency import (
    SENSITIVITY_COUNT_FIELD, SENSITIVITY_COUNT_PHRASE, independent_panel_rows, sensitivity_sentence_counts,
)
from .population_selection import (
    POPULATION_STATEMENT_NOT_HOST_CITED,
    AnalyzedPopulation,
    host_may_cite_population_statement,
    is_population_place,
    states_population_selection,
)
from .side_findings import (
    SideFinding,
    annotate_side_finding_leaks,
    side_finding_leaks,
)

_UNRESOLVED_EVIDENCE_PLACEHOLDER_RE = re.compile(
    r"\[evidence missing:\s*(?P<id>[^\]]+)\]"
)

_TBD_RE = re.compile(r"\[(?:TBD|TODO|TK)\]|\bTBD\b", re.IGNORECASE)

_EVIDENCE_REFERENCE_RE = re.compile(r"\{evidence:(?P<id>[^{}]+)\}")
_NUMBERED_STEP_ID_RE = re.compile(r"^(?P<ordinal>\d+)_(?P<suffix>.+)$")

_FORBIDDEN_INTERPRETIVE_TERMS = (
    "surprise",
    "surprising",
    "surprisingly",
    "unexpected",
    "unexpectedly",
    "interestingly",
    "notably",
    "striking",
    "strikingly",
)

_FORBIDDEN_INTERPRETIVE_RE = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in _FORBIDDEN_INTERPRETIVE_TERMS) + r")\b",
    re.IGNORECASE,
)
_MANUSCRIPT_METADATA_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*)?"
    r"(?:keywords?|key words|data\s+(?:and\s+code\s+)?availability|"
    r"code\s+availability|funding|conflicts?\s+of\s+interest|"
    r"acknowledg(?:e)?ments?|ethics\s+approval)"
    r"\s*(?:\*\*)?\s*[:：]?",
    re.I,
)
def _first_resolvable_name(
    resolvable: set[str], candidates: Sequence[str]
) -> Optional[str]:
    for candidate in candidates:
        if candidate in resolvable:
            return candidate
    for candidate in candidates:
        for name in sorted(resolvable):
            if candidate in name:
                return name
    return None


def _context_target_outcome_is_binary_like(context: ResearchContext) -> bool:
    target = str(getattr(context, "target_outcome", "") or "")
    variable = (
        context.variable(target) if target and hasattr(context, "variable") else None
    )
    source_concept = str(getattr(variable, "source_concept", "") or "").lower()
    description = str(getattr(variable, "description", "") or "").lower()
    dtype = str(getattr(variable, "dtype", "") or "").lower()
    question = (context.research_question or "").lower()
    haystack = " ".join([target.lower(), source_concept, description, question])
    non_binary_tokens = (
        "length of stay",
        "los",
        "time-to-event",
        "time to event",
        "survival",
        "cox",
        "hazard",
        "continuous",
        "mean difference",
    )
    if any(token in haystack for token in non_binary_tokens):
        return False
    if "float" in dtype and not any(
        token in haystack for token in ("binary", "event", "readmission")
    ):
        return False
    binary_tokens = (
        "binary",
        "event",
        "mortality",
        "death",
        "readmission",
        "readmit",
        "icu_death",
        "hospital_death",
    )
    return any(token in haystack for token in binary_tokens) or dtype in {
        "bool",
        "boolean",
    }


def _repair_unique_step_ordinal_placeholders(
    scaffold: str,
    *,
    resolvable: set[str],
) -> tuple[str, List[tuple[str, str]]]:
    """Repair only an off-by-ordinal citation with one exact semantic owner.

    Writer models sometimes preserve the full step name but invent the numeric
    prefix (for example ``03_feature_availability_flow`` when the registered
    step is ``02_feature_availability_flow``).  The suffix is the semantic step
    identity; it is safe to repair only when exactly one resolvable numbered
    step has that suffix.  No fuzzy spelling, substring, or nearest-neighbour
    match is permitted, and ambiguous suffixes remain unresolved.
    """

    by_suffix: Dict[str, set[str]] = {}
    for name in resolvable:
        match = _NUMBERED_STEP_ID_RE.fullmatch(str(name))
        if match is None:
            continue
        by_suffix.setdefault(match.group("suffix"), set()).add(str(name))

    text = scaffold
    repairs: List[tuple[str, str]] = []
    seen: set[str] = set()
    for match in _EVIDENCE_REFERENCE_RE.finditer(scaffold):
        old = match.group("id").strip()
        if old in seen or old in resolvable:
            continue
        seen.add(old)
        step_match = _NUMBERED_STEP_ID_RE.fullmatch(old)
        if step_match is None:
            continue
        candidates = sorted(by_suffix.get(step_match.group("suffix"), set()))
        if len(candidates) != 1:
            continue
        new = candidates[0]
        text = text.replace(
            "{evidence:" + old + "}",
            "{evidence:" + new + "}",
        )
        repairs.append((old, new))
    return text, repairs


def _repair_common_writer_placeholders(
    scaffold: str,
    *,
    context: ResearchContext,
    evidence: EvidenceStore,
    allowed_evidence_names: Optional[Sequence[str]] = None,
) -> tuple[str, List[tuple[str, str]]]:
    """Repair provable step ordinals and common prediction evidence aliases.

    The manuscript writer sometimes carries habits from association tasks
    (`table_one`, `outcome_rate`, `primary_association`) into prediction-model
    tasks. When the intended fact is already present in a registered prediction
    step summary, repair the placeholder before binding instead of letting the
    manuscript accumulate avoidable missing-evidence comments.
    """
    resolvable = set(
        evidence.resolvable_names()
        if allowed_evidence_names is None
        else allowed_evidence_names
    )
    text, repairs = _repair_unique_step_ordinal_placeholders(
        scaffold,
        resolvable=resolvable,
    )
    question = (context.research_question or "").lower()
    is_prediction = any(
        token in question
        for token in ("prediction", "predict", "auroc", "brier", "calibration")
    )
    if not is_prediction:
        return text, repairs

    prediction_summary = _first_resolvable_name(
        resolvable,
        (
            "01_model_training",
            "model_training",
            "model_performance",
            "prediction_performance",
            "statistic_step_summary",
            "research_context",
        ),
    )
    if prediction_summary is None:
        return text, repairs

    fallback_map: Dict[str, str] = {}
    if "table_one" not in resolvable and "research_context" in resolvable:
        fallback_map["table_one"] = "research_context"
    if "cohort_summary" not in resolvable and "research_context" in resolvable:
        fallback_map["cohort_summary"] = "research_context"
    if _context_target_outcome_is_binary_like(context):
        if "outcome_rate" not in resolvable:
            fallback_map["outcome_rate"] = prediction_summary
        if "outcome_incidence" not in resolvable:
            fallback_map["outcome_incidence"] = prediction_summary
    if "primary_association" not in resolvable:
        fallback_map["primary_association"] = prediction_summary

    for old, new in fallback_map.items():
        old_token = "{evidence:" + old + "}"
        if old_token not in text:
            continue
        text = text.replace(old_token, "{evidence:" + new + "}")
        repairs.append((old, new))
    return text, repairs


_METHOD_CITATION_REPAIR_RULES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (
        re.compile(
            r"\b(primary\s+(?:predictor|exposure)|exposure|predictor|"
            r"derived\s+from|variable[s]?)\b",
            re.I,
        ),
        (
            "01_define_cohort_and_derive",
            "define_cohort",
            "derive",
            "exposure",
            "clinical_semantics_resolution",
            "research_context",
            "00_probe",
        ),
    ),
    (
        re.compile(
            r"\b(primary\s+association|adjusted\s+association|"
            r"association\b.{0,100}\badjust(?:ment|ed)?\b|"
            r"logistic\s+regression|cox\s+regression|multivariable|"
            r"model\s+family|model(?:ed|ling|ing)?\b|regression)\b",
            re.I,
        ),
        (
            "04_primary_adjusted_association_model",
            "primary_association",
            "adjusted_association",
            "model",
            "00_probe",
        ),
    ),
    (
        re.compile(
            r"\b(sensitivity|robust(?:ness)?|alternative specification)\b", re.I
        ),
        (
            "05_sensitivity_comparison",
            "robustness_panel",
            "sensitivity",
        ),
    ),
    (
        re.compile(
            r"\b(missingness|data quality|imput(?:e|ation)|measurement)\b", re.I
        ),
        (
            "03_missingness_and_data_quality_audit",
            "missingness",
            "data_quality",
        ),
    ),
    (
        re.compile(
            r"\b(cohort|inclusion|exclusion|adult|stay-level|source table)\b", re.I
        ),
        (
            "01_define_cohort_and_derive",
            "table_one",
            "cohort",
            "00_probe",
            "research_context",
        ),
    ),
)


def _sentence_has_evidence_placeholder(sentence: str) -> bool:
    return "{evidence:" in sentence or "{{evidence:" in sentence


# Results-style conclusion markers. The methods-citation repair must not
# touch sentences that *claim findings* (performance, consistency,
# associations, effect conclusions) — those are the evidence filter's
# jurisdiction. Appending a Methods citation to an unsupported conclusion
# would launder it past the fail-closed result-sentence filter, and a
# warning-severity binding then blocks the manuscript text gate anyway.
_CONCLUSION_CLAIM_RE = re.compile(
    r"\b(indicat(?:e|es|ed|ing)|suggest(?:s|ed|ing)?|"
    r"demonstrat(?:e|es|ed|ing)|show(?:s|ed|ing)?|reveal(?:s|ed|ing)?|"
    r"consistent|robustly|we\s+(?:found|observed)|"
    r"was\s+associated|were\s+associated|performance\s+was|performed\s+well)\b",
    re.I,
)
# A sentence that REPORTS a numeric result (an effect estimate, CI, percentage,
# or p-value) must not be laundered past the fail-closed result-sentence filter
# with a Methods-step citation. This is intentionally narrow: it keys on
# reported *values* (a decimal, a percentage, a CI/p pattern), NOT on any bare
# digit. The broader `_looks_result_like_sentence` fires on any "\d", so it
# false-positives on numbered clinical concepts (Sepsis-3, SOFA-2, KDIGO stage
# 3, sep3_sofa2) that saturate ICU Methods prose — those are ordinary Methods
# sentences and must still receive their infrastructure citations.
_REPORTS_NUMERIC_RESULT_RE = re.compile(
    r"(\d+\.\d+"  # a decimal value (effect estimate, AUROC, median, ...)
    r"|\d+(?:\.\d+)?\s*%"  # a percentage
    r"|\bp\s*[<=>]\s*0?\.?\d"  # a p-value
    r"|95\s*%\s*ci"  # an explicit 95% CI
    r"|\bci\b\s*[:=]?\s*\d)",  # a CI reported with a value
    re.I,
)


def _append_evidence_citation(sentence: str, evidence_id: str) -> str:
    citation = f" {{evidence:{evidence_id}}}"
    match = re.search(r"([.!?。！？])(\s*)$", sentence)
    if match:
        return (
            sentence[: match.start(1)].rstrip()
            + citation
            + match.group(1)
            + match.group(2)
        )
    return sentence.rstrip() + citation


def _remove_unregistered_evidence_placeholders(
    text: str,
    *,
    allowed_evidence_ids: Sequence[str],
    on_remove: Callable[[int, str], None] | None = None,
) -> tuple[str, List[str]]:
    """Delete only evidence tokens absent from the current registry.

    The unchanged strict evidence gate remains responsible for the surrounding
    sentence. A result sentence left without a registered citation is still
    rejected; this helper only prevents one stale token from poisoning a
    sentence that already carries current evidence authority.
    """

    allowed = {
        str(evidence_id).strip()
        for evidence_id in allowed_evidence_ids
        if str(evidence_id).strip()
    }
    removed: List[str] = []

    def _replace(match: re.Match[str]) -> str:
        evidence_id = match.group("id").strip()
        if evidence_id in allowed:
            return match.group(0)
        removed.append(evidence_id)
        if on_remove is not None:
            on_remove(match.start("id"), evidence_id)
        return ""

    rewritten = re.sub(
        r"[ \t]*\{evidence:(?P<id>[^{}]+)\}",
        _replace,
        text,
    )
    return rewritten, removed


def _writer_repair_target_span(scaffold: str, target: str) -> Optional[Tuple[int, int]]:
    """Locate a policy-normalized rejected sentence in the original draft."""

    exact_start = scaffold.find(target)
    if exact_start >= 0:
        return exact_start, exact_start + len(target)
    tokens = [token for token in re.split(r"\s+", target.strip()) if token]
    if not tokens:
        return None
    match = re.search(r"\s+".join(re.escape(token) for token in tokens), scaffold)
    return (match.start(), match.end()) if match is not None else None


def _pending_target_spans(
    scaffold: str, sentences: Sequence[str], pending: Sequence[Any],
) -> List[Tuple[int, int]]:
    """Text the decisions still to apply remove or replace; none of it keeps a claim.

    A sentence to be cited stays as written, so it is not among them.  A
    sentence to be dropped takes the dependent sentences after it.
    """

    spans: List[Tuple[int, int]] = []
    for decision in pending:
        if decision.action == "cite" or decision.index >= len(sentences):
            continue
        span = _writer_repair_target_span(scaffold, sentences[decision.index])
        if span is None:
            continue
        if decision.action == "drop" and span[0] < span[1]:
            span = (span[0], contextual_sentence_deletion(scaffold, *span).end)
        spans.append(span)
    return spans


def _apply_writer_evidence_repair_decisions(
    scaffold: str,
    *,
    missing_sentences: Sequence[str],
    decisions: Sequence[Any],
    allowed_evidence_ids: Sequence[str] = (),
    allowed_claim_refs: Sequence[str] = (),
) -> tuple[str, List[Dict[str, object]]]:
    """Apply a validated writer citation/drop/claim decision without rewriting.

    ``decisions`` are :class:`WriterRepairDecision` values, which have already
    checked their own shape at construction; a mapping is accepted and coerced
    through the same constructor, so a decision is still validated exactly
    once. What is checked here is only what depends on *this* manuscript:
    whether the named ids are registered for this run, and whether the target
    sentence is still in this draft.

    The LLM chooses only among registered citations, one exact registered host
    claim, and deletion. This host function preserves every cited sentence
    byte-for-byte apart from removing unregistered evidence placeholders and
    appending the selected registered placeholders. Existing registered
    citations are preserved. A claim decision replaces the whole sentence
    with one exact host-issued token; no model-authored direction, population,
    number, or interpretation survives that replacement. When the sentence's
    block already states that token, the sentence is dropped instead, so the
    claim is not printed twice.
    """

    sentences = [str(sentence).strip() for sentence in missing_sentences]
    allowed_evidence = {
        str(evidence_id).strip()
        for evidence_id in allowed_evidence_ids
        if str(evidence_id).strip()
    }
    allowed_claims = {
        str(claim_ref).strip()
        for claim_ref in allowed_claim_refs
        if str(claim_ref).strip()
    }
    if len(decisions) != len(sentences):
        raise ValueError("writer evidence repair must decide every missing sentence")
    validated = coerce_writer_repair_decisions(decisions)
    rewritten = scaffold
    applied: List[Dict[str, object]] = []
    seen: set[int] = set()
    removed_context: set[str] = set()
    for position, decision in enumerate(validated):
        index = decision.index
        if index >= len(sentences) or index in seen:
            raise ValueError("writer evidence repair index is invalid or duplicated")
        if decision.action == "cite" and allowed_evidence and any(
            item not in allowed_evidence for item in decision.evidence_ids
        ):
            raise ValueError("cite decision requires registered allowed evidence ids")
        if decision.action == "claim" and decision.claim_ref not in allowed_claims:
            raise ValueError("claim decision requires an allowed claim_ref")
        target = sentences[index]
        target_span = _writer_repair_target_span(rewritten, target)
        if target_span is None:
            if " ".join(target.split()) in removed_context:
                seen.add(index)
                applied.append({
                    "index": index, "action": "drop", "evidence_ids": [],
                    "sentence": target[:500],
                    "reason_code": "writer_dependent_context_already_removed",
                })
                continue
            raise ValueError(
                "writer evidence repair target is absent from the current scaffold"
            )
        target_start, target_end = target_span
        matched_target = rewritten[target_start:target_end]
        action = decision.action
        evidence_ids = list(decision.evidence_ids)
        dependent_context_drops: tuple[str, ...] = ()
        reason_code = ""
        if action == "cite":
            replacement = matched_target
            if allowed_evidence:
                replacement, _ = _remove_unregistered_evidence_placeholders(
                    replacement,
                    allowed_evidence_ids=tuple(allowed_evidence),
                )
                replacement = replacement.lstrip(" \t")
            for evidence_id in evidence_ids:
                token = "{evidence:" + evidence_id + "}"
                if token not in replacement:
                    replacement = _append_evidence_citation(replacement, evidence_id)
        elif action == "claim":
            claim_ref = decision.claim_ref
            token = "{claim:" + claim_ref + "}"
            line_start = rewritten.rfind("\n", 0, target_start) + 1
            before_target = rewritten[line_start:target_start]
            labelled = re.match(
                r"^(?P<label>\*\*[^*\n]{1,80}:\*\*)\s+.+$",
                target,
            )
            if before_target.lstrip().startswith("#"):
                # Scientific findings do not belong in a manuscript title or
                # heading.  A model-selected claim is safely dropped here; the
                # unchanged strict gate still validates the remaining draft.
                replacement = ""
                action = "drop"
            elif claim_token_stands_in_block(
                rewritten, target_start, target_end, token,
                excluded=_pending_target_spans(rewritten, sentences, validated[position + 1:]),
            ):
                # The block already states this claim, e.g. the token the
                # rejected sentence restated sits on the next line.  A second
                # token would print the same host sentence twice.  Text a later
                # decision removes or replaces does not count.
                replacement = labelled.group("label") if labelled is not None else ""
                action = "drop"
                reason_code = "claim_already_stated_in_block"
            else:
                replacement = (
                    f"{labelled.group('label')}\n\n{token}"
                    if labelled is not None
                    else token
                )
        else:  # "drop" — the only remaining legal action
            replacement = ""
            deletion = contextual_sentence_deletion(rewritten, target_start, target_end)
            target_end = deletion.end
            dependent_context_drops = deletion.dependent_sentences
            removed_context.update(" ".join(item.split()) for item in dependent_context_drops)
        rewritten = rewritten[:target_start] + replacement + rewritten[target_end:]
        seen.add(index)
        applied.append(
            {
                # ``action`` is read back from the local name, not the
                # decision: a claim landing in a heading is demoted to a drop
                # above, and the receipt must record what was actually done.
                **decision.as_dict(),
                "action": action,
                "evidence_ids": evidence_ids,
                "sentence": target[:500],
                **({"dependent_context_drops": list(dependent_context_drops)}
                   if dependent_context_drops else {}),
                **({"reason_code": reason_code} if reason_code else {}),
            }
        )
    return rewritten, sorted(applied, key=lambda item: int(item["index"]))


def _best_methods_citation(sentence: str, resolvable: set[str]) -> Optional[str]:
    for pattern, candidates in _METHOD_CITATION_REPAIR_RULES:
        if not pattern.search(sentence):
            continue
        resolved = _first_resolvable_name(resolvable, candidates)
        if resolved:
            return resolved
    return None


def _repair_common_writer_citation_omissions(
    scaffold: str,
    *,
    evidence: EvidenceStore,
    allowed_evidence_names: Optional[Sequence[str]] = None,
    population: AnalyzedPopulation | None = None,
) -> tuple[str, List[Dict[str, str]]]:
    """Append evidence citations to common uncited Methods-style sentences.

    This is intentionally narrow. It repairs sentences that describe already
    registered analysis infrastructure — cohort/exposure derivation, model
    family, missingness/data-quality handling, or sensitivity design. It does
    not invent citations for free-form conclusions; if no matching registered
    evidence id is available, the strict evidence gate still blocks the draft.

    Where the manuscript states its population (Methods' study design and
    cohort, the Abstract's Methods), a sentence saying who was selected is
    cited only when the plan selected its rows by predicate (``population``).
    Otherwise every owner it could cite records the export or the research
    question, not a selection, so the host adds nothing: the sentence keeps
    the Writer's own citations, and the receipt lists it under
    ``population_statement_not_host_cited``.
    """
    resolvable = set(
        evidence.resolvable_names()
        if allowed_evidence_names is None
        else allowed_evidence_names
    )
    cite_population = host_may_cite_population_statement(population)
    repairs: List[Dict[str, str]] = []
    out_lines: List[str] = []
    in_metadata_section = False
    section = subsection = ""
    for raw_line in scaffold.splitlines():
        stripped = raw_line.strip()
        if re.match(r"^#{1,6}\s+", stripped):
            in_metadata_section = bool(_MANUSCRIPT_METADATA_LINE_RE.match(stripped))
            if re.match(r"^##\s", stripped):
                section, subsection = stripped, ""
            elif re.match(r"^###\s", stripped):
                subsection = stripped
            out_lines.append(raw_line)
            continue
        if (
            not stripped
            or stripped.startswith("```")
            or _MANUSCRIPT_METADATA_LINE_RE.match(stripped)
            or in_metadata_section
        ):
            out_lines.append(raw_line)
            continue
        sentences = re.split(r"(?<=[.!?。！？])\s+", raw_line)
        changed = False
        fixed: List[str] = []
        for sentence in sentences:
            if not sentence.strip() or _sentence_has_evidence_placeholder(sentence):
                fixed.append(sentence)
                continue
            if _CONCLUSION_CLAIM_RE.search(
                sentence
            ) or _REPORTS_NUMERIC_RESULT_RE.search(sentence):
                # Leave uncited conclusions AND result-bearing claims (an effect
                # estimate, a reported statistic, etc.) to the fail-closed
                # result-sentence filter (enforce_evidence_bound_scaffold) instead
                # of laundering them past it with a Methods-step citation. A
                # result sentence with no conclusion verb — e.g. one that states
                # an odds ratio value directly — must stay under the filter's
                # jurisdiction, not be tagged to a Methods step. The numeric guard
                # keys on reported values, so a Methods sentence that merely names
                # a numbered concept (Sepsis-3, SOFA-2) is still repaired.
                fixed.append(sentence)
                continue
            evidence_id = _best_methods_citation(sentence, resolvable)
            if not evidence_id:
                fixed.append(sentence)
                continue
            if (
                not cite_population
                and is_population_place(section=section, subsection=subsection, line=stripped)
                and states_population_selection(sentence)
            ):
                repairs.append(
                    {
                        "reason_code": POPULATION_STATEMENT_NOT_HOST_CITED,
                        "sentence": sentence.strip()[:500],
                    }
                )
                fixed.append(sentence)
                continue
            repaired = _append_evidence_citation(sentence, evidence_id)
            repairs.append(
                {
                    "evidence_id": evidence_id,
                    "sentence": sentence.strip()[:500],
                }
            )
            fixed.append(repaired)
            changed = True
        out_lines.append(
            " ".join(part.strip() for part in fixed if part.strip())
            if changed
            else raw_line
        )
    return "\n".join(out_lines), repairs


def _demote_unresolved_evidence_placeholders(
    bound_manuscript: str,
) -> tuple[str, List[str]]:
    """Convert ``[evidence missing: <id>]`` markers to HTML comments.

    The binder writes the bracket form so a human reviewer can see what
    the writer expected to cite. Downstream acceptance logic counts the
    bracket form as a binding failure (``evidence_binding_issue``), even
    when the analytic artefacts are all present and the manuscript only
    needs a stylistic clean-up. Demoting the markers to ``<!-- evidence
    missing: <id> -->`` comments preserves the trace inside the source
    file (so reviewers can still grep for it) while letting the
    rendered manuscript read cleanly and unblock the run. The full
    pre-demotion text is also kept on disk by the caller as
    ``manuscript_scaffold_bound_unfiltered.md`` for transparency.

    Returns the demoted manuscript text and the list of evidence ids
    that were demoted (in source order, with duplicates preserved so
    callers can report the true count).
    """
    demoted: List[str] = []

    def _replace(match: re.Match[str]) -> str:
        eid = match.group("id").strip()
        demoted.append(eid)
        return f"<!-- evidence missing: {eid} -->"

    rewritten = _UNRESOLVED_EVIDENCE_PLACEHOLDER_RE.sub(_replace, bound_manuscript)
    return rewritten, demoted


def _remove_tbd_sentences(bound_manuscript: str) -> tuple[str, List[str]]:
    """Drop manuscript sentences that still contain unresolved writer placeholders.

    The writer prompt already tells the model not to emit ``[TBD]``.
    Small local/free models still occasionally do it, and a journal-facing
    bound manuscript should never carry placeholders that look like
    results. We remove only the offending sentence fragments and keep the
    surrounding evidence-bound prose intact.
    """

    removed: List[str] = []
    cleaned_lines: List[str] = []
    for line in (bound_manuscript or "").splitlines():
        if not _TBD_RE.search(line):
            cleaned_lines.append(line)
            continue
        parts = re.split(r"(?<=[.!?。！？])\s+", line)
        kept: List[str] = []
        for part in parts:
            if _TBD_RE.search(part):
                stripped = part.strip()
                if stripped:
                    removed.append(stripped)
            else:
                kept.append(part)
        rewritten = " ".join(part for part in kept if part).strip()
        if rewritten:
            cleaned_lines.append(rewritten)
    return "\n".join(cleaned_lines).strip() + "\n", removed


_SCOPED_AVAILABILITY_FIELD = re.compile(r"table_one\.rows\[\d+\]\.(?:nonmissing_n|denominator_n)")

_NUMERIC_BIND_SKIP_CONTEXTS = (
    re.compile(r"\{evidence:[^}]*\}"),
    re.compile(r"\[\^[A-Za-z0-9_]+\]"),
    # Skip only Markdown syntax and a conventional outline ordinal, never the
    # entire heading. Result-bearing heading text must pass the same NumericClaim
    # binding as body prose (e.g. ``## Primary outcome: 12.4%``).
    re.compile(r"(?m)^\s*#{1,6}\s+(?:\d+(?:\.\d+)*[.)]\s+)?"),
    # Common hash notation such as SHA-256 is provenance metadata, not a
    # manuscript number. Skip it so the numeric binder does not flag the
    # hash width as an untraced result value.
    re.compile(r"(?i)\bsha[- ]?256\b"),
    # D1 (pilot 20260515 fix): after sentence-level evidence binding,
    # every {evidence:foo} becomes ``[label](evidence/foo.json
    # "sha256=DEADBEEF")``. The sha256 prefix matches the numeric
    # regex's exponent branch (``273e4341`` reads as ``273 * 10^4341``).
    # Skip the whole Markdown link target — href + title attribute —
    # so binder never sees those characters.
    re.compile(r"\(evidence/[^)]*\)"),
)

_SEMANTIC_HINTS = (
    (
        (re.compile(r"\babsolute\s+risk\b", re.IGNORECASE),),
        (re.compile(r"outcome_absolute_risks", re.IGNORECASE),),
    ),
    (
        (
            re.compile(r"\bodds\s+ratio\b", re.IGNORECASE),
            re.compile(r"\baOR\b"),
            re.compile(r"\bOR\b"),
        ),
        (
            re.compile(r"odds[_:. -]*ratio", re.IGNORECASE),
            re.compile(r"primary[_:. -]*or", re.IGNORECASE),
            re.compile(r"adjusted[_:. -]*or", re.IGNORECASE),
            re.compile(r"(^|[_:. -])or($|[_:. -])", re.IGNORECASE),
        ),
    ),
    (
        (
            re.compile(r"\bhazard\s+ratio\b", re.IGNORECASE),
            re.compile(r"\bHR\b"),
        ),
        (
            re.compile(r"hazard[_:. -]*ratio", re.IGNORECASE),
            re.compile(r"primary[_:. -]*hr", re.IGNORECASE),
            re.compile(r"adjusted[_:. -]*hr", re.IGNORECASE),
            re.compile(r"(^|[_:. -])hr($|[_:. -])", re.IGNORECASE),
        ),
    ),
    (
        (
            re.compile(r"\baverage\s+treatment\s+effect\b", re.IGNORECASE),
            re.compile(r"\bATE\b"),
            re.compile(r"\brisk\s+difference\b", re.IGNORECASE),
            re.compile(r"\brisk\s+ratio\b", re.IGNORECASE),
            re.compile(r"\btreatment\s+effect\b", re.IGNORECASE),
        ),
        (
            re.compile(r"average[_:. -]*treatment[_:. -]*effect", re.IGNORECASE),
            re.compile(r"(^|[_:. -])ate($|[_:. -])", re.IGNORECASE),
            re.compile(r"risk[_:. -]*difference", re.IGNORECASE),
            re.compile(r"risk[_:. -]*ratio", re.IGNORECASE),
            re.compile(r"treatment[_:. -]*effect", re.IGNORECASE),
        ),
    ),
    (
        (
            re.compile(r"\bcoefficient\b", re.IGNORECASE),
            re.compile(r"\bcoef\b", re.IGNORECASE),
            re.compile(r"\bbeta\b", re.IGNORECASE),
            re.compile(r"\bmean\s+difference\b", re.IGNORECASE),
        ),
        (
            re.compile(r"coefficient", re.IGNORECASE),
            re.compile(r"(^|[_:. -])coef($|[_:. -])", re.IGNORECASE),
            re.compile(r"(^|[_:. -])beta($|[_:. -])", re.IGNORECASE),
            re.compile(r"mean[_:. -]*difference", re.IGNORECASE),
        ),
    ),
    (
        (
            re.compile(r"\blength\s+of\s+stay\b", re.IGNORECASE),
            re.compile(r"\bLOS\b"),
        ),
        (
            re.compile(r"length[_:. -]*of[_:. -]*stay", re.IGNORECASE),
            re.compile(r"(^|[_:. -])los($|[_:. -])", re.IGNORECASE),
            re.compile(r"median[_:. -]*los", re.IGNORECASE),
            re.compile(r"mean[_:. -]*los", re.IGNORECASE),
        ),
    ),
    (
        (
            re.compile(r"\bmortality(?:\s+rate)?\b", re.IGNORECASE),
            re.compile(r"死亡率"),
        ),
        (re.compile(r"mortality", re.IGNORECASE),),
    ),
    (
        (
            re.compile(r"\bAUROC\b"),
            re.compile(r"\bAUC\b"),
        ),
        (
            re.compile(r"auroc", re.IGNORECASE),
            re.compile(r"(^|[_:. -])auc($|[_:. -])", re.IGNORECASE),
        ),
    ),
    (
        (
            re.compile(r"\bCI\b"),
            re.compile(r"\bconfidence\s+interval\b", re.IGNORECASE),
        ),
        (
            re.compile(r"ci[_:. -]*(low|lower|high|higher|upper)", re.IGNORECASE),
            re.compile(r"(low|lower|high|higher|upper)[_:. -]*ci", re.IGNORECASE),
            re.compile(r"(^|[_:. -])ci\[[01]\]$", re.IGNORECASE),
        ),
    ),
    (
        (
            re.compile(r"\bp\s*-?\s*value\b", re.IGNORECASE),
            re.compile(r"\bp\s*=", re.IGNORECASE),
        ),
        (re.compile(r"p[_:. -]*value", re.IGNORECASE),),
    ),
    (
        (re.compile(r"\bBrier\b", re.IGNORECASE),),
        (re.compile(r"brier", re.IGNORECASE),),
    ),
    (
        (
            re.compile(r"\b[nN]\s*="),
            re.compile(r"\b(?:patients|stays|cases)\b", re.IGNORECASE),
        ),
        (
            re.compile(r"(^|[_:. -])n($|[_:. -])", re.IGNORECASE),
            re.compile(r"count", re.IGNORECASE),
            re.compile(r"sample[_:. -]*size", re.IGNORECASE),
            re.compile(r"n[_:. -]*total", re.IGNORECASE),
        ),
    ),
)


def _spans_to_skip(text: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    for pat in _NUMERIC_BIND_SKIP_CONTEXTS:
        for m in pat.finditer(text):
            spans.append((m.start(), m.end()))
    return spans


def _position_is_inside(pos: int, spans: Sequence[Tuple[int, int]]) -> bool:
    return any(start <= pos < end for start, end in spans)


def _display_decimal_places(value_str: str) -> int:
    text = (value_str or "").strip().rstrip("%").replace(",", "")
    if not text or "e" in text.lower() or "." not in text:
        return 0
    frac = text.split(".", 1)[1]
    frac = re.sub(r"[^0-9].*$", "", frac)
    return len(frac)


def _parsed_numeric_literal(value_str: str) -> tuple[float, bool] | None:
    raw = value_str.strip()
    has_percent = raw.endswith("%")
    stripped = raw.rstrip("%").replace(",", "")
    unicode_scientific = re.fullmatch(
        r"(?P<coefficient>[-+]?(?:\d+(?:\.\d+)?|\.\d+))\s*[×x]\s*"
        r"10(?P<exponent>[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
        stripped,
    )
    if unicode_scientific is not None:
        superscript_digits = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
        try:
            coefficient = float(unicode_scientific.group("coefficient"))
            exponent = int(
                unicode_scientific.group("exponent").translate(superscript_digits)
            )
            return coefficient * (10.0**exponent), False
        except (OverflowError, ValueError):
            return None
    try:
        return float(stripped), has_percent
    except ValueError:
        return None


def _lookup_literal_for_numeric_match(
    text: str,
    *,
    match_end: int,
    value: str,
) -> str:
    """Return the literal used for NumericClaim lookup.

    Manuscripts often render percentages with a thin space or ordinary space
    before the percent sign ("9.4 %"). The numeric regex intentionally matches
    only the number in that form, but the claim registry stores prevalence as a
    proportion (0.094). Preserve the manuscript text while letting the matcher
    use percent semantics whenever the next non-space character is "%".
    """

    trailer = text[match_end : min(len(text), match_end + 8)]
    return f"{value}%" if re.match(r"\s*%", trailer) else value


def _claim_numeric_distance(
    claim: NumericClaim,
    value_str: str,
    *,
    tolerance: Optional[float] = None,
) -> Optional[float]:
    parsed = _parsed_numeric_literal(value_str)
    if parsed is None:
        return None
    canonical, has_percent = parsed
    raw = value_str.strip()
    candidates = [claim.canonical]
    if has_percent:
        # Numeric summaries legitimately use both fraction fields (0.36)
        # and already-scaled percentage fields (36.0). Keep both candidates;
        # the evidence-aware selector resolves any collision from the cited
        # step or evidence record rather than guessing the source unit.
        candidates.append(claim.canonical * 100.0)
    if claim.value == raw or canonical in candidates:
        return 0.0
    display_places = _display_decimal_places(value_str)
    display_abs_tol = 0.0
    if display_places > 0:
        display_abs_tol = 0.5 * (10 ** (-display_places))
    elif has_percent:
        display_abs_tol = 0.5
    window = tolerance if tolerance is not None else claim.tolerance
    distances: List[float] = []
    for candidate in candidates:
        if abs(candidate) > 1e-9:
            rel = abs(candidate - canonical) / abs(candidate)
        else:
            # Relative tolerance is undefined at zero.  Treating every
            # manuscript value below 1e-12 as relatively identical to zero
            # lets scientific-notation p-values bind to unrelated zero-count
            # audit fields.  Exact equality was handled above; near-zero
            # values may now match only through display-aware absolute
            # rounding below.
            rel = float("inf")
        abs_window = max(
            display_abs_tol,
            window * max(abs(candidate), abs(canonical)),
        )
        if rel <= window or abs(candidate - canonical) <= abs_window:
            distances.append(abs(candidate - canonical) / max(abs(candidate), 1e-9))
    return min(distances) if distances else None


def _candidate_claims_for_value(
    evidence: EvidenceStore,
    value_str: str,
    *,
    authoritative_claims: Optional[Sequence[NumericClaim]] = None,
) -> List[tuple[NumericClaim, float]]:
    candidates: List[tuple[NumericClaim, float]] = []
    claims = (
        evidence.numeric_claims()
        if authoritative_claims is None
        else authoritative_claims
    )
    for claim in claims:
        if (claim.source_field == "__easyicu_numeric_claim_overflow__"
                or _SCOPED_AVAILABILITY_FIELD.fullmatch(claim.source_field)):
            continue
        distance = _claim_numeric_distance(claim, value_str)
        if distance is not None:
            candidates.append((claim, distance))
    # A value that rounds to the printed digits outranks one that is only
    # inside the tolerance window: 5.487 is 5.48689, not a nearby 5.48378.
    displayed = [item for item in candidates if _rounds_to_literal(item[0], value_str)]
    return displayed or candidates


def _rounds_to_literal(claim: NumericClaim, value_str: str) -> bool:
    parsed = _parsed_numeric_literal(value_str)
    if parsed is None:
        return False
    printed, has_percent = parsed
    places = _display_decimal_places(value_str)
    half_digit = 0.5 * (10 ** -places) * (1 + 1e-9)
    values = [claim.canonical, claim.canonical * 100.0] if has_percent else [claim.canonical]
    return any(abs(value - printed) <= half_digit for value in values)


def _is_bibliographic_year_context(
    text: str,
    *,
    start: int,
    end: int,
    value: str,
) -> bool:
    """Return true for citation years that should not require NumericClaim.

    Evidence binding tracks study results, not bibliography metadata. Keep the
    check conservative so ordinary result years still surface as UNTRACED.
    """

    raw = (value or "").strip()
    if not re.fullmatch(r"(?:19|20)\d{2}", raw):
        return False
    year = int(raw)
    if year < 1900 or year > 2099:
        return False
    left = text[max(0, start - 80) : start]
    right = text[end : min(len(text), end + 80)]
    window = left + raw + right
    if re.search(r"\bet\s+al\.?,?\s*$", left, re.IGNORECASE):
        return True
    if re.search(r"\b[A-Z][A-Za-z'’-]+(?:\s+and\s+[A-Z][A-Za-z'’-]+)?\s*,\s*$", left):
        if re.search(r"^\s*(?:[);,\]]|and\b|;)", right):
            return True
    if re.search(
        r"\([^\)]*(?:et\s+al\.?|[A-Z][A-Za-z'’-]+(?:\s+and\s+[A-Z][A-Za-z'’-]+)?\s*,)\s*"
        + raw,
        window,
        re.IGNORECASE,
    ):
        return True
    return False


def _semantic_hint_score(context: str, claim: NumericClaim) -> int:
    source = claim.source_field
    score = 0
    for context_patterns, source_patterns in _SEMANTIC_HINTS:
        if not any(pattern.search(context) for pattern in context_patterns):
            continue
        if any(pattern.search(source) for pattern in source_patterns):
            score += 1
    score += _contextual_source_score(context, claim)
    return score


def _contextual_source_score(context: str, claim: NumericClaim) -> int:
    text = (context or "").lower()
    source = (claim.source_field or "").lower()
    step = (claim.step_id or "").lower()
    evidence_id = (claim.evidence_id or "").lower()
    score = 0

    if step and step in text:
        score += 20
    if evidence_id and evidence_id in text:
        score += 15

    if re.search(r"\bcomplete[-\s]?cases?\b", text):
        if "complete_case_flow.n_complete_case" in source:
            score += 8
        elif "n_final_model" in source:
            score += 5
        elif re.search(r"(?:primary_result\.n|modeled_n|primary_n)$", source):
            score += 3

    if "primary adjusted" in text or "primary specification" in text:
        if step.startswith("04_primary_adjusted"):
            score += 4
        if source.startswith("primary_or"):
            score += 3
        if "primary_result" in source:
            score += 1

    if "analysis cohort" in text or "analytic cohort" in text:
        if any(
            token in source
            for token in (
                "n_analysis_cohort",
                "analysis_cohort_n",
                "included_n",
                "n_final_model",
            )
        ):
            score += 5

    if re.search(r"\bsepsis[-\s]?3\b", text):
        if any(
            token in source
            for token in ("n_sepsis3", "sepsis3_positive", "sepsis3.events")
        ):
            score += 5
        if "sepsis3_prevalence" in source or "prevalence.sepsis3" in source:
            score += 4

    if re.search(r"\b(?:death|mortality)\b", text):
        if any(
            token in source
            for token in ("n_deaths", "death_positive", "death_n", "events")
        ):
            score += 5
        if "death_rate" in source or "death_prevalence" in source:
            score += 4

    if "risk ratio" in text:
        if "risk_ratio" in source:
            score += 6
    if "risk difference" in text:
        if "risk_difference" in source:
            score += 6

    if re.search(r"\b(?:confidence\s+interval|ci)\b", text):
        # primary_or_ci[0] is the same interval as primary_or_ci_low.
        if re.search(r"primary_or_ci(?:_(?:low|lower|high|upper)|\[[01]\])$", source):
            score += 6
        elif re.search(r"primary_ci_(?:low|lower|high|upper)$", source):
            score += 4
        elif re.search(r"ci_(?:low|lower|high|upper)$", source):
            score += 2
        if source.endswith("_from_summary"):
            score -= 1

    if re.search(r"\b(?:range|ranged|lower end|upper end|from)\b", text):
        if re.search(r"(?:^|[._-])range_(?:low|lower|high|upper)$", source):
            score += 7

    if re.search(r"\b(?:cohort[-\s]?restriction|los|length\s+of\s+stay)\b", text):
        if "worst_cohort_point_estimate" in source:
            score += 6
        elif "point_estimate" in source and "cohort" in step:
            score += 2

    context_source_pairs = (
        (
            r"\b(?:source\s+export|per-stay\s+export|source\s+cohort|source\s+population)\b",
            "cohort.n_stays",
        ),
        (r"\b(?:stays|icu\s+stays|stay-level)\b", "cohort.n_stays"),
        (r"\bpatients\b", "cohort.n_patients"),
        (r"\blactate\b", "variable_groups.lact."),
        (r"\b(?:temperature|temp)\b", "variable_groups.temp."),
        (r"\b(?:heart[-\s]?rate|hr)\b", "variable_groups.hr."),
        (r"\b(?:mean\s+arterial\s+pressure|map)\b", "variable_groups.map."),
    )
    for context_pattern, source_prefix in context_source_pairs:
        if not re.search(context_pattern, text):
            continue
        if source.startswith(source_prefix):
            score += 5
        elif (
            source_prefix in {"cohort.n_stays", "cohort.n_patients"}
            and source == "cohort.n_stays_and_patients"
        ):
            score += 5

    if "missingness" in text and ".missingness." in source:
        score += 3

    # A rounded display value can legitimately match several registered
    # numbers.  For example, ``0.5`` may be both an exact spline-knot
    # quantile and the one-decimal rendering of a 0.46 missingness fraction.
    # The scientific role named in the prose must outrank a merely nearby
    # value from another field; otherwise the binder creates a real hash for
    # the wrong fact.  Keep this rule vocabulary-based and case-neutral.
    if re.search(r"\b(?:spline[-\s]+)?knots?\b", text):
        if re.search(r"(?:^|[._-])spline[_-]?knot[_-]?quantiles?(?:\[|$)", source):
            score += 10
        elif ".missingness." in source:
            score -= 6
    return score


def _same_numeric_fact(candidates: Sequence[tuple[NumericClaim, float]]) -> bool:
    if not candidates:
        return False
    first = candidates[0][0]
    for claim, _ in candidates[1:]:
        if claim.step_id != first.step_id:
            return False
        if abs(claim.canonical - first.canonical) > max(
            claim.tolerance, first.tolerance
        ):
            return False
    return True


def _source_field_tiebreak_score(context: str, claim: NumericClaim) -> int:
    text = (context or "").lower()
    source = (claim.source_field or "").lower()
    score = 0
    universe_context = bool(
        re.search(
            r"\b(?:universe|source\s+(?:export|population)|before\s+analysis)\b",
            text,
        )
    )
    analysis_count_context = bool(
        re.search(
            r"\b(?:analysis|analy[sz]ed|analytic|modeled|modelled|validated|"
            r"final|primary|included|retained|eligible)\b",
            text,
        )
    )
    if analysis_count_context:
        for token in (
            "n_final_model",
            "modeled_n",
            "primary_result.n",
            "primary_n",
            "n_complete_case",
            "n_analysis_cohort",
            "analysis_cohort_n",
            "cohort_definition.analysis_cohort_n",
            "attrition.n_analysis_cohort",
        ):
            if token in source:
                score += 6
                break
        if re.search(r"(?:^|[._-])n_universe$", source) and not universe_context:
            score -= 6
        if any(token in source for token in ("raw", "candidate", "source_population")):
            score -= 2
    if re.search(r"\b(?:input|source)\s+rows?\b", text):
        if source.endswith("n_input_rows"):
            score += 9
        elif source.endswith("n_at_start_rows"):
            score += 6
    if re.search(
        r"\b(?:final\s+cohort|cohort\s+(?:comprised|included|consisted)|"
        r"retained\s+as|final\s+rows?)\b",
        text,
    ):
        if source.endswith("n_final_rows"):
            score += 9
        elif source.endswith("n_remaining_rows"):
            score += 6
        elif source.endswith(("cohort_n", "cohort_rows", "row_count")):
            score += 4
    if re.search(
        r"\b(?:measurement[-\s]?provenance|paired\s+values?|"
        r"discordan(?:ce|t)|provenance\s+checks?)\b",
        text,
    ):
        if source.endswith("comparison_n"):
            score += 8
    if universe_context and re.search(r"(?:^|[._-])n_universe$", source):
        score += 4
    if "analysis cohort" in text or "analytic cohort" in text:
        for token in (
            "n_analysis_cohort",
            "analysis_cohort_n",
            "included_n",
            "n_final_model",
        ):
            if token in source:
                score += 5
                break
    if re.search(r"\b(?:stays|patients|cohort|denominator)\b", text):
        if re.search(r"(?:^|[._-])(?:n|count|included_n|n_total|n_universe)$", source):
            score += 2
    if re.search(r"\bsepsis[-\s]?3\b", text):
        if any(
            token in source
            for token in ("n_sepsis3", "sepsis3_positive", "sepsis3.events")
        ):
            score += 5
    if re.search(r"\b(?:death|mortality)\b", text):
        if any(
            token in source
            for token in ("n_deaths", "death_positive", "death_n", "events")
        ):
            score += 5
    if "prevalence" in text and "prevalence" in source:
        score += 3
    if "missingness" in source or "coercion" in source or "overlap" in source:
        score -= 3
    if "[" in source:
        score -= 2
    return score


def _step_order_key(step_id: str) -> tuple[int, str]:
    match = re.match(r"^(\d+)", step_id or "")
    numeric = int(match.group(1)) if match else -1
    return (numeric, step_id or "")


def _claim_identity(claim: NumericClaim) -> str:
    return f"{claim.step_id}:{claim.source_field}@{claim.evidence_id}"


_CITED_EVIDENCE_RE = re.compile(r"\{evidence:(?P<id>[^}]+)\}")

#: The citation form the writer actually emits, once placeholders have been
#: rendered: ``[label](evidence/<evidence_id>__<filename>)``. The ``__`` join
#: is the EvidenceStore's own convention -- see
#: ``EvidenceStore._target_path``: ``base / f"{safe_id}__{safe_filename}"``.
#: The tail after the filename is ``[^)\n]*`` and not ``[^)\s]*`` because the
#: writer appends a title -- ``... "sha256=c962ff2e")`` -- so a space-stopping
#: tail matches nothing at all on a real manuscript.
_RENDERED_EVIDENCE_LINK_RE = re.compile(r"\]\(evidence/(?P<id>[^)\s/]+?)__[^)\n]*\)")


def _cited_evidence_ids(context: str) -> frozenset[str]:
    """Return the evidence ids this sentence explicitly cites.

    Both forms are read, because the placeholder form is not what survives to
    this point. Measured 2026-08-01 over all 115 recorded bound manuscripts:
    ``{evidence:<id>}`` appears **0** times and the rendered link form appears
    **541** times. So the caller's "the sentence names its source, restrict the
    candidates to it" rule -- and with it the only thing that could tell one
    step's estimate from another's when both registered the same number -- has
    never once fired on a real manuscript.

    canary37 is what that costs. Its Results sentence cited the primary model's
    own step summary, one line's worth of characters away from the value, and
    the primary estimate still went out as ambiguous across eleven candidate
    fields -- blocking a manuscript in which every other number had bound.
    """

    cited = {
        match.group("id").strip()
        for match in _CITED_EVIDENCE_RE.finditer(context or "")
    }
    cited.update(
        match.group("id").strip()
        for match in _RENDERED_EVIDENCE_LINK_RE.finditer(context or "")
    )
    return frozenset(value for value in cited if value)


def _verify_reproducibility_citations(manuscript, released):
    """Textual identifiers also require an exact line in their owning section."""
    identifier = RUN_REPRODUCIBILITY_EVIDENCE_ID
    if identifier not in manuscript:
        return
    verified_starts = {start for start, _, fact in released if fact.evidence_id == identifier}
    position = 0
    for line in manuscript.splitlines(keepends=True):
        if position not in verified_starts and identifier in line and any(
            identifier in (item.strip() for item in citation.split(","))
            for citation in _cited_evidence_ids(line)
        ):
            raise EvidenceEnforcementError("Software identity does not match its registered run provenance.")
        position += len(line)


def _evidence_lineage(evidence: EvidenceStore) -> Dict[str, frozenset[str]]:
    """Map each evidence id to itself plus its declared ancestor ids.

    A sentence citing a step's summary legitimately prints values the summary
    derived from that step's own table, so lineage — not identity — is the
    right scope. Lineage is *declared* at registration time, which is why it
    can be trusted here: an unrelated step cannot add itself to it after the
    fact.
    """

    direct: Dict[str, set[str]] = {}
    for record in evidence.records():
        parents = set(record.inputs or ())
        if record.script_evidence_id:
            parents.add(record.script_evidence_id)
        direct[record.evidence_id] = parents

    resolved: Dict[str, frozenset[str]] = {}

    def _walk(evidence_id: str, seen: frozenset[str]) -> frozenset[str]:
        if evidence_id in resolved:
            return resolved[evidence_id]
        if evidence_id in seen:  # defensive: a registration cycle
            return frozenset({evidence_id})
        ancestors = {evidence_id}
        for parent in direct.get(evidence_id, ()):  # noqa: SIM118
            ancestors |= _walk(parent, seen | {evidence_id})
        answer = frozenset(ancestors)
        resolved[evidence_id] = answer
        return answer

    for evidence_id in direct:
        _walk(evidence_id, frozenset())
    # A sentence may cite a registered alias rather than the canonical id.
    # Without the alias keys the citation would look unresolvable and scoping
    # would silently fall back to match-any.
    for alias, evidence_id in getattr(evidence, "_aliases", {}).items():
        if alias not in resolved and evidence_id in resolved:
            resolved[str(alias)] = resolved[evidence_id]
    return resolved


#: One citation in either form, used to walk the run that precedes a
#: sentence's own words.
_LEADING_CITATION_RE = re.compile(
    r"\s*(?:\{evidence:[^}\n]+\}|\[[^\]\n]*\]\(evidence/[^)\n]*\))"
)


def _sentence_cites_within_its_own_prose(context: str) -> bool:
    """Whether this sentence cites anything after its own words begin.

    The sentence window keeps the citation run on both sides of the prose,
    because the writer emits citations before a sentence as readily as after
    and position alone does not settle ownership.  For NARROWING that is right:
    an extra citation only costs recall.  For REFUSING it is not: a citation
    that merely terminates the previous sentence is not this sentence naming a
    source, and treating it as one blocks a number the sentence never
    misattributed.

    So strip the leading run and ask whether any citation remains.
    """

    text = context or ""
    cursor = 0
    while True:
        match = _LEADING_CITATION_RE.match(text, cursor)
        if match is None or match.end() <= cursor:
            break
        cursor = match.end()
    return bool(_cited_evidence_ids(text[cursor:]))


def _miscitation_detail(
    candidates: Sequence[tuple[NumericClaim, float]],
    *,
    context: str,
    lineage: Optional[Mapping[str, frozenset[str]]],
) -> Optional[Dict[str, List[str]]]:
    """Name the miscitation when a sentence cites a step that owns no such value.

    Three different failures currently leave the same mark on a manuscript:
    nobody registered this number, several registered claims tie for it, and
    the sentence cited a step that did not register it. Only the last is a
    writer error, and only the last can name its fix -- yet all three surfaced
    as "Manuscript numeric claims disagree with registered step_summary
    values", which names no sentence, no citation and no owner.

    MEASURED (e1 sepsis 10/10 and e3 KDIGO 11/11, both manuscripts written and
    both blocked by their own numeric audit): every remaining marker was the
    cohort size 94,458. The sentence

        The operational denominator comprised about 94,460 ICU stays represented in
        the supplied cohort definition {evidence:00_probe}.

    cites its own source, that source resolves, and restricting the 45
    candidates to its lineage leaves zero -- ``00_probe``'s two evidence files
    contain no 94458 at all. The binder was right to refuse. The writer
    attributed the cohort denominator to a step that has nothing to do with it,
    and writer.txt already carries the rule with this very number as its worked
    example, so the gap is not instruction: the writer gets no repair, and the
    failure never told anyone which step it should have cited instead.

    Returns the cited ids and the ids that DO own the value, or ``None`` when
    this is not a miscitation.
    """

    if not candidates or not lineage:
        return None
    # No separate empty-`cited` guard: an empty set resolves to an empty
    # `resolvable` on the next line and returns there. A mutation deleting the
    # extra check changed nothing, which is what a redundant line looks like.
    cited = _cited_evidence_ids(context)
    resolvable = sorted(item for item in cited if item in lineage)
    if not resolvable:
        # An unresolved placeholder is its own failure and never scoped
        # anything, so it cannot have caused this refusal.
        return None
    if _restrict_to_cited_evidence(candidates, cited=cited, lineage=lineage):
        return None
    owners = sorted(
        {
            str(claim.step_id or claim.evidence_id or "")
            for claim, _ in candidates
            if (claim.step_id or claim.evidence_id)
        }
    )
    return {"cited": resolvable, "owned_by": owners}


def _restrict_to_cited_evidence(
    candidates: Sequence[tuple[NumericClaim, float]],
    *,
    cited: frozenset[str],
    lineage: Mapping[str, frozenset[str]],
) -> list[tuple[NumericClaim, float]]:
    """Keep only claims the sentence's own citation can vouch for.

    Without this the binder answers "does this number exist anywhere in the
    run?" A sentence reading ``the primary model achieved an AUROC of 0.85
    {evidence:primary_model}`` would happily bind 0.85 to the *sensitivity*
    step that actually produced it, and the numeric auditor — which also
    matched across all steps — would agree. The manuscript then carries a real,
    registered, correctly-hashed number attached to the wrong model.
    """

    # Only citations that resolve to a registered record can scope anything.
    # An unresolved placeholder is a different failure with its own finding;
    # treating it as a scope would untrace every number in the sentence and
    # bury the real cause.
    resolvable = frozenset(item for item in cited if item in lineage)
    if not resolvable:
        return list(candidates)
    # Union of each cited record with its declared ancestors. The direction
    # matters: citing a derived summary vouches for the table it was computed
    # from, but citing that table does not vouch for every later record that
    # happened to consume it.
    in_scope: frozenset[str] = frozenset().union(
        *(lineage.get(item, frozenset({item})) for item in resolvable)
    )
    return [
        (claim, distance)
        for claim, distance in candidates
        if claim.evidence_id in in_scope
    ]


def _quantity_compatible_candidates(
    candidates: Sequence[tuple[NumericClaim, float]],
    *,
    prose_kind: Optional[NumericQuantityKind],
) -> List[tuple[NumericClaim, float]]:
    """Keep only equal-valued claims whose field reports what the prose names.

    Equal value is not identity. With ``median_age=60`` and ``n_deaths=12``
    registered, "the cohort included 60 patients" bound to the median age and
    "the median age was 12.0 years" bound to the death count: the cited
    evidence left one equal-valued candidate and a single candidate was
    accepted outright, footnote and all. Applied before selection, so a lone
    candidate of the wrong kind is untraced exactly like a missing one.
    """

    return [
        (claim, distance)
        for claim, distance in candidates
        if not quantity_kind_refuses_claim(prose_kind, claim)
    ]


def _select_numeric_claim(
    *,
    candidates: Sequence[tuple[NumericClaim, float]],
    context: str,
    previous_step_id: Optional[str],
    lineage: Optional[Mapping[str, frozenset[str]]] = None,
    prose_effect_scale: Optional[NumericEffectScale] = None,
    prose_estimand: Optional[NumericEstimand] = None,
) -> tuple[Optional[NumericClaim], bool]:
    """Return ``(claim, ambiguous)`` for one manuscript numeric literal."""

    candidates = [
        (claim, distance)
        for claim, distance in candidates
        if not (
            prose_effect_scale is not None
            and claim.effect_scale is not prose_effect_scale
        )
        and not (prose_estimand is not None and claim.estimand is not prose_estimand)
    ]
    if not candidates:
        return None, False

    cited = _cited_evidence_ids(context)
    if cited and lineage:
        scoped = _restrict_to_cited_evidence(candidates, cited=cited, lineage=lineage)
        if not scoped:
            # The sentence names its source and no candidate belongs to it.
            # Binding the value anyway would attach a foreign step's number to
            # this claim, so it stays untraced.
            #
            # Unless it named nothing. The window deliberately keeps the run of
            # citations on BOTH sides, because the writer puts them before a
            # sentence as readily as after and position alone does not identify
            # ownership. The comment defending that called an extra citation a
            # recall cost that "cannot by itself produce a wrong bind" -- true,
            # and beside the point: at this gate a lost bind is not a cost, it
            # is a blocked manuscript.
            #
            # MEASURED (e3 KDIGO, 11/11 steps, manuscript written): the Results
            # sentence carrying the primary estimate is, in the pre-binding
            # text, exactly
            #
            #   {evidence:03_stage_stratified_mortality_distribution} In the
            #   adjusted primary analysis, ... (odds ratio, 6.48; 95% CI,
            #   6.02-6.97).
            #
            # -- no citation of its own, only the previous sentence's trailing
            # one. All three of its numbers scoped to step 03's lineage, which
            # owns none of them, and went out ambiguous. The manuscript was
            # blocked on a premise that was false: this sentence never named a
            # source. So refuse only when the sentence actually cited something
            # itself; a purely inherited citation may narrow, never veto.
            if _sentence_cites_within_its_own_prose(context):
                return None, True
        else:
            candidates = scoped

    if len(candidates) == 1:
        return candidates[0][0], False

    remaining = list(candidates)
    semantic_scores = [
        (_semantic_hint_score(context, claim), claim, distance)
        for claim, distance in remaining
    ]
    best_semantic = max(score for score, _, _ in semantic_scores)
    if best_semantic > 0:
        remaining = [
            (claim, distance)
            for score, claim, distance in semantic_scores
            if score == best_semantic
        ]
        if len(remaining) == 1:
            return remaining[0][0], False

    best_distance = min(distance for _, distance in remaining)
    remaining = [
        (claim, distance)
        for claim, distance in remaining
        if abs(distance - best_distance) <= 1e-12
    ]
    if len(remaining) == 1:
        return remaining[0][0], False

    if previous_step_id:
        same_step = [
            (claim, distance)
            for claim, distance in remaining
            if claim.step_id == previous_step_id
        ]
        if same_step:
            remaining = same_step
            if len(remaining) == 1:
                return remaining[0][0], False

    best_step = max(_step_order_key(claim.step_id) for claim, _ in remaining)
    remaining = [
        (claim, distance)
        for claim, distance in remaining
        if _step_order_key(claim.step_id) == best_step
    ]
    if len(remaining) == 1:
        return remaining[0][0], False

    if _same_numeric_fact(remaining):
        ranked = sorted(
            remaining,
            key=lambda item: (
                -_source_field_tiebreak_score(context, item[0]),
                len(item[0].source_field or ""),
                item[0].source_field or "",
            ),
        )
        distinct_fields = {claim.source_field or "" for claim, _ in remaining}
        evidence_ids = {claim.evidence_id or "" for claim, _ in remaining}
        owner_is_cited = any(
            token and token.lower() in context.lower()
            for claim, _ in remaining
            for token in (claim.step_id, claim.evidence_id)
        )
        # Collapse same-step/same-value candidates only when the pick is
        # semantically defensible: either every candidate carries the same
        # source field (true duplicate registrations), the ranked winner has a
        # positive field-token score tying it to the prose context, or the
        # sentence explicitly cites the single immutable evidence record that
        # owns all remaining same-value fields. The latter covers one step
        # summary exposing the same denominator in its cohort, audit, and
        # input-binding sections without permitting a pick across records.
        # A zero-score tie between opaque, differently named fields must
        # stay ambiguous — a lexicographic pick is not provenance.
        if (
            len(distinct_fields) == 1
            or _source_field_tiebreak_score(context, ranked[0][0]) > 0
            or (len(evidence_ids) == 1 and owner_is_cited)
        ):
            return ranked[0][0], False

    return None, True


_NUMERIC_PARAGRAPH_BOUNDARY = r"(?P<paragraph>\r?\n[^\S\r\n]*\r?\n)"
_NUMERIC_SENTENCE_BOUNDARY_RE = re.compile(rf"[.!?](?=\s|$)|{_NUMERIC_PARAGRAPH_BOUNDARY}")

_EFFECT_SCALE_PHRASE_PATTERNS = {
    NumericEffectScale.ODDS_RATIO: re.compile(r"\bodds[\s-]+ratios?\b", re.I),
    NumericEffectScale.HAZARD_RATIO: re.compile(r"\bhazard[\s-]+ratios?\b", re.I),
    NumericEffectScale.RISK_RATIO: re.compile(
        r"\b(?:risk[\s-]+ratios?|relative[\s-]+risks?)\b", re.I
    ),
}
_CI_MARKER = r"(?:95\s*%\s*(?:CI|confidence\s+interval)|confidence\s+interval)"
_PLAIN_PROSE_NUMBER = r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)%?"

# A ratio label governs the ratio's own numbers: its estimate and interval.
# The numbers below report something else, so the label must not narrow them
# to ratio claims; narrowed, a step, coordinate or count stays untraced and the
# strict binder blocks its sentence.
#: A p-value, standard error or count named just before the number.
_STATISTIC_BEFORE_RE = re.compile(
    r"\b(?:(?:p|SE|standard\s+error)\s*[<=>:]?|n\s*[=:])\s*$", re.I
)
#: A count noun just after the number: "about 1,230 patients", "about 310 events".
_COUNT_AFTER_RE = re.compile(
    r"\s*(?:(?:icu|hospital)\s+)?"
    r"(?:patients?|stays?|admissions?|observations?|rows?|groups?"
    r"|events?|deaths?|cases?|participants?|subjects?|individuals?"
    r"|encounters?|episodes?)\b",
    re.I,
)
_RANGE_WORD = r"(?:–|—|-|to\b|and\b|through\b|versus\b|vs\b\.?)"
_TIME_WORD = r"(?:day|hour|week|month|year)s?"
#: A unit's first token; a slash unit ("mmol/L", "mL/kg/h") starts with one. No
#: letter, digit or hyphen may follow, so "U-shaped" names no unit.
_UNIT_OF_MEASURE = (
    r"(?:%|(?:percent|per\s?cent|percentage\s+points?"
    r"|mm\s?Hg|cm\s?H2O|kPa|[mµμunp]?mol|[mµμunpk]?g|mcg|[mµμd]?L|ml|[mµμ]?IU|[mk]?U"
    r"|m?Eq|cm|mm|°[CF]|bpm|cells|copies|beats|breaths"
    r"|SDs?|standard\s+deviations?|units?|points?"
    r"|seconds?|minutes?|min|hours?|hrs?|h|days?|d|weeks?|wks?|months?|mos?"
    r"|years?|yrs?|y)(?![\w-]))"
)
#: A step ("per 500 U/L") or a time coordinate ("day 120", "days 14 to 120").
#: A time word that is itself the unit of a number ("at 90 days") is not one.
_STEP_OR_TIME_BEFORE_RE = re.compile(
    r"(?:\bper[\s-]*"
    r"|(?:^|[^\d\s-])\s*\b" + _TIME_WORD + r"\s+"
    r"|\b" + _TIME_WORD + r"\s+" + _PLAIN_PROSE_NUMBER + r"\s*" + _RANGE_WORD + r"\s*"
    r")$",
    re.I,
)
#: A unit of measure after the number, or after the other end of its range or
#: contrast: "139 mmol/L", "180-day", "23.4%", "133.4 versus 139 mmol/L".
_UNIT_AFTER_RE = re.compile(
    r"\s*(?:" + _RANGE_WORD + r"\s*" + _PLAIN_PROSE_NUMBER + r"\s*)?-?\s*"
    + _UNIT_OF_MEASURE
)


def _is_step_or_time_coordinate(text: str, *, start: int) -> bool:
    """Whether the words just before a number make it a step or time coordinate.

    Neither is a ratio, an estimate or an interval endpoint, even after an
    interval. Like the unit pattern, this one is anchored at the number and
    reads past the sentence splitter, which takes the "." of "vs." for a full
    stop.
    """

    return bool(_STEP_OR_TIME_BEFORE_RE.search(text[max(0, start - 40) : start]))


def _reports_no_ratio(
    text: str, *, start: int, end: int, sentence_start: int, sentence_end: int
) -> bool:
    """Whether the prose marks this number as something other than a ratio."""

    if text[start:end].endswith("%"):
        return True
    if _STATISTIC_BEFORE_RE.search(
        text[max(sentence_start, start - 24) : start]
    ) or _COUNT_AFTER_RE.match(text[end : min(sentence_end, end + 32)]):
        return True
    return _is_step_or_time_coordinate(text, start=start) or bool(
        _UNIT_AFTER_RE.match(text[end : end + 40])
    )


def _prose_effect_scale(
    text: str, *, start: int, end: int
) -> Optional[NumericEffectScale]:
    """Resolve the scale label governing one numeric mention.

    Scale is mention-local rather than sentence-global: a results sentence may
    legitimately report OR, HR, and RR together. A following label is used only
    when it is directly postfix to the number; otherwise the latest preceding
    label governs the point estimate and any CI endpoints that follow it. A
    number the prose marks as a statistic, count, percentage, step, coordinate
    or other quantity has no ratio scale.
    """

    abbreviation_scales = {
        "OR": NumericEffectScale.ODDS_RATIO,
        "HR": NumericEffectScale.HAZARD_RATIO,
        "RR": NumericEffectScale.RISK_RATIO,
    }
    context_start = 0
    for boundary in _NUMERIC_SENTENCE_BOUNDARY_RE.finditer(text, 0, start):
        context_start = boundary.end()
    next_boundary = _NUMERIC_SENTENCE_BOUNDARY_RE.search(text, end)
    context_end = next_boundary.start() if next_boundary is not None else len(text)
    context = text[context_start:context_end]
    if _reports_no_ratio(
        text,
        start=start,
        end=end,
        sentence_start=context_start,
        sentence_end=context_end,
    ):
        return None
    mentions: list[tuple[int, int, NumericEffectScale]] = []
    for scale, pattern in _EFFECT_SCALE_PHRASE_PATTERNS.items():
        mentions.extend(
            (context_start + match.start(), context_start + match.end(), scale)
            for match in pattern.finditer(context)
        )
    mentions.extend(
        (
            context_start + match.start(),
            context_start + match.end(),
            abbreviation_scales[match.group(0)],
        )
        for match in re.finditer(r"\b(?:OR|HR|RR)\b", context)
    )
    if not mentions:
        return None

    following = sorted(
        (item for item in mentions if item[0] >= end), key=lambda x: x[0]
    )
    if following:
        label_start, _label_end, scale = following[0]
        between = text[end:label_start]
        if len(between) <= 12 and re.fullmatch(r"[\s()\[\],:=-]*", between):
            return scale
    preceding = [item for item in mentions if item[1] <= start]
    if not preceding:
        return None
    latest_end = max(item[1] for item in preceding)
    scales = {item[2] for item in preceding if item[1] == latest_end}
    return next(iter(scales)) if len(scales) == 1 else None


def _prose_numeric_estimand(
    text: str, *, start: int, end: int
) -> Optional[NumericEstimand]:
    """Classify an explicitly labelled point estimate or ordered CI endpoint."""

    if _is_step_or_time_coordinate(text, start=start):
        return None
    prefix = text[max(0, start - 180) : start]
    suffix = text[end : min(len(text), end + 100)]
    separator = r"(?:-|–|—|\bto\b)"
    if re.search(_CI_MARKER + r".{0,50}$", prefix, flags=re.I | re.S):
        if re.match(r"\s*" + separator + r"\s*" + _PLAIN_PROSE_NUMBER, suffix):
            return NumericEstimand.CONFIDENCE_INTERVAL_LOWER
    if re.search(
        _CI_MARKER + r".{0,80}?" + _PLAIN_PROSE_NUMBER + r"\s*" + separator + r"\s*$",
        prefix,
        flags=re.I | re.S,
    ):
        return NumericEstimand.CONFIDENCE_INTERVAL_UPPER
    if re.search(
        r"(?:\b(?:OR|HR|RR)\b|\b(?:odds|hazard|risk)[\s-]+ratio)"
        r"\s*(?:=|:|,|\bof\b|\bwas\b)\s*$",
        prefix,
        flags=re.I,
    ):
        return NumericEstimand.POINT_ESTIMATE
    return None


def _numeric_sentence_context(text: str, *, start: int, end: int) -> str:
    """Return the current prose sentence for evidence-aware disambiguation.

    A fixed character window can include the citation from the previous
    sentence while truncating the current sentence's trailing evidence link.
    That makes a repeated denominator appear to belong to the wrong step.
    Sentence boundaries keep the exact local citation and exclude neighbouring
    claims. The cap only limits pathological generated run-on prose.

    The window then reaches PAST the terminal period through the evidence
    links that immediately follow it, because that is where the writer puts
    them. canary37 is the recorded cost: its Results sentence ended
    ``... from 1.02 to 2.39.`` and the citation naming the owning step sat
    just after the period, so the sentence window saw no citation at all, the
    cited-evidence restriction never ran, and the primary estimate stayed
    ambiguous across eleven candidate fields -- blocking a manuscript in which
    every other number had bound. Only links are absorbed, and only while they
    are unbroken by prose, so the next sentence's words can never enter.
    """

    context_start, context_end = _numeric_sentence_bounds(
        text,
        start=start,
        end=end,
    )
    return text[context_start:context_end]


def _numeric_sentence_bounds(
    text: str, *, start: int, end: int,
) -> Tuple[int, int]:
    """Locate local evidence for STRICT numeric binding."""

    context_start = 0
    for match in _NUMERIC_SENTENCE_BOUNDARY_RE.finditer(text, 0, start):
        context_start = match.end()
    # The leading run of citations is KEPT, not skipped. Skipping it was a
    # symmetry argument, and canary39 refuted it on a real manuscript: the
    # writer puts a citation before a sentence as readily as after, and there
    # the value's true owner sat BEFORE while the citation after it belonged to
    # the next sentence. Position does not identify ownership, so both
    # neighbouring runs stay in scope. That is safe because the restriction
    # below only ever NARROWS the candidate set: an extra citation costs recall,
    # it cannot by itself produce a wrong bind.
    next_boundary = _NUMERIC_SENTENCE_BOUNDARY_RE.search(text, end)
    context_end = next_boundary.end() if next_boundary is not None else len(text)
    if next_boundary is not None and next_boundary.group("paragraph") is not None:
        # A paragraph can end without punctuation. Do not start a citation walk
        # after consuming its blank line: that would borrow the next owner.
        context_end = next_boundary.start()
    else:
        context_end = _extend_through_trailing_citations(text, context_end)
    max_chars = 1600
    context_start = max(context_start, start - max_chars)
    context_end = min(context_end, end + max_chars)
    return context_start, context_end


#: Claim expansion emits raw evidence placeholders; manuscript rendering emits
#: Markdown links. Both must remain in scope after the sentence's period, or
#: the strict binder loses the cited owner of otherwise verified numeric claims.
#: Allow a single folded line, but never a blank line or following prose.
_TRAILING_CITATION_RE = re.compile(
    r"[^\S\r\n]*(?:\r?\n[^\S\r\n]*)?"
    r"(?:\[[^\]\n]*\]\(evidence/[^)\n]*\)|\{evidence:[^}\n]+\})"
)


def _extend_through_trailing_citations(text: str, context_end: int) -> int:
    """Extend a sentence window over the citations written after its period.

    Only evidence links and placeholders in the same paragraph are absorbed;
    a blank line or other token stops the walk before following claims.
    """

    cursor = context_end
    while True:
        match = _TRAILING_CITATION_RE.match(text, cursor)
        if match is None or match.end() <= cursor:
            # A pattern that can match the empty string would spin here
            # forever. The one above cannot -- it requires a citation token --
            # but a walk that trusts a regex to advance is one edit away from
            # hanging the writer phase, and a mutation of exactly that shape
            # did hang this test suite.
            return cursor
        cursor = match.end()


_PREDICTION_METRIC_VALUE_RE = re.compile(
    r"\b(?:(?P<auroc>AUROC|AUC)|(?P<brier_score>Brier(?: score)?)|"
    r"(?P<average_precision>average precision)|(?P<calibration_intercept>calibration intercept)|"
    r"(?P<calibration_slope>calibration slope))\b"
    r"(?:[ \t]+estimate)?(?:[ \t]+(?:was|of))?[ \t]*[=:]?[ \t]*"
    r"(?P<value>[-+]?(?:\d+\.\d+|\.\d+))(?![\deE]|\.\d|[ \t]*%)",
    re.I,
)
_METRIC_REBOUND = "evidence_token_rebound_to_registered_source"
PREDICTION_SENTENCE_REPLACED = "prediction_sentence_replaced_with_registered_performance"
_PREDICTION_PROSE_PREFIX_RE = re.compile(
    r"(?:[ \t]*(?:#{1,6}[ \t]+[^\n]*)?\r?\n)*[ \t]*"
    r"(?:\*\*[^*\n]+:\*\*[ \t]*)?(?:[-*+][ \t]+)?"
)


def _metric_matches_printed_value(claim: NumericClaim, printed: Decimal) -> bool:
    canonical = Decimal(str(claim.canonical))
    if not canonical.is_finite():
        return False
    try:
        registered = Decimal(claim.value)
    except InvalidOperation:
        registered = canonical
    # Summary float literals can be abbreviated at registration. Retain the
    # source literal only when it agrees with the stored canonical value.
    if not registered.is_finite() or float(registered) != claim.canonical:
        registered = canonical
    places = -printed.as_tuple().exponent
    with localcontext(rounding=ROUND_HALF_EVEN):
        return Decimal(format(registered, f".{places}f")) == printed


def rebind_prediction_metric_citations(
    scaffold: str, *, evidence: EvidenceStore, per_step_records: Sequence[Mapping[str, Any]],
    plan: AnalysisPlan | None = None, registered_facts: Sequence[DescriptiveReportFact] = (),
) -> tuple[str, list[ValidationFinding]]:
    """Repair attribution before STRICT binding, using only current registered results."""
    skip_spans = _spans_to_skip(scaffold)
    sentences: dict[tuple[int, int], list[tuple[PredictionMetricId, str]]] = {}
    for match in _PREDICTION_METRIC_VALUE_RE.finditer(scaffold):
        if _position_is_inside(match.start(), skip_spans):
            continue
        start, end = match.span("value")
        metric = next(key for key in PredictionMetricId if match[key.value] is not None)
        bounds = _numeric_sentence_bounds(scaffold, start=start, end=end)
        sentences.setdefault(bounds, []).append((metric, match["value"]))
    if not sentences:
        return scaffold, []

    from .descriptive_report_facts import descriptive_table_numeric_claims
    from .prediction_report_facts import (
        PREDICTION_PERFORMANCE_PRODUCT,
        planned_prediction_metric_owner,
        planned_prediction_metric_tables,
        planned_prediction_steps,
    )

    claims = (
        *evidence.authoritative_numeric_claims(per_step_records),
        *descriptive_table_numeric_claims(evidence, per_step_records),
    )
    resolvable = set(evidence.current_resolvable_names(per_step_records))
    aliases = evidence.aliases()
    steps = planned_prediction_steps(plan)
    tables = planned_prediction_metric_tables(evidence, per_step_records, steps) if steps else {}
    host_sentences = {fact.scaffold for fact in registered_facts}
    performance = {
        field: fact.scaffold for fact in registered_facts
        if fact.product_id == PREDICTION_PERFORMANCE_PRODUCT
        and fact.step_id in steps and steps[fact.step_id].planned_analysis_role == "primary"
        and "Results" in fact.required_result_sections and fact.evidence_id in resolvable
        and fact.evidence_id in tables.get(fact.step_id, ())
        for field in fact.source_fields[:1] if registered_prediction_metric_id(field) is not None
    }
    claims_by_metric: dict[PredictionMetricId, list[NumericClaim]] = {}
    for claim in claims:
        metric = registered_prediction_metric_id(claim.source_field)
        if metric is not None and claim.evidence_id in resolvable and (not steps or claim.step_id in steps):
            claims_by_metric.setdefault(metric, []).append(claim)
    edits = []
    findings = []
    for (start, end), metrics in sentences.items():
        sentence = scaffold[start:end]
        # Leading citations may terminate the previous sentence.
        local_start = 0
        while leading := _LEADING_CITATION_RE.match(sentence, local_start):
            local_start = leading.end()
        prose_start = _PREDICTION_PROSE_PREFIX_RE.match(sentence, local_start).end()
        if sentence[prose_start:].strip() in host_sentences:
            continue
        tokens = list(_CITED_EVIDENCE_RE.finditer(sentence, local_start))
        if not tokens or any(token["id"].strip() not in resolvable for token in tokens):
            continue
        cited = {token["id"].strip() for token in tokens}
        in_scope = {aliases.get(name, name) for name in cited}
        required_owners = set()
        needs_rebind = False
        problem = None
        for metric, literal in metrics:
            printed = Decimal(literal)
            owners = {
                claim.evidence_id: claim.step_id for claim in claims_by_metric.get(metric, ())
                if _metric_matches_printed_value(claim, printed)
            }
            if scoped := owners.keys() & in_scope:
                required_owners.update(scoped)
                continue
            owner = planned_prediction_metric_owner(owners, steps, tables)
            if owner is None:
                if not (performance or owners or _candidate_claims_for_value(evidence, literal, authoritative_claims=claims)):
                    needs_rebind = False
                    break
                problem = (
                    "The cited prediction metric has no unique verified source for the printed value.",
                    {"metric": metric.value, "reason_code": (
                        "ambiguous_registered_metric_owner" if owners else "no_registered_metric_value"
                    )},
                )
                break
            required_owners.add(owner)
            needs_rebind = True
        else:
            if not needs_rebind:
                continue
            if len(tokens) != 1 or len(required_owners) != 1:
                problem = (
                    "The prediction metrics do not resolve to a single replacement citation.",
                    {"reason_code": "prediction_metric_citation_scope_ambiguous"},
                )
        if problem is not None and performance:
            replacement = tuple(dict.fromkeys(performance[metric.value] for metric, _ in metrics
                                              if metric.value in performance))
            edits.append((start + prose_start, end, " ".join(replacement or (next(iter(performance.values())),))))
            code = PREDICTION_SENTENCE_REPLACED
            message = "Replaced a prediction sentence with verified primary performance from the plan."
        elif problem is not None:
            message, detail = problem
            findings.append(ValidationFinding(
                validator="manuscript_numeric_auditor", severity="error", message=message, detail=detail,
            ))
            continue
        elif needs_rebind and len(tokens) == 1 and len(required_owners) == 1:
            token = tokens[0]
            owner = next(iter(required_owners))
            edits.append((start + token.start(), start + token.end(), f"{{evidence:{owner}}}"))
            code = _METRIC_REBOUND
            message = "Rebound a prediction metric citation to its unique verified source."
        else:
            continue
        findings.append(ValidationFinding(
            validator="manuscript_numeric_auditor", severity="warning", message=message,
            detail={"reason_code": code, "editorial_open_items": [{
                "code": code, "instruction": "Review the corrected attribution against the registered prediction result.",
            }]},
        ))
    for start, end, token in sorted(edits, reverse=True):
        scaffold = scaffold[:start] + token + scaffold[end:]
    return scaffold, findings


def repair_miscited_numeric_citations(
    scaffold: str,
    *,
    evidence: EvidenceStore,
) -> tuple[str, List[Dict[str, str]]]:
    """Add the owning step's citation to a number cited to the wrong step.

    MEASURED, and it is the whole remaining distance on both manuscripts the
    pipeline has produced. e1 sepsis (10/10 steps) and e3 KDIGO (11/11) each
    end with exactly two unbound numbers, all four the cohort size about 94,460, all
    four a sentence citing a step that registered no such value::

        The operational denominator comprised about 94,460 ICU stays represented in
        the supplied cohort definition {evidence:00_probe}.

    Replacing that one citation with an owning step takes e1 to 0 markers /
    13 bound and e3 to 0 markers / 11 bound. One citation per manuscript is
    the entire gap between "written" and "numerically verified".

    ``writer.txt`` already states the rule, with this very number as its worked
    example: a sentence printing values from different steps must cite EVERY
    step that owns one of them, and citing only one blocks the manuscript. The
    writer had the rule and did not follow it, and it gets no repair pass of
    its own, so the sentence is final the moment it is written.

    This repair is deliberately ADDITIVE. The writer's own citation stays --
    it is what the prose is about -- and the owner of the number is appended
    beside it, which is exactly the two-id form the rule asks for. Nothing is
    replaced and no citation is ever removed, so a genuine attribution error
    remains visible in the text rather than being quietly rewritten.

    A citation is added only when exactly one registered claim owns the value.
    ``NumericClaim`` does not yet carry the full estimand/exposure/outcome/
    population identity needed to prove that multiple same-valued claims are
    the same fact.  Therefore any multiplicity remains unmodified and the
    strict binder still refuses it; ordering alone is never semantic evidence.
    """

    lineage = _evidence_lineage(evidence)
    if not lineage:
        return scaffold, []
    resolvable = set(evidence.resolvable_names())
    skip_spans = _spans_to_skip(scaffold)
    definitions, extra_occurrences = registered_definition_spans(
        scaffold, evidence, sentence_bounds=_numeric_sentence_bounds,
        parse_literal=_parsed_numeric_literal, skip_spans=skip_spans,
    )
    repairs: List[Dict[str, str]] = []
    insertions: List[tuple[int, str]] = []
    metric_values = {match.start("value") for match in _PREDICTION_METRIC_VALUE_RE.finditer(scaffold)}
    for match in definition_number_matches(scaffold, definitions, extra_occurrences=extra_occurrences):
        start, end = match.start("value"), match.end("value")
        if start in metric_values or _position_is_inside(start, skip_spans) or any(
            span.start <= start and end <= span.end for span in definitions
        ):
            continue
        value = match.group("value")
        lookup_value = _lookup_literal_for_numeric_match(
            scaffold, match_end=end, value=value
        )
        if _is_bibliographic_year_context(scaffold, start=start, end=end, value=value):
            continue
        context = _numeric_sentence_context(scaffold, start=start, end=end)
        candidates = _quantity_compatible_candidates(
            _candidate_claims_for_value(
                evidence, lookup_value, authoritative_claims=None
            ),
            prose_kind=prose_quantity_kind(scaffold, start=start, end=end),
        )
        claim, _ambiguous = _select_numeric_claim(
            candidates=candidates,
            context=context,
            previous_step_id=None,
            lineage=lineage,
        )
        # Only a number that actually fails to bind is repaired. Keying on the
        # miscitation alone fired on 6 sentences in e3 where 2 were blocked:
        # the other 4 bound perfectly well and would have collected a citation
        # they did not need. A repair pass that edits text it was not asked to
        # fix is one that cannot be reviewed by its own diff.
        if claim is not None:
            continue
        detail = _miscitation_detail(candidates, context=context, lineage=lineage)
        if detail is None:
            continue
        distinct_candidates = {
            (claim.step_id, claim.evidence_id, claim.source_field): claim
            for claim, _distance in candidates
        }
        selected_claim: Optional[NumericClaim] = None
        if len(distinct_candidates) == 1:
            selected_claim = next(iter(distinct_candidates.values()))
        elif re.search(r"\b(?:icu\s+)?stays?\b", context, flags=re.I):
            canonical_stay_claims = {
                (claim.step_id, claim.evidence_id, claim.source_field): claim
                for claim, _distance in candidates
                if claim.source_field == "cohort.n_stays"
            }
            if len(canonical_stay_claims) == 1:
                selected_claim = next(iter(canonical_stay_claims.values()))
        elif re.search(r"\bpatients?\b", context, flags=re.I):
            canonical_patient_claims = {
                (claim.step_id, claim.evidence_id, claim.source_field): claim
                for claim, _distance in candidates
                if claim.source_field == "cohort.n_patients"
            }
            if len(canonical_patient_claims) == 1:
                selected_claim = next(iter(canonical_patient_claims.values()))
        if selected_claim is None:
            continue
        owner = next(
            (
                item
                for item in (selected_claim.evidence_id, selected_claim.step_id)
                if item in resolvable
            ),
            None,
        )
        if owner is None:
            continue
        token = "{evidence:" + owner + "}"
        if token in context:
            continue
        insertions.append((end, " " + token))
        repairs.append(
            {"value": value, "cited": ",".join(detail["cited"]), "added": owner}
        )
    if not insertions:
        return scaffold, []
    repaired = scaffold
    for position, token in sorted(insertions, key=lambda item: -item[0]):
        repaired = repaired[:position] + token + repaired[position:]
    return repaired, repairs


def _released_fact_claim(
    released: Sequence[Tuple[int, int, NumericSourceFact]],
    *,
    start: int,
    value: str,
    lookup_value: str,
    used_fields: set[tuple[int, str]],
) -> Optional[Tuple[NumericClaim, str | None]]:
    """Bind an exact source definition or a typed host rule to its own source."""

    for line_start, line_end, fact in released:
        if not line_start <= start < line_end:
            continue
        parsed = _parsed_numeric_literal(lookup_value)
        if fact.numeric_claims:
            if parsed is not None and not parsed[1]:
                matches = [claim for claim in fact.numeric_claims if claim.canonical == parsed[0]]
                for claim in matches:
                    key = (line_start, claim.source_field)
                    if len(matches) == 1 or key not in used_fields:
                        used_fields.add(key)
                        return claim, None
            return None
        if parsed is None or (
            not (is_verbatim_method_fact(fact) or fact.source_field.endswith(".description"))
            and (parsed[1] or parsed[0] not in fact.typed_values)
        ):
            return None
        return NumericClaim(
            value=value,
            canonical=parsed[0],
            evidence_id=fact.evidence_id,
            step_id=fact.evidence_id,
            source_field=fact.source_field,
        ), fact.source_sha256
    return None


def _unnamed_fact_identity(
    manuscript: str,
    *,
    start: int,
    end: int,
    claim: NumericClaim,
    registry: Sequence[NumericClaim],
) -> List[str]:
    """The registered facts the sentence around one number fails to rule out."""

    sentence_start, sentence_end = _numeric_sentence_bounds(
        manuscript, start=start, end=end
    )
    return unnamed_fact_identity(
        manuscript,
        start=start,
        end=end,
        sentence_start=sentence_start,
        sentence_end=sentence_end,
        claim=claim,
        registry=registry,
    )


def _registered_sensitivity_count_matches(manuscript: str, claims: Sequence[NumericClaim]):
    """Scope the derived count to its named quantity and cited grid."""
    totals = tuple(claim.canonical for claim in claims)
    grid_starts = set()
    for span in sentence_spans(manuscript, include_structural=True):
        sentence = manuscript[span.start:span.end]
        if SENSITIVITY_COUNT_PHRASE.search(sentence):
            grid_starts.update(
                span.start + count.start for count in sensitivity_sentence_counts(sentence, registered_totals=totals)
                if count.is_grid_total
            )
    matches = {}
    occurrences = []
    for match in SENSITIVITY_COUNT_PHRASE.finditer(manuscript):
        start, end = match.span("value")
        cited = _cited_evidence_ids(_numeric_sentence_context(manuscript, start=start, end=end))
        value = int(match["value"])
        sources = [claim for claim in claims if claim.evidence_id in cited and claim.canonical == value]
        if len(sources) == 1:
            # Keep all previously eligible occurrences under numeric audit.
            occurrences.append((start, end))
            if match.start() in grid_starts:
                matches[start, end] = sources[0]
    return matches, occurrences


def bind_numeric_values(
    manuscript: str,
    *,
    evidence: EvidenceStore,
    enforcement_mode: Optional[EvidenceEnforcementMode] = None,
    footnote_prefix: str = "claim",
    per_step_records: Optional[Sequence[Mapping[str, Any]]] = None,
    literature: LiteratureBundle | None = None,
    method_facts: Sequence[NumericSourceFact] = (),
    bind_fact: Optional[Callable[[str], str]] = None,
    label_spans: RegisteredLabelSpans | None = None,
    extra_numeric_regions: Sequence[Tuple[int, int]] = (),
) -> Tuple[str, Dict[str, NumericClaim], List[str]]:
    """Bind every numeric value in ``manuscript`` to a registered claim.

    **Engine-agnostic provenance invariant.** This binder takes only the
    manuscript *string* plus the :class:`EvidenceStore`; it has no knowledge of
    which brain produced the text. That is deliberate and load-bearing: whether
    the manuscript came from the offline mock, an API model, or a local
    coding-agent CLI (Codex / Claude Code), every printed number must still
    trace to a registered :class:`NumericClaim` or it is treated as untraced.
    No engine — however capable — can bypass this gate. As external agents get
    stronger they also get more confidently wrong, so this value-level check is
    the part of the framework that *gains* value as the brain improves, not the
    part that gets commoditised away. Do not add an engine-specific trust path
    that lets some provider's numbers skip binding.

    Each matched value gets a Markdown footnote ``[^claim_N]`` whose
    definition is appended at the bottom of the manuscript pointing to
    the source step, source field, and owning evidence id. Numbers
    that do not match any registered claim:

    * SOFT mode → emit a comment marker ``<!-- UNTRACED:<value> -->``
      next to the number so reviewers see them, and record the value
      in the returned ``untraced`` list.
    * STRICT mode → raise :class:`EvidenceEnforcementError` after
      scanning, with the offending values in ``detail['untraced']``.

    Host rules, registered plan labels and source-cited typed paraphrases bind
    their own numeric occurrences to a definition source. Other occurrences
    use the result claim registry.

    The implementation skips numbers that are already inside
    ``{evidence:<id>}`` placeholders, existing footnote markers
    ``[^xxx]``, and conventional Markdown outline ordinals. Numeric claims in
    heading text remain subject to the same provenance gate as body prose.

    Inspired by data-to-paper's ``\\hypertarget`` / ``\\hyperlink``
    binding (NEJM AI 2024) but emits Markdown footnotes so the output
    stays readable without a LaTeX pass.
    """
    if not manuscript:
        return manuscript, {}, []
    mode = enforcement_mode or evidence.enforcement_mode
    authoritative_claims = (
        evidence.authoritative_numeric_claims(per_step_records)
        if per_step_records is not None
        else None
    )
    from .descriptive_report_facts import descriptive_table_numeric_claims

    table_claims = descriptive_table_numeric_claims(evidence, per_step_records)
    if table_claims:
        authoritative_claims = [
            *(authoritative_claims if authoritative_claims is not None else evidence.numeric_claims()),
            *table_claims,
        ]

    registry = authoritative_claims if authoritative_claims is not None else evidence.numeric_claims()
    sensitivity_counts = [claim for claim in registry if claim.source_field == SENSITIVITY_COUNT_FIELD]
    count_matches, count_occurrences = (
        _registered_sensitivity_count_matches(manuscript, sensitivity_counts) if sensitivity_counts else ({}, ())
    )
    if sensitivity_counts:
        authoritative_claims = [claim for claim in registry if claim.source_field != SENSITIVITY_COUNT_FIELD]
    lineage = _evidence_lineage(evidence)
    identity_registry = [
        claim for claim in (
            authoritative_claims if authoritative_claims is not None else evidence.numeric_claims()
        ) if not _SCOPED_AVAILABILITY_FIELD.fullmatch(claim.source_field)
    ]
    opaque_labels = label_spans.spans(manuscript) if label_spans is not None else []
    skip_spans = sorted(_spans_to_skip(manuscript) + bibliographic_year_spans(manuscript, literature) + opaque_labels)
    released = released_fact_lines(manuscript, method_facts, bind_fact)
    if mode is EvidenceEnforcementMode.STRICT:
        _verify_reproducibility_citations(manuscript, released)
    definitions, extra_occurrences = registered_definition_spans(
        manuscript, evidence, sentence_bounds=_numeric_sentence_bounds,
        parse_literal=_parsed_numeric_literal, skip_spans=skip_spans,
    )
    # Typed rules can name short event-anchored times that the prose scanner
    # treats as coordinates. Grouping rules already have a definition scanner
    # and also print level identifiers that must stay outside numeric binding.
    grouping_source = f"cohort.provenance.{EXPOSURE_GROUP_LABELS_KEY}["
    extra_occurrences += tuple(
        (start, end) for start, end, fact in released
        if is_verbatim_method_fact(fact) or fact.numeric_claims
        or (fact.typed_values and not fact.source_field.startswith(grouping_source))
    )
    extra_occurrences += (*extra_numeric_regions, *count_occurrences)
    definitions += tuple(
        DefinitionSpan(start, end, fact.evidence_id, fact.source_field, fact.source_sha256)
        for start, end, fact in released if fact.source_field.endswith(".description")
    )
    fact_sources: Dict[str, str] = {}
    binding_map: Dict[str, NumericClaim] = {}
    untraced: List[str] = []
    miscited: List[Dict[str, Any]] = []
    unnamed: List[Dict[str, Any]] = []
    rejected_occurrences: List[Dict[str, Any]] = []
    used_ids: Dict[str, str] = {}  # claim identity -> footnote_id
    display_values: Dict[str, str] = {}
    previous_step_id: Optional[str] = None

    def _footnote_id_for(
        claim: NumericClaim, *, display_value: str, typed_fact: bool = False,
    ) -> str:
        claim_key = _claim_identity(claim)
        if typed_fact:
            # One rule states several typed values under the same source field.
            # Keep each value's provenance distinct from ordinary result claims.
            claim_key += f":method_value={claim.canonical}"
        existing = used_ids.get(claim_key)
        if existing is not None:
            display_values.setdefault(existing, display_value)
            return existing
        idx = len(used_ids) + 1
        fid = f"{footnote_prefix}_{idx}"
        used_ids[claim_key] = fid
        binding_map[fid] = claim
        display_values[fid] = display_value
        return fid

    out_parts: List[str] = []
    used_fact_fields: set[tuple[int, str]] = set()
    cursor = 0
    for match in definition_number_matches(manuscript, definitions, extra_occurrences=extra_occurrences):
        start, end = match.start("value"), match.end("value")
        if _position_is_inside(start, skip_spans) or any(start < right and left < end for left, right in opaque_labels):
            continue
        value = match.group("value")
        lookup_value = _lookup_literal_for_numeric_match(
            manuscript,
            match_end=end,
            value=value,
        )
        if _is_bibliographic_year_context(
            manuscript,
            start=start,
            end=end,
            value=value,
        ):
            continue
        out_parts.append(manuscript[cursor:end])
        if count_claim := count_matches.get((start, end)):
            fid = _footnote_id_for(count_claim, display_value=value)
            out_parts.append(f"[^{fid}]")
            cursor = end
            continue
        fact_claim = _released_fact_claim(
            released, start=start, value=value, lookup_value=lookup_value, used_fields=used_fact_fields,
        )
        parsed = _parsed_numeric_literal(value)
        if fact_claim is None and parsed is not None:
            fact_claim = definition_claim(definitions, start=start, end=end, value=value, canonical=parsed[0])
        if fact_claim is not None:
            claim, source_sha256 = fact_claim
            fid = _footnote_id_for(claim, display_value=value, typed_fact=source_sha256 is not None)
            if source_sha256 is not None:
                fact_sources[fid] = source_sha256
            out_parts.append(f"[^{fid}]")
            cursor = end
            continue
        context = _numeric_sentence_context(manuscript, start=start, end=end)
        candidates = _quantity_compatible_candidates(
            _candidate_claims_for_value(
                evidence,
                lookup_value,
                authoritative_claims=authoritative_claims,
            ),
            prose_kind=prose_quantity_kind(manuscript, start=start, end=end),
        )
        candidates = _landmark_population_fields(manuscript, start, context, candidates)
        # Fail closed (P1-1): a candidate whose field, statistic, unit or
        # group the prose does not name, while another registered fact of its
        # kind differs in them, is not a candidate at all. Narrowing first
        # lets the field the words do name win; a value no candidate of which
        # is named stays unbound with its own reason code.
        unnamed_by = {
            id(candidate): _unnamed_fact_identity(
                manuscript,
                start=start,
                end=end,
                claim=candidate,
                registry=identity_registry,
            )
            for candidate, _distance in candidates
        }
        named = [item for item in candidates if not unnamed_by[id(item[0])]]
        if not named and candidates:
            untraced.append(value)
            rejected_occurrences.append({"start": start, "end": end, "value": value})
            unnamed_ids = [_claim_identity(candidate) for candidate, _ in candidates]
            not_ruled_out = list(
                dict.fromkeys(
                    blocker
                    for candidate, _ in candidates
                    for blocker in unnamed_by[id(candidate)]
                )
            )
            unnamed.append(
                {
                    "value": value,
                    "reason_code": NUMERIC_FACT_IDENTITY_NOT_NAMED,
                    "candidates": unnamed_ids,
                    "not_ruled_out": not_ruled_out,
                }
            )
            rejected_occurrences[-1]["unnamed_fact_identity"] = unnamed[-1]
            if mode is EvidenceEnforcementMode.SOFT:
                out_parts.append(
                    f" <!-- AMBIGUOUS:{value}"
                    f":candidates=[{','.join(unnamed_ids)}]"
                    f":reason={NUMERIC_FACT_IDENTITY_NOT_NAMED} -->"
                )
            cursor = end
            continue
        candidates = named
        claim, ambiguous = _select_numeric_claim(
            candidates=candidates,
            context=context,
            previous_step_id=previous_step_id,
            lineage=lineage,
            prose_effect_scale=_prose_effect_scale(
                manuscript,
                start=start,
                end=end,
            ),
            prose_estimand=_prose_numeric_estimand(
                manuscript,
                start=start,
                end=end,
            ),
        )
        if claim is None:
            untraced.append(value)
            rejected_occurrences.append({"start": start, "end": end, "value": value})
            miscitation = _miscitation_detail(
                candidates, context=context, lineage=lineage
            )
            if miscitation is not None:
                miscited.append({"value": value, **miscitation})
                rejected_occurrences[-1]["miscited"] = miscited[-1]
            if mode is EvidenceEnforcementMode.SOFT:
                if miscitation is not None:
                    out_parts.append(
                        f" <!-- MISCITED:{value}"
                        f":cited=[{','.join(miscitation['cited'])}]"
                        f":owned_by=[{','.join(miscitation['owned_by'])}] -->"
                    )
                elif ambiguous:
                    candidate_ids = ",".join(
                        _claim_identity(candidate) for candidate, _ in candidates
                    )
                    out_parts.append(
                        f" <!-- AMBIGUOUS:{value}:candidates=[{candidate_ids}] -->"
                    )
                else:
                    out_parts.append(f" <!-- UNTRACED:{value} -->")
        else:
            fid = _footnote_id_for(claim, display_value=value)
            out_parts.append(f"[^{fid}]")
            previous_step_id = claim.step_id
        cursor = end
    out_parts.append(manuscript[cursor:])
    bound = "".join(out_parts)

    if binding_map:
        defs = ["\n"]
        for fid, claim in binding_map.items():
            fields = [
                f"value={claim.value}",
                f"step={claim.step_id}",
                f"field={claim.source_field}",
                f"evidence={claim.evidence_id}",
            ]
            if fid in fact_sources:
                fields.append(f"sha256={fact_sources[fid]}")
                fields.append("authority=definition")
            if claim.effect_scale is not None:
                fields.append(f"effect_scale={claim.effect_scale.value}")
            if claim.estimand is not None:
                fields.append(f"estimand={claim.estimand.value}")
            display_value = display_values.get(fid)
            if display_value and display_value != claim.value:
                fields.extend(
                    [
                        f"display={display_value}",
                        "match=rounded_or_transformed",
                    ]
                )
            if claim.is_derived:
                fields.append(f"formula={claim.formula}")
                if claim.explanation:
                    fields.append(f"explanation={claim.explanation}")
                if claim.derived_from:
                    sources = ", ".join(
                        f"{src_step}.{src_field}"
                        for src_step, src_field in claim.derived_from
                    )
                    fields.append(f"derived_from={sources}")
            defs.append(f"[^{fid}]: " + "; ".join(fields) + "\n")
        bound = bound.rstrip() + "\n" + "".join(defs)

    if mode is EvidenceEnforcementMode.STRICT and untraced:
        raise EvidenceEnforcementError(
            f"Manuscript contains {len(untraced)} numeric value(s) not "
            f"traceable to any registered claim (STRICT mode). "
            f"Examples: {untraced[:5]}"
            + (
                # The one refusal that names its own fix. Reported beside the
                # value list so the reader is not left to guess which sentence
                # cited what.
                f" Miscited: {miscited[:3]}" if miscited else ""
            ),
            detail={
                "untraced": untraced,
                "untraced_occurrences": rejected_occurrences,
                **({"miscited": miscited} if miscited else {}),
                **({"unnamed_fact_identity": unnamed} if unnamed else {}),
            },
        )

    return bound, binding_map, untraced


def _landmark_population_fields(manuscript, start, context, candidates):
    """Bind equal counts to the field named by the host's population statement."""
    before = manuscript[max(0, start - 85):start]
    prefix = "scientific_runtime_receipt."
    if before.endswith("The primary model analyzed "):
        field = "complete_case_n"
    elif "met both exclusion criteria" in context and "The eligibility ledger recorded " in context:
        if before.endswith((" of ", "count suppressed among ")):
            field = "eligibility_exclusions.source_n"
        elif before.endswith("deaths at or before the landmark (n = "):
            field = "eligibility_exclusions.early_deaths_n"
        elif before.endswith("observation shorter than the landmark (n = "):
            field = "eligibility_exclusions.short_observation_n"
        elif before.endswith("met both exclusion criteria (n = "):
            field = "eligibility_exclusions.overlap_n"
        else:
            return candidates
    else:
        return candidates
    cited = _cited_evidence_ids(context)
    if len(cited) != 1:
        return candidates
    matching = [entry for entry in candidates if entry[0].source_field == prefix + field and entry[0].evidence_id in cited]
    return matching or candidates


_WRITER_ANALYSIS_COHORT_COUNT = re.compile(
    r"^(?P<label>The (?:analysis|analy[sz]ed|analytic) cohort) "
    r"(?:included|comprised|consisted of|contained) [\d,]+ "
    r"(?:ICU stays|stays|patients|admissions|records)\s+\{evidence:[\w.-]+\}\.$",
    re.I,
)


def repair_source_cohort_count_label(sentence, *, evidence, records, source_table_one_ids=()):
    """Relabel a Writer's standalone count only after STRICT source binding."""
    match = _WRITER_ANALYSIS_COHORT_COUNT.fullmatch(sentence)
    if match is None:
        return None
    try:
        _, bindings, _ = bind_numeric_values(
            sentence, evidence=evidence, per_step_records=records,
            enforcement_mode=EvidenceEnforcementMode.STRICT,
        )
    except EvidenceEnforcementError:
        return None
    if len(bindings) != 1:
        return None
    claim = next(iter(bindings.values()))
    if claim.count_role == "source" or (
        claim.source_field == "cohort_n" and claim.evidence_id in source_table_one_ids
    ):
        return "The source cohort" + sentence[match.end("label"):]
    return None


def drop_untraceable_numeric_sentences(
    manuscript: str,
    *,
    evidence: EvidenceStore,
    per_step_records: Optional[Sequence[Mapping[str, Any]]] = None,
    literature: LiteratureBundle | None = None,
    method_facts: Sequence[NumericSourceFact] = (),
    bind_fact: Optional[Callable[[str], str]] = None,
    label_spans: RegisteredLabelSpans | None = None,
    removal_spans: list[tuple[int, int, tuple[int, ...]]] | None = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Remove only sentences that the unchanged STRICT numeric gate rejects.

    Writer prose is optional; numeric authority is not.  A model can still
    calculate a plausible number or attach a real value to the wrong evidence
    owner after being told not to.  Rather than guessing a replacement or
    weakening :func:`bind_numeric_values`, evaluate the full document with
    that gate, remove sentences containing rejected occurrences, record why
    they were removed, and let the caller run the STRICT binder again.
    """

    if not manuscript:
        return manuscript, []
    # Evaluate the full document once. Slicing sentences before binding loses
    # the section ownership of host facts and can disagree with final binding.
    try:
        bind_numeric_values(
            manuscript, evidence=evidence, enforcement_mode=EvidenceEnforcementMode.STRICT,
            per_step_records=per_step_records, literature=literature,
            method_facts=method_facts, bind_fact=bind_fact, label_spans=label_spans,
        )
        return manuscript, []
    except EvidenceEnforcementError as exc:
        occurrences = (exc.detail or {}).get("untraced_occurrences")
        if not occurrences:
            raise
    candidates = iter(sentence_spans(manuscript, include_structural=True))
    owner = next(candidates, None)
    rejected_by_span: dict[SentenceSpan, dict[str, Any]] = {}
    for occurrence in sorted(occurrences, key=lambda item: item["start"]):
        start, end = occurrence["start"], occurrence["end"]
        while owner is not None and owner.end <= start:
            owner = next(candidates, None)
        if owner is None or not (owner.start <= start < end <= owner.end):
            raise EvidenceEnforcementError(
                f"{LOSS_STOP}: a rejected number has no exact manuscript span.",
                detail={"code": LOSS_STOP, "losses": [], "removals": []},
            )
        detail = rejected_by_span.setdefault(owner, {
            "sentence": manuscript[owner.start:owner.end].strip(), "untraced": [], "miscited": [],
        })
        detail["untraced"].append(occurrence["value"])
        if "miscited" in occurrence:
            detail["miscited"].append(occurrence["miscited"])
        if "unnamed_fact_identity" in occurrence:
            detail.setdefault("unnamed_fact_identity", []).append(occurrence["unnamed_fact_identity"])

    edits = tuple(sentence_deletion_edits(manuscript, tuple(rejected_by_span), extend_context=True))
    filtered = manuscript
    for edit in reversed(edits):
        filtered = filtered[:edit.start] + edit.replacement + filtered[edit.end:]
    removed: List[Dict[str, Any]] = []
    for edit in edits:
        start, end = edit.start, edit.end
        if removal_spans is not None:
            positions = tuple(item["start"] for item in occurrences if start <= item["start"] < end)
            removal_spans.append((start, end, positions))
        details = [rejected_by_span[owner] for owner in edit.owners]
        if len(details) == 1:
            detail = details[0]
        else:
            detail = {
                "sentence": manuscript[start:end].strip(),
                "untraced": list(dict.fromkeys(value for item in details for value in item["untraced"])),
                "miscited": [value for item in details for value in item["miscited"]],
            }
            unnamed = [value for item in details for value in item.get("unnamed_fact_identity", ())]
            if unnamed:
                detail["unnamed_fact_identity"] = unnamed
        if edit.dependent_sentences:
            detail["dependent_context_drops"] = list(edit.dependent_sentences)
        removed.append(detail)
    return filtered, removed


def repair_single_variant_robustness_metric_prose(
    scaffold: str,
    *,
    panel: Any,
) -> tuple[str, List[Dict[str, str]]]:
    """Render one converged metric variant as point estimate plus its CI.

    A panel envelope is not a range of point estimates when only one variant
    exists. Replace only numeric sentences that explicitly cite the panel and
    label the metric, using the row's own evidence owner and registered values.
    """

    if not scaffold or panel is None:
        return scaffold, []
    rows = independent_panel_rows(panel)
    if rows is None:
        return scaffold, []
    variants = [
        row
        for row in rows
        if row.converged
        and row.point_estimate is not None
        and row.ci_low is not None
        and row.ci_high is not None
        and row.evidence_id
    ]
    if len(variants) != 1:
        return scaffold, []
    row = variants[0]
    metric_match = re.search(r"\bmetric=([A-Za-z0-9_+-]+)", row.notes or "")
    if metric_match is None:
        return scaffold, []
    raw_metric = metric_match.group(1).casefold()
    metric_labels = {
        "auroc": "AUROC",
        "auc": "AUROC",
        "brier": "Brier score",
        "brier_score": "Brier score",
    }
    metric_label = metric_labels.get(raw_metric)
    if metric_label is None:
        return scaffold, []
    canonical = (
        f"The evaluated robustness specification had {_indefinite_article(metric_label)} {metric_label} of "
        f"{row.point_estimate:.12g} (95% CI, {row.ci_low:.12g}–"
        f"{row.ci_high:.12g}) {{evidence:{row.evidence_id}}}."
    )
    paragraph_parts = re.split(r"(\n\s*\n)", scaffold)
    repairs: List[Dict[str, str]] = []
    for paragraph_index in range(0, len(paragraph_parts), 2):
        sentences = re.split(r"(?<=[.!?])\s+", paragraph_parts[paragraph_index])
        for sentence_index, sentence in enumerate(sentences):
            trailing_citation = ""
            if sentence_index + 1 < len(sentences) and re.fullmatch(
                r"\{evidence:robustness_panel[^}]*\}",
                sentences[sentence_index + 1].strip(),
            ):
                trailing_citation = sentences[sentence_index + 1].strip()
            candidate_sentence = " ".join(
                part for part in (sentence, trailing_citation) if part
            )
            lowered = candidate_sentence.casefold()
            if "{evidence:robustness_panel" not in lowered:
                continue
            if metric_label.casefold() not in lowered and raw_metric not in lowered:
                continue
            if not _NUMERIC_IN_PROSE_RE.search(candidate_sentence):
                continue
            sentences[sentence_index] = canonical
            if trailing_citation:
                sentences[sentence_index + 1] = ""
            repairs.append(
                {
                    "source": "single_variant_robustness_panel",
                    "metric": metric_label,
                    "evidence_id": row.evidence_id,
                }
            )
        paragraph_parts[paragraph_index] = " ".join(
            sentence for sentence in sentences if sentence
        )
    return "".join(paragraph_parts), repairs


def enforce_writer_claim_language(
    manuscript: str,
    *,
    enforcement_mode: EvidenceEnforcementMode,
    side_findings: Sequence[SideFinding] | None = None,
) -> Tuple[str, Dict[str, List[str]]]:
    """Block post-hoc rhetoric and side-finding leakage before final binding."""

    detail: Dict[str, List[str]] = {}
    forbidden_terms = sorted(
        {
            m.group(1).lower()
            for m in _FORBIDDEN_INTERPRETIVE_RE.finditer(manuscript or "")
        }
    )
    if forbidden_terms:
        detail["forbidden_terms"] = forbidden_terms

    leaks = side_finding_leaks(manuscript, side_findings or [])
    if leaks:
        detail["side_finding_leak"] = [
            finding.title or finding.finding_id for finding in leaks
        ]

    if enforcement_mode is EvidenceEnforcementMode.STRICT and detail:
        raise EvidenceEnforcementError(
            "Manuscript contains post-hoc claim language or side-finding leakage "
            "blocked by STRICT evidence mode.",
            detail=detail,
        )

    annotated = manuscript
    if forbidden_terms:
        for term in forbidden_terms:
            marker = f"<!-- LEXICON:{term} -->"
            if marker not in annotated:
                annotated = annotated.rstrip() + f"\n{marker}\n"
    if leaks:
        annotated = annotate_side_finding_leaks(annotated, leaks)
    return annotated, detail


__all__ = [
    "_first_resolvable_name",
    "_repair_common_writer_placeholders",
    "_demote_unresolved_evidence_placeholders",
    "_remove_tbd_sentences",
    "bind_numeric_values",
    "drop_untraceable_numeric_sentences",
    "enforce_writer_claim_language",
]
