"""Reader facts and question coverage from verified descriptive products.

The caller must first verify the executor envelope and source-summary digest.
This adapter copies recorded estimates; arithmetic below only checks agreement.
It neither fits a model nor grants clinical, inferential or publication authority.
"""

import csv
from dataclasses import replace
from hashlib import sha256
import io
import json
from pathlib import Path
import math
import re
from statistics import NormalDist
from typing import Any, Mapping, Sequence

from ..contracts.cohort_product_keys import is_closed_cohort_product_key
from ..contracts.primary_cohort import STUDY_POPULATION_PRODUCTS
from ..contracts.descriptive_execution import exposure_outcome_distribution_result_receipt_valid
from ..authority.manuscript_claim_policy import fact_sentence_visible, fact_sentence_in_results
from ..authority.scientific_claims import ScientificClaim
from ..authority.evidence_store import evidence_artifact_basename_stem
from ..authority.numeric_claim_identity import NumericClaim
from ..authority.runtime_artifacts import (
    current_successful_step_records, verified_run_evidence_path,
)
from ..contracts.continuous_outcome_summary import CONTINUOUS_OUTCOME_OUTPUT, continuous_outcome_columns
from ..contracts.exposure_group_rules import (
    grouping_measure_description, grouping_rule_texts, grouping_rule_values,
)
from ..contracts.model_terms import level_spelling
from ..contracts.ordered_stratified import (
    ORDERED_STRATIFIED_INTERPRETATION_CLASS, SECONDARY_REPORTING_SCHEMA_VERSION,
    is_ordered_stratified_analysis_step,
)
from ..authority.reader_numeric_display import round_reader_numeric_display
from ..orchestration.exposure_group_labels import exposure_group_label_rows
from ..schema import ValidationFinding
from .manuscript_result_structure import primary_result_heading
from .manuscript_surface import in_sentence_label
from .report_fact import DescriptiveReportFact
from .manuscript_provenance import verified_evidence_json as _verified_evidence_json

#: A host-issued unit a fact sentence may name after its count ("ICU stays",
#: "first ICU stays"): letters, spaces and hyphens only, so no number,
#: placeholder or markup can enter the sentence through it.
_READER_NOUN_PHRASE = re.compile(r"[A-Za-z][A-Za-z -]{0,60}[A-Za-z]")


def is_reader_noun_phrase(text: str) -> bool:
    """Whether ``text`` may follow a count in a host fact sentence."""

    return _READER_NOUN_PHRASE.fullmatch(" ".join(str(text).split())) is not None


DESCRIPTIVE_REPORT_FACTS_OWNER = "easyicu.reporting.descriptive_report_facts_v1"

# Reject authority placeholders, code fences, escapes, control characters,
# HTML tags/comments, and Markdown link/reference/footnote/citation syntax
# while allowing approved clinical inequalities ("Age <65 years", ">=65")
# and balanced single-depth clinical bracket ranges ("SOFA [0-2]").
_UNSAFE_READER_MARKUP_RE = re.compile(
    r"[{}`\\]|~~~|[\x00-\x1f\x7f]|<[A-Za-z/!?]|-->|\]\s*[\(\[:]|\[[\^@]|!\["
)


class DescriptiveReportFactError(ValueError):
    """A descriptive report-fact input violates its sealed contract."""

    def __init__(self, message: str, *, code: str = "descriptive_report_fact_invalid") -> None:
        super().__init__(message)
        self.code = code
        self.owner = DESCRIPTIVE_REPORT_FACTS_OWNER
        self.phase = "write"
        self.easyicu_safe_diagnostic = {
            "owner": DESCRIPTIVE_REPORT_FACTS_OWNER,
            "phase": "write",
            "reason_code": code,
        }


def _has_unsafe_reader_markup(text: str) -> bool:
    if not text or len(text) > 400 or _UNSAFE_READER_MARKUP_RE.search(text):
        return True
    depth = 0
    for ch in text:
        if ch == "[":
            depth += 1
            if depth > 1:
                return True
        elif ch == "]":
            depth -= 1
            if depth < 0:
                return True
    return depth != 0


def _count(value: Any, *, positive: bool = False) -> int:
    if type(value) is not int or value < int(positive):
        raise DescriptiveReportFactError(
            "Descriptive fact requires a recorded integer count",
            code="invalid_recorded_count",
        )
    return value


def _level(value: Any) -> str:
    if type(value) not in {bool, int, float, str}:
        raise DescriptiveReportFactError(
            "Unsupported typed distribution level",
            code="unsupported_distribution_level",
        )
    if isinstance(value, float) and not math.isfinite(value):
        raise DescriptiveReportFactError(
            "Nonfinite distribution level",
            code="nonfinite_distribution_level",
        )
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _quoted(value: str) -> str:
    text = " ".join(str(value).split())
    if _has_unsafe_reader_markup(text):
        raise DescriptiveReportFactError(
            "Unsafe reader coordinate in descriptive fact",
            code="unsafe_reader_coordinate",
        )
    text = text.replace("*", "").replace("_", " ")
    return "“" + text.replace("“", "‘").replace("”", "’") + "”"


def _reader_name(value: str) -> str:
    return _quoted(value)[1:-1]


def _lookup_level_label(
    exposure: str,
    raw_level: Any,
    level_json: str,
    labels: Mapping[str, str],
    citations: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Resolve a display label for ``exposure`` at ``raw_level`` across typed keys."""
    candidates = [f"{exposure}={level_json}"]
    if isinstance(raw_level, str):
        candidates.append(f"{exposure}={raw_level}")
    elif isinstance(raw_level, float) and raw_level.is_integer():
        candidates.append(f"{exposure}={int(raw_level)}")
    elif type(raw_level) is int:
        candidates.append(f"{exposure}={raw_level:.1f}")
    for key in candidates:
        if key in labels:
            return labels[key], tuple(citations.get(key, ())) if citations else ()
    return candidates[0], ()


def _resolve_reader_label(
    candidate: str,
    *,
    fallback: str,
    quoted: bool = False,
) -> tuple[str, bool]:
    """Render ``candidate`` when safe, else fall back to the verified coordinate."""
    formatter = _quoted if quoted else _reader_name
    try:
        return formatter(candidate), True
    except DescriptiveReportFactError:
        if candidate == fallback:
            raise
        return formatter(fallback), False


def _analysis_unit(context) -> str:
    provenance = getattr(getattr(context, "cohort", None), "provenance", {}) or {}
    return {"icu_stay": "ICU stays", "patient": "patients"}.get(
        provenance.get("analysis_unit"), "records",
    )


def _join(values):
    return " and ".join(values) if len(values) < 3 else ", ".join(values[:-1]) + " and " + values[-1]


def _combined_facts(facts, text):
    """Keep each level's claim identity while sharing one source-bound sentence.

    Every projection carries all cells and citations printed in that sentence.
    Placement deduplicates the sentence, never the per-level scientific claims.
    """
    fields = tuple(dict.fromkeys(key for fact in facts for key in fact.source_fields))
    citations = tuple(dict.fromkeys(key for fact in facts for key in fact.supporting_evidence_ids))
    return [replace(fact, text=text, source_fields=fields, supporting_evidence_ids=citations)
            for fact in facts]


def _estimate(row: Mapping[str, Any], count: int, denominator: int) -> float:
    value = row.get("estimate_pct")
    if (
        type(value) not in {float, int} or not math.isfinite(value)
        or not 0 <= value <= 100
        or abs(value - 100 * count / denominator) > 1e-5
        or row.get("interval_method") != "none_counts_only"
        or row.get("covariance") != "none_counts_only"
        or any(row.get(key) is not None for key in (
            "ci_low_pct", "ci_high_pct", "confidence_level", "standard_error_pct", "cluster_count",
        ))
    ):
        raise DescriptiveReportFactError(
            "Counts-only report fact contradicts its recorded estimate",
            code="counts_only_estimate_mismatch",
        )
    return float(value)


def _reviewed_wilson(row: Mapping[str, Any], count: int, denominator: int,
                     level: float) -> tuple[float, tuple[float, float, float]]:
    """Verify the copied interval against the reviewed independent-row design."""
    estimate, interval = _recorded_share(row, count, denominator)
    if (interval is None or row.get("interval_method") != "wilson"
            or row.get("covariance") != "binomial_independent"
            or abs(interval[2] - float(level)) > 1e-9):
        raise DescriptiveReportFactError(
            "Wilson interval differs from its reviewed plan",
            code="wilson_plan_mismatch",
        )
    z = NormalDist().inv_cdf((1.0 + float(level)) / 2.0)
    p = count / denominator
    divisor = 1.0 + z * z / denominator
    centre = (p + z * z / (2.0 * denominator)) / divisor
    half_width = z * math.sqrt(p * (1.0 - p) / denominator + z * z / (4.0 * denominator ** 2)) / divisor
    expected = (max(0.0, 100.0 * (centre - half_width)), min(100.0, 100.0 * (centre + half_width)))
    if any(abs(actual - target) > 1e-5 for actual, target in zip(interval[:2], expected)):
        raise DescriptiveReportFactError(
            "Wilson interval contradicts its recorded numerator and denominator",
            code="wilson_interval_mismatch",
        )
    return estimate, interval


def _writer_distribution_receipt(summary, *, allow_secondary: bool = False):
    """Admit the owner's observed-exposure subset only with its closed ledger.

    The execution receipt's whole-cohort policy remains unchanged; this is
    writer admission of an explicitly reported subset, never relabelling it
    as the full cohort.
    """
    candidate = summary
    if (
        allow_secondary
        and isinstance(summary, Mapping)
        and summary.get("analysis_role") == "secondary"
        and summary.get("typed_cohort_input") not in STUDY_POPULATION_PRODUCTS
        and isinstance(summary.get("descriptive_estimates"), Mapping)
        and summary["descriptive_estimates"].get("analysis_role") == "secondary"
    ):
        candidate = {
            **summary,
            "analysis_role": "primary",
            "descriptive_estimates": {
                **summary["descriptive_estimates"],
                "analysis_role": "primary",
            },
        }
    if candidate.get("analysis_set") != "exposure_observed_rows_within_bound_typed_cohort":
        return exposure_outcome_distribution_result_receipt_valid(candidate)
    estimates = candidate.get("descriptive_estimates", {})
    if estimates.get("analysis_set") != candidate["analysis_set"]:
        raise DescriptiveReportFactError(
            "Exposure subset disagrees with its recorded estimates",
            code="exposure_subset_estimates_mismatch",
        )
    reconciliation = candidate.get("source_row_count_reconciliation", {})
    source = _count(reconciliation.get("source_rows"), positive=True)
    analyzed = _count(reconciliation.get("analyzed_rows"), positive=True)
    excluded = _count(reconciliation.get("excluded_missing_exposure_rows"))
    if source != analyzed + excluded or analyzed != _count(candidate.get("cohort_n"), positive=True):
        raise DescriptiveReportFactError(
            "Observed exposure denominator does not reconcile to its source",
            code="exposure_subset_reconciliation_mismatch",
        )
    return exposure_outcome_distribution_result_receipt_valid({
        **candidate, "analysis_set": "bound_typed_cohort",
        "descriptive_estimates": {**estimates, "analysis_set": "bound_typed_cohort"},
    })


def compile_counts_only_report_facts(
    verified_records: Sequence[Mapping[str, Any]],
    *,
    evidence: Any,
    reader_display_labels: Mapping[str, str],
    scientific_claims: Sequence[ScientificClaim] = (),
    context: Any = None,
    manuscript_language: str = "en",
    plan: Any = None,
    include_repair_facts: bool = False,
    label_spans=None,
) -> tuple[DescriptiveReportFact, ...]:
    """Compile primary counts, reviewed Wilson intervals and optional repair facts."""

    from .manuscript_labels import source_bound_manuscript_labels

    reader_display_labels, label_citations = manuscript_group_labels(evidence, source_bound_manuscript_labels(
        context, reader_display_labels, language=manuscript_language,
    ), language=manuscript_language)
    unit = _analysis_unit(context)
    grouping_record, _grouping_rows, parameters = _groupings(evidence)
    facts: list[DescriptiveReportFact] = []
    for record in verified_records:
        summary = record.get("step_summary", {})
        if not _writer_distribution_receipt(summary, allow_secondary=include_repair_facts):
            continue
        method = summary.get("interval_method")
        estimates = summary["descriptive_estimates"]
        is_secondary = summary.get("analysis_role") == "secondary"
        exposure_only = is_secondary or (
            method != "none_counts_only" and (
                method != "wilson" or summary.get("effective_interval_method", method) != "wilson"
                or estimates.get("dependence") is not None or estimates.get("risk_difference") is not None
            )
        )
        if exposure_only:
            step = next((step for step in getattr(plan, "steps", ()) if step.step_id == record["step_id"]), None)
            spec = getattr(step, "exposure_outcome_distribution_spec", None)
            expected_role = "secondary" if is_secondary else "primary"
            if (not include_repair_facts or spec is None or step.planned_analysis_role != expected_role
                    or spec.exposure != summary.get("exposure") or spec.outcome != summary.get("outcome")):
                continue
        elif method == "wilson":
            # A recorded interval is not proof that the reviewed plan asked
            # for that level, endpoint or independent-row method.
            matching = [step for step in getattr(plan, "steps", ())
                        if step.step_id == record.get("step_id")]
            spec = matching[0].exposure_outcome_distribution_spec if len(matching) == 1 else None
            reviewed_level = getattr(spec, "confidence_level", None)
            if (spec is None or matching[0].planned_analysis_role != "primary"
                    or getattr(spec, "interval_method", None) != "wilson"
                    or getattr(spec, "exposure", None) != summary.get("exposure")
                    or getattr(spec, "outcome", None) != summary.get("outcome")
                    or summary.get("effective_interval_method", method) != "wilson"
                    or type(reviewed_level) not in {float, int} or not 0 < reviewed_level < 1
                    or type(summary.get("confidence_level")) not in {float, int}
                    or abs(float(summary["confidence_level"]) - float(reviewed_level)) > 1e-9):
                raise DescriptiveReportFactError(
                    "Wilson report fact differs from its reviewed plan",
                    code="wilson_plan_mismatch",
                )
        if record.get("status") != "ok":
            raise DescriptiveReportFactError(
                "A failed record cannot supply report facts",
                code="failed_step_record",
            )
        source = evidence.get(str(record.get("step_summary_evidence_id") or ""))
        if source is None or source.produced_by_step != record.get("step_id"):
            raise DescriptiveReportFactError(
                "Report fact source does not belong to the verified step",
                code="report_fact_source_owner_mismatch",
            )
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", source.evidence_id):
            raise DescriptiveReportFactError(
                "Invalid report fact source id",
                code="invalid_report_fact_source_id",
            )
        if not exposure_only and (estimates.get("dependence") is not None or estimates.get("risk_difference") is not None):
            raise DescriptiveReportFactError(
                "Counts-only report facts cannot introduce an inferential contrast",
                code="counts_only_inferential_contrast",
            )
        cohort_n = _count(summary.get("cohort_n"), positive=True)
        subset = summary.get("analysis_set") == "exposure_observed_rows_within_bound_typed_cohort"
        ledger = summary.get("source_row_count_reconciliation", {})
        analysis_n = ledger["source_rows"] if subset else cohort_n
        cohort_field = "source_row_count_reconciliation.source_rows" if subset else "cohort_n"
        exposure = summary["exposure"]
        measure = "exposure"
        window_phrase = ""
        if exposure in parameters:
            measure = in_sentence_label(_reader_name(
                grouping_measure_description(parameters[exposure]).split(" recorded", 1)[0]
            ))
            window_phrase = " in that window" if parameters[exposure]["window"] is not None else ""
            rules = grouping_rule_texts(parameters[exposure], include_measure=False)
            definition = "; ".join(
                _reader_name(
                    text.replace("<=", "at most").replace(">=", "at least")
                    .replace("≤", "at most").replace("≥", "at least")
                    .replace("<", "below").replace(">", "above")
                )
                for text in rules.values()
            )
            if not exposure_only:
                facts.append(DescriptiveReportFact(
                    subsection="Cohort characteristics",
                    text=f"Groups were defined from {in_sentence_label(grouping_measure_description(parameters[exposure]))}: {definition}",
                    evidence_id=grouping_record.evidence_id, source_sha256=grouping_record.sha256,
                    source_fields=(f"compiled.{exposure}.derivation",),
                    required_result_sections=("Results",),
                ))
        prevalence = estimates["exposure_prevalence"]
        outcomes = estimates["outcome_absolute_risks"]
        if len(prevalence) != len(outcomes):
            raise DescriptiveReportFactError(
                "Distribution fact level coverage differs",
                code="distribution_level_coverage_mismatch",
            )
        levels: dict[int, tuple[str, str, int, tuple[str, ...]]] = {}
        typed_levels: set[tuple[type, str]] = set()
        cohort_count = 0
        shares = []
        share_parts = []
        for position, row in enumerate(prevalence):
            index = _count(row.get("level_index"))
            level = _level(row.get("level"))
            identity = (type(row["level"]), level)
            if index in levels or identity in typed_levels:
                raise DescriptiveReportFactError(
                    "Duplicate distribution fact level",
                    code="duplicate_distribution_level",
                )
            typed_levels.add(identity)
            count = _count(row.get("n"))
            denominator = _count(row.get("denominator"), positive=True)
            if count > denominator or denominator != cohort_n:
                raise DescriptiveReportFactError(
                    "Prevalence fact denominator differs from the cohort",
                    code="prevalence_denominator_mismatch",
                )
            if exposure_only:
                # The observed distribution is descriptive regardless of the
                # outcome contrast's uncertainty model. Copy the verified shares.
                estimate, interval = _recorded_share(row, count, denominator)[0], None
            elif method == "wilson":
                estimate, interval = _reviewed_wilson(row, count, denominator, reviewed_level)
            else:
                estimate, interval = _estimate(row, count, denominator), None
            coordinate = f"{summary['exposure']}={level}"
            raw_label, matched_citations = _lookup_level_label(
                summary["exposure"], row["level"], level, reader_display_labels, label_citations,
            )
            label, used_candidate = _resolve_reader_label(raw_label, fallback=coordinate)
            if label_spans is not None and used_candidate and raw_label != coordinate:
                label = label_spans.mark(label)
            used_citations = matched_citations if used_candidate else ()
            levels[index] = (level, label, count, used_citations)
            cohort_count += count
            prefix = f"descriptive_estimates.exposure_prevalence[{position}]"
            interval_text = (f"; {100 * interval[2]:g}% Wilson CI, {interval[0]:.2f}% to {interval[1]:.2f}%"
                             if interval is not None else "")
            share_parts.append(f"{count:,} ({estimate:.2f}%{interval_text}) {'had ' if not share_parts else ''}{label}")
            shares.append(DescriptiveReportFact(
                subsection=(
                    ("Secondary analyses" if is_secondary else primary_result_heading(plan))
                    if exposure_only else "Cohort characteristics"
                ),
                text="",
                evidence_id=source.evidence_id, source_sha256=source.sha256,
                source_fields=tuple(f"{prefix}.{key}" for key in (
                    "level", "n", "denominator", "estimate_pct",
                    *(("ci_low_pct", "ci_high_pct", "confidence_level") if interval is not None else ()),
                )),
                cohort_n=None if is_secondary else analysis_n,
                cohort_source_field=cohort_field, analysis_unit=unit,
                required_result_sections=("Results",) if exposure_only else ("Abstract", "Results"),
                supporting_evidence_ids=(
                    *used_citations,
                    *((grouping_record.evidence_id,) if exposure in parameters else ()),
                ),
                step_id=record["step_id"], product_id="table:exposure_outcome_distribution",
                outcome="exposure_distribution",
            ))
        if cohort_count != cohort_n:
            raise DescriptiveReportFactError(
                "Prevalence fact counts do not partition the cohort",
                code="prevalence_partition_mismatch",
            )
        population = f"with {measure} recorded{window_phrase}" if subset else "in the analysis cohort"
        share_text = f"Of the {cohort_n:,} {unit} {population}, {_join(share_parts)}"
        if subset:
            share_text += (
                f"; {ledger['excluded_missing_exposure_rows']:,} of the {analysis_n:,} {unit} "
                f"had no {measure} recorded and are excluded from these shares"
            )
            shares = [replace(fact, source_fields=(*fact.source_fields, *(
                f"source_row_count_reconciliation.{key}"
                for key in ("analyzed_rows", "excluded_missing_exposure_rows", "source_rows")
            ))) for fact in shares]
        abstract_share_text = share_text
        if exposure in parameters:
            recorded_window = grouping_measure_description(parameters[exposure]).split(" recorded", 1)[1]
            abstract_share_text = share_text.replace(
                f"{measure} recorded{window_phrase}", f"{measure} recorded{recorded_window}", 1,
            )
        combined = _combined_facts(shares, share_text)
        # Interval claims can own the outcome risks. The verified exposure
        # distribution still has its own Results sentence.
        facts.extend((combined[0],) if exposure_only else (
            replace(fact, abstract_text=abstract_share_text) for fact in combined
        ))
        if exposure_only:
            continue
        seen_outcomes: set[int] = set()
        outcome_name = summary["outcome"]
        raw_outcome = reader_display_labels.get(outcome_name, outcome_name)
        outcome_label, used_outcome_label = _resolve_reader_label(
            raw_outcome, fallback=outcome_name,
        )
        if label_spans is not None and used_outcome_label and raw_outcome != outcome_name:
            outcome_label = label_spans.mark(outcome_label)
        outcome_facts, outcome_parts = [], []
        for position, row in enumerate(outcomes):
            index = _count(row.get("level_index"))
            level = _level(row.get("level"))
            if index in seen_outcomes or index not in levels or level != levels[index][0]:
                raise DescriptiveReportFactError(
                    "Outcome fact level does not match its prevalence level",
                    code="outcome_level_mismatch",
                )
            seen_outcomes.add(index)
            _, label, count, used_citations = levels[index]
            events = _count(row.get("events"))
            denominator = _count(row.get("denominator"), positive=True)
            missing = _count(row.get("missing_n", 0))
            if (
                events > denominator or denominator > count or missing > count
                or (denominator < count and denominator + missing != count)
            ):
                raise DescriptiveReportFactError(
                    "Outcome fact denominator differs from its exposure group",
                    code="outcome_denominator_mismatch",
                )
            if method == "wilson":
                estimate, interval = _reviewed_wilson(row, events, denominator, reviewed_level)
            else:
                estimate, interval = _estimate(row, events, denominator), None
            prefix = f"descriptive_estimates.outcome_absolute_risks[{position}]"
            matching_claims = [claim for claim in scientific_claims if (
                claim.evidence_id == source.evidence_id
                and claim.step_id == record["step_id"]
                and claim.claim_type == "descriptive_absolute_risk"
                and claim.exposure == f"{summary['exposure']}={level}"
                and claim.outcome == summary["outcome"]
            )]
            if len(matching_claims) > 1:
                raise DescriptiveReportFactError(
                    "Ambiguous source-bound descriptive claim",
                    code="ambiguous_descriptive_claim",
                )
            interval_text = (f"; {100 * interval[2]:g}% Wilson CI, {interval[0]:.2f}% to {interval[1]:.2f}%"
                             if interval is not None else "")
            outcome_parts.append(f"{estimate:.2f}% ({events:,} of {denominator:,} {unit}{interval_text}) in {label}")
            if missing:
                outcome_parts[-1] += f"; {missing:,} {unit} had missing outcomes"
            outcome_facts.append(DescriptiveReportFact(
                subsection="Primary outcome",
                text="",
                evidence_id=source.evidence_id, source_sha256=source.sha256,
                source_fields=tuple(f"{prefix}.{key}" for key in ("level", "events", "denominator", "estimate_pct",
                    *(("ci_low_pct", "ci_high_pct", "confidence_level") if interval is not None else ())))
                + ((f"{prefix}.missing_n",) if "missing_n" in row else ()),
                replaces_claim_ref=matching_claims[0].claim_ref if matching_claims else None,
                outcome_label=outcome_label, group_label=label, estimate_pct=estimate,
                supporting_evidence_ids=used_citations,
                step_id=record["step_id"], product_id="table:exposure_outcome_distribution",
                outcome=summary["outcome"],
            ))
        outcome_lead = (
            f"Observed {outcome_label}"
            if outcome_label.startswith((">", "#"))
            else outcome_label[:1].upper() + outcome_label[1:]
        )
        facts.extend(_combined_facts(
            outcome_facts, f"{outcome_lead} was {_join(outcome_parts)}",
        ))
    return tuple(facts)


def verified_descriptive_source_records(projected, evidence, *, include_repair_facts=False):
    """Recover the exact primary result contract from its sealed summary."""

    records = []
    for row in projected:
        summary = row.get("step_summary", {})
        if not (
            isinstance(summary, dict) and "descriptive_estimates" in summary
            and (
                summary.get("analysis_role") == "primary"
                or (
                    include_repair_facts
                    and summary.get("analysis_role") == "secondary"
                    and summary.get("typed_cohort_input") not in STUDY_POPULATION_PRODUCTS
                )
            )
            and (include_repair_facts or summary.get("interval_method") in {"none_counts_only", "wilson"})
        ):
            continue
        source = _verified_evidence_json(
            evidence, str(row.get("step_summary_evidence_id") or ""),
            exact_evidence_id=True, expected_kind="statistic",
        )
        records.append({**row, "step_summary": source})
    return records


def concise_results_word_floor(
    manuscript, *, evidence, records, reader_display_labels=None, context=None,
):
    """Size one counts-only result by its verified facts, never the question.

    A compact Results must state *every* host fact, including the denominator,
    group shares and outcome counts. Unsupported, stale, incomplete or more
    complex outputs retain the normal floor and all other manuscript gates.
    """
    if evidence is None or not records:
        return 200
    current = current_successful_step_records(records)
    result_records = [row for row in current if (
        row.get("step_summary", {}).get("analysis_role")
        in {"primary", "secondary", "sensitivity", "exploratory"}
    )]
    if len(result_records) != 1:
        return 200
    try:
        claims = evidence.authoritative_scientific_claims(records)
        if not claims or any(claim.claim_type != "descriptive_absolute_risk" for claim in claims):
            return 200
        verified = verified_descriptive_source_records(result_records, evidence)
        facts = compile_counts_only_report_facts(
            verified, evidence=evidence, reader_display_labels=reader_display_labels or {},
            scientific_claims=claims, context=context,
        )
    except (ValueError, KeyError, TypeError, OSError, RuntimeError):
        return 200
    if not facts or not {claim.claim_ref for claim in claims}.issubset(
        {fact.replaces_claim_ref for fact in facts}
    ):
        return 200
    sentences = {fact.text for fact in facts if "Results" in fact.required_result_sections}
    if not sentences or not all(fact_sentence_in_results(manuscript, text) for text in sentences):
        return 200
    return min(200, sum(len(re.findall(r"\b[\w'-]+\b", text)) for text in sentences))


def _compile_grouped_table_one_cohort_report_facts(projected, evidence, *, context=None, plan=None):
    """Copy the cohort count from a verified grouped Table 1 result.

    The sentence names the cohort Table 1 read: the closed analysis cohort when
    it is bound to one (after every exclusion and landmark), else the study
    cohort as extracted.  Neither is the source database's stay count.
    """


    from .manuscript_tables import source_landmark_table_one_counts

    source_table_one_ids = source_landmark_table_one_counts(plan, evidence, projected)
    facts = []
    for row in projected:
        summary = row.get("step_summary", {})
        if not (
            row.get("status") == "ok"
            and isinstance(summary, dict)
            and summary.get("status") == "ok"
            and summary.get("analysis_family") == "grouped_table_one"
        ):
            continue
        source_id = str(row.get("step_summary_evidence_id") or "")
        source = _verified_evidence_json(
            evidence, source_id, exact_evidence_id=True, expected_kind="statistic",
        )
        if source.get("analysis_family") != "grouped_table_one":
            raise DescriptiveReportFactError(
                "Grouped Table 1 source lost its analysis family",
                code="table_one_family_mismatch",
            )
        cohort_n = _count(source.get("cohort_n"), positive=True)
        variables = source.get("variables")
        outputs = source.get("output_files")
        if (
            not isinstance(variables, list) or not variables
            or any(not isinstance(name, str) or not name.strip() for name in variables)
            or not isinstance(outputs, dict) or not outputs.get("table:table_one")
        ):
            raise DescriptiveReportFactError(
                "Grouped Table 1 source lacks its reviewed roster or output",
                code="table_one_contract_incomplete",
            )
        record = evidence.get(source_id)
        if record is None or record.produced_by_step != row.get("step_id"):
            raise DescriptiveReportFactError(
                "Grouped Table 1 source does not belong to the verified step",
                code="table_one_owner_mismatch",
            )
        cohort = (
            "The source cohort" if source_id in source_table_one_ids else
            "The analysis cohort"
            if is_closed_cohort_product_key(str(source.get("cohort_input_key") or ""))
            else "The study cohort"
        )
        facts.append(DescriptiveReportFact(
            subsection="Cohort characteristics",
            text=f"{cohort} included {cohort_n:,} {_analysis_unit(context) if context is not None else 'ICU stays'}",
            evidence_id=record.evidence_id,
            source_sha256=record.sha256,
            source_fields=("cohort_n",),
            required_result_sections=("Results",),
        ))
    return tuple(facts)


def _compile_survival_cohort_report_facts(projected, evidence):
    """Copy the landmark cohort counts from a verified signed survival suite.

    The suite owns its own Table 1, so no grouped Table 1 fact names its
    population.  The count is the suite's recorded landmark population: the
    stays still under observation at the landmark, in the analysis unit its
    typed reporting envelope declares.  When the complete-case adjusted models
    dropped records, their recorded count follows as a second fact.
    """

    from ..authority.continuous_survival_scientific_claims import (
        ContinuousSurvivalReporting,
        continuous_survival_reporting_requests_claims,
    )
    from ..authority.survival_scientific_claims import (
        SURVIVAL_REPORTING_KEY,
        SurvivalReporting,
        survival_reporting_requests_claims,
    )

    facts = []
    for row in projected:
        summary = row.get("step_summary", {})
        # The Writer projection keeps the envelope but not its schema version;
        # the verified source summary below is the typed authority.
        if not (
            row.get("status") == "ok"
            and isinstance(summary, dict)
            and summary.get("status") == "ok"
            and SURVIVAL_REPORTING_KEY in summary
        ):
            continue
        source_id = str(row.get("step_summary_evidence_id") or "")
        source = _verified_evidence_json(
            evidence, source_id, exact_evidence_id=True, expected_kind="statistic",
        )
        # A binary suite's /2 envelope or a continuous suite's /1 states the
        # analysis unit; a binary /1 envelope has no typed coordinates.
        if survival_reporting_requests_claims(source):
            reporting = SurvivalReporting.model_validate(source[SURVIVAL_REPORTING_KEY])
        elif continuous_survival_reporting_requests_claims(source):
            reporting = ContinuousSurvivalReporting.model_validate(
                source[SURVIVAL_REPORTING_KEY]
            )
        else:
            continue
        population = _count(source.get("n_landmark_population"), positive=True)
        if "n_source" in source and _count(source["n_source"], positive=True) < population:
            raise DescriptiveReportFactError(
                "Survival landmark population exceeds its source cohort",
                code="survival_population_exceeds_source",
            )
        unit = " ".join(reporting.analysis_unit.split())
        if not is_reader_noun_phrase(unit):
            raise DescriptiveReportFactError(
                "Survival analysis unit is not a reader noun phrase",
                code="survival_analysis_unit_invalid",
            )
        record = evidence.get(source_id)
        if record is None or record.produced_by_step != row.get("step_id"):
            raise DescriptiveReportFactError(
                "Survival source does not belong to the verified step",
                code="survival_source_owner_mismatch",
            )
        # A suite that records its risk set's events states each event count
        # beside its own denominator; a summary written before that keeps its
        # counts-only sentences.
        events = (
            _count(source["n_events_landmark_population"])
            if "n_events_landmark_population" in source else None
        )
        if events is not None and events > population:
            raise DescriptiveReportFactError(
                "Survival events exceed their landmark population",
                code="survival_events_exceed_population",
            )
        facts.append(DescriptiveReportFact(
            subsection="Cohort characteristics",
            text=f"The landmark analysis cohort included {population:,} {unit}" + (
                f", with {events:,} events during follow-up" if events is not None else ""
            ),
            evidence_id=record.evidence_id,
            source_sha256=record.sha256,
            source_fields=("n_landmark_population",) + (
                ("n_events_landmark_population",) if events is not None else ()
            ),
            required_result_sections=("Results",),
        ))
        # The adjusted Cox models are complete-case while Kaplan-Meier and the
        # restricted mean use the whole cohort, so one count cannot stand for
        # both: state the models' smaller set, and its events, beside the cohort.
        modelled = _count(source.get("n_complete_case"), positive=True)
        if modelled > population:
            raise DescriptiveReportFactError(
                "Survival model set exceeds its landmark population",
                code="survival_model_set_exceeds_population",
            )
        if modelled < population:
            text = (
                f"Of the {population:,} {unit} in the landmark analysis cohort, "
                f"{modelled:,} had complete covariate data and entered the adjusted "
                "survival models"
            )
            fields: tuple[str, ...] = ("n_landmark_population", "n_complete_case")
            if events is not None:
                modelled_events = _count(source.get("n_events"))
                if modelled_events > min(modelled, events):
                    raise DescriptiveReportFactError(
                        "Survival model events exceed their model set",
                        code="survival_model_events_exceed_set",
                    )
                text += f", with {modelled_events:,} events"
                fields += ("n_events",)
            facts.append(DescriptiveReportFact(
                subsection="Cohort characteristics",
                text=text,
                evidence_id=record.evidence_id,
                source_sha256=record.sha256,
                source_fields=fields,
                required_result_sections=("Results",),
            ))
    return tuple(facts)


def _recorded_share(row: Mapping[str, Any], count: int, denominator: int):
    """Return a level's recorded share and, when recorded, its interval.

    The values are copied, never recomputed; arithmetic only checks that the
    share is the count over its denominator and that the interval holds it.
    """
    value = row.get("estimate_pct")
    if (
        type(value) not in {float, int} or not math.isfinite(value)
        or not 0 <= value <= 100
        or abs(value - 100 * count / denominator) > 1e-5
    ):
        raise DescriptiveReportFactError(
            "Occurrence fact contradicts its recorded share",
            code="occurrence_share_mismatch",
        )
    bounds = tuple(row.get(key) for key in ("ci_low_pct", "ci_high_pct", "confidence_level"))
    if row.get("interval_method") == "none_counts_only":
        if any(bound is not None for bound in bounds):
            raise DescriptiveReportFactError(
                "A counts-only occurrence share cannot carry an interval",
                code="counts_only_occurrence_interval",
            )
        return float(value), None
    if any(type(bound) not in {float, int} or not math.isfinite(bound) for bound in bounds):
        raise DescriptiveReportFactError(
            "Occurrence share lacks its recorded interval",
            code="occurrence_interval_missing",
        )
    low, high, level = (float(bound) for bound in bounds)
    if not (0 <= low <= value <= high <= 100 and 0 < level < 1):
        raise DescriptiveReportFactError(
            "Occurrence interval does not hold its recorded share",
            code="occurrence_interval_bounds_invalid",
        )
    return float(value), (low, high, level)


def _compile_study_population_occurrence_report_facts(
    projected, evidence, reader_display_labels, *, context=None, label_spans=None, plan=None,
):
    """Carry the distribution owner's recorded denominator and shares."""
    primary = {step.step_id: step.exposure_outcome_distribution_spec for step in getattr(plan, "steps", ())
               if step.planned_analysis_role == "primary" and step.exposure_outcome_distribution_spec is not None}

    facts = []
    for row in projected:
        summary = row.get("step_summary", {})
        spec = primary.get(row.get("step_id"))
        if not (
            row.get("status") == "ok"
            and isinstance(summary, dict)
            and summary.get("status") == "ok"
            and "descriptive_estimates" in summary
        ):
            continue
        cohort_input = summary.get("typed_cohort_input")
        study_population = cohort_input in STUDY_POPULATION_PRODUCTS
        if not study_population and not (spec is not None and cohort_input == "artifact:analysis_cohort"):
            continue
        source_id = str(row.get("step_summary_evidence_id") or "")
        source = _verified_evidence_json(
            evidence, source_id, exact_evidence_id=True, expected_kind="statistic",
        )
        if source.get("interpretation_class") != "exposure_outcome_distribution":
            continue
        record = evidence.get(source_id)
        if record is None or record.produced_by_step != row.get("step_id"):
            raise DescriptiveReportFactError(
                "Occurrence source does not belong to the verified step",
                code="occurrence_source_owner_mismatch",
            )
        if source.get("typed_cohort_input") != cohort_input:
            raise DescriptiveReportFactError(
                "Occurrence source lost its recorded cohort binding",
                code="occurrence_study_cohort_binding_lost",
            )
        if not study_population and (
            source.get("analysis_role") != "primary" or source.get("exposure") != spec.exposure
            or source.get("outcome") != spec.outcome or not _writer_distribution_receipt(source)
        ):
            continue
        population = "study cohort" if study_population else (
            "analysis cohort with observed exposure"
            if source.get("analysis_set") == "exposure_observed_rows_within_bound_typed_cohort"
            else "analysis cohort"
        )
        estimates = source.get("descriptive_estimates")
        if not isinstance(estimates, dict) or estimates.get("schema_version") != (
            "easyicu.exposure_outcome_descriptive_estimates/1"
        ):
            raise DescriptiveReportFactError(
                "Occurrence source lacks its descriptive estimates",
                code="occurrence_estimates_missing",
            )
        prevalence = estimates.get("exposure_prevalence")
        if not isinstance(prevalence, list) or not prevalence:
            raise DescriptiveReportFactError(
                "Occurrence source reports no exposure level",
                code="occurrence_levels_missing",
            )
        exposure = str(source.get("exposure") or "")
        levels: set[str] = set()
        counts: list[int] = []
        denominators: set[int] = set()
        for position, level_row in enumerate(prevalence):
            if not isinstance(level_row, dict) or _count(level_row.get("level_index")) != position:
                raise DescriptiveReportFactError(
                    "Occurrence levels are not in their recorded order",
                    code="occurrence_level_order_invalid",
                )
            level = _level(level_row.get("level"))
            if level in levels:
                raise DescriptiveReportFactError(
                    "Duplicate distribution fact level",
                    code="duplicate_distribution_level",
                )
            levels.add(level)
            count = _count(level_row.get("n"))
            denominator = _count(level_row.get("denominator"), positive=True)
            if count > denominator:
                raise DescriptiveReportFactError(
                    "Occurrence count exceeds its denominator",
                    code="occurrence_count_exceeds_denominator",
                )
            counts.append(count)
            denominators.add(denominator)
            share, interval = _recorded_share(level_row, count, denominator)
            coordinate = f"{exposure}={level}"
            raw_label, _ = _lookup_level_label(exposure, level_row["level"], level, reader_display_labels)
            label, used_label = _resolve_reader_label(raw_label, fallback=coordinate, quoted=True)
            if label_spans is not None and used_label and raw_label != coordinate:
                label = label_spans.mark(label)
            prefix = f"descriptive_estimates.exposure_prevalence[{position}]"
            fields = ("level", "n", "denominator", "estimate_pct")
            recorded = f"{share:.2f}%"
            if interval is not None:
                low, high, confidence = interval
                recorded += f"; {100 * confidence:g}% CI, {low:.2f}% to {high:.2f}%"
                fields += ("ci_low_pct", "ci_high_pct", "confidence_level")
            source_fields = tuple(f"{prefix}.{key}" for key in fields)
            if not study_population and source.get("cohort_n") == denominator:
                # The binder can resolve a repeated denominator via the
                # summary's exact cohort-size coordinate.
                source_fields += ("cohort_n",)
            facts.append(DescriptiveReportFact(
                subsection="Cohort characteristics",
                text=(
                    f"In the {population}, {count:,} of {denominator:,} {_analysis_unit(context)} "
                    f"({recorded}) were in the {label} group"
                ),
                evidence_id=record.evidence_id, source_sha256=record.sha256,
                source_fields=source_fields,
                step_id=row["step_id"], product_id="table:exposure_outcome_distribution",
                outcome="exposure_distribution",
                required_result_sections=("Abstract", "Results") if study_population else (),
            ))
        if len(denominators) != 1 or sum(counts) != denominators.pop():
            raise DescriptiveReportFactError(
                "Occurrence counts do not partition the study cohort",
                code="occurrence_partition_mismatch",
            )
    return tuple(facts)


def compile_primary_counts_only_report_facts(records, *, evidence, reader_display_labels,
                                           context=None, manuscript_language="en", plan=None,
                                           include_repair_facts=False, label_spans=None,
                                           include_ordered_outcome_facts=False):
    """Shared full-run/report-only admission; loose wrapper counts are not facts.

    Admits the grouped Table 1 cohort count, a signed survival suite's
    landmark cohort count, a primary counts-only or independent Wilson distribution, the study
    population's exposure occurrence and a prediction's comparison with an
    existing score (``benchmark_report_facts``), which reads ``plan``.
    """
    from ..audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
    from ..authority.scientific_claim_registry import load_registered_scientific_claims
    from .prediction_report_facts import prediction_performance_report_facts, prediction_secondary_report_facts
    from .benchmark_report_facts import compile_benchmark_report_facts
    from .cohort_and_diagnostic_facts import (
        compile_baseline_distribution_report_facts,
        compile_cohort_attrition_report_facts,
    )
    from .manuscript_labels import source_bound_manuscript_labels

    projected = RegisteredOutputEnvelopeConsumer().authoritative_writer_records(
        records, evidence_store=evidence,
    )
    resolved_labels = source_bound_manuscript_labels(
        context, reader_display_labels, language=manuscript_language,
    )
    descriptive_facts = compile_counts_only_report_facts(
        verified_descriptive_source_records(projected, evidence, include_repair_facts=include_repair_facts),
        evidence=evidence,
        reader_display_labels=reader_display_labels,
        context=context, manuscript_language=manuscript_language,
        scientific_claims=load_registered_scientific_claims(root=evidence.root, records=evidence.records()),
        plan=plan, include_repair_facts=include_repair_facts, label_spans=label_spans,
    )
    return (
        *_compile_grouped_table_one_cohort_report_facts(projected, evidence, context=context, plan=plan),
        *compile_cohort_attrition_report_facts(
            projected, evidence, reader_display_labels, context=context, manuscript_language=manuscript_language,
            label_spans=label_spans,
        ),
        *compile_baseline_distribution_report_facts(
            projected, evidence, reader_display_labels, context=context, manuscript_language=manuscript_language,
            label_spans=label_spans,
        ),
        *_compile_survival_cohort_report_facts(projected, evidence),
        *descriptive_facts,
        *compile_continuous_outcome_report_facts(
            projected, evidence=evidence, reader_display_labels=reader_display_labels,
            context=context, manuscript_language=manuscript_language, plan=plan, label_spans=label_spans,
        ),
        *_compile_ordered_continuous_outcome_report_facts(
            projected, evidence=evidence, plan=plan, context=context,
            reader_display_labels=reader_display_labels, manuscript_language=manuscript_language,
            label_spans=label_spans, include_distributions=include_ordered_outcome_facts,
        ),
        *_compile_study_population_occurrence_report_facts(
            projected, evidence,
            resolved_labels,
            context=context, label_spans=label_spans,
        ),
        *compile_benchmark_report_facts(
            projected, evidence=evidence, reader_display_labels=reader_display_labels,
            context=context, manuscript_language=manuscript_language, plan=plan,
        ),
        *prediction_performance_report_facts(
            evidence, records, plan=plan,
            subsection=primary_result_heading(plan) if plan is not None else "Model performance",
        ),
        *prediction_secondary_report_facts(evidence, records, plan=plan),
    )


def release_report_fact_labels(facts, label_spans):
    """Use the reader spelling for coverage comparisons after binding."""
    return tuple(replace(fact, **{
        field: label_spans.release(value)
        for field in ("text", "abstract_text", "group_label", "outcome_label")
        if (value := getattr(fact, field)) is not None
    }) for fact in facts)


def _primary_result_regions(manuscript: str):
    """Locate quantitative reporting sections, not interpretive sections.

    Discussion and Conclusion must explain the evidence, but need not repeat
    every count. Their actual claims still pass the scientific/numeric gates.
    """
    for section in ("Abstract", "Results"):
        match = re.search(rf"^## {section}[ \t]*\r?\n(?P<body>.*?)(?=^##\s|\Z)", manuscript, re.M | re.S)
        if match is None:
            continue
        start, end = match.span("body")
        if section == "Abstract":
            for label, region in (("Results", "Abstract"), ("Conclusions", "Abstract Conclusions")):
                block = re.search(
                    rf"^\*\*{label}:\*\*(?P<body>.*?)(?=^\*\*[^*\n]+:\*\*|\Z)",
                    match["body"], re.M | re.S,
                )
                if block is not None:
                    yield region, start + block.start("body"), start + block.end("body")
            continue
        yield section, start, end


def _fact_present(body: str, fact: DescriptiveReportFact) -> bool:
    # This checks visibility, not numerical authority; STRICT binding follows.
    visible = re.sub(r"<!--.*?-->|```.*?```", "", body, flags=re.S)
    if fact.replaces_claim_ref and re.search(
        rf"^[ \t]*\{{claim:{re.escape(fact.replaces_claim_ref)}\}}[.!?]?[ \t]*$", visible, re.M,
    ):
        return True
    return fact_sentence_visible(body, re.sub(r"<!--[^\n]*?-->", "", fact.text))


def missing_primary_result_facts(manuscript: str, facts: Sequence[DescriptiveReportFact]):
    """Check every admitted primary metric/level, not merely any result number."""
    if not facts:
        return {}
    regions = {section: manuscript[start:end] for section, start, end in _primary_result_regions(manuscript)}
    return {
        section: missing for section in ("Abstract", "Results")
        if (missing := tuple(
            fact for fact in facts
            if (section in fact.required_result_sections
                or (section == "Abstract" and "Abstract Conclusions" in fact.required_result_sections))
            and not _fact_present(regions.get(
                "Abstract Conclusions" if "Abstract Conclusions" in fact.required_result_sections else section, "",
            ), (
                replace(fact, text=fact.abstract_text)
                if section == "Abstract" and fact.abstract_text else fact
            ))
        ))
    }


def place_primary_result_summaries(manuscript: str, facts: Sequence[DescriptiveReportFact]) -> str:
    """Carry verified primary counts into the abstract after scientific filtering.

    These are the same observed counts, not new effects, uncertainty estimates,
    literature comparisons or a substitute for interpretive review. Never
    manufacture Discussion or Conclusion content by appending result counts.
    """
    if not facts:
        return manuscript
    abstract_facts = tuple(
        replace(fact, text=fact.abstract_text) if fact.abstract_text else fact
        for fact in facts if {"Abstract", "Abstract Conclusions"}.intersection(fact.required_result_sections)
    )
    if not abstract_facts:
        return manuscript
    owned = {fact.scaffold for fact in abstract_facts}
    for section, start, end in reversed(tuple(_primary_result_regions(manuscript))):
        if section == "Results":  # The existing subsection owner handles Results.
            continue
        section_facts = tuple(fact for fact in abstract_facts if section in fact.required_result_sections)
        landmark_facts = tuple(fact for fact in section_facts if fact.product_id == "table:cohort_flow")
        body = manuscript[start:end]
        seen: set[str] = set()
        lines = []
        for line in body.splitlines():
            if line.strip() in owned:
                if line.strip() in seen:
                    continue
                seen.add(line.strip())
            lines.append(line)
        body = "\n".join(lines) + ("\n" if body.endswith("\n") else "")
        missing_landmark = list(dict.fromkeys(
            fact.scaffold for fact in landmark_facts if not _fact_present(body, fact)
        ))
        if missing_landmark:
            body = " " + " ".join(missing_landmark) + "\n\n" + body.lstrip()
        missing = list(dict.fromkeys(
            fact.scaffold for fact in section_facts
            if fact.product_id != "table:cohort_flow" and not _fact_present(body, fact)
        ))
        if missing:
            body = "\n\n" + "\n\n".join(missing) + "\n\n" + body.lstrip()
        manuscript = manuscript[:start] + body + manuscript[end:]
    return manuscript


def render_descriptive_report_claims(manuscript: str, facts: Sequence[DescriptiveReportFact]) -> str:
    """Project admitted claim tokens only after the scientific grammar gate.

    Numeric binding still follows this display projection. Keep machine claim
    tokens during Writer repair, where they are the semantic authority.
    """
    from .manuscript_surface import deduplicate_claim_paragraphs
    from .cohort_and_diagnostic_facts import remove_unfiltered_landmark_population_prose

    if any(
        fact.product_id == "table:cohort_flow" and "Abstract" in fact.required_result_sections
        for fact in facts
    ):
        manuscript = remove_unfiltered_landmark_population_prose(manuscript)
    manuscript = deduplicate_claim_paragraphs(manuscript)
    # Compress only a consecutive set of complete claims from one verified
    # endpoint/source in interpretive sections. Keep each group and percentage, without
    # repeating every numerator/denominator or inventing an effect contrast.
    regions = []
    for section in ("Discussion", "Conclusion"):
        match = re.search(rf"(?ms)^## {section}[ \t]*\n(?P<body>.*?)(?=^## |\Z)", manuscript)
        if match:
            regions.append(match.span("body"))
    abstract = re.search(r"(?ms)^## Abstract[ \t]*\n(?P<body>.*?)(?=^## |\Z)", manuscript)
    if abstract:
        conclusion = re.search(r"(?ms)^\*\*Conclusions:\*\*(?P<body>.*?)(?=^\*\*[^*\n]+:\*\*|\Z)", abstract["body"])
        if conclusion:
            regions.append(tuple(abstract.start("body") + offset for offset in conclusion.span("body")))
    for start, end in sorted(regions, reverse=True):
        body = manuscript[start:end]
        tokens = {fact.replaces_claim_ref: fact for fact in facts if fact.replaces_claim_ref}
        pattern = r"(?:^[ \t]*\{claim:[A-Za-z0-9_.-]+\}[.!?]?[ \t]*(?:\n|$)\s*)+"

        def summarize(match):
            refs = re.findall(r"\{claim:([^}]+)\}", match.group())
            if len(refs) == 1 and "### Descriptive results" not in manuscript:
                return match.group()
            selected = [tokens.get(ref) for ref in refs]
            if any(fact is None or fact.estimate_pct is None or not fact.group_label or not fact.outcome_label for fact in selected):
                return match.group()
            if len(set(refs)) != len(refs) or len({(fact.evidence_id, fact.source_sha256, fact.outcome_label) for fact in selected}) != 1:
                return match.group()
            # A Writer may choose only one group's token for its conclusion.
            # The same verified outcome product authorizes all its groups.
            owner = selected[0]
            selected = [fact for fact in tokens.values() if (
                fact.evidence_id, fact.source_sha256, fact.outcome_label
            ) == (owner.evidence_id, owner.source_sha256, owner.outcome_label)]
            if len(selected) < 2:
                return match.group()
            values = "; ".join(f"{fact.estimate_pct:.2f}% in the {fact.group_label} group" for fact in selected)
            citations = " ".join(f"{{evidence:{key}}}" for key in dict.fromkeys(
                key for fact in selected for key in (fact.evidence_id, *fact.supporting_evidence_ids)
            ))
            return (f"Observed {selected[0].outcome_label} proportions were {values} "
                    f"{citations}. "
                    "These are descriptive, unadjusted proportions; they do not establish an adjusted or causal effect.\n\n")

        body = re.sub(pattern, summarize, body, flags=re.M)
        manuscript = manuscript[:start] + body + manuscript[end:]
    # Replace only a complete token matched to the same verified source/level.
    # Other claims and model-authored sentences are not deduplicated by numbers
    # or similarity; an unrelated endpoint can have exactly the same count.
    for fact in facts:
        if fact.replaces_claim_ref:
            quantitative_regions = tuple(_primary_result_regions(manuscript))

            def project(match):
                if fact.abstract_text and any(
                    section == "Abstract" and start <= match.start() < end
                    for section, start, end in quantitative_regions
                ):
                    return replace(fact, text=fact.abstract_text).scaffold
                if any(start <= match.start() < end for _, start, end in quantitative_regions):
                    return fact.scaffold
                # The source-bound claim authorizes both the count and its
                # interpretation ceiling. Never drop that ceiling in an
                # interpretive section when replacing a complete claim token.
                return fact.scaffold + " This was a descriptive, unadjusted, noncausal estimate."

            manuscript = re.sub(
                rf"^[ \t]*\{{claim:{re.escape(fact.replaces_claim_ref)}\}}[.!?]?[ \t]*$",
                project, manuscript, flags=re.M,
            )
    automatic = tuple(fact for fact in facts if "Results" in fact.required_result_sections)
    manuscript = place_descriptive_report_facts(manuscript, automatic)
    manuscript = _fill_empty_cohort_characteristics_from_cohort_sources(manuscript, facts)
    return place_primary_result_summaries(manuscript, facts)


def restore_descriptive_revision_claims(manuscript: str, facts: Sequence[DescriptiveReportFact]) -> str:
    """Re-admit exact prior rendered claims; all numbers must be rebound later.

    Older report revisions saved the bound draft instead of a canonical Writer
    draft. Remove its old footnote cache and recover only verbatim host claims.
    Free prose and changed values still face the ordinary scientific filter.
    """
    text = re.sub(r"(?m)^\[\^claim_\d+\]:.*$", "", manuscript)
    text = re.sub(r"\[\^claim_\d+\]", "", text)
    for fact in facts:
        if fact.replaces_claim_ref:
            prior = fact.scaffold + " This was a descriptive, unadjusted, noncausal estimate."
            text = re.sub(r"(?m)^[ \t]*" + re.escape(prior) + r"[ \t]*$",
                          lambda _: "{claim:" + fact.replaces_claim_ref + "}", text)
    return text


def _subsection_body_span(body: str, heading: re.Match[str]) -> tuple[int, int]:
    next_heading = re.search(r"^###\s+", body[heading.end():], re.M)
    stop = heading.end() + next_heading.start() if next_heading else len(body)
    return heading.end(), stop


def _subsection_has_substantive_prose(subsection_body: str) -> bool:
    """Whether a Results subsection already has prose beyond display callouts."""
    from .manuscript_text_primitives import _has_prose
    from .manuscript_surface import _CLAIM_PLACEHOLDER_RE, _strip_audit_markup

    if _CLAIM_PLACEHOLDER_RE.search(subsection_body):
        return True
    substantive = re.sub(
        r"\bSee\s+(?:Figure|Table)\s+[A-Z]?\d+[a-z]?\s*[.!]?",
        "", _strip_audit_markup(subsection_body), flags=re.I,
    )
    return _has_prose(substantive)


def _synthesized_cohort_fact(
    cohort_sources: Sequence[DescriptiveReportFact],
) -> DescriptiveReportFact | None:
    # Copy the recorded cohort_n, not a number parsed from prose or an
    # outcome denominator. Different analysis cohorts cannot be collapsed
    # into one unqualified cohort count.
    counts = {_count(fact.cohort_n, positive=True) for fact in cohort_sources}
    if len(counts) != 1:
        return None
    source = cohort_sources[0]
    return DescriptiveReportFact(
        subsection="Cohort characteristics",
        text=f"The analysis cohort comprised {source.cohort_n:,} {source.analysis_unit}",
        evidence_id=source.evidence_id, source_sha256=source.source_sha256,
        source_fields=(source.cohort_source_field,),
    )


def _fill_empty_cohort_characteristics_from_cohort_sources(
    manuscript: str, facts: Sequence[DescriptiveReportFact],
) -> str:
    """Fill callout-only Cohort characteristics from a primary descriptive source."""
    cohort_sources = tuple(
        fact for fact in facts
        if fact.cohort_n is not None and "Abstract" not in fact.required_result_sections
    )
    if not cohort_sources:
        return manuscript
    section = re.search(r"^## Results[ \t]*$", manuscript, re.M)
    if section is None:
        return manuscript
    following = re.search(r"^##\s+", manuscript[section.end():], re.M)
    end = section.end() + following.start() if following else len(manuscript)
    body = manuscript[section.end():end]
    cohort_heading = re.search(r"^### Cohort characteristics[ \t]*$", body, re.M)
    if cohort_heading is None:
        return manuscript
    body_start, stop = _subsection_body_span(body, cohort_heading)
    if _subsection_has_substantive_prose(body[body_start:stop]):
        return manuscript
    cohort_fact = _synthesized_cohort_fact(cohort_sources)
    if cohort_fact is None:
        return manuscript
    body = body[:cohort_heading.end()] + "\n\n" + cohort_fact.scaffold + "\n" + body[cohort_heading.end():]
    return manuscript[:section.end()] + body + manuscript[end:]


def place_descriptive_report_facts(manuscript: str, facts: Sequence[DescriptiveReportFact]) -> str:
    """Place host-owned Results sentences after filtering, without model prose."""

    from .prediction_report_facts import ensure_prediction_result_headings

    facts = tuple(fact for fact in facts if fact.required_result_sections != ("Abstract Conclusions",))
    manuscript = ensure_prediction_result_headings(manuscript, facts)
    section = re.search(r"^## Results[ \t]*$", manuscript, re.M)
    if section is None or not facts:
        return manuscript
    following = re.search(r"^##\s+", manuscript[section.end():], re.M)
    end = section.end() + following.start() if following else len(manuscript)
    body = manuscript[section.end():end]
    # Modern descriptive reports pair Cohort characteristics with Descriptive
    # results. Keep primary outcome and exposure-distribution shares in
    # Descriptive results, while cohort-level facts (grouped Table 1, landmark
    # cohort, study-population occurrence, group definitions) stay in Cohort
    # characteristics whenever that heading exists. Legacy layouts stay readable.
    descriptive_heading = re.search(r"^### Descriptive results[ \t]*$", body, re.M)
    cohort_heading = re.search(r"^### Cohort characteristics[ \t]*$", body, re.M)
    destinations: dict[str, list[DescriptiveReportFact]] = {}
    for fact in facts:
        if descriptive_heading is not None and (
            fact.subsection == "Primary outcome"
            or (
                fact.subsection == "Cohort characteristics"
                and (
                    cohort_heading is None
                    or fact.cohort_n is not None
                    or (
                        fact.outcome == "exposure_distribution"
                        and not fact.text.startswith("In the study cohort, ")
                    )
                )
            )
        ):
            name = "Descriptive results"
        else:
            name = fact.subsection
        destinations.setdefault(name, []).append(fact)
    cohort_sources = tuple(
        fact for fact in facts
        if fact.cohort_n is not None and {"Abstract", "Results"}.issubset(fact.required_result_sections)
    )
    if (descriptive_heading is not None or cohort_heading is not None) and cohort_sources:
        cohort_fact = _synthesized_cohort_fact(cohort_sources)
        if cohort_fact is not None:
            destinations.setdefault("Cohort characteristics", []).append(cohort_fact)
    owned_targets: dict[str, str | None] = {}
    for subsection, subsection_facts in destinations.items():
        has_heading = re.search(rf"^### {re.escape(subsection)}[ \t]*$", body, re.M) is not None
        for fact in subsection_facts:
            owned_targets[fact.scaffold] = subsection if has_heading else None
    seen: set[str] = set()
    current_subsection: str | None = None
    lines = []
    for line in body.splitlines():
        heading_match = re.match(r"^### ([^\r\n]+?)[ \t]*$", line)
        if heading_match is not None:
            current_subsection = heading_match.group(1)
        stripped = line.strip()
        if stripped in owned_targets:
            target = owned_targets[stripped]
            if target is not None and current_subsection != target:
                continue
            if stripped in seen:
                continue
            seen.add(stripped)
        lines.append(line)
    body = "\n".join(lines) + ("\n" if body.endswith("\n") else "")
    for subsection, subsection_facts in destinations.items():
        heading = re.search(rf"^### {re.escape(subsection)}[ \t]*$", body, re.M)
        if heading is None:
            continue
        body_start, stop = _subsection_body_span(body, heading)
        existing = body[body_start:stop].splitlines()
        missing = list(dict.fromkeys(
            fact.scaffold for fact in subsection_facts if fact.scaffold not in existing
        ))
        if missing:
            body = body[:heading.end()] + "\n\n" + "\n\n".join(missing) + "\n" + body[heading.end():]
    return manuscript[:section.end()] + body + manuscript[end:]


_CONTINUOUS_FIELDS = ("group_n", "n_nonmissing", "missing_n", "median", "q25", "q75")
_COUNTS = _CONTINUOUS_FIELDS[:3]
_CJK = re.compile(r"[\u3400-\u9fff]")


def _read(evidence, record):
    path = verified_run_evidence_path(evidence.root, record)
    if path is None:
        raise DescriptiveReportFactError(
            "Descriptive writer source failed digest verification",
            code="descriptive_source_digest_mismatch",
        )
    return path.read_text(encoding="utf-8")


def _groupings(evidence):
    record = evidence.get("exposure_groupings")
    if record is None:
        return None, [], {}
    payload = json.loads(_read(evidence, record))
    rows = exposure_group_label_rows(payload, record_sha256=record.sha256)
    compiled = payload.get("compiled") if isinstance(payload.get("compiled"), Mapping) else {}
    parameters = {
        item["variable"]: item["derivation"]
        for item in compiled.get("groupings", [])
        if item.get("disposition") == "applied"
    }
    return record, rows, parameters


def manuscript_group_labels(evidence, labels, *, language="en"):
    """The grouping owner's study labels, or its English rule when needed.

    Integer and float transports of the owner's integer codes name the same
    declared level. An unlabelled level remains code-only, even when a caller
    supplied an unsupported clinical translation.
    """
    named, citations = dict(labels), {}
    zh = str(language).lower().startswith("zh")
    inequalities = (
        (("<=", "不高于"), (">=", "不低于"), ("≤", "不高于"), ("≥", "不低于"), ("<", "低于"), (">", "高于"))
        if zh else
        (("<=", "at most"), (">=", "at least"), ("≤", "at most"), ("≥", "at least"), ("<", "below"), (">", "above"))
    )
    record, groups, parameters = _groupings(evidence)
    for group in groups:
        variable = group["variable"]
        for level in group["levels"]:
            label = level["label"]
            if label and str(language).lower().startswith("en") and _CJK.search(label):
                label = grouping_rule_texts(parameters[variable], include_measure=False)[level["group"]]
            if label:
                # Keep inequalities readable without introducing HTML markup.
                if zh:
                    for op, word in inequalities:
                        label = label.replace(op, word)
                else:
                    for op, word in inequalities:
                        if op in label:
                            label = re.sub(
                                rf"(?P<l>[^\s(\[])?{re.escape(op)}(?P<r>[^\s)\],;])?",
                                lambda m, w=word: (
                                    (f"{m['l']} " if m["l"] else "") + w + (f" {m['r']}" if m["r"] else "")
                                ),
                                label,
                            )
                label = " ".join(label.replace("*", "").replace("_", " ").split())
                if _has_unsafe_reader_markup(label) or re.search(r"[#|\n\r]", label):
                    raise DescriptiveReportFactError(
                        "Grouping label cannot be carried in a result sentence",
                        code="unsafe_grouping_label",
                    )
            for code in (str(level["code"]), f"{level['code']:.1f}"):
                key = f"{variable}={code}"
                named[key] = label or key
                if label:
                    citations[key] = (record.evidence_id,)
    return named, citations


def _continuous_tables(records, evidence):
    for row in current_successful_step_records(records or ()):
        hint = row.get("step_summary", {})
        if not (
            hint.get("interpretation_class") == "continuous_outcome_summary"
            or hint.get("deterministic_standard_analysis") == "continuous_outcome_summary"
            or CONTINUOUS_OUTCOME_OUTPUT in hint.get("output_files", {})
        ):
            continue
        record = evidence.get(str(row.get("step_summary_evidence_id") or ""))
        if (
            record is None or record.kind != "statistic" or record.produced_by_step != row["step_id"]
            or record.evidence_id not in row.get("evidence_ids", ())
        ):
            raise DescriptiveReportFactError(
                "Continuous summary is not active evidence of its producing step",
                code="continuous_summary_inactive",
            )
        summary = json.loads(_read(evidence, record))
        if summary.get("interpretation_class") != "continuous_outcome_summary":
            continue
        if not (
            summary.get("status") == "ok" and summary.get("analysis_role") == "secondary"
            and summary.get("interpretation_ceiling") == "descriptive_unadjusted_not_causal"
            and summary.get("adjusted_effect") is None
            and summary.get("uncertainty_interval") is None and not summary.get("inferential_tests")
        ):
            raise DescriptiveReportFactError(
                "Continuous descriptive source exceeds its claim ceiling",
                code="continuous_claim_ceiling_exceeded",
            )
        filename = summary.get("output_files", {}).get(CONTINUOUS_OUTCOME_OUTPUT)
        if not filename:
            raise DescriptiveReportFactError(
                "Continuous summary names no owned table",
                code="continuous_table_unnamed",
            )
        tables = [
            item for item in evidence.records()
            if item.kind == "table" and item.produced_by_step == row["step_id"]
            and item.evidence_id in row.get("evidence_ids", ())
            and evidence_artifact_basename_stem(Path(item.relative_path), item.evidence_id) == Path(filename).stem
        ]
        if len(tables) != 1:
            raise DescriptiveReportFactError(
                "Continuous source needs exactly one active owned table",
                code="continuous_table_count_invalid",
            )
        table = tables[0]
        rows = list(csv.DictReader(io.StringIO(_read(evidence, table))))
        seen = set()
        for position, cell in enumerate(rows):
            if cell.get("variable") not in summary.get("outcome_variables", ()):
                raise DescriptiveReportFactError(
                    "Continuous table names an undeclared outcome",
                    code="continuous_outcome_undeclared",
                )
            coordinate = (cell.get("variable"), cell.get("row_role"), cell.get("group"))
            if coordinate in seen:
                raise DescriptiveReportFactError(
                    "Continuous table duplicates an outcome group",
                    code="continuous_group_duplicate",
                )
            seen.add(coordinate)
            for key in _CONTINUOUS_FIELDS:
                raw = cell.get(key)
                try:
                    value = float(raw) if raw not in (None, "") else None
                except (TypeError, ValueError) as exc:
                    raise DescriptiveReportFactError(
                        "Invalid continuous outcome value",
                        code="continuous_value_invalid",
                    ) from exc
                if value is not None and not math.isfinite(value):
                    raise DescriptiveReportFactError(
                        "Nonfinite continuous result",
                        code="continuous_value_nonfinite",
                    )
                if key in _COUNTS:
                    if value is None or value < 0 or not value.is_integer():
                        raise DescriptiveReportFactError(
                            "Invalid continuous outcome count",
                            code="continuous_count_invalid",
                        )
                    value = int(value)
                cell[key] = value
            if cell["n_nonmissing"] + cell["missing_n"] != cell["group_n"]:
                raise DescriptiveReportFactError(
                    "Continuous outcome counts do not partition their group",
                    code="continuous_partition_mismatch",
                )
            quantiles = [cell[key] for key in ("q25", "median", "q75")]
            if cell["n_nonmissing"]:
                if any(x is None for x in quantiles) or quantiles != sorted(quantiles):
                    raise DescriptiveReportFactError(
                        "Continuous quantiles are missing or unordered",
                        code="continuous_quantiles_invalid",
                    )
            elif any(x is not None for x in quantiles):
                raise DescriptiveReportFactError(
                    "Unobserved outcome cannot supply quantiles",
                    code="continuous_unobserved_quantiles",
                )
            yield row["step_id"], summary, table, position, cell


def _continuous_distribution(row, unit, *, observed):
    if not observed:
        return "unavailable (no observed values)"
    values = {
        key: round_reader_numeric_display(f"{row[key]:.12f}")[0]
        for key in ("median", "q25", "q75")
    }
    suffix = " " + unit if unit else ""
    return f"{values['median']}{suffix} (IQR {values['q25']}–{values['q75']})"


def _continuous_outcome_statement(label, parts, tails=()):
    text = f"Median {label} was {_join(parts)}" if parts else f"For {label}"
    if tails:
        text += ("; " if parts else ", ") + "; ".join(tails)
    return text


def compile_continuous_outcome_report_facts(records, *, evidence, reader_display_labels,
                                           context=None, manuscript_language="en", plan=None, label_spans=None):
    """Copy each declared continuous outcome's median, IQR, unit and counts."""
    from .manuscript_labels import source_bound_manuscript_labels

    labels, citations = manuscript_group_labels(evidence, source_bound_manuscript_labels(
        context, reader_display_labels, language=manuscript_language,
    ), language=manuscript_language)
    variables = {v.name: v for v in getattr(context, "variables", ())}
    planned = {step.step_id: step for step in getattr(plan, "steps", ())}
    grouped = {}
    unit_name = _analysis_unit(context)
    for step_id, summary, source, position, row in _continuous_tables(records, evidence):
        outcome = row["variable"]
        if plan is not None and (
            step_id not in planned or outcome not in continuous_outcome_columns(planned[step_id])[1:]
            or summary.get("grouping_variable") != continuous_outcome_columns(planned[step_id])[0]
        ):
            raise DescriptiveReportFactError(
                "Continuous result does not answer its declared plan outcome",
                code="continuous_plan_mismatch",
            )
        if row["row_role"] not in {"overall", "exposure_level"}:
            raise DescriptiveReportFactError(
                "Unknown continuous result row role",
                code="continuous_row_role_unknown",
            )
        grouping_var = summary["grouping_variable"]
        coordinate = f"{grouping_var}={row['group']}"
        quoted_coordinate = f"{grouping_var}={json.dumps(row['group'], ensure_ascii=False)}"
        raw_group = labels.get(coordinate, labels.get(quoted_coordinate, coordinate))
        group, used_group_label = _resolve_reader_label(raw_group, fallback=coordinate)
        raw_outcome = labels.get(outcome, outcome)
        outcome_reader, used_outcome_label = _resolve_reader_label(raw_outcome, fallback=outcome)
        label = in_sentence_label(outcome_reader)
        unit = row.get("unit") or getattr(variables.get(outcome), "unit", None) or ""
        if (
            (unit and (_has_unsafe_reader_markup(unit) or re.search(r"[*_#|\n\r]", unit)))
            or re.search(r"[#|\n\r]", f"{label}{group}")
        ):
            raise DescriptiveReportFactError(
                "Unsafe continuous reader label",
                code="unsafe_continuous_reader_label",
            )
        if label_spans is not None:
            if used_group_label and raw_group != coordinate:
                group = label_spans.mark(group)
            if used_outcome_label and raw_outcome != outcome:
                label = label_spans.mark(label)
        distribution = _continuous_distribution(row, unit, observed=row["n_nonmissing"])
        if row["missing_n"]:
            distribution += (f" ({row['n_nonmissing']:,} observed; {row['missing_n']:,} missing "
                             f"of {row['group_n']:,} {unit_name})")
        role = "overall" if row["row_role"] == "overall" else "unmeasured" if row["group"] == "Missing" else "group"
        part = (f"{distribution} in {group}" if role == "group" else
                f"the overall median was {distribution}" if role == "overall" else
                f"the median among {row['group_n']:,} {unit_name} with unmeasured exposure was {distribution}")
        group_citations = citations.get(coordinate, citations.get(quoted_coordinate, ())) if used_group_label else ()
        fact = DescriptiveReportFact(
            subsection="Secondary analyses", text="",
            evidence_id=source.evidence_id, source_sha256=source.sha256,
            source_fields=tuple(f"rows[{position}].{key}" for key in _CONTINUOUS_FIELDS),
            supporting_evidence_ids=group_citations,
            step_id=step_id, product_id=CONTINUOUS_OUTCOME_OUTPUT, outcome=outcome,
        )
        grouped.setdefault((step_id, source.evidence_id, outcome, label), []).append((role, part, fact))
    facts = []
    for (_step, _source, _outcome, label), rows in grouped.items():
        parts = [part for role, part, _fact in rows if role == "group"]
        tails = [part for wanted in ("overall", "unmeasured") for role, part, _fact in rows if role == wanted]
        facts.extend(_combined_facts(
            [fact for _role, _part, fact in rows], _continuous_outcome_statement(label, parts, tails),
        ))
    return tuple(facts)


ORDERED_CONTINUOUS_TREND_PRODUCT = "statistic:ordered_continuous_trend"


def _compile_ordered_continuous_outcome_report_facts(
    records, *, evidence, plan, context, reader_display_labels, manuscript_language="en", label_spans=None,
    include_distributions=True,
):
    """Render registered ordered summaries and the separately estimated trend."""
    from .manuscript_labels import source_bound_manuscript_labels

    steps = {
        step.step_id: step for step in getattr(plan, "steps", ())
        if step.planned_analysis_role == "secondary" and is_ordered_stratified_analysis_step(step)
    }
    if not steps:
        return ()
    labels, citations = manuscript_group_labels(evidence, source_bound_manuscript_labels(
        context, reader_display_labels, language=manuscript_language,
    ), language=manuscript_language)
    units = {variable.name: variable.unit for variable in getattr(context, "variables", ())}
    facts = []
    for row in current_successful_step_records(records):
        step = steps.get(row["step_id"])
        if step is None:
            continue
        source = evidence.get(str(row.get("step_summary_evidence_id") or ""))
        if (
            source is None or source.kind != "statistic" or source.produced_by_step != step.step_id
            or source.generation_mode != "deterministic_standard"
            or source.evidence_id not in row.get("evidence_ids", ())
        ):
            continue
        summary = _verified_evidence_json(evidence, source.evidence_id, exact_evidence_id=True)
        if summary.get("interpretation_class") != ORDERED_STRATIFIED_INTERPRETATION_CLASS:
            continue
        report = summary.get("reportable_secondary_results", {})
        contract = summary.get("ordered_stratified_contract", {})
        if not isinstance(report, dict) or not isinstance(contract, dict):
            continue
        outcome, exposure = report.get("continuous_outcome"), report.get("ordered_exposure")
        if (
            not outcome or outcome not in step.inputs or exposure not in step.inputs
            or outcome != contract.get("continuous_outcome_column")
            or exposure != contract.get("ordered_exposure_column")
            or contract.get("execution_owner") != "ordered_stratified_executor_v1"
            or report.get("schema_version") != SECONDARY_REPORTING_SCHEMA_VERSION
            or report.get("interpretation_ceiling") != "secondary_association_not_causal"
        ):
            continue
        if include_distributions:
            unit = units.get(outcome) or ""
            if unit and (_has_unsafe_reader_markup(unit) or re.search(r"[*_#|\n\r]", unit)):
                raise DescriptiveReportFactError("Unsafe continuous reader label", code="unsafe_continuous_reader_label")
            fact = _ordered_continuous_fact(step, source, report, contract, labels, citations, unit, label_spans)
            if fact is not None:
                facts.append(fact)
        fact = _ordered_continuous_trend_fact(step, source, report, labels, label_spans)
        if fact is not None:
            facts.append(fact)
    return tuple(facts)


def _ordered_continuous_trend_fact(step, source, report, labels, label_spans):
    trend = report.get("continuous_trend")
    if not isinstance(trend, dict) or (
        trend.get("test_id"), trend.get("adjustment"), trend.get("effect_size_name")
    ) != ("jonckheere_terpstra", "crude", "cross_group_concordance_minus_discordance"):
        return None
    estimate = trend.get("effect_size")
    if type(estimate) not in (int, float) or not -1 <= estimate <= 1:
        return None
    outcome = report["continuous_outcome"]
    label, used_label = _resolve_reader_label(labels.get(outcome, outcome), fallback=outcome)
    label = in_sentence_label(label)
    if label_spans is not None and used_label and label != outcome:
        label = label_spans.mark(label)
    value, _ = round_reader_numeric_display(str(estimate))
    return DescriptiveReportFact(
        subsection="Secondary analyses", evidence_id=source.evidence_id, source_sha256=source.sha256,
        text=f"The unadjusted Jonckheere–Terpstra trend effect size for {label} was {value} "
             "(cross-group concordance minus discordance)",
        source_fields=("reportable_secondary_results.continuous_trend.effect_size",),
        required_result_sections=("Results",), step_id=step.step_id,
        product_id=ORDERED_CONTINUOUS_TREND_PRODUCT, outcome=outcome,
    )


def _ordered_continuous_fact(step, source, report, contract, labels, citations, unit, label_spans=None):
    exposure, outcome = report["ordered_exposure"], report["continuous_outcome"]
    levels = report.get("continuous_level_summaries")
    if not isinstance(levels, list) or not levels or any(
        not isinstance(row, dict) or "level" not in row or type(row.get("n")) is not int or row["n"] < 0
        for row in levels
    ):
        return None
    coordinates = [level_spelling(row["level"]) for row in levels]
    declared = contract.get("ordered_levels")
    if not isinstance(declared, list) or coordinates != [level_spelling(level) for level in declared]:
        return None
    if len(set(coordinates)) != len(coordinates):
        return None
    parts, fields, support = [], [], []
    for index, (level, row) in enumerate(zip(coordinates, levels)):
        values = [row.get(key) for key in ("q25", "median", "q75")]
        if row["n"] == 0:
            continue
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
            return None
        if values != sorted(values):
            return None
        coordinate = f"{exposure}={level}"
        group, used_label = _resolve_reader_label(labels.get(coordinate, coordinate), fallback=coordinate)
        if used_label:
            support.extend(citations.get(coordinate, ()))
            if label_spans is not None and group != coordinate:
                group = label_spans.mark(group)
        distribution = _continuous_distribution(row, unit, observed=True)
        parts.append(f"{distribution} in {group}")
        fields.extend(f"reportable_secondary_results.continuous_level_summaries[{index}].{key}"
                      for key in ("median", "q25", "q75"))
    if not parts:
        return None
    label, used_outcome_label = _resolve_reader_label(labels.get(outcome, outcome), fallback=outcome)
    if label_spans is not None and used_outcome_label and label != outcome:
        label = label_spans.mark(label)
    return DescriptiveReportFact(
        subsection="Secondary analyses", text=_continuous_outcome_statement(in_sentence_label(label), parts),
        evidence_id=source.evidence_id, source_sha256=source.sha256, source_fields=tuple(fields),
        required_result_sections=("Results",), supporting_evidence_ids=tuple(dict.fromkeys(support)),
        step_id=step.step_id, outcome=outcome,
    )


def descriptive_table_numeric_claims(evidence, records):
    """Numeric leaves from the same verified table/typed label records.

    These join the ordinary binder's candidate pool; wrong citations, changed
    values and stale/inactive products still fail the existing strict gate.
    """
    claims = []
    for step_id, _summary, source, position, row in _continuous_tables(records, evidence):
        for key in (*_CONTINUOUS_FIELDS, "group"):
            try:
                value = float(row[key])
            except (TypeError, ValueError):
                continue
            claims.append(NumericClaim(
                value=str(row[key]), canonical=value, evidence_id=source.evidence_id,
                step_id=step_id, source_field=f"rows[{position}].{key}",
            ))
    record, groups, parameters = _groupings(evidence)
    for group in groups:
        values = {float(level["code"]) for level in group["levels"]}
        values.update(value for values in grouping_rule_values(parameters[group["variable"]]).values() for value in values)
        for value in sorted(values):
            claims.append(NumericClaim(
                value=str(value), canonical=value, evidence_id=record.evidence_id,
                step_id=record.evidence_id, source_field=f"compiled.{group['variable']}.derivation",
            ))
    from .cohort_and_diagnostic_facts import (
        cohort_flow_table_numeric_claims,
        diagnostic_table_numeric_claims,
        table_one_baseline_numeric_claims,
    )
    from .prediction_report_facts import prediction_performance_numeric_claims

    claims.extend(cohort_flow_table_numeric_claims(evidence, records))
    claims.extend(table_one_baseline_numeric_claims(evidence, records))
    claims.extend(diagnostic_table_numeric_claims(evidence, records))
    claims.extend(prediction_performance_numeric_claims(evidence, records))
    return claims


_HIDDEN_MARKDOWN = re.compile(r"<!--.*?(?:-->|\Z)|```.*?(?:```|\Z)|~~~.*?(?:~~~|\Z)", re.S)
_QUESTION_TOKEN_LINE = re.compile(r"(?m)^[ \t]*(\{claim:[\w.-]+\})[.!?]?[ \t]*\r?$")
_QUESTION_PART_UNCOVERED = "writer_question_part_uncovered"


def _question_fact_token(fact: DescriptiveReportFact) -> str:
    if fact.replaces_claim_ref:
        return "{claim:" + fact.replaces_claim_ref + "}"
    identity = (fact.product_id, fact.outcome, fact.evidence_id, fact.source_sha256, fact.source_fields)
    fingerprint = sha256(repr(identity).encode()).hexdigest()[:16]
    return "{claim:" + f"{fact.step_id}.report_fact_{fingerprint}" + "}"


def _visible_markdown(manuscript: str) -> str:
    return _HIDDEN_MARKDOWN.sub(lambda match: re.sub(r"[^\r\n]", " ", match[0]), manuscript)


def _question_subsection_spans(visible: str) -> dict[str, int]:
    """Return visible Results subsection insertion points in the original text."""
    return {
        match[1].strip(): start + match.end()
        for section, start, stop in _primary_result_regions(visible) if section == "Results"
        for match in re.finditer(r"(?m)^### ([^\r\n]+)(?=\r?$)", visible[start:stop])
    }


def _question_fact_subsection(fact: DescriptiveReportFact, headings: Mapping[str, int]) -> str:
    if (
        fact.subsection == "Cohort characteristics"
        and fact.cohort_n is None
        and fact.text.startswith("In the study cohort, ")
        and "Cohort characteristics" in headings
    ):
        return "Cohort characteristics"
    if "Descriptive results" in headings and fact.subsection in {"Cohort characteristics", "Primary outcome"}:
        return "Descriptive results"
    return fact.subsection


def insert_question_fact_tokens(manuscript: str, repairs: Sequence[Mapping[str, Any]]) -> tuple[str, list[dict]]:
    """Insert exact placeholders at their visible Results subsection headings."""
    headings = _question_subsection_spans(_visible_markdown(manuscript))
    inserted = [dict(repair) for repair in repairs if repair["subsection"] in headings]
    for repair in sorted(inserted, key=lambda item: headings[item["subsection"]], reverse=True):
        pos = headings[repair["subsection"]]
        manuscript = manuscript[:pos] + "\n\n" + repair["claim_placeholder"] + "\n" + manuscript[pos:]
    return manuscript, inserted


def take_question_fact_tokens(manuscript: str, facts: Sequence[DescriptiveReportFact]):
    """Take standalone slots and exact host-owned cohort lines from visible Results.

    The ordinary resolver still judges every remaining claim token. Only exact
    admitted facts are projected after that grammar, before evidence and value binding.
    """
    by_line = {_question_fact_token(fact): fact for fact in facts if fact.step_id and not fact.replaces_claim_ref}
    by_line.update((fact.scaffold, fact) for fact in facts
                   if fact.subsection == "Cohort characteristics" and "Results" in fact.required_result_sections)
    if not by_line:
        return manuscript, ()
    visible = _visible_markdown(manuscript)
    selected = []
    for section, start, stop in _primary_result_regions(visible):
        if section != "Results":
            continue
        for match in reversed(tuple(re.finditer(r"[^\r\n]+", visible[start:stop]))):
            line = match[0].strip()
            token = _QUESTION_TOKEN_LINE.fullmatch(line)
            fact = by_line.get(token[1] if token else line)
            position = slice(start + match.start(), start + match.end())
            if fact is not None and match[0] == manuscript[position]:
                selected.append(fact)
                manuscript = manuscript[:position.start] + manuscript[position.stop:]
    return manuscript, tuple(reversed(selected))


def writer_question_coverage(manuscript, *, plan, facts, evidence, claims=(), claim_labels=None):
    """A typed finding for every planned descriptive part without a bound result."""
    requirements = []
    for step in getattr(plan, "steps", ()):
        spec = step.exposure_outcome_distribution_spec
        if spec is not None and step.planned_analysis_role in {"primary", "secondary"}:
            for part in ("exposure_distribution", spec.outcome):
                requirements.append((step, "table:exposure_outcome_distribution", part))
        if CONTINUOUS_OUTCOME_OUTPUT in step.expected_outputs:
            requirements.extend((step, CONTINUOUS_OUTCOME_OUTPUT, outcome)
                                for outcome in continuous_outcome_columns(step)[1:])

    if not requirements:
        return []
    visible = _visible_markdown(manuscript)
    lines = [
        line for section, start, stop in _primary_result_regions(visible)
        if section == "Results" for line in visible[start:stop].splitlines()
    ]
    headings = _question_subsection_spans(visible)

    def cited_fact(fact):
        source = evidence.get(fact.evidence_id)
        return source if (source is not None and source.sha256 == fact.source_sha256
                          and source.produced_by_step == fact.step_id) else None

    def covered(fact):
        source = cited_fact(fact)
        return source is not None and any(
            (f"{{evidence:{source.evidence_id}}}" in line or
             f'({source.relative_path} "sha256={source.sha256[:8]}")' in line)
            and fact_sentence_visible(line, fact.text)
            for line in lines
        )

    findings = []
    for step, product, part in requirements:
        step_id = step.step_id
        candidates = [fact for fact in facts if
                      (fact.step_id, fact.product_id, fact.outcome) == (step_id, product, part)
                      and cited_fact(fact) is not None]
        if candidates:
            missing_candidates = [fact for fact in candidates if not covered(fact)]
            if not missing_candidates:
                continue
            candidates = missing_candidates
        elif product == "table:exposure_outcome_distribution" and part != "exposure_distribution":
            # Interval analyses already report each outcome risk via the
            # registered scientific claim renderer. Keep its original wording.
            subsection = ("Secondary analyses" if step.planned_analysis_role == "secondary"
                          else primary_result_heading(plan))
            for claim in claims:
                if (claim.step_id != step_id or claim.outcome != part
                        or claim.claim_type != "descriptive_absolute_risk"):
                    continue
                source = evidence.get(claim.evidence_id)
                if source is not None and source.produced_by_step == step_id:
                    candidates.append(DescriptiveReportFact(
                        subsection, round_reader_numeric_display(claim.render_reader_text(labels=claim_labels))[0],
                        source.evidence_id, source.sha256, (), replaces_claim_ref=claim.claim_ref,
                        step_id=step_id, product_id=product, outcome=part,
                    ))
            missing = [fact for fact in candidates if not covered(fact)]
            if candidates and not missing:
                continue
            candidates = missing
        unique = {_question_fact_token(fact): fact for fact in candidates}
        repairs = [
            {"subsection": _question_fact_subsection(fact, headings), "text": fact.text,
             "claim_placeholder": token}
            for token, fact in unique.items()
        ]
        findings.append(ValidationFinding(
            validator="writer_question_coverage", severity="error",
            message=f"No bound Results sentence for {step_id} / {product} / {part}.",
            detail={"reason_code": _QUESTION_PART_UNCOVERED, "step_id": step_id,
                    "product_id": product, "outcome": part, "repair_facts": repairs},
        ))
    return findings


def render_local_outcome_missingness(*, plan: Any, records: Sequence[Mapping[str, Any]],
                                     evidence: Any, language: str) -> tuple[str, dict[str, NumericClaim]]:
    """Copy full-cohort outcome availability from a sealed distribution product.

    Called after model work. No patient rows are opened; the new local JSON
    records the two overall cells and their exact step/product dependencies.
    """
    from ..audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
    from ..authority.run_input import verified_deferred_input_capsule_digest

    actual_capsule_sha = verified_deferred_input_capsule_digest(run_dir=evidence.root, evidence_store=evidence)
    if actual_capsule_sha is None:
        raise DescriptiveReportFactError("outcome_missing_actual_input_missing", code="outcome_missing_actual_input_missing")
    steps = [step for step in getattr(plan, "steps", ())
             if getattr(step, "planned_analysis_role", None) == "primary"
             and getattr(step, "exposure_outcome_distribution_spec", None) is not None]
    if len(steps) != 1:
        raise DescriptiveReportFactError("outcome_missing_primary_distribution_invalid", code="outcome_missing_primary_distribution_invalid")
    step = steps[0]
    current = current_successful_step_records(records)
    projected = RegisteredOutputEnvelopeConsumer().authoritative_writer_records(current, evidence_store=evidence)
    matches = [row for row in projected if row.get("step_id") == step.step_id and row.get("status") == "ok"]
    if len(matches) != 1:
        raise DescriptiveReportFactError("outcome_missing_distribution_not_current", code="outcome_missing_distribution_not_current")
    row = matches[0]
    if row.get("run_input_capsule_sha256") != actual_capsule_sha:
        raise DescriptiveReportFactError("outcome_missing_actual_input_mismatch", code="outcome_missing_actual_input_mismatch")
    summary_id = str(row.get("step_summary_evidence_id") or "")
    source = evidence.get(summary_id)
    summary = _verified_evidence_json(evidence, summary_id, exact_evidence_id=True, expected_kind="statistic")
    if (source is None or source.produced_by_step != step.step_id
            or not exposure_outcome_distribution_result_receipt_valid(summary)
            or summary.get("exposure") != step.exposure_outcome_distribution_spec.exposure
            or summary.get("outcome") != "death"
            or summary.get("outcome") != step.exposure_outcome_distribution_spec.outcome
            or summary.get("denominator_policy") != "observed_outcome_rows"
            or step.exposure_outcome_distribution_spec.denominator_policy != "observed_outcome_rows"):
        raise DescriptiveReportFactError("outcome_missing_distribution_authority_invalid", code="outcome_missing_distribution_authority_invalid")
    reconciliation = summary.get("source_row_count_reconciliation") or {}
    cohort_n = _count(summary.get("cohort_n"))
    if (reconciliation.get("source_rows") != cohort_n
            or reconciliation.get("analyzed_rows") != cohort_n
            or reconciliation.get("excluded_missing_exposure_rows") != 0
            or reconciliation.get("filtering_performed") is not False):
        raise DescriptiveReportFactError("outcome_missing_full_cohort_unavailable", code="outcome_missing_full_cohort_unavailable")
    binding = (row.get("writer_artifact_bindings") or {}).get("table:exposure_outcome_distribution")
    if not isinstance(binding, Mapping):
        raise DescriptiveReportFactError("outcome_missing_distribution_table_missing", code="outcome_missing_distribution_table_missing")
    table = evidence.get(binding.get("evidence_id"))
    if (table is None or table.kind != "table" or table.produced_by_step != step.step_id
            or table.sha256 != binding.get("sha256")):
        raise DescriptiveReportFactError("outcome_missing_distribution_table_invalid", code="outcome_missing_distribution_table_invalid")
    path = verified_run_evidence_path(evidence.root, table)
    if path is None:
        raise DescriptiveReportFactError("outcome_missing_distribution_table_invalid", code="outcome_missing_distribution_table_invalid")
    with path.open(encoding="utf-8", newline="") as handle:
        table_rows = list(csv.DictReader(handle))
    overall_rows = [item for item in table_rows if item.get("row_role") == "overall"]
    if len(overall_rows) != 1:
        raise DescriptiveReportFactError("outcome_missing_full_cohort_unavailable", code="outcome_missing_full_cohort_unavailable")
    overall = overall_rows[0]
    def cell(name: str) -> int:
        value = overall.get(name, "")
        if not re.fullmatch(r"0|[1-9][0-9]*", value):
            raise DescriptiveReportFactError("outcome_missing_distribution_count_invalid", code="outcome_missing_distribution_count_invalid")
        return int(value)
    missing, known, total = cell("outcome_missing_n"), cell("outcome_observed_n"), cell("n_rows")
    if total != cohort_n or known + missing != total or cell("outcome_denominator") != known:
        raise DescriptiveReportFactError("outcome_missing_distribution_count_invalid", code="outcome_missing_distribution_count_invalid")
    claims = evidence.authoritative_numeric_claims(records)
    risks = summary["descriptive_estimates"]["outcome_absolute_risks"]
    if not isinstance(risks, list) or not risks:
        raise DescriptiveReportFactError("outcome_missing_distribution_count_invalid", code="outcome_missing_distribution_count_invalid")
    level_rows = [item for item in table_rows if item.get("row_role") == "exposure_level"]
    if len(level_rows) != len(risks):
        raise DescriptiveReportFactError("outcome_missing_distribution_count_invalid", code="outcome_missing_distribution_count_invalid")
    levels = {}
    for item in level_rows:
        value = item.get("exposure_level_index", "")
        if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.0+)?", value):
            raise DescriptiveReportFactError("outcome_missing_distribution_count_invalid", code="outcome_missing_distribution_count_invalid")
        levels[int(float(value))] = item
    if len(levels) != len(level_rows):
        raise DescriptiveReportFactError("outcome_missing_distribution_count_invalid", code="outcome_missing_distribution_count_invalid")
    sums = {"missing_n": 0, "denominator": 0}
    for index, risk in enumerate(risks):
        level = levels.get(_count(risk.get("level_index")))
        if level is None:
            raise DescriptiveReportFactError("outcome_missing_distribution_count_invalid", code="outcome_missing_distribution_count_invalid")
        for key, table_key in (("missing_n", "outcome_missing_n"),
                               ("denominator", "outcome_observed_n")):
            value = level.get(table_key, "")
            if not re.fullmatch(r"0|[1-9][0-9]*", value) or int(value) != risk.get(key):
                raise DescriptiveReportFactError("outcome_missing_distribution_count_invalid", code="outcome_missing_distribution_count_invalid")
        for key in sums:
            value = _count(risk.get(key))
            field = f"descriptive_estimates.outcome_absolute_risks[{index}].{key}"
            found = [claim for claim in claims if claim.step_id == step.step_id
                     and claim.evidence_id == summary_id and claim.source_field == field]
            if len(found) != 1 or found[0].canonical != value:
                raise DescriptiveReportFactError("outcome_missing_distribution_claim_invalid", code="outcome_missing_distribution_claim_invalid")
            sums[key] += value
    if sums != {"missing_n": missing, "denominator": known}:
        raise DescriptiveReportFactError("outcome_missing_distribution_count_invalid", code="outcome_missing_distribution_count_invalid")
    payload = {"schema_version": "easyicu.local-outcome-missingness/1", "outcome_missing_n": missing,
               "outcome_observed_n": known, "cohort_n": total, "step_id": step.step_id,
               "summary_evidence_id": summary_id, "summary_sha256": source.sha256,
               "table_evidence_id": table.evidence_id, "table_sha256": table.sha256,
               "result_envelope_evidence_id": row["writer_result_envelope_evidence_id"],
               "actual_capsule_sha256": actual_capsule_sha}
    local = evidence.register_json(kind="statistic", description="Local verified full-cohort outcome availability",
        payload=payload, filename="outcome_missing_local.json", evidence_id="outcome_missing_local",
        inputs=[summary_id, table.evidence_id, row["writer_result_envelope_evidence_id"]],
        producer="host", generation_mode="system")
    local_claims = {}
    for suffix, field, value in (("missing", "outcome_missing_n", missing), ("known", "outcome_observed_n", known)):
        evidence.register_numeric_claim(value=str(value), canonical=float(value), evidence_id=local.evidence_id,
            step_id=local.evidence_id, source_field=field, tolerance=0.0)
        matching = [claim for claim in evidence.numeric_claims() if claim.evidence_id == local.evidence_id
                    and claim.step_id == local.evidence_id and claim.source_field == field]
        if len(matching) != 1 or matching[0].canonical != value:
            raise DescriptiveReportFactError("outcome_missing_local_claim_invalid", code="outcome_missing_local_claim_invalid")
        local_claims[f"outcome_missing_{suffix}"] = matching[0]
    zh = str(language).lower().startswith("zh")
    text = (f"\n\n结局未知人数为 {missing}[^outcome_missing_missing]；结局已知人数为 {known}[^outcome_missing_known]，"
            "死亡率的分母为结局已知人数。\n" if zh else
            f"\n\nThe outcome was unknown for {missing}[^outcome_missing_missing] participants; "
            f"{known}[^outcome_missing_known] had a known outcome and formed the mortality denominator.\n")
    for label, claim in local_claims.items():
        text += (f"\n[^{label}]: value={claim.value}; step={claim.step_id}; "
                 f"field={claim.source_field}; evidence={claim.evidence_id}; sha256={local.sha256}\n")
    return text, local_claims


def fill_baseline_cohort_subsection_from_facts(
    manuscript: str,
    facts: Sequence[DescriptiveReportFact],
    *,
    evidence: Any = None,
    context: Any = None,
) -> tuple[str, tuple[dict[str, Any], ...]]:
    """Fill a callout-only or empty Results/Cohort characteristics subsection from verified cohort facts.

    Uses only envelope-verified ``DescriptiveReportFact`` objects for
    ``Cohort characteristics`` or a verified ``grouped_table_one`` /
    ``cohort_summary`` statistic record with a matching registered ``cohort_n``
    numeric claim. Preserves all existing callouts and binding tokens verbatim,
    and fails closed (no-op) when no verified cohort fact exists.
    """

    from .manuscript_surface import _CLAIM_PLACEHOLDER_RE, _strip_audit_markup
    from .manuscript_text_primitives import _has_prose

    results_match = re.search(
        r"(?ms)(^##\s+Results\s*$)(?P<body>.*?)(?=^##\s+|\Z)",
        str(manuscript or ""),
    )
    if results_match is None:
        return manuscript, ()
    results_body = results_match.group("body")
    sub_match = re.search(
        r"(?ms)(^###\s+Cohort characteristics\s*$)(?P<body>.*?)(?=^###\s+|\Z)",
        results_body,
    )
    if sub_match is None:
        return manuscript, ()

    existing = sub_match.group("body")
    substantive = _strip_audit_markup(existing)
    substantive = re.sub(
        r"\bSee\s+(?:Figure|Table)\s+[A-Z]?\d+[a-z]?\s*[.!]?",
        "",
        substantive,
        flags=re.I,
    )
    if _has_prose(substantive) or _CLAIM_PLACEHOLDER_RE.search(existing):
        return manuscript, ()

    candidate_sentences: list[tuple[str, str]] = []
    for fact in facts or ():
        if getattr(fact, "subsection", None) == "Cohort characteristics" and getattr(fact, "evidence_id", ""):
            scaffold = getattr(fact, "scaffold", "")
            if scaffold and not _fact_present(existing, fact):
                candidate_sentences.append((scaffold, str(fact.evidence_id)))

    if not candidate_sentences and evidence is not None and callable(getattr(evidence, "records", None)):
        claims = evidence.numeric_claims() if callable(getattr(evidence, "numeric_claims", None)) else ()
        for record in evidence.records():
            if getattr(record, "kind", None) != "statistic":
                continue
            eid = str(getattr(record, "evidence_id", "") or "")
            if not eid:
                continue
            try:
                payload = _verified_evidence_json(
                    evidence, eid, exact_evidence_id=True, expected_kind="statistic",
                )
            except Exception:
                continue
            if (
                not isinstance(payload, dict)
                or payload.get("status") != "ok"
                or payload.get("analysis_family") not in {"grouped_table_one", "cohort_summary"}
            ):
                continue
            raw_n = payload.get("cohort_n")
            if isinstance(raw_n, bool) or not isinstance(raw_n, int) or raw_n <= 0:
                continue
            has_claim = any(
                getattr(claim, "evidence_id", None) == eid
                and float(getattr(claim, "canonical", -1)) == float(raw_n)
                for claim in claims
            )
            if not has_claim:
                continue
            cohort_label = (
                "The analysis cohort"
                if is_closed_cohort_product_key(str(payload.get("cohort_input_key") or ""))
                else "The study cohort"
            )
            unit = _analysis_unit(context) if context is not None else "ICU stays"
            candidate_sentences.append((f"{cohort_label} included {raw_n:,} {unit} {{evidence:{eid}}}.", eid))
            break

    if not candidate_sentences:
        return manuscript, ()

    inserted_lines = list(dict.fromkeys(sentence for sentence, _eid in candidate_sentences))
    existing_trimmed = existing.strip()
    new_sub_body = (
        "\n" + "\n\n".join((*inserted_lines, existing_trimmed)) + "\n\n"
        if existing_trimmed
        else "\n" + "\n\n".join(inserted_lines) + "\n\n"
    )
    updated_results_body = (
        results_body[: sub_match.start("body")]
        + new_sub_body
        + results_body[sub_match.end("body") :]
    )
    updated = (
        manuscript[: results_match.start("body")]
        + updated_results_body
        + manuscript[results_match.end("body") :]
    )
    receipt = {
        "code": "MANUSCRIPT_COHORT_CHARACTERISTICS_HOST_FILLED",
        "section": "Results",
        "subsection": "Cohort characteristics",
        "evidence_ids": list(dict.fromkeys(eid for _s, eid in candidate_sentences)),
    }
    return updated, (receipt,)
