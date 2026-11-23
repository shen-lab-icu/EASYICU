"""Host-owned cohort attrition, baseline distribution, and Methods-to-Results coverage facts.

Every numeric value emitted here is read directly from a SHA-256-verified
registered evidence artifact (step summary, verified CSV table, or frozen
``research_context``) and carries its exact owning ``{evidence:<id>}`` token.
No number is free-typed or inferred.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Collection, Mapping, Sequence

from ..authority.evidence_store import (
    EvidenceStore,
    NumericClaim,
    evidence_artifact_basename_stem,
)
from ..authority.numeric_claim_identity import (
    NumericEffectScale,
    NumericEstimand,
)
from ..authority.manuscript_claim_policy import _looks_qualitative_scientific_assertion, fact_sentence_visible
from ..authority.manuscript_method_facts import read_registered_landmark_cohort_flow
from ..authority.landmark_manuscript_methods import read_landmark_spline_receipt
from ..contracts.landmark_spline_validation import landmark_observation_label
from ..research_context.outbound import SUPPRESSED_COUNT, project_outbound_counts
from ..authority.runtime_artifacts import (
    current_successful_step_records,
    verified_run_evidence_path,
)
from ..contracts.manuscript_sentence_context import (
    coalesced_sentence_deletions,
    manuscript_regions,
    prose_label_end,
    prose_sentences,
    sentence_deletion_bounds,
)
from ..contracts.registered_event_labels import display_level_code
from ..research_context.export_selection import export_selection_counts
from ..authority.reader_numeric_display import round_reader_numeric_display
from .manuscript_labels import RegisteredLabelSpans, host_fact_display_labels
from .manuscript_surface import _strip_audit_markup, in_sentence_label, render_reader_manuscript
from .report_fact import DescriptiveReportFact
from .registered_plan_sources import _registered_context

METHODS_PROMISED_DIAGNOSTIC_UNREGISTERED_CODE = (
    "MANUSCRIPT_METHODS_PROMISED_DIAGNOSTIC_UNREGISTERED"
)

_UNSAFE_LABEL_RE = re.compile(r"[#|\n\r`*_{}\[\]<>]")
_MAX_BASELINE_VARIABLES = 6


def _parse_report_numeric_text(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "na", "n/a"}:
        return None
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _nonneg_int(value: Any) -> int | None:
    number = _parse_report_numeric_text(value)
    if number is None or number < 0 or not float(number).is_integer():
        return None
    return int(number)


def _format_reader_number(value: float, *, max_decimals: int = 3) -> str:
    if float(value).is_integer() and abs(value) >= 1.0:
        return f"{int(round(value)):,}" if abs(value) >= 10000 else str(int(round(value)))
    rounded, _ = round_reader_numeric_display(f"{value:.12f}")
    # Preserve compact precision for very small p-values (e.g. 0.0007).
    if 0 < abs(value) < 0.001:
        text = f"{value:.4f}".rstrip("0").rstrip(".")
        return text if text and text != "0" else f"{value:.6g}"
    if "." in rounded:
        whole, frac = rounded.split(".", 1)
        if len(frac) > max_decimals:
            rounded = f"{value:.{max_decimals}f}".rstrip("0").rstrip(".")
    return rounded


def _format_p_value(value: float) -> str:
    if value <= 0:
        return "0"
    if value < 0.001:
        formatted = f"{value:.4f}".rstrip("0").rstrip(".")
        return formatted if formatted and formatted != "0" else f"{value:.2e}"
    return f"{value:.3f}".rstrip("0").rstrip(".") or "0"


def _fact_label(
    key: str, labels: Mapping[str, str], label_spans: RegisteredLabelSpans | None = None,
) -> str | None:
    label = labels.get(key)
    if label and not _UNSAFE_LABEL_RE.search(label):
        label = in_sentence_label(label)
        return label_spans.mark(label) if label_spans is not None else label
    return None


def _analysis_unit(context: Any) -> str:
    cohort = getattr(context, "cohort", None)
    id_columns = [str(col).lower() for col in (getattr(cohort, "id_columns", None) or ())]
    if any("stay" in col for col in id_columns):
        return "ICU stays"
    if any("patient" in col or "subject" in col for col in id_columns):
        return "patients"
    if any("hadm" in col or "admission" in col for col in id_columns):
        return "admissions"
    return "records"


def _verified_json(evidence: EvidenceStore, evidence_id: str) -> dict[str, Any] | None:
    record = evidence.get(evidence_id)
    if record is None or evidence.root is None:
        return None
    path = verified_run_evidence_path(evidence.root, record)
    if path is None:
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _verified_csv_rows(
    evidence: EvidenceStore, record: Any
) -> tuple[list[dict[str, str]], list[str]] | None:
    if record is None or evidence.root is None:
        return None
    path = verified_run_evidence_path(evidence.root, record)
    if path is None or path.suffix.lower() != ".csv":
        return None
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                return None
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error):
        return None
    if not rows:
        return None
    return rows, list(reader.fieldnames)


def _find_step_table_record(
    evidence: EvidenceStore,
    *,
    step_id: str,
    stem: str | None = None,
    output_filename: str | None = None,
) -> Any | None:
    wanted_stem = Path(output_filename).stem if output_filename else stem
    if not wanted_stem:
        return None
    matches = [
        rec
        for rec in evidence.records()
        if rec.kind == "table"
        and rec.produced_by_step == step_id
        and evidence_artifact_basename_stem(Path(rec.relative_path), rec.evidence_id)
        == wanted_stem
    ]
    return matches[-1] if matches else None


_BASELINE_TABLE_CALLOUT = re.compile(r"Baseline distributions are presented in Table 1", re.I)
_BASELINE_TABLE_SUMMARY = re.compile(
    r"Baseline characteristics were summarized by [\w -]+(?: for [\w ,()-]+)?", re.I,
)
_UNRECORDED_COHORT_SELECTION = re.compile(
    r"The source export had no recorded selection criteria(?:, and the analysis plan did not filter input rows)?"
    r"|No exclusion steps were recorded between the source export and the analysis cohort", re.I,
)


def registered_cohort_result_replacement(raw, *, evidence, records):
    """Route display references and source-selection prose to verified owners."""
    from ..research_context.export_selection import export_applied_selection

    match = re.fullmatch(r"(?P<prose>.+?) \{evidence:(?P<ref>[\w.-]+)\}\.", raw.strip())
    if not match:
        return None
    prose, ref = match.group("prose", "ref")
    table_callout = _BASELINE_TABLE_CALLOUT.fullmatch(prose)
    # Versioned labels are permitted. A reported number or additional clause
    # belongs to STRICT scientific admission, even when its citation resolves.
    summary_prose = re.sub(r"\b[^\W\d_]+-\d+\b", "label", prose)
    table_summary = (
        _BASELINE_TABLE_SUMMARY.fullmatch(summary_prose) and not re.search(r"\d", summary_prose)
        and not _looks_qualitative_scientific_assertion(prose)
    )
    selection = _UNRECORDED_COHORT_SELECTION.fullmatch(prose)
    if not (table_callout or table_summary or selection):
        return None
    record = evidence.get(ref)
    if record is None or ref not in evidence.current_resolvable_names(records):
        return None
    if selection:
        context_record, context = _registered_context(evidence, evidence.current_verified_records(records))
        if record == context_record and context is not None and not export_applied_selection(context).recorded:
            return f"The source export's selection criteria were not documented {{evidence:{ref}}}.", "cohort"
        return None
    if table_callout and record.kind == "table" and evidence_artifact_basename_stem(
        Path(record.relative_path), record.evidence_id,
    ) == "table_one":
        return f"See Table 1 {{evidence:{ref}}}.", None
    if (table_summary or table_callout) and record.kind == "statistic" and record.produced_by_step:
        summary = _verified_json(evidence, record.evidence_id) or {}
        outputs = summary.get("output_files")
        filename = outputs.get("table:table_one") if isinstance(outputs, Mapping) else None
        if summary.get("analysis_family") == "grouped_table_one" and summary.get("status") == "ok" and isinstance(filename, str):
            table = _find_step_table_record(evidence, step_id=record.produced_by_step, output_filename=filename)
            if table is not None and table.evidence_id in evidence.current_resolvable_names(records):
                return f"See Table 1 {{evidence:{ref}}} {{evidence:{table.evidence_id}}}.", None
    return None


# ---------------------------------------------------------------------------
# 1. Stepwise cohort attrition facts + verified table numeric claims
# ---------------------------------------------------------------------------

_STAGE_KEYS = ("stage_label", "label", "criterion", "stage", "step", "rule")
_EXCLUDED_KEYS = (
    "n_excluded",
    "excluded_from_previous",
    "excluded_since_prior_stage",
    "excluded",
)
_REMAINING_KEYS = ("n_remaining", "remaining", "n_after", "count", "n")
_LANDMARK_STAGE_LABELS = {
    "nonnegative_event_time": "the nonnegative event time requirement",
    "alive_at_landmark": "the requirement to survive past the landmark",
    "observed_at_landmark": "the requirement for observation through the landmark",
}
_UNFILTERED_ANALYSIS_RE = re.compile(
    r"\b(?:all|every)\s+(?:(?:input|export(?:ed)?|source|cohort)\s+)?"
    r"(?:rows?|stays?|records?)\b"
    r"|\b(?:rows?|stays?|records?|cohort)\b.{0,55}\b(?:was|were)\s+not\s+filtered\b"
    r"|\bno\s+(?:rows?|stays?|records?)\s+(?:were\s+)?excluded\b",
    re.I,
)


def remove_unfiltered_landmark_population_prose(manuscript: str) -> str:
    """Remove all-input analysis assertions where the signed flow owns eligibility."""

    deletions = []
    for region in manuscript_regions(manuscript):
        if region.kind != "prose":
            continue
        block = manuscript[region.start:region.end]
        body_start = prose_label_end(block)
        for sentence in prose_sentences(block[body_start:]):
            start = region.start + body_start + sentence.start
            end = region.start + body_start + sentence.end
            text = manuscript[start:end]
            if _UNFILTERED_ANALYSIS_RE.search(text) and re.search(
                r"\b(?:analy[sz](?:e[ds]?|is)|filtered|exclud(?:e[ds]?|ing)|included)\b", text, re.I
            ):
                deletions.append((start, end))
    for start, end, _ in reversed(tuple(coalesced_sentence_deletions(manuscript, deletions))):
        start, end = sentence_deletion_bounds(manuscript, start, end)
        if start > 0 and manuscript[start - 1] in " \t":
            end += len(manuscript[end:]) - len(manuscript[end:].lstrip(" \t"))
        manuscript = manuscript[:start] + manuscript[end:]
    return manuscript
_SELECTION_CRITERION_LABELS = {
    "age": "the age selection rule",
    "los": "the length of stay selection rule",
    "first_icu_stay": "the first ICU stay selection rule",
    "first_icu_stay_restriction": "the first ICU stay selection rule",
    "demographics": "the demographic selection rule",
    "icd": "the diagnosis code selection rule",
    "concept_population": "the clinical concept selection rule",
    "cap": "the cohort size cap",
}


def _extract_flow_entries(
    rows: Sequence[Mapping[str, Any]],
) -> list[tuple[int, str, str, int, str, int]]:
    """Return ``(row_idx, stage, excl_key, n_excluded, rem_key, n_remaining)``."""

    entries: list[tuple[int, str, str, int, str, int]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            continue
        stage = ""
        for key in _STAGE_KEYS:
            raw = str(row.get(key) or "").strip()
            if raw:
                stage = raw
                break
        excl_key, n_excluded = "", None
        for key in _EXCLUDED_KEYS:
            parsed = _nonneg_int(row.get(key))
            if parsed is not None:
                excl_key, n_excluded = key, parsed
                break
        rem_key, n_remaining = "", None
        for key in _REMAINING_KEYS:
            parsed = _nonneg_int(row.get(key))
            if parsed is not None:
                rem_key, n_remaining = key, parsed
                break
        if stage and n_excluded is not None and n_remaining is not None:
            entries.append((idx, stage, excl_key, n_excluded, rem_key, n_remaining))
    return entries


def _iter_verified_cohort_flow_tables(
    records: Sequence[Mapping[str, Any]], evidence: EvidenceStore
):
    current = current_successful_step_records(records or ())
    seen_records: set[str] = set()
    for row in current:
        step_id = str(row.get("step_id") or "")
        summary = row.get("step_summary") or {}
        if not step_id or not isinstance(summary, Mapping):
            continue
        if summary.get("deterministic_standard_analysis") == "signed_landmark_analysis_cohort":
            source_id = str(row.get("step_summary_evidence_id") or "")
            summary_record = evidence.get(source_id)
            registered = _verified_json(evidence, source_id)
            if (
                summary_record is None or summary_record.produced_by_step != step_id
                or registered is None
            ):
                raise ValueError("landmark eligibility summary is unavailable")
            flow = read_registered_landmark_cohort_flow(
                evidence.root, evidence.current_verified_records(records), summary_record, registered,
            )
            if flow is None:
                raise ValueError("registered landmark eligibility summary has the wrong owner")
            entries = [
                (index, entry["predicate_kind"], "n_excluded", int(entry["n_excluded"]),
                 "n_remaining", int(entry["n_remaining"]))
                for index, entry in enumerate(flow.rows)
            ]
            yield step_id, flow.table, entries, True
            continue
        outputs = summary.get("output_files")
        filename = outputs.get("table:cohort_flow") if isinstance(outputs, Mapping) else None
        table_rec = _find_step_table_record(
            evidence,
            step_id=step_id,
            stem="cohort_flow",
            output_filename=str(filename) if isinstance(filename, str) else None,
        )
        if table_rec is None or table_rec.evidence_id in seen_records:
            continue
        parsed = _verified_csv_rows(evidence, table_rec)
        if parsed is None:
            continue
        csv_rows, _fieldnames = parsed
        entries = _extract_flow_entries(csv_rows)
        if not any(n_excl > 0 for _, _, _, n_excl, _, _ in entries):
            continue
        seen_records.add(table_rec.evidence_id)
        yield step_id, table_rec, entries, False


def cohort_flow_table_numeric_claims(
    evidence: EvidenceStore, records: Sequence[Mapping[str, Any]] | None
) -> list[NumericClaim]:
    """Verified numeric claims for registered ``table:cohort_flow`` CSV rows."""

    claims: list[NumericClaim] = []
    for step_id, table_rec, entries, _signed in _iter_verified_cohort_flow_tables(
        records or (), evidence
    ):
        for idx, _stage, excl_key, n_excluded, rem_key, n_remaining in entries:
            claims.append(
                NumericClaim(
                    value=str(n_excluded),
                    canonical=float(n_excluded),
                    evidence_id=table_rec.evidence_id,
                    step_id=step_id,
                    source_field=f"cohort_flow.rows[{idx}].{excl_key}",
                )
            )
            claims.append(
                NumericClaim(
                    value=str(n_remaining),
                    canonical=float(n_remaining),
                    evidence_id=table_rec.evidence_id,
                    step_id=step_id,
                    source_field=f"cohort_flow.rows[{idx}].{rem_key}",
                )
            )
    return claims


def compile_cohort_attrition_report_facts(
    projected: Sequence[Mapping[str, Any]],
    evidence: EvidenceStore,
    reader_display_labels: Mapping[str, str] | None = None,
    *,
    context: Any = None,
    manuscript_language: str = "en",
    label_spans: RegisteredLabelSpans | None = None,
) -> tuple[DescriptiveReportFact, ...]:
    """Compile evidence-bound stepwise cohort attrition facts for Results."""

    unit = _analysis_unit(context) if context is not None else "ICU stays"
    labels = host_fact_display_labels(context, reader_display_labels, language=manuscript_language)
    facts: list[DescriptiveReportFact] = []
    covered_steps: set[str] = set()

    # Source 1: Verified table:cohort_flow CSVs.
    for step_id, table_rec, entries, signed in _iter_verified_cohort_flow_tables(
        projected, evidence
    ):
        covered_steps.add(step_id)
        if signed:
            start, *_, last = entries
            facts.append(DescriptiveReportFact(
                subsection="Cohort characteristics",
                text=f"Of {start[-1]:,} source {unit}, {last[-1]:,} were eligible at the landmark",
                evidence_id=table_rec.evidence_id,
                source_sha256=table_rec.sha256,
                source_fields=tuple(
                    f"cohort_flow.rows[{entry[0]}].n_remaining" for entry in (start, last)
                ),
                step_id=step_id,
                product_id="table:cohort_flow",
            ))
        for idx, stage, excl_key, n_excluded, rem_key, n_remaining in entries:
            if n_excluded <= 0:
                continue
            label = _LANDMARK_STAGE_LABELS.get(stage) if signed else None
            label = label or _fact_label(stage, labels, label_spans) or "a cohort selection step"
            facts.append(
                DescriptiveReportFact(
                    subsection="Cohort characteristics",
                    text=(
                        f"Applying {label} excluded {n_excluded:,} {unit}, "
                        f"leaving {n_remaining:,} {unit}"
                    ),
                    evidence_id=table_rec.evidence_id,
                    source_sha256=table_rec.sha256,
                    source_fields=(
                        f"cohort_flow.rows[{idx}].{excl_key}",
                        f"cohort_flow.rows[{idx}].{rem_key}",
                    ),
                    step_id=step_id,
                    product_id="table:cohort_flow",
                    required_result_sections=("Results",),
                )
            )

    # Source 2: Verified step_summary population_flow / cohort_flow lists.
    for row in projected:
        if row.get("status") != "ok":
            continue
        step_id = str(row.get("step_id") or "")
        if not step_id or step_id in covered_steps:
            continue
        summary_id = str(row.get("step_summary_evidence_id") or "")
        summary_rec = evidence.get(summary_id) if summary_id else None
        source = _verified_json(evidence, summary_id) if summary_id else None
        if summary_rec is None or source is None:
            continue
        if (summary_rec.produced_by_step == step_id and summary_rec.generation_mode == "deterministic_standard"
                and (spline := read_landmark_spline_receipt(source))):
            facts.extend(_landmark_spline_population_facts(spline, summary_rec, unit))
        receipt = source.get("scientific_runtime_receipt")
        flow_rows = None
        prefix = "population_flow"
        if isinstance(receipt, Mapping) and isinstance(receipt.get("population_flow"), list):
            flow_rows = receipt["population_flow"]
            prefix = "scientific_runtime_receipt.population_flow"
        elif isinstance(source.get("population_flow"), list):
            flow_rows = source["population_flow"]
            prefix = "population_flow"
        elif isinstance(source.get("cohort_flow"), list):
            flow_rows = source["cohort_flow"]
            prefix = "cohort_flow"
        if not flow_rows:
            continue
        entries = _extract_flow_entries(flow_rows)
        for idx, stage, excl_key, n_excluded, rem_key, n_remaining in entries:
            if n_excluded <= 0:
                continue
            label = _fact_label(stage, labels, label_spans) or "a cohort selection step"
            facts.append(
                DescriptiveReportFact(
                    subsection="Cohort characteristics",
                    text=(
                        f"Applying {label} excluded {n_excluded:,} {unit}, "
                        f"leaving {n_remaining:,} {unit}"
                    ),
                    evidence_id=summary_rec.evidence_id,
                    source_sha256=summary_rec.sha256,
                    source_fields=(
                        f"{prefix}[{idx}].{excl_key}",
                        f"{prefix}[{idx}].{rem_key}",
                    ),
                    step_id=step_id,
                    product_id="population_flow",
                    required_result_sections=("Results",),
                )
            )

    # Source 3: Frozen export_selection_counts on research_context (only when
    # every printed number is registered as a NumericClaim on research_context).
    if context is not None:
        ctx_rec = evidence.get("research_context")
        reading = export_selection_counts(context)
        if ctx_rec is not None and reading.counts is not None and reading.counts.steps:
            ctx_claim_values = {
                round(float(claim.canonical), 9)
                for claim in evidence.numeric_claims()
                if claim.evidence_id == ctx_rec.evidence_id
            }
            for idx, step in enumerate(reading.counts.steps, start=1):
                if step.n_excluded <= 0:
                    continue
                if (
                    round(float(step.n_excluded), 9) not in ctx_claim_values
                    or round(float(step.n_remaining), 9) not in ctx_claim_values
                ):
                    continue
                label = _SELECTION_CRITERION_LABELS.get(step.criterion)
                label = label or _fact_label(step.criterion, labels, label_spans) or "a cohort selection step"
                facts.append(
                    DescriptiveReportFact(
                        subsection="Cohort characteristics",
                        text=(
                            f"Applying {label} excluded {step.n_excluded:,} ICU stays, "
                            f"leaving {step.n_remaining:,} ICU stays"
                        ),
                        evidence_id=ctx_rec.evidence_id,
                        source_sha256=ctx_rec.sha256,
                        source_fields=(
                            f"source_selection.{idx}_{step.criterion}.n_excluded",
                            f"source_selection.{idx}_{step.criterion}.n_remaining",
                        ),
                        step_id="research_context",
                        product_id="source_selection",
                        required_result_sections=("Results",),
                    )
                )

    return (*facts, *_compile_landmark_model_denominators(projected, evidence, unit))


def _landmark_spline_population_facts(receipt, record, unit):
    prefix = "scientific_runtime_receipt"

    def fact(text, *fields, sections=("Abstract", "Results")):
        return DescriptiveReportFact(
            subsection="Cohort characteristics", text=text, evidence_id=record.evidence_id,
            source_sha256=record.sha256, source_fields=tuple(f"{prefix}.{field}" for field in fields),
            step_id=record.produced_by_step, required_result_sections=sections, product_id="landmark_population",
        )

    yield fact(f"The primary model analyzed {receipt.complete_case_n:,} {unit}", "complete_case_n")
    exclusions, predicate = receipt.eligibility_exclusions, receipt.eligibility_predicate
    if exclusions is None or predicate is None:
        return
    observation = landmark_observation_label(predicate.observation_clock)
    fields = ["eligibility_exclusions.source_n"]
    clauses = []
    for key, description in (
        ("early_deaths_n", "deaths at or before the landmark"),
        ("short_observation_n", f"{observation} shorter than the landmark"),
        ("overlap_n", "stays that met both exclusion criteria"),
    ):
        count = project_outbound_counts(getattr(exclusions, key), key="n")
        if count == SUPPRESSED_COUNT:
            count_text = "count suppressed among"
        else:
            fields.append(f"eligibility_exclusions.{key}")
            count_text = f"n = {count:,} of"
        clauses.append(f"{description} ({count_text} {exclusions.source_n:,} {unit})")
    yield fact("The eligibility ledger recorded " + ", ".join(clauses[:-1]) + ", and " + clauses[-1],
               *fields, sections=("Results",))


def _compile_landmark_model_denominators(projected, evidence: EvidenceStore, unit: str):
    current = current_successful_step_records(projected)
    primary_models = {}
    facts = []
    for row in current:
        summary = row.get("step_summary") or {}
        receipt = summary.get("landmark_runtime_receipt") or {}
        if (
            receipt.get("schema_version") != "easyicu.landmark_categorical_association_runtime_receipt/1"
            or summary.get("analysis_role") != "primary"
        ):
            continue
        source_id = str(row.get("step_summary_evidence_id") or "")
        record = evidence.get(source_id)
        source = _verified_json(evidence, source_id)
        if record is None or record.produced_by_step != row["step_id"] or source is None:
            raise ValueError("registered primary landmark model summary is unavailable")
        recorded = source.get("landmark_runtime_receipt") or {}
        n = source.get("n_total")
        eligible = recorded.get("n_eligible")
        if (
            recorded.get("schema_version") != receipt["schema_version"]
            or source.get("status") != "ok"
            or source.get("analysis_role") != "primary"
            or type(n) is not int or type(eligible) is not int
            or not 0 < n <= eligible or recorded.get("n_analyzed") != n
        ):
            raise ValueError("registered primary landmark model denominator is inconsistent")
        facts.append(DescriptiveReportFact(
            subsection="Cohort characteristics",
            text=f"The primary categorical-contrast model analyzed {n:,} {unit}",
            evidence_id=source_id, source_sha256=record.sha256, source_fields=("n_total",),
            step_id=row["step_id"], required_result_sections=("Results",),
        ))
        for model in source.get("model_contracts", []):
            if model.get("analysis_role") == "primary" and model.get("model_id"):
                primary_models[model["model_id"]] = eligible
    for row in current:
        summary = row.get("step_summary") or {}
        if summary.get("analysis_family") != "robustness_sensitivity" or not primary_models:
            continue
        source_id = str(row.get("step_summary_evidence_id") or "")
        record = evidence.get(source_id)
        source = _verified_json(evidence, source_id)
        if record is None or record.produced_by_step != row["step_id"] or source is None:
            continue
        if source.get("status") != "ok" or source.get("analysis_family") != "robustness_sensitivity":
            continue
        eligible = primary_models.get(source.get("primary_model_id"))
        n = source.get("complete_case_n")
        if eligible is None or n is None:
            continue
        if type(n) is not int or not 0 < n <= eligible:
            raise ValueError("registered covariate-complete-case sensitivity denominator is inconsistent")
        facts.append(DescriptiveReportFact(
            subsection="Cohort characteristics",
            text=f"The covariate-complete-case sensitivity analysis used {n:,} {unit}",
            evidence_id=source_id, source_sha256=record.sha256, source_fields=("complete_case_n",),
            step_id=row["step_id"], required_result_sections=("Results",),
        ))
    return facts


# ---------------------------------------------------------------------------
# 2. Main baseline distribution summary facts from verified Table 1
# ---------------------------------------------------------------------------


def _iter_verified_table_one_overall_rows(
    records: Sequence[Mapping[str, Any]], evidence: EvidenceStore
):
    current = current_successful_step_records(records or ())
    seen: set[str] = set()
    for row in current:
        step_id = str(row.get("step_id") or "")
        summary = row.get("step_summary") or {}
        if not step_id or not isinstance(summary, Mapping):
            continue
        outputs = summary.get("output_files")
        filename = outputs.get("table:table_one") if isinstance(outputs, Mapping) else None
        if summary.get("analysis_family") != "grouped_table_one" and not filename:
            continue
        table_rec = _find_step_table_record(
            evidence,
            step_id=step_id,
            stem="table_one",
            output_filename=str(filename) if isinstance(filename, str) else None,
        )
        if table_rec is None or table_rec.evidence_id in seen:
            continue
        parsed = _verified_csv_rows(evidence, table_rec)
        if parsed is None:
            continue
        csv_rows, fieldnames = parsed
        if not {"variable", "group"}.issubset(set(fieldnames)):
            continue
        overall_rows = [
            (idx, csv_row)
            for idx, csv_row in enumerate(csv_rows)
            if str(csv_row.get("row_role") or "").strip().lower() == "overall"
            or str(csv_row.get("group") or "").strip() == "Overall"
        ]
        if not overall_rows:
            continue
        seen.add(table_rec.evidence_id)
        yield step_id, table_rec, overall_rows


def table_one_baseline_numeric_claims(
    evidence: EvidenceStore, records: Sequence[Mapping[str, Any]] | None
) -> list[NumericClaim]:
    """Verified numeric claims for ``Overall`` summary cells of ``table:table_one``."""

    claims: list[NumericClaim] = []
    numeric_cols = ("median", "q25", "q75", "mean", "sd", "count", "percentage")
    for step_id, table_rec, overall_rows in _iter_verified_table_one_overall_rows(
        records or (), evidence
    ):
        for idx, csv_row in overall_rows:
            for col in numeric_cols:
                value = _parse_report_numeric_text(csv_row.get(col))
                if value is None:
                    continue
                claims.append(
                    NumericClaim(
                        value=str(csv_row[col]).strip(),
                        canonical=value,
                        evidence_id=table_rec.evidence_id,
                        step_id=step_id,
                        source_field=f"table_one.rows[{idx}].{col}",
                    )
                )
    return claims


def _variable_units(context: Any) -> dict[str, str]:
    units: dict[str, str] = {}
    for var in getattr(context, "variables", None) or ():
        name = str(getattr(var, "name", "") or "").strip()
        unit = str(getattr(var, "unit", "") or "").strip()
        if name and unit and not _UNSAFE_LABEL_RE.search(unit):
            units[name] = unit
    return units


def compile_baseline_distribution_report_facts(
    projected: Sequence[Mapping[str, Any]],
    evidence: EvidenceStore,
    reader_display_labels: Mapping[str, str] | None = None,
    *,
    context: Any = None,
    manuscript_language: str = "en",
    label_spans: RegisteredLabelSpans | None = None,
) -> tuple[DescriptiveReportFact, ...]:
    """Compile evidence-bound main baseline distribution summary facts from Table 1."""

    units = _variable_units(context)
    labels = host_fact_display_labels(context, reader_display_labels, language=manuscript_language)
    facts: list[DescriptiveReportFact] = []
    for step_id, table_rec, overall_rows in _iter_verified_table_one_overall_rows(
        projected, evidence
    ):
        by_var: dict[str, list[tuple[int, dict[str, str]]]] = {}
        var_order: dict[str, tuple[int, int]] = {}
        for seq_idx, (row_idx, csv_row) in enumerate(overall_rows):
            var_name = str(csv_row.get("variable") or "").strip()
            if not var_name:
                continue
            by_var.setdefault(var_name, []).append((row_idx, csv_row))
            if var_name not in var_order:
                ord_val = _nonneg_int(csv_row.get("variable_order"))
                var_order[var_name] = (ord_val if ord_val is not None else 10**6, seq_idx)

        ordered_vars = sorted(by_var, key=var_order.__getitem__)[:_MAX_BASELINE_VARIABLES]
        clauses: list[str] = []
        source_fields: list[str] = []
        for var_name in ordered_vars:
            label = _fact_label(var_name, labels, label_spans)
            if not label:
                continue
            entries = by_var[var_name]
            unit = units.get(var_name, "")
            unit_suffix = f" {unit}" if unit else ""
            # Check continuous summary first (single row per variable).
            row_idx, first = entries[0]
            med = _parse_report_numeric_text(first.get("median"))
            q25 = _parse_report_numeric_text(first.get("q25"))
            q75 = _parse_report_numeric_text(first.get("q75"))
            mean = _parse_report_numeric_text(first.get("mean"))
            sd = _parse_report_numeric_text(first.get("sd"))
            if med is not None and q25 is not None and q75 is not None:
                clauses.append(
                    f"median {label} was {_format_reader_number(med)}{unit_suffix} "
                    f"(IQR {_format_reader_number(q25)}–{_format_reader_number(q75)})"
                )
                source_fields.extend(
                    (
                        f"table_one.rows[{row_idx}].median",
                        f"table_one.rows[{row_idx}].q25",
                        f"table_one.rows[{row_idx}].q75",
                    )
                )
                continue
            if mean is not None and sd is not None:
                clauses.append(
                    f"mean {label} was {_format_reader_number(mean)}{unit_suffix} "
                    f"(SD {_format_reader_number(sd)})"
                )
                source_fields.extend(
                    (
                        f"table_one.rows[{row_idx}].mean",
                        f"table_one.rows[{row_idx}].sd",
                    )
                )
                continue
            # Categorical variable: pick the predominant category with count & percentage.
            cat_candidates: list[tuple[int, int, str, float]] = []
            for c_idx, c_row in entries:
                cat = str(c_row.get("category") or "").strip()
                cnt = _nonneg_int(c_row.get("count"))
                pct = _parse_report_numeric_text(c_row.get("percentage"))
                if cat and cnt is not None and pct is not None:
                    cat_candidates.append((cnt, c_idx, cat, pct))
            if cat_candidates:
                cat_candidates.sort(key=lambda item: (-item[0], item[1]))
                cnt, c_idx, cat, pct = cat_candidates[0]
                cat_label = _fact_label(f"{var_name}={cat}", labels, label_spans) or _fact_label(
                    f"{var_name}={display_level_code(cat)}", labels, label_spans,
                )
                if not cat_label:
                    continue
                clauses.append(
                    f"{cat_label} accounted for {cnt:,} ({_format_reader_number(pct, max_decimals=2)}%) for {label}"
                )
                source_fields.extend(
                    (
                        f"table_one.rows[{c_idx}].count",
                        f"table_one.rows[{c_idx}].percentage",
                    )
                )

        if not clauses:
            continue
        if len(clauses) == 1:
            joined = clauses[0]
        elif len(clauses) == 2:
            joined = f"{clauses[0]} and {clauses[1]}"
        else:
            joined = ", ".join(clauses[:-1]) + f", and {clauses[-1]}"
        facts.append(
            DescriptiveReportFact(
                subsection="Cohort characteristics",
                text=f"Baseline distributions (Table 1) showed that {joined}",
                evidence_id=table_rec.evidence_id,
                source_sha256=table_rec.sha256,
                source_fields=tuple(source_fields),
                step_id=step_id,
                product_id="table:table_one",
                required_result_sections=("Results",),
            )
        )
    return tuple(facts)


# ---------------------------------------------------------------------------
# 3. Methods-to-Results coverage & registered diagnostic/sensitivity facts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PromisedMethodItem:
    """One diagnostic or sensitivity analysis explicitly named in Methods."""

    kind: str
    label: str
    preferred_subsection: str
    excerpt: str


@dataclass(frozen=True)
class _DiagnosticRule:
    kind: str
    label: str
    preferred_subsection: str
    methods_patterns: tuple[re.Pattern[str], ...]
    results_patterns: tuple[re.Pattern[str], ...]


_NEGATION_RE = re.compile(
    r"\b(?:not\s+(?:performed|conducted|evaluated|assessed|estimated|computed|run|undertaken)|"
    r"was\s+omitted|were\s+omitted|no\s+[\w\s-]{0,30}(?:test|sensitivity|analysis)\s+was\s+"
    r"(?:performed|conducted)|without\s+(?:performing|conducting|running))\b",
    re.I,
)
_DISCLOSURE_OF_ABSENCE_RE = re.compile(
    r"\b(?:not\s+(?:performed|conducted|available|estimated|computed|reported|executed)|"
    r"unavailable|unexecuted|could\s+not\s+be\s+estimated|omitted|zero\s+sensitivity)\b",
    re.I,
)

_DIAGNOSTIC_RULES: tuple[_DiagnosticRule, ...] = (
    _DiagnosticRule(
        kind="nonlinearity_wald",
        label="nonlinearity test of the spline terms",
        preferred_subsection="Primary association",
        methods_patterns=(
            re.compile(r"\bwald\s+test\s+(?:of|for)\s+(?:the\s+)?(?:non-?linear(?:ity)?|spline)", re.I),
            re.compile(r"\bnon-?linearity\s+(?:wald|likelihood[- ]ratio|lrt)?\s*test\b", re.I),
            re.compile(r"\btest(?:ed|ing)?\s+(?:of|for)\s+non-?linearity\b", re.I),
            re.compile(r"\bspline\s+terms?\b.{0,50}\bwald\s+test\b", re.I),
            re.compile(
                r"\bspline\b.{0,100}\blinear\b.{0,75}\b(?:wald|likelihood[- ]ratio)\s+test\b",
                re.I,
            ),
        ),
        results_patterns=(
            re.compile(r"\bnon-?linearity\b", re.I),
            re.compile(r"\bwald\s+(?:test|statistic|chi)", re.I),
            re.compile(r"\blikelihood[- ]ratio\s+(?:test|statistic)", re.I),
            re.compile(r"\bspline\s+vs\.?\s+linear\b", re.I),
        ),
    ),
    _DiagnosticRule(
        kind="aic_bic_comparison",
        label="AIC/BIC model comparison",
        preferred_subsection="Primary association",
        methods_patterns=(
            re.compile(r"\bAIC\s*/\s*BIC\b|\bBIC\s*/\s*AIC\b", re.I),
            re.compile(r"\bAIC\b.{0,40}\bBIC\b|\bBIC\b.{0,40}\bAIC\b"),
            re.compile(r"\bAkaike\s+information\s+criteri(?:on|a)\b", re.I),
            re.compile(r"\bBayesian\s+information\s+criteri(?:on|a)\b", re.I),
        ),
        results_patterns=(
            re.compile(r"\bAIC\b"),
            re.compile(r"\bBIC\b"),
            re.compile(r"\binformation\s+criteri(?:on|a)\b", re.I),
        ),
    ),
    _DiagnosticRule(
        kind="early_death_sensitivity",
        label="early-death sensitivity analysis",
        preferred_subsection="Sensitivity and subgroup analyses",
        methods_patterns=(
            re.compile(r"\bearly[- ]death\s+sensitivity\b", re.I),
            re.compile(r"\bearly[- ]mortality\s+sensitivity\b", re.I),
            re.compile(r"\bvariable[- ]opportunity\s+sensitivity\b", re.I),
            re.compile(r"\bsensitivity\s+analys(?:is|es)\b.{0,60}\bearly\s+(?:deaths?|mortality|events?)\b", re.I),
            re.compile(r"\bearly\s+(?:deaths?|mortality|events?)\b.{0,60}\bsensitivity\s+analys(?:is|es)\b", re.I),
        ),
        results_patterns=(
            re.compile(r"\bearly[- ](?:death|mortality|event)", re.I),
            re.compile(r"\bvariable[- ]opportunity\b", re.I),
        ),
    ),
    _DiagnosticRule(
        kind="proportional_hazards_diagnostic",
        label="proportional-hazards diagnostic test",
        preferred_subsection="Primary association",
        methods_patterns=(
            re.compile(r"\bproportional[- ]hazards?\s+(?:assumption\s+)?(?:test|diagnostic|check)\b", re.I),
            re.compile(r"\bSchoenfeld\s+residuals?\b", re.I),
        ),
        results_patterns=(
            re.compile(r"\bproportional[- ]hazards?\b", re.I),
            re.compile(r"\bSchoenfeld\b", re.I),
        ),
    ),
    _DiagnosticRule(
        kind="calibration_diagnostic",
        label="calibration diagnostic",
        preferred_subsection="Primary association",
        methods_patterns=(
            re.compile(r"\bHosmer[- ]Lemeshow\b", re.I),
            re.compile(r"\bcalibration\s+(?:slope|intercept|diagnostic|goodness[- ]of[- ]fit)\b", re.I),
        ),
        results_patterns=(
            re.compile(r"\bHosmer[- ]Lemeshow\b", re.I),
            re.compile(r"\bcalibration\s+(?:slope|intercept)\b", re.I),
        ),
    ),
    _DiagnosticRule(
        kind="e_value_sensitivity",
        label="E-value unmeasured confounding sensitivity analysis",
        preferred_subsection="Sensitivity and subgroup analyses",
        methods_patterns=(
            re.compile(r"\bE[- ]values?\b"),
            re.compile(r"\bunmeasured\s+confounding\s+sensitivity\b", re.I),
        ),
        results_patterns=(
            re.compile(r"\bE[- ]values?\b"),
        ),
    ),
    _DiagnosticRule(
        kind="multiple_imputation_sensitivity",
        label="multiple-imputation sensitivity analysis",
        preferred_subsection="Sensitivity and subgroup analyses",
        methods_patterns=(
            re.compile(r"\bmultiple[- ]imputation\s+sensitivity\b", re.I),
            re.compile(r"\bsensitivity\s+analys(?:is|es)\s+(?:using|with)\s+multiple\s+imputation\b", re.I),
        ),
        results_patterns=(
            re.compile(r"\bmultiple[- ]imputation\b", re.I),
        ),
    ),
    _DiagnosticRule(
        kind="subgroup_interaction_sensitivity",
        label="subgroup interaction test",
        preferred_subsection="Sensitivity and subgroup analyses",
        methods_patterns=(
            re.compile(r"\binteraction\s+test\b", re.I),
            re.compile(r"\btest(?:ed|ing)?\s+(?:of|for)\s+interaction\b", re.I),
            re.compile(r"\bsubgroup\s+heterogeneity\s+(?:test|analys(?:is|es))\b", re.I),
        ),
        results_patterns=(
            re.compile(r"\binteraction\b.{0,40}\bp\s*[<=>]|\bp\s*[- ]?(?:for[- ]?)?interaction\b", re.I),
            re.compile(r"\bheterogeneity\b.{0,40}\bp\s*[<=>]", re.I),
        ),
    ),
)
_RULES_BY_KIND = {rule.kind: rule for rule in _DIAGNOSTIC_RULES}


def _extract_section_body(manuscript: str, heading: str) -> str:
    match = re.search(
        rf"(?ms)^##[ \t]+{re.escape(heading)}[ \t]*\r?\n(?P<body>.*?)(?=^##\s|\Z)",
        manuscript or "",
    )
    return match.group("body") if match else ""


def _split_sentences(text: str) -> list[str]:
    cleaned = render_reader_manuscript(text)
    cleaned = re.sub(r"(?m)^#{1,6}\s+.*$", "", cleaned)
    return [
        sent.strip()
        for sent in re.split(r"(?<=[.!?。！？])\s+|\n+", cleaned)
        if sent.strip()
    ]


def extract_methods_promised_items(manuscript: str) -> tuple[PromisedMethodItem, ...]:
    """Identify diagnostics and sensitivity analyses explicitly promised in Methods."""

    methods_body = _extract_section_body(manuscript, "Methods")
    if not methods_body:
        return ()
    sentences = _split_sentences(methods_body)
    found: dict[str, PromisedMethodItem] = {}
    for sentence in sentences:
        if _NEGATION_RE.search(sentence):
            continue
        for rule in _DIAGNOSTIC_RULES:
            if rule.kind in found:
                continue
            if any(pat.search(sentence) for pat in rule.methods_patterns):
                found[rule.kind] = PromisedMethodItem(
                    kind=rule.kind,
                    label=rule.label,
                    preferred_subsection=rule.preferred_subsection,
                    excerpt=sentence[:200],
                )
    return tuple(found.values())


def _effect_scale_label(mapping: Mapping[str, Any]) -> tuple[str, str, float] | None:
    candidates = (
        ("adjusted_odds_ratio", "adjusted odds ratio"),
        ("adjusted_hazard_ratio", "adjusted hazard ratio"),
        ("adjusted_risk_ratio", "adjusted risk ratio"),
        ("odds_ratio", "odds ratio"),
        ("hazard_ratio", "hazard ratio"),
        ("risk_ratio", "risk ratio"),
        ("point_estimate", "effect estimate"),
    )
    for key, label in candidates:
        val = _parse_report_numeric_text(mapping.get(key))
        if val is not None:
            return key, label, val
    return None


_NESTED_STATISTIC_KEYS = (
    "wald_statistic", "nonlinearity_wald_statistic", "likelihood_ratio_statistic",
    "lrt_statistic", "nonlinearity_statistic", "statistic",
)
_NESTED_DF_KEYS = ("degrees_of_freedom", "df", "nonlinearity_df", "additional_spline_parameters")
_NESTED_P_KEYS = ("nonlinearity_p_value", "wald_p_value", "lrt_p_value", "p_value")


def _nested_model_test(comparison, *, explicit_comparison: bool, target: str = ""):
    """Render the recorded test separately from the model fit criteria."""
    method = str(comparison.get("method") or comparison.get("nonlinearity_test")
                 or comparison.get("test_type") or "").casefold()
    stat_keys = _NESTED_STATISTIC_KEYS if explicit_comparison else _NESTED_STATISTIC_KEYS[:-1]
    p_keys = _NESTED_P_KEYS if explicit_comparison else _NESTED_P_KEYS[:-1]
    stat_field = _first_test_value(comparison, stat_keys, _parse_report_numeric_text, lambda value: value >= 0)
    df_field = _first_test_value(comparison, _NESTED_DF_KEYS, _nonneg_int, lambda value: value > 0)
    p_field = _first_test_value(comparison, p_keys, _parse_report_numeric_text, lambda value: 0 <= value <= 1)
    fields = (stat_field, df_field, p_field)
    (stat_key, stat), (_, df), (_, p) = fields
    if stat is None and p is None and not explicit_comparison:
        return None
    test_name = "nested-model nonlinearity test"
    if "wald" in method or "wald" in (stat_key or ""):
        test_name = "cluster-robust nested Wald test" if method.startswith("cluster_robust") else "nested Wald test"
    elif "likelihood_ratio" in method or stat_key in {"likelihood_ratio_statistic", "lrt_statistic"}:
        test_name = "nested likelihood-ratio test"
    comparison_text = f"the spline and linear forms{target}"
    if all(value is None for _, value in fields):
        return f"Test statistics for {comparison_text} were not computed", ()
    parts = []
    if stat is not None:
        parts.append(f"statistic = {_format_reader_number(stat)}")
    if df is not None:
        parts.append(f"df = {df}")
    if p is not None:
        parts.append(f"p = {_format_p_value(p)}")
    missing = [label for (_, value), label in zip(fields, ("statistic", "degrees of freedom", "p value"))
               if value is None]
    if missing:
        parts.append(f"{', '.join(missing)} not computed")
    return (
        f"The {test_name} comparing {comparison_text} yielded " + ", ".join(parts),
        tuple(key for key, _ in fields if key is not None),
    )


def _first_test_value(comparison, keys, parser, valid):
    for key in keys:
        value = parser(comparison.get(key))
        if value is not None and valid(value):
            return key, value
    return None, None


def _compile_diagnostics_from_summary_dict(
    *,
    source: Mapping[str, Any],
    evidence_id: str,
    sha256: str,
    step_id: str,
) -> dict[str, list[DescriptiveReportFact]]:
    compiled: dict[str, list[DescriptiveReportFact]] = {}
    receipt = source.get("scientific_runtime_receipt")
    receipt_map = receipt if isinstance(receipt, Mapping) else {}

    # 1 & 2: functional_form_comparison (nonlinearity Wald / LRT + AIC/BIC)
    ffc_pairs: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(receipt_map.get("functional_form_comparison"), Mapping):
        ffc_pairs.append(
            ("scientific_runtime_receipt.functional_form_comparison", receipt_map["functional_form_comparison"])
        )
    if isinstance(source.get("functional_form_comparison"), Mapping):
        ffc_pairs.append(("functional_form_comparison", source["functional_form_comparison"]))
    ffc_pairs.append(("", source))

    for prefix, ffc in ffc_pairs:
        def fp(k, _prefix=prefix):
            return f"{_prefix}.{k}" if _prefix else k

        if "nonlinearity_wald" not in compiled:
            test = _nested_model_test(ffc, explicit_comparison=bool(prefix))
            if test is not None:
                text, keys = test
                compiled["nonlinearity_wald"] = [DescriptiveReportFact(
                    subsection="Primary association",
                    text=text,
                    evidence_id=evidence_id,
                    source_sha256=sha256,
                    source_fields=tuple(fp(key) for key in keys),
                    step_id=step_id,
                    product_id="diagnostic:nonlinearity_wald",
                    required_result_sections=("Results",),
                )]

        if "aic_bic_comparison" not in compiled:
            s_aic = _parse_report_numeric_text(ffc.get("spline_aic"))
            l_aic = _parse_report_numeric_text(ffc.get("linear_aic"))
            s_bic = _parse_report_numeric_text(ffc.get("spline_bic"))
            l_bic = _parse_report_numeric_text(ffc.get("linear_bic"))
            parts: list[str] = []
            fields = []
            if s_aic is not None and l_aic is not None:
                parts.append(
                    f"spline AIC {_format_reader_number(s_aic)} versus linear AIC {_format_reader_number(l_aic)}"
                )
                fields.extend((fp("spline_aic"), fp("linear_aic")))
            if s_bic is not None and l_bic is not None:
                parts.append(
                    f"spline BIC {_format_reader_number(s_bic)} versus linear BIC {_format_reader_number(l_bic)}"
                )
                fields.extend((fp("spline_bic"), fp("linear_bic")))
            if parts:
                compiled.setdefault("aic_bic_comparison", []).append(
                    DescriptiveReportFact(
                        subsection="Primary association",
                        text="Model fit comparison showed " + " and ".join(parts),
                        evidence_id=evidence_id,
                        source_sha256=sha256,
                        source_fields=tuple(fields),
                        step_id=step_id,
                        product_id="diagnostic:aic_bic_comparison",
                        required_result_sections=("Results",),
                    )
                )

    # 3: early_death_sensitivity / variable_opportunity_sensitivity
    early_pairs: list[tuple[str, Mapping[str, Any]]] = []
    for key in ("variable_opportunity_sensitivity", "early_death_sensitivity", "landmark_sensitivity"):
        if isinstance(receipt_map.get(key), Mapping):
            early_pairs.append((f"scientific_runtime_receipt.{key}", receipt_map[key]))
        if isinstance(source.get(key), Mapping):
            early_pairs.append((key, source[key]))
    for prefix, block in early_pairs:
        if "early_death_sensitivity" in compiled:
            break
        effect = _effect_scale_label(block)
        n_val = _nonneg_int(block.get("n"))
        events_val = _nonneg_int(block.get("events"))
        ci_low = _parse_report_numeric_text(block.get("ci_low"))
        ci_high = _parse_report_numeric_text(block.get("ci_high"))
        if effect is None:
            continue
        est_key, est_label, est_val = effect
        fields = [f"{prefix}.{est_key}"]
        pop_bits: list[str] = []
        if n_val is not None:
            pop_bits.append(f"n = {n_val:,}")
            fields.append(f"{prefix}.n")
        if events_val is not None:
            pop_bits.append(f"{events_val:,} events")
            fields.append(f"{prefix}.events")
        pop_clause = f" ({', '.join(pop_bits)})" if pop_bits else ""
        ci_clause = ""
        if ci_low is not None and ci_high is not None:
            ci_clause = f" (CI {_format_reader_number(ci_low)}–{_format_reader_number(ci_high)})"
            fields.extend((f"{prefix}.ci_low", f"{prefix}.ci_high"))
        compiled.setdefault("early_death_sensitivity", []).append(
            DescriptiveReportFact(
                subsection="Sensitivity and subgroup analyses",
                text=(
                    f"In the early-death sensitivity analysis{pop_clause}, "
                    f"the {est_label} was {_format_reader_number(est_val)}{ci_clause}"
                ),
                evidence_id=evidence_id,
                source_sha256=sha256,
                source_fields=tuple(fields),
                step_id=step_id,
                product_id="sensitivity:early_death",
                required_result_sections=("Results",),
            )
        )

    # 4: proportional_hazards_diagnostic
    for key in ("proportional_hazards_p_value", "ph_p_value", "schoenfeld_p_value", "global_ph_p_value"):
        val = _parse_report_numeric_text(source.get(key))
        if val is not None and 0.0 <= val <= 1.0:
            compiled.setdefault("proportional_hazards_diagnostic", []).append(
                DescriptiveReportFact(
                    subsection="Primary association",
                    text=f"The proportional-hazards diagnostic test yielded p = {_format_p_value(val)}",
                    evidence_id=evidence_id,
                    source_sha256=sha256,
                    source_fields=(key,),
                    step_id=step_id,
                    product_id="diagnostic:proportional_hazards",
                    required_result_sections=("Results",),
                )
            )
            break

    # 5: calibration_diagnostic
    cal_slope = _parse_report_numeric_text(source.get("calibration_slope"))
    cal_int = _parse_report_numeric_text(source.get("calibration_intercept"))
    hl_p = _parse_report_numeric_text(source.get("hosmer_lemeshow_p_value"))
    if cal_slope is not None or cal_int is not None or hl_p is not None:
        bits: list[str] = []
        fields = []
        if cal_slope is not None:
            bits.append(f"calibration slope {_format_reader_number(cal_slope)}")
            fields.append("calibration_slope")
        if cal_int is not None:
            bits.append(f"calibration intercept {_format_reader_number(cal_int)}")
            fields.append("calibration_intercept")
        if hl_p is not None:
            bits.append(f"Hosmer-Lemeshow p = {_format_p_value(hl_p)}")
            fields.append("hosmer_lemeshow_p_value")
        compiled.setdefault("calibration_diagnostic", []).append(
            DescriptiveReportFact(
                subsection="Primary association",
                text="Model calibration diagnostics showed " + ", ".join(bits),
                evidence_id=evidence_id,
                source_sha256=sha256,
                source_fields=tuple(fields),
                step_id=step_id,
                product_id="diagnostic:calibration",
                required_result_sections=("Results",),
            )
        )

    # 6: e_value_sensitivity
    e_val = _parse_report_numeric_text(source.get("e_value") if "e_value" in source else source.get("e_value_point"))
    e_ci = _parse_report_numeric_text(source.get("e_value_ci"))
    if e_val is not None:
        e_key = "e_value" if "e_value" in source else "e_value_point"
        text = f"The E-value for unmeasured confounding was {_format_reader_number(e_val)}"
        fields = [e_key]
        if e_ci is not None:
            text += f" (confidence-limit E-value {_format_reader_number(e_ci)})"
            fields.append("e_value_ci")
        compiled.setdefault("e_value_sensitivity", []).append(
            DescriptiveReportFact(
                subsection="Sensitivity and subgroup analyses",
                text=text,
                evidence_id=evidence_id,
                source_sha256=sha256,
                source_fields=tuple(fields),
                step_id=step_id,
                product_id="sensitivity:e_value",
                required_result_sections=("Results",),
            )
        )

    # 7: subgroup_interaction_sensitivity
    for key in ("interaction_p_value", "heterogeneity_p_value"):
        val = _parse_report_numeric_text(source.get(key))
        if val is not None and 0.0 <= val <= 1.0:
            compiled.setdefault("subgroup_interaction_sensitivity", []).append(
                DescriptiveReportFact(
                    subsection="Sensitivity and subgroup analyses",
                    text=f"The subgroup interaction test yielded p = {_format_p_value(val)}",
                    evidence_id=evidence_id,
                    source_sha256=sha256,
                    source_fields=(key,),
                    step_id=step_id,
                    product_id="sensitivity:interaction",
                    required_result_sections=("Results",),
                )
            )
            break

    return compiled


_DIAGNOSTIC_CSV_NUMERIC_COLUMNS = (
    *_NESTED_STATISTIC_KEYS,
    *_NESTED_DF_KEYS,
    *_NESTED_P_KEYS,
    "linear_aic",
    "spline_aic",
    "linear_bic",
    "spline_bic",
    "adjusted_odds_ratio",
    "adjusted_hazard_ratio",
    "adjusted_risk_ratio",
    "ci_low",
    "ci_high",
    "n",
    "events",
)


def _iter_verified_diagnostic_csvs(
    records: Sequence[Mapping[str, Any]], evidence: EvidenceStore
):
    current = current_successful_step_records(records or ())
    seen: set[str] = set()
    for row in current:
        step_id = str(row.get("step_id") or "")
        summary = row.get("step_summary") or {}
        if not step_id or not isinstance(summary, Mapping):
            continue
        for rec in evidence.records():
            if rec.kind != "table" or rec.produced_by_step != step_id:
                continue
            if rec.evidence_id in seen:
                continue
            parsed = _verified_csv_rows(evidence, rec)
            if parsed is None:
                continue
            csv_rows, fieldnames = parsed
            col_set = set(fieldnames)
            if not (
                {"nonlinearity_wald_statistic", "nonlinearity_p_value"} & col_set
                or {"linear_aic", "spline_aic"} <= col_set
                or "early_event_at_or_before_landmark_n" in col_set
            ):
                continue
            seen.add(rec.evidence_id)
            yield step_id, rec, csv_rows


_SCALE_BY_ESTIMATE_KEY: Mapping[str, NumericEffectScale] = {
    "adjusted_odds_ratio": NumericEffectScale.ODDS_RATIO,
    "odds_ratio": NumericEffectScale.ODDS_RATIO,
    "adjusted_hazard_ratio": NumericEffectScale.HAZARD_RATIO,
    "hazard_ratio": NumericEffectScale.HAZARD_RATIO,
    "adjusted_risk_ratio": NumericEffectScale.RISK_RATIO,
    "risk_ratio": NumericEffectScale.RISK_RATIO,
}


def _block_effect_scale(block: Mapping[str, Any]) -> NumericEffectScale | None:
    for key, scale in _SCALE_BY_ESTIMATE_KEY.items():
        if _parse_report_numeric_text(block.get(key)) is not None:
            return scale
    return None


def diagnostic_table_numeric_claims(
    evidence: EvidenceStore, records: Sequence[Mapping[str, Any]] | None
) -> list[NumericClaim]:
    """Verified numeric claims for registered diagnostic/sensitivity tables and nested CI bounds."""

    claims: list[NumericClaim] = []
    for step_id, rec, csv_rows in _iter_verified_diagnostic_csvs(records or (), evidence):
        for idx, csv_row in enumerate(csv_rows):
            row_scale = _block_effect_scale(csv_row)
            for col in _DIAGNOSTIC_CSV_NUMERIC_COLUMNS:
                val = _parse_report_numeric_text(csv_row.get(col))
                if val is None:
                    continue
                scale = _SCALE_BY_ESTIMATE_KEY.get(col)
                estimand = None
                if scale is not None:
                    estimand = NumericEstimand.POINT_ESTIMATE
                elif col == "ci_low" and row_scale is not None:
                    scale = row_scale
                    estimand = NumericEstimand.CONFIDENCE_INTERVAL_LOWER
                elif col == "ci_high" and row_scale is not None:
                    scale = row_scale
                    estimand = NumericEstimand.CONFIDENCE_INTERVAL_UPPER
                claims.append(
                    NumericClaim(
                        value=str(csv_row[col]).strip(),
                        canonical=val,
                        evidence_id=rec.evidence_id,
                        step_id=step_id,
                        source_field=f"diagnostic_table.rows[{idx}].{col}",
                        effect_scale=scale,
                        estimand=estimand,
                    )
                )

    # Nested sensitivity blocks (e.g., scientific_runtime_receipt.variable_opportunity_sensitivity)
    # declare their effect scale on the sibling estimate key (adjusted_odds_ratio),
    # leaving ci_low/ci_high without an inherited scale on generic leaf registration.
    # Expose scale-typed CI bounds from the same SHA-256-verified step summary so
    # strict effect-scale matching binds them cleanly to their exact owning record.
    for row in current_successful_step_records(records or ()):
        step_id = str(row.get("step_id") or "")
        summary_id = str(row.get("step_summary_evidence_id") or "")
        summary_rec = evidence.get(summary_id) if summary_id else None
        source = _verified_json(evidence, summary_id) if summary_id else None
        if not step_id or summary_rec is None or source is None:
            continue
        receipt = source.get("scientific_runtime_receipt")
        receipt_map = receipt if isinstance(receipt, Mapping) else {}
        blocks: list[tuple[str, Mapping[str, Any]]] = []
        for key in ("variable_opportunity_sensitivity", "early_death_sensitivity", "landmark_sensitivity"):
            if isinstance(receipt_map.get(key), Mapping):
                blocks.append((f"scientific_runtime_receipt.{key}", receipt_map[key]))
            if isinstance(source.get(key), Mapping):
                blocks.append((key, source[key]))
        for prefix, block in blocks:
            scale = _block_effect_scale(block)
            if scale is None:
                continue
            for col, estimand in (
                ("ci_low", NumericEstimand.CONFIDENCE_INTERVAL_LOWER),
                ("ci_high", NumericEstimand.CONFIDENCE_INTERVAL_UPPER),
            ):
                val = _parse_report_numeric_text(block.get(col))
                if val is None:
                    continue
                claims.append(
                    NumericClaim(
                        value=str(block[col]).strip(),
                        canonical=val,
                        evidence_id=summary_rec.evidence_id,
                        step_id=step_id,
                        source_field=f"{prefix}.{col}",
                        effect_scale=scale,
                        estimand=estimand,
                    )
                )
    return claims


def compile_registered_diagnostic_report_facts(
    projected: Sequence[Mapping[str, Any]],
    evidence: EvidenceStore,
    reader_display_labels: Mapping[str, str] | None = None,
    *,
    context: Any = None,
    label_spans: RegisteredLabelSpans | None = None,
) -> dict[str, tuple[DescriptiveReportFact, ...]]:
    """Compile verified diagnostic and sensitivity facts keyed by canonical kind."""

    labels = host_fact_display_labels(context, reader_display_labels)
    by_kind: dict[str, list[DescriptiveReportFact]] = {}
    summaries: dict[str, Mapping[str, Any]] = {}

    for row in projected:
        if row.get("status") != "ok":
            continue
        step_id = str(row.get("step_id") or "")
        summary_id = str(row.get("step_summary_evidence_id") or "")
        summary_rec = evidence.get(summary_id) if summary_id else None
        source = _verified_json(evidence, summary_id) if summary_id else None
        if summary_rec is None or source is None:
            continue
        summaries[step_id] = source
        for kind, facts in _compile_diagnostics_from_summary_dict(
            source=source,
            evidence_id=summary_rec.evidence_id,
            sha256=summary_rec.sha256,
            step_id=step_id,
        ).items():
            if kind not in by_kind:
                by_kind[kind] = list(facts)

    for step_id, rec, csv_rows in _iter_verified_diagnostic_csvs(projected, evidence):
        first = csv_rows[0]
        if first.get("execution_mode") == "covariate_refit_same_primary_population":
            summary = summaries.get(step_id, {})
            output_files = summary.get("output_files") or {}
            product = next((name for name, path in output_files.items()
                            if name.startswith("table:") and Path(rec.relative_path).name == f"{rec.evidence_id}__{path}"), None)
            target = first.get("target_column")
            if product and target and target == summary.get("target_column"):
                label = _fact_label(target, labels, label_spans)
                text, keys = _nested_model_test(first, explicit_comparison=True, target=f" for {label}" if label else "")
                by_kind.setdefault("nested_functional_form_sensitivity", []).append(
                    DescriptiveReportFact(
                        subsection="Sensitivity and subgroup analyses", text=text,
                        evidence_id=rec.evidence_id, source_sha256=rec.sha256,
                        source_fields=tuple(f"diagnostic_table.rows[0].{key}" for key in keys),
                        step_id=step_id, product_id=product, required_result_sections=("Results",),
                    )
                )
            continue
        pseudo: dict[str, Any] = {}
        if any(k in first for k in ("nonlinearity_wald_statistic", "nonlinearity_p_value", "linear_aic", "spline_aic")):
            pseudo["functional_form_comparison"] = first
        if "early_event_at_or_before_landmark_n" in first:
            pseudo["variable_opportunity_sensitivity"] = first
        for kind, facts in _compile_diagnostics_from_summary_dict(
            source=pseudo,
            evidence_id=rec.evidence_id,
            sha256=rec.sha256,
            step_id=step_id,
        ).items():
            if kind not in by_kind or (
                kind == "nonlinearity_wald"
                and not by_kind[kind][0].source_fields and facts[0].source_fields
            ):
                by_kind[kind] = list(facts)

    return {kind: tuple(items) for kind, items in by_kind.items()}


def registered_diagnostic_kinds_from_records(
    records: Sequence[Mapping[str, Any]],
    *,
    evidence: EvidenceStore,
) -> frozenset[str]:
    """Return the canonical diagnostic/sensitivity kinds with verified statistics."""

    current = current_successful_step_records(records or ())
    by_kind = compile_registered_diagnostic_report_facts(current, evidence=evidence)
    return frozenset(by_kind)


def _results_covers_item(
    results_body: str,
    item: PromisedMethodItem,
    facts: Sequence[DescriptiveReportFact],
) -> bool:
    if any(fact_sentence_visible(results_body, fact.text) for fact in facts):
        return True
    if item.kind == "nonlinearity_wald":
        return False
    rule = _RULES_BY_KIND.get(item.kind)
    if rule is None:
        return False
    visible = _strip_audit_markup(results_body)
    return any(pat.search(visible) for pat in rule.results_patterns)


def _target_results_subsection(manuscript: str, preferred: str) -> str:
    results_body = _extract_section_body(manuscript, "Results")
    headings = re.findall(r"(?m)^###[ \t]+([^\r\n]+?)[ \t]*$", results_body)
    if preferred in headings:
        return preferred
    if preferred == "Primary association":
        for fallback in ("Primary outcome", "Model performance", "Descriptive results"):
            if fallback in headings:
                return fallback
    else:
        for fallback in ("Sensitivity and subgroup analyses", "Secondary analyses", "Primary association"):
            if fallback in headings:
                return fallback
    return headings[-1] if headings else preferred


def place_methods_promised_result_facts(
    manuscript: str,
    *,
    records: Sequence[Mapping[str, Any]],
    evidence: EvidenceStore,
    reader_display_labels: Mapping[str, str] | None = None,
    context: Any = None,
    place: Callable[[str, Sequence[DescriptiveReportFact]], str],
    label_spans: RegisteredLabelSpans | None = None,
) -> tuple[str, tuple[DescriptiveReportFact, ...]]:
    """Place host-owned evidence-bound sentences for Methods-promised diagnostics omitted from Results.

    ``place`` is the descriptive-facts placer, handed in by the writer so this module stays a
    fact producer that never imports the placement owner.
    """

    promised = extract_methods_promised_items(manuscript)
    current = current_successful_step_records(records or ())
    owned_spline = any(
        row.get("deterministic_standard_analysis") == "signed_landmark_spline_association"
        for row in current
    )
    if not promised and not owned_spline and not any(
        (row.get("step_summary") or {}).get("execution_mode") == "covariate_refit_same_primary_population"
        for row in current
    ):
        return manuscript, ()
    registered_by_kind = compile_registered_diagnostic_report_facts(
        current,
        evidence=evidence,
        reader_display_labels=reader_display_labels,
        context=context,
        label_spans=label_spans,
    )
    results_body = _extract_section_body(manuscript, "Results")
    host_comparisons = ("nested_functional_form_sensitivity",)
    if owned_spline:
        host_comparisons += ("nonlinearity_wald",)
    to_place = [
        replace(fact, subsection=_target_results_subsection(manuscript, fact.subsection))
        for kind in host_comparisons for fact in registered_by_kind.get(kind, ())
        if not fact_sentence_visible(
            results_body, label_spans.release(fact.text) if label_spans is not None else fact.text,
        )
    ]
    for item in promised:
        if item.kind in host_comparisons:
            continue
        facts = registered_by_kind.get(item.kind, ())
        if not facts:
            continue
        if _results_covers_item(results_body, item, facts):
            continue
        for fact in facts:
            target = _target_results_subsection(manuscript, fact.subsection)
            to_place.append(replace(fact, subsection=target) if target != fact.subsection else fact)
    if not to_place:
        return manuscript, ()
    updated = place(manuscript, to_place)
    return updated, tuple(to_place)


def audit_methods_to_results_coverage(
    manuscript: str,
    *,
    registered_diagnostic_kinds: Collection[str],
) -> tuple[tuple[str, str, str, tuple[str, ...]], ...]:
    """Return ``(code, section, message, excerpts)`` for unregistered Methods promises."""

    promised = extract_methods_promised_items(manuscript)
    if not promised:
        return ()
    registered = {str(kind).strip() for kind in registered_diagnostic_kinds if str(kind).strip()}
    results_body = _strip_audit_markup(_extract_section_body(manuscript, "Results"))
    limitations_body = _strip_audit_markup(_extract_section_body(manuscript, "Limitations"))
    disclosure_surface = f"{results_body}\n{limitations_body}"

    issues: list[tuple[str, str, str, tuple[str, ...]]] = []
    for item in promised:
        if item.kind in registered:
            continue
        rule = _RULES_BY_KIND.get(item.kind)
        disclosed = False
        if rule is not None:
            for sent in _split_sentences(disclosure_surface):
                if any(pat.search(sent) for pat in (*rule.methods_patterns, *rule.results_patterns)) and _DISCLOSURE_OF_ABSENCE_RE.search(sent):
                    disclosed = True
                    break
        if disclosed:
            continue
        issues.append(
            (
                METHODS_PROMISED_DIAGNOSTIC_UNREGISTERED_CODE,
                "Results",
                (
                    f"Methods promises {item.label}, but no registered statistics exist for it; "
                    "either register its output, remove the unexecuted promise from Methods, "
                    "or state its omission in Limitations."
                ),
                (item.label,),
            )
        )
    return tuple(issues)


__all__ = [
    "METHODS_PROMISED_DIAGNOSTIC_UNREGISTERED_CODE",
    "PromisedMethodItem",
    "audit_methods_to_results_coverage",
    "cohort_flow_table_numeric_claims",
    "compile_baseline_distribution_report_facts",
    "compile_cohort_attrition_report_facts",
    "compile_registered_diagnostic_report_facts",
    "diagnostic_table_numeric_claims",
    "extract_methods_promised_items",
    "place_methods_promised_result_facts",
    "registered_diagnostic_kinds_from_records",
    "table_one_baseline_numeric_claims",
]
