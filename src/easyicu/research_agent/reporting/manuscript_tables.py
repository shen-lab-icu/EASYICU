"""Reader-only projection of current, contract-bound table source rows.

This owner formats registered summaries; it never reads the cohort or computes
new statistics. The executed plan chooses the Table 1 variables and summary
family; a signed owner declares its own reader tables in its step summary
(``contracts.manuscript_tables``), and only their recorded cells are shown.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
from typing import Callable, Mapping, Sequence

from ...utils.death_time_semantics import DEATH_STATUS
from ..authority.evidence_store import evidence_artifact_basename_stem
from ..authority.landmark_manuscript_methods import legacy_landmark_predicate, read_landmark_spline_receipt
from ..authority.model_contrast_scientific_claims import ModelContrastReporting, derive_model_contrast_claim_payloads
from ..authority.runtime_artifacts import verified_run_evidence_path
from ..authority.scientific_claim_registry import load_registered_scientific_claims
from ..contracts.landmark_spline_validation import landmark_sensitivity_table_row
from ..contracts.manuscript_result_structure import COHORT_RESULT_HEADING
from ..contracts.manuscript_tables import (
    MANUSCRIPT_TABLES_KEY,
    GroupedSummaryLayout,
    ManuscriptTableDeclaration,
    ProtocolRowsLayout,
    StageFlowLayout,
    validate_manuscript_table_declarations,
)
from ..contracts.registered_event_labels import (
    RegisteredEventGroupLabels,
    display_level_code as _level_code,
    event_grouping_columns,
    is_positive_only_event_representative,
)
from ..methods.table_one import table_one_spec_sha256
from ..planning.method_vocabulary import VARIANCE_ESTIMATOR_DISPLAY_NAMES
from ..research_context.typed import parse_research_context_json
from ..schema import AnalysisPlan, AnalysisStep, EvidenceRecord, ResearchContext
from .manuscript_labels import (
    normalize_paper_language,
    paper_display_text_projector,
    paper_language_display_labels,
    paper_table_text_projector,
)
from .manuscript_result_structure import primary_result_heading


TABLE_ONE_PRIMARY_SAMPLE_MISMATCH = "TABLE_ONE_PRIMARY_SAMPLE_MISMATCH"


class ManuscriptTableProjectionError(ValueError):
    """A planned reader table has no exact, supported source."""


class ManuscriptTablePopulationMismatchError(ManuscriptTableProjectionError):
    """Typed host blocker when Table 1 n disagrees with the primary analysis n."""

    def __init__(
        self,
        *,
        table_one_n: int,
        primary_analysis_n: int,
        step_id: str | None = None,
    ) -> None:
        self.code = TABLE_ONE_PRIMARY_SAMPLE_MISMATCH
        self.table_one_n = int(table_one_n)
        self.primary_analysis_n = int(primary_analysis_n)
        self.step_id = step_id
        step_note = f" (step={step_id!r})" if step_id else ""
        super().__init__(
            f"{self.code}{step_note}: Table 1 Overall denominator N={self.table_one_n} "
            f"does not equal primary analysis N={self.primary_analysis_n}."
        )


@dataclass(frozen=True)
class ManuscriptTable:
    caption: str
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    notes: tuple[str, ...] = ()
    source_sha256: str | None = None
    group_variable: str | None = None
    unlabeled_levels: tuple[tuple[str, str], ...] = ()
    registered_display_labels: tuple[str, ...] = ()
    categorical_variables: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReaderTableCount:
    """One count a reader table prints, the cell that prints it and its source."""

    table: str
    caption: str
    row: str
    column: str
    value: int
    evidence_id: str


#: The counts one projection prints: (row, column, recorded value).
_PrintedCounts = list[tuple[str, str, str]]


@dataclass(frozen=True)
class ReaderTableCallout:
    """The reader's number for a declared table, its source and its Results subsection."""

    label: str
    caption: str
    evidence_id: str
    subsection: str


#: Each declared layout describes the analysed cohort (how the groups compare,
#: how the cohort was reached, the protocol that defined it), so Results calls
#: them where it describes the cohort.  A new layout names its own subsection
#: here.
_RESULTS_SUBSECTION_BY_LAYOUT = {
    "grouped_summary": COHORT_RESULT_HEADING,
    "stage_flow": COHORT_RESULT_HEADING,
    "protocol_rows": COHORT_RESULT_HEADING,
}
#: Characters no recorded specification may hold: Markdown or table syntax.
_MARKUP_CHARACTERS = frozenset("{}[]<>`\\|*_#")


def _number(value: str, places: int = 2) -> str:
    if value == "":
        return "N/A"
    try:
        number = Decimal(value)
    except InvalidOperation as exc:
        raise ManuscriptTableProjectionError("Non-numeric table summary") from exc
    if not number.is_finite():
        raise ManuscriptTableProjectionError("Non-finite table summary")
    return format(number, f".{places}f")


def _percent(value: str) -> str:
    formatted = _number(value, 1)
    if value and not 0 <= Decimal(value) <= 100:
        raise ManuscriptTableProjectionError("Table percentage is outside [0, 100]")
    if value and 0 < Decimal(value) < Decimal("0.1"):
        return "<0.1"
    if value and Decimal("99.9") < Decimal(value) < 100:
        return ">99.9"
    return formatted


def _count(value: str) -> str:
    formatted = _number(value, 0)
    if value and (Decimal(value) < 0 or Decimal(value) != Decimal(value).to_integral_value()):
        raise ManuscriptTableProjectionError("Table count is not a nonnegative integer")
    return formatted


def _count_percent(count: str, percentage: str) -> str:
    formatted = _percent(percentage)
    unit = "" if formatted == "N/A" else "%"
    return f"{_count(count)} ({formatted}{unit})"


def _p_value(value: str) -> str:
    formatted = _number(value, 3)
    if value and not 0 <= Decimal(value) <= 1:
        raise ManuscriptTableProjectionError("Table P value is outside [0, 1]")
    return "<0.001" if value and 0 <= Decimal(value) < Decimal("0.001") else formatted


def _same(rows: Sequence[dict[str, str]], field: str) -> str:
    values = {row[field] for row in rows}
    if len(values) != 1:
        raise ManuscriptTableProjectionError(f"Table 1 inconsistent repeated {field}")
    return next(iter(values))


def _group_columns(
    labels: Mapping[str, str],
    spec,
    source,
    printed: _PrintedCounts,
    *,
    language: str = "en",
):
    """Pivot source identities, never human labels or recomputed statistics."""
    lang = normalize_paper_language(language)
    groups = ["Overall", *(str(level) for level in spec.group_levels)]
    if len(set(groups)) != len(groups) or {row["group"] for row in source} != set(groups):
        raise ManuscriptTableProjectionError("Table 1 group roster is ambiguous or incomplete")
    indexed = {}
    for row in source:
        key = (row["variable"], row["category"], row["group"])
        if key in indexed:
            raise ManuscriptTableProjectionError("Table 1 duplicate variable/category/group")
        indexed[key] = row
    # The source contract uses the same eligible population for every variable.
    # Reject disagreement rather than putting a misleading common N in the header.
    recorded_denominators: list[str] = []
    denominators: list[str] = []
    for group in groups:
        recorded_denominators.append(_same([r for r in source if r["group"] == group], "denominator_n"))
        denominators.append(_count(recorded_denominators[-1]))
    # A level code read back as a number (2.0) is named as the level "2".
    # Binary Python booleans ("False"/"True") never appear raw in reader headers:
    # resolve registered level labels first, otherwise label "Group 0/1 (<label>)".
    group_var_label = _group_variable_label(labels, spec.group_by)
    group_labels = [
        ("总体" if lang == "zh" else "Overall")
        if group == "Overall"
        else _group_header_text(
            labels,
            spec.group_by,
            group,
            group_var_label=group_var_label,
            language=lang,
        )
        for group in groups
    ]
    printed.extend(("N", column, value) for column, value in zip(group_labels, recorded_denominators))
    columns = ("特征" if lang == "zh" else "Characteristic", *group_labels, "SMD")
    if spec.p_values_required:
        columns += ("P 值" if lang == "zh" else "P value",)
    blank = ("",) * (1 + int(spec.p_values_required))
    rows = [("N", *denominators, *blank)]
    for variable in spec.variables:
        name = variable.name
        label = labels.get(name, name)
        categories = ([str(level) for level in variable.levels]
                      if variable.summary == "count_percent" else [""])
        expected = {(name, category, group) for category in categories for group in groups}
        if {key for key in indexed if key[0] == name} != expected:
            raise ManuscriptTableProjectionError("Table 1 category/group cells are incomplete")
        variable_rows = [row for row in source if row["variable"] == name]
        p = (_p_value(_same(variable_rows, "p_value")),) if spec.p_values_required else ()
        if variable.summary == "count_percent":
            suffix_n_pct = "，n (%)" if lang == "zh" else ", n (%)"
            rows.append((label + suffix_n_pct, *("" for _ in groups), "", *p))
        for category in categories:
            cells = [indexed[(name, category, group)] for group in groups]
            smd = _number(_same(cells, "standardized_mean_difference"), 3)
            if variable.summary == "count_percent":
                cat_display = _level_text(labels, name, category)
                rows.append(("  " + cat_display, *(_count_percent(r["count"], r["percentage"])
                                              for r in cells), smd,
                             *(("",) if spec.p_values_required else ())))
                printed.extend(
                    (f"{label}: {cat_display}", column, r["count"])
                    for column, r in zip(group_labels, cells)
                )
            else:
                if variable.summary in {"mean_sd", "both"}:
                    suffix_mean = "，均数 (标准差)" if lang == "zh" else ", mean (SD)"
                    rows.append((label + suffix_mean, *(f"{_number(r['mean'])} ({_number(r['sd'])})"
                                                         for r in cells), smd, *p))
                if variable.summary in {"median_iqr", "both"}:
                    if lang == "zh":
                        row_label = ("  中位数 [Q1, Q3]" if variable.summary == "both"
                                     else label + "，中位数 [Q1, Q3]")
                    else:
                        row_label = ("  Median [Q1, Q3]" if variable.summary == "both"
                                     else label + ", median [Q1, Q3]")
                    comparison = blank if variable.summary == "both" else (smd, *p)
                    rows.append((row_label, *(f"{_number(r['median'])} [{_number(r['q25'])}, {_number(r['q75'])}]"
                                             for r in cells), *comparison))
        missing = []
        for group, column in zip(groups, group_labels):
            group_rows = [r for r in variable_rows if r["group"] == group]
            missing_n = _same(group_rows, "missing_n")
            missing.append(_count_percent(missing_n, _same(group_rows, "missing_pct")))
            printed.append((f"{label}: Missing", column, missing_n))
        rows.append(("  缺失，n (%)" if lang == "zh" else "  Missing, n (%)", *missing, *blank))
    return columns, rows


def extract_primary_analysis_n(
    per_step_records: Sequence[Mapping[str, object]],
    *,
    plan: AnalysisPlan | None = None,
) -> int | None:
    """Return the executed primary analysis sample size ``n`` when uniquely bound."""

    primary_step_ids: set[str] = set()
    if plan is not None:
        for step in plan.steps:
            if (
                step.table_one_spec is None
                and str(getattr(step, "planned_analysis_role", "") or "").strip().lower()
                == "primary"
            ):
                primary_step_ids.add(step.step_id)

    candidates: list[int] = []
    for rec in per_step_records or ():
        if not isinstance(rec, Mapping):
            continue
        if str(rec.get("status") or "").strip().lower() not in {"ok", "completed", "success", "succeeded"}:
            continue
        step_id = str(rec.get("step_id") or "").strip()
        summary = rec.get("step_summary")
        if not isinstance(summary, Mapping):
            continue
        if str(summary.get("analysis_family") or "").strip().lower() == "grouped_table_one":
            continue
        if primary_step_ids and step_id not in primary_step_ids:
            continue
        if not primary_step_ids and str(rec.get("planned_analysis_role") or "").strip().lower() != "primary":
            continue
        for key in ("primary_analysis_n", "n_fit", "modeled_n", "n", "analyzed_rows", "cohort_n"):
            raw = summary.get(key)
            if isinstance(raw, bool) or raw is None:
                continue
            try:
                val = int(raw)
            except (TypeError, ValueError):
                continue
            if val > 0:
                candidates.append(val)
                break
    unique = set(candidates)
    return next(iter(unique)) if len(unique) == 1 else None


def _table_one_landmark_population(
    plan: AnalysisPlan, step: AnalysisStep, evidence_records: Sequence[EvidenceRecord], run_dir: Path,
) -> tuple[int, int] | None:
    """Identify the Table 1 input as the signed landmark model's source cohort."""

    primary = [item for item in plan.steps if item.planned_analysis_role == "primary"]
    if len(primary) != 1 or primary[0].method != "signed_landmark_restricted_cubic_spline":
        return None
    model = primary[0]
    model_inputs = {key for key in model.inputs if key.startswith(("artifact:", "cohort:"))}
    table_inputs = {key for key in step.inputs if key.startswith(("artifact:", "cohort:"))}
    if len(model_inputs) != 1 or model_inputs != table_inputs:
        return None
    summaries = [
        record for record in evidence_records
        if record.kind == "statistic" and record.produced_by_step == model.step_id
        and record.generation_mode == "deterministic_standard"
        and Path(record.relative_path).name.endswith("__step_summary.json")
    ]
    if len(summaries) != 1:
        return None
    try:
        receipt = read_landmark_spline_receipt(_step_summary(run_dir, summaries[0]))
    except (OSError, ValueError) as exc:
        raise ManuscriptTableProjectionError("Invalid landmark model population evidence") from exc
    if receipt and receipt.population_flow and receipt.population_flow[0].stage == "source_cohort":
        return receipt.population_flow[0].n, receipt.complete_case_n
    return None


def source_landmark_table_one_counts(plan, evidence, per_step_records):
    """Registered Table 1 counts on the same input as the signed model."""
    if plan is None or not any(
        getattr(step, "method", None) == "signed_landmark_restricted_cubic_spline" for step in plan.steps
    ):
        return frozenset()
    records = evidence.current_verified_records(per_step_records)
    sources = set()
    for step in plan.steps:
        if getattr(step, "table_one_spec", None) is None:
            continue
        population = _table_one_landmark_population(plan, step, records, evidence.root)
        if population is None:
            continue
        for record in records:
            if (record.kind != "statistic" or record.produced_by_step != step.step_id
                    or not record.relative_path.endswith("__step_summary.json")):
                continue
            summary = _step_summary(evidence.root, record)
            if summary.get("analysis_family") == "grouped_table_one" and summary.get("cohort_n") == population[0]:
                sources.add(record.evidence_id)
    return frozenset(sources)


def registered_landmark_sensitivity_label(
    run_dir: Path, table_record: Mapping, records: Sequence[Mapping], header: str,
) -> str | None:
    """Resolve a legacy sensitivity column through the exact product owner."""
    try:
        table = EvidenceRecord.model_validate(table_record)
        sources = [
            EvidenceRecord.model_validate(record) for record in records
            if isinstance(record, Mapping) and record.get("kind") == "statistic" and table.produced_by_step
            and record.get("produced_by_step") == table.produced_by_step
            and record.get("generation_mode") == "deterministic_standard"
            and str(record.get("relative_path") or "").endswith("__step_summary.json")
        ]
        if len(sources) != 1:
            return None
        summary = _step_summary(run_dir, sources[0])
        receipt = read_landmark_spline_receipt(summary)
        outputs = summary.get("output_files") or {}
        if receipt is None or not isinstance(outputs, Mapping) or not any(
            key.startswith("table:") and Path(table.relative_path).name == f"{table.evidence_id}__{value}"
            for key, value in outputs.items()
        ):
            return None
        predicate = receipt.eligibility_predicate
        if predicate is None:
            contexts = [
                EvidenceRecord.model_validate(record) for record in records if isinstance(record, Mapping)
                and tuple(record.get(key) for key in ("evidence_id", "kind", "producer", "generation_mode", "produced_by_step"))
                == ("research_context", "log", "pipeline", "system", None)
            ]
            if len(contexts) != 1:
                return None
            context = parse_research_context_json(_verified_bytes(run_dir, contexts[0]))
            specs = getattr(context.user_preferences, "sensitivity_specs", ())
            matched = legacy_landmark_predicate(specs, receipt.landmark_hours)
            if matched is None:
                return None
            _, predicate = matched
        return next(iter(landmark_sensitivity_table_row({header: None}, predicate.observation_clock,
                                                        receipt.landmark_hours)))
    except (OSError, ValueError):
        return None


def build_manuscript_tables(
    *,
    plan: AnalysisPlan,
    evidence_records: Sequence[EvidenceRecord],
    run_dir: Path,
    context: ResearchContext | None = None,
    language: str = "en",
    primary_analysis_n: int | None = None,
) -> tuple[ManuscriptTable, ...]:
    """Project the plan's Table 1 steps, then each owner's declared tables."""

    return tuple(table for table, _printed, _source in _projected_tables(
        plan=plan, evidence_records=evidence_records, run_dir=run_dir,
        context=context, language=language, primary_analysis_n=primary_analysis_n,
    ))


def manuscript_table_counts(
    *,
    plan: AnalysisPlan,
    evidence_records: Sequence[EvidenceRecord],
    run_dir: Path,
    context: ResearchContext | None = None,
    language: str = "en",
    primary_analysis_n: int | None = None,
) -> tuple[ReaderTableCount, ...]:
    """Every count the reader tables print, numbered as the reader numbers them.

    The counts come from the projection that prints the cells, so the list
    cannot name a count the reader does not see or miss one it does.
    """

    return tuple(
        ReaderTableCount(
            table=f"Table {number}", caption=table.caption, row=row, column=column,
            value=int(Decimal(value)), evidence_id=source.evidence_id,
        )
        for number, (table, printed, source) in enumerate(_projected_tables(
            plan=plan, evidence_records=evidence_records, run_dir=run_dir,
            context=context, language=language, primary_analysis_n=primary_analysis_n,
        ), 1)
        for row, column, value in printed
        if value != ""
    )


def _projected_tables(
    *,
    plan: AnalysisPlan,
    evidence_records: Sequence[EvidenceRecord],
    run_dir: Path,
    context: ResearchContext | None = None,
    language: str = "en",
    primary_analysis_n: int | None = None,
) -> list[tuple[ManuscriptTable, _PrintedCounts, EvidenceRecord]]:
    validate_manuscript_exposure_labels(plan, context)
    tables = _table_one_tables(
        plan=plan, evidence_records=evidence_records, run_dir=run_dir,
        context=context, language=language, primary_analysis_n=primary_analysis_n,
    )
    tables.extend(
        (table, printed, source) for table, _declaration, source, printed in _declared_tables(
            plan=plan, evidence_records=evidence_records, run_dir=run_dir,
            context=context, language=language,
        )
    )
    tables.extend((table, [], source) for table, source in _primary_contrast_tables(
        plan, evidence_records, run_dir, context, language,
    ))
    return tables


def declared_table_callouts(
    *,
    plan: AnalysisPlan,
    evidence_records: Sequence[EvidenceRecord],
    run_dir: Path,
    context: ResearchContext | None = None,
    language: str = "en",
) -> tuple[ReaderTableCallout, ...]:
    """Number each declared table as the reader does, with the product it shows.

    The plan's Table 1 tables come first, so a declared table's number follows
    theirs; a plan Table 1 keeps its own ``table_one`` callout.  When the
    tables cannot be projected the reader shows none, so none is called; the
    projection error is reported where the reader's tables are built.
    """

    try:
        first = 1 + len(_table_one_tables(
            plan=plan, evidence_records=evidence_records, run_dir=run_dir,
            context=context, language=language,
        ))
        declared = _declared_tables(
            plan=plan, evidence_records=evidence_records, run_dir=run_dir,
            context=context, language=language,
        )
        primary = tuple(_primary_contrast_tables(plan, evidence_records, run_dir, context, language))
    except ManuscriptTableProjectionError:
        return ()
    declared_callouts = tuple(
        ReaderTableCallout(
            label=f"Table {number}", caption=table.caption, evidence_id=source.evidence_id,
            subsection=_RESULTS_SUBSECTION_BY_LAYOUT[declaration.body.layout],
        )
        for number, (table, declaration, source, _printed) in enumerate(declared, first)
    )
    return (*declared_callouts, *(
        ReaderTableCallout(f"Table {number}", table.caption, source.evidence_id, primary_result_heading(plan))
        for number, (table, source) in enumerate(primary, first + len(declared))
    ))


def _primary_contrast_tables(plan, records, run_dir, context, language):
    """Project primary effects from current host-registered result sources."""
    current = {record.evidence_id: record for record in records}
    step_ids = {step.step_id for step in plan.steps}
    project = paper_display_text_projector(context, plan.display_labels, language=language, registered_codes=True)
    for record in records:
        if not (record.kind == "statistic" and record.generation_mode == "deterministic_standard"
                and record.produced_by_step in step_ids and record.relative_path.endswith("step_summary.json")):
            continue
        summary = _step_summary(run_dir, record)
        if "reportable_model_contrasts" not in summary:
            try:
                claims = load_registered_scientific_claims(root=run_dir, records=(record,))
            except ValueError as exc:
                raise ManuscriptTableProjectionError("Primary result table claim authority could not be verified") from exc
            rows = tuple(
                (project(claim.exposure), project(claim.outcome), project(claim.estimand),
                 f"{claim.point_estimate:g}", f"{claim.interval_lower:g}", f"{claim.interval_upper:g}")
                for claim in claims
                if claim.analysis_role == "primary" and claim.point_estimate is not None
                and claim.claim_type in {"association", "descriptive_risk_difference", "target_trial_estimate"}
            )
            if rows:
                yield ManuscriptTable(
                    caption="Primary effect estimates",
                    columns=("Exposure contrast", "Outcome", "Effect measure", "Estimate", "Lower limit", "Upper limit"),
                    rows=rows, source_sha256=record.sha256,
                ), record
            continue
        try:
            derive_model_contrast_claim_payloads(summary)
            report = ModelContrastReporting.model_validate(summary["reportable_model_contrasts"])
            points = sorted((item for item in report.contrasts if item.kind == "spline_point"), key=lambda item: item.value)
            for evidence_id in {item.source_evidence_id for item in points}:
                source = current[evidence_id]
                if not any(item.get("evidence_id") == evidence_id and item.get("loaded") is True
                           and item.get("sha256") == source.sha256 for item in summary["input_bindings"]):
                    raise ValueError("Primary contrast source digest differs from the consumed input")
                _verified_bytes(run_dir, source)
        except (KeyError, ValueError) as exc:
            raise ManuscriptTableProjectionError("Primary result table lacks verified model contrast evidence") from exc
        rows = tuple(
            (f"{item.value:g} versus {item.reference:g} {report.exposure_unit}",
             f"{item.estimate:g}", f"{item.lower:g}", f"{item.upper:g}")
            for item in points
        )
        yield ManuscriptTable(
            caption="Primary model exposure contrasts",
            columns=("Exposure contrast", "Adjusted odds ratio", "95% CI lower limit", "95% CI upper limit"),
            rows=rows,
            notes=(project(f"Exposure: {report.exposure}. Outcome: {report.outcome}."),),
            source_sha256=record.sha256,
        ), record


def reader_table_digest(callouts: Sequence[ReaderTableCallout]) -> str:
    """The Writer's list of the declared tables the reader prints, or nothing."""

    if not callouts:
        return ""
    return "\n".join((
        "## reader tables",
        "Writer instruction: the host prints these tables after the manuscript. Call each "
        "table once, by its exact label, in its Results subsection and cite its evidence ID.",
        *(
            f"- {callout.label}: {callout.caption}; subsection={callout.subsection}; "
            f"cite={{evidence:{callout.evidence_id}}}"
            for callout in callouts
        ),
    ))


def _load_verified_table_one_source(
    *,
    spec,
    record: EvidenceRecord,
    run_dir: Path,
) -> list[dict[str, str]]:
    path = verified_run_evidence_path(run_dir, record)
    if path is None or path.suffix.lower() != ".csv":
        raise ManuscriptTableProjectionError("Table 1 source is missing or has drifted")
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            source = list(csv.DictReader(stream))
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ManuscriptTableProjectionError("Table 1 source could not be read") from exc
    if any(not isinstance(value, str) for row in source for value in row.values()):
        raise ManuscriptTableProjectionError("Table 1 CSV row width is invalid")
    expected_digest = table_one_spec_sha256(spec)
    if not source or any(
        row.get("schema_version") != "easyicu.table_one_result/3"
        or row.get("contract_sha256") != expected_digest for row in source
    ):
        raise ManuscriptTableProjectionError("Table 1 result/plan contract mismatch")
    variables = {item.name: item for item in spec.variables}
    if {row.get("variable") for row in source} != set(variables):
        raise ManuscriptTableProjectionError("Table 1 variable roster mismatch")
    return source


def _table_one_tables(
    *,
    plan: AnalysisPlan,
    evidence_records: Sequence[EvidenceRecord],
    run_dir: Path,
    context: ResearchContext | None = None,
    language: str = "en",
    primary_analysis_n: int | None = None,
) -> list[tuple[ManuscriptTable, _PrintedCounts, EvidenceRecord]]:
    """Project the exact Table 1 owner from the current verified record set."""

    lang = normalize_paper_language(language)
    base_labels = _table_one_labels(context, plan.display_labels, language=lang)
    project = paper_table_text_projector(context, plan.display_labels, language=lang)
    tables: list[tuple[ManuscriptTable, _PrintedCounts, EvidenceRecord]] = []
    for step in plan.steps:
        spec = step.table_one_spec
        if spec is None:
            continue
        labels = _registered_event_group_labels(context, base_labels, spec.group_by, language=lang)
        records = [
            record for record in evidence_records
            if record.kind == "table" and record.produced_by_step == step.step_id
            and evidence_artifact_basename_stem(
                Path(record.relative_path), record.evidence_id,
            ) == "table_one"
        ]
        if len(records) != 1:
            raise ManuscriptTableProjectionError(
                f"Table 1 step {step.step_id!r} requires one current registered source"
            )
        record = records[0]
        source = _load_verified_table_one_source(spec=spec, record=record, run_dir=run_dir)
        printed: _PrintedCounts = []
        try:
            columns, rows = _group_columns(labels, spec, source, printed, language=lang)
        except KeyError as exc:
            raise ManuscriptTableProjectionError("Table 1 required source field is missing") from exc
        overall_n = int(Decimal(_same([r for r in source if r["group"] == "Overall"], "denominator_n")))
        landmark_population = _table_one_landmark_population(plan, step, evidence_records, run_dir)
        analysis_n = primary_analysis_n
        source_n = None
        if landmark_population is not None:
            source_n, model_n = landmark_population
            if analysis_n is not None and analysis_n != model_n:
                raise ManuscriptTableProjectionError("Primary analysis denominator disagrees with the model receipt")
            analysis_n = model_n
        source_cohort = overall_n == source_n and overall_n != analysis_n
        if analysis_n is not None and overall_n != analysis_n and not source_cohort:
            raise ManuscriptTablePopulationMismatchError(
                table_one_n=overall_n,
                primary_analysis_n=analysis_n,
                step_id=step.step_id,
            )
        exclusions = {row.get("group_missing_excluded_n", "") for row in source}
        if len(exclusions) != 1 or "" in exclusions:
            raise ManuscriptTableProjectionError("Table 1 grouping exclusions are not explicit")
        excluded_raw = next(iter(exclusions))
        printed.append(("Rows excluded for missing grouping value", "", excluded_raw))
        group_var_label = _group_variable_label(labels, spec.group_by)
        display_levels = [
            _group_header_text(
                labels,
                spec.group_by,
                str(level),
                group_var_label=group_var_label,
                language=lang,
            )
            for level in spec.group_levels
        ]
        if lang == "zh":
            notes = [
                f"分组变量：{group_var_label}。",
                "分类变量百分比以非缺失观测为分母；缺失百分比以 N 为分母。",
                "连续变量汇总遵循批准方案：均数 (标准差)、中位数 [Q1, Q3] 或两者。",
                "标准化均数差（SMD）的符号按比较组减参照组确定。N/A 表示不可用。",
                f"因分组变量缺失排除的行数：{_count(excluded_raw)}。",
            ]
            if len(spec.group_levels) == 2:
                notes.append(
                    f"SMD 参照组：{display_levels[0]}；比较组：{display_levels[1]}。"
                )
            if not spec.p_values_required:
                notes.append("本方案未规划推断性 P 值，读取器亦未额外添加。")
            caption = "基线特征"
        else:
            notes = [
                f"Grouping variable: {group_var_label}.",
                "Categorical percentages use non-missing observations; missing percentages use N.",
                "Numeric summaries follow the approved plan: mean (SD), median [Q1, Q3], or both.",
                "The standardized mean difference (SMD) is signed as comparison minus reference. N/A means unavailable.",
                f"Rows excluded for missing grouping value: {_count(excluded_raw)}.",
            ]
            if len(spec.group_levels) == 2:
                notes.append(f"SMD reference: {display_levels[0]}; comparison: {display_levels[1]}.")
            if not spec.p_values_required:
                notes.append("No inferential P values were planned or added by this reader.")
            caption = "Baseline characteristics"
        if source_cohort:
            overall_label = columns[1]
            columns = (columns[0], "源队列" if lang == "zh" else "Source cohort", *columns[2:])
            printed[:] = [
                (row, columns[1] if column == overall_label else column, value)
                for row, column, value in printed
            ]
            if lang == "zh":
                caption = "源队列的基线特征"
                notes.insert(1, f"本表汇总源队列（n={overall_n:,}）。主模型的完整病例分析样本为 n={analysis_n:,}。")
            else:
                caption = "Baseline characteristics of the source cohort"
                notes.insert(1, f"Columns summarize the source cohort (n={overall_n:,}). "
                                f"The primary model uses the complete-case analysis sample (n={analysis_n:,}).")
        elif analysis_n is not None:
            notes.insert(1, f"各列基于主分析样本（n={overall_n:,}）。" if lang == "zh"
                         else f"Columns summarize the primary analysis sample (n={overall_n:,}).")
        tables.append((ManuscriptTable(
            caption=project(caption),
            columns=tuple(project(column) for column in columns),
            rows=tuple(tuple(project(cell) for cell in row) for row in rows),
            notes=tuple(project(note) for note in notes),
            source_sha256=record.sha256,
            group_variable=spec.group_by,
            registered_display_labels=tuple(dict.fromkeys(
                label for key, label in labels.items()
                if key.startswith(f"{spec.group_by}=") and label != base_labels.get(key)
            )),
            unlabeled_levels=tuple(dict.fromkeys(
                (name, level) for name, level in (
                    *((spec.group_by, str(level)) for level in spec.group_levels),
                    *((variable.name, str(level)) for variable in spec.variables
                      if variable.summary == "count_percent" for level in variable.levels),
                ) if _level_label(labels, name, level) is None
            )),
            categorical_variables=tuple(dict.fromkeys((spec.group_by, *(
                variable.name for variable in spec.variables if variable.summary == "count_percent"
            )))),
        ), [(project(row), project(column), value) for row, column, value in printed], record))
    return tables


def validate_manuscript_exposure_labels(plan: AnalysisPlan, context: ResearchContext | None) -> None:
    """Check signed source definitions before publication of planned displays."""

    for name in sorted(event_grouping_columns(plan.steps)):
        _registered_event_group_labels(context, plan.display_labels, name)


def _table_one_labels(context, display_labels, *, language):
    labels = paper_language_display_labels(context, display_labels, language=language, include_unlabeled=True)
    for variable in getattr(context, "variables", ()):
        unit = (getattr(variable, "unit", None) or "").strip()
        label = labels.get(variable.name, variable.name.replace("_", " "))
        if unit and unit.casefold() not in {"unitless", "dimensionless", "none", "n/a", "1"}:
            suffix = f"({unit})"
            if not label.casefold().endswith(suffix.casefold()):
                labels[variable.name] = f"{label} {suffix}"
    return labels


def _registered_event_group_labels(
    context: ResearchContext | None, labels: Mapping[str, str], group_by: str, *, language="en",
) -> Mapping[str, str]:
    """Check clinical level labels against the source-bound event definition."""

    variable = next((v for v in getattr(context, "variables", ()) if v.name == group_by), None)
    if variable is None or not is_positive_only_event_representative(variable):
        if variable is not None and DEATH_STATUS in {variable.name, variable.source_concept}:
            names = ("无死亡记录", "有死亡记录") if language == "zh" else ("No recorded death", "Recorded death")
            result = dict(labels)
            for key in labels:
                name, separator, level = key.partition("=")
                if name == group_by and separator and (code := _level_code(level)) in {"0", "1"}:
                    result[key] = names[int(code)]
            result.update({f"{group_by}={code}": label for code, label in enumerate(names)})
            return result
        return labels
    source = RegisteredEventGroupLabels.from_variable(variable)
    if source is None:
        raise ManuscriptTableProjectionError("Grouping has no registered exposure definition")

    registered = source.levels
    definition_levels = source.definition_levels
    # Names already used by an executed caption must agree with the exact
    # source. Keep opaque level codes legal and render them with the source term.
    def normalized(text: str) -> str:
        return " ".join(text.split()).rstrip(".").casefold()

    for key, label in labels.items():
        name, separator, level = key.partition("=")
        if name != group_by:
            continue
        if separator:
            code = _level_code(level)
            allowed = (code, registered.get(code, ""), definition_levels.get(code, ""), f"Group {code}")
        else:
            allowed = (source.description, source.term, f"Recorded {source.term} status",
                       source.definition_description, source.definition_term,
                       f"Recorded {source.definition_term} status" if source.definition_term else "")
        if not label or normalized(label) not in {normalized(value) for value in allowed if value}:
            raise ManuscriptTableProjectionError(
                "Grouping label does not match the registered exposure definition"
            )
    result = {**labels, group_by: source.description}
    for code, label in registered.items():
        result[f"{group_by}={code}"] = label
    return result


def project_table_one_with_source_cohort_column(
    *,
    plan: AnalysisPlan,
    analysis_record: EvidenceRecord,
    source_record: EvidenceRecord,
    run_dir: Path,
    primary_analysis_n: int | None = None,
    context: ResearchContext | None = None,
    language: str = "en",
) -> ManuscriptTable:
    """Project primary-analysis Table 1 alongside a separate labelled Source cohort column.

    The source cohort column carries its own denominator and never mixes with
    the primary analysis sample (``Overall`` and group columns).
    """

    lang = normalize_paper_language(language)
    labels = _table_one_labels(context, plan.display_labels, language=lang)
    table_one_steps = [step for step in plan.steps if step.table_one_spec is not None]
    if len(table_one_steps) != 1:
        raise ManuscriptTableProjectionError("Source-cohort comparison requires one Table 1 step")
    step = table_one_steps[0]
    spec = step.table_one_spec
    assert spec is not None
    labels = _registered_event_group_labels(context, labels, spec.group_by, language=lang)

    primary_tables = _table_one_tables(
        plan=plan,
        evidence_records=[analysis_record],
        run_dir=run_dir,
        context=context,
        language=lang,
        primary_analysis_n=primary_analysis_n,
    )
    primary_table = primary_tables[0][0]
    source_rows = _load_verified_table_one_source(
        spec=spec, record=source_record, run_dir=run_dir,
    )
    source_printed: _PrintedCounts = []
    source_columns, source_projected = _group_columns(
        labels, spec, source_rows, source_printed, language=lang,
    )
    if len(source_projected) != len(primary_table.rows):
        raise ManuscriptTableProjectionError(
            "Source cohort Table 1 row structure differs from primary analysis Table 1"
        )
    source_col_label = "源队列" if lang == "zh" else "Source cohort"
    # Insert Source cohort right after Characteristic (index 1) so Overall and
    # group columns remain explicitly the primary analysis sample with their own N.
    merged_columns = (
        primary_table.columns[0],
        source_col_label,
        *primary_table.columns[1:],
    )
    merged_rows: list[tuple[str, ...]] = []
    for primary_row, source_row in zip(primary_table.rows, source_projected):
        if primary_row[0] != source_row[0]:
            raise ManuscriptTableProjectionError(
                "Source cohort Table 1 row labels do not align with primary analysis Table 1"
            )
        merged_rows.append((primary_row[0], source_row[1], *primary_row[1:]))
    extra_note = (
        "“源队列”列单独展示完整源队列分布与分母；“总体”及各分组列仅包含主分析样本。"
        if lang == "zh"
        else "The 'Source cohort' column reports the full source cohort separately with its own denominator; 'Overall' and group columns report only the primary analysis sample."
    )
    return ManuscriptTable(
        caption=primary_table.caption,
        columns=merged_columns,
        rows=tuple(merged_rows),
        notes=(*primary_table.notes, extra_note),
        source_sha256=primary_table.source_sha256,
        group_variable=primary_table.group_variable,
        unlabeled_levels=primary_table.unlabeled_levels,
        registered_display_labels=primary_table.registered_display_labels,
        categorical_variables=primary_table.categorical_variables,
    )


def _verified_bytes(run_dir: Path, record: EvidenceRecord) -> bytes:
    path = verified_run_evidence_path(run_dir, record)
    try:
        payload = None if path is None else path.read_bytes()
    except OSError as exc:
        raise ManuscriptTableProjectionError("A declared table source could not be read") from exc
    if payload is None or hashlib.sha256(payload).hexdigest() != record.sha256:
        raise ManuscriptTableProjectionError("A declared table source is missing or has drifted")
    return payload


def _step_summary(run_dir: Path, record: EvidenceRecord) -> dict:
    try:
        summary = json.loads(_verified_bytes(run_dir, record))
    except ValueError as exc:
        raise ManuscriptTableProjectionError("A step summary is not valid JSON") from exc
    return summary if isinstance(summary, dict) else {}


def _source_rows(run_dir: Path, record: EvidenceRecord) -> list[dict[str, str]]:
    if Path(record.relative_path).suffix.lower() != ".csv":
        raise ManuscriptTableProjectionError("A declared table source is not a CSV product")
    try:
        rows = list(csv.DictReader(_verified_bytes(run_dir, record).decode("utf-8").splitlines()))
    except (UnicodeError, csv.Error) as exc:
        raise ManuscriptTableProjectionError("A declared table source could not be read") from exc
    if not rows or any(
        not isinstance(key, str) or not isinstance(value, str)
        for row in rows for key, value in row.items()
    ):
        raise ManuscriptTableProjectionError("A declared table source has no well-formed rows")
    return rows


def _boolean_binary_index(level: str) -> str | None:
    """Map Python boolean literals ('False'/'True') to binary codes ('0'/'1')."""

    token = str(level or "").strip().casefold()
    if token == "false":
        return "0"
    if token == "true":
        return "1"
    return None


def _group_variable_label(labels: Mapping[str, str], name: str) -> str:
    raw = str(labels.get(name) or "").strip()
    if raw:
        return raw
    return str(name or "").replace("_", " ").strip() or "group"


def _level_label(
    labels_or_plan: AnalysisPlan | Mapping[str, str], name: str, level: str,
) -> str | None:
    """The authorized name for a recorded level of ``name``, as recorded or as
    its code (including boolean-to-0/1 equivalence), if it names one."""

    labels = (
        labels_or_plan.display_labels
        if isinstance(labels_or_plan, AnalysisPlan)
        else labels_or_plan
    )
    code = _level_code(level)
    candidates = [f"{name}={level}", f"{name}={code}"]
    bool_idx = _boolean_binary_index(level)
    if bool_idx is not None:
        candidates.extend(
            [
                f"{name}={'false' if bool_idx == '0' else 'true'}",
                f"{name}={'False' if bool_idx == '0' else 'True'}",
                f"{name}={bool_idx}",
            ]
        )
    for key in candidates:
        value = labels.get(key)
        if value:
            return value
    lowered = {str(k).casefold(): v for k, v in labels.items() if v}
    for key in candidates:
        value = lowered.get(key.casefold())
        if value:
            return value
    return None


def _level_text(
    labels_or_plan: AnalysisPlan | Mapping[str, str], name: str, level: str,
) -> str:
    """A recorded level by its authorized name; an integral number reads as one."""

    labeled = _level_label(labels_or_plan, name, level)
    if labeled:
        return labeled
    bool_idx = _boolean_binary_index(level)
    if bool_idx is not None:
        return f"Group {bool_idx}"
    return _level_code(level)


def _group_header_text(
    labels_or_plan: AnalysisPlan | Mapping[str, str],
    name: str,
    level: str,
    *,
    group_var_label: str,
    language: str = "en",
) -> str:
    """Reader-facing group column header; never emits Python booleans 'False'/'True'."""

    labeled = _level_label(labels_or_plan, name, level)
    if labeled:
        return labeled
    bool_idx = _boolean_binary_index(level)
    if bool_idx is not None:
        lang = normalize_paper_language(language)
        if lang == "zh":
            return f"分组 {bool_idx}（{group_var_label}）"
        return f"Group {bool_idx} ({group_var_label})"
    return _level_code(level)


def _grouped_summary(
    labels: Mapping[str, str],
    body: GroupedSummaryLayout,
    rows,
    printed: _PrintedCounts,
    *,
    language: str = "en",
):
    lang = normalize_paper_language(language)
    groups = body.groups
    group_labels = {
        group.prefix: (
            _level_label(labels, body.group_variable, group.level or group.label)
            if body.group_variable else None
        ) or group.label
        for group in groups
    }
    # One group describes a whole population: there is no difference to show.
    compared = len(groups) > 1
    blank = ("",) if compared else ()
    columns = (
        "特征" if lang == "zh" else "Characteristic",
        *(f"{group_labels[group.prefix]} (n = {group.n})" for group in groups),
        *(("SMD",) if compared else ()),
    )
    printed.extend(("n", group_labels[group.prefix], str(group.n)) for group in groups)
    projected: list[tuple[str, ...]] = []
    opened: set[str] = set()
    for row in rows:
        name = row["variable"]
        label = labels.get(name) or name.replace("_", " ")
        smd = (_number(row["standardized_mean_difference"], 3),) if compared else ()
        if row["summary_type"] == "categorical_n_percent":
            if name not in opened:
                suffix = "，n (%)" if lang == "zh" else ", n (%)"
                projected.append((f"{label}{suffix}", *("" for _ in groups), *blank))
                opened.add(name)
            level = _level_text(labels, name, row["level"])
            projected.append((
                "  " + level,
                *(_count_percent(row[f"{g.prefix}_n"], row[f"{g.prefix}_percent"]) for g in groups),
                *smd,
            ))
            printed.extend((f"{label}: {level}", group_labels[g.prefix], row[f"{g.prefix}_n"]) for g in groups)
        elif row["summary_type"] == "continuous_mean_sd":
            mean_suffix = "，均数 (标准差)" if lang == "zh" else ", mean (SD)"
            projected.append((
                f"{label}{mean_suffix}",
                *(f"{_number(row[f'{g.prefix}_mean'])} ({_number(row[f'{g.prefix}_sd'])})" for g in groups),
                *smd,
            ))
            projected.append((
                "  中位数 [Q1, Q3]" if lang == "zh" else "  Median [Q1, Q3]",
                *(
                    f"{_number(row[f'{g.prefix}_median'])} "
                    f"[{_number(row[f'{g.prefix}_q1'])}, {_number(row[f'{g.prefix}_q3'])}]"
                    for g in groups
                ),
                *blank,
            ))
        else:
            raise ManuscriptTableProjectionError("A declared summary row has an unknown summary type")
    if body.events_label is not None:
        projected.append((
            body.events_label,
            *(_count_percent(str(group.events), repr(group.events_percent)) for group in groups),
            *blank,
        ))
        printed.extend((body.events_label, group_labels[group.prefix], str(group.events)) for group in groups)
    return columns, projected


def _stage_flow(body: StageFlowLayout, rows, printed: _PrintedCounts, *, language: str = "en"):
    lang = normalize_paper_language(language)
    try:
        ordered = sorted(rows, key=lambda row: int(row["stage_order"]))
    except ValueError as exc:
        raise ManuscriptTableProjectionError("A declared stage order is not an integer") from exc
    if [int(row["stage_order"]) for row in ordered] != list(range(1, len(ordered) + 1)):
        raise ManuscriptTableProjectionError("Declared stages are not consecutive")
    projected = []
    for index, row in enumerate(ordered):
        label = body.stage_labels.get(row["stage"])
        if label is None:
            raise ManuscriptTableProjectionError("A recorded stage has no declared reader label")
        excluded = "" if index == 0 else _count(row["excluded_since_prior_stage"])
        projected.append((label, _count(row["count"]), excluded))
        printed.append((label, "Records", row["count"]))
        if index:
            printed.append((label, "Excluded", row["excluded_since_prior_stage"]))
    headers = ("阶段", "记录数", "排除数") if lang == "zh" else ("Stage", "Records", "Excluded")
    return headers, projected


def _protocol_rows(body: ProtocolRowsLayout, rows, *, language: str = "en"):
    """The protocol's elements as recorded; it prints no count."""

    lang = normalize_paper_language(language)
    if [row["item"] for row in rows] != list(body.item_labels):
        raise ManuscriptTableProjectionError(
            "Recorded protocol items differ from their declared labels"
        )
    projected = []
    for row in rows:
        text = " ".join(str(row["specification"]).split())
        if row["item"] in {"variance_estimator", "variance_method"}:
            text = VARIANCE_ESTIMATOR_DISPLAY_NAMES.get(text, text)
        if not text or _MARKUP_CHARACTERS.intersection(text):
            raise ManuscriptTableProjectionError("A recorded protocol specification is not reader text")
        projected.append((body.item_labels[row["item"]], text))
    headers = ("方案要素", "具体设定") if lang == "zh" else ("Protocol element", "Specification")
    return headers, projected


def _declared_table(
    labels: Mapping[str, str],
    declaration: ManuscriptTableDeclaration,
    source: EvidenceRecord,
    run_dir: Path,
    *,
    language: str = "en",
    project_text: Callable[[str], str],
) -> tuple[ManuscriptTable, _PrintedCounts]:
    lang = normalize_paper_language(language)
    rows = _source_rows(run_dir, source)
    printed: _PrintedCounts = []
    group_variable = None
    categorical_variables: tuple[str, ...] = ()
    unlabeled_levels: tuple[tuple[str, str], ...] = ()
    try:
        if isinstance(declaration.body, GroupedSummaryLayout):
            group_variable = declaration.body.group_variable
            categorical_levels = [
                (row["variable"], row["level"]) for row in rows
                if row["summary_type"] == "categorical_n_percent"
            ]
            categorical_variables = tuple(dict.fromkeys(
                name for name in (group_variable, *(variable for variable, _ in categorical_levels)) if name
            ))
            if group_variable:
                categorical_levels.extend(
                    (group_variable, group.level) for group in declaration.body.groups
                    if group.level is not None and group.label.casefold() in {
                        group.level.casefold(), f"group {group.level.casefold()}",
                    }
                )
            unlabeled_levels = tuple(dict.fromkeys(
                (variable, level) for variable, level in categorical_levels
                if _level_label(labels, variable, level) is None
            ))
            columns, projected = _grouped_summary(
                labels, declaration.body, rows, printed, language=lang,
            )
        elif isinstance(declaration.body, ProtocolRowsLayout):
            columns, projected = _protocol_rows(declaration.body, rows, language=lang)
        else:
            columns, projected = _stage_flow(declaration.body, rows, printed, language=lang)
    except KeyError as exc:
        raise ManuscriptTableProjectionError("A declared table source lacks a required field") from exc
    return ManuscriptTable(
        caption=project_text(declaration.caption),
        columns=tuple(project_text(column) for column in columns),
        rows=tuple(tuple(project_text(cell) for cell in row) for row in projected),
        notes=tuple(project_text(note) for note in declaration.notes),
        source_sha256=source.sha256,
        group_variable=group_variable,
        unlabeled_levels=unlabeled_levels,
        categorical_variables=categorical_variables,
    ), [(project_text(row), project_text(column), value) for row, column, value in printed]


def _declared_tables(
    *,
    plan: AnalysisPlan,
    evidence_records: Sequence[EvidenceRecord],
    run_dir: Path,
    context: ResearchContext | None = None,
    language: str = "en",
) -> list[tuple[ManuscriptTable, ManuscriptTableDeclaration, EvidenceRecord, _PrintedCounts]]:
    """Project each reader table a plan step's signed owner declared, in plan order."""

    lang = normalize_paper_language(language)
    labels = paper_language_display_labels(
        context, plan.display_labels, language=lang, include_unlabeled=True,
    )
    project_text = paper_table_text_projector(context, plan.display_labels, language=lang)
    tables: list[tuple[ManuscriptTable, ManuscriptTableDeclaration, EvidenceRecord, _PrintedCounts]] = []
    for step in plan.steps:
        summaries = [
            _step_summary(run_dir, record) for record in evidence_records
            if record.kind == "statistic"
            and record.generation_mode == "deterministic_standard"
            and record.produced_by_step == step.step_id
            and Path(record.relative_path).name.endswith("step_summary.json")
        ]
        declaring = [summary for summary in summaries if summary.get(MANUSCRIPT_TABLES_KEY) is not None]
        if not declaring:
            continue
        # Read without its step ledger, a store also keeps a re-executed
        # step's earlier summary, and which one is current is unknown.
        if len(summaries) > 1:
            raise ManuscriptTableProjectionError(
                f"Step {step.step_id!r} declares reader tables but has more than one step summary"
            )
        summary = declaring[0]
        raw = summary[MANUSCRIPT_TABLES_KEY]
        try:
            declarations = validate_manuscript_table_declarations(raw)
        except ValueError as exc:
            raise ManuscriptTableProjectionError("A declared reader table is malformed") from exc
        output_files = summary.get("output_files")
        for declaration in declarations:
            filename = output_files.get(declaration.product) if isinstance(output_files, dict) else None
            if not isinstance(filename, str):
                raise ManuscriptTableProjectionError("A declared reader table is not an output of its step")
            sources = [
                record for record in evidence_records
                if record.kind == "table" and record.produced_by_step == step.step_id
                and evidence_artifact_basename_stem(
                    Path(record.relative_path), record.evidence_id,
                ) == Path(filename).stem
            ]
            if len(sources) != 1:
                raise ManuscriptTableProjectionError(
                    f"Declared table {declaration.product!r} requires one current registered source"
                )
            table, printed = _declared_table(
                labels, declaration, sources[0], run_dir, language=lang, project_text=project_text,
            )
            tables.append((table, declaration, sources[0], printed))
    return tables
