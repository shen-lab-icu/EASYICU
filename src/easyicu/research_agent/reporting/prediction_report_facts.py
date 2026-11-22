"""Reader facts from the registered static prediction performance products."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import math
from pathlib import Path
import re

from ..authority.evidence_store import evidence_artifact_basename_stem
from ..authority.numeric_claim_identity import NumericClaim
from ..authority.runtime_artifacts import current_successful_step_records, verified_run_evidence_path
from ..contracts.prediction_execution import (
    PREDICTION_MODEL_ANALYSIS_KIND,
    PREDICTION_PERFORMANCE_PRODUCT,
)
from ..methods.auc_interval import CLUSTER_BOOTSTRAP_METHOD, DELONG_METHOD
from ..schema import EvidenceRecord
from .cohort_and_diagnostic_facts import _format_reader_number
from .manuscript_provenance import verified_evidence_json
from .report_fact import DescriptiveReportFact

_METRICS = {
    "auroc": ("the area under the receiver operating characteristic curve (AUROC)", 0, 1),
    "average_precision": ("average precision", 0, 1),
    "brier_score": ("the Brier score", 0, 1),
    "calibration_intercept": ("the calibration intercept", -math.inf, math.inf),
    "calibration_slope": ("the calibration slope", -math.inf, math.inf),
}
_COUNT_FIELDS = {"validation_n", "validation_event_n", "repeated_split_n"}
_RATE_FIELDS = {"auroc_ci_low", "auroc_ci_high", "validation_event_rate",
                "repeated_split_auroc_mean", "repeated_split_auroc_sd", "validation_fraction"}
_CI_METHODS = {
    CLUSTER_BOOTSTRAP_METHOD: "outcome-stratified patient bootstrap",
    DELONG_METHOD: "logit-transformed DeLong interval",
}
COMPLETE_CASE_HEADING = "Complete-case sensitivity analysis"


def ensure_prediction_result_headings(manuscript, facts):
    headings = tuple(dict.fromkeys(
        fact.subsection for fact in facts
        if fact.product_id == PREDICTION_PERFORMANCE_PRODUCT and "Results" in fact.required_result_sections
    ))
    if not headings:
        return manuscript
    match = re.search(r"(?ms)^## Results[ \t]*\n(?P<body>.*?)(?=^## |\Z)", manuscript)
    if match is None:
        return manuscript
    body = match["body"]
    existing = set(re.findall(r"(?m)^### (.+?)[ \t]*$", body))
    if COMPLETE_CASE_HEADING in headings and COMPLETE_CASE_HEADING not in existing:
        body = re.sub(r"(?mi)^### (?:complete[ -]case)(?: (?:refit|sensitivity|analysis))*[ \t]*$",
                      f"### {COMPLETE_CASE_HEADING}", body, count=1)
        existing = set(re.findall(r"(?m)^### (.+?)[ \t]*$", body))
    added = "".join(f"\n\n### {heading}" for heading in headings if heading not in existing)
    replacement = body.rstrip() + added + "\n\n"
    return manuscript[:match.start("body")] + replacement + manuscript[match.end("body"):]


@dataclass(frozen=True)
class _PredictionOutput:
    step_id: str
    table: EvidenceRecord
    summary_record: EvidenceRecord
    summary: dict
    row: dict
    active_ids: tuple[str, ...]


def _registered_prediction_outputs(evidence, records):
    for step in current_successful_step_records(records or ()):
        if step.get("step_summary", {}).get("deterministic_standard_analysis") != PREDICTION_MODEL_ANALYSIS_KIND:
            continue
        step_id = step["step_id"]
        active_ids = tuple(step.get("evidence_ids") or ())
        summary_id = step.get("step_summary_evidence_id")
        summary_record = evidence.get(summary_id) if summary_id in active_ids else None
        if summary_record is None or summary_record.kind != "statistic" or summary_record.produced_by_step != step_id:
            continue
        try:
            summary = verified_evidence_json(evidence, summary_id, exact_evidence_id=True)
        except RuntimeError:
            continue
        if summary.get("deterministic_standard_analysis") != PREDICTION_MODEL_ANALYSIS_KIND:
            continue
        outputs = summary.get("output_files")
        filename = outputs.get(PREDICTION_PERFORMANCE_PRODUCT) if isinstance(outputs, dict) else None
        if not isinstance(filename, str) or Path(filename).suffix != ".csv":
            continue
        tables = [
            record for record in evidence.records()
            if record.kind == "table" and record.produced_by_step == step_id
            and record.evidence_id in active_ids and record.generation_mode == "deterministic_standard"
            and evidence_artifact_basename_stem(Path(record.relative_path), record.evidence_id) == Path(filename).stem
        ]
        if len(tables) != 1:
            continue
        table = tables[0]
        path = verified_run_evidence_path(evidence.root, table)
        if path is None:
            continue
        try:
            payload = path.read_bytes()
            if sha256(payload).hexdigest() != table.sha256:
                continue
            reader = csv.DictReader(io.StringIO(payload.decode("utf-8"), newline=""))
            fields = reader.fieldnames or ()
            if len(fields) != len(set(fields)) or not _METRICS.keys() & set(fields):
                continue
            row = next(reader, None)
            if not row or None in row or next(reader, None) is not None:
                continue
        except (OSError, UnicodeError, csv.Error):
            continue
        yield _PredictionOutput(step_id, table, summary_record, summary, row, active_ids)


def _primary_output(evidence, records, plan):
    primary_steps = {
        step.step_id for step in getattr(plan, "steps", ()) if step.planned_analysis_role == "primary"
    }
    outputs = [
        output for output in _registered_prediction_outputs(evidence, records)
        if not primary_steps or output.step_id in primary_steps
    ]
    return outputs[0] if len(outputs) == 1 else None


def _value(row, field):
    _, lower, upper = _METRICS.get(field, ("", 0, math.inf if field in _COUNT_FIELDS else 1))
    raw = row.get(field)
    if isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(value) or not lower <= value <= upper:
        return None
    if field in _COUNT_FIELDS and not value.is_integer():
        return None
    return value


def _case_failed(row):
    return any(row.get(key) == "not_estimable" for key in ("status", "estimability_status"))


def _auc_text(row):
    auc = _value(row, "auroc")
    if auc is None:
        return None, (), None
    text = _format_reader_number(auc)
    fields = ("auroc",)
    low, high = (_value(row, field) for field in ("auroc_ci_low", "auroc_ci_high"))
    method = str(row.get("auroc_ci_method") or "")
    pooled = method.startswith("Rubin_logit_") and method.endswith("_within_imputation")
    base_method = method.removeprefix("Rubin_logit_").removesuffix("_within_imputation") if pooled else method
    interval_method = _CI_METHODS.get(base_method)
    if low is not None and high is not None and low <= high:
        # The registered method encodes the level. An older row may have bounds
        # without a level, in which case the caption makes no level assumption.
        level = "95% " if interval_method else ""
        text += f" ({level}CI {_format_reader_number(low)} to {_format_reader_number(high)})"
        fields += ("auroc_ci_low", "auroc_ci_high")
    else:
        interval_method = None
    if pooled and interval_method:
        interval_method = f"Rubin pooling with within-imputation {interval_method}"
    return text, fields, interval_method


def _auc_interpretation(row, has_interval):
    if has_interval:
        low, high = (_value(row, field) for field in ("auroc_ci_low", "auroc_ci_high"))
        if low > 0.5:
            return "The model ranked stays with the outcome above stays without it more often than chance in held-out validation"
        if high < 0.5:
            return "In held-out validation, the model ranked stays without the outcome above stays with it more often than chance"
        return "The held-out AUROC interval was compatible with chance-level ranking in this cohort"
    return (
        "The held-out AUROC describes how the model ranked stays with the outcome relative to "
        "stays without it within the study cohort"
    )


def _case_results(output):
    results = output.summary.get("prediction_robustness_results") or ()
    has_explicit_refit = False
    for index, row in enumerate(results):
        if (isinstance(row, dict) and row.get("analysis") == "complete_case_refit_same_patient_split"
                and row.get("predictors") == output.summary.get("predictor_roster")):
            has_explicit_refit = True
            yield f"prediction_robustness_results[{index}]", row
    sensitivity = (output.summary.get("data_preparation") or {}).get("sensitivity") or {}
    if sensitivity.get("strategy") == "complete_case" and not has_explicit_refit:
        yield "data_preparation.sensitivity", sensitivity


def _complete_case_facts(output, make_fact):
    candidates = tuple(_case_results(output))
    if len(candidates) != 1:
        return
    prefix, row = candidates[0]
    auc, fields, method = _auc_text(row)
    text = None
    if _case_failed(row):
        text = "The registered complete-case refit was not estimable"
        fields = ("status",)
    elif auc is not None:
        text = f"The complete-case refit on the same patient split had a validation AUROC of {auc}"
        if method:
            text += f" using {method}"
        n = _value(row, "validation_n")
        if n:
            text += f" across {_format_reader_number(n)} validation stays"
            fields += ("validation_n",)
    if text is not None:
        yield make_fact(
            text, tuple(f"{prefix}.{field}" for field in fields),
            heading=COMPLETE_CASE_HEADING, source=output.summary_record,
        )


def prediction_performance_report_facts(evidence, records, *, subsection, plan=None):
    output = _primary_output(evidence, records, plan)
    if output is None:
        return ()
    row = output.row
    abstract_required = any(key in row for key in ("auroc_ci_low", "auroc_ci_high", "validation_n"))

    def fact(text, fields, *, heading=subsection, sections=("Results",), source=output.table):
        return DescriptiveReportFact(
            subsection=heading, text=text, evidence_id=source.evidence_id, source_sha256=source.sha256,
            source_fields=fields, required_result_sections=sections, step_id=output.step_id,
            product_id=PREDICTION_PERFORMANCE_PRODUCT,
        )

    facts = []
    auc, fields, method = _auc_text(row)
    if auc is not None:
        text = f"In the held-out evaluation, {_METRICS['auroc'][0]} was {auc}"
        if method:
            text += f" using {method}"
        facts.append(fact(text, fields, sections=("Abstract", "Results") if abstract_required else ("Results",)))
        if abstract_required:
            facts.append(fact(
                _auc_interpretation(row, "auroc_ci_low" in fields), fields, sections=("Abstract Conclusions",),
            ))
    for field, (label, _, _) in _METRICS.items():
        if field != "auroc" and (value := _value(row, field)) is not None:
            facts.append(fact(f"In the held-out evaluation, {label} was {_format_reader_number(value)}", (field,)))
    n, events, rate = (_value(row, field) for field in ("validation_n", "validation_event_n", "validation_event_rate"))
    if n and events is not None and events <= n:
        text = f"In the validation set, {int(events):,} of {int(n):,} stays had the outcome"
        fields = ("validation_event_n", "validation_n")
        if rate is not None and math.isclose(rate, events / n, abs_tol=1e-9):
            text += f" ({_format_reader_number(100 * rate)}%)"
            fields += ("validation_event_rate",)
        facts.append(fact(text, fields, sections=("Abstract", "Results")))
    fields = ("repeated_split_n", "repeated_split_auroc_mean", "repeated_split_auroc_sd")
    repeats, mean, sd = (_value(row, field) for field in fields)
    if repeats and repeats > 1 and mean is not None and sd is not None:
        facts.append(fact(
            f"Across {int(repeats):,} repeated patient-grouped splits, the mean validation AUROC "
            f"was {_format_reader_number(mean)} (standard deviation {_format_reader_number(sd)})", fields,
        ))
    facts.extend(_complete_case_facts(output, fact))
    return tuple(facts)


def prediction_performance_numeric_claims(evidence, records):
    claims = []
    for output in _registered_prediction_outputs(evidence, records):
        sources = [(output.table, "", output.row, (*_METRICS, *sorted(_COUNT_FIELDS | _RATE_FIELDS)))]
        sources.extend(
            (output.summary_record, f"{prefix}.", row, ("auroc", "auroc_ci_low", "auroc_ci_high", "validation_n"))
            for prefix, row in _case_results(output) if not _case_failed(row)
        )
        for source, prefix, row, fields in sources:
            for field in fields:
                if (value := _value(row, field)) is not None:
                    claims.append(NumericClaim(
                        value=str(row[field]), canonical=value, evidence_id=source.evidence_id,
                        step_id=output.step_id, source_field=f"{prefix}{field}",
                    ))
    return claims
