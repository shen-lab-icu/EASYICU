"""Reader facts from registered aggregate static prediction products."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import math
from pathlib import Path
import re

from ..audits.manuscript_claims import (
    MetricDirection, PredictionMetricId, audit_calibration_directions,
    audit_manuscript_numeric_claims, calibration_direction,
)
from ..authority.evidence_store import evidence_artifact_basename_stem
from ..authority.numeric_claim_identity import NumericClaim
from ..authority.runtime_artifacts import current_successful_step_records, verified_run_evidence_path
from ..contracts.manuscript_result_structure import RESULT_HEADINGS_BY_ROLE
from ..contracts.prediction_execution import (
    PREDICTION_CALIBRATION_PRODUCT,
    PREDICTION_CLINICAL_UTILITY_PRODUCT,
    PREDICTION_INTERNAL_VALIDATION_PRODUCT,
    PREDICTION_MODEL_ANALYSIS_KIND,
    PREDICTION_PERFORMANCE_PRODUCT,
    PREDICTION_PRIMARY_ACTION,
    PREDICTION_SCORES_PRODUCT,
    STATIC_PREDICTION_ACTION_OUTPUTS,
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
_SECONDARY_BOUNDS = {
    "bootstrap_auroc_corrected": (-math.inf, math.inf),
    "net_benefit_model": (-math.inf, 1),
}
_CI_METHODS = {
    CLUSTER_BOOTSTRAP_METHOD: "outcome-stratified patient bootstrap",
    DELONG_METHOD: "logit-transformed DeLong interval",
}
COMPLETE_CASE_HEADING = "Complete-case sensitivity analysis"
_SECONDARY_PRODUCTS = {
    products[0]: action for action, products in STATIC_PREDICTION_ACTION_OUTPUTS.items()
    if products[0] in {PREDICTION_CALIBRATION_PRODUCT, PREDICTION_CLINICAL_UTILITY_PRODUCT,
                       PREDICTION_INTERNAL_VALIDATION_PRODUCT}
}


def ensure_prediction_result_headings(manuscript, facts):
    headings = tuple(dict.fromkeys(
        fact.subsection for fact in facts
        if (fact.product_id == PREDICTION_PERFORMANCE_PRODUCT or fact.product_id in _SECONDARY_PRODUCTS)
        and "Results" in fact.required_result_sections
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
    rows: tuple[dict, ...]
    active_ids: tuple[str, ...]

    @property
    def row(self):
        return self.rows[0]


def _verified_aggregate_rows(evidence, table):
    path = verified_run_evidence_path(evidence.root, table)
    if path is None:
        return ()
    try:
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != table.sha256:
            return ()
        reader = csv.DictReader(io.StringIO(payload.decode("utf-8"), newline=""))
        fields = reader.fieldnames or ()
        if len(fields) != len(set(fields)):
            return ()
        rows = tuple(reader)
        return rows if all(None not in row for row in rows) else ()
    except (OSError, UnicodeError, csv.Error):
        return ()


def _registered_prediction_outputs(evidence, records, *, products=(PREDICTION_PERFORMANCE_PRODUCT,)):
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
        if not isinstance(outputs, dict):
            continue
        for product in products:
            action = _SECONDARY_PRODUCTS.get(product)
            if action is not None and (
                summary.get("status") != "ok"
                or summary.get("method") != f"deterministic_{action.replace('.', '_')}"
            ):
                continue
            filename = outputs.get(product)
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
            rows = _verified_aggregate_rows(evidence, table)
            if rows:
                yield product, _PredictionOutput(step_id, table, summary_record, summary, rows, active_ids)


def _primary_outputs(evidence, records):
    for _, output in _registered_prediction_outputs(evidence, records):
        if len(output.rows) == 1 and _METRICS.keys() & output.row.keys():
            yield output


def _primary_output(evidence, records, plan):
    primary_steps = {
        step.step_id for step in getattr(plan, "steps", ()) if step.planned_analysis_role == "primary"
    }
    outputs = [
        output for output in _primary_outputs(evidence, records)
        if not primary_steps or output.step_id in primary_steps
    ]
    return outputs[0] if len(outputs) == 1 else None


def planned_prediction_steps(plan):
    return {
        step.step_id: step for step in getattr(plan, "steps", ())
        if step.scientific_action_id in STATIC_PREDICTION_ACTION_OUTPUTS
        or PREDICTION_PERFORMANCE_PRODUCT in step.expected_outputs
    }


def planned_prediction_metric_tables(evidence, records, steps):
    tables = {}
    products = (PREDICTION_PERFORMANCE_PRODUCT, *_SECONDARY_PRODUCTS)
    for product, output in _registered_prediction_outputs(evidence, records, products=products):
        step = steps.get(output.step_id)
        if step is not None and product in step.expected_outputs:
            tables.setdefault(output.step_id, set()).add(output.table.evidence_id)
    return tables


def planned_prediction_metric_owner(owners, steps, tables):
    """Prefer primary performance, then the sole registering prediction step."""
    primary = {
        evidence_id: step_id for evidence_id, step_id in owners.items()
        if step_id in steps and steps[step_id].planned_analysis_role == "primary"
        and (steps[step_id].scientific_action_id == PREDICTION_PRIMARY_ACTION
             or PREDICTION_PERFORMANCE_PRODUCT in steps[step_id].expected_outputs)
    }
    for candidates in (primary, owners):
        registering_steps = set(candidates.values())
        if len(registering_steps) != 1:
            continue
        step_id = next(iter(registering_steps))
        preferred = candidates.keys() & tables.get(step_id, set())
        if len(preferred) == 1:
            return next(iter(preferred))
        if len(candidates) == 1:
            return next(iter(candidates))
    return None


def _value(row, field):
    lower, upper = _SECONDARY_BOUNDS.get(field, (0, math.inf if field in _COUNT_FIELDS else 1))
    _, lower, upper = _METRICS.get(field, ("", lower, upper))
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


def _calibration_interpretation(metric: PredictionMetricId, value: float) -> str:
    slope = metric is PredictionMetricId.CALIBRATION_SLOPE
    direction = calibration_direction(metric, value)
    relation = "close to" if direction is MetricDirection.CLOSE else direction.value
    reference = "one" if slope else "zero"
    interpretation = f"{_METRICS[metric.value][0].capitalize()} was {relation} the ideal value of {reference}"
    if slope and direction is MetricDirection.BELOW:
        interpretation += ", consistent with overfitting"
    return interpretation


def prediction_conclusion(evidence, records, plan, reported, claim_labels):
    """Interpret only primary metrics already carried into Results."""
    if getattr(plan, "analysis_type", None) != "prediction_model" or not reported:
        return ""
    output = _primary_output(evidence, records, plan)
    if output is None:
        return ""
    fields = {field for fact in reported if fact.evidence_id == output.table.evidence_id
              for field in fact.source_fields}
    if not fields & _METRICS.keys():
        return ""

    name = getattr(plan.endpoint, "name", "")
    label = claim_labels.get(name, name.replace("_", " "))
    outcome = label if re.fullmatch(r"[A-Za-z][A-Za-z '\-]*", label) else "the prespecified outcome"
    row = output.row
    observations = [f"The model predicted {outcome} in a held-out evaluation within the study cohort"]
    if "auroc" in fields:
        observations.append(_auc_interpretation(row, {"auroc_ci_low", "auroc_ci_high"} <= fields))
    elif "average_precision" in fields:
        observations.append("Average precision summarized how the model ranked stays with the outcome")
    for metric in (PredictionMetricId.CALIBRATION_SLOPE, PredictionMetricId.CALIBRATION_INTERCEPT):
        if metric.value in fields and (value := _value(row, metric.value)) is not None:
            observations.append(_calibration_interpretation(metric, value))
    if "brier_score" in fields:
        observations.append("The Brier score summarized prediction error in the same evaluation")
    citation = f"{{evidence:{output.table.evidence_id}}}"
    return " ".join(f"{sentence} {citation}." for sentence in observations) + " Independent validation is required."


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
    for output in _primary_outputs(evidence, records):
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
    for _, output, _, coordinates in _secondary_results(evidence, records):
        for index, field in coordinates:
            value = output.rows[index][field]
            claims.append(NumericClaim(
                value=value, canonical=float(value), evidence_id=output.table.evidence_id,
                step_id=output.step_id, source_field=f"rows[{index}].{field}",
            ))
    return claims


def audit_registered_manuscript_numeric_claims(manuscript, evidence, records):
    claims = prediction_performance_numeric_claims(evidence, records)
    findings = audit_manuscript_numeric_claims(manuscript, per_step_records=records, prediction_claims=claims)
    if claims:
        paths = {record.relative_path: record.evidence_id for record in evidence.records()}
        findings.extend(audit_calibration_directions(manuscript, claims, evidence_by_path=paths))
    return findings


def _calibration_result(rows, *, already_reported=None):
    summaries = [(index, row) for index, row in enumerate(rows) if row.get("row_role") == "summary"]
    if len(summaries) != 1:
        return None
    index, row = summaries[0]
    fields = ("brier_score", "calibration_intercept", "calibration_slope")
    values = {}
    for field in fields:
        value = _value(row, field)
        if value is None:
            continue
        display = _format_reader_number(value)
        prior = _value(already_reported, field) if already_reported is not None else None
        # The downstream table re-evaluates serialized scores. Floating-point
        # differences can leave the same value at manuscript precision.
        if prior is None or display != _format_reader_number(prior):
            values[field] = display
    if not values:
        return None
    clauses = [f"{_METRICS[field][0]} was {display}" for field, display in values.items()]
    return "In the held-out calibration assessment, " + ", and ".join(clauses), tuple(
        (index, field) for field in values
    )


def _validation_result(rows):
    if len(rows) != 1 or (auc := _value(rows[0], "auroc")) is None:
        return None
    text = f"Internal validation yielded a held-out AUROC of {_format_reader_number(auc)}"
    fields = ((0, "auroc"),)
    corrected = _value(rows[0], "bootstrap_auroc_corrected")
    if corrected is not None:
        text += (f", and the bootstrap optimism-corrected AUROC was {_format_reader_number(corrected)} "
                 "in the development partition")
        fields += ((0, "bootstrap_auroc_corrected"),)
    return text, fields


def _decision_curve_result(rows):
    benefit = [_value(row, "net_benefit_model") for row in rows]
    thresholds = [_value(row, "threshold") for row in rows]
    if any(value is None for value in benefit) or any(value is None or not 0 < value < 1 for value in thresholds):
        return None
    low = min(range(len(rows)), key=benefit.__getitem__)
    high = max(range(len(rows)), key=benefit.__getitem__)
    if low == high:
        return (f"Model net benefit was {_format_reader_number(benefit[low])} at the evaluated decision thresholds",
                ((low, "net_benefit_model"),))
    return (f"Across the evaluated decision thresholds, model net benefit ranged from "
            f"{_format_reader_number(benefit[low])} to {_format_reader_number(benefit[high])}",
            ((low, "net_benefit_model"), (high, "net_benefit_model")))


_SECONDARY_RESULT_RENDERERS = {
    PREDICTION_CALIBRATION_PRODUCT: _calibration_result,
    PREDICTION_INTERNAL_VALIDATION_PRODUCT: _validation_result,
    PREDICTION_CLINICAL_UTILITY_PRODUCT: _decision_curve_result,
}


def _secondary_results(evidence, records):
    for product, output in _registered_prediction_outputs(evidence, records, products=_SECONDARY_PRODUCTS):
        result = _SECONDARY_RESULT_RENDERERS[product](output.rows)
        if result is not None:
            text, coordinates = result
            yield product, output, text, coordinates


def _shares_primary_evaluation(output, primary, evidence):
    """Require the secondary step's recorded input to identify the primary evaluation."""
    if primary is None:
        return False
    bound = {
        (item.get("input_key"), item.get("evidence_id"), item.get("sha256"))
        for item in output.summary.get("input_bindings", ()) if isinstance(item, dict) and item.get("loaded") is True
    }
    if (PREDICTION_PERFORMANCE_PRODUCT, primary.table.evidence_id, primary.table.sha256) in bound:
        return True
    scores = primary.summary["output_files"].get(PREDICTION_SCORES_PRODUCT)
    if not isinstance(scores, str):
        return False
    # Compare the verified registration coordinates. The score file contains
    # row-level data and is unnecessary for this prose projection.
    return any(
        record.kind == "table" and record.evidence_id in primary.active_ids
        and record.produced_by_step == primary.step_id
        and evidence_artifact_basename_stem(Path(record.relative_path), record.evidence_id) == Path(scores).stem
        and (PREDICTION_SCORES_PRODUCT, record.evidence_id, record.sha256) in bound
        for record in evidence.records()
    )


def prediction_secondary_report_facts(evidence, records, *, plan):
    """Project only current, registered results of typed secondary or sensitivity steps."""
    steps = {step.step_id: step for step in getattr(plan, "steps", ())
             if step.planned_analysis_role in RESULT_HEADINGS_BY_ROLE}
    if not steps:
        return ()
    primary = _primary_output(evidence, records, plan)
    facts = []
    for product, output, text, coordinates in _secondary_results(evidence, records):
        step = steps.get(output.step_id)
        if (step is None or step.scientific_action_id != _SECONDARY_PRODUCTS[product]
                or tuple(step.expected_outputs) != (product,)):
            continue
        if product == PREDICTION_CALIBRATION_PRODUCT and _shares_primary_evaluation(output, primary, evidence):
            distinct = _calibration_result(output.rows, already_reported=primary.row)
            if distinct is None:
                continue
            text, coordinates = distinct
        facts.append(DescriptiveReportFact(
            subsection=RESULT_HEADINGS_BY_ROLE[step.planned_analysis_role], text=text,
            evidence_id=output.table.evidence_id, source_sha256=output.table.sha256,
            source_fields=tuple(f"rows[{index}].{field}" for index, field in coordinates),
            required_result_sections=("Results",), step_id=output.step_id, product_id=product,
        ))
    return tuple(facts)
