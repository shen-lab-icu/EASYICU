"""Reader facts and their numeric authority from the registered performance table."""

from __future__ import annotations

import csv
from hashlib import sha256
import io
import math
from pathlib import Path

from ..authority.evidence_store import evidence_artifact_basename_stem
from ..authority.numeric_claim_identity import NumericClaim
from ..authority.runtime_artifacts import current_successful_step_records, verified_run_evidence_path
from ..contracts.prediction_execution import (
    PREDICTION_MODEL_ANALYSIS_KIND,
    PREDICTION_PERFORMANCE_PRODUCT,
)
from .cohort_and_diagnostic_facts import _format_reader_number
from .manuscript_provenance import verified_evidence_json
from .report_fact import DescriptiveReportFact

# The static prediction executor reports these metrics on the held-out partition.
_METRICS = (
    ("auroc", "the area under the receiver operating characteristic curve (AUROC)", 0, 1),
    ("average_precision", "average precision", 0, 1),
    ("brier_score", "the Brier score", 0, 1),
    ("calibration_intercept", "the calibration intercept", -math.inf, math.inf),
    ("calibration_slope", "the calibration slope", -math.inf, math.inf),
)


def _performance_values(evidence, records):
    for step in current_successful_step_records(records or ()):
        if step.get("step_summary", {}).get("deterministic_standard_analysis") != PREDICTION_MODEL_ANALYSIS_KIND:
            continue
        step_id = step["step_id"]
        active_ids = step.get("evidence_ids") or ()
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
            if len(fields) != len(set(fields)) or not any(key in fields for key, *_ in _METRICS):
                continue
            row = next(reader, None)
            if not row or None in row or next(reader, None) is not None:
                continue
        except (OSError, UnicodeError, csv.Error):
            continue
        for field, label, lower, upper in _METRICS:
            raw = row.get(field)
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value) and lower <= value <= upper:
                yield step_id, table, field, label, raw, value


def prediction_performance_report_facts(evidence, records, *, subsection):
    return tuple(
        DescriptiveReportFact(
            subsection=subsection,
            text=f"In the held-out evaluation, {label} was {_format_reader_number(value)}",
            evidence_id=table.evidence_id,
            source_sha256=table.sha256,
            source_fields=(field,),
            required_result_sections=("Results",),
            step_id=step_id,
            product_id=PREDICTION_PERFORMANCE_PRODUCT,
        )
        for step_id, table, field, label, _raw, value in _performance_values(evidence, records)
    )


def prediction_performance_numeric_claims(evidence, records):
    return [
        NumericClaim(
            value=raw, canonical=value, evidence_id=table.evidence_id,
            step_id=step_id, source_field=field,
        )
        for step_id, table, field, _label, raw, value in _performance_values(evidence, records)
    ]
