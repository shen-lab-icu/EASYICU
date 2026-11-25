#!/usr/bin/env python3
"""Replay saved manuscript gates locally without invoking a Writer or a provider."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from inspect import signature
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from types import SimpleNamespace

from easyicu.research_agent.audits.envelope_consumers import (
    RegisteredOutputAuthorityError,
    RegisteredOutputEnvelopeConsumer,
)
from easyicu.research_agent.audits.manuscript_claims import audit_manuscript_numeric_claims
from easyicu.research_agent.authority.evidence_snapshot import (
    EVIDENCE_AUTHORITY_FILENAME,
    EVIDENCE_AUTHORITY_HEAD_FILENAME,
    EVIDENCE_AUTHORITY_MARKER_FILENAME,
    EVIDENCE_AUTHORITY_PREVIOUS_FILENAME,
    EVIDENCE_AUTHORITY_ROOT_MARKER_FILENAME,
    EVIDENCE_AUTHORITY_TRANSACTION_FILENAME,
    EvidenceAuthorityIntegrityError,
    load_current_evidence_snapshot,
)
from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementError, EvidenceStore
from easyicu.research_agent.authority.manuscript_method_facts import MethodFactAuthorityError
from easyicu.research_agent.authority.result_envelope_sidecar import (
    LoadedStepResultEnvelopeSidecar,
    step_record_declares_sidecar,
)
from easyicu.research_agent.authority.runtime_artifacts import (
    current_evidence_records, current_successful_step_records, load_run_artifact_authority,
    verified_run_evidence_path,
)
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.contracts.product_files import (
    HOST_DELIVERY_RECEIPT,
    HOST_DELIVERY_SOURCES,
    confirmed_host_delivery_kinds,
    host_delivery_failure_code,
    host_delivery_owners,
    verified_host_deliveries,
)
from easyicu.research_agent.literature import LiteratureBundle
from easyicu.research_agent.reporting.cohort_and_diagnostic_facts import registered_diagnostic_kinds_from_records
from easyicu.research_agent.reporting import completion, manuscript_labels, manuscript_reader
from easyicu.research_agent.reporting.completion import (
    ManuscriptOutcome,
    completion_outcomes,
    count_missing_evidence_markers,
    host_delivery_checks_apply,
)
from easyicu.research_agent.reporting.descriptive_report_facts import (
    DescriptiveReportFactError,
    compile_primary_counts_only_report_facts,
)
from easyicu.research_agent.reporting import manuscript_surface
from easyicu.research_agent.reporting.manuscript_baseline import baseline_reporting_mentions
from easyicu.research_agent.reporting.manuscript_draft_delivery import (
    OPEN_ITEMS_APPENDIX_HEADING,
    evaluate_editorial_draft_eligibility,
    readiness_editorial_draft_state,
)
from easyicu.research_agent.reporting.manuscript_figures import (
    ManuscriptFigureProjectionError,
    build_manuscript_figures,
    declared_figure_callouts,
)
from easyicu.research_agent.reporting.manuscript_finding_classes import (
    canonical_section_label,
    classify_finding,
    classify_finding_code,
    extract_bound_numeric_literals,
)
from easyicu.research_agent.reporting.manuscript_labels import (
    paper_language_display_labels,
    reader_claim_labels,
)
from easyicu.research_agent.reporting.manuscript_method_facts import method_fact_binding
from easyicu.research_agent.reporting import prediction_report_facts
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.manuscript_quality import (
    audit_manuscript_quality,
    expected_manuscript_display_labels,
)
from easyicu.research_agent.reporting.manuscript_sections import quality_repair_section_errors
from easyicu.research_agent.reporting.manuscript_state import MANIFEST_COMMENT_RE, is_not_generated
from easyicu.research_agent.reporting.manuscript_surface import is_audit_section_title
from easyicu.research_agent.reporting.manuscript_tables import (
    ManuscriptTableProjectionError,
    build_manuscript_tables,
    declared_table_callouts,
)
from easyicu.research_agent.reporting.write_phase import _causal_delivery_blockers
from easyicu.research_agent.research_context.typed import parse_research_context_json
from easyicu.research_agent.schema import AnalysisPlan, ValidationFinding
from easyicu.runtime.platform_compat import SecureDirectory
from tools.replay_cohort_authority import (
    CohortProofError,
    copy_materialization_receipts,
    evidence_relative,
    file_proof,
    materialization_metadata,
    protected_cohort_authority,
    protected_product,
)

_SCHEMA = "easyicu.manuscript_gate_replay/1"
_BOUND = "manuscript_scaffold_bound.md"
_SCAFFOLD = "manuscript_scaffold.md"
_SCAFFOLD_ID = "manuscript_scaffold_raw"
_AUDIT_REPAIR = "manuscript_audit_repair.json"
_ROOT_FILES = {
    _BOUND, "manuscript_draft.json", "manuscript_critique.json",
    "analysis_plan.json", "research_context.json",
    "question_requirements.json",
    "manifest.json", "manifest_partial.json", "run_status.json", "quality_gate.json",
    _AUDIT_REPAIR,
    "cohort_locked.json", "execution_replay.json",
    HOST_DELIVERY_RECEIPT, *(name for sources in HOST_DELIVERY_SOURCES.values() for name in sources),
    EVIDENCE_AUTHORITY_ROOT_MARKER_FILENAME, EVIDENCE_AUTHORITY_HEAD_FILENAME,
    EVIDENCE_AUTHORITY_TRANSACTION_FILENAME,
}
_LEDGER_FILES = {
    EVIDENCE_AUTHORITY_FILENAME, EVIDENCE_AUTHORITY_PREVIOUS_FILENAME, EVIDENCE_AUTHORITY_MARKER_FILENAME,
    "evidence_index.json", "evidence_aliases.json", "numeric_claims.json",
}
# Only registered artifacts with an aggregate or report-metadata role are read.
# Arbitrary JSON datasets and tabular interchange files stay out.
_AGGREGATE_FILES = re.compile(
    r"(?:step_summary|probe_summary|robustness_panel|research_context|analysis_plan|"
    r"data_provenance|run_reproducibility|exposure_groupings|cohort_(?:locked|provenance|analysis_provenance)|"
    r"clinical_semantics_resolution|"
    r"provenance_sources|concept_dict_fingerprint|"
    r"article_(?:analysis_contract|contract_audit|figure_strategy|figure_strategy_audit)|"
    r"scientific_plan_review|question_requirements(?:_review)?|plan_review_limitations|"
    r"approved_executable_plan_revision_\d+|runner_provenance|"
    r"result_envelope_sidecar__[\w.-]+|[\w.-]+\.figure_contract|"
    r"figure_privacy_audit_[\w.-]+|"
    r"publication_figure_skill_summary|manuscript_figure_projection|"
    r"landmark_scientific_runtime_receipt|model_replay_index|"
    r"complete_case_n|primary_effect|primary_or|report\.receipt|"
    r"manuscript_(?:quality_audit|critique|literature_audit|provenance|result_facts)|"
    r"reportable_scientific_claims|scientific_claims(?:_registry)?|"
    r"table_one(?:_metadata|_spec)?|[\w.-]+\.table(?:_contract|_summary)|"
    r"[\w.-]+\.scientific_claims)\.json",
)
# Registered aggregate outputs of the runners, reporting and figure owners.
_AGGREGATE_TABLES = {
    "absolute_risk_context.csv", "absolute_risk_context_source_data.csv",
    "adjusted_association_coefficients.csv", "adjusted_association_estimates.csv",
    "adjusted_association_estimates_source_data.csv", "analytic_denominators.csv",
    "coefficients.csv", "continuous_landmark_table_one.csv",
    "data_quality_measurement_process_source_data.csv", "data_quality_missingness_source_data.csv",
    "data_quality_source_missingness_panel_source_data.csv", "event_timing_audit.csv",
    "exposure_component_completeness_audit.csv", "exposure_outcome_distribution.csv",
    "exposure_outcome_distribution_source_data.csv", "landmark_adjusted_absolute_risk.csv",
    "landmark_adjusted_absolute_risk_source_data.csv", "landmark_linear_sensitivity.csv",
    "landmark_population_flow.csv", "landmark_rcs_contrasts.csv", "landmark_rcs_curve.csv",
    "landmark_rcs_curve_source_data.csv", "landmark_table_one.csv",
    "landmark_variable_opportunity_sensitivity.csv", "measurement_process_audit.csv",
    "measurement_source_audit.csv", "membership_change_summary.csv", "missingness_audit.csv",
    "missingness_measurement_audit.csv", "model_summaries.csv",
    "ordered_stratified_outcomes.csv", "ordinal_trend.csv", "outcome_label_executability.csv",
    "primary_result_input_source_data.csv", "primary_result_outcome_source_data.csv",
    "primary_result_prevalence_source_data.csv", "primary_result_risk_difference_source_data.csv",
    "probe_variable_profile.csv", "robustness_matrix.csv", "robustness_matrix_source_data.csv",
    "robustness_plot_bound_statistics_source_data.csv",
    "robustness_plot_robustness_summary_source_data.csv", "robustness_plot_source_data.csv",
    "robustness_summary.csv", "robustness_summary_source_data.csv",
    "robustness_variant_coefficients.csv", "sensitivity_comparison.csv",
    "sensitivity_specification_grid.csv", "sensitivity_specification_matrix.csv", "table_one.csv",
}
_FUNCTIONAL_FORM_TABLE = re.compile(
    r"[\w.-]+_functional_form_sensitivity(?:_exposure_(?:contrasts(?:_source_data)?|curve))?\.csv",
)
# The continuous and prediction fact owners read these aggregate CSV outputs.
_NUMERIC_TABLES = {
    "continuous_outcome_summary.csv", "prediction_performance.csv", "internal_validation.csv",
    "calibration_assessment.csv", "clinical_utility.csv",
}
_LITERATURE_EVIDENCE = ("preplan_literature_bundle", "literature_bundle")
_STEP_LOG_PATH = re.compile(r"log_step_artifact_[0-9a-f]{16}__[\w.-]+\.(?:txt|json)")
_STEP_REPORT_PATH = re.compile(r"log_step_artifact_[0-9a-f]{16}__[\w.-]+\.md", re.ASCII)
_STEP_CODE_PATH = re.compile(r"code_analysis_[0-9a-f]{16}__analysis\.py")
_AUTHORITY_NAME = re.compile(r"[\w.-]+", re.ASCII)
_AGGREGATE_REPORTS = {"manuscript_provenance.json", "step_attempt_history.jsonl"}
_FIGURE_SUFFIXES = {".svg", ".png", ".pdf", ".tiff"}
_ROW_FIELD = re.compile(
    r"(?:^|_)(?:patient|subject|person|stay|icu_?stay|hadm|admission|encounter|row|record)_?"
    r"(?:id|identifier|key|index|hash)(?:_|$)|"
    r"^(?:patient|subject|person|stay|hadm|icustay|patient[a-z]*stayid|uniquepid|mrn)$",
)
_ROW_NAME = re.compile(r"(?:^|_)(?:patient|subject|person|row)_(?:level|rows)(?:_|$)")
_FLOW_NAMES = {"cohort_flow.csv", "cohort_analysis_flow.csv"}
_FLOW_REQUIRED = {"step_order", "predicate_kind", "n_before", "n_excluded", "n_remaining"}
_FLOW_OPTIONAL = {
    "concept_id", "resolved_column", "aggregation", "op", "value", "n_excluded_missing",
    "event_time_column", "event_time_start_hours", "event_time_end_hours", "event_time_reading",
    "landmark_hours",
}
_MAX_HEADER = 16 * 1024
_FOOTNOTE = re.compile(r"(?m)^\[\^(?P<id>claim_[\w.-]+)\]:[ \t]*(?P<definition>[^\n]*)\n?|\[\^(?P<ref>claim_[\w.-]+)\]")
_DIAGNOSTIC_FOOTNOTE = re.compile(r"\[\^(?P<id>[\w.-]+)\]")
_DIAGNOSTIC_DEFINITION = re.compile(r"(?m)^\[\^(?P<id>[\w.-]+)\]:[^\r\n]*?; evidence=(?P<evidence>[\w.-]+)(?=;|$)")
_EVIDENCE_LINK = re.compile(r'\[(?P<alias>[^\]\n]+)\]\((?P<path>evidence/[^\s)]+)(?:\s+"sha256=(?P<sha>[0-9a-fA-F]+)")?\)')
_AUTHORITY_MARKUP = re.compile(r"\{(?:evidence|claim)\s*:|<!--\s*(?:UNTRACED|MISCITED|AMBIGUOUS|EVIDENCE MISSING):", re.I)
_METHODS_HEADING = re.compile(r"^##[ \t]+(?:Methods|方法)[ \t]*$", re.M | re.I)
_MODEL_ID = r"`[A-Za-z0-9][A-Za-z0-9._:/-]{0,255}`"
_MODEL_IDS = rf"{_MODEL_ID}(?:, {_MODEL_ID})*"
_LEGACY_MODEL_DISCLOSURE = re.compile(
    rf"\n\n(?:The language model identities recorded for this EasyICU run were {_MODEL_IDS}\."
    rf"|本次运行记录的语言模型为 {_MODEL_IDS}。)(?=\n[ \t]*\n|\n?\Z)"
)
_STATUS = {"passed": "passed", "draft_with_open_items": "draft_with_open_items", "not_passed": "blocked", "blocked": "blocked"}
_DELIVERED = ("passed", "draft_with_open_items")
_REPLAY_LIMITS = ("legacy_evidence_incompatible", "replay_llm_call_required")
_MAX_BYTES = 64 * 1024 * 1024
_READER_LABEL_AUDIT = getattr(manuscript_reader, "project_and_audit_reader_displays", None)
_READER_COVERAGE_BINDING = "extra_numeric_regions" in signature(bind_numeric_values).parameters


class ReplayError(ValueError):
    """A replay stop that can be disclosed without any archive content."""


@dataclass(frozen=True, order=True)
class Reason:
    code: str
    module: str
    finding_class: str

    def public(self):
        return {"code": self.code, "module": self.module, "class": self.finding_class}


def _reason(code, module, finding_class=None):
    return Reason(code, module, finding_class or classify_finding_code(code))


def _archive_file_allowed(
    relative: Path, *, product_name: str = "", figure: bool = False, table_one: bool = False,
    flow_digest: str = "", materialization: bool = False, registered_record: dict | None = None,
    registered_report_size: int | None = None,
) -> bool:
    parts = relative.parts
    if relative.is_absolute() or ".." in parts:
        return False
    if len(parts) == 1:
        return (
            relative.name in _ROOT_FILES
            or bool(flow_digest and relative.name == "cohort_analysis_flow.csv")
            or bool(materialization and (
                relative.name == "cohort_analysis_provenance.json" or materialization_metadata(relative)
            ))
        )
    if len(parts) == 2 and parts[0] == "evidence":
        if registered_record is not None:
            return evidence_relative(registered_record) == relative and _registered_binding_product(
                registered_record, relative, report=registered_report_size is not None,
            )
        if relative.name in _LEDGER_FILES or _protected_digest_sidecar(relative):
            return True
        if relative.name.startswith("log_step_artifact_"):
            return False
        basename = product_name or relative.name.partition("__")[2]
    elif len(parts) == 4 and parts[0] == "steps" and parts[2] == "outputs":
        basename = relative.name
    else:
        return False
    return (
        bool(_AGGREGATE_FILES.fullmatch(basename)) or basename in _AGGREGATE_REPORTS
        or bool(flow_digest and basename in _FLOW_NAMES and (
            relative.name == basename or relative.name.endswith(f"__{basename}")
        ))
        or ((table_one or bool(product_name)) and (
            basename in _AGGREGATE_TABLES or bool(_FUNCTIONAL_FORM_TABLE.fullmatch(basename))
        ))
        or (figure and relative.suffix in _FIGURE_SUFFIXES)
    )


def _row_file(relative: Path) -> bool:
    suffix = relative.suffix.lower()
    return suffix == ".parquet" or any(
        name.startswith("cohort_analysis")
        or (suffix == ".csv" and name.startswith("cohort"))
        or _row_marked_field(Path(name).stem)
        for name in relative.name.lower().split("__")
    )


def _protected_digest_sidecar(relative: Path) -> bool:
    return (
        len(relative.parts) == 2 and relative.parts[0] == "evidence"
        and relative.suffix == ".sha256" and _row_file(relative.with_suffix(""))
    )


def _aggregate_csv_header(stream, *, figure_source: bool, cohort_flow: bool = False) -> bytes:
    # Unbuffered reads ensure a rejected header never pulls in payload bytes.
    header = stream.readline(_MAX_HEADER + 1)
    try:
        fields, = csv.reader([header.decode("utf-8-sig")], strict=True)
    except (ValueError, csv.Error):
        raise ReplayError("replay_unsafe_archive_file") from None
    normalized = {re.sub(r"[^a-z0-9]+", "_", field.lower()).strip("_") for field in fields}
    if figure_source:
        # Renderers index rows of an already aggregated source table.
        normalized.discard("source_row_index")
    if cohort_flow and (
        len(fields) != len(set(fields)) or not (
            set(fields) == {"stage", "n"} or _FLOW_REQUIRED <= set(fields) <= _FLOW_REQUIRED | _FLOW_OPTIONAL
        )
    ):
        raise ReplayError("replay_unsafe_archive_file")
    if not fields or len(header) > _MAX_HEADER or any(_ROW_FIELD.search(field) for field in normalized):
        raise ReplayError("replay_unsafe_archive_file")
    return header


def _row_marked_field(field: str, *, text: bool = False) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", "_", field.lower()).strip("_")
    # In prose, phrases like "patient-level bootstrap" describe a method.
    row_name = _ROW_NAME.fullmatch if text and len(field.split()) > 1 else _ROW_NAME.search
    return bool(
        _ROW_FIELD.search(normalized) or _ROW_FIELD.search(normalized.removesuffix("s"))
        or row_name(normalized)
    )


def _screen_aggregate_log(data: bytes, suffix: str):
    try:
        text = data.decode("utf-8-sig")
        if suffix in {".txt", ".md"}:
            unsafe = bool(re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", text)) or any(
                _row_marked_field(field[0], text=True) for field in re.finditer(r"[^,|;\t\r\n=:]+", text)
            )
        else:
            pending = [json.loads(text)]
            unsafe = False
            while pending:
                value = pending.pop()
                if isinstance(value, dict):
                    if any(_row_marked_field(key) for key in value):
                        unsafe = True
                        break
                    pending.extend(value.values())
                elif isinstance(value, list):
                    pending.extend(value)
    except (ValueError, RecursionError):
        raise ReplayError("replay_unsafe_archive_file") from None
    if unsafe:
        raise ReplayError("replay_unsafe_archive_file")


def _read_archive_file(source: Path, relative: Path, *, scaffold_digests=None, **role) -> bytes | None:
    digest_only = _protected_digest_sidecar(relative)
    flow_digest = role.get("flow_digest")
    registered_record = role.get("registered_record")
    expected_digests = (
        {str(registered_record.get("sha256") or "").lower()} if registered_record is not None else scaffold_digests
    )
    registered_report_size = role.get("registered_report_size")
    if flow_digest and not any(
        relative.name == name or relative.name.endswith(f"__{name}") for name in _FLOW_NAMES
    ):
        raise ReplayError("replay_unsafe_archive_file")
    allowed_metadata = role.get("materialization") and relative == Path("cohort_analysis_provenance.json")
    writer_checkpoint = scaffold_digests is not None and relative == Path(_SCAFFOLD)
    if (_row_file(relative) and not (digest_only or flow_digest or allowed_metadata)) or not (
        writer_checkpoint or _archive_file_allowed(relative, **role)
    ):
        raise ReplayError("replay_unsafe_archive_file")
    if expected_digests is not None and not all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in expected_digests):
        raise ReplayError("replay_registered_aggregate_digest_missing")
    limit = 66 if digest_only else _MAX_BYTES
    try:
        with SecureDirectory(source / relative.parent) as directory:
            info = directory.stat(relative.name)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ReplayError("replay_unsafe_archive_file")
            if info.st_size > limit:
                raise ReplayError("replay_archive_file_oversize")
            if registered_report_size is not None and info.st_size != registered_report_size:
                raise ReplayError("replay_registered_aggregate_size_mismatch")
            fd = directory.open(relative.name, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
            is_csv = relative.suffix.lower() == ".csv"
            is_text_log = expected_digests is not None and relative.suffix in {".txt", ".md"}
            with os.fdopen(fd, "rb", buffering=0 if is_csv or digest_only or is_text_log else -1) as stream:
                opened = os.fstat(stream.fileno())
                if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
                    raise ReplayError("replay_unsafe_archive_file")
                header = _aggregate_csv_header(
                    stream, figure_source=relative.name.endswith("_source_data.csv"),
                    cohort_flow=bool(flow_digest),
                ) if is_csv else b""
                if is_text_log:
                    header = stream.readline(_MAX_HEADER + 1)
                    if len(header) > _MAX_HEADER:
                        raise ReplayError("replay_unsafe_archive_file")
                    _screen_aggregate_log(header, relative.suffix)
                data = header + stream.read(limit + 1 - len(header))
            if len(data) > limit:
                raise ReplayError("replay_archive_file_oversize")
            if digest_only and not re.fullmatch(rb"[0-9a-fA-F]{64}\r?\n?", data):
                raise ReplayError("replay_unsafe_archive_file")
            if flow_digest and hashlib.sha256(data).hexdigest() != flow_digest:
                raise ReplayError("replay_cohort_flow_digest_mismatch")
            if expected_digests is not None:
                if len(data) != info.st_size or len(data) != opened.st_size:
                    raise ReplayError("replay_registered_aggregate_size_mismatch")
                if hashlib.sha256(data).hexdigest() not in expected_digests:
                    raise ReplayError("replay_registered_aggregate_digest_mismatch")
                if is_text_log or relative.suffix == ".json":
                    _screen_aggregate_log(data, relative.suffix)
            return data
    except FileNotFoundError:
        return None


def _copy_file(source, target, relative, **role):
    data = _read_archive_file(source, relative, **role)
    if data is not None:
        destination = target / relative
        destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        destination.write_bytes(data)
        if relative.name in {"manifest.json", "manifest_partial.json"}:
            source_stat = (source / relative).stat(follow_symlinks=False)
            os.utime(destination, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns))


def _registered_binding_product(record, relative, *, report=False):
    evidence_id = record.get("evidence_id")
    name = relative.name.removeprefix(f"{evidence_id}__")
    if name == relative.name:
        return False
    if name == _SCAFFOLD:
        return _is_writer_scaffold_record(record)
    if evidence_id in _LITERATURE_EVIDENCE:
        return record.get("kind") == "log" and name == f"{evidence_id}.json" and not record.get("produced_by_step")
    revision = re.fullmatch(r"(analysis_plan_revision_\d+)(?:_[0-9a-f]{8})?", evidence_id or "")
    if revision is not None:
        return record.get("kind") == "log" and not record.get("produced_by_step") and name == f"{revision[1]}.json"
    step = record.get("produced_by_step")
    if not isinstance(step, str) or not _AUTHORITY_NAME.fullmatch(step):
        return False
    if relative.suffix == ".py":
        # Copy executed scripts as opaque evidence for Reader provenance.
        return record.get("kind") in {"code", "log"} and bool(_STEP_CODE_PATH.fullmatch(relative.name))
    if record.get("kind") == "log":
        pattern = _STEP_REPORT_PATH if report else _STEP_LOG_PATH
        return bool(pattern.fullmatch(relative.name))
    return record.get("kind") == "table" and name in _NUMERIC_TABLES


def _is_writer_scaffold_record(record):
    evidence_id = record.get("evidence_id")
    return (
        isinstance(evidence_id, str)
        and (evidence_id == _SCAFFOLD_ID or (
            re.fullmatch(rf"{_SCAFFOLD_ID}_v[0-9]+", evidence_id)
            and (record.get("metadata") or {}).get("resume_supersedes") == _SCAFFOLD_ID
        ))
        and tuple(record.get(key) for key in ("kind", "producer", "generation_mode", "produced_by_step"))
        == ("log", "writer", "llm", None)
        and evidence_relative(record) == Path("evidence", f"{evidence_id}__{_SCAFFOLD}")
    )


def _snapshot_writer_scaffold(source, target, records):
    # register_file appends changed checkpoints and reuses the original ID when
    # its bytes recur. Let the pipeline-root file select among registered digests.
    writer_records = [record for record in records if _is_writer_scaffold_record(record)]
    if not writer_records:
        return
    checkpoints = {record["sha256"]: record for record in writer_records}
    try:
        scaffold = _read_archive_file(source, Path(_SCAFFOLD), scaffold_digests=checkpoints.keys())
    except ReplayError as exc:
        if str(exc) in {"replay_registered_aggregate_digest_mismatch", "replay_registered_aggregate_digest_missing"}:
            return
        raise
    record = (checkpoints.get(hashlib.sha256(scaffold).hexdigest()) if scaffold is not None
              else writer_records[-1])
    if record is not None:
        relative = evidence_relative(record)
        registered = _read_archive_file(source, relative, registered_record=record)
        if registered is not None:
            (target / relative).write_bytes(registered)
        if scaffold is None:
            scaffold = registered
    if scaffold is not None:
        (target / _SCAFFOLD).write_bytes(scaffold)


def _snapshot(source: Path, target: Path, *, authority_only: bool = False) -> EvidenceStore:
    target.mkdir(mode=0o700)
    (target / "evidence").mkdir(mode=0o700)
    root_files = {"manifest.json", "manifest_partial.json"} | {
        EVIDENCE_AUTHORITY_ROOT_MARKER_FILENAME, EVIDENCE_AUTHORITY_HEAD_FILENAME,
        EVIDENCE_AUTHORITY_TRANSACTION_FILENAME,
    } if authority_only else _ROOT_FILES
    for name in sorted(root_files):
        _copy_file(source, target, Path(name))
    wrapper = source.parent.parent
    if (
        not authority_only and source.parent.name == "pipeline"
        and not (target / "manuscript_draft.json").exists()
        and _pipeline_runs(wrapper) == [source]
    ):
        _copy_file(wrapper, target, Path("manuscript_draft.json"))
    for name in sorted(_LEDGER_FILES):
        _copy_file(source, target, Path("evidence", name))

    snapshot = load_current_evidence_snapshot(target)
    if not authority_only:
        _snapshot_writer_scaffold(source, target, snapshot.records)
    for record in snapshot.records:
        relative = evidence_relative(record)
        if relative is None:
            continue
        prefix = f"{record.get('evidence_id')}__"
        name = relative.name.removeprefix(prefix)
        if name == _SCAFFOLD:
            continue
        if authority_only and name != "step_attempt_history.jsonl":
            continue
        if _registered_binding_product(record, relative):
            if not _row_file(relative):
                # The binding readers consume the immutable evidence path.
                # The envelope reader also checks its recorded byte size there.
                _copy_file(source, target, relative, registered_record=record)
            continue
        figure = record.get("kind") == "figure"
        registered_table = record.get("kind") in {"table", "statistic"} and name != relative.name
        role = {"product_name": name if registered_table else "", "figure": figure}
        if _archive_file_allowed(relative, **role) and (
            not _row_file(relative) or _protected_digest_sidecar(relative)
        ):
            _copy_file(source, target, relative, **role)
        step = record.get("produced_by_step")
        if not isinstance(step, str) or not re.fullmatch(r"[\w.-]+", step) or name == relative.name:
            continue
        output = Path("steps", step, "outputs", name)
        if _archive_file_allowed(output, **role) and not _row_file(output):
            _copy_file(source, target, output, **role)
    return EvidenceStore(target, enforcement_mode="strict")


def _snapshot_registered_reports(source, target, evidence, steps):
    """Admit Markdown only at the immutable coordinates of a sealed report."""
    records = {
        record.evidence_id: (record, relative)
        for record in evidence.records()
        if record.kind == "log" and (relative := evidence_relative(record)) is not None
        and _STEP_REPORT_PATH.fullmatch(relative.name)
    }
    consumer = RegisteredOutputEnvelopeConsumer()
    for step in current_successful_step_records(steps):
        active_ids = step.get("evidence_ids")
        if not step_record_declares_sidecar(active_ids):
            continue
        candidates = [records[key] for key in active_ids if isinstance(key, str) and key in records]
        if not candidates:
            continue
        step_id = step["step_id"]
        loaded = consumer._load_upstream_envelope(step_id, step, evidence)
        if not isinstance(loaded, LoadedStepResultEnvelopeSidecar):
            continue
        for artifact in loaded.envelope.artifacts:
            if artifact.kind != "report":
                continue
            for record, relative in candidates:
                if (
                    record.produced_by_step == step_id and record.script_evidence_id == step["script_evidence_id"]
                    and record.sha256 == artifact.sha256
                    and relative.name == f"{record.evidence_id}__{artifact.relative_path}"
                ):
                    _copy_file(
                        source, target, relative, registered_record=record.model_dump(),
                        registered_report_size=artifact.byte_size,
                    )


def _snapshot_literature(evidence):
    for evidence_id in _LITERATURE_EVIDENCE:
        record = evidence.get(evidence_id)
        if record is not None:
            path = verified_run_evidence_path(evidence.root, record)
            if path is None:
                raise ReplayError("replay_literature_authority_unavailable")
            return LiteratureBundle.model_validate_json(path.read_bytes())
    return None


def _snapshot_host_receipts(source, target, evidence, steps):
    for record in current_evidence_records(evidence.records(), steps):
        relative = evidence_relative(record)
        if record.kind != "table" or relative is None:
            continue
        name = relative.name.removeprefix(f"{record.evidence_id}__")
        if name not in _FLOW_NAMES or name == relative.name:
            continue
        role = {"product_name": name, "flow_digest": record.sha256}
        _copy_file(source, target, relative, **role)
        step = record.produced_by_step
        if step and re.fullmatch(r"[\w.-]+", step):
            _copy_file(source, target, Path("steps", step, "outputs", name), **role)

    for step in current_successful_step_records(steps):
        if step.get("step_authority_kind") != "host_deterministic_cohort_materializer":
            continue
        flow = evidence.get(step.get("cohort_flow_evidence_id") or "")
        if flow is not None and flow.kind == "table" and flow.produced_by_step == step["step_id"]:
            _copy_file(source, target, Path("cohort_analysis_flow.csv"), flow_digest=flow.sha256)
        copy_materialization_receipts(source, target, step.get("step_summary") or {}, _read_archive_file)


def _json_object(root, name):
    path = root / name
    if not path.is_file():
        return {}
    result = json.loads(path.read_bytes())
    if not isinstance(result, dict):
        raise ReplayError("replay_malformed_saved_metadata")
    return result


def _original_status(status, gate):
    for source in (status, gate):
        recorded = source.get("manuscript_outcome")
        if isinstance(recorded, dict) and recorded.get("status") in _STATUS:
            return _STATUS[recorded["status"]]
    return None


def _bound_input(root, evidence, steps, labels):
    if (root / _BOUND).is_file():
        text = (root / _BOUND).read_text(encoding="utf-8")
        if text.strip() and not is_not_generated(text):
            return text, "bound"
    text = _saved_writer_scaffold(root)
    if text is None:
        draft = _json_object(root, "manuscript_draft.json")
        text = draft.get("markdown") or draft.get("markdown_preview") or ""
        if (
            isinstance(text, str) and text.strip() and not is_not_generated(text)
            and draft.get("source") == "research_agent_manuscript_scaffold_bound"
        ):
            return text, "draft_json_bound"
    if not isinstance(text, str) or not text.strip() or is_not_generated(text):
        raise ReplayError("manuscript_not_generated")
    evidence.enforce_evidence_bound_scaffold(text, per_step_records=steps)
    return evidence.bind_manuscript(text, per_step_records=steps, reader_labels=labels), "scaffold"


def _scientific_body(text):
    # Existing numeric definitions may follow an Audit or open-items section.
    # Extract them first, then remove those sections from the numeric scan.
    return re.sub(
        r"(?ms)^##[ \t]+([^\n]+)\n.*?(?=^##[ \t]+|\Z)",
        lambda part: "" if (
            is_audit_section_title(part[1]) or part[1].strip() == OPEN_ITEMS_APPENDIX_HEADING
        ) else part[0],
        text,
    )


def _numeric_coordinates(text):
    """Identify each saved binding by the text offset of its inline marker."""
    definitions, references = {}, {}
    removed = 0
    for match in _FOOTNOTE.finditer(text):
        ref = match["ref"]
        if ref is not None:
            references[match.start() - removed] = ref
        else:
            fid = match["id"]
            if fid in definitions:
                raise ReplayError("replay_numeric_binding_mismatch")
            definitions[fid] = dict(
                part.split("=", 1) for part in match["definition"].split("; ") if "=" in part
            )
        removed += len(match[0])
    return references, definitions


def _binding_mismatch(saved, rebound, binding):
    saved_refs, saved_definitions = _numeric_coordinates(saved)
    current_refs, current_definitions = _numeric_coordinates(rebound)
    fields = ("value", "step", "field", "evidence", "sha256", "authority", "display")
    for offset, ref in saved_refs.items():
        current = current_refs.get(offset)
        declared = saved_definitions.get(ref)
        if current not in binding or declared is None:
            return True
        if any(declared.get(field) != current_definitions[current].get(field) for field in fields):
            return True
    return False


def _verify_bound_evidence(text, evidence, steps, verified, *, proofs=None):
    statuses = set()
    records = {record.relative_path: record for record in verified}
    archived = {record.relative_path: record for record in evidence.records()}
    active = {
        record.relative_path: record for record in current_evidence_records(list(archived.values()), steps)
    }
    clean = _scientific_body(text)
    for match in _EVIDENCE_LINK.finditer(clean):
        record = records.get(match["path"])
        if record is None:
            prior = archived.get(match["path"])
            relative = Path(match["path"])
            sidecar = Path(f"{relative}.sha256")
            if match["path"] in active and _protected_digest_sidecar(sidecar) and sidecar.as_posix() in records:
                # This use checks a digest stamp only. Numeric, table and
                # cohort readers still require their normal verified inputs.
                data = _read_archive_file(evidence.root, sidecar)
                if (
                    data is None or hashlib.sha256(data).hexdigest() != records[sidecar.as_posix()].sha256
                    or data.decode("ascii").strip().lower() != prior.sha256
                    or not match["sha"] or not prior.sha256.startswith(match["sha"].lower())
                ):
                    statuses.add("replay_evidence_link_unverified")
            elif proofs is not None and match["path"] in active and protected_product(relative) and evidence_relative(prior) == relative:
                try:
                    file_proof(proofs, relative, prior.sha256)
                except CohortProofError as exc:
                    statuses.add(str(exc))
                else:
                    if not match["sha"] or not prior.sha256.startswith(match["sha"].lower()):
                        statuses.add("replay_evidence_link_unverified")
            elif prior is not None and not (evidence.root / relative).exists():
                statuses.add("replay_evidence_source_unavailable")
            else:
                statuses.add("replay_evidence_link_unverified")
        elif not match["sha"] or not record.sha256.startswith(match["sha"].lower()):
            statuses.add("replay_evidence_link_unverified")
    if re.search(r"\]\(evidence/", _EVIDENCE_LINK.sub("", clean)):
        statuses.add("replay_evidence_link_unverified")
    if count_missing_evidence_markers(text) or _AUTHORITY_MARKUP.search(clean):
        statuses.add("missing_evidence_markers")
    if not records or not steps:
        statuses.add("replay_evidence_or_steps_unavailable")
    return statuses


def _explained_product(record):
    relative = evidence_relative(record)
    if relative is None or not _AUTHORITY_NAME.fullmatch(record.evidence_id):
        return None
    name = relative.name.removeprefix(f"{record.evidence_id}__")
    if _AUTHORITY_NAME.fullmatch(name):
        return {"evidence_id": record.evidence_id, "product_name": name, "role": record.kind}
    return None


def _explain_numeric_failure(exc, raw, saved, text, evidence):
    detail = {"exception_class": type(exc).__name__}
    if not isinstance(exc, EvidenceEnforcementError):
        return detail
    try:
        references, definitions = _numeric_coordinates(
            saved + "\n" + "".join(match[0] for match in _FOOTNOTE.finditer(text) if match["id"])
        )
    except ReplayError:
        references, definitions = {}, {}
    # Some host-generated sections attach a different family of footnotes
    # after the live binder runs. Use those only to identify a diagnostic source.
    extra_sources = {match["id"]: match["evidence"] for match in _DIAGNOSTIC_DEFINITION.finditer(text)}
    headings = list(re.finditer(r"(?m)^##[ \t]+([^\r\n]+)", raw))
    offsets = [heading.start() for heading in headings]
    counts, products = Counter(), {}
    for occurrence in exc.detail.get("untraced_occurrences", ()):
        index = bisect_right(offsets, occurrence["start"]) - 1
        section = canonical_section_label(headings[index][1] if index >= 0 else None)
        counts[section] += 1
        ref = references.get(occurrence["end"])
        evidence_id = definitions.get(ref, {}).get("evidence")
        if evidence_id is None and (note := _DIAGNOSTIC_FOOTNOTE.match(raw, occurrence["end"])) is not None:
            evidence_id = extra_sources.get(note["id"])
        record = evidence.get(evidence_id) if evidence_id else None
        if record is not None and (product := _explained_product(record)) is not None:
            products[record.evidence_id] = product
    detail["untraced_by_section"] = {section: _public_count(count) for section, count in counts.items()}
    detail["products"] = [products[key] for key in sorted(products)]
    return detail


def _explain_primary_failure(exc, evidence, steps):
    detail = {"exception_class": type(exc).__name__}
    if not isinstance(exc, RegisteredOutputAuthorityError):
        return detail
    match = re.search(r" for ([\w.-]+)/(table|statistic|log|figure):([\w.-]+)$", str(exc), re.ASCII)
    if match is None:
        return detail
    step_id, role, name = match.groups()
    detail["products"] = [
        product for record in current_evidence_records(evidence.records(), steps)
        if record.kind == role and record.produced_by_step == step_id
        and (product := _explained_product(record)) is not None
        and Path(product["product_name"]).stem == name
    ] or [{"product_name": name, "role": role}]
    return detail


def _without_model_disclosure(text):
    # Calibration loads the producer's reporting package with the current replay tool.
    current = getattr(manuscript_surface, "without_executed_model_disclosure", None)
    if current is not None:
        return current(text)
    heading = _METHODS_HEADING.search(text)
    if heading and (disclosure := _LEGACY_MODEL_DISCLOSURE.match(text, heading.end())) is not None:
        return text[:disclosure.start()] + text[disclosure.end():]
    return text


def _numeric_replay(text, origin, *, evidence, steps, literature, explanation=None, timing_facts=()):
    binding_text = text if origin == "scaffold" else _without_model_disclosure(text)
    saved = _scientific_body(_FOOTNOTE.sub(
        lambda match: match[0] if match["ref"] else "", binding_text,
    ))
    raw = _FOOTNOTE.sub("", saved)
    saved_refs, _ = _numeric_coordinates(saved)
    # A saved inline reference can mark a short count the general prose
    # scanner skips. Rebind at that coordinate and compare its source below.
    short_counts = tuple(
        match.span() for match in re.finditer(r"(?<![\d.])\d{1,2}(?![\d.%])", raw)
        if match.end() in saved_refs
    )
    try:
        sources = method_fact_binding(evidence, steps)
        if _READER_COVERAGE_BINDING:
            sources["method_facts"] = (*sources["method_facts"], *timing_facts)
            sources["extra_numeric_regions"] = short_counts
        rebound, binding, _ = bind_numeric_values(
            raw, evidence=evidence, per_step_records=steps, literature=literature, **sources,
        )
    except (MethodFactAuthorityError, DescriptiveReportFactError, EvidenceEnforcementError) as exc:
        if explanation is not None:
            explanation["numeric_binding"] = _explain_numeric_failure(exc, raw, saved, text, evidence)
        if isinstance(exc, MethodFactAuthorityError):
            return text, {}, {"replay_method_fact_authority_unavailable"}
        if isinstance(exc, DescriptiveReportFactError):
            return text, {}, {"replay_numeric_table_authority_unavailable"}
        codes = {"untraced_numerics_present"}
        for key, code in (
            ("miscited", "replay_numeric_evidence_miscited"),
            ("unnamed_fact_identity", "numeric_fact_identity_not_named"),
        ):
            if exc.detail.get(key):
                codes.add(code)
        return text, {}, codes

    # Put saved definitions back after removing the audit sections. Definition
    # offsets are immaterial, but inline markers must still bind at their site.
    saved += "\n" + "".join(match[0] for match in _FOOTNOTE.finditer(text) if match["id"])
    if origin == "scaffold":
        return rebound, binding, set()
    if _binding_mismatch(saved, rebound, binding):
        return text, {}, {"replay_numeric_binding_mismatch"}
    replay_refs, _ = _numeric_coordinates(rebound)
    return text, {ref: binding[replay_refs[offset]] for offset, ref in saved_refs.items()
                  if offset in replay_refs and replay_refs[offset] in binding}, set()


def _reader_findings(text, *, plan, context, records, root, language):
    if _READER_LABEL_AUDIT is not None:
        _, _, findings = _READER_LABEL_AUDIT(
            text, plan=plan, context=context, records=records, run_dir=root, language=language,
        )
        return findings
    # Historical write phases projected the reader's exhibits before the
    # standalone reader-label gate existed.
    if plan is not None:
        build_manuscript_tables(
            plan=plan, evidence_records=records, run_dir=root, context=context, language=language,
        )
    build_manuscript_figures(evidence_records=records, run_dir=root, language=language)
    return ()


def _audit_candidate(root, text, origin, evidence, steps, plan, context, literature, language, reasons, *,
                     proofs, explanation=None, host_binding=None, missing_group_labels=False):
    labels = dict(plan.display_labels or {}) if plan is not None else {}
    verified = evidence.current_verified_records(steps)
    verified_ids = {record.evidence_id for record in verified}
    evidence_codes = _verify_bound_evidence(text, evidence, steps, verified, proofs=proofs)
    reasons.update(_reason(code, "evidence_store") for code in evidence_codes)
    if host_binding is None:
        timing_facts = ()
        if _READER_COVERAGE_BINDING:
            from easyicu.research_agent.reporting.manuscript_answer_coverage import timing_audit_facts

            timing_facts = tuple(fact for fact, _ in timing_audit_facts(
                evidence, {record.evidence_id: record for record in verified}, plan=plan, context=context,
            ))
        text, binding, numeric_codes = _numeric_replay(
            text, origin, evidence=evidence, steps=steps, literature=literature, explanation=explanation,
            timing_facts=timing_facts,
        )
    else:
        binding = host_binding.numeric_binding_map
        numeric_codes = {"untraced_numerics_present"} if host_binding.untraced_numerics else set()
        reasons.update(_reason(code, "write_phase") for code in host_binding.integrity_codes)
    numeric_owners = {
        "replay_method_fact_authority_unavailable": "manuscript_method_facts",
        "replay_numeric_table_authority_unavailable": "descriptive_report_facts",
    }
    reasons.update(_reason(code, numeric_owners.get(code, "manuscript_post")) for code in numeric_codes)
    audit_registered_metrics = getattr(prediction_report_facts, "audit_registered_manuscript_numeric_claims", None)
    metric_findings = (
        audit_registered_metrics(text, evidence, steps) if audit_registered_metrics is not None
        else audit_manuscript_numeric_claims(text, per_step_records=steps)
    )
    if metric_findings:
        reasons.add(_reason("manuscript_numeric_claim_mismatch", "manuscript_claims"))
    if MANIFEST_COMMENT_RE.search(text):
        reasons.add(_reason("unresolved_manifest_caveats", "manuscript_state"))
    if _causal_delivery_blockers(
        bound=text, evidence_records=verified, run_dir=root, numeric_binding_map=binding,
    ):
        reasons.add(_reason("causal_delivery_gate", "write_phase"))

    try:
        label_findings = _reader_findings(
            text, plan=plan, context=context, records=verified, root=root, language=language,
        )
    except (ManuscriptTableProjectionError, ManuscriptFigureProjectionError) as exc:
        module = "manuscript_tables" if isinstance(exc, ManuscriptTableProjectionError) else "manuscript_figures"
        if missing_group_labels and module == "manuscript_tables" and str(exc) in {
            "Grouping has no registered exposure definition",
            "Grouping label does not match the registered exposure definition",
        }:
            reasons.add(_reason("replay_group_labels_unavailable", module, "replay_limit"))
        else:
            reasons.add(_reason(f"{module}_projection_unverified", module))
        # Exhibit verification can fail independently of a leak in the prose.
        label_findings = manuscript_labels.audit_reader_display_labels(
            text, paper_language_display_labels(context, labels, language=language),
            context=context, language=language,
        ) if _READER_LABEL_AUDIT is not None else ()
    for finding in label_findings:
        if finding.blocking:
            reasons.add(_reason(finding.code, "manuscript_labels"))

    baseline_vars = tuple(item.name for step in plan.steps if step.table_one_spec is not None
                          for item in step.table_one_spec.variables) if plan else ()
    try:
        with protected_cohort_authority(root, proofs):
            primary_facts = compile_primary_counts_only_report_facts(
                steps, evidence=evidence, reader_display_labels=labels, context=context,
                manuscript_language=language, plan=plan,
            )
    except CohortProofError as exc:
        reasons.add(_reason(str(exc), "replay_cohort_authority"))
        primary_facts = ()
    except (RegisteredOutputAuthorityError, DescriptiveReportFactError, MethodFactAuthorityError) as exc:
        reasons.add(_reason("replay_primary_result_authority_unavailable", "envelope_consumers"))
        if explanation is not None:
            explanation["primary_result"] = _explain_primary_failure(exc, evidence, steps)
        primary_facts = ()
    quality_inputs = {
        "analysis_plan": plan,
        "require_section_completeness": True,
        "reader_display_labels": labels,
        "expected_baseline_mentions": baseline_reporting_mentions(
            context, labels, table_one_variables=baseline_vars or None,
        ),
        "expected_display_labels": expected_manuscript_display_labels(
            tuple(verified_ids),
            declared_table_callouts(
                plan=plan, evidence_records=verified, run_dir=root, context=context, language=language,
            ) if plan else (),
            reader_figures=declared_figure_callouts(
                analysis_plan=plan, evidence_records=verified, run_dir=root, language=language,
                **({"context": context} if "context" in signature(declared_figure_callouts).parameters else {}),
            ),
        ),
        "expected_primary_result_facts": primary_facts,
        "registered_diagnostic_kinds": registered_diagnostic_kinds_from_records(steps, evidence=evidence),
    }
    audit = audit_manuscript_quality(
        text, **quality_inputs,
        **({"context": context} if "context" in signature(audit_manuscript_quality).parameters else {}),
    )
    section_errors = quality_repair_section_errors(text, **quality_inputs)
    literals = extract_bound_numeric_literals(text, binding)
    section_codes = {
        line[2:].partition(":")[0]
        for entries in section_errors.values() for message in entries
        for line in message.splitlines() if line.startswith("- MANUSCRIPT_")
    }
    quality_codes = {entry.code for entry in audit.findings if entry.severity == "error"}
    for code in section_codes - quality_codes:
        reasons.add(_reason(code, "manuscript_sections"))
    for entry in audit.findings:
        if entry.severity == "error":
            verdict = classify_finding(entry.code, asdict(entry), bound_literals=literals)
            if verdict.blocking:
                reasons.add(_reason(entry.code, "manuscript_quality", verdict.finding_class))
    open_items = 0
    editorial_labels = [finding for finding in label_findings if not finding.blocking]
    saved_appendix = origin != "scaffold" and bool(re.search(
        rf"(?m)^##[ \t]+{re.escape(OPEN_ITEMS_APPENDIX_HEADING)}[ \t]*$", text,
    ))
    if saved_appendix and not reasons:
        receipt_state = readiness_editorial_draft_state(
            run_dir=root, manuscript_text=text, active_findings=(),
            execution_complete=True, analysis_validated=True, plan_truncated=False,
            manuscript_generated=True, numeric_verified=True, missing_evidence_count=0,
            manuscript_ready=False, stop_after_analysis=False, writer_probe_mode=False,
            force_diagnostic_only=False, evidence_complete=True,
        )
        open_items = receipt_state["manuscript_open_editorial_item_count"]
        if not open_items:
            reasons.add(_reason("replay_editorial_draft_receipt_unverified", "manuscript_draft_delivery"))
    elif host_binding is None and (audit.status != "pass" or editorial_labels) and not reasons:
        findings = [ValidationFinding(
            validator="manuscript_quality", severity="error", message="Replay audit",
            detail=audit.to_dict(),
        )]
        findings.extend(ValidationFinding(
            validator="manuscript_reader_labels", severity="warning", message="Replay audit",
            detail={"reason_code": finding.code},
        ) for finding in editorial_labels)
        eligibility = evaluate_editorial_draft_eligibility(
            binding=SimpleNamespace(bound=text, numeric_binding_map=binding),
            prior_feedback=(), findings=findings, context=context,
        )
        if eligibility.eligible:
            open_items = len(eligibility.open_items)
        else:
            reasons.add(_reason(eligibility.reason, "manuscript_draft_delivery"))
    return (
        audit.status == "pass" and not editorial_labels and not saved_appendix and not reasons,
        not numeric_codes and not metric_findings,
        not evidence_codes,
        open_items,
    )


def _host_failures(root, plan, reasons):
    if plan is None:
        return []
    payload = plan.model_dump(mode="json")
    owners = host_delivery_owners(payload)
    wanted = confirmed_host_delivery_kinds(payload) if plan.deliverables is not None else tuple(owners)
    verified = verified_host_deliveries(
        root, run_id=root.name, plan_sha256=canonical_sha256(payload), owners=owners,
    )
    failures = [host_delivery_failure_code(kind) for kind in wanted if kind not in verified]
    reasons.update(_reason(code, "product_files") for code in failures)
    return failures


def _writer_input(text, verified):
    records = {record.relative_path: record for record in verified}

    def restore_token(match):
        record = records.get(match["path"])
        return f"{{evidence:{record.evidence_id}}}" if record is not None else match[0]

    return _EVIDENCE_LINK.sub(
        restore_token, _scientific_body(_FOOTNOTE.sub("", _without_model_disclosure(text))),
    )


def _saved_writer_scaffold(root):
    path = root / _SCAFFOLD
    if not path.is_file():
        return None
    scaffold = path.read_text(encoding="utf-8")
    return scaffold if scaffold.strip() and not is_not_generated(scaffold) else None


def _explain_unverified_evidence(detail, evidence, steps):
    ambiguous = set(detail.get("ambiguous_evidence_aliases", ()))
    current = {record.evidence_id for record in current_evidence_records(evidence.records(), steps)}
    failures = []
    for ref in sorted(set(detail.get("missing_evidence_ids", ()))):
        if not _AUTHORITY_NAME.fullmatch(ref):
            continue
        record = evidence.get(ref)
        relative = evidence_relative(record) if record is not None else None
        if ref in ambiguous:
            reason = "conflicted"
        elif record is not None and record.evidence_id not in current:
            reason = "not_current"
        elif relative is None or not (evidence.root / relative).is_file():
            reason = "not_in_snapshot"
        else:
            reason = "digest_mismatch"
        failures.append({"evidence_id": ref, "reason_class": reason})
    return failures


_REPAIR_CODE = re.compile(r"MANUSCRIPT_[A-Z0-9_]+|OWNER_CLAIM_TARGET_ABSENT|writer_question_part_uncovered")
_STOP_REASON = re.compile(r"[a-z][a-z_]{0,79}")
_FAILED_CHECKS = ("filtered", "fail", "failed", "error")
_CHECK_STATUSES = ("pending", "pass", *_FAILED_CHECKS)


def _receipt_attempts(root):
    try:
        receipt = _json_object(root, _AUDIT_REPAIR) if root is not None else {}
    except (OSError, ValueError):
        return {}, []
    attempts = receipt.get("attempts")
    return receipt, [row for row in attempts if isinstance(row, dict)] if isinstance(attempts, list) else []


def _attempt_codes(row):
    values = row.get("audit_codes")
    if not isinstance(values, list):
        return []
    return sorted({code for code in values if isinstance(code, str) and _REPAIR_CODE.fullmatch(code)})


def _audit_repair_summary(receipt, attempts, *, roles=(), detail=None):
    stop = (detail or {}).get("stop_reason") or receipt.get("stop_reason")
    if stop is None and receipt.get("integrity_stop"):
        stop = "integrity_finding_present"
    return {
        "attempt_count": len(attempts),
        "audit_codes": [_attempt_codes(row) for row in attempts],
        "requested_writer_roles": sorted(role for role in roles if role in {"writer", "writer_repair"}),
        "stop_reason": stop if isinstance(stop, str) and _STOP_REASON.fullmatch(stop) else None,
    }


def _model_repair_codes(attempts, roles, detail, repaired_reasons, saved_reasons):
    from easyicu.research_agent.reporting.manuscript_audit_repair import REPAIRABLE_MANUSCRIPT_CODES
    from easyicu.research_agent.reporting.manuscript_finding_classes import UNVERIFIED_EVIDENCE

    if "writer_repair" not in roles.requested or detail.get("stop_reason") not in (None, "integrity_finding_present"):
        return []
    targets = set()
    for row in attempts:
        if (
            row.get("invariant_stop") or row.get("authority_failure")
            or any(row.get(key) in _FAILED_CHECKS for key in ("evidence_checks", "numeric_checks"))
        ):
            return []
        sections = row.get("section_keys")
        if (row.get("status") == "rejected" and isinstance(sections, list)
                and all(isinstance(key, str) for key in sections)
                and frozenset(sections) in roles.writer_repair_sections):
            targets.update(_attempt_codes(row))
    if not targets or any(
        code not in REPAIRABLE_MANUSCRIPT_CODES or (
            code != "MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE" and classify_finding_code(code) != "editorial"
        ) for code in targets
    ):
        return []
    # The generic evidence code carries no Writer target. Treat it as a
    # consequence of the offline stop only when binding surfaced no evidence
    # defect and the receipt identifies the section repair the Writer missed.
    evidence_failure = any(detail.get(key) for key in (
        "missing_evidence_ids", "ambiguous_evidence_aliases", "malformed_authority_placeholder_sentences",
        "removed_sentences", "unsupported_scientific_claim_sentences",
    ))
    if evidence_failure or any(roles.evidence_sources.values()) or "reader_provenance_failure" in roles.evidence_sources:
        return []
    targets_for_stop = targets | {UNVERIFIED_EVIDENCE}
    if any(reason.finding_class == "replay_limit" for reason in repaired_reasons) or any(
        reason.finding_class == "integrity" and reason.code not in targets_for_stop
        for reason in (*repaired_reasons, *saved_reasons)
    ):
        return []
    return sorted(targets)


def _try_host_repair(root, text, evidence, steps, plan, context, literature, language, saved_reasons,
                     result, *, proofs, explanation):
    from easyicu.research_agent.reporting.manuscript_finding_classes import (
        UNSUPPORTED_RESULT_CLAIM, UNVERIFIED_EVIDENCE,
    )
    from tools.replay_manuscript_repair import LEGACY_INCOMPATIBLE, LLM_REQUIRED, OfflineRoles, run_host_repair

    roles = OfflineRoles()
    repaired_reasons = set()
    records = evidence.current_verified_records(steps)
    scaffold = _saved_writer_scaffold(root)
    bound_fallback = scaffold is None
    result["writer_input"] = "bound_fallback" if bound_fallback else "registered_scaffold"
    if explanation is not None:
        explanation["writer_input"] = result["writer_input"]
    if bound_fallback:
        scaffold = _writer_input(text, records)
    ready, numeric, complete, count = False, False, False, 0
    detail = {}
    try:
        with protected_cohort_authority(root, proofs):
            if bound_fallback:
                # A rendered result cannot substitute for a registered Writer
                # checkpoint when selecting or dropping unsupported claims.
                evidence.enforce_evidence_bound_scaffold(scaffold, per_step_records=steps)
            binding = run_host_repair(
                root, scaffold, evidence=evidence, steps=steps, plan=plan, context=context,
                literature=literature, language=language, roles=roles, explanation=explanation,
            )
        ready, numeric, complete, count = _audit_candidate(
            root, binding.bound, "host_repair", evidence, steps, plan, context, literature, language,
            repaired_reasons, proofs=proofs, explanation=explanation, host_binding=binding,
        )
        ready = ready and binding.manuscript_critique.status == "pass"
    except EvidenceEnforcementError as exc:
        detail = exc.detail or {}
        codes = detail.get("reason_codes") or detail.get("audit_codes") or [detail.get("code")]
        repaired_reasons.update(
            _reason(code, "write_phase") for code in codes
            if isinstance(code, str) and (
                re.fullmatch(r"MANUSCRIPT_[A-Z0-9_]+", code) or code == "replay_primary_result_authority_unavailable"
            ) and classify_finding_code(code) != "editorial"
        )
        if bound_fallback and detail.get("unsupported_scientific_claim_sentences"):
            # The saved prose audit has already checked numeric provenance. Only
            # reclassify findings from this specific scaffold enforcement error.
            repaired_reasons.discard(_reason(UNSUPPORTED_RESULT_CLAIM, "write_phase"))
            repaired_reasons.add(_reason("replay_writer_scaffold_unavailable", "write_phase", "replay_limit"))
            repaired_reasons.update(reason for reason in saved_reasons if reason.finding_class == "integrity")
            if all(reason.finding_class == "replay_limit" for reason in repaired_reasons):
                result["outcome"] = LEGACY_INCOMPATIBLE
        if not repaired_reasons and (not roles.requested or not any(
            classify_finding_code(code) == "editorial" for code in codes if isinstance(code, str)
        )):
            repaired_reasons.add(_reason("strict_evidence_enforcement_failed", "evidence_store"))
    finally:
        if roles.requested:
            result["replay_limitations"] = [{"code": LLM_REQUIRED, "role": role} for role in sorted(roles.requested)]
    receipt, attempts = _receipt_attempts(root)
    if explanation is not None and not (ready or count):
        explanation["audit_repair"] = _audit_repair_summary(receipt, attempts, roles=roles.requested, detail=detail)
        if "integrity_findings" in detail:
            explanation["integrity_findings"] = detail["integrity_findings"]
        if any(reason.code == UNVERIFIED_EVIDENCE for reason in repaired_reasons):
            explanation["unverified_evidence"] = _explain_unverified_evidence(detail, evidence, steps)
            explanation["unverified_evidence_sources"] = {
                **roles.evidence_sources,
                "evidence_checks": [
                    status if isinstance(status, str) and status in _CHECK_STATUSES else None
                    for status in (row.get("evidence_checks") for row in attempts)
                ],
            }
    if ready or count:
        result["input"] = "host_repair"
    elif model_codes := _model_repair_codes(attempts, roles, detail, repaired_reasons, saved_reasons):
        result["outcome"] = LLM_REQUIRED
        result["requires_model_repair"] = model_codes
        if explanation is not None:
            explanation["requires_model_repair"] = model_codes
        repaired_reasons.clear()
    elif roles.requested == {"critic"} and not repaired_reasons:
        result["outcome"] = LLM_REQUIRED
    elif not repaired_reasons:
        repaired_reasons.update(saved_reasons)
        if not repaired_reasons:
            repaired_reasons.add(_reason("strict_evidence_enforcement_failed", "evidence_store"))
    return ready, numeric, complete, count, repaired_reasons


def _replay_snapshot(source, root, evidence, reasons, result, *, proofs, explanation=None, repair=False):
    saved_status = _json_object(root, "run_status.json")
    saved_gate = _json_object(root, "quality_gate.json")
    gate = saved_gate.get("gate") or saved_gate
    if not isinstance(gate, dict):
        raise ReplayError("replay_malformed_saved_metadata")
    result["original_outcome"] = _original_status(saved_status, gate)
    gates = saved_status.get("gates") or gate.get("gates") or gate
    if not isinstance(gates, dict):
        raise ReplayError("replay_malformed_saved_metadata")
    manifest = load_run_artifact_authority(root) or {}
    steps = manifest.get("per_step_records") or []
    if not isinstance(steps, list) or any(not isinstance(step, dict) for step in steps):
        raise ReplayError("replay_malformed_saved_metadata")
    _snapshot_registered_reports(source, root, evidence, steps)
    _snapshot_host_receipts(source, root, evidence, steps)
    plan_data = _json_object(root, "analysis_plan.json")
    plan = AnalysisPlan.model_validate(plan_data) if plan_data else None
    context_path = root / "research_context.json"
    context = parse_research_context_json(context_path.read_bytes()) if context_path.is_file() else None
    literature = _snapshot_literature(evidence)
    grouping_gap = None
    if repair:
        from tools.replay_manuscript_repair import GROUP_LABELS_FIELD, LEGACY_INCOMPATIBLE, backfill_group_labels

        context, grouping_gap = backfill_group_labels(evidence, steps, context)
        if grouping_gap == GROUP_LABELS_FIELD and explanation is not None:
            explanation["backfilled"] = [GROUP_LABELS_FIELD]
    language = getattr(getattr(context, "user_preferences", None), "manuscript_language", None) or "en"
    labels = reader_claim_labels(context, dict(plan.display_labels or {}) if plan else {})
    if plan is None:
        reasons.add(_reason("replay_analysis_plan_unavailable", "replay_manuscript_gates"))

    axes = {key: gates.get(key) for key in (
        "execution_complete", "analysis_validated", "plan_truncated", "manuscript_requested",
    )}
    if repair:
        for axis in ("execution_complete", "analysis_validated"):
            if axes[axis] is not True:
                reasons.add(_reason(f"{axis}_not_satisfied", "completion"))
        if axes["plan_truncated"] is True:
            reasons.add(_reason("planned_products_missing", "completion"))
    critique = _json_object(root, "manuscript_critique.json")
    critique_check = getattr(completion, "blocked_manuscript_critique_detail", None)
    critique_blocked = critique_check(root) if critique_check else critique.get("status") == "blocked"
    if critique_blocked:
        reasons.add(_reason("manuscript_critique_blocked", "completion"))
    elif critique.get("unsupported_claims"):
        reasons.add(_reason("critique_unsupported_claims", "manuscript_draft_delivery"))
    host_failures = _host_failures(root, plan, reasons) if host_delivery_checks_apply(axes) else []
    try:
        text, origin = _bound_input(root, evidence, steps, labels)
        result["input"] = origin
        candidate_reasons = set() if repair else reasons
        ready, numeric, complete, count = _audit_candidate(
            root, text, origin, evidence, steps, plan, context, literature, language, candidate_reasons, proofs=proofs,
            explanation=explanation, missing_group_labels=repair and grouping_gap == LEGACY_INCOMPATIBLE,
        )
        # The saved draft's provenance is checked before the host can replace
        # sentences or regenerate footnotes. Archived review and delivery
        # failures still apply to any repaired candidate.
        causal_block = any(reason.code == "causal_delivery_gate" for reason in candidate_reasons)
        independent_blocks = any(
            reason.finding_class == "integrity" and reason.code != "MANUSCRIPT_REGISTERED_LABEL_LEAK"
            for reason in candidate_reasons
        )
        if repair and grouping_gap == LEGACY_INCOMPATIBLE and not reasons and not independent_blocks:
            result["outcome"] = LEGACY_INCOMPATIBLE
            result["missing_fields"] = [{"field": GROUP_LABELS_FIELD, "registered_object": "research_context"}]
            return
        if repair and plan is not None and not reasons and not (ready or count) and numeric and complete and not causal_block:
            ready, numeric, complete, count, candidate_reasons = _try_host_repair(
                root, text, evidence, steps, plan, context, literature, language, candidate_reasons,
                result, proofs=proofs, explanation=explanation,
            )
        reasons.update(candidate_reasons)
    except EvidenceEnforcementError:
        reasons.add(_reason("strict_evidence_enforcement_failed", "evidence_store"))
        ready, numeric, complete, count = False, False, False, 0
    except ReplayError as exc:
        reasons.add(_reason(str(exc), "replay_manuscript_gates"))
        ready, numeric, complete, count = False, False, False, 0

    for axis in ("execution_complete", "analysis_validated"):
        if axes[axis] is not True:
            reasons.add(_reason(f"{axis}_not_satisfied", "completion"))
    if axes["plan_truncated"] is True:
        reasons.add(_reason("planned_products_missing", "completion"))
    axes.update(
        manuscript_ready=ready and not reasons,
        numeric_verified=numeric,
        evidence_complete=complete,
        manuscript_draft_with_open_items=bool(count) and not reasons,
        missing_evidence_count=0 if complete else None,
        host_delivery_failure=host_failures[0] if host_failures else None,
    )
    verdict = ManuscriptOutcome.model_validate(completion_outcomes(axes)["manuscript_outcome"])
    if result.get("outcome") in _REPLAY_LIMITS and all(reason.finding_class == "replay_limit" for reason in reasons):
        return
    if verdict.reason_code and not reasons:
        reasons.add(_reason(verdict.reason_code, "completion"))
    result["outcome"] = _STATUS.get(verdict.status, "blocked")
    result["open_items"] = count if result["outcome"] == "draft_with_open_items" else 0


def _run_id(path):
    return hashlib.sha256(os.fsencode(path)).hexdigest()


def proof_directory(proof_root, run_dir):
    return Path(proof_root).expanduser().absolute() / _run_id(run_dir.resolve()) if proof_root else None


def _pipeline_runs(path):
    pipeline = path / "pipeline"
    if not (path / _BOUND).is_file() and pipeline.is_dir() and not pipeline.is_symlink():
        runs = sorted(
            child for child in pipeline.iterdir() if child.is_dir() and not child.is_symlink()
            and any((child / name).is_file() for name in (_BOUND, _SCAFFOLD, "run_status.json"))
        )
        if runs:
            return runs
    return [path]


def _private_directory(scratch):
    scratch = Path(scratch).expanduser().resolve()
    if any(scratch.is_relative_to(Path(path)) for path in ("/tmp", "/var/tmp", "/dev/shm")):
        raise ReplayError("replay_private_scratch_required")
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    return scratch


def replay_run(run_dir: Path, *, scratch: Path, proofs: Path | None = None, explain: bool = False,
               repair: bool = False) -> dict:
    """Audit one private snapshot, optionally applying the current-tip host repairs."""
    source = Path(run_dir).expanduser().absolute()
    scratch = _private_directory(scratch)
    if scratch.is_relative_to(source):
        raise ReplayError("replay_scratch_inside_archive")
    if proofs is not None and Path(proofs).resolve().is_relative_to(source.resolve()):
        raise ReplayError("replay_proofs_inside_archive")
    reasons = set()
    explanation = {} if explain else None
    result = {
        "run_id": _run_id(source.resolve()),
        "outcome": "blocked",
        "original_outcome": None,
        "input": None,
        "open_items": 0,
    }
    try:
        with tempfile.TemporaryDirectory(prefix="manuscript-replay-", dir=scratch) as temporary:
            target = Path(temporary) / source.name
            evidence = _snapshot(source, target)
            _replay_snapshot(
                source, target, evidence, reasons, result, proofs=proofs, explanation=explanation, repair=repair,
            )
            if explain and (result["outcome"] == "blocked" or result["outcome"] in _REPLAY_LIMITS):
                if "audit_repair" not in explanation:
                    explanation["audit_repair"] = _audit_repair_summary(*_receipt_attempts(target))
    except EvidenceAuthorityIntegrityError:
        reasons.add(_reason("replay_evidence_authority_unverified", "evidence_snapshot"))
    except EvidenceEnforcementError:
        reasons.add(_reason("strict_evidence_enforcement_failed", "evidence_store"))
    except (ReplayError, CohortProofError) as exc:
        reasons.add(_reason(str(exc), "replay_manuscript_gates"))
    except (OSError, ValueError):
        reasons.add(_reason("replay_saved_input_unreadable_or_invalid", "replay_manuscript_gates"))
    result["blocking_reasons"] = [reason.public() for reason in sorted(reasons)]
    if explain and (explanation or result["outcome"] == "blocked" or result["outcome"] in _REPLAY_LIMITS):
        if result["outcome"] == "blocked" or result["outcome"] in _REPLAY_LIMITS:
            explanation.setdefault("audit_repair", _audit_repair_summary({}, []))
        if "missing_fields" in result:
            explanation["missing_fields"] = result["missing_fields"]
        result["explanation"] = explanation
    return result


def _attributed_run(entry, pilot_root):
    """Match a run-driver summary to one pipeline archive by question and time."""

    pilot = entry["pilot"]
    item_path = Path(entry["item_json"]).expanduser().absolute()
    driver_root = pilot_root.parent / "demo_drive"
    if (
        not re.fullmatch(r"pilot[0-9]+", pilot)
        or not item_path.is_relative_to(driver_root)
        or item_path.resolve() != item_path
        or not re.fullmatch(r"[\w.-]+\.json(?:\.try[\w.-]+)?", item_path.name)
    ):
        raise ReplayError("replay_invalid_corpus_attribution")
    driver = json.loads(item_path.read_bytes())
    finish = item_path.stat().st_mtime
    start = finish - float(driver.get("elapsed_s") or entry["elapsed_s"])
    question = str(driver.get("question") or "").strip()
    projects = pilot_root / pilot / "home/.easyicu/pi-agent/workspace/projects"
    by_question, by_project, in_window = [], [], []
    for manifest in projects.glob("*/*/*/pipeline/*/manifest.json"):
        match = re.match(r"run_(\d{8}T\d{6})_", manifest.parent.name)
        if match is None:
            continue
        timestamp = datetime.strptime(match[1], "%Y%m%dT%H%M%S").replace(
            tzinfo=timezone.utc,
        ).timestamp()
        if not start - 30 <= timestamp <= finish + 30:
            continue
        data = _read_archive_file(manifest.parent, Path("manifest.json"))
        if data is None:
            continue
        run = manifest.parent
        in_window.append(run)
        archive_question = str(json.loads(data).get("research_question") or "").strip()
        if question and question in archive_question:
            by_question.append(run)
        if driver.get("project") in run.parts:
            by_project.append(run)
    candidates = by_question or by_project or in_window
    if len(candidates) != 1:
        raise ReplayError("replay_corpus_attribution_missing_or_ambiguous")
    return candidates[0]


def _corpus_entries(path, pilot_root):
    data = json.loads(path.read_bytes())
    if isinstance(data, dict):
        data = data["runs"]
    if not isinstance(data, list) or not data:
        raise ReplayError("replay_empty_or_invalid_corpus")
    paths = {}
    for entry in data:
        if isinstance(entry, str):
            paths[path.parent / Path(entry).expanduser()] = (None, None)
        elif "path" in entry:
            paths[path.parent / Path(entry["path"]).expanduser()] = (_STATUS.get(entry.get("original_outcome")), entry.get("sha"))
        elif entry.get("original_outcome") == "passed" or entry.get("should_have_delivered_draft") is True:
            paths[_attributed_run(entry, pilot_root)] = (_STATUS.get(entry.get("original_outcome")), entry.get("sha"))
    if not paths:
        raise ReplayError("replay_empty_or_invalid_corpus")
    return paths


def _read_corpus(path, pilot_root):
    return {source: outcome for source, (outcome, _) in _corpus_entries(path, pilot_root).items()}


def compare_replays(base, current):
    previous = {row["run_id"]: row for row in base["runs"]}
    replayed = {row["run_id"]: row for row in current["runs"]}
    diff = {
        "newly_blocked": [],
        "newly_delivered": [],
        "reason_changes": [],
        "only_in_base": sorted(previous.keys() - replayed.keys()),
        "only_in_current": sorted(replayed.keys() - previous.keys()),
        **{outcome: sorted(key for key, row in replayed.items() if row["outcome"] == outcome)
           for outcome in _REPLAY_LIMITS},
    }
    diff["replay_limit_counts"] = {outcome: len(diff[outcome]) for outcome in _REPLAY_LIMITS}
    for run_id in sorted(previous.keys() & replayed.keys()):
        before, after = previous[run_id], replayed[run_id]
        if before["outcome"] in _DELIVERED and after["outcome"] == "blocked":
            diff["newly_blocked"].append(run_id)
        if before["outcome"] not in _DELIVERED and after["outcome"] in _DELIVERED:
            diff["newly_delivered"].append(run_id)
        before_reasons = sorted(before["blocking_reasons"], key=lambda reason: tuple(sorted(reason.items())))
        after_reasons = sorted(after["blocking_reasons"], key=lambda reason: tuple(sorted(reason.items())))
        if before_reasons != after_reasons:
            diff["reason_changes"].append({
                "run_id": run_id, "before": before_reasons, "after": after_reasons,
            })
    return diff


def _public_count(count):
    return "suppressed" if count < 10 else str((count + 5) // 10 * 10)


def _offline(event, args):
    if event.startswith("socket.") or event in {
        "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.fork", "os.forkpty",
    }:
        raise ReplayError("replay_external_execution_refused")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Provide pipeline run directories or --corpus with a JSON list of paths "
            "(also accepts an object with a runs list of path objects). Relative paths "
            "resolve beside the corpus file. Pilot attribution manifests resolve from "
            "--pilot-root using their saved driver summaries. Use the same archive paths "
            "for --compare. Per-run results are written to JSON. Terminal output is aggregate only."
        ),
    )
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--pilot-root", type=Path, default=Path.home() / "easyicu_dev9/users")
    parser.add_argument("--scratch", type=Path, default=os.environ.get("TMPDIR"))
    parser.add_argument("--proof-root", type=Path, help="Private directory of proof bundles keyed by run path hash.")
    parser.add_argument("--output", type=Path, required=True, help="Write the path-hashed JSON result here.")
    parser.add_argument("--compare", type=Path, help="Base replay JSON to compare with the current replays.")
    parser.add_argument("--explain", action="store_true", help="Write typed binding diagnostics to the private JSON report.")
    parser.add_argument("--audit-only", action="store_true", help="Audit with the producing tip's gate modules.")
    args = parser.parse_args()
    if not (args.runs or args.corpus) or args.runs and args.corpus or args.scratch is None:
        parser.error("supply run directories or --corpus and a private --scratch or TMPDIR")

    sys.addaudithook(_offline)
    try:
        paths = _read_corpus(args.corpus, args.pilot_root.resolve()) if args.corpus else dict.fromkeys(args.runs)
        sources = {child.absolute(): original for path, original in paths.items()
                   for child in _pipeline_runs(path.expanduser())}
        output = args.output.expanduser().resolve()
        if any(output.is_relative_to(source.resolve()) for source in (*paths, *sources)):
            raise ReplayError("replay_output_inside_archive")
        _private_directory(output.parent)
        rows = sorted(
            (replay_run(source, scratch=args.scratch, proofs=proof_directory(args.proof_root, source),
                        explain=args.explain, repair=not args.audit_only)
             for source in sources),
            key=lambda row: row["run_id"],
        )
        original_by_hash = {_run_id(path.resolve()): status for path, status in sources.items() if status}
        for row in rows:
            row["original_outcome"] = original_by_hash.get(row["run_id"], row["original_outcome"])
        totals = {
            outcome: sum(row["outcome"] == outcome for row in rows)
            for outcome in (*_DELIVERED, "blocked", *_REPLAY_LIMITS)
        }
        payload = {
            "schema_version": _SCHEMA,
            "totals": totals,
            "original_deliveries_now_blocked": sum(
                row["original_outcome"] in _DELIVERED and row["outcome"] == "blocked"
                for row in rows
            ),
            "original_deliveries_with_replay_limits": {
                outcome: [row["run_id"] for row in rows
                          if row["original_outcome"] in _DELIVERED and row["outcome"] == outcome]
                for outcome in _REPLAY_LIMITS
            },
            "runs": rows,
        }
        if args.compare:
            base = json.loads(args.compare.read_bytes())
            if base.get("schema_version") != _SCHEMA:
                raise ReplayError("replay_invalid_comparison_schema")
            payload["comparison"] = compare_replays(base, payload)
        with tempfile.TemporaryDirectory(prefix="replay-report-", dir=output.parent) as private:
            staged = Path(private) / "report.json"
            staged.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            staged.chmod(0o600)
            os.replace(staged, output)
        print(" ".join(f"{outcome}={_public_count(count)}" for outcome, count in totals.items()))
    except ReplayError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (OSError, TypeError, ValueError, KeyError):
        print("replay_invocation_failed", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
