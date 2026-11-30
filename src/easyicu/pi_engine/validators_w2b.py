"""Read-only PI adapters for the legacy scientific and reporting validators.

Owner diagnostics can contain raw labels, clinical values or paths. Project
them to findings with fixed text and artifact coordinates before dispatch.
"""

from __future__ import annotations

import re
import json
import ast
import os
from math import isfinite
import stat
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import suppress
from functools import partial
from inspect import signature
from io import BytesIO
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Annotated, Any, Literal, TypeVar

import pandas as pd
from pyarrow.parquet import ParquetFile
from pydantic import (
    BeforeValidator,
    Field,
    FiniteFloat,
    StrictInt,
    ValidationError,
    StrictBool,
    TypeAdapter,
    create_model,
)
from pydantic.json_schema import WithJsonSchema

from easyicu.research_agent.audits import manuscript_claims, nominal_groups
from easyicu.research_agent.audits.figures import FigureSourceDataValidator
from easyicu.research_agent.audits.publication import (
    PublicationClaimAuditor,
    ReplicationDesignAuditor,
)
from easyicu.research_agent.schema import PaperProfile
from easyicu.research_agent.audits.validators import ConceptUsageAuditor
from easyicu.research_agent.authority.numeric_claim_identity import NumericClaim
from easyicu.research_agent.canonical_json import canonical_json
from easyicu.research_agent.concept_dict_audit import verify_recorded_dict_match
from easyicu.research_agent.contracts.product_files import (
    DeliveryRequest,
    HostDeliveryKind,
    delivery_requests,
)
from easyicu.research_agent.gates import (
    figure_privacy,
    interval_method,
    method_compatibility,
    preflight,
    visual_qa,
)
from easyicu.research_agent.icu_rules import classify_variable
from easyicu.research_agent.literature import LiteratureBundle
from easyicu.research_agent.authority.filesystem import (
    AnchoredDirectory,
    AuthorityFilesystemError,
)
from easyicu.research_agent.methods import source_status
from easyicu.research_agent.planning.population_compile import compile_population
from easyicu.research_agent.planning.population_spec import PopulationSpec
from easyicu.research_agent.planning.question_requirements import (
    QuestionRequirementsError,
    judge_recorded_requirements,
)
from easyicu.research_agent.planning.requirement_typing import (
    contract as typing_contract,
    matcher,
)
from easyicu.research_agent.planning.robustness_contract import RobustnessSpec
from easyicu.research_agent.planning.robustness_independence import (
    panel_row_duplicates_primary,
    robustness_spec_is_independent,
)
from easyicu.research_agent.planning.target_trial_compile import compile_target_trial
from easyicu.research_agent.planning.target_trial_spec import TargetTrialSpec
from easyicu.research_agent.reporting import (
    manuscript_labels,
    manuscript_literature,
    manuscript_quality,
    reporting_checklist,
    robustness_consistency,
)
from easyicu.research_agent.reporting.figure_claim_boundaries import (
    FigureClaimBoundaryAudit,
    build_figure_claim_boundary_audit,
)
from easyicu.research_agent.reporting.manuscript_sentence_context import sentence_spans
from easyicu.research_agent.research_context.typed import (
    ResearchContextAuthority,
    parse_research_context,
)
from easyicu.research_agent.review.step_semantics import (
    summarize_step_scientific_semantics,
)
from easyicu.research_agent.robustness.panel import RobustnessPanel, row_was_estimated
from easyicu.research_agent.schema import (
    RESEARCH_CONTEXT_SCHEMA_VERSION,
    AnalysisPlan,
    AnalysisStep,
    ConceptDescriptor,
    EvidenceRecord,
    ReplicationDeviationReport,
    ResearchContext,
)
from easyicu.research_agent.trajectory.contract import trajectory_script_findings

from easyicu.runtime.platform_compat import SecureDirectory

from .builder_context import to_research_context
from .receipts import (
    private_flow,
    read_analysis,
    read_builder_definitions,
    read_population_context,
)
from math import isfinite
from easyicu.research_agent.intake import materialized_metadata
from .advisories import _footer
from .contracts import ResultTable, ToolContext, ToolResult, ToolSpec
from .discovery_safeguards import _db, _error
from .guard import _identifier, safe_file_part
from . import target_trial_binding as _trial_bind
from .validator_rules import read_rule
from .validators import (
    _BIB,
    _MANUSCRIPT,
    _PDF,
    _RESULTS,
    _Finding,
    _NoParams,
    _feedback,
    _finite_float,
    _finding,
    _manuscript_unavailable,
    _read,
    _read_results,
    _results_unreadable,
)
from .validators import _unique_fields

_CODE = "code/"
_CONTEXT = "research_context"
_SUMMARY = "step_summary"
_PLAN = "analysis_plan"
_REVIEW_STEP = AnalysisStep(step_id="analysis", intent="Review an analysis script")


_T = TypeVar("_T")
_Opaque = Annotated[_T, WithJsonSchema({"type": "object"})]


class _Script(_NoParams):
    script_path: str = Field(description="Relative .py in code/")
    step: _Opaque[AnalysisStep] | None = None


def _parse_context(value: Any) -> ResearchContextAuthority:
    if isinstance(value, ResearchContext):
        value = value.model_dump(mode="json")
    if isinstance(value, Mapping) and "schema_version" not in value:
        value = {"schema_version": RESEARCH_CONTEXT_SCHEMA_VERSION, **value}
    try:
        return parse_research_context(value)
    except ValueError:
        # A tool argument error may be reported to the model. Keep owner
        # diagnostics that mention raw coordinates on the host.
        raise ValueError("Invalid recorded research context.") from None


_RecordedContext = Annotated[ResearchContextAuthority, BeforeValidator(_parse_context)]


class _Context(_NoParams):
    context: _RecordedContext = Field(
        description="Recorded aggregate research context."
    )


class _ContextScript(_Script, _Context):
    pass


class _Summary(_NoParams):
    summary: dict[str, Any] = Field(
        description="Aggregate step summary including observation-semantics and timing receipts."
    )


class _Trial(_Context):
    trial: TargetTrialSpec
    population: PopulationSpec


class _Variants(_Context):
    plan: AnalysisPlan | None = None
    variants: list[dict[str, Any]] = Field(
        description="Serialized RobustnessSpec variants."
    )
    model_variables: list[str] = Field(default_factory=list)


class _Panel(_NoParams):
    panel: dict[str, Any] = Field(
        description="Recorded aggregate robustness panel, including its fitted and unestimated variants."
    )


class _Labels(_NoParams):
    labels: dict[str, str] = Field(default_factory=dict)
    context: _RecordedContext | None = None
    language: str | None = None
    group_scopes: list[str] = Field(default_factory=list)
    figure_captions: list[str] = Field(default_factory=list)
    figure_labels: list[str | manuscript_labels.ReaderFigureText] = Field(
        default_factory=list
    )


class _Calibration(_NoParams):
    _from_records: bool = False
    claims: list[NumericClaim] = Field(
        default_factory=list,
        description="Verified numeric claim coordinates for a bound manuscript.",
    )
    evidence_by_path: dict[str, str] = Field(default_factory=dict)


class _Completeness(_NoParams):
    plan: AnalysisPlan | None = None


class _ManuscriptReview(_Completeness):
    strategy: Literal["sections", "review"] = "sections"


class _Literature(_NoParams):
    literature: _Opaque[LiteratureBundle]


class _Checklist(_Completeness):
    evidence_records: list[EvidenceRecord] = Field(default_factory=list)
    task_kind: str | None = None
    database: str | None = None
    items: list[str] = Field(
        default_factory=list,
        description="Optional checklist item coordinates, for example strobe/1a.",
    )


class _FigurePrivacy(_NoParams):
    source: ResultTable
    rendered_text: list[str] = Field(
        default_factory=list,
        description="Rendered figure titles, labels and annotations.",
    )


class _FigureSource(_NoParams):
    source: ResultTable
    upstream_table: str = Field(
        description="ID of the bound aggregate table in the results document."
    )


class _Boundaries(_NoParams):
    audit: FigureClaimBoundaryAudit = Field(
        description="Recorded figure and panel claim-boundary audit."
    )


class _Visual(_NoParams):
    figure_path: str = Field(
        description="Relative path of an editable SVG under figures/."
    )
    expected_numeric: dict[str, FiniteFloat] = Field(default_factory=dict)
    strategy: Literal["local", "external"] = "local"


class _Question(_NoParams):
    plan: _Opaque[AnalysisPlan]
    record: dict[str, Any] = Field(
        description="Recorded question-requirements artifact."
    )


class _TypedRequirement(_NoParams):
    requirement: typing_contract.RequirementKey | None
    authority: _Opaque[typing_contract.FactAuthority]
    dictionary: _Opaque[typing_contract.DictionarySnapshot]
    facts: tuple[_Opaque[typing_contract.HostFact], ...] = ()
    gaps: tuple[_Opaque[typing_contract.VerifiedGap], ...] = ()


class _Deliverables(_NoParams):
    question: str | None = None
    present: list[HostDeliveryKind] | None = Field(
        default=None,
        description="Recorded packaged products, if outside the standard workspace layout.",
    )


class _Replication(_NoParams):
    deviations: ReplicationDeviationReport


class _Dictionary(_NoParams):
    manifest: dict[str, Any] = Field(
        description="Extraction manifest with its recorded concept dictionary fingerprint."
    )


def _workspace_file(path: str, directory: str, suffix: str) -> str:
    parts = path.split("/")
    if (
        len(parts) < 2
        or parts[0] != directory
        or PurePosixPath(path).suffix != suffix
        or not all(safe_file_part(part) for part in (parts[0], parts[-1]))
        or any(part in {"", ".", ".."} or "\\" in part or ":" in part for part in parts)
    ):
        raise ValueError("Unexpected workspace artifact path")
    return path


def _script(
    audit: Callable[..., Iterable[_Finding]],
    params: _Script,
    ctx: ToolContext,
) -> ToolResult:
    try:
        path = _workspace_file(params.script_path, "code", ".py")
        text = _read(ctx.workspace, path).decode("utf-8")
        tree = ast.parse(text)
    except (OSError, ValueError, SyntaxError, RecursionError):
        return _feedback(
            [
                _finding(
                    "analysis_script_unreadable",
                    "The analysis script could not be parsed.",
                    "Provide a readable Python script under the workspace code directory.",
                    _CODE,
                )
            ]
        )
    return _feedback(audit(text, tree, params))


def _location(detail: dict[str, Any]) -> str:
    line = detail.get("line") or next(iter(detail.get("lines") or ()), None)
    return f"{_CODE}#L{line}" if type(line) is int and line > 0 else _CODE


def _coercion(_text: str, tree: ast.Module, _params: _Script) -> Iterator[_Finding]:
    for finding in preflight._lossy_numeric_coercion_findings(tree):
        for issue in (finding.detail or {}).get("issues", ()):
            yield _finding(
                "lossy_numeric_coercion",
                "Numeric coercion can silently drop observed values.",
                "Fail closed on newly invalid values before filtering or validating the parsed data.",
                _location(issue),
            )
    for finding in preflight._scalar_cast_before_reduction_findings(tree):
        yield _finding(
            "scalar_cast_before_reduction",
            "A boolean mask is reduced or cast in the wrong order.",
            "Combine the masks before reducing and casting the resulting count.",
            _location(finding.detail or {}),
        )


def _imputation(_text: str, tree: ast.Module, params: _Script) -> Iterator[_Finding]:
    for finding in preflight._single_imputation_findings(
        tree, params.step or _REVIEW_STEP
    ):
        detail = finding.detail or {}
        yield _finding(
            detail["reason"],
            "The script uses an ad hoc single-value imputation.",
            "Use the declared missing-data method or a fitted preprocessing pipeline.",
            _location(detail),
        )


def _aggregations(
    text: str, _tree: ast.Module, params: _ContextScript
) -> Iterator[_Finding]:
    for finding in ConceptUsageAuditor().audit(
        context=params.context, script_text=text, step=params.step
    ):
        yield _finding(
            "variable_aggregation_mismatch",
            "A clinical aggregation or fill needs review.",
            "Use a summary appropriate to the recorded variable kind and document any missing-value handling.",
            _CODE,
            severity="error" if finding.severity == "error" else "warning",
        )


def _nominal(
    _text: str, tree: ast.Module, params: _ContextScript
) -> Iterator[_Finding]:
    for finding in nominal_groups.nominal_group_findings(
        context=params.context,
        step=params.step,
        tree=tree,
        alias_map={},
        validator="nominal_groups",
    ):
        yield _finding(
            (finding.detail or {})["kind"],
            "Nominal group codes are treated as numeric or ordered values.",
            "Use categorical contrasts with a reference group, or a justified ordinal grouping.",
            _CODE,
        )


def _method(text: str, _tree: ast.Module, params: _ContextScript) -> Iterator[_Finding]:
    if method_compatibility.detect_forbidden_pattern_usage(
        text, params.context, params.step
    ):
        yield _finding(
            "variable_method_mismatch",
            "The script uses an estimator or procedure incompatible with the analysis metadata.",
            "Review variable kinds and use a compatible estimator and a bounded computation.",
            _CODE,
        )


def _interval(_text: str, tree: ast.Module, _params: _Script) -> Iterator[_Finding]:
    # Give the owner its canonical metadata token for plain-language aliases.
    # Its statsmodels provenance checks still decide if the label is inconsistent.
    aliases = {
        "profile likelihood",
        "profile likelihood interval",
        "profile likelihood ci",
    }
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.casefold().strip().replace("-", " ").replace("_", " ")
            in aliases
        ):
            node.value = "profile_normal"
    for finding in interval_method.confidence_interval_method_findings(tree):
        for occurrence in (finding.detail or {}).get("occurrences", ()):
            yield _finding(
                "confidence_interval_method_mislabeled",
                "The interval calculation does not support the profile likelihood label.",
                "Verify the interval construction, confidence level and reference distribution.",
                _location(occurrence),
            )


_EVENT_ISSUES = {
    "event_timing_indeterminate": "Event timing audit is indeterminate.",
    "observation_semantics_receipt_missing": "The missingness audit has no observation-semantics receipt.",
    "event_partition_incomplete": "The receipt lacks a complete event-presence partition.",
    "event_partition_not_closed": "The present and absent event counts do not reconcile.",
    "event_receipt_contradictory": "The event-presence receipt contains contradictory records.",
    "conditional_time_partition_incomplete": "The conditional event-time partition is incomplete.",
    "conditional_time_denominator_not_closed": "The event-time eligibility counts do not reconcile.",
    "conditional_time_eligible_count_not_closed": "The event-time missingness counts do not reconcile within the eligible denominator.",
    "event_absent_with_time": "Event times were recorded for observations marked event-absent.",
    "event_time_before_origin": "Some reported event times precede the declared origin.",
    "temporal_validity_blocked": "The source temporal validity receipt records unresolved timing problems.",
}


_SOURCE_STATUS_FILE = "observation_semantics_audit.json"
_SOURCE_AUDIT_ERRORS = (KeyError, OSError, ValueError, RecursionError)
_SOURCE_STATUS = {
    "binary_event_presence": source_status.reconcile_binary_event_presence,
    "measurement_source_status": source_status.reconcile_measurement_source_status,
    "conditional_event_time": source_status.reconcile_conditional_event_time,
}


def _source_audits(ctx):
    try:
        record = json.loads(
            _read(ctx.private_dir, _SOURCE_STATUS_FILE),
            object_pairs_hook=_unique_fields,
            parse_float=_finite_float,
            parse_constant=_finite_float,
        )
    except FileNotFoundError:
        return {}
    audits = TypeAdapter(dict[str, dict[str, Any]]).validate_python(
        record["observation_semantics_audit"] if isinstance(record, dict) else None
    )
    if "table_path" not in record:
        return audits
    upgraded = {}
    for strategy, audit in audits.items():
        columns = {k: v for k, v in audit.items() if k.endswith("_column")}
        key = canonical_json([record["table_path"], strategy, columns])
        upgraded[key] = dict(audit, status_table=record["status_table"])
    return upgraded


def _source_status(summary, ctx) -> ToolResult:
    from .tools_results import _workspace_lock

    strategy = summary["strategy"]
    reconcile = _SOURCE_STATUS[strategy]
    table_path = TypeAdapter(str).validate_python(summary["table_path"], strict=True)
    path = Path(_workspace_file(table_path, "tables", ".parquet"))
    columns = TypeAdapter(dict[str, str]).validate_python(summary["columns"])
    if "minimum_time" in columns or any(map(_identifier, columns.values())):
        raise ValueError("Invalid source status columns.")
    options = {}
    if "minimum_time" in summary:
        options["minimum_time"] = TypeAdapter(FiniteFloat).validate_python(
            summary["minimum_time"]
        )
    signature(reconcile).bind(None, **columns, **options)
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    result = None
    try:
        with SecureDirectory(ctx.workspace / path.parent) as directory:
            fd = directory.open(path.name, flags)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("Expected a private regular table file.")
                with os.fdopen(fd, "rb", closefd=False) as handle:
                    projected = ParquetFile(handle).read(columns=list(columns.values()))
            finally:
                os.close(fd)
        frame = projected.to_pandas(ignore_metadata=True)
        result = reconcile(frame, **columns, **options)
    finally:
        private = ctx.private_dir
        if private is not None:
            with _workspace_lock(private), AnchoredDirectory.open(private) as directory:
                audits = {}
                with suppress(*_SOURCE_AUDIT_ERRORS):
                    audits = _source_audits(ctx)
                key = canonical_json([path.as_posix(), strategy, columns])
                if result is not None:
                    rows = json.loads(result.status_table.to_json(orient="records"))
                    audits[key] = dict(result.audit, status_table=rows)
                if result is not None or audits.pop(key, None) is not None:
                    payload = json.dumps({"observation_semantics_audit": audits})
                    directory.replace_bytes(_SOURCE_STATUS_FILE, payload.encode())
    counts = {
        re.sub(r"\W+", "_", row.source_status) + "_n": row.count
        for row in result.status_table.itertuples(index=False)
    }
    return ToolResult(status="ok", summary="Source status reconciled.", data=counts)


def _events(params: _Summary, ctx: ToolContext) -> ToolResult:
    if params.summary.keys() & {"strategy", "table_path"}:
        try:
            return _source_status(params.summary, ctx)
        except (*_SOURCE_AUDIT_ERRORS, TypeError, AuthorityFilesystemError):
            return ToolResult(
                status="error",
                error_code="pe_source_status_contradiction",
                summary="Could not reconcile the declared source status.",
            )
    summary = summarize_step_scientific_semantics(params.summary)
    fix = "Reconcile event presence and conditional timing with the recorded source semantics."
    observations = params.summary.get("observation_semantics_audit")
    receipts = observations.values() if isinstance(observations, dict) else ()
    if params.summary.get("absence_semantics") == "absent_row_is_unmeasured" or any(
        isinstance(record, dict)
        and record.get("absence_semantics") == "absent_row_is_unmeasured"
        for record in receipts
    ):
        fix = "Keep unmeasured observations separate from confirmed event absence when reconciling the receipt."
    findings = [
        _finding(issue.code, _EVENT_ISSUES[issue.code], fix, _SUMMARY)
        for issue in summary.issues
        if issue.code in _EVENT_ISSUES
        and not (
            issue.code == "observation_semantics_receipt_missing"
            and params.summary.get("interpretation_class")
            == "missingness_measurement_audit"
        )
    ]
    codes = set()
    audit = params.summary.get("population_context_audit")
    additional = tuple(audit.values()) if isinstance(audit, dict) else ()
    for receipt in (*receipts, *additional):
        if isinstance(receipt, dict):
            explicit = receipt.get("findings")
            if isinstance(explicit, list):
                codes.update(code for code in explicit if isinstance(code, str))
            for code in ("event_time_before_origin", "event_absent_with_time"):
                count = receipt.get(f"{code}_n")
                if type(count) is int and count > 0:
                    codes.add(code)
    codes.update(finding["code"] for finding in findings)
    if (
        any(metric.before_origin_n for metric in summary.metrics)
        and "event_time_before_origin" not in codes
    ):
        findings.append(
            _finding(
                "event_time_before_origin_reported",
                "Some reported event times precede the declared origin.",
                "Resolve their eligibility against the recorded origin and protocol.",
                _SUMMARY,
                severity="warning",
            )
        )
    for code in sorted((codes & _EVENT_ISSUES.keys()) - {f["code"] for f in findings}):
        findings.append(
            _finding(
                code,
                _EVENT_ISSUES[code],
                fix,
                _SUMMARY,
                severity="warning" if code == "event_timing_indeterminate" else "error",
            )
        )
    result = _feedback(list({f["code"]: f for f in findings}.values()))
    blocking = any(finding["severity"] == "error" for finding in findings)
    result.data["review_status"] = "blocked" if blocking else "pass"
    return result


def _zeros(params: _Context, _ctx: ToolContext, *, recorded=None) -> ToolResult:
    items = (
        manuscript_quality._physiologic_zero_open_items(params.context)
        if recorded is None
        else filter(None, recorded.values())
    )
    return _feedback(
        _finding(
            "registered_physiologic_exact_zero",
            "A registered measurement has potentially impossible recorded zeros.",
            "Check source coding and disclose the unresolved measurement issue.",
            _CONTEXT,
            severity="warning",
        )
        for _ in items
    )


def _tnum(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and isfinite(v)


def _trajectory_rows(table: ResultTable) -> list[dict[str, Any]]:
    cols = table.columns
    return [dict(zip(cols, r)) for r in table.rows if len(r) == len(cols)]


def _trajectory_token(value: object) -> str:
    return str(value).strip() if type(value) in (int, str) else ""


def _trajectory_stability(table: ResultTable) -> Iterator[str]:
    rows, columns = _trajectory_rows(table), set(table.columns)
    ids = {_trajectory_token(r.get("resample_id")) for r in rows}
    if "" in ids or len(ids) < 2 or len(ids) != len(table.rows):
        yield "cluster_stability_resamples_invalid"
    fields = ("seed", "refit_model_id", "sample_id_hash", "sampling_method")
    for key in columns.intersection(fields):
        tokens = {_trajectory_token(r[key]) for r in rows}
        if "" in tokens or (key != "sampling_method" and len(tokens) != len(rows)):
            yield "cluster_stability_provenance_invalid"
            break
    ari_key = "adjusted_rand_index" if "adjusted_rand_index" in columns else "ari"
    for row in rows:
        ari = row.get(ari_key)
        counts = [row[key] for key in ("sample_n", "n_overlap") if key in columns]
        bad_counts = (
            any(type(n) is not int or n < 2 for n in counts) or len(set(counts)) > 1
        )
        if not _tnum(ari) or not -1 <= ari <= 1 or bad_counts:
            yield "cluster_stability_replay_mismatch"
            break


def _trajectory_outcome(
    table: ResultTable, sizes: ResultTable | None, half_step: float
) -> str | None:
    cols, rows = set(table.columns), _trajectory_rows(table)
    binary = {"event_n", "outcome_rate"} <= cols
    continuous = {"summary_statistic", "value"} <= cols
    if not {"cluster", "n", "outcome_n"} <= cols or not (binary or continuous):
        return "outcome_by_cluster_schema_missing"
    mismatch = "outcome_by_cluster_replay_mismatch"
    clusters = {_trajectory_token(r["cluster"]) for r in rows}
    if not clusters or "" in clusters or len(clusters) != len(table.rows):
        return mismatch
    size_by_cluster = {}
    if sizes is not None:
        key = "cluster" if "cluster" in sizes.columns else "group"
        size_rows = _trajectory_rows(sizes)
        for row in size_rows:
            cluster, n = _trajectory_token(row.get(key)), row.get("n")
            if not cluster or cluster in size_by_cluster or type(n) is not int:
                return mismatch
            size_by_cluster[cluster] = n
        if len(size_rows) != len(sizes.rows) or size_by_cluster.keys() != clusters:
            return mismatch
    for row in rows:
        n, observed = row["n"], row["outcome_n"]
        if type(n) is not int or type(observed) is not int or not 0 < observed <= n:
            return mismatch
        if (
            sizes is not None
            and n != size_by_cluster[_trajectory_token(row["cluster"])]
        ):
            return mismatch
        if not binary:
            statistic = str(row["summary_statistic"]).strip().lower()
            if statistic not in {"mean", "median"} or not _tnum(row["value"]):
                return mismatch
            continue
        events, rate = row["event_n"], row["outcome_rate"]
        counts_ok = type(events) is int and 0 <= events <= observed
        if not counts_ok or not _tnum(rate) or not 0 <= rate <= 1:
            return mismatch
        lo = max(0.0, events - half_step) / max(1.0, observed + half_step)
        hi = min(1.0, (events + half_step) / max(1.0, observed - half_step))
        if not lo - 1e-6 <= rate <= hi + 1e-6:
            return mismatch
    return None


def _trajectory_tool(params: _ContextScript, ctx: ToolContext) -> ToolResult:
    script = _script(_trajectory, params, ctx)
    try:
        doc = _optional_results(ctx)
    except (OSError, ValueError):
        return _feedback([_results_unreadable(), *script.data["findings"]])
    tables = {t.id: t for t in doc.tables} if doc else {}
    stab = tables.get("cluster_stability") or tables.get("trajectory_stability")
    outcome = tables.get("outcome_by_cluster") or tables.get("cluster_outcomes")
    estimates = doc and any(
        e.method == "observed_data_diagonal_gmm_profile" for e in doc.estimates
    )
    if not (estimates or stab or outcome):
        try:
            receipt = read_analysis(ctx)
            calls = receipt.get("analyses", []) if isinstance(receipt, dict) else None
            if not isinstance(calls, list):
                raise ValueError
        except (OSError, ValueError):
            issue = _finding(
                "analysis_receipts_unreadable",
                "The analysis call receipt could not be read.",
                "Regenerate the analysis call receipt.",
                "receipts/analysis_calls.json",
            )
            return _feedback([issue, *script.data["findings"]])
        tool = "pe_methods_trajectory"
        if not any(isinstance(a, dict) and a.get("tool") == tool for a in calls):
            return script
    codes = list(_trajectory_stability(stab)) if stab else ["cluster_stability_missing"]
    if outcome:
        sizes = (
            tables.get("analysis_groups")
            or tables.get("cluster_sizes")
            or tables.get("groups")
        )
        step = ctx.config.round_to
        code = _trajectory_outcome(outcome, sizes, step / 2 if step > 1 else 0)
        if code:
            codes.append(code)
    findings = script.data["findings"]
    for code in codes:
        msg = code.replace("_", " ").capitalize()
        findings.append(_finding(code, msg, "Review trajectory tables.", "/tables"))
    result = _feedback(findings)
    result.data["more_findings"] |= script.data["more_findings"]
    return result


def _trajectory(
    text: str, _tree: ast.Module, params: _ContextScript
) -> Iterator[_Finding]:
    for finding in trajectory_script_findings(
        context=params.context, step=params.step, script_text=text
    ):
        if (finding.detail or {}).get("kind") == "trajectory_future_imputation":
            yield _finding(
                "trajectory_future_imputation",
                "An earlier window can consume a future observation.",
                "Use a declared past-only strategy or preserve missing windows.",
                _CODE,
            )
        else:
            yield _finding(
                "trajectory_zero_imputation",
                "An unobserved trajectory window is imputed as zero.",
                "Preserve observed-window membership and use a justified missingness representation.",
                _CODE,
            )


def _trial(params: _Trial, _ctx: ToolContext) -> ToolResult:
    population = compile_population(
        params.population,
        params.context,
        time_zero_hours=params.trial.time_zero.hours_after_icu_admission,
    )
    trial = compile_target_trial(params.trial, params.context, population=population)
    return _feedback(
        _finding(
            "target_trial_binding_incomplete",
            "A target trial element cannot be supported by the recorded protocol and inputs.",
            "Check treatment capture, timing, the population, and baseline confounder availability.",
            f"{_PLAN}/target_trial/{blocker.source}/{blocker.reason}",
        )
        for blocker in trial.approval_blockers
    )


def _independence(params: _Variants, _ctx: ToolContext) -> ToolResult:
    return _feedback(
        _finding(
            "robustness_variant_repeats_primary",
            "The sensitivity specification does not establish an independent variant.",
            "Use a meaningful change to the primary specification and document the affected inputs.",
            f"{_PLAN}/robustness/{index}",
        )
        for index, raw in enumerate(params.variants)
        if not robustness_spec_is_independent(
            RobustnessSpec.from_dict(raw),
            context=params.context,
            plan=params.plan,
            model_variables=params.model_variables,
        )
    )


def _manuscript(
    audit: Callable[..., Iterable[_Finding]],
    params: _NoParams,
    ctx: ToolContext,
    retry: bool = False,
) -> ToolResult:
    try:
        text = _read(ctx.workspace, _MANUSCRIPT).decode("utf-8")
        if not text.strip():
            raise ValueError("Empty manuscript")
    except FileNotFoundError:
        if audit in (_reader_labels, _literature):
            from .validators import _no_manuscript

            if _no_manuscript(ctx, False):
                result = _feedback(audit("", params, ctx))
                if _no_manuscript(ctx, False):
                    result.data["not_applicable"] = "no_manuscript"
                    return result
                if not retry:
                    return _manuscript(audit, params, ctx, True)
                return _feedback(
                    [_manuscript_unavailable("manuscript/"), *audit("", params, ctx)]
                )
        return _feedback(
            [
                _manuscript_unavailable("manuscript/"),
                *(audit("", params, ctx) if retry else ()),
            ]
        )
    except (OSError, ValueError):
        return _feedback(
            [
                _manuscript_unavailable(_MANUSCRIPT),
                *(audit("", params, ctx) if retry else ()),
            ]
        )
    return _feedback(audit(text, params, ctx))


def _definitions(text: str, params: _Context, _ctx: ToolContext) -> Iterator[_Finding]:
    for _ in manuscript_labels.audit_recorded_definitions(text, params.context):
        yield _finding(
            "recorded_definition_mismatch",
            "A manuscript definition is inconsistent with or lacks a recorded definition.",
            "Use the documented threshold, time window and observation semantics.",
            _MANUSCRIPT,
        )


def _calibration_finding() -> _Finding:
    return _finding(
        "calibration_direction_mismatch",
        "The prose disagrees with the recorded calibration metric.",
        "Compare the recorded slope or intercept with its ideal and the registered tolerance.",
        _MANUSCRIPT,
    )


def _calibration(
    text: str, params: _Calibration, ctx: ToolContext
) -> Iterator[_Finding]:
    if params.claims:
        for _ in manuscript_claims.audit_calibration_directions(
            text,
            params.claims,
            evidence_by_path=params.evidence_by_path,
        ):
            yield _calibration_finding()
        return
    try:
        document = _read_results(ctx)
    except (OSError, ValueError, RecursionError):
        yield _results_unreadable()
        return
    values: dict[manuscript_claims.PredictionMetricId, dict[str, float]] = {}
    for estimate in document.estimates:
        metric = manuscript_claims.registered_prediction_metric_id(estimate.measure)
        if (
            metric in manuscript_claims.CALIBRATION_IDEALS
            and estimate.supported
            and estimate.estimate is not None
        ):
            values.setdefault(metric, {})[estimate.id] = estimate.estimate
    prose = re.sub(r"(?<=\d)\)(\[\^[^]\n]+\])", r"\1)", text)
    prose = re.sub(r"(?i)(slope|intercept)\s*(\[\^[^]\n]+\])", r"\1 0\2", prose)
    footnotes = dict(manuscript_claims._FOOTNOTE_DEFINITION_RE.findall(text))
    for match, _sentence in manuscript_claims._calibration_direction_claims(prose):
        metric = manuscript_claims.PredictionMetricId(
            f"calibration_{match['metric'].casefold()}"
        )
        accepted = (
            {"1", "one"} if metric.value == "calibration_slope" else {"0", "zero"}
        )
        reference = match["reference"]
        if reference and reference.casefold().split(".")[0] not in accepted:
            continue
        # PI has no evidence-footnote coordinate for an individual estimate.
        # Use a result only when the typed document supplies one candidate.
        registered = values.get(metric, {})
        note = footnotes.get(match["footnote"], "")
        evidence = note.partition("evidence=")[2].split(";")[0].strip()
        candidates = [v for k, v in registered.items() if not evidence or k == evidence]
        expected = {
            manuscript_claims.calibration_direction(metric, v) for v in candidates
        }
        direction = manuscript_claims._CALIBRATION_DIRECTIONS[
            match["direction"].casefold()
        ]
        if not expected:
            yield _missing(_MISSING_PRODUCERS["calibration_direction"])
        elif len(expected) == 1 and direction not in expected:
            yield _calibration_finding()


def _sensitivity(text: str, params: _Panel, _ctx: ToolContext) -> Iterator[_Finding]:
    panel = RobustnessPanel.from_dict(params.panel)
    rows = robustness_consistency.independent_panel_rows(panel)
    expected = sum(row_was_estimated(row) for row in rows) if rows is not None else None
    for span in sentence_spans(text):
        if span.section not in {"abstract", "methods", "results"}:
            continue
        for count in robustness_consistency.sensitivity_sentence_counts(
            text[span.start : span.end],
            registered_totals=() if expected is None else (expected,),
        ):
            total_mismatch = count.is_grid_total and count.value != expected
            if total_mismatch or (expected is not None and count.value > expected):
                yield _finding(
                    "sensitivity_count_mismatch",
                    "A claimed sensitivity count is unsupported by the recorded fits.",
                    "Count independent, estimated variants and label subsets explicitly.",
                    _MANUSCRIPT,
                )


def _reader_labels(text: str, params: _Labels, ctx: ToolContext) -> Iterator[_Finding]:
    try:
        document = _read_results(ctx)
    except FileNotFoundError:
        document = None
    except (OSError, ValueError, RecursionError):
        yield _results_unreadable()
        document = None
    tables = (
        [
            SimpleNamespace(
                caption=table.title, columns=table.columns, rows=table.rows, notes=()
            )
            for table in document.tables
        ]
        if document
        else []
    )
    for item in manuscript_labels.audit_reader_display_labels(
        text,
        params.labels,
        context=params.context,
        language=params.language,
        group_scopes=params.group_scopes,
        tables=tables,
        figure_captions=params.figure_captions,
        figure_labels=params.figure_labels,
    ):
        location = (
            _RESULTS
            if item.surface.startswith("table")
            else "figures/"
            if item.surface.startswith("figure")
            else _MANUSCRIPT
        )
        yield _finding(
            "reader_display_label_issue",
            "A reader-facing term or category needs a registered display label.",
            "Replace internal codes with reader-facing terms and define the category levels.",
            location,
            severity="error" if item.blocking else "warning",
        )


def _completeness(
    text: str, params: _Completeness, ctx: ToolContext
) -> Iterator[_Finding]:
    report = manuscript_quality.audit_manuscript_quality(
        text,
        analysis_plan=params.plan,
        require_administrative_sections=False,
        require_section_completeness=True,
    )
    required_statements = read_rule(
        "manuscript_completeness", skills_dir=ctx.skills_dir
    )
    for item in report.findings:
        if item.code in required_statements:
            # Section names from these owner codes are fixed reporting labels.
            yield _finding(
                "manuscript_section_incomplete",
                "A required section or structured abstract label lacks substantive prose.",
                "Complete the required reporting section with evidence-backed prose.",
                f"{_MANUSCRIPT}#{item.section}",
            )


def _manuscript_review(params: _ManuscriptReview, ctx: ToolContext) -> ToolResult:
    if params.strategy == "sections":
        return _manuscript(_completeness, params, ctx)

    from . import tools_results
    from .validators import _MAX_TEXT_BYTES, _unique_fields

    def read(path: str) -> bytes:
        with tools_results._open_artifact(ctx.workspace, path) as handle:
            data = handle.read(_MAX_TEXT_BYTES + 1)
        if len(data) > _MAX_TEXT_BYTES:
            raise ValueError("Oversized review evidence")
        return data

    try:
        data = json.loads(read(_RESULTS), object_pairs_hook=_unique_fields)
        document = tools_results.ResultsDocument.model_validate(
            data, strict=True, context={"min_cell": ctx.config.min_cell}
        )
        bibliography = False
        with suppress(FileNotFoundError, UnicodeDecodeError):
            valid, entries = tools_results._parse_bibtex(read(_BIB).decode("utf-8"))
            bibliography = valid and bool(entries)
        review = tools_results._advisory_review(
            document, tools_results._analysis_status(document, ctx), ctx, bibliography
        )
    except (OSError, ValueError, TypeError, AttributeError, KeyError, RecursionError):
        return ToolResult(
            status="ok",
            summary="Recorded evidence could not be reviewed.",
            data={"advisory_review": None, "findings": []},
        )
    report = review.model_dump(exclude={"counts"})
    report["critiques"] = {
        c["reviewer"]: {**c, "comments": {f["topic"]: f for f in c["comments"]}}
        for c in report["critiques"]
    }
    return ToolResult(
        status="ok",
        summary="Reviewed recorded scientific evidence.",
        data={"advisory_review": report, "findings": []},
    )


def _unknown_citation():
    return _finding(
        "unknown_literature_citation",
        "A manuscript citation has no citable record in the literature bundle.",
        "Link the citation to a verified record or revise the unsupported statement.",
        _MANUSCRIPT,
    )


def _literature(
    text: str, params: _Literature, _ctx: ToolContext
) -> Iterator[_Finding]:
    verification = manuscript_literature.verify_literature_reference_completeness(
        params.literature
    )
    for _ in verification:
        yield _finding(
            "incomplete_literature_reference",
            "A literature record is incomplete or unverified.",
            "Verify its bibliographic details and publication status before citing it.",
            _BIB,
        )
    audit = manuscript_literature.audit_manuscript_literature(text, params.literature)
    for _ in audit.unknown_keys:
        yield _unknown_citation()


_CHECKLISTS = {
    "strobe": reporting_checklist.build_strobe_checklist,
    "tripod_ai": reporting_checklist.build_tripod_ai_checklist,
    "record": reporting_checklist.build_record_checklist,
    "target": reporting_checklist.build_target_checklist,
    "internal_phenotype": reporting_checklist.build_internal_phenotype_checklist,
}


def _checklist(text: str, params: _Checklist, _ctx: ToolContext) -> Iterator[_Finding]:
    selected = reporting_checklist.choose_checklist(
        getattr(params.plan, "analysis_type", None) or params.task_kind,
        database=params.database,
        target_trial=reporting_checklist.plan_has_target_trial(params.plan),
    )
    pending = set(params.items)
    for name in selected:
        options = (
            {"task_kind": params.task_kind}
            if name in {"strobe", "internal_phenotype"}
            else {}
        )
        report = _CHECKLISTS[name](
            evidence_records=params.evidence_records, bound_manuscript=text, **options
        )
        for item in report.items:
            coordinate = f"{name}/{item.item_id}"
            pending.discard(coordinate)
            if (not params.items or coordinate in params.items) and item.status in {
                "open",
                "partial",
                "researcher_to_complete",
            }:
                yield _finding(
                    "reporting_checklist_item_open",
                    item.statement,
                    "Complete the applicable reporting item using the recorded evidence and disclosures.",
                    f"{_MANUSCRIPT}#{coordinate}",
                    severity="warning",
                )
    if pending:
        yield _finding(
            "reporting_checklist_item_unavailable",
            "A requested item is outside the applicable reporting checklists.",
            "Select a coordinate from a checklist applicable to this design and data source.",
            _MANUSCRIPT,
        )


def _unsafe_figure_table(table: ResultTable) -> bool:
    if figure_privacy._column_findings(table.columns) or any(
        len(row) != len(table.columns) for row in table.rows
    ):
        return True
    scanner = figure_privacy._ValueScanner()
    for row in table.rows:
        scanner.add_rows(table.columns, row)
    return bool(scanner.reasons())


def _figure_privacy(params: _FigurePrivacy, _ctx: ToolContext) -> ToolResult:
    if _unsafe_figure_table(params.source) or any(
        figure_privacy._IDENTIFIER_TOKEN_RE.search(item)
        or figure_privacy._is_event_timestamp(item)
        for item in params.rendered_text
    ):
        return _feedback(
            [
                _finding(
                    "figure_privacy_issue",
                    "Figure data or rendered text may reveal protected information.",
                    "Remove identifiers and timestamps and suppress small cells before figure use.",
                    "figures/",
                )
            ]
        )
    return _feedback(())


def _figure_source(params: _FigureSource, ctx: ToolContext) -> ToolResult:
    try:
        document = _read_results(ctx)
    except (OSError, ValueError, RecursionError):
        return _feedback([_results_unreadable()])
    matches = [table for table in document.tables if table.id == params.upstream_table]
    if len(matches) != 1 or any(
        _unsafe_figure_table(table) for table in (params.source, *matches)
    ):
        return _feedback(
            [
                _finding(
                    "figure_upstream_unavailable",
                    "The figure lacks a unique, privacy-screened aggregate table binding.",
                    "Select the bound results table and review both aggregate sources for disclosure.",
                    _RESULTS,
                )
            ]
        )
    parent = matches[0]

    class InMemoryComparison(FigureSourceDataValidator):
        # Use the owner's joins and tolerances. Typed PI tables already reside in
        # memory, so neither the file reader nor its digest shortcut applies.
        @classmethod
        def _read_tabular(cls, _path: Path) -> pd.DataFrame:
            return pd.DataFrame(parent.rows, columns=parent.columns)

        @classmethod
        def _digest_traceable_match(cls, **_kwargs: Any) -> None:
            return None

    verdict = InMemoryComparison._compare_source_to_upstream(
        source_df=pd.DataFrame(params.source.rows, columns=params.source.columns),
        source_path=Path("figure_source.csv"),
        upstream_path=Path("result_table.csv"),
    )
    if not verdict["ok"]:
        return _feedback(
            [
                _finding(
                    "figure_source_mismatch",
                    "Figure values could not be reconciled with the bound results table.",
                    "Bind plotted quantities to the aggregate upstream values using stable join keys.",
                    "figures/",
                )
            ]
        )
    return _feedback(())


def _boundaries(params: _Boundaries, _ctx: ToolContext) -> ToolResult:
    report = params.audit
    expected_source = {
        "complete": "selected_research_design",
        "legacy_analysis_only": "legacy_analysis_only",
    }.get(report.status)
    sources = {figure.boundary_source for figure in report.figures}
    if (
        expected_source is not None
        and report.boundary_ready == (report.status == "complete")
        and not report.errors
        and (sources == {expected_source} if report.boundary_ready else bool(sources))
        and all(
            figure.supports.strip()
            and figure.cannot_prove.strip()
            and figure.panels
            and all(
                panel.supports.strip() and panel.cannot_prove == figure.cannot_prove
                for panel in figure.panels
            )
            for figure in report.figures
        )
    ):
        return _feedback(())
    return _feedback(
        [
            _finding(
                "figure_claim_boundary_incomplete",
                "The recorded figure audit has unresolved claim boundaries.",
                "Specify what each figure and panel supports and its interpretation limit.",
                "figures/",
            )
        ]
    )


def _visual(params: _Visual, ctx: ToolContext) -> ToolResult:
    if params.strategy == "external":
        from .tools_results import _authorize_figure, _error

        try:
            _authorize_figure(ctx.workspace, ctx.run_id, ctx.config, params.figure_path)
        except (KeyError, OSError, RuntimeError, TypeError, ValueError):
            return _error("figure_upload_refused", "External figure refused.")
        data = {"external_figure": params.figure_path}
        return ToolResult(status="ok", summary="Figure authorized.", data=data)
    try:
        relative = _workspace_file(params.figure_path, "figures", ".svg")
        content = _read(ctx.workspace, relative)
    except (OSError, ValueError):
        return _feedback(
            [
                _finding(
                    "figure_svg_unreadable",
                    "The editable figure could not be read.",
                    "Provide a regular SVG file in the workspace figure directory.",
                    "figures/",
                )
            ]
        )
    svg = BytesIO(content)
    svg.name = "figure.svg"
    findings = [
        _finding(
            "figure_svg_layout_issue",
            "The SVG text layout needs review.",
            "Check the editable SVG for clipping, overlap and valid markup.",
            "figures/",
            severity="error" if item.severity == "error" else "warning",
        )
        for item in visual_qa._audit_svg_text_layout(svg, validator="visual_qa")
    ]
    if params.expected_numeric:
        svg.seek(0)
        if visual_qa._audit_svg_numeric_consistency(
            svg, validator="visual_qa", expected_numeric=params.expected_numeric
        ):
            findings.append(
                _finding(
                    "figure_svg_value_missing",
                    "An expected quantitative annotation is missing from the SVG text.",
                    "Reconcile visible numeric annotations with the recorded aggregate results.",
                    "figures/",
                    severity="warning",
                )
            )
    return _feedback(findings)


def _question(params: _Question, _ctx: ToolContext) -> ToolResult:
    try:
        judgment = judge_recorded_requirements(params.record, plan=params.plan)
    except QuestionRequirementsError:
        return _feedback(
            [
                _finding(
                    "question_requirements_unreadable",
                    "The recorded question requirements could not be read.",
                    "Provide the recorded requirements for the plan under review.",
                    _PLAN,
                )
            ]
        )
    return _feedback(
        _finding(
            "question_requirement_unanswered",
            "The analysis plan has an unresolved question requirement.",
            "Resolve the recorded requirement in the plan or document the verified limitation.",
            _PLAN,
            severity="error" if item.severity == "error" else "warning",
        )
        for item in judgment.findings()
    )


def _typed_requirement(params: _TypedRequirement, _ctx: ToolContext) -> ToolResult:
    decision = matcher.match(
        params.requirement,
        authority=params.authority,
        dictionary=params.dictionary,
        facts=params.facts,
        gaps=params.gaps,
    )
    return _typed_findings((decision,))


def _typed_findings(decisions):
    return _feedback(
        _typed_finding(decision)
        for decision in decisions
        if decision.state != "covered"
    )


def _typed_finding(decision):
    return _finding(
        f"typed_requirement_{decision.state}",
        "The typed question part has unresolved coverage.",
        "Bind the exact concept, time and method to applicable recorded facts, or record the verified gap.",
        _PLAN,
        severity="error" if decision.state == "not_covered" else "warning",
    )


def _is_delivered(ctx: ToolContext, relative: str) -> bool:
    path = ctx.workspace / relative
    try:
        with SecureDirectory(path.parent) as directory:
            return stat.S_ISREG(directory.stat(path.name).st_mode)
    except FileNotFoundError:
        return False


_DELIVERABLE_PATHS = {
    "article_preview": _MANUSCRIPT,
    "manuscript_pdf": _PDF,
    "references": _BIB,
}


def _deliverables(params: _Deliverables, ctx: ToolContext) -> ToolResult:
    question = params.question
    if question is None:
        try:
            question = _read_results(ctx).question
        except (OSError, ValueError, RecursionError):
            return _feedback([_results_unreadable()])
    present = (
        params.present
        if params.present is not None
        else {
            kind
            for kind, path in _DELIVERABLE_PATHS.items()
            if _is_delivered(ctx, path)
        }
    )
    findings = []
    for kind, verdict in delivery_requests(question).items():
        if verdict is DeliveryRequest.REQUESTED and kind not in present:
            findings.append(
                _finding(
                    "requested_deliverable_missing",
                    "An explicitly requested document is missing.",
                    "Include it in the deliverables.",
                    _DELIVERABLE_PATHS[kind],
                )
            )
        elif verdict is DeliveryRequest.NOT_REQUESTED and kind in present:
            findings.append(
                _finding(
                    "excluded_deliverable_present",
                    "An explicitly excluded document is present.",
                    "Honor the requested delivery scope.",
                    _DELIVERABLE_PATHS[kind],
                )
            )
    return _feedback(findings)


_REPLICATION_PROFILE = PaperProfile(paper_source="pi_engine", paper_type="descriptive")


def _replication(
    text: str, params: _Replication, _ctx: ToolContext
) -> Iterator[_Finding]:
    # Sealed v4 auditor entry point (S2640): a supported profile yields only the deviation findings.
    design = ReplicationDesignAuditor().audit(
        paper_profile=_REPLICATION_PROFILE, deviation_report=params.deviations
    )
    claims = PublicationClaimAuditor().audit(
        manuscript_text=text, deviation_report=params.deviations
    )
    for item in design + claims:
        # The owner messages for this check use fixed phrases and do not quote arbitrary manuscript text.
        yield _finding(
            "replication_disclosure_issue",
            item.message,
            "Identify the replication and source, attribute prior results and disclose protocol deviations.",
            _MANUSCRIPT,
            severity="error" if item.severity == "error" else "warning",
        )


def _dictionary(params: _Dictionary, _ctx: ToolContext) -> ToolResult:
    if verify_recorded_dict_match(params.manifest, mode="soft", require_recorded=True):
        return _feedback(
            [
                _finding(
                    "concept_dictionary_drift",
                    "The extraction dictionary fingerprint is absent or differs from the analysis resources.",
                    "Verify the original fingerprint and use the matching dictionary resources.",
                    "receipts/",
                )
            ]
        )
    return _feedback(())


_MISSING_PRODUCERS = {
    "physiologic_zeros": "R3 aggregate audit (G4b)",
    "replication_claims": "replay_deviation.json (B3 replay)",
    "sensitivity_counts": "sensitivity producer model/call matching (G5)",
    "robustness_independence": "sensitivity producer model/call matching (G5)",
    "calibration_direction": "typed estimate-direction record (G5)",
}
_QUESTION_PRODUCER = "typed question/requirement record (G2/G7)"
_AUDIT_SLOT = {
    "event_semantics": "observation_semantics_audit",
    "physiologic_zeros": "registered_exact_zero_counts",
}
_RECORD_ADAPTERS = _MISSING_PRODUCERS.keys() | {
    "target_trial",
    "event_semantics",
    "question_requirements",
    "typed_requirement",
    "aggregations",
    "nominal_groups",
    "method_compatibility",
    "method_definitions",
    "dictionary_drift",
    "literature_completeness",
    "figure_boundaries",
}


class _MissingRecord(Exception):
    pass


class _ReplayDelta(_NoParams):
    model_config = {"extra": "ignore"}
    # Numeric fields and report summary are informational, not audit decisions.
    recorded: FiniteFloat | None
    replayed: FiniteFloat | None
    abs_diff: FiniteFloat | None
    rel_diff: FiniteFloat | None
    tolerance: FiniteFloat
    passed: StrictBool


class _ReplayReport(_NoParams):
    model_config = {"extra": "ignore"}
    schema_version: StrictInt = 1
    estimates: dict[str, _ReplayDelta]
    summary: dict[str, int]


def _need(value, producer):
    if value is None:
        raise _MissingRecord(producer)
    return value


def _missing(producer):
    return _finding(
        "validator_input_missing",
        f"Missing evidence: {producer}",
        producer,
        "receipts/",
        severity="warning",
    )


def _optional_results(ctx):
    try:
        return _read_results(ctx)
    except FileNotFoundError:
        return None


class _ReplayError(Exception):
    pass


def _record_context(build, question, protocol, *, trial=False, eval_keys=()):
    flow = build.get("cohort_flow") or {}
    n = next(reversed(flow.values()), {}).get("n", build.get("n_rows"))
    outcome = protocol.outcome.key
    variables = []
    for row in build["definitions"]:
        key = row["key"]
        if key == "population":
            continue
        col = row | build.get("columns", {}).get(key, {})
        dtype = col.get("dtype", "unknown")
        hint = classify_variable(key, dtype)
        fields = ConceptDescriptor.model_fields.keys() & col.keys()
        variable = {field: col[field] for field in fields}
        if variable.get("is_ordinal"):
            variable.setdefault("role", "ordinal_score")
        for (
            field
        ) in "role is_ordinal ordinal_levels valid_range aggregation_default".split():
            variable.setdefault(field, getattr(hint, field))
        rules = row.get("rule_elements", {}).values()
        description = " ".join(r["disclosure"] for r in rules if r["applied"])
        unit = _trial_bind.scalar_unit(col.get("unit") or col.get("units")) or hint.unit
        variable.update(name=key, unit=unit, dtype=dtype, description=description)
        if trial and isinstance(w := row.get("window"), dict):
            b, lo_w, hi_w = w["basis"], w["start_hours"], w["end_hours"]
            ok_v = all(type(v) is not bool and isfinite(v) for v in (lo_w, hi_w))
            if not (isinstance(b, str) and b.strip() and ok_v):
                raise ValueError("Invalid window.")
            label = f"{b}[{lo_w:g},{hi_w:g}]h"
            variable["analysis_window"] = label.removeprefix("hours_from_")
        if trial and "observed_domain" not in col:
            dt = str(dtype).lower()
            ok_i = key in eval_keys and dt.startswith(("int", "uint"))
            if dt.startswith("bool") or (
                ok_i and row.get("aggregation") in _trial_bind._BIN_AGGS
            ):
                variable["observed_domain"] = {"is_binary": True}
        if key == outcome:
            variable["role"] = "outcome"
        variables.append(variable)
    prov = {"recorded_n_stays": n}
    if trial:
        prov["analysis_unit"] = build.get("analysis_unit") or "icu_stay"
    return {
        "research_question": question,
        "cohort": {
            "cohort_name": Path(build["path"]).stem,
            "database": protocol.discovery_db,
            "n_stays": n if isinstance(n, int) else 0,
            "provenance": prov,
        },
        "target_outcome": outcome,
        "primary_exposure": protocol.exposure.key if protocol.exposure else None,
        "variables": variables,
    }


def _recorded_trial_inputs(protocol, ctx):
    producer = "typed population/context record (G4b)"
    trial = _need(_need(protocol, producer).target_trial, producer)
    path = protocol.method.arguments["table_path"]
    builds = read_builder_definitions(ctx)
    found = next((r for r in reversed(builds) if r["path"] == path), None)
    build = _need(found, producer)
    defs = build["definitions"]
    rules = next((r["population_rules"] for r in defs if r.get("population_rules")), {})
    zero = trial.time_zero.hours_after_icu_admission
    lm, g = rules.get("landmark"), rules.get
    hrs, idx = lm.get("hours") if isinstance(lm, dict) else None, protocol.index_time
    if type(hrs) is bool or hrs != zero or (idx and idx.landmark_hours != zero):
        raise ValueError("Time zero mismatch.")
    decl, lo = protocol.population, g("los_min_hours")
    bad_lo = type(lo) is bool or not (lo is None or 0 <= lo <= zero)
    bad_d = (decl.los_min_hours or 0) > zero or decl.los_max_hours is not None
    if bad_d or bad_lo or g("los_max_hours") is not None:
        raise ValueError("LOS eligibility invalid.")
    dial = "applied" if decl.exclude_chronic_dialysis else "disabled"
    if (
        g("adult_threshold_years") != (18 if decl.adult else None)
        or g("age_min_years") != decl.effective_age_min()
        or g("age_max_years") != decl.age_max
        or g("icu_stays") != decl.icu_stays
        or g("index_stay", g("icu_stays")) != decl.index_stay
        or (g("chronic_dialysis") or {}).get("status", "disabled") != dial
    ):
        raise ValueError("Population mismatch.")
    applied = g("criteria", {})
    if not isinstance(applied, dict) or len(applied) != len(decl.criteria):
        raise ValueError("Criteria mismatch.")
    by_key = {r["key"]: r for r in defs if r["key"] != "population"}
    flow = build.get("cohort_flow") or {}
    criteria, eval_keys, extra = [], set(), []
    for i, it in enumerate(decl.criteria, 1):
        sid = f"criterion_{i}"
        rec = applied[sid].copy()
        rec.pop("pre_icu_info", None)
        if rec != it.model_dump(mode="json"):
            raise ValueError("Criterion mismatch.")
        retain = it.action == "exclude" and it.missing_policy == "treat_as_not_met"
        win = it.window.model_dump(include={"start_hours", "end_hours"})
        c = dict(id=f"c{i}", quote=it.key, source="preset", role=it.action)
        c.update(kind="condition_present", concepts_all_of=[it.key], window=win)
        criteria.append(dict(c, missing_policy="retain" if retain else "exclude"))
        s = flow.get(sid) or {}
        if not (s.get("n") == 0 and s.get("excluded") == 0):
            eval_keys.add(it.key)
            if it.key not in by_key:
                w = win | {"basis": "hours_from_icu_admission"}
                row = dict(key=it.key, dtype="boolean", window=w)
                extra.append(row | {"observed_domain": {"is_binary": True}})
    ep = _trial_bind._fh_ep(trial.outcome.endpoint)
    stay = {"death": "death", "death_time": "death"}
    if ep:
        stay[ep.event_concept] = ep.event_concept
        stay[ep.followup_concept] = ep.followup_concept
    for key, src in stay.items():
        if r := by_key.get(key):
            bad_w = r.get("window") not in (None, "stay-level")
            if bad_w or r.get("source_concept") not in (None, src):
                raise ValueError("Outcome binding mismatch.")
    if r := by_key.get("death_time"):
        u, p = _trial_bind.scalar_unit(r.get("units")), r.get("profile")
        tc = lm.get("time_columns")
        bad_p = p is not None and not _trial_bind.dts.death_time_read_to_the_hour(p)
        bad_u = bool(u and u.lower() not in {"h", "hr", "hrs", "hour", "hours"})
        if bad_p or bad_u or (isinstance(tc, dict) and "death_time" in tc):
            raise ValueError("Hourly death_time binding invalid.")
    for c in trial.treatment.concepts:
        if r := by_key.get(f"{c}_onset_time"):
            if r.get("source_concept") not in (None, c):
                raise ValueError("Onset source mismatch.")
    aug = {**build, "definitions": [*defs, *extra]} if extra else build
    q = protocol.question or ""
    context = _record_context(aug, q, protocol, trial=True, eval_keys=eval_keys)
    if g("icu_stays") == "first" and g("first_stay_order"):
        meta = _footer(Path(path), ctx).metadata or {}
        sha = meta.get(_trial_bind.FIRST_STAY_METADATA, b"").decode()
        context["cohort"]["provenance"]["first_icu_stay_restriction"] = {
            "schema_version": materialized_metadata.FIRST_ICU_STAY_RESTRICTION_SCHEMA,
            "coordinate_sha256": sha,
        }
    pop_spec = PopulationSpec(criteria=criteria)
    return _Trial(trial=trial, population=pop_spec, context=context)


def _record_inputs(name, ctx, notes):
    from .discovery_safeguards import latest_protocol
    from .tools_results import _open_artifact
    from .tools_results import _FIGURE_AUDIT, WriteManuscriptParams, _literature_bundle

    if name == "target_trial":
        with suppress(FileNotFoundError):
            return _recorded_trial_inputs(latest_protocol(ctx), ctx).model_dump()
        raise _MissingRecord("frozen discovery protocol")

    if name in ("question_requirements", "typed_requirement"):
        try:
            protocol = latest_protocol(ctx)
        except FileNotFoundError:
            raise _MissingRecord(_QUESTION_PRODUCER) from None
        bundle = protocol._question_record if protocol is not None else None
        if (
            not isinstance(bundle, Mapping)
            or not isinstance(bundle.get("typed"), list)
            or not bundle["typed"]
            or not isinstance(bundle.get("plan"), Mapping)
            or not isinstance(bundle.get("record"), Mapping)
        ):
            raise _MissingRecord(_QUESTION_PRODUCER)
        if name == "typed_requirement":
            return {"typed": bundle["typed"]}
        return {"plan": bundle["plan"], "record": bundle["record"]}

    if name == "figure_boundaries":
        try:
            raw = _read(ctx.workspace, _FIGURE_AUDIT)
            audit = FigureClaimBoundaryAudit.model_validate_json(raw)
        except FileNotFoundError:
            audit = build_figure_claim_boundary_audit(plan=None, run_dir=ctx.workspace)
            if audit.status == "no_figures":
                raise _MissingRecord("figure claim-boundary record (BK-val)")
        except (OSError, ValueError, RecursionError) as exc:
            audit = dict(
                status="incomplete",
                boundary_ready=False,
                figures=[],
                errors=[type(exc).__name__],
            )
        return {"audit": audit}
    audits = {}
    if name == "event_semantics" and ctx.private_dir is not None:
        try:
            audits = _source_audits(ctx)
        except _SOURCE_AUDIT_ERRORS:
            raise _MissingRecord("R3 aggregate audit (G4b)") from None
    producer = _MISSING_PRODUCERS.get(name)
    if name == "replication_claims":
        try:
            raw = _read(ctx.workspace, "results/replay_deviation.json")
        except FileNotFoundError:
            raise _MissingRecord(producer)
        except (OSError, ValueError) as error:
            raise _ReplayError("replay_artifact_unreadable") from error
        try:
            payload = json.loads(
                raw, parse_float=_finite_float, parse_constant=_finite_float
            )
            if (
                isinstance(payload, dict)
                and type(version := payload.get("schema_version", 1)) is int
                and version != 1
            ):
                raise _ReplayError("replay_schema_unsupported")
            report = TypeAdapter(_ReplayReport).validate_python(payload)
        except (ValueError, ValidationError) as error:
            raise _ReplayError("replay_artifact_unreadable") from error
        deltas = report.estimates
        items = [
            {"item": key, "reason": "outside_replay_tolerance"}
            for key, delta in deltas.items()
            if not delta.passed
        ]
        return {
            "deviations": {"items": items},
            "_replay_status": "no_estimates" if not deltas else None,
        }
    if name == "calibration_direction":
        _need(_optional_results(ctx), producer)
        return {"claims": [], "evidence_by_path": {}}
    sensitivity = name in {"sensitivity_counts", "robustness_independence"}
    if producer and not sensitivity and name not in _AUDIT_SLOT:
        raise _MissingRecord(producer)
    if name == "literature_completeness":
        document = _need(_optional_results(ctx), _RESULTS)
        unresolved = []
        bundle, _ = _literature_bundle(
            WriteManuscriptParams.model_construct(),
            document,
            ctx,
            unresolved=unresolved,
        )
        if unresolved:
            notes.append(_unknown_citation())
        return {"literature": bundle}

    builds = read_builder_definitions(ctx)
    latest = builds[-1] if builds else {}
    if name == "dictionary_drift":
        key = "concept_dict_fingerprint"
        return {"manifest": {key: _need(latest.get(key), key)}}
    try:
        protocol = latest_protocol(ctx)
    except FileNotFoundError:
        raise _MissingRecord(producer or "pe_spec_freeze") from None
    if protocol is not None:
        table = protocol.method.arguments.get("table_path")
        latest = next((r for r in reversed(builds) if r.get("path") == table), {})
    if name in _AUDIT_SLOT:
        path = latest.get("path")
        ctx_rec = latest.get("population_context")
        if isinstance(path, str) and path.strip() and not ctx.private_dir:
            record = read_population_context(ctx, path)
            if record and record == ctx_rec:
                audit = _need(latest.get(_AUDIT_SLOT[name]), producer)
                if name == "event_semantics":
                    return {"summary": {"observation_semantics_audit": audit}}
                if isinstance(audit, dict):
                    return {"_audit": audit}
        if ctx.private_dir and isinstance(path, str) and path.strip():
            filename = f"cohort_flow_{Path(path).stem}.json"
            with _open_artifact(ctx.private_dir, filename) as handle:
                flow = json.load(handle)
                if (
                    isinstance(flow, dict)
                    and type(n := flow.get("n_rows")) is int
                    and n >= 0
                ):
                    generation = flow.get("population_context_generation")
                    record = read_population_context(ctx, path) if generation else None
                    if record != ctx_rec:
                        record = None
                    bound = record and record["generation"] == generation
                    if name == "event_semantics":
                        if audits:
                            existing = flow.get("observation_semantics_audit")
                            if existing is not None and not isinstance(existing, dict):
                                raise _MissingRecord("R3 aggregate audit (G4b)")
                            merged = {**(existing or {}), **audits}
                            flow = {**flow, "observation_semantics_audit": merged}
                        if not bound:
                            flow.pop("population_context_audit", None)
                        return {"summary": flow}
                    if bound and isinstance(audit := flow.get(_AUDIT_SLOT[name]), dict):
                        return {"_audit": audit}
        elif audits:
            return {"summary": {"observation_semantics_audit": audits}}
        raise _MissingRecord("R3 aggregate audit (G4b)")
    _need(protocol, producer or "pe_spec_freeze")
    build = _need(latest or None, producer or "pe_data_build_table")
    question = protocol.question or getattr(_optional_results(ctx), "question", "")
    record = read_population_context(ctx, table) if isinstance(table, str) else None
    context = (
        to_research_context(record, Path(table), protocol, question)
        if record
        else _record_context(build, question, protocol)
    )
    if sensitivity:
        _need(protocol.sensitivity_variants, producer)
        columns = {variable["name"] for variable in context["variables"]}
        variants = [
            RobustnessSpec(
                variant.id,
                "outcome",
                variant.change,
                outcome_override={"column": variant.change},
            )
            for variant in protocol.sensitivity_variants
            if variant.axis == "outcome_definition" and variant.change in columns
        ]
        parsed = _parse_context(context)
        recorded = _tagged_rows(ctx, protocol, parsed, build, variants)
        counts = name == "sensitivity_counts"
        rows = {r["spec_id"]: r for r in recorded if counts or r["converged"]}
        variants = [v for v in variants if v.spec_id not in rows]
        if len(rows) + len(variants) < len(protocol.sensitivity_variants):
            notes.append(_missing(producer))
        if name == "sensitivity_counts":
            return {"panel": {"rows": list(rows.values())}}
        code = "robustness_variant_repeats_primary"
        for _ in (r for r in rows.values() if not r["independent_variant"]):
            notes.append(_finding(code, "Variant repeats primary.", "Vary it.", _PLAN))
        return {
            "context": context,
            "plan": None,
            "variants": [v.to_dict() for v in variants],
        }
    return {"context": context}


def _cohort_repeats(base, raw):
    def rules(pop):
        return vars(pop) | dict(adult=False, age_min=pop.effective_age_min())

    return rules(base) == rules(type(base).model_validate(raw))


def _tagged_rows(ctx, protocol, context, build, variants):
    journal = read_analysis(ctx)
    tagged, paths, primary = {}, {}, {}
    frozen = protocol.method.arguments.get("model") or {}
    base_path = protocol.method.arguments.get("table_path")
    exposure = context.primary_exposure
    for call in journal["analyses"]:
        db = call.get("database")
        with suppress(KeyError):
            db = _db(db) if isinstance(db, str) else db
        if db != protocol.discovery_db:
            continue
        args = call.get("effective_arguments") or call.get("arguments") or {}
        model = args.get("model")
        primary_call = call.get("tool") == protocol.method.tool
        estimates = call.get("estimates", ())
        path = args.get("table_path")
        matches = [r for r in estimates if exposure and r.get("label") == exposure]
        for row in matches or estimates:
            if not row.get("supported", True):
                continue
            tag = row.get("variant_id") or call.get("variant_id")
            if tag:
                tagged[tag] = row
                paths[tag] = path
            elif primary_call and path == base_path and model and model == frozen:
                key = row.get("measure"), row.get("endpoint_id")
                primary[key] = dict(row, point_estimate=row.get("estimate"))
    if document := _optional_results(ctx):
        for item in document.estimates:
            if item.supported:
                row = dict(item.model_dump(), point_estimate=item.estimate)
                if item.variant_id:
                    tagged.setdefault(item.variant_id, row)
                else:
                    primary.setdefault((item.measure, item.endpoint_id), row)
    columns = (protocol.exposure, protocol.outcome, *protocol.covariates)
    exact = {}
    axes = {v.axis for v in protocol.sensitivity_variants}
    if ctx.private_dir and "missingness" in axes:
        with suppress(OSError, ValueError):
            exact = private_flow(ctx.private_dir, Path(build["path"]).stem)
    n, non_missing = exact.get("n_rows"), exact.get("non_missing", {})
    counts = [non_missing.get(c.key) for c in columns if c]
    tables = journal["tables"]
    base_landmark = tables.get(base_path, {}).get("landmark_hours")
    for variant in protocol.sensitivity_variants:
        tag, axis = variant.id, variant.axis
        if (effect := tagged.get(tag, {}).get("estimate")) is None:
            continue
        row = dict(tagged[tag], point_estimate=effect, converged=True)
        path = paths.get(tag)
        bounds = tables.get(path, {}).get("population", {})
        key = (row.get("measure"), row.get("endpoint_id"))
        repeats = panel_row_duplicates_primary(row, primary.get(key))
        if axis == "cohort" and path == base_path:
            repeats = True
        elif axis == "cohort" and path in tables:
            if tables[path].get("landmark_hours") == base_landmark:
                repeats |= _cohort_repeats(protocol.population, bounds)
        if axis == "missingness" and type(n) is int:
            repeats |= all(type(count) is int and count == n for count in counts)
        if axis == "outcome_definition":
            repeats |= variant.change == context.target_outcome
        yield dict(row, spec_id=tag, axis=axis, independent_variant=not repeats)
    if untagged := [v for v in variants if v.spec_id not in tagged]:
        yield from _recorded_variant_rows(ctx, protocol, context, untagged, primary)


def _recorded_variant_rows(ctx, protocol, context, variants, base):
    from .registry import all_tools

    method = _need(
        next(
            (
                tool.params
                for tool in all_tools(ctx.config)
                if tool.name == protocol.method.tool
            ),
            None,
        ),
        protocol.method.tool,
    )
    primary = method.model_validate(protocol.method.arguments).model_dump(mode="json")
    model = _need(primary.get("model"), protocol.method.tool)
    roles = [
        role
        for role in ("outcome", "event", "event_time")
        if isinstance(model.get(role), str)
    ]
    _need(roles or None, protocol.method.tool)
    calls = {}
    for call in read_analysis(ctx)["analyses"]:
        database = call.get("database")
        with suppress(KeyError):
            database = _db(database) if isinstance(database, str) else database
        if (
            call.get("tool") != protocol.method.tool
            or database != protocol.discovery_db
        ):
            continue
        try:
            arguments = call.get("effective_arguments") or call.get("arguments")
            normalized = method.model_validate(arguments).model_dump(mode="json")
        except ValidationError:
            continue
        calls[canonical_json(normalized)] = call.get("estimates", ())

    for variant in variants:
        change = variant.outcome_override["column"]
        independent = robustness_spec_is_independent(variant, context=context)
        effect = None
        for role in roles:
            if not independent or model[role] == change:
                continue
            try:
                arguments = method.model_validate(
                    primary | {"model": model | {role: change}}
                ).model_dump(mode="json")
            except ValidationError:
                continue
            estimates = calls.get(canonical_json(arguments), ())
            matches = [
                estimate
                for estimate in estimates
                if estimate.get("label") == context.primary_exposure
            ]
            if (
                not matches
                and len(estimates) == 1
                and estimates[0].get("label") not in (model.get("covariates") or ())
            ):
                matches = estimates
            if len(matches) == 1 and matches[0].get("supported", True):
                effect = matches[0].get("estimate")
                if effect is not None:
                    row = dict(matches[0], point_estimate=effect)
                    key = row.get("measure"), row.get("endpoint_id")
                    independent = not panel_row_duplicates_primary(row, base.get(key))
                    break
        yield {
            "spec_id": variant.spec_id,
            "axis": variant.axis,
            "point_estimate": effect,
            "converged": effect is not None,
            "independent_variant": independent,
        }


def _run_recorded(name, legacy, run, params, ctx):
    replay_status = None
    args = params.model_dump(exclude_unset=True, exclude={"from_records"})
    notes = []
    if params.from_records:
        try:
            recorded = _record_inputs(name, ctx, notes)
            if name == "typed_requirement":
                try:
                    parts = [
                        typing_contract.PartResult.model_validate(part)
                        for part in recorded["typed"]
                    ]
                except ValidationError:
                    raise _MissingRecord(_QUESTION_PRODUCER) from None
                return _typed_findings(part.decision for part in parts)
            if name == "physiologic_zeros":
                return _zeros(None, ctx, recorded=recorded["_audit"])
            replay_status = recorded.pop("_replay_status", None)
            args.update(recorded)
        except _ReplayError as error:
            reason = str(error)
            return ToolResult(
                status="error",
                error_code="pe_tool_failed",
                summary="Replay artifact could not be read.",
                data={"reason": reason},
            )
        except _MissingRecord as exc:
            return _feedback([_missing(exc.args[0])])
        except Exception as exc:
            if name == "target_trial" and isinstance(exc, _trial_bind.TRIAL_RECORD_ERRORS):
                return _error("pe_invalid_arguments", "Invalid recorded target trial.")
            if name in _AUDIT_SLOT:
                return _feedback([_missing("R3 aggregate audit (G4b)")])
            if name == "calibration_direction":
                if isinstance(exc, (OSError, ValueError, RecursionError)):
                    return _feedback([_results_unreadable()])
            raise
    try:
        typed = legacy.model_validate(args)
    except ValidationError as exc:
        if params.from_records:
            raise
        from .registry import _invalid_fields

        return ToolResult(status="error", error_code="pe_invalid_arguments",
                          summary="Tool arguments did not match the parameter schema; see invalid_fields.",
                          data={"invalid_fields": _invalid_fields(exc, legacy.model_json_schema())})
    if isinstance(typed, (_Panel, _Calibration)):
        typed._from_records = params.from_records
    result = run(typed, ctx)
    if notes and result.status == "ok":
        combined = _feedback(
            notes + [item for item in result.data["findings"] if item not in notes]
        )
        combined.data["more_findings"] |= result.data["more_findings"]
        if "not_applicable" in result.data:
            combined.data["not_applicable"] = result.data["not_applicable"]
        if replay_status:
            combined.data["replay_status"] = replay_status
        return combined
    if replay_status:
        result.data["replay_status"] = replay_status
    return result


def _tool(
    name: str, description: str, params: type[_NoParams], run: Callable[..., ToolResult]
) -> ToolSpec:
    if name in _RECORD_ADAPTERS:
        run = partial(_run_recorded, name, params, run)
        fields = {
            key: (
                field.rebuild_annotation(),
                Field(None, description=field.description),
            )
            for key, field in params.model_fields.items()
            if field.is_required() and key != "script_path"
        }
        params = create_model(
            f"{params.__name__}FromRecords",
            __base__=params,
            from_records=(bool, False),
            **fields,
        )
    return ToolSpec(f"pe_validators_{name}", "validators", description, params, run)


TOOLS = (
    _tool("coercion", "Review numeric coercion loss and boolean reductions in a script.", _Script, partial(_script, _coercion)),
    _tool("single_imputation", "Review silent single-value imputation in a script.", _Script, partial(_script, _imputation)),
    _tool("aggregations", "Review clinical variable aggregation and zero fills.", _ContextScript, partial(_script, _aggregations)),
    _tool("nominal_groups", "Review categorical coding of nominal groups in models.", _ContextScript, partial(_script, _nominal)),
    _tool("method_compatibility", "Compare a script's estimators with the recorded variable metadata.", _ContextScript, partial(_script, _method)),
    _tool("interval_method", "Review interval labeling against the calculation in a script.", _Script, partial(_script, _interval)),
    _tool("event_semantics", "Review aggregate event presence and timing receipts.", _Summary, _events),
    _tool("physiologic_zeros", "Review the recorded physiological zero disclosure.", _Context, _zeros),
    _tool("trajectory", "Review fixed-window trajectory imputation and future leakage in a script.", _ContextScript, _trajectory_tool),
    _tool("target_trial", "Review a trial protocol against population and source bindings.", _Trial, _trial),
    _tool("robustness_independence", "Review whether sensitivity variants can differ from the primary specification.", _Variants, _independence),
    _tool("method_definitions", "Compare manuscript definitions with recorded thresholds and windows.", _Context, partial(_manuscript, _definitions)),
    _tool("calibration_direction", "Compare manuscript calibration direction with recorded estimates.", _Calibration, partial(_manuscript, _calibration)),
    _tool("sensitivity_counts", "Compare manuscript sensitivity counts with independent estimated variants.", _Panel, partial(_manuscript, _sensitivity)),
    _tool("reader_labels", "Review reader-facing labels and category definitions.", _Labels, partial(_manuscript, _reader_labels)),
    _tool(
        "manuscript_completeness",
        "Section+structured abstract. See invalid_fields",
        _ManuscriptReview,
        _manuscript_review,
    ),
    _tool("literature_completeness", "Review citation keys and bibliographic integrity.", _Literature, partial(_manuscript, _literature)),
    _tool("reporting_checklist", "Review open items in the applicable reporting checklists.", _Checklist, partial(_manuscript, _checklist)),
    _tool("figure_privacy", "Review aggregate plot data and visible annotations for disclosure issues.", _FigurePrivacy, _figure_privacy),
    _tool("figure_reconciliation", "Reconcile plotted aggregate values with a bound results table.", _FigureSource, _figure_source),
    _tool("figure_boundaries", "Review the recorded figure and panel claim boundaries.", _Boundaries, _boundaries),
    _tool("visual_qa", "Review editable SVG text layout and expected annotations.", _Visual, _visual),
    _tool("question_requirements", "Review recorded question requirements against the candidate plan.", _Question, _question),
    _tool("typed_requirement", "Match a typed question part against recorded facts and verified gaps.", _TypedRequirement, _typed_requirement),
    _tool("requested_deliverables", "Compare packaged products with explicitly requested and excluded documents.", _Deliverables, _deliverables),
    _tool("replication_claims", "Review replication identification, source and deviation disclosures.", _Replication, partial(_manuscript, _replication)),
    _tool("dictionary_drift", "Compare the extraction dictionary fingerprint with analysis resources.", _Dictionary, _dictionary),
)
