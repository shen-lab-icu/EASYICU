"""PHI-safe projections for model-visible Pi Copilot tools."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from functools import partial
from mimetypes import MimeTypes
from pathlib import Path
from secrets import token_urlsafe
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field

from easyicu.pi_engine.contracts import ENGINE_TOOL_PREFIX, EngineConfig
from easyicu.pi_engine.registry import PLAN_LOCK_FORWARD_ACTION, all_tools
from easyicu.research_agent.planning.approval_stops import PLAN_APPROVAL_STOPS

from .. import target_trial_setup
from ..agent_runs import _RUN_ARTIFACT_NAMES, _RUN_DOCUMENT_SPECS
from ..research_input_progress import project_research_input_state
from ..run_step_trace import TRACE_ACTION_KEYS, TRACE_FACT_KEYS
from ..run_record import MAX_ARTIFACT_SIZE_BYTES, RunGate
from ..stop_next_actions import STOP_POLICIES, project_stop_next_actions
from ..target_trial_setup import project_target_trial_compile
from . import cohort_eligibility
from .contracts import PiCopilotError, plan_approval_allowed
from .provider_config import PROVIDER_DEFAULT_MODELS
from .tool_catalog import ALLOWED_TOOLS, WORKSPACE_TOOLS
from .user_visible_text import _collapse, project_tool_receipt, project_user_turn_text, sanitize_user_visible_text

_EVENT_TOOL_NAMES = tuple(ALLOWED_TOOLS) + tuple(tool.name for tool in all_tools(EngineConfig()))
MAX_PROJECTION_BYTES = 32_768
MAX_TEXT_CHARS = 2_000
MAX_LIST_ITEMS = 80
# Leave room for gate state and digest-bound artifact references in a job.
MAX_JOB_PROGRESS_BYTES = 22_000


class StudySetupReceipt(BaseModel):
    """Path-free StudyContext configuration projected for Copilot review."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["easyicu.pi-study-setup-receipt/1"] = (
        "easyicu.pi-study-setup-receipt/1"
    )
    study_context_id: str
    revision: int = Field(ge=0)
    updated_at: Optional[str] = None
    configured_fields: List[str] = Field(default_factory=list, max_length=24)
    configuration: Mapping[str, Any]

_SENSITIVE_TEXT_PATTERNS = (
    re.compile(r"\b(?:subject|stay|hadm|patient|entity)[ _-]?ids?\b", re.I),
    re.compile(
        r"\b(?:medical record number|mrn)\s*[:=#]?\s*[A-Za-z0-9-]+", re.I
    ),
    re.compile(r"\b(?:dob|date of birth)\s*[:=]", re.I),
    re.compile(r"\b(?:note_text|free_text|clinical_note)\b", re.I),
    re.compile(
        r"(?:file://|(?<![A-Za-z0-9])/(?:Users|home|private|tmp|var|etc|opt|Volumes)/|\b[A-Za-z]:\\)",
        re.I,
    ),
    re.compile(
        r"(?:\bBearer\s+[A-Za-z0-9._~+/=-]{8,}|\bsk-[A-Za-z0-9_-]{8,}|"
        r"\b(?:api[_-]?key|password|secret|token)\s*[:=]\s*\S+|"
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----)",
        re.I,
    ),
    re.compile(
        r"[\"']?(?:subject_id|stay_id|hadm_id|patient_id|mrn)[\"']?\s*[:,=]\s*[\"']?[A-Za-z0-9-]+",
        re.I,
    ),
)
_FORBIDDEN_KEYS = {
    "rows",
    "records",
    "observations",
    "series",
    "values",
    "patient",
    "patients",
    "patient_id",
    "patient_ids",
    "subject_id",
    "subject_ids",
    "stay_id",
    "stay_ids",
    "hadm_id",
    "hadm_ids",
    "entity_id",
    "entity_ids",
    "timestamps",
    "notes",
    "credentials",
    "api_key",
    "token",
    "source_path",
    "project_dir",
    "path",
}


def path_digest(value: Any) -> Optional[str]:
    text = str(value or "").strip()
    if not text:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def reject_sensitive_message(text: str) -> None:
    """Reject obvious row/identifier material before it reaches the shell model."""

    for pattern in _SENSITIVE_TEXT_PATTERNS:
        if pattern.search(text):
            raise PiCopilotError(
                "pi_message_phi_risk",
                (
                    "The EasyICU Copilot message looks like row-level patient data or "
                    "an identifier. Use aggregate study metadata instead."
                ),
                status_code=400,
            )


def _bounded_text(value: Any, limit: int = MAX_TEXT_CHARS) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def project_study_context(
    context: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    if not context:
        return {"present": False}
    source = context.get("data_source")
    source = source if isinstance(source, Mapping) else {}
    cohort = context.get("cohort")
    cohort = cohort if isinstance(cohort, Mapping) else {}
    idea_handoff = context.get("idea_handoff")
    idea_handoff = idea_handoff if isinstance(idea_handoff, Mapping) else {}
    literature_authority = context.get("literature_authority")
    literature_authority = (
        literature_authority
        if isinstance(literature_authority, Mapping)
        else {}
    )
    execution_concepts = context.get("execution_concepts")
    execution_concepts = (
        execution_concepts if isinstance(execution_concepts, Mapping) else {}
    )
    analysis_design = context.get("analysis_design")
    analysis_design = (
        analysis_design if isinstance(analysis_design, Mapping) else {}
    )
    sensitivity_specs = context.get("sensitivity_specs")
    sensitivity_specs = (
        sensitivity_specs if isinstance(sensitivity_specs, list) else []
    )
    # Every cohort field the update tool accepts is projected back, so a
    # receipt shows what was saved of each one (study_context_update).
    safe_cohort_keys = (
        "preset",
        "label",
        "review",
        "review_scope",
        "comparison",
        "comparison_mode",
        "source_type",
        "age_min",
        "age_max",
        "min_icu_los_hours",
        "observation_window_hours",
        "max_patients",
        "entity_count",
        "full_entity_count",
        "cohort_size",
        "source_count",
        "module_count",
        "exclude_readmissions",
        # The removal half of the cohort statement. Without it the model writes
        # to a slot it can never read back, so it cannot tell an unstated
        # exclusion from one it already recorded.
        "exclusion_statement",
    )
    projected_cohort = {
        key: cohort[key]
        for key in safe_cohort_keys
        if key in cohort and not isinstance(cohort[key], (dict, list))
    }
    for key in ("include_diagnoses", "exclude_diagnoses"):
        if isinstance(cohort.get(key), list):
            projected_cohort[key] = [
                _bounded_text(item, 160) for item in cohort[key]
            ][:64]
    trajectory_design = context.get("trajectory_design")
    trajectory_design = (
        trajectory_design if isinstance(trajectory_design, Mapping) else {}
    )
    question = _bounded_text(context.get("question"), 1200)
    if question:
        reject_sensitive_message(question)
    from easyicu.webserver.causal_trial_reading import normalize_causal_trial_reading
    from easyicu.webserver.study_family_pin import STUDY_FAMILY_PIN_FIELD, normalize_study_family_pin
    from easyicu.webserver.study_family_reading import normalize_study_family_reading
    from easyicu.webserver.design_variance_basis import normalize_design_variance_basis
    from easyicu.webserver.question_family_check import (
        QUESTION_FAMILY_CHECK_FIELD,
        normalize_question_family_check,
    )

    from easyicu.research_agent.planning.adjustment_authority import normalize_stated_variables

    readings = {}
    for field, normalize in (
        ("causal_trial_reading", normalize_causal_trial_reading),
        ("study_family_reading", normalize_study_family_reading),
        (STUDY_FAMILY_PIN_FIELD, normalize_study_family_pin),
        (QUESTION_FAMILY_CHECK_FIELD, normalize_question_family_check),
        ("design_variance_basis", normalize_design_variance_basis),
        ("stated_adjustments", normalize_stated_variables),
        ("stated_subgroups", normalize_stated_variables),
    ):
        try:
            value = normalize(context.get(field))
        except ValueError:
            value = None
        if value is not None:
            readings[field] = value
    from easyicu.webserver.unread_stated_variables import (
        UNREAD_STATED_VARIABLES_FIELD, normalize_unread_stated_variables,
    )

    try:
        # Readings the conversation still owes: a plan stops until it saves them.
        owed = normalize_unread_stated_variables(context.get(UNREAD_STATED_VARIABLES_FIELD))
    except ValueError:
        owed = []
    if owed:
        readings[UNREAD_STATED_VARIABLES_FIELD] = owed
    return ensure_safe_projection(
        {
            "present": True,
            "id": context.get("id"),
            "revision": context.get("revision"),
            "title": _bounded_text(context.get("title"), 160),
            "question": question,
            **readings,
            "purpose": _bounded_text(context.get("purpose"), 800),
            "data_source": {
                "source_id": source.get("source_id") or source.get("id"),
                "label": _bounded_text(source.get("label"), 160),
                "source_type": source.get("source_type") or source.get("type"),
                "database": source.get("database") or source.get("source_id"),
                "path_digest": path_digest(source.get("path")),
                "status": source.get("status"),
                **({"stays": source["stays"]} if "stays" in source else {}),
            },
            "cohort": projected_cohort,
            "modules": [
                str(item)[:120] for item in (context.get("modules") or [])
            ][:MAX_LIST_ITEMS],
            "outcome": _bounded_text(context.get("outcome"), 500),
            "primary_exposure": _bounded_text(
                context.get("primary_exposure"), 160
            ),
            **({"primary_exposure_concept": _bounded_text(context["primary_exposure_concept"], 128)}
               if context.get("primary_exposure_concept") else {}),
            "covariates": [
                _bounded_text(item, 160)
                for item in (context.get("covariates") or [])
            ][:MAX_LIST_ITEMS],
            "covariate_selection": (
                _bounded_text(
                    context.get("covariate_selection") or "planner_selectable",
                    40,
                )
            ),
            "covariate_operationalizations": {
                _bounded_text(key, 80): _bounded_text(value, 80)
                for key, value in dict(
                    context.get("covariate_operationalizations") or {}
                ).items()
            },
            "covariate_rationales": {
                _bounded_text(key, 80): _bounded_text(value, 500)
                for key, value in list(
                    dict(context.get("covariate_rationales") or {}).items()
                )[:64]
            },
            "covariate_temporal_roles": {
                _bounded_text(key, 80): _bounded_text(value, 40)
                for key, value in list(
                    dict(context.get("covariate_temporal_roles") or {}).items()
                )[:64]
            },
            "execution_concepts": {
                **(
                    {"outcome": _bounded_text(execution_concepts.get("outcome"), 80)}
                    if execution_concepts.get("outcome")
                    else {}
                ),
                **(
                    {
                        "primary_exposure": _bounded_text(
                            execution_concepts.get("primary_exposure"), 80
                        )
                    }
                    if execution_concepts.get("primary_exposure")
                    else {}
                ),
                **(
                    {
                        "primary_exposure_aggregation": _bounded_text(
                            execution_concepts.get("primary_exposure_aggregation"),
                            16,
                        )
                    }
                    if execution_concepts.get("primary_exposure_aggregation")
                    else {}
                ),
                "covariates": [
                    _bounded_text(item, 80)
                    for item in (execution_concepts.get("covariates") or [])
                ][:MAX_LIST_ITEMS],
            },
            "analysis_design": {
                key: _bounded_text(analysis_design.get(key), 80)
                for key in (
                    "analysis_family",
                    "analysis_unit",
                    "variance_estimator",
                    "cluster_unit",
                )
                if analysis_design.get(key)
            },
            "trajectory_design": {
                key: (
                    [_bounded_text(item, 80) for item in trajectory_design[key]][:16]
                    if isinstance(trajectory_design[key], list)
                    else trajectory_design[key]
                )
                for key in (
                    "coordinate_concepts",
                    "descriptive_only_concepts",
                    "window_start_hours",
                    "window_end_hours",
                    "grid_width_hours",
                    "minimum_available_windows",
                    "candidate_cluster_min",
                    "candidate_cluster_max",
                    "stability_resamples",
                    "stability_sample_fraction",
                    "minimum_mean_stability",
                    "minimum_cluster_fraction",
                )
                if trajectory_design.get(key) is not None
            },
            "sensitivity_specs": [
                {
                    key: (
                        [
                            _bounded_text(item, 80)
                            for item in (spec.get(key) or [])
                        ][:16]
                        if key == "execution_variables"
                        else spec.get(key)
                    )
                    for key in (
                        "spec_id",
                        "axis",
                        "strategy",
                        "execution_variables",
                        "landmark_hours",
                        "require_alive_at_landmark",
                        "exclude_negative_event_times",
                        "event_time_variable",
                        "observation_duration_variable",
                        "observation_duration_unit",
                    )
                    if spec.get(key) is not None
                }
                for spec in sensitivity_specs[:16]
                if isinstance(spec, Mapping)
            ],
            "time_window": dict(context.get("time_window") or {}),
            "comparator": _bounded_text(context.get("comparator"), 500),
            "export_format": _bounded_text(context.get("export_format"), 40),
            "analysis_goal": _bounded_text(context.get("analysis_goal"), 1200),
            "current_stage": context.get("current_stage"),
            "last_route": context.get("last_route"),
            "active_job_id": context.get("active_job_id"),
            "confirmations": dict(context.get("confirmations") or {}),
            "idea_handoff": {
                key: idea_handoff.get(key)
                for key in (
                    "schema_version",
                    "run_id",
                    "idea_id",
                    "canonical_handoff_sha256",
                    "status",
                    "accepted_at",
                    "go_no_go",
                    "go_no_go_reason",
                )
                if idea_handoff.get(key) is not None
            },
            "literature_authority": {
                key: literature_authority.get(key)
                for key in (
                    "schema_version",
                    "receipt_id",
                    "receipt_sha256",
                    "status",
                    "result_count",
                    "searched_at",
                    "study_configuration_sha256",
                )
                if literature_authority.get(key) is not None
            },
        }
    )


def project_revision_timestamp(value: Any) -> Optional[str]:
    """Limit revision metadata to a timezone-qualified timestamp."""

    if not isinstance(value, str) or len(value) > 64:
        return None
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return stamp.astimezone(timezone.utc).isoformat() if stamp.tzinfo else None
    except (ValueError, OverflowError):
        return None


def project_study_setup_receipt(study: Mapping[str, Any]) -> StudySetupReceipt:
    """Project the exact bounded StudyContext fields used by workflow review."""

    projected = project_study_context(study)
    if not projected.get("present"):
        return StudySetupReceipt(
            study_context_id="",
            revision=0,
            configured_fields=[],
            configuration={},
        )
    source = projected.get("data_source")
    source = dict(source) if isinstance(source, Mapping) else {}
    configuration: Dict[str, Any] = {
        key: projected.get(key)
        for key in (
            "question",
            "purpose",
            "cohort",
            "modules",
            "outcome",
            "primary_exposure",
            "primary_exposure_concept",
            "covariates",
            "covariate_selection",
            "covariate_operationalizations",
            "execution_concepts",
            "analysis_design",
            "study_family_reading",
            "study_family_pin",
            "question_family_check",
            "stated_adjustments",
            "stated_subgroups",
            "causal_trial_reading",
            "design_variance_basis",
            "sensitivity_specs",
            "time_window",
            "comparator",
            "export_format",
            "analysis_goal",
            "confirmations",
        )
    }
    if projected.get("stated_variables_unread"):
        # A rewound turn restores what it still owed (absent: nothing).
        configuration["stated_variables_unread"] = projected["stated_variables_unread"]
    from easyicu.extensions.skill_attachments import attachment_payload

    configuration["attached_skills"] = attachment_payload(study.get("attached_skills") or [])
    from easyicu.webserver.mention_objects import resolved_payload
    configuration["mentioned_objects"] = resolved_payload(study.get("mentioned_objects") or [])
    for field in (
        "crossdb_selection",
        "covariate_rationales",
        "covariate_temporal_roles",
    ):
        raw = study.get(field)
        configuration[field] = dict(raw) if isinstance(raw, Mapping) else {}
    configuration["data_source"] = {
        key: value
        for key, value in source.items()
        if key
        in {
            "source_id",
            "label",
            "source_type",
            "database",
            "path_digest",
            "status",
            "stays",
        }
        and value not in (None, "")
    }
    configuration["cohort_eligibility_authority"] = (
        cohort_eligibility.validated_authority(study) or {}
    )
    configuration = ensure_safe_projection(configuration)
    return StudySetupReceipt(
        study_context_id=str(projected.get("id") or ""),
        revision=int(projected.get("revision") or 0),
        updated_at=project_revision_timestamp(study.get("updated_at")),
        configured_fields=[key for key, value in configuration.items() if bool(value)],
        configuration=configuration,
    )


def _job_launch_stop_gate(status: Any, kind: Any, error_code: Optional[str]) -> Dict[str, Any]:
    if status == "failed" and error_code in STOP_POLICIES:
        return {"status": "blocked", "reason": error_code}
    if status == "cancelled" and kind in ("extract", "agent-run"):
        reason = "extract_cancelled" if kind == "extract" else "research_pipeline_cancelled"
        return {"status": "blocked", "reason": reason}
    return {}


def project_archived_job_stop(job: Mapping[str, Any]) -> Dict[str, Any]:
    """Restore choices for a bare archived launch using its typed receipt."""

    projected = dict(job)
    if job.get("kind") in ("extract", "agent-run") and not (
        job.get("run_id") or job.get("gate_reason_code") or job.get("next_actions")
    ):
        gate = _job_launch_stop_gate(job.get("status"), job.get("kind"), stable_code(job.get("error_code")))
        if gate:
            projected["next_actions"] = project_stop_next_actions(gate)
    return projected


def project_job(snapshot: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    return _project_job(snapshot, include_progress=True)


def project_job_for_replay(snapshot: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """A size failure of one child must not take its conversation offline."""
    try:
        return project_job(snapshot)
    except PiCopilotError as exc:
        if exc.code != "pi_projection_too_large":
            raise
        return _project_job(snapshot, include_progress=False)


def _project_job(
    snapshot: Optional[Mapping[str, Any]], *, include_progress: bool
) -> Dict[str, Any]:
    if not snapshot:
        return {"present": False}
    events = snapshot.get("events")
    events = events if isinstance(events, list) else []
    result = snapshot.get("result")
    result = result if isinstance(result, Mapping) else {}
    # Completed jobs recover early timings from the audit projection even if
    # the transient Job history has rolled over. No diagnostic detail enters.
    timings = result.get("trace_timings")
    timings = timings if isinstance(timings, list) else []
    audit_run_id = stable_code(result.get("run_id"))
    audit_events = [
        {"type": "progress", "step": row.get("phase"), "label": row.get("event"),
         **({"run_id": audit_run_id} if audit_run_id else {}),
         **({"retry_id": row["retry_id"]}
            if row.get("phase") == "provider_transport_retry"
            and isinstance(row.get("retry_id"), str)
            and re.fullmatch(r"[0-9a-f]{32}", row["retry_id"]) else {}),
         **{key: row[key] for key in (
             "timestamp", "status", "step_id", "current", "total", "planning_unit",
             "started_at", "ended_at",
             "retry_phase", *TRACE_ACTION_KEYS, *TRACE_FACT_KEYS,
         ) if key in row}}
        for row in timings if isinstance(row, Mapping)
    ]
    progress = []
    for event in [*audit_events, *events]:
        if not isinstance(event, Mapping):
            continue
        if str(event.get("type") or "") == "end":
            # Terminal state is projected once below; a raw end event created
            # a second content-free "end" row in the conversation timeline.
            continue
        label = _bounded_text(event.get("label"), 240)
        if label:
            try:
                reject_sensitive_message(label)
            except PiCopilotError:
                label = ""
        progress.append(
            {
                key: event.get(key)
                for key in (
                    "seq",
                    "type",
                    "status",
                    "current",
                    "total",
                    "step",
                    "timestamp",
                    "started_at",
                    "ended_at",
                    "step_id",
                    "actor",
                    "planning_unit",
                    "retry_phase",
                    "current_step",
                    "total_steps",
                )
                if event.get(key) is not None
            }
            | {
                **({"label": label} if label else {}),
                **({"retry_id": event["retry_id"]}
                   if event.get("step") == "provider_transport_retry"
                   and isinstance(event.get("retry_id"), str)
                   and re.fullmatch(r"[0-9a-f]{32}", event["retry_id"]) else {}),
                **({"restart_stage": "metadata_planning"}
                   if event.get("step") == "provider_auto_resume"
                   and event.get("restart_stage") == "metadata_planning" else {}),
                **({"reason_code": code} if (code := stable_code(
                    event.get("reason") or event.get("reason_code")
                )) else {}),
            }
            | _trace_facts(event)
        )
    # Check before compaction can overwrite an older value or drop display
    # facts. A budget fallback must never hide a privacy refusal.
    _check_projection_privacy(progress)
    compacted = bool(len(progress) > MAX_LIST_ITEMS or audit_events)
    if compacted:
        progress = _compact_job_progress(progress)
    if not include_progress:
        progress = []
    run_id = stable_code(result.get("run_id"))
    gate = result.get("gate")
    gate = RunGate.from_payload(gate).to_dict() if isinstance(gate, Mapping) else {}
    error_code = _safe_error_code(snapshot.get("error"))
    stop_gate = gate if gate.get("reason") else _job_launch_stop_gate(
        snapshot.get("status"), snapshot.get("kind"), error_code,
    )
    gate_checks = {
        str(item.get("id") or "").strip(): bool(item.get("passed"))
        for item in (gate.get("checks") or [])
        if isinstance(item, Mapping) and str(item.get("id") or "").strip()
    }
    artifacts = result.get("artifacts")
    artifacts = artifacts if isinstance(artifacts, list) else []
    # A target trial compile's own result: codes and numbers only.
    trial_compile = project_target_trial_compile(result.get("target_trial_compile"))
    revision = result.get("report_revision")
    revision = revision if isinstance(revision, Mapping) else {}
    own_revision = bool(revision.get("revision_id") == snapshot.get("id") and revision)
    report_only = own_revision or any(
        isinstance(event, Mapping) and event.get("step") == "report_repair"
        for event in events
    )
    revision_ready = bool(
        own_revision and snapshot.get("status") == "done"
        and revision.get("schema_version") == "easyicu.web-report-revision/1"
        and revision.get("source_run_id") == run_id
        and revision.get("status") == "pass"
        and revision.get("analysis_steps_executed") == 0
        and revision.get("claim_ceiling") == "analysis_only"
        and revision.get("publication_authorized") is False
        and re.fullmatch(r"[a-f0-9]{64}", str(revision.get("output_sha256") or ""))
    )
    pdf = revision.get("pdf_artifact")
    pdf = pdf if isinstance(pdf, Mapping) else {}
    revision_pdf_ready = bool(
        revision_ready and pdf.get("name") == "manuscript_revision.pdf"
        and pdf.get("revision_id") == snapshot.get("id")
        and pdf.get("manuscript_sha256") == revision.get("output_sha256")
        and re.fullmatch(r"[a-f0-9]{64}", str(pdf.get("sha256") or ""))
        and any(isinstance(row, Mapping) and row.get("name") == pdf.get("name")
                and row.get("sha256") == pdf.get("sha256") for row in artifacts)
    )
    artifact_names = {
        str(row.get("name") or "").strip()
        for row in artifacts
        if isinstance(row, Mapping)
    }
    analysis_artifacts_present = bool(
        "result_tables.json" in artifact_names
        or "figure_gallery.json" in artifact_names
    )
    # ``numeric_verified`` is the manuscript-to-table provenance gate.  It is
    # intentionally false for an analysis-only run that stops before a fully
    # evidence-bound manuscript, so it must not erase completed and
    # automatically validated result tables/figures from the Web workflow.
    # The separate numeric/evidence/reportable fields continue to keep
    # publication claims fail-closed.
    analysis_results_available = bool(
        gate_checks.get("execution_complete") is True
        and analysis_artifacts_present
        and (
            gate_checks.get("analysis_validated") is True
            or (
                gate_checks.get("numeric_verified") is True
                and gate_checks.get("evidence_complete") is True
            )
        )
    )
    diagnostic_only = (
        str(gate.get("status") or "") == "blocked"
        and not bool(result.get("human_review_pending"))
        and not analysis_results_available
    )
    diagnostic_artifacts = {
        "run_context.json",
        "quality_gate.json",
        "scientific_readiness.json",
        "source_run_manifest.json",
        "evidence_ledger.json",
    }
    artifact_refs = []
    for row in artifacts[:80]:
        if not isinstance(row, Mapping):
            continue
        name = _bounded_text(row.get("name"), 160)
        digest = _bounded_text(row.get("sha256"), 64).lower()
        if diagnostic_only and name not in diagnostic_artifacts and not (
            revision_pdf_ready and name == "manuscript_revision.pdf"
        ):
            continue
        if (
            not run_id
            or not name
            or Path(name).name != name
            or not re.fullmatch(r"[a-f0-9]{64}", digest)
        ):
            continue
        artifact_refs.append(
            {
                "kind": (
                    "system_validation_document"
                    if name in {
                        "system_validation_report.html",
                        "system_validation_report.pdf",
                    }
                    else "research_document"
                    if name in {
                        "manuscript_scaffold.pdf",
                        "manuscript_revision.pdf",
                        "manuscript_scaffold.tex",
                        "manuscript_scaffold.bib",
                        "manuscript_audit_appendix.md",
                    }
                    else "research_artifact"
                ),
                "run_id": run_id,
                "artifact": name,
                "label": name,
                "sha256": digest,
                **(
                    {"size": int(row.get("size") or row.get("bytes"))}
                    if isinstance(row.get("size") or row.get("bytes"), int)
                    else {}
                ),
            }
        )
    return _bound_job_projection(
        {
            "present": True,
            "job_id": snapshot.get("id"),
            "kind": snapshot.get("kind"),
            "status": snapshot.get("status"),
            "created_at_epoch": snapshot.get("created"),
            "finished_at_epoch": snapshot.get("finished"),
            "cancel_requested": bool(snapshot.get("cancel_requested")),
            "cancel_reason_code": stable_code(snapshot.get("cancel_reason")),
            "error_code": _safe_error_code(snapshot.get("error")),
            **{key: True for key in ("recovered", "interrupted", "result_omitted")
               if snapshot.get(key) is True},
            **({"persistence_error_code": "job_journal_unavailable"}
               if snapshot.get("persistence_error") == "job_journal_unavailable" else {}),
            "progress": progress,
            **({"progress_compacted": True} if compacted else {}),
            **({"progress_withheld_reason": "projection_budget"} if not include_progress else {}),
            "run_id": run_id,
            "research_input_state": project_research_input_state(
                result.get("research_input_state")
            ),
            "artifact_refs": artifact_refs,
            **{key: gate[key] for key in ("analysis_outcome", "manuscript_outcome", "deliverable_dispositions")
               if key in gate},
            "gate_status": stable_code(gate.get("status")),
            "gate_reason_code": stable_code(gate.get("reason")),
            **gate_detail_projection(gate.get("detail")),
            "next_actions": project_stop_next_actions(stop_gate),
            "execution_complete": gate_checks.get("execution_complete") is True,
            "analysis_validated": gate_checks.get("analysis_validated") is True,
            "numeric_verified": gate_checks.get("numeric_verified") is True,
            "evidence_complete": gate_checks.get("evidence_complete") is True,
            "manuscript_ready": gate_checks.get("manuscript_ready") is True,
            "analysis_results_available": analysis_results_available,
            "limitations": [
                {"step_id": stable_code(item.get("step_id")),
                 "message": _bounded_text(item.get("message"), 500)}
                for item in (gate.get("limitations") or [])[:20]
                if isinstance(item, Mapping)
            ],
            "report_only": report_only,
            "report_revision_ready": revision_ready,
            "report_revision_pdf_ready": revision_pdf_ready,
            "report_revision_id": stable_code(revision.get("revision_id")) if own_revision else "",
            "reportable": bool(gate.get("reportable")),
            "human_review_pending": bool(result.get("human_review_pending")),
            # Planning stopped on a typed design choice the researcher makes.
            **({"plan_decision_pending": True} if result.get("status") == "plan_decision_pending" else {}),
            **(
                {"target_trial_compile": trial_compile}
                if trial_compile is not None
                else {}
            ),
        }
    )


def _projection_bytes(value: Any) -> int:
    # Match ensure_safe_projection's actual wire measurement, including spaces.
    return len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"))


def _progress_table(progress: list[Dict[str, Any]]) -> Dict[str, Any]:
    """Lossless column encoding; each nested list respects MAX_LIST_ITEMS.

    Constant fields (including run coordinates and bilingual reader labels)
    live once in defaults. The decoder restores timestamp from ended_at when
    they coincide. No operation is merged with a different action/attempt.
    """
    rows = []
    for event in progress:
        row = dict(event)
        if row.get("timestamp") == row.get("ended_at"):
            row.pop("timestamp", None)
        rows.append(row)
    defaults = {key: value for key, value in rows[0].items()
                if all(key in row and row[key] == value for row in rows)}
    columns = list(dict.fromkeys(key for row in rows for key in row if key not in defaults))
    dictionaries = {}
    indices = {}
    # A column's repeated values (step ids, actions, reader labels) are stored
    # once, without inheriting a label onto a row that never carried it.
    for key in columns:
        values = [row.get(key) for row in rows]
        unique = {json.dumps(value, ensure_ascii=False, sort_keys=True): value
                  for value in values if value is not None}
        if len(unique) > MAX_LIST_ITEMS:
            continue
        lookup = {encoded: index for index, encoded in enumerate(unique)}
        encoded = [lookup[json.dumps(value, ensure_ascii=False, sort_keys=True)]
                   if value is not None else None for value in values]
        if _projection_bytes(list(unique.values())) + _projection_bytes(encoded) + len(key) + 16 < _projection_bytes(values):
            dictionaries[key] = list(unique.values())
            indices[key] = encoded
    cells = []
    for index, row in enumerate(rows):
        values = [indices[key][index] if key in indices else row.get(key) for key in columns]
        while values and values[-1] is None:
            values.pop()
        cells.append(values)
    return {
        "schema_version": "easyicu.pi-job-progress/1",
        "defaults": defaults,
        "columns": columns,
        "dictionaries": dictionaries,
        "batches": [
            cells[start:start + MAX_LIST_ITEMS]
            for start in range(0, len(cells), MAX_LIST_ITEMS)
        ],
    }


def _bound_job_projection(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic ladder: operations, lossless table, display-free table.

    An irreducible trace cannot fit an arbitrarily large number of identities
    into 32 KiB. Withhold it explicitly rather than silently taking a tail;
    the full trace remains in the run's audit artifacts.
    """
    _check_projection_privacy(payload)
    progress = payload["progress"]
    header = {key: value for key, value in payload.items() if key != "progress"}
    budget = min(MAX_JOB_PROGRESS_BYTES, MAX_PROJECTION_BYTES - _projection_bytes(header) - 256)
    if len(progress) > MAX_LIST_ITEMS or _projection_bytes(progress) > budget:
        progress = _compact_job_progress(progress)
        payload.update(progress=[], progress_compacted=True, progress_operation_count=len(progress))
        # No representation can fit this many nonempty operations in the byte
        # budget. Avoid allocating a table with unbounded batches.
        if progress and len(progress) <= MAX_LIST_ITEMS * MAX_LIST_ITEMS:
            for optional_fields in ((), ("label", "queries", "source_label", "source_database",
                                         "group_variable_label", "outcome_label")):
                table = _progress_table([
                    {key: value for key, value in row.items() if key not in optional_fields
                     # Legacy step/verdict/reuse semantics still live in these
                     # fixed labels; only typed action prose is redundant.
                     or (key == "label" and (not row.get("action")
                                             or row.get("step") in {"step", "resume", "planning"}))}
                    for row in progress
                ])
                if _projection_bytes(table) <= budget:
                    payload["progress_table"] = table
                    if optional_fields:
                        payload["progress_display_facts_omitted"] = True
                    break
        if "progress_table" not in payload:
            payload["progress_withheld_reason"] = "projection_budget"
    try:
        return ensure_safe_projection(payload)
    except PiCopilotError as exc:
        if exc.code != "pi_projection_too_large":
            raise
    # Even artifact lists or optional setup receipts can consume the entire
    # contract. Keep the typed outcome and as many complete references as fit.
    minimal = {key: value for key, value in payload.items() if key not in {
        "progress_table", "target_trial_compile", "research_input_state",
    }}
    minimal.update(progress=[], progress_compacted=True, progress_withheld_reason="projection_budget")
    refs = minimal.pop("artifact_refs")
    minimal["artifact_refs"] = []
    for ref in refs:
        candidate = {**minimal, "artifact_refs": [*minimal["artifact_refs"], ref]}
        if _projection_bytes(candidate) > MAX_PROJECTION_BYTES - 128:
            minimal["artifact_refs_withheld_reason"] = "projection_budget"
            break
        minimal["artifact_refs"].append(ref)
    return ensure_safe_projection(minimal)


def _visible_fact_text(value: Any, limit: int) -> str:
    text = _bounded_text(value, limit)
    if not text:
        return ""
    try:
        reject_sensitive_message(text)
    except PiCopilotError:
        return ""
    return text


def _trace_facts(event: Mapping[str, Any]) -> Dict[str, Any]:
    """Project the closed trace-action facts of one job event.

    ``run_step_trace.trace_action`` produced them from fixed host envelopes;
    the projection re-checks each type so a transport cannot widen them.
    """

    facts: Dict[str, Any] = {}
    if (event.get("action") == "literature_build"
            and event.get("literature_record_registered") is True):
        facts["literature_record_registered"] = True
    for key in ("action", "executor", "run_kind", "repair_kind", "run_id"):
        code = stable_code(event.get(key))
        if code:
            facts[key] = code
    for key in ("attempt", "group_variable_count", "plan_step_count", "query_count", "record_count"):
        value = event.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 100_000:
            facts[key] = value
    # The research context's own counts: a large database holds millions of stays.
    for key in ("stay_count", "variable_count"):
        value = event.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 10_000_000:
            facts[key] = value
    for key in ("source_label", "source_database"):
        text = _visible_fact_text(event.get(key), 160)
        if text:
            facts[key] = text
    for key in ("group_variable_label", "outcome_label"):
        raw = event.get(key)
        if not isinstance(raw, Mapping):
            continue
        labels = {
            language: text
            for language in ("zh", "en")
            if isinstance(raw.get(language), str)
            and (text := _visible_fact_text(raw[language], 240))
        }
        if labels:
            facts[key] = labels
    queries = event.get("queries")
    if isinstance(queries, list):
        shown = [text for text in (_visible_fact_text(item, 200) for item in queries[:4]) if text]
        if shown:
            facts["queries"] = shown
    return facts


def _compact_job_progress(events: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
    """Bound repeated updates by operation, preserving both timing endpoints.

    Keeping a tail of messages erased entire early steps. Compaction is by
    typed step identity (or the legacy fixed envelope), never by recency.
    """
    grouped: Dict[tuple, Dict[str, Any]] = {}
    for event in events:
        step = str(event.get("step") or event.get("type") or "")
        step_id = str(event.get("step_id") or "")
        if not step_id and step in {"step", "coder", "runner", "resume"}:
            match = re.search(r"(?:Step \d+/\d+ [^:]+: |for |completed[^:]*: )([A-Za-z0-9_.-]+)\.?$", str(event.get("label") or ""))
            step_id = match[1].rstrip(".") if match else ""
        # Typed actions stay distinct: each repair attempt and each planning
        # validation attempt is its own operation with its own times.
        key = (step, step_id, event.get("planning_unit"), event.get("retry_phase"),
               event.get("retry_id") if step == "provider_transport_retry" else None,
               event.get("current") if step.startswith("provider_") or event.get("action") else None,
               event.get("action"), event.get("repair_kind"), event.get("attempt"))
        previous = grouped.get(key)
        timestamp = str(event.get("timestamp") or "")
        row = {**(previous or {}), **event}
        start = str(event.get("started_at") or timestamp)
        end = str(event.get("ended_at") or timestamp)
        if start or end:
            row.update(
                started_at=min(str((previous or {}).get("started_at") or start), start),
                ended_at=max(str((previous or {}).get("ended_at") or end), end),
            )
        if step_id:
            row["step_id"] = step_id
        grouped[key] = row
    return list(grouped.values())


def project_run_outcome(
    review: Optional[Mapping[str, Any]],
    *,
    review_evidence_refs: Optional[Iterable[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Project a durable, path-free completed-run result for Guided Copilot."""

    if not isinstance(review, Mapping) or not review.get("ok"):
        return {"present": False}
    gate = review.get("gate")
    gate = RunGate.from_payload(gate).to_dict() if isinstance(gate, Mapping) else {}
    projection = project_job(
        {
            "id": review.get("run_id"),
            "kind": "agent-run",
            "status": "done",
            "result": {
                "run_id": review.get("run_id"),
                "gate": gate,
                "artifacts": review.get("artifacts") or [],
                "human_review_pending": False,
            },
        }
    )
    artifact_payloads = review.get("artifact_payloads")
    artifact_payloads = (
        artifact_payloads if isinstance(artifact_payloads, Mapping) else {}
    )
    provenance = artifact_payloads.get("manuscript_provenance.json") or {}
    revision = (provenance.get("report_revision") or {}) if isinstance(provenance, Mapping) else {}
    # This is draft availability only, not the immutable source manuscript
    # gate or permission to publish. Payloads have passed the run ledger check.
    projection["report_revision_ready"] = bool(
        isinstance(revision, Mapping)
        and revision.get("schema_version") == "easyicu.web-report-revision/1"
        and revision.get("status") == "pass"
        and revision.get("source_run_id") == review.get("run_id")
        and revision.get("analysis_steps_executed") == 0
        and revision.get("claim_ceiling") == "analysis_only"
        and revision.get("publication_authorized") is False
        and re.fullmatch(r"[a-f0-9]{64}", str(revision.get("output_sha256") or ""))
        and revision.get("output_sha256") == provenance.get("manuscript_sha256")
    )
    pdf = revision.get("pdf_artifact") if isinstance(revision, Mapping) else None
    projection["report_revision_pdf_ready"] = bool(
        projection["report_revision_ready"] and isinstance(pdf, Mapping)
        and pdf.get("name") == "manuscript_revision.pdf"
        and pdf.get("revision_id") == revision.get("revision_id")
        and pdf.get("manuscript_sha256") == revision.get("output_sha256")
        and any(row.get("artifact") == pdf.get("name") and row.get("sha256") == pdf.get("sha256")
                for row in projection.get("artifact_refs", []))
    )
    if not projection["report_revision_pdf_ready"]:
        projection["artifact_refs"] = [row for row in projection.get("artifact_refs", [])
                                       if row.get("artifact") != "manuscript_revision.pdf"]
    figure_gallery = artifact_payloads.get("figure_gallery.json")
    if isinstance(figure_gallery, Mapping):
        figures = figure_gallery.get("figures")
        figure_count = len(figures) if isinstance(figures, list) else 0
        projection["figure_count"] = figure_count
        if figure_count == 0:
            projection["artifact_refs"] = [
                row
                for row in list(projection.get("artifact_refs") or [])
                if row.get("artifact") != "figure_gallery.json"
            ]
    projected_review_refs = []
    for row in list(review_evidence_refs or [])[:40]:
        if not isinstance(row, Mapping):
            continue
        evidence_id = _bounded_text(row.get("evidence_id"), 160)
        digest = _bounded_text(row.get("sha256"), 64).lower()
        reference = _bounded_text(row.get("reference"), 240)
        if (
            not re.fullmatch(r"[A-Za-z0-9_.-]{1,160}", evidence_id)
            or not re.fullmatch(r"[a-f0-9]{64}", digest)
            or not reference
        ):
            continue
        projected_review_refs.append(
            {
                "reference": reference,
                "evidence_id": evidence_id,
                "sha256": digest,
                "kind": _bounded_text(row.get("kind") or "artifact", 80),
                "label": _bounded_text(row.get("label") or reference, 160),
                "description": _bounded_text(row.get("description"), 500),
                **(
                    {"pointer": _bounded_text(row.get("pointer"), 500)}
                    if row.get("pointer")
                    else {}
                ),
            }
        )
    projection["review_evidence_refs"] = projected_review_refs
    return ensure_safe_projection(
        {
            key: value
            for key, value in projection.items()
            if key
            in {
                "present",
                "run_id",
                "artifact_refs",
                "gate_status",
                "gate_reason_code",
                "gate_detail_code",
                "gate_detail_cause_code",
                "gate_detail_mismatch_fields",
                "gate_detail_step_id",
                "gate_detail_step_title",
                "gate_detail_runner_kind",
                "gate_transport_retries",
                "plan_repair",
                "gate_missing_concepts",
                "next_actions",
                "execution_complete",
                "analysis_validated",
                "numeric_verified",
                "evidence_complete",
                "manuscript_ready",
                "analysis_outcome",
                "manuscript_outcome",
                "deliverable_dispositions",
                "report_revision_ready",
                "report_revision_pdf_ready",
                "analysis_results_available",
                "figure_count",
                "review_evidence_refs",
                "reportable",
            }
        }
    )


_CLINICAL_NOTATION = r"mg/kg/min|mL/kg/h|mcg/kg/min|mmol/L|PaO2/FiO2|SpO2/FiO2|P/F|S/F|24h/48h|and/or"
_UNSAFE_PROSE = re.compile(
    r"""(?:\b(?:[a-z][\w+.-]*://|www\.|javascript:|data:)[^\s"'<>，。]+"""
    rf"""|(?<!\S)(?![(\[{{<"'`*]*(?:{_CLINICAL_NOTATION})[.,;:!?\])}}>"'`*，。]*(?!\S))"""
    r"""(?:[^\s/\\]+[/\\]\S*|[/\\]\S+)"""
    r"""|\b[\w.-]+\.(?:jsonl?|csv|parquet|tsv|db|sqlite|log|key|env|md|html|pdf|py|ya?ml)\b"""
    r"|(?<![\w])(?:job_[\w-]+|[a-f0-9]{12}|[a-f0-9]{32,}|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})(?![\w]))",
    re.I,
)
_JOB_ID_PAT = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}"
# Pi SessionManager uses short hex IDs with a UUIDv4 fallback on collisions.
_SESSION_ENTRY_ID_PAT = r"[0-9a-f]{8}(?:-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12})?"
_LIT_URL_PAT = r"(?:https://pubmed\.ncbi\.nlm\.nih\.gov/[0-9]{1,12}/|https://doi\.org/10\.[0-9]{4,9}/[A-Za-z0-9._;()/:+\-]+)"
_MEDIA_TYPES = {
    **{ext: MimeTypes().guess_type(f"file.{ext}")[0] for ext in "pdf png svg csv json txt html zip".split()},
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "md": "text/markdown",
}


def _resource_media_type(name: str) -> str:
    return _MEDIA_TYPES.get(Path(name).suffix[1:].lower(), "application/octet-stream")

def _safe_token(value: Any, pattern: str, limit: int = 160) -> Optional[str]:
    if not isinstance(value, str) or len(value) > limit or ".." in value:
        return None
    return value if re.fullmatch(pattern, value, re.ASCII) else None


def _digest(value: Any) -> str:
    return (_safe_token(value, r"[a-fA-F0-9]{64}", 64) or "").lower()


def _project_text_blocks(blocks: list[str]) -> list[str]:
    text = "".join(blocks)
    if any(pattern.search(text) for pattern in _SENSITIVE_TEXT_PATTERNS[0:4] + _SENSITIVE_TEXT_PATTERNS[5:]):
        return [""] * len(blocks)
    masked = _UNSAFE_PROSE.sub(lambda match: "\0" * len(match[0]), text)
    result, offset = [], 0
    for block in blocks:
        part = masked[offset : offset + len(block)].replace("\0", "")
        cleaned = sanitize_user_visible_text(part, fragment=True)
        result.append(part if cleaned == _collapse(part, fragment=True) else cleaned)
        offset += len(block)
    return result


def _project_assistant_text(value: str) -> str:
    return _project_text_blocks([value])[0]


def _project_replay_resource(value: Any, live: bool, event: dict) -> Optional[dict]:
    if not isinstance(value, Mapping):
        return None
    kind = str(value.get("kind") or "").strip()
    if kind == "literature_source":
        url = _safe_token(value.get("url"), _LIT_URL_PAT, 500)
        plain = ("label", "title", "venue", "relevance", "retrieval_rationale")
        if not url or any(_UNSAFE_PROSE.search(str(value.get(key) or "")) for key in plain):
            return None
        resource = {
            "kind": kind,
            "url": url,
            "label": _bounded_text(value.get("label"), 160),
            "title": _bounded_text(value.get("title"), 500),
            "year": _safe_token(str(value.get("year")), r"[0-9]{4}"),
            "venue": _bounded_text(value.get("venue"), 240),
            "doi": _safe_token(value.get("doi"), r"10\.[0-9]{4,9}/[A-Za-z0-9._;()/:+\-]+", 240),
            "pmid": _safe_token(str(value.get("pmid")), r"[0-9]{1,12}"),
            "authority_class": _safe_token(value.get("authority_class"), r"literature_(?:method|retrieval_candidate)"),
        }
        retrieval_fit = stable_code(value.get("retrieval_fit"))
        if retrieval_fit in {
            "direct_retrieval_fit",
            "adjacent_retrieval_fit",
            "unclassified",
        }:
            resource["retrieval_fit"] = retrieval_fit
            resource["retrieval_rationale"] = _bounded_text(
                value.get("retrieval_rationale"), 600
            )
        if value.get("relevance"):
            resource["relevance"] = _bounded_text(value.get("relevance"), 600)
        return resource
    if kind in {
        "research_artifact",
        "research_document",
        "system_validation_document",
    }:
        run_id = stable_code(value.get("run_id"))
        artifact = value.get("artifact")
        digest = _digest(value.get("sha256"))
        allowed = _RUN_DOCUMENT_SPECS if kind.endswith("document") else _RUN_ARTIFACT_NAMES
        if not run_id or not isinstance(artifact, str) or artifact not in allowed:
            return None
        if not digest and (not live or value.get("sha256") is not None):
            return None
        label = _project_assistant_text(str(value.get("label") or ""))
        return {
            "kind": kind,
            "run_id": run_id,
            "artifact": artifact,
            "label": _bounded_text(label, 160) or artifact,
            "media_type": _resource_media_type(artifact),
            **({"sha256": digest} if digest else {}),
        }
    if kind == "idea_plan":
        run_id = stable_code(value.get("run_id"))
        artifact = value.get("artifact")
        if not run_id or artifact != "idea_plan.json":
            return None
        return {
            "kind": kind,
            "run_id": run_id,
            "artifact": artifact,
            "label": _bounded_text(
                value.get("label") or "Idea Mining plan preview", 160
            ),
            "media_type": "application/json",
            "authority_class": "idea_mining_planning_only",
        }
    if kind == "data_package_review":
        study_id = stable_code(value.get("study_context_id"))
        digest = _digest(value.get("review_sha256"))
        revision = value.get("study_revision")
        if (
            not study_id
            or type(revision) is not int
            or revision < 0
            or not re.fullmatch(r"[a-f0-9]{64}", digest)
        ):
            return None
        return {
            "kind": kind,
            "study_context_id": study_id,
            "study_revision": revision,
            "review_sha256": digest,
            "label": _bounded_text(value.get("label"), 160),
            "media_type": "application/json",
        }
    if kind == "data_workbench_snapshot":
        view = stable_code(value.get("view"))
        digest = _digest(value.get("snapshot_sha256"))
        if (
            view
            not in {
                "cohort_summary",
                "feature_distribution",
                "icd_cohort_preview",
                "patient_timeline",
                "crossdb_comparison",
            }
            or not re.fullmatch(r"[a-f0-9]{64}", digest)
        ):
            return None
        return {
            "kind": kind,
            "view": view,
            "snapshot_sha256": digest,
            "label": _bounded_text(value.get("label") or "Data Workbench", 160),
            "media_type": "application/json",
        }
    if kind == "native_workspace":
        route = stable_code(value.get("route"))
        study_id = stable_code(value.get("study_context_id"))
        revision = value.get("study_revision")
        state = stable_code(value.get("state"))
        source_id = stable_code(value.get("source_id"))
        expected_database = stable_code(value.get("expected_database"))
        entry_mode = stable_code(value.get("entry_mode"))
        extraction_scope = stable_code(value.get("extraction_scope"))
        allowed_databases = {"miiv", "mimic", "eicu", "aumc", "hirid", "sic"}
        allowed_scopes = {"study_required", "all_supported", "reuse_prepared_full"}
        if (
            route != "extraction"
            or not study_id
            or type(revision) is not int
            or revision < 0
            or state not in {"setup", "running", "review"}
            or (source_id and not re.fullmatch(r"src_[a-f0-9]{12}", source_id))
            or (expected_database and expected_database not in allowed_databases)
            or (entry_mode and entry_mode != "source_binding")
            or (extraction_scope and extraction_scope not in allowed_scopes)
        ):
            return None
        return {
            "kind": kind,
            "route": route,
            "state": state,
            "study_context_id": study_id,
            "study_revision": revision,
            "label": _bounded_text(value.get("label") or "Data Extraction", 160),
            "media_type": "application/octet-stream",
            **({"source_id": source_id} if source_id else {}),
            **({"entry_mode": entry_mode} if entry_mode else {}),
            **({"extraction_scope": extraction_scope} if extraction_scope else {}),
            **(
                {"expected_database": expected_database}
                if expected_database
                else {}
            ),
        }
    if kind in {"file", "webpage"}:
        file_name = _safe_token(value.get("file"), r"[^:\\\x00-\x1f\x7f]+", 240) or ""
        parts = file_name.split("/")
        if (
            not file_name
            or event.get("status") != "ok"
            or event.get("tool_name") not in WORKSPACE_TOOLS
            or file_name.startswith("/")
            or any(part in {"", ".", ".."} for part in parts)
        ):
            return None
        digest = _digest(value.get("sha256"))
        checked_digest = _digest(value.get("checked_sha256"))
        if not checked_digest and (kind == "webpage" or not digest):
            return None
        return {
            "kind": kind,
            "file": file_name,
            "label": _bounded_text(value.get("label") or parts[-1], 160),
            "media_type": _resource_media_type(file_name),
            **(
                {"sha256": digest}
                if re.fullmatch(r"[a-f0-9]{64}", digest)
                else {}
            ),
            **({"checked_sha256": checked_digest} if re.fullmatch(r"[a-f0-9]{64}", checked_digest) else {}),
        }
    return None


_TRANSCRIPT_TOOL_BLOCKS = ("tool_call", "tool_result")
_TRANSCRIPT_OMISSION = {"type": "text", "text": "[Content unavailable]"}


def _project_call(value, handle):
    return handle("call", value) if isinstance(value, str) and value.strip() else None


def project_transcript(rows: Any, *, limit: int = 200, handle=None):
    """Project public transcript rows and replace malformed content in place."""
    if not isinstance(rows, list):
        return []
    projected: list[Dict[str, Any]] = []
    for row in rows[:limit]:
        role = row.get("role") if isinstance(row, Mapping) else None
        content = row.get("content") if isinstance(row, Mapping) else None
        if role not in ("assistant", "user", "tool", "system-notice") or not isinstance(content, list):
            projected.append({"role": "system-notice", "content": [dict(_TRANSCRIPT_OMISSION)]})
            continue
        assistant_text = []
        blocks: list[dict] = []
        for block in content:
            kind = block.get("type") if isinstance(block, Mapping) else None
            if kind in _TRANSCRIPT_TOOL_BLOCKS:
                event_type = "tool_start" if kind == "tool_call" else "tool_end"
                fields = _EVENT_FIELDS[event_type].split() + (
                    "receipt resource resources job_id required_action grantable_by_turn".split()
                )
                receipt = project_pi_replay_event(
                    {key: block.get(key) for key in fields} | {"type": event_type},
                    # History links submitted jobs by their validated host job ID.
                    live=True,
                    private=True,
                    handle=handle or (lambda *_: None),
                )
                receipt.pop("at")
                if not block.get("tool_name"):
                    receipt.pop("tool_name")
                receipt["type"] = kind
                blocks.append(receipt)
                continue
            if kind == "text" and role != "tool" and isinstance(block.get("text"), str):
                projected_block = {"type": "text", "text": block["text"]}
                if role == "user":
                    projected_block["text"] = project_user_turn_text(block["text"])
                else:
                    assistant_text.append(projected_block)
                blocks.append(projected_block)
                continue
            if kind == "thinking" and role == "assistant":
                blocks.append({"type": "thinking"})
                continue
            blocks.append(dict(_TRANSCRIPT_OMISSION))
        texts = _project_text_blocks([block["text"] for block in assistant_text])
        for block, text in zip(assistant_text, texts, strict=True):
            block["text"] = text
        public = {"role": role, "content": blocks}
        for key, pattern in (
            ("entry_id", _SESSION_ENTRY_ID_PAT),
            ("timestamp", _EVENT_TIME),
            ("stop_reason", _EVENT_TOKENS["stop_reason"]),
            ("error_code", _EVENT_TOKENS["error_code"]),
        ):
            if value := _safe_token(row.get(key), pattern):
                public[key] = value
        projected.append(public)
    return projected


_EVENT_TIME = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)"
_LIVE_ACTIONS = frozenset("configure idea literature extract run provider_run report_revision cancel workspace_write mcp_read".split())
_EVENT_TOKENS = {
    "status": r"ok|blocked|not_found|failed|error",
    "stop_reason": r"stop|length|toolUse|error|aborted|complete",
    "error_code": "|".join("""
        pi_model_context_limit pi_model_rate_limited pi_model_provider_unavailable pi_model_provider_error
        pi_shell_provider_call_without_message pi_shell_token_budget_exhausted
        pi_shell_message_provider_call_budget_exhausted pi_shell_session_provider_call_budget_exhausted
        pi_shell_message_cost_budget_exhausted pi_shell_session_cost_budget_exhausted
        invalid_mode malformed_input empty_input non_icu_out_of_scope
    """.split()),
}
_EVENT_FIELDS = {
    "tool_start": "tool_call_id tool_name",
    "tool_progress": "tool_call_id tool_name",
    "tool_end": "tool_call_id tool_name status code is_error",
    "message_end": "stop_reason code error_code",
    "turn_start": "turn_index",
    "turn_end": "turn_index",
    "retry": "attempt max_attempts",
    "agent_cycle_end": "will_retry",
    "compaction_end": "aborted",
}
_HANDOFF_TOOLS = {
    "easyicu_extraction_submitted": "easyicu_start_extraction",
    "easyicu_demo_source_preparation_submitted": "easyicu_prepare_demo_source",
    "easyicu_run_submitted": "easyicu_run",
    "easyicu_full_run_submitted": "easyicu_run easyicu_request_replan easyicu_resume",
    "easyicu_report_repair_submitted": "easyicu_repair_report",
    target_trial_setup.TARGET_TRIAL_COMPILE_SUBMITTED: "easyicu_state_target_trial",
}
_EVENT_TOKENS["code"] = "|".join(list(_HANDOFF_TOOLS) + """
    pi_scope_refused plan_lock_mismatch
    ok study_context_ready study_context_projected study_context_updated capability_policy_projected
    easyicu_research_workflow_projected easyicu_local_source_workspace_ready easyicu_active_export_reused
    easyicu_plan_projected easyicu_evidence_projected easyicu_validation_projected easyicu_run_projected
    easyicu_result_projected easyicu_manuscript_projected easyicu_idea_mined easyicu_idea_handoff_prepared
    easyicu_idea_literature_adjudicated easyicu_idea_feasibility_assessed easyicu_idea_handoff_accepted
    pi_workspace_preview_ready pi_action_authorization_required pi_action_grant_consumed
    pi_session_data_source_confirmation_required pi_workspace_runtime_qa_failed pi_gateway_timeout easyicu_data_package_review_ready
""".split())


def _new_handle(kind: str, _value: str) -> str:
    return f"{kind}-{token_urlsafe(12)}"


def submitted_pi_event_job(event: Mapping[str, Any]) -> Optional[str]:
    if event.get("type") != "tool_end" or event.get("status") != "ok" or event.get("is_error", False) is not False:
        return None
    code, name = event.get("code"), event.get("tool_name")
    if isinstance(code, str) and name in _HANDOFF_TOOLS.get(code, "").split():
        return _safe_token(event.get("job_id"), _JOB_ID_PAT)
    return None


def _optional_projection(value: Any) -> Any:
    try:
        return ensure_safe_projection(value)
    except PiCopilotError:
        return None


def project_pi_replay_event(event, *, live=False, private=False, handle=_new_handle):
    event_type = event.get("type") if isinstance(event, Mapping) else None
    if not isinstance(event_type, str):
        return None
    at = _safe_token(event.get("at"), _EVENT_TIME, 32) or ""
    if live and event_type == "text_complete" and isinstance(event.get("delta"), str):
        delta = _project_assistant_text(event["delta"])
        return {"type": "text_delta", "at": at, "delta": delta}
    if event_type == "model_changed" and not live:
        payload = {"type": event_type, "role": "system"}
        for key in ("previous_model", "model"):
            value = event.get(key)
            payload[key] = value if value in PROVIDER_DEFAULT_MODELS.values() else "model"
        return payload
    if event_type not in {
        "run_start",
        "turn_start",
        "assistant_start",
        "thinking_start",
        "thinking_end",
        "tool_start",
        "tool_progress",
        "tool_end",
        "message_end",
        "turn_end",
        "agent_cycle_end",
        "run_end",
        "compaction_start",
        "compaction_end",
        "retry",
    }:
        return None
    payload: Dict[str, Any] = {
        "type": event_type,
        "at": at,
    }
    for key in _EVENT_FIELDS.get(event_type, "").split():
        value = event.get(key)
        if key == "tool_name":
            payload[key] = value if value in _EVENT_TOOL_NAMES else "tool"
        elif key == "tool_call_id":
            if call := _project_call(value, handle):
                payload[key] = call
        elif key in _EVENT_TOKENS:
            if token := _safe_token(value, _EVENT_TOKENS[key]):
                payload[key] = token
        elif key in ("is_error", "will_retry", "aborted"):
            if isinstance(value, bool):
                payload[key] = value
        elif type(value) is int and 0 <= value < 2**53:
            payload[key] = value
    if event_type.startswith("compaction_"):
        reason = event.get("reason_code", event.get("reason"))
        if reason in ("threshold", "overflow", "manual"):
            payload["reason_code"] = reason
    if live and event_type == "message_end":
        blocks = event.get("text_blocks")
        if isinstance(blocks, list):
            payload["text_blocks"] = _project_text_blocks([x for x in blocks if isinstance(x, str)])
    if event_type != "tool_end":
        return payload
    if (
        payload.get("code") == "plan_lock_mismatch"
        and payload.get("status") == "error"
        and payload.get("tool_name", "").startswith(ENGINE_TOOL_PREFIX)
    ):
        payload["forward_action"] = PLAN_LOCK_FORWARD_ACTION
    if job_id := submitted_pi_event_job(event):
        payload["job_id"] = job_id if private else handle("job", job_id)
    if receipt := project_tool_receipt(event).get("receipt"):
        payload["receipt"] = receipt
        receipt["question_evidence"] = [
            clean for item in event["receipt"]["question_evidence"][:4]
            if isinstance(item, str) and (clean := _project_assistant_text(item)[:300])
        ]
    def project_resource(raw: Any):
        return _optional_projection(_project_replay_resource(raw, live, payload))

    resource = project_resource(event.get("resource"))
    if resource is not None:
        payload["resource"] = resource
    resources = [
        projected
        for raw in (event["resources"] if isinstance(event.get("resources"), list) else [])[:80]
        if (projected := project_resource(raw)) is not None
    ]
    if resources and _projection_bytes(resources) < MAX_PROJECTION_BYTES // 2:
        payload["resources"] = resources
    if live:
        action = event.get("required_action")
        if isinstance(action, str) and action in _LIVE_ACTIONS:
            payload["required_action"] = action
        for key in ("grantable_by_turn", "host_rebind_after_turn"):
            if isinstance(event.get(key), bool):
                payload[key] = event[key]
    idea_mining = event.get("idea_mining")
    if isinstance(idea_mining, Mapping):
        idea = idea_mining.get("idea")
        feasibility = idea_mining.get("feasibility")
        if isinstance(idea, Mapping):
            mapped = idea.get("mapped_concepts")
            slots = idea.get("unresolved_slots")
            concepts = [
                {
                    key: _bounded_text(row.get(key), 180)
                    for key in (
                        "concept_id",
                        "label",
                        "module",
                        "role",
                        "status",
                    )
                    if row.get(key) is not None
                }
                | (
                    {"available": bool(row.get("available"))}
                    if isinstance(row.get("available"), bool)
                    else {}
                )
                for row in (mapped if isinstance(mapped, list) else [])[:24]
                if isinstance(row, Mapping)
            ]
            payload["idea_mining"] = {
                "run_id": stable_code(idea_mining.get("run_id")),
                "selected_idea_id": stable_code(
                    idea_mining.get("selected_idea_id")
                ),
                "idea": {
                    key: _bounded_text(idea.get(key), 1600)
                    for key in (
                        "idea_title",
                        "population",
                        "exposure_or_predictor",
                        "outcome",
                        "analysis_family",
                        "rationale",
                        "go_no_go",
                        "go_no_go_reason",
                        "next_action",
                        "plan_status",
                    )
                    if idea.get(key) is not None
                }
                | {
                    "mapped_concepts": concepts,
                    "unresolved_slots": [
                        _bounded_text(value, 120)
                        for value in (slots if isinstance(slots, list) else [])[:8]
                    ],
                    "design_support": (
                        {
                            key: idea["design_support"].get(key)
                            for key in (
                                "card_id",
                                "version",
                                "file_sha256",
                                "trust_level",
                                "review_status",
                                "summary",
                                "population",
                                "time_zero",
                                "outcome_family",
                                "requires_confirmation",
                                "stop_conditions",
                                "citations",
                                "authority",
                            )
                            if idea["design_support"].get(key) is not None
                        }
                        if isinstance(idea.get("design_support"), Mapping)
                        else {}
                    ),
                },
                "feasibility": (
                    {
                        "status": stable_code(feasibility.get("status")),
                        "reason": _bounded_text(feasibility.get("reason"), 1600),
                        "reportable": feasibility.get("reportable") is True,
                    }
                    if isinstance(feasibility, Mapping)
                    else {}
                ),
            }
            _clean_design_support(payload["idea_mining"]["idea"]["design_support"])
    if "idea_mining" in payload and not _optional_projection(payload):
        payload.pop("idea_mining")
    return payload


def _clean_design_support(ds: Dict[str, Any]) -> None:
    if digest := _digest(ds.pop("file_sha256", None)):
        ds["file_sha256"] = digest
    if isinstance(ds.get("citations"), list):
        cites = [dict(r) for r in ds["citations"][:4] if isinstance(r, Mapping)]
        for item in cites:
            if url := _safe_token(item.pop("url", None), _LIT_URL_PAT, 500):
                item["url"] = url
        ds["citations"] = cites


project_browser_pi_event = partial(project_pi_replay_event, live=True)


def project_capabilities(payload: Mapping[str, Any]) -> Dict[str, Any]:
    settings = payload.get("settings")
    settings = settings if isinstance(settings, Mapping) else {}
    capabilities = payload.get("capabilities")
    capabilities = capabilities if isinstance(capabilities, Mapping) else {}
    result: Dict[str, Any] = {"settings": dict(settings), "capabilities": {}}
    for name, raw in capabilities.items():
        row = raw if isinstance(raw, Mapping) else {}
        result["capabilities"][str(name)] = {
            key: row.get(key)
            for key in (
                "enabled",
                "available",
                "status",
                "reason",
                "behavior",
                "scope",
            )
            if row.get(key) is not None
        }
    return ensure_safe_projection(result)


def project_run_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    pending_review_reason_codes = [
        stable_code(item)
        for item in (row.get("pending_review_reason_codes") or [])
        if stable_code(item)
    ][:16]
    waiting_for_plan_review = (
        str(row.get("run_status") or "") == "human_review_pending"
        and bool(
            {
                "operator_plan_approval_required",
                "plan_scientific_changes_required",
                "scientific_plan_review_policy_stale",
                "agent_plan_revision_nonconvergent",
                # A plan that refuses its approval (its population, or an
                # analysis the question asks for) is still a plan under review:
                # nothing has been analysed.
                *PLAN_APPROVAL_STOPS,
            }
            & set(pending_review_reason_codes)
        )
    )
    projected = {
            key: row.get(key)
            for key in (
                "run_id",
                "study_id",
                "scientific_configuration_sha256",
                "mode",
                "run_type",
                "engine",
                "gate_status",
                "analysis_outcome",
                "manuscript_outcome",
                "run_status",
                "readiness_status",
                "signed",
                "signoff_stale",
                "integrity_status",
                "reportable",
                "draft_unlocked",
                "artifact_count",
                "artifact_names",
                "plan_available",
                "updated_at",
                "plan_approval_allowed",
                "scientific_plan_review_status",
                "scientific_plan_review_score",
                "plan_revision_source_run_id",
                "plan_revision_nonconvergent",
            )
            if row.get(key) is not None
        }
    if pending_review_reason_codes:
        projected["pending_review_reason_codes"] = pending_review_reason_codes
    projected["next_actions"] = project_stop_next_actions(
        {"status": row.get("gate_status"), "reason": row.get("gate_reason"),
         "detail": row.get("gate_detail"), "next_actions": row.get("next_actions")},
        pending_reason_codes=pending_review_reason_codes,
    )
    if waiting_for_plan_review:
        # Result/manuscript files are intentionally emitted as governed
        # placeholders at the plan stage.  Make the execution state explicit
        # so a conversational model cannot infer that analysis ran merely from
        # those filenames.
        projected.update(
            {
                "execution_phase": "plan_review",
                "human_plan_review_pending": True,
                "plan_approval_allowed": plan_approval_allowed(row),
                "analysis_executed": False,
                "scientific_results_available": False,
                "artifact_semantics": "plan_stage_placeholders_not_analysis_results",
            }
        )
    return ensure_safe_projection(projected)


def project_artifacts(rows: Iterable[Mapping[str, Any]]) -> list[Dict[str, Any]]:
    projected = []
    for row in list(rows)[:MAX_LIST_ITEMS]:
        size = row.get("size")
        if size is None:
            size = row.get("bytes")
        kind = row.get("kind")
        media_type = row.get("media_type")
        if media_type is None and kind == "json":
            media_type = "application/json"
        projected.append(
            {
                key: value
                for key, value in (
                    ("name", row.get("name")),
                    ("size", size),
                    ("size_bytes", row.get("size_bytes")
                     if type(row.get("size_bytes")) is int
                     and 0 <= row["size_bytes"] <= MAX_ARTIFACT_SIZE_BYTES else None),
                    ("sha256", row.get("sha256")),
                    ("media_type", media_type),
                    ("kind", kind),
                )
                if value is not None
            }
        )
    return ensure_safe_projection(projected)


def bounded_json_projection(
    value: Any, *, max_bytes: int = MAX_PROJECTION_BYTES
) -> Any:
    """Keep approved structured artefacts bounded without inventing a summary."""

    ensure_safe_projection(value, max_bytes=max_bytes)
    return value


def _check_projection_privacy(value: Any) -> None:
    """Privacy precedes size checks, including fields a size fallback omits."""
    def visit(node: Any) -> None:
        if isinstance(node, Mapping):
            for key, child in node.items():
                normalized = str(key).strip().lower().replace("-", "_")
                if normalized in _FORBIDDEN_KEYS:
                    raise PiCopilotError(
                        "pi_projection_blocked",
                        (
                            "The host withheld a model-visible field owned by "
                            f"the patient-data boundary: {normalized}"
                        ),
                        status_code=500,
                        details={"field": normalized},
                    )
                visit(child)
        elif isinstance(node, (list, tuple)):
            for child in node:
                visit(child)
        elif isinstance(node, Path):
            raise PiCopilotError(
                "pi_projection_blocked",
                "Filesystem paths are not model-visible Pi tool results.",
                status_code=500,
            )
        elif isinstance(node, str):
            for pattern in _SENSITIVE_TEXT_PATTERNS:
                if pattern.search(node):
                    raise PiCopilotError(
                        "pi_projection_blocked",
                        "The host withheld a sensitive model-visible string value.",
                        status_code=500,
                    )

    visit(value)


def ensure_safe_projection(
    value: Any, *, max_bytes: int = MAX_PROJECTION_BYTES
) -> Any:
    _check_projection_privacy(value)

    def visit(node: Any) -> None:
        if isinstance(node, Mapping):
            for child in node.values():
                visit(child)
        elif isinstance(node, (list, tuple)):
            if len(node) > MAX_LIST_ITEMS:
                raise PiCopilotError(
                    "pi_projection_too_large",
                    "The host projection contains too many list items.",
                    status_code=500,
                )
            for child in node:
                visit(child)
        elif isinstance(node, str) and len(node) > MAX_TEXT_CHARS:
            raise PiCopilotError(
                "pi_projection_too_large",
                "A model-visible string exceeded the projection limit.",
                status_code=500,
                details={"max_chars": MAX_TEXT_CHARS},
            )

    visit(value)
    size = _projection_bytes(value)
    if size > max_bytes:
        raise PiCopilotError(
            "pi_projection_too_large",
            "The host projection exceeded the bounded Pi tool-result contract.",
            status_code=500,
            details={"bytes": size, "max_bytes": max_bytes},
        )
    return value


def _safe_error_code(value: Any) -> Optional[str]:
    text = str(value or "").strip()
    # Legacy cohort filtering raises a localized exception. Project only this
    # known failure, never an arbitrary exception or its local data path.
    if text in {"不支持的数据库: eicu_demo", "不支持的数据库: mimic_demo"}:
        return "extraction_database_filter_unsupported"
    return stable_code(text.split(":", 1)[0])


def gate_detail_projection(detail: Any) -> Dict[str, Any]:
    """Project a blocked gate's cause and bounded plain step title, or nothing.

    ``detail`` is the gate owner's ``{reason_code, cause_code,
    missing_concepts}``: a data foundation's reason and the concept ids it
    could not source, or what stopped a failed-closed run and that stop's own
    cause. Only codes, concept ids and the approved step's plain title cross;
    a gate without a detail adds no keys, so ordinary rows keep their shape.
    """

    if not isinstance(detail, Mapping):
        return {}
    code = stable_code(detail.get("reason_code"))
    if not code:
        return {}
    missing = [
        concept
        for concept in (stable_code(item) for item in (detail.get("missing_concepts") or []))
        if concept
    ][:16]
    projected: Dict[str, Any] = {"gate_detail_code": code, "gate_missing_concepts": missing}
    from easyicu.webserver.stop_next_actions import safe_stop_coordinates

    counts = safe_stop_coordinates(detail)
    if "runner_kind" in counts:
        projected["gate_detail_runner_kind"] = counts["runner_kind"]
    if "mismatch_fields" in counts:
        projected["gate_detail_mismatch_fields"] = counts["mismatch_fields"]
    if "transport_retries" in counts:
        projected["gate_transport_retries"] = counts["transport_retries"]
    if "plan_repair" in counts:
        projected["plan_repair"] = counts["plan_repair"]
    cause = stable_code(detail.get("cause_code"))
    if cause:
        projected["gate_detail_cause_code"] = cause
    step_id = str(detail.get("step_id") or "")
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", step_id):
        projected["gate_detail_step_id"] = step_id
    step_title = detail.get("step_title")
    if (
        isinstance(step_title, str) and step_title.strip()
        and re.fullmatch(r"[^<>\x00-\x1f\x7f]{1,160}", step_title)
    ):
        projected["gate_detail_step_title"] = step_title.strip()
    return projected


def stable_code(value: Any) -> Optional[str]:
    text = str(value or "").strip()
    if not text:
        return None
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,159}", text):
        return text
    return None


__all__ = [
    "StudySetupReceipt",
    "project_transcript",
    "bounded_json_projection",
    "ensure_safe_projection",
    "gate_detail_projection",
    "path_digest",
    "project_archived_job_stop",
    "project_artifacts",
    "project_capabilities",
    "project_job",
    "project_job_for_replay",
    "project_revision_timestamp",
    "project_run_row",
    "project_study_context",
    "project_study_setup_receipt",
    "reject_sensitive_message",
    "stable_code",
]
