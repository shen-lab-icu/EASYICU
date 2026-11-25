"""Native Web bridge to the real Research Agent scientific pipeline.

Pi Copilot and the Web route own conversation and job lifecycle only.  This
module delegates concept selection/materialisation to the data-foundation
owner and Plan -> Execute -> Validate -> Write to ``ResearchAgentPipeline``.
It then creates a bounded, path-free Web projection of the pipeline's own
artifacts; it never computes a scientific result itself.
"""

from __future__ import annotations

from easyicu.runtime.platform_compat import SecureDirectory

import base64
import csv
from dataclasses import replace
import hashlib
import io
import json
import math
import os
import re
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from pydantic import ValidationError

from easyicu.webserver import planning_coordinate_readings
from easyicu.webserver.descriptive_result_projection import bound_descriptive_variables, descriptive_summary_projection
from easyicu.webserver.stratified_result_projection import requested_secondary_step_ids, requested_secondary_tables, stratified_summary
from easyicu.webserver.execution_failure import (
    EXECUTION_FAILURE_CODES,
    PIPELINE_FAILURE_OWNER,
    FailureLocation,
    call_with_failure_location,
    execution_failure_diagnostic,
    pipeline_exception_chain as _pipeline_exception_chain,
    prompt_transport_budget_diagnostic,
    safe_easyicu_exception_class,
    safe_execution_step_id,
    safe_qualified_exception_type,
    safe_traceback_frames,
    track_failure_location,
)

from easyicu.research_agent.orchestration.workflow import plan_repair_receipt
from easyicu.research_agent.authority.plan_review import (
    PlanReviewAuthority, exhausted_plan_review, recommended_plan_review_decision,
)
from easyicu.research_agent.authority.run_input import (
    RunInputCapsuleV2,
    RunInputCapsuleV3,
    RunInputIdentityError,
    load_verified_run_input_capsule,
)
from easyicu.research_agent.contracts.executor_stop import registered_executor_stop
from easyicu.research_agent.contracts.product_files import HostDeliveryKind
from easyicu.research_agent.planning.question_interpretation import (
    QUESTION_SUBSTANCE_FORMS_KEY,
)
from easyicu.research_agent.contracts.patient_grouping_need import (
    PATIENT_GROUPING_AUTHORITY_ERROR_KEY,
    PATIENT_GROUPING_STATUS_KEY,
    steps_needing_patient_groups,
)
from easyicu.research_agent.providers.structured_retry import (
    safe_provider_error_category,
    safe_structured_attempt_metadata,
)
from easyicu.research_agent.providers.clients import safe_provider_http_status_code
from easyicu.research_agent.intake.materialized_metadata import (
    FIRST_ICU_STAY_RESTRICTION_SCHEMA,
)
from easyicu.research_agent.acquisition.patient_grouping import (
    PatientGroupingBinding,
)
from easyicu.research_agent.planning.cohort_contract import (
    CohortSelectionMode,
    cohort_concept_id_scope,
    cohort_definition_has_explicit_selection,
    coerce_cohort_definition,
)
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.contracts.frozen_payload import thaw_payload
from easyicu.research_agent.planning.question_requirements import (
    EXPOSURE_DECISIONS_KEY,
    QUESTION_REQUIREMENTS_FILENAME,
    QUESTION_REQUIREMENTS_REVIEW_FILENAME,
    QUESTION_REQUIREMENTS_REVIEW_SCHEMA_VERSION,
    QUESTION_REQUIREMENTS_SCHEMA_VERSION,
    recorded_exposure_decisions,
)
from easyicu.research_agent.planning.scientific_review import (
    CURRENT_SCIENTIFIC_REVIEW_SCHEMA_VERSION,
    PlanScientificReview,
    plan_revision_blocker_codes,
    render_agent_plan_revision_contract,
)
from easyicu.research_agent.planning.accepted_analysis_inputs import (
    AcceptedAnalysisInputs,
    candidate_analysis_inputs,
)
from easyicu.research_agent.planning.baseline_requirements import (
    AcceptedBaselineRequirements,
    candidate_baseline_requirements,
)
from easyicu.research_agent.orchestration.exposure_group_labels import (
    recorded_exposure_group_labels,
)
from easyicu.research_agent.orchestration.exposure_grouping_phase import (
    EXPOSURE_GROUPINGS_FILENAME,
    PlanningRunGroupings,
    planning_run_groupings,
)
from easyicu.research_agent.schema import TimeWindow
from easyicu.research_agent.research_context.export_selection import SelectionBasis
from easyicu.research_agent.reporting.system_validation_report import (
    SystemValidationReport,
    build_system_validation_receipt,
    build_system_validation_report,
    projection_payload_sha256,
    render_system_validation_html,
)
from easyicu.research_agent.reporting.writer_stop import WRITER_FAILURE_CODES, write_writer_failure_receipt, writer_stop
from easyicu.research_agent.trajectory.scientific_runtime_authority import (
    TrajectoryScientificAuthorityError,
)
from easyicu.research_agent.execution.runners.missingness_measurement_figure_executor import (
    run_measurement_missingness_figure,
)
from easyicu.webserver import (
    agent_runs,
    dataio,
    literature_authority,
    primary_cohort,
    provider_adapter,
    run_artifact_disclosure,
    run_patient_grouping,
    sources,
)
from easyicu.webserver import execution_retry as execution_retry_policy
from easyicu.webserver import study_contexts as study_context_owner
from easyicu.webserver.plan_change_request import PlanChangeRequest, reference_plan_content
from easyicu.research_agent.planning.population_requirements import (
    PlanPopulationRequirements, candidate_population_requirements,
)
from easyicu.webserver.ideas import mining as idea_mining
from easyicu.webserver.literature_projection import (
    load_current_plan_authority,
    load_run_literature_projection,
)
from easyicu.webserver.scientific_readiness_projection import (
    build_scientific_readiness_projection,
)
from easyicu.webserver.figure_presentation import verified_presentation_gallery
from easyicu.webserver.prediction_performance_projection import (
    prediction_performance_projection,
    prediction_result_step_ids,
)
from easyicu.webserver.research_evidence_preview import is_identifier_column
from easyicu.webserver.research_pipeline_run_errors import ResearchPipelineRunError, revision_scope_diagnostic
from easyicu.webserver.stop_next_actions import (
    project_stop_next_actions, safe_stop_coordinates, source_stop_coordinates,
    provider_timeout_coordinates,
)
from easyicu.webserver.research_input_progress import (
    project_research_input_state,
    research_input_state,
)
from easyicu.webserver.run_record import RunDirectory, RunRecordReadError
from easyicu.webserver.run_step_trace import (
    TRACE_ACTION_KEYS,
    trace_action,
    trace_timings_projection as _trace_timings_projection,
)
from easyicu.webserver.research_launch_resume import (
    _DevelopmentResumeAcquisition,
    _slug,
)
from easyicu.webserver.research_launch_runtime import (
    _submission_profile_ref, recorded_submission_profile_ref, reviewed_article_deliverable_defaults,
)
from easyicu.webserver.study_intent import explicit_outcome_concepts
from easyicu.webserver.research_launch_scientific import (
    _analysis_requires_longitudinal_trajectory,
    _cohort_window,
    _configured_covariate_selection,
    _configured_covariates,
    _configured_sensitivity_specs,
    _data_foundation_profile,
    _first_icu_stay_for_cohort,
    _first_icu_stay_per_hospitalization_for_cohort,
    _metadata_only_planning_coordinates,
    _normalized_metadata_planning_operationalized_columns,
    _primary_exposure,
    _primary_exposure_aggregation,
    _runtime_projection_sensitivity_specs,
    _target_outcome,
    _validate_trajectory_design,
    bound_export_event_time_semantics,
    bound_export_selection_basis,
    bound_export_selection_report,
    resolve_study_analysis_design,
    study_design_family,
    validate_analysis_design_for_execution,
)
from easyicu.webserver.research_pipeline_run_preparation import (
    PreparedScientificLaunch,
    ResearchPipelineLaunchRequest,
    prepare_research_pipeline_run,
)
from easyicu.webserver.pi_copilot.contracts import (
    EXECUTION_RETRY_REPLAYABLE_GATE_REASONS,
)
from easyicu.webserver.pi_copilot.extraction_handoff import compile_study_cohort
from easyicu.webserver.pi_copilot.exposure_group_notes import project_exposure_groups
from easyicu.webserver.pi_copilot.source_recommendation import source_reader_label
from easyicu.webserver.agent_review_recovery import (
    PendingReviewEntry as _PendingRun,
    PendingReviewRegistry,
    PendingReviewResumeFailure,
    PendingReviewResumeInProgress,
    WebReviewRecoveryError,
    WebReviewRecoverySeed,
    WebReviewWorkRootCapacityError,
    get_record as get_review_recovery_record,
    load_recovery_seed,
    pending_from_record,
    put_record as put_review_recovery_record,
    put_recovery_seed,
    recover_pending_review,
    register_pipeline_work_root,
    remove_record as remove_review_recovery_record,
    remove_recovery_seed,
    resume_pending_review,
    unregister_pipeline_work_root_if_unused,
)
from easyicu.webserver.research_job_recovery import RecordedProviderStop, recover_review, recoverable_execution_stop

_MAX_JSON_BYTES = 2 * 1024 * 1024
# Planner canaries use the same non-streaming OpenAI-compatible transport as
# the loopback provider adapter.  That transport has no separate hard-timeout
# argument, so a 240-second read timeout cancelled otherwise healthy loopback
# requests before the existing 480-second development ceiling could apply.
_DEVELOPMENT_PROVIDER_REQUEST_TIMEOUT_SECONDS = 480.0
_DEVELOPMENT_PROVIDER_REQUEST_HARD_TIMEOUT_SECONDS = 480.0
_MAX_MANUSCRIPT_PREVIEW = 24_000
_MAX_FIGURE_EMBED_BYTES = 420_000
_MAX_FIGURE_EMBED_TOTAL = 1_400_000
_MAX_TABLE_ROWS = 30
_MAX_TABLE_COLUMNS = 12
# ``UserPreferences.data_constraints`` is transported as one JSON string that is
# read downstream both as prompt text and by token-scanning scientific gates
# (the repeated-stay dependence gate in ``planning.scientific_review`` is the
# load-bearing example).  Cutting the serialized text at a character offset
# silently deletes whole trailing keys -- ``sort_keys`` sorts ``confirmations``
# and ``materialization_window`` last -- and leaves an unparseable value behind.
# Transport the complete structure: even visible list elision changes a stated
# population. Allow ordinary native-export receipts and host-applied rules to
# fit, and refuse any payload that still exceeds this bound.
_MAX_DATA_CONSTRAINTS_CHARS = 4_096


def _provider_request_timeouts_for_budget(
    budget_mode: str,
) -> tuple[Optional[float], Optional[float]]:
    if budget_mode == "full_reviewed":
        return None, None
    return (
        _DEVELOPMENT_PROVIDER_REQUEST_TIMEOUT_SECONDS,
        _DEVELOPMENT_PROVIDER_REQUEST_HARD_TIMEOUT_SECONDS,
    )
_MANUSCRIPT_DOCUMENT_SPECS = {
    "manuscript_scaffold.pdf": ("application/pdf", 16 * 1024 * 1024),
    "manuscript_scaffold.tex": ("text/x-tex; charset=utf-8", 2 * 1024 * 1024),
    "manuscript_scaffold.bib": (
        "application/x-bibtex; charset=utf-8",
        2 * 1024 * 1024,
    ),
    "manuscript_audit_appendix.md": (
        "text/markdown; charset=utf-8",
        2 * 1024 * 1024,
    ),
}
_SYSTEM_VALIDATION_DOCUMENT_SPECS = {
    "system_validation_report.html": ("text/html; charset=utf-8", 8 * 1024 * 1024),
    "system_validation_report.pdf": ("application/pdf", 16 * 1024 * 1024),
}
_RUN_DOCUMENT_SPECS = {
    **_MANUSCRIPT_DOCUMENT_SPECS,
    **_SYSTEM_VALIDATION_DOCUMENT_SPECS,
}
_MATERIALIZED_FEATURE_SUFFIXES = tuple(
    sorted(
        (
            "_first_time",
            "_last_time",
            "_measured",
            "_first",
            "_mean",
            "_max",
            "_min",
            "_n",
        ),
        key=len,
        reverse=True,
    )
)

_RECORDED_EXCEPTION_NAME_RE = re.compile(r"[A-Z][A-Za-z0-9_]{0,79}")


def _recorded_exception_type(item: BaseException, *, verify_definition: bool = False) -> Optional[str]:
    """Classify EasyICU exception names and verify their origin for receipts."""
    cls = type(item)
    name = cls.__name__
    if not str(cls.__module__).startswith("easyicu.") or not _RECORDED_EXCEPTION_NAME_RE.fullmatch(name):
        return None
    return safe_easyicu_exception_class(item) if verify_definition else name


@dataclass(frozen=True)
class _WebHumanReviewGate:
    """Server-owned reviewer identity for the local durable review route."""

    def reviewer_identity_resolver(self) -> str:
        return server_reviewer_identity()


def server_reviewer_identity() -> str:
    """Return the host-authenticated identity used by the local Web service."""

    from easyicu.webserver.hosted import is_hosted

    if is_hosted():
        configured = os.environ.get("EASYICU_USER_DISPLAY_NAME", "").strip()
        if configured:
            return configured
    return "easyicu_local_web_operator"


_PENDING_REVIEWS = PendingReviewRegistry(max_entries=16)


def _acquisition_recovery_projection(acquisition: Any) -> Dict[str, Any]:
    selection = getattr(acquisition, "selection", None)
    coverage = getattr(acquisition, "coverage", None)
    return {
        "selected_concepts": list(getattr(selection, "selected_concepts", ()) or ())[
            :64
        ],
        "materialized_concepts": list(
            getattr(acquisition, "materialized_concepts", ()) or ()
        )[:128],
        "coverage_sufficient": bool(getattr(coverage, "sufficient", False)),
    }


def _clean_text(value: Any, limit: int = 1_200) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def _read_json(path: Path, default: Any) -> Any:
    try:
        if path.stat().st_size > _MAX_JSON_BYTES:
            return default
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, UnicodeDecodeError, json.JSONDecodeError):
        return default


def _launch_compiled_source(wrapper_dir: Path) -> str:
    """The compiled candidate this run's launch recorded (B10, S1488).

    A human-review resume continues the same run, so it keeps what the launch
    decided rather than deciding again after the job's own writes.
    """

    context = _read_json(Path(wrapper_dir) / "run_context.json", {})
    value = context.get("compiled_configuration_source_run_id") if isinstance(context, Mapping) else None
    return value if isinstance(value, str) else ""


def _read_json_with_digest(path: Path) -> Dict[str, Any]:
    payload = _read_json(path, {})
    if not isinstance(payload, Mapping):
        return {}
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return dict(payload)
    return {**dict(payload), "_source_sha256": digest}


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    from easyicu.webserver.hosted import require_instance_path

    require_instance_path(path)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _pending_plan_authority(pending: Optional[Any]) -> Dict[str, Any]:
    """Return the one exact typed plan bound into every paused request."""

    if pending is None:
        return {}
    observed: Optional[PlanReviewAuthority] = None
    for request in pending.requests:
        payload = request.payload if isinstance(request.payload, Mapping) else {}
        raw = payload.get("plan_review_authority")
        if not isinstance(raw, Mapping):
            continue
        try:
            authority = PlanReviewAuthority.model_validate(raw)
        except ValueError:
            return {}
        if observed is not None and authority != observed:
            return {}
        observed = authority
    return observed.model_dump(mode="json")["plan_payload"] if observed is not None else {}


def _plan_has_complete_reviewable_recommendation(plan: Mapping[str, Any]) -> bool:
    """Fail closed only for typed design selections that predate the proposal."""

    selection = plan.get("design_selection")
    if not isinstance(selection, Mapping):
        return True
    candidates = selection.get("candidates")
    if not isinstance(candidates, list):
        return False
    selected = next(
        (
            candidate
            for candidate in candidates
            if isinstance(candidate, Mapping)
            and str(candidate.get("disposition") or "") == "selected"
        ),
        None,
    )
    if selected is None:
        return False
    recommendation = selected.get("reviewable_plan")
    return bool(
        isinstance(recommendation, list)
        and len(recommendation) == 6
        and all(len(_clean_text(value)) >= 8 for value in recommendation)
    )


def _pending_bound_evidence_sha256(
    pending: Optional[Any], evidence_id: str
) -> Optional[str]:
    if pending is None:
        return None
    expected: Optional[str] = None
    for request in pending.requests:
        payload = request.payload if isinstance(request.payload, Mapping) else {}
        raw = payload.get("plan_review_authority")
        if not isinstance(raw, Mapping):
            continue
        try:
            authority = PlanReviewAuthority.model_validate(raw)
        except ValueError:
            return None
        observed = authority.evidence_sha256.get(evidence_id)
        if not observed or (expected is not None and expected != observed):
            return None
        expected = observed
    return expected


def _question_record(
    run_dir: Optional[Path], filename: str, schema_version: str
) -> Dict[str, Any]:
    if run_dir is None:
        return {}
    try:
        raw = (run_dir / filename).read_bytes()
        if len(raw) > _MAX_JSON_BYTES:
            return {}
        record = json.loads(raw)
    except (FileNotFoundError, OSError, ValueError):
        return {}
    if not isinstance(record, dict) or record.get("schema_version") != schema_version:
        return {}
    return record


def _load_question_requirements(
    run_dir: Optional[Path], plan: Mapping[str, Any]
) -> Dict[str, Dict[str, Any]]:
    """Project the records of what the question asks of the plan.

    Both are run facts, not evidence (``planning.question_requirements``),
    shown beside the review with every claim the host could not verify
    marked: the planning record, judged on the compiled plan, and the
    judgment of the plan a review request offers, which binds that plan's
    digest.  The latter says whether it judged the plan under review: only
    then does it describe the plan a reviewer approves.  ``plan`` is the
    review authority's plan payload, so its canonical digest is the one the
    authority binds; it is not validated again here, where the cohort
    concepts a host sealed for that plan are not registered.
    """

    planning = _question_record(
        run_dir, QUESTION_REQUIREMENTS_FILENAME, QUESTION_REQUIREMENTS_SCHEMA_VERSION
    )
    review = _question_record(
        run_dir,
        QUESTION_REQUIREMENTS_REVIEW_FILENAME,
        QUESTION_REQUIREMENTS_REVIEW_SCHEMA_VERSION,
    )
    if review:
        try:
            digest = canonical_sha256(dict(plan)) if plan else None
        except (TypeError, ValueError):
            digest = None
        review = {
            **review,
            "judged_on_plan_under_review": bool(
                digest and review.get("plan_sha256") == digest
            ),
        }
    return {
        name: record
        for name, record in (
            (QUESTION_REQUIREMENTS_FILENAME, planning),
            (QUESTION_REQUIREMENTS_REVIEW_FILENAME, review),
        )
        if record
    }


def _pending_question_requirements(run_dir: Path, pending: Any) -> Dict[str, Any]:
    """The question-requirement records shown beside a paused plan's review.

    Neither binds the review here.  ``question_requirements_recorded`` names the
    record files the run wrote, so the card reports one that cannot be read
    instead of dropping it.
    """

    return {
        "question_requirements": _load_question_requirements(
            run_dir, _pending_plan_authority(pending)
        ),
        "question_requirements_recorded": [
            name
            for name in (
                QUESTION_REQUIREMENTS_FILENAME,
                QUESTION_REQUIREMENTS_REVIEW_FILENAME,
            )
            if (run_dir / name).is_file()
        ],
    }


def _load_pending_scientific_review(
    run_dir: Optional[Path], pending: Optional[Any]
) -> Dict[str, Any]:
    """Project only the review file included in the paused plan authority."""

    if run_dir is None or pending is None:
        return {}
    expected_sha = _pending_bound_evidence_sha256(pending, "scientific_plan_review")
    if expected_sha is None:
        return {}
    path = run_dir / "scientific_plan_review.json"
    try:
        raw = path.read_bytes()
        if (
            len(raw) > _MAX_JSON_BYTES
            or hashlib.sha256(raw).hexdigest() != expected_sha
        ):
            return {}
        review = PlanScientificReview.model_validate_json(raw)
        if review.schema_version != CURRENT_SCIENTIFIC_REVIEW_SCHEMA_VERSION:
            return {}
    except (FileNotFoundError, OSError, ValueError):
        return {}
    # Reviews from the current schema may predate the explicit CI-coverage
    # check. Keep them readable, but do not let their old approval flag skip
    # the researcher's exact question or a digest-bound amendment.
    try:
        from easyicu.research_agent.canonical_json import canonical_sha256
        from easyicu.research_agent.planning.question_interpretation import (
            amendment_user_messages, primary_distribution_gaps, requested_uncertainty,
            verified_independent_patient_rows,
        )

        plan = _pending_plan_authority(pending)
        if not plan:
            return {}
        contract = ""
        root = Path(run_dir)
        if root.parent.name == "pipeline":
            wrapper = root.parent.parent
            from easyicu.research_agent.orchestration.config import PipelineConfig
            from easyicu.research_agent.orchestration.human_review_checkpoint import (
                HumanReviewCheckpointError, load_checkpoint,
            )

            try:
                checkpoint = load_checkpoint(root / "human_review_checkpoint.json", require_pending=False)
            except HumanReviewCheckpointError:
                return {}
            if checkpoint.run_id != pending.run_id:
                return {}
            authority = load_recovery_seed(wrapper)
            if authority is None:
                # The global durable record contains the same digest-bound
                # configuration; the local seed can disappear independently.
                authority = get_review_recovery_record(str(pending.run_id))
            if authority is not None:
                if (Path(authority.wrapper_dir).resolve() != wrapper.resolve()
                        or authority.pipeline_config_sha256 != checkpoint.pipeline_config_sha256
                        or getattr(authority, "run_id", pending.run_id) != pending.run_id):
                    return {}
                config = PipelineConfig.from_recovery_payload(
                    authority.pipeline_config, expected_digest=authority.pipeline_config_sha256,
                )
            else:
                # A live same-process pause can prove its original config even
                # when both local and global recovery copies are unavailable.
                live = _PENDING_REVIEWS.get(str(pending.run_id))
                if (live is None or live.pending != pending
                        or Path(live.wrapper_dir).resolve() != wrapper.resolve()):
                    return {}
                config = getattr(live.pipeline, "_config", None)
                if not isinstance(config, PipelineConfig) or config.canonical_digest() != checkpoint.pipeline_config_sha256:
                    return {}
            if Path(config.workdir).resolve() != root.parent.resolve():
                return {}
            contract = config.bound_plan_revision_contract or ""
        from easyicu.research_agent.research_context.typed import parse_research_context_json
        expected_context = _pending_bound_evidence_sha256(pending, "research_context")
        context_raw = (run_dir / "research_context.json").read_bytes()
        if (not expected_context or len(context_raw) > _MAX_JSON_BYTES
                or hashlib.sha256(context_raw).hexdigest() != expected_context):
            return {}
        context = parse_research_context_json(context_raw.decode("utf-8"))
        if canonical_sha256(context.model_dump(mode="json")) != review.context_sha256:
            return {}
        from easyicu.research_agent.research_context.concept_population import context_data_constraints
        cohort = context_data_constraints(context).get("cohort")
        if isinstance(cohort, Mapping) and primary_cohort.normalize_execution_cohort(cohort)["icd_enabled"]:
            has_blocker = any(f.code == "HOST_ICD_SOURCE_UNVERIFIED" and f.severity == "blocker"
                              for f in review.findings)
            if review.approval_allowed is not False or not has_blocker:
                return {}
        requirement = requested_uncertainty(
            context.research_question, *amendment_user_messages(contract),
        )
        if requirement.unresolved and (
            review.approval_allowed is not False
            or not any(f.code == "QUESTION_UNCERTAINTY_UNRESOLVED" and f.severity == "blocker"
                       for f in review.findings)
        ):
            return {}
        needs_independence = "wilson" in requirement.interval_methods and any(
            isinstance(step, Mapping)
            and isinstance(step.get("exposure_outcome_distribution_spec"), Mapping)
            and step["exposure_outcome_distribution_spec"].get("interval_method") == "wilson"
            and step["exposure_outcome_distribution_spec"].get("dependence") is None
            for step in plan.get("steps", ())
        )
        independence_verified = False
        if needs_independence:
            independence_verified = verified_independent_patient_rows(context)
        coverage = primary_distribution_gaps(plan, requirement,
                                             independent_patient_rows_verified=independence_verified)
        if coverage is not None:
            if canonical_sha256(plan) != review.plan_sha256:
                return {}
            steps, missing = coverage
            if not steps or missing:
                # A current, evidence-bound review that already blocks this
                # exact defect is safe to display, but never to approve. Do
                # not mislabel it as an obsolete policy and start fresh plans.
                facts = review.facts.get("requested_descriptive_uncertainty")
                reported = isinstance(facts, Mapping) and (
                    tuple(facts.get("distribution_step_ids", ())) == steps
                    and tuple(facts.get("unmet_distribution_step_ids", ())) == missing
                    and (not requirement.interval_methods
                         or tuple(facts.get("requested_interval_methods", ())) == requirement.interval_methods)
                    and (not needs_independence
                         or facts.get("independent_patient_rows_verified") is independence_verified)
                )
                blocker = any(
                    finding.code == "QUESTION_DESCRIPTIVE_UNCERTAINTY_NOT_MET"
                    and finding.severity == "blocker"
                    for finding in review.findings
                )
                if review.approval_allowed is not False or not blocker or not reported:
                    return {}
    except (OSError, TypeError, ValueError, WebReviewRecoveryError):
        return {}
    return review.model_dump(mode="json")


def _pending_plan_approval_allowed(
    *,
    run_dir: Optional[Path],
    pending: Optional[Any],
    plan_recommendation_complete: bool,
    population_acceptance: Mapping[str, Any] | None = None,
) -> bool:
    """Fail closed unless the exact bound review satisfies current policy."""

    # No pending entry is no approval authority. Owning the guard here keeps
    # every call site from having to remember it before reading
    # ``pending.requests``.
    if pending is None or not plan_recommendation_complete:
        return False
    review = _load_pending_scientific_review(run_dir, pending)
    if not _scientific_review_allows_covered_plan(review, pending.requests):
        return False
    from easyicu.research_agent.planning.population_review import request_allows_approval
    from easyicu.webserver.pi_copilot.population_acceptance import accepted_ids_for_request

    return all(request_allows_approval(request, accepted_ids_for_request(population_acceptance, request))
               for request in pending.requests)


def _scientific_review_allows_covered_plan(review: Mapping[str, Any], requests: Sequence[Any]) -> bool:
    if review.get("approval_allowed") is True:
        return True
    if not review or (card := exhausted_plan_review(requests)) is None:
        return False
    from easyicu.research_agent.orchestration.workflow import scientific_omissions

    parsed = PlanScientificReview.model_validate(review)
    if parsed.plan_sha256 != requests[0].payload["plan_review_authority"]["plan_sha256"]:
        return False
    omissions = scientific_omissions(parsed)
    return bool(omissions) and all(item in card.open_items for item in omissions)


def _exhausted_plan_review_projection(pending: Any) -> Dict[str, Any]:
    card = exhausted_plan_review(pending.requests) if pending is not None else None
    if card is None:
        return {}
    payload = card.model_dump(mode="json")
    for item in payload["open_items"]:
        for key in ("clause", "reason"):
            item[key] = run_artifact_disclosure.browser_review_summary(item[key])
    return {"exhausted_plan_review": payload}



def _pending_icd_source_required(run_dir: Optional[Path], pending: Optional[Any]) -> bool:
    """Read the bound context only; this is host policy, not an old review edit."""
    if run_dir is None or pending is None:
        return False
    try:
        from easyicu.research_agent.research_context.concept_population import context_data_constraints
        from easyicu.research_agent.research_context.typed import parse_research_context_json

        expected = _pending_bound_evidence_sha256(pending, "research_context")
        raw = (run_dir / "research_context.json").read_bytes()
        if not expected or len(raw) > _MAX_JSON_BYTES or hashlib.sha256(raw).hexdigest() != expected:
            return False
        context = parse_research_context_json(raw.decode("utf-8"))
        cohort = context_data_constraints(context).get("cohort")
        return bool(isinstance(cohort, Mapping) and primary_cohort.normalize_execution_cohort(cohort)["icd_enabled"])
    except (OSError, TypeError, ValueError):
        return False


def _pending_review_reason_code(
    *,
    request: Any,
    plan_recommendation_complete: bool,
    scientific_plan_review: Mapping[str, Any],
    population_acceptance: Mapping[str, Any] | None = None,
    host_icd_source_required: bool = False,
) -> str:
    """Project one precise current-policy reason for the paused plan."""

    from easyicu.research_agent.planning.approval_stops import DELIVERY_APPROVAL_STOPS

    payload = request.payload if isinstance(request.payload, Mapping) else {}
    explicit_reason = _clean_text(payload.get("reason"), 160)
    if explicit_reason in DELIVERY_APPROVAL_STOPS:
        return explicit_reason
    # A current host policy must remain visible even when the older review
    # cannot be displayed and the plan also has other independent problems.
    if host_icd_source_required and not scientific_plan_review:
        return "plan_icd_source_unverified"
    if explicit_reason == "agent_plan_revision_nonconvergent":
        return explicit_reason
    if not plan_recommendation_complete:
        return "plan_scientific_changes_required"
    if (
        not scientific_plan_review
        or scientific_plan_review.get("schema_version") != CURRENT_SCIENTIFIC_REVIEW_SCHEMA_VERSION
    ):
        return "scientific_plan_review_policy_stale"
    if not _scientific_review_allows_covered_plan(scientific_plan_review, (request,)):
        return "plan_scientific_changes_required"
    from easyicu.research_agent.planning.population_review import NOT_APPLIED_STOP, request_allows_approval
    from easyicu.webserver.pi_copilot.population_acceptance import accepted_ids_for_request

    if explicit_reason == NOT_APPLIED_STOP and request_allows_approval(
        request, accepted_ids_for_request(population_acceptance, request),
    ):
        return "operator_plan_approval_required"
    return _clean_text(payload.get("reason"), 160)


def _pipeline_failure_code(
    exc: BaseException,
    *,
    budget_mode: str = "full_reviewed",
) -> str:
    from easyicu.research_agent.authority.provider_hard_stop import ProviderHardStopExceeded
    from easyicu.webserver.metadata_provider_concurrency import MetadataProviderCapacityExhausted
    from easyicu.webserver.metadata_provider_client import MetadataProviderCoordinationUnavailable

    chain = _pipeline_exception_chain(exc)
    if any(isinstance(item, ProviderHardStopExceeded) for item in chain):
        return "research_pipeline_provider_budget_exhausted"
    if any(isinstance(item, MetadataProviderCapacityExhausted) for item in chain):
        return "research_pipeline_metadata_provider_capacity_unavailable"
    if any(isinstance(item, MetadataProviderCoordinationUnavailable) for item in chain):
        return "research_pipeline_metadata_shared_scope_unavailable"
    typed_failure = _safe_pipeline_typed_failure(exc)
    if typed_failure.get("owner") == "easyicu.providers.prompt_transport_budget_v1":
        if typed_failure["reason_code"] == "planning_repair_prompt_over_budget":
            return "research_pipeline_progressive_compile_failed"
        return typed_failure["reason_code"]
    if typed_failure.get("owner") == "easyicu.databases.research_capabilities_v1":
        return typed_failure["reason_code"]
    if typed_failure.get("owner") == "easyicu.execution.host_plan_v1":
        return "research_pipeline_plan_step_needs_sandbox"
    if typed_failure.get("owner") == "easyicu.planning.cohort_authority_v1":
        return typed_failure["reason_code"]
    if any("timeout" in type(item).__name__.casefold() for item in chain):
        return "research_pipeline_provider_timeout"
    if any(type(item).__name__ == "StructuredResponseFailure" for item in chain):
        return "research_pipeline_plan_contract_exhausted"
    if typed_failure.get("owner") == ("easyicu.providers.planner_efficiency_budget_v1"):
        return "research_pipeline_planner_efficiency_budget_exhausted"
    if typed_failure.get(
        "owner"
    ) == "easyicu.providers.codex_app_server_v1" and typed_failure.get(
        "reason_code"
    ) in {
        "codex_auth_app_server_timeout",
        "codex_auth_notification_hard_timeout",
        "codex_auth_notification_timeout",
    }:
        return "research_pipeline_provider_timeout"
    from easyicu.research_agent.providers.codex_app_server import codex_diagnostic_is_transient

    if typed_failure.get(
        "owner"
    ) == "easyicu.providers.codex_app_server_v1" and codex_diagnostic_is_transient(typed_failure):
        # Retries were exhausted on a model-service or network fault: the
        # clinician can retry, there is nothing to send to support.
        return "research_pipeline_planner_provider_unavailable"
    if typed_failure.get("owner") in {
        "easyicu.planning.progressive_compiler_v1",
        _TARGET_TRIAL_CONFIRMATION_OWNER,
    }:
        if typed_failure.get("reason_code") == "development_resume_source_phase_not_replayed":
            return "research_pipeline_development_resume_phase_not_replayed"
        return "research_pipeline_progressive_compile_failed"
    if typed_failure.get("owner") == "easyicu.schema_validation_v1":
        return "research_pipeline_schema_validation_failed"
    if typed_failure.get("owner") == "easyicu.planning.dependence_authority_v1":
        return "research_pipeline_analysis_design_conflict"
    if any(isinstance(item, TrajectoryScientificAuthorityError) for item in chain):
        # The signed trajectory design refused the plan. Its class carries no
        # reason code; the recorded type and code frames say which check.
        return "research_pipeline_trajectory_authority_refused"
    if typed_failure.get("owner") == "easyicu.current_case_scientific_authority_v1":
        # The signed analysis design (a landmark association, a model grid)
        # refused the plan, as the trajectory design does above.
        return "research_pipeline_scientific_authority_refused"
    if typed_failure.get("owner") == _EXECUTION_RUNTIME_DIAGNOSTIC_OWNER:
        if typed_failure.get("reason_code") in _RUNNER_IMAGE_MISMATCH_REASONS:
            return "research_pipeline_runner_image_mismatch"
        # The same code the launch preflight uses, so a runtime that went down
        # mid-run is attributed to the host environment rather than reported as
        # a generic execution failure of the science.
        return "research_pipeline_execution_runtime_unavailable"
    if budget_mode != "full_reviewed" and _pipeline_failure_category(exc) in {
        "provider_http",
        "rate_limit",
    }:
        return "research_pipeline_planner_provider_unavailable"
    return "research_pipeline_execution_failed"


#: The owner whose stop says the run's data no longer compiles to the
#: target trial the researcher approved (``planning.target_trial_configuration``).
_TARGET_TRIAL_CONFIRMATION_OWNER = "easyicu.planning.target_trial_confirmation_v1"

#: What stopped planning, and what the researcher changes, for a typed stop
#: whose remedy is the researcher's.  Any other stop is described by what is
#: true of it.
_PLANNING_STOP_SENTENCES = {
    "planning_repair_prompt_over_budget": (
        "The planning repair exceeded the request size limit, so planning stopped. "
        "Revise the research question and generate a fresh plan."
    ),
    "progressive_analysis_module_unavailable": (
        "The candidate plan used an analysis step that EasyICU cannot run for this kind of study, "
        "so planning stopped and no analysis was run. Generate the plan again."
    ),
    "progressive_exposure_window_required": (
        "The exposure is a measurement with no time window, so EasyICU cannot tell "
        "whether it was already known at ICU admission or measured later. Planning "
        "stopped and no analysis was run. State the window in the question, for "
        "example the first 24 hours after admission, then generate the plan again."
    ),
    "progressive_family_spec_stated_adjustment_unavailable": (
        "The question asks to adjust for a variable that the extracted data does not provide, "
        "so planning stopped and no analysis was run. Choose data that includes it, or remove "
        "it from the adjustment variables, then generate the plan again."
    ),
    "progressive_family_spec_exact_roster_mismatch": (
        "The plan's adjustment variables differ from the ones named in the question, "
        "so planning stopped and no analysis was run. Generate the plan again."
    ),
    "progressive_family_spec_covariate_timing_unproven": (
        "An adjustment variable is not known by the landmark time, so it cannot be used to "
        "adjust this analysis. Planning stopped and no analysis was run. Give that variable "
        "a time window that ends before the landmark, or remove it, then generate the plan again."
    ),
    "tte_trial_not_confirmed": (
        "This study has no confirmed target trial, so planning stopped before "
        "any model was called and no analysis was run. Set up the target trial "
        "in the conversation and approve it on its confirmation card, then "
        "generate the plan."
    ),
    "target_trial_compile_drifted": (
        "EasyICU derived the approved target trial again from this run's data, "
        "and the result differs from the version approved on its confirmation "
        "card; the data may have been prepared again, or the study setup or "
        "EasyICU's rules may have changed since. EasyICU runs only the trial "
        "that was approved, so planning stopped before any model was called "
        "and no analysis was run. Review the target trial on its confirmation "
        "card and approve it again, then generate the plan."
    ),
    "progressive_family_result_contract_unwritable": (
        "This prepared input and design cannot produce the primary result this "
        "survival question needs, so planning stopped before its analysis steps "
        "were drafted. No analysis was run. Use data with event and censoring "
        "times and review a supported survival design."
    ),
    "progressive_family_spec_cohort_eligibility_after_time_zero": (
        "This study decides who is in its cohort after the analysis time zero: "
        "its concept window or minimum ICU stay ends later. Planning stopped "
        "before the Planner was called, and no analysis was run. Change the "
        "study so its cohort is decided by time zero (end the concept window or "
        "minimum ICU stay there), or move time zero later; then prepare the "
        "export again and generate a fresh plan."
    ),
    "progressive_family_spec_prediction_risk_set_unavailable": (
        "A prediction model is made for the stays still in the ICU when it "
        "predicts, which needs each stay's ICU length of stay, and EasyICU "
        "prepares it for a study declared as a prediction model. Planning "
        "stopped before the Planner was called, and no analysis was run. "
        "Declare the study's analysis as a prediction model, then generate a "
        "fresh plan."
    ),
    "progressive_capability_gap": (
        "Planning found that the question needs something no executable "
        "EasyICU method can yet provide, so it stopped before the analysis "
        "steps were drafted. No analysis was run."
    ),
    "progressive_capability_gap_confirmation_required": (
        "Planning reported an unverified capability gap for a requirement in your question, "
        "so it paused for confirmation before drafting analysis steps. "
        "No analysis was run. Confirm the gap to continue without that analysis, "
        "revise the research question, or regenerate the plan."
    ),
    "progressive_continuous_outcome_invalid": (
        "The grouped summary could not be tied to a categorical grouping and a "
        "numeric measure EasyICU can verify, so planning stopped and no analysis "
        "was run. State in the question which groups to compare and which "
        "measure to summarize, then generate the plan again."
    ),
    "progressive_question_substance_form_substituted": (
        "The question names a substance in one form -- given, or measured as a "
        "level -- and the plan's primary exposure reads it in the other, so the "
        "plan would answer another question. Planning stopped, and no analysis "
        "was run. Generate the plan again; to study the other form, say so in "
        "the question."
    ),
    "progressive_family_spec_icu_stay_unit_unread": (
        "The prepared data records the ICU length of stay in a unit EasyICU "
        "reads as neither days nor hours. Planning stopped before the Planner "
        "was called, and no analysis was run. Prepare the export again with the "
        "unit recorded."
    ),
    # A study's exposure groupings (orchestration.exposure_grouping_phase).
    "exposure_group_requires_extraction": (
        "The study groups its exposure by a value the prepared data do not "
        "hold, so planning stopped before the plan's outline and no analysis "
        "was run. Prepare data that hold the value, or change the grouping in "
        "the question; then generate the plan again."
    ),
    "exposure_group_not_applied": (
        "A grouping the study states cannot be formed as stated on this data; "
        "the details name the grouping and why. Planning stopped before the "
        "plan's outline, and no analysis was run. If the details show the "
        "plan misread the question, generate a fresh plan; if the question "
        "states a grouping this data cannot hold, change it in the question."
    ),
    "exposure_grouping_unanswered": (
        "This is a planning error, not a problem with the question: the "
        "model did not state the study's exposure grouping in a form "
        "EasyICU can read within the allowed retries, so planning stopped and "
        "no analysis was run. Generate the plan again; if it stops again, "
        "keep the run record for diagnosis."
    ),
    "exposure_group_variable_unbound": (
        "EasyICU formed the study's exposure groups, but the research context "
        "built on them holds no grouping variable. This is a fault in EasyICU, "
        "not in the study. Planning stopped, and no analysis was run. Generate "
        "the plan again; if it stops again, report it with the run record."
    ),
    "exposure_group_candidate_drift": (
        "EasyICU formed the approved plan's exposure groups again on this run's "
        "data, and they read other values than at approval: the data may have "
        "been prepared again, or EasyICU's rules may have changed. EasyICU runs "
        "only the grouping that was approved, so planning stopped and no "
        "analysis was run. Generate the plan again, then review and approve it."
    ),
    "exposure_group_level_empty": (
        "A group the study states holds no ICU stay on this data, so the plan "
        "would compare a group that does not exist; EasyICU never drops or "
        "merges a group to compare the others. Planning stopped, and no "
        "analysis was run. Change the grouping thresholds in the question, then "
        "generate the plan again."
    ),
    "progressive_family_spec_exposure_group_contrast_unavailable": (
        "The analysis template cannot compare the groups the study states: its "
        "reference or contrast is not among the levels the template offers. "
        "Planning stopped, and no analysis was run. Change the reference or "
        "contrast in the question, or ask for an analysis that can compare "
        "these groups; then generate the plan again."
    ),
    "progressive_exposure_group_contrast_mismatch": (
        "The proposed plan changed the reference or comparison group the study stated, "
        "or used conflicting contrasts across its steps. Planning stopped and no analysis "
        "was run. Generate the plan again."
    ),
}


def _progressive_compile_failure_message(exc: BaseException) -> str:
    """Say what stopped planning; the typed reason decides which sentence is true."""

    typed = _safe_pipeline_typed_failure(exc)
    if (typed.get("reason_code") == "progressive_family_spec_stated_adjustment_unavailable"
            and typed.get("stated_variable")):
        variable = typed["stated_variable"]
        cause = typed.get("cause_code")
        why = (
            f"EasyICU could not identify the stated adjustment “{variable}”. "
            "Give its exact name, or remove it from the question."
            if cause == "stated_adjustment_name_unresolved" else
            f"The adjustment “{variable}” matches several columns. State which value and "
            "time window to use, or remove it from the question."
            if cause == "stated_adjustment_column_ambiguous" else
            f"This data has no usable column for the adjustment “{variable}”. "
            "Use data that includes it, or remove it from the question."
        )
        return f"{why} Planning stopped and no analysis was run. Generate the plan again after that change."
    if (typed.get("reason_code") == "progressive_family_spec_exact_roster_mismatch"
            and typed.get("cause_code") == "stated_adjustment_outside_exact_roster"
            and typed.get("stated_variable")):
        # The study's fixed roster, not a plan, leaves the stated variable out.
        return (
            f"The study's fixed adjustment variables leave out “{typed['stated_variable']}”, which "
            "the question asks to adjust for. Add it to the adjustment variables, or remove it from "
            "the question. Planning stopped and no analysis was run. Generate the plan again after "
            "that change."
        )
    if (typed.get("reason_code") == "progressive_family_result_contract_unwritable"
            and typed.get("cause_code") == "required_concepts_unavailable"
            and typed.get("concepts")):
        return (
            "The prepared data lack the event or censoring time this survival question needs: "
            + ", ".join(typed["concepts"])
            + ". Planning stopped before its analysis steps were drafted. No analysis was run. "
            "Prepare the follow-up data and review a supported survival design."
        )
    sentence = _PLANNING_STOP_SENTENCES.get(str(typed.get("reason_code") or ""))
    if sentence:
        return sentence
    if (typed.get("metrics") or {}).get("planner_provider_calls") == 0:
        return (
            "The host refused this study's planning request before the Planner was "
            "called, so no plan was drafted and no analysis was run."
        )
    return (
        "The deterministic host compiler rejected the bounded Planner repairs. A "
        "local replay artifact was preserved; no analysis was run."
    )


def _safe_pipeline_attempt_metadata(exc: BaseException) -> List[Dict[str, Any]]:
    """Extract only the approved, response-free structured-attempt fields."""

    for item in _pipeline_exception_chain(exc):
        attempts = getattr(item, "attempts", None)
        if isinstance(attempts, (list, tuple)):
            return safe_structured_attempt_metadata(attempts)
        projected = getattr(item, "easyicu_structured_attempt_metadata", None)
        if isinstance(projected, list):
            # Re-validate even producer-projected rows at the same closed-enum
            # owner boundary; exception attributes are mutable and untrusted.
            return safe_structured_attempt_metadata(projected)
    return []


_SAFE_COMPILER_COORDINATE_RE = re.compile(r"^[A-Za-z0-9_.:\[\]-]{1,240}$")
_SAFE_SCHEMA_ERROR_TYPE_RE = re.compile(r"^[a-z][a-z0-9_.]{0,79}$")
_SAFE_PLANNER_BUDGET_REASONS = frozenset(
    {
        "call_limit",
        "provider_usage_unavailable",
        "reported_token_limit",
        "wall_clock_limit",
    }
)
_SAFE_CODEX_APP_SERVER_REASONS = frozenset(
    {
        "codex_app_server_turn_failed",
        "codex_auth_app_server_exited",
        "codex_auth_app_server_request_failed",
        "codex_auth_app_server_timeout",
        "codex_auth_notification_hard_timeout",
        "codex_auth_notification_timeout",
    }
)
# Mirrors the execution-runtime owner's published contract; the pairing is
# locked by test_web_execution_runtime_preflight.py so a new reason code cannot
# silently reach this boundary unprojected.
_EXECUTION_RUNTIME_DIAGNOSTIC_OWNER = "easyicu.execution.runtime_v1"
#: The study's exposure or outcome is not on the source's planning menu at
#: all, and its availability owner says the source cannot provide it, so no
#: selection, plan or regeneration on this source can carry it.
STUDY_COORDINATE_UNAVAILABLE = "study_coordinate_unavailable"
#: The availability owner says the source provides the coordinate, yet the
#: planning menu lacks it: EasyICU's own gap, never the data's.
PLANNING_MENU_MISSING_SUPPORTED_CONCEPT = "planning_menu_missing_supported_concept"
#: The owner does not know the coordinate's name at all (``concept_not_found``):
#: the host handed the Planner a name the dictionary lacks, on any source.
STUDY_COORDINATE_UNRECOGNIZED = "study_coordinate_unrecognized"
_SAFE_RUNNER_UNAVAILABLE_REASONS = frozenset(
    {
        "docker_daemon_unreachable",
        "docker_executable_missing",
        "docker_image_missing",
        "docker_probe_failed",
        "docker_workspace_unavailable",
        "host_sandbox_missing",
        "host_runtime_unavailable",
        "host_runner_refuses_model_code",
        "runner_image_kernel_mismatch",
        "runner_image_lock_mismatch",
    }
)
#: The runtime is up but its image was built from other kernel source or
#: dependencies.  The fix is a rebuild, not starting the container runtime.
_RUNNER_IMAGE_MISMATCH_REASONS = frozenset(
    {"runner_image_kernel_mismatch", "runner_image_lock_mismatch"}
)


_SAFE_COLUMN_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,79}$")


def _safe_column_identifiers(values: Any, *, limit: int = 16) -> List[str]:
    """Return bounded, allowlist-validated schema column identifiers (never prose or paths)."""

    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        return []
    safe: List[str] = []
    for item in values:
        if not isinstance(item, str):
            continue
        clean = item.strip()
        if not clean or _SAFE_COLUMN_IDENTIFIER_RE.fullmatch(clean) is None:
            continue
        if clean not in safe:
            safe.append(clean)
        if len(safe) >= limit:
            break
    return safe


def _safe_pipeline_typed_failure(
    exc: BaseException, *, execution_fallback: bool | None = None,
) -> Dict[str, Any]:
    """Project one allowlisted owner diagnostic without exception text."""

    from easyicu.databases.research_approval import CapabilityApprovalError
    from easyicu.research_agent.authority.analysis_cohort import ExecutionCohortSchemaError
    from easyicu.research_agent.authority.baseline_association_runtime import BaselineAssociationAuthorityError
    from easyicu.research_agent.authority.current_case_scientific_runtime import (
        CurrentCaseScientificAuthorityError,
    )
    from easyicu.research_agent.authority.provider_hard_stop import ProviderHardStopExceeded
    from easyicu.webserver.scientific_runtime_projection import (
        WebScientificRuntimeProjectionError,
    )

    chain = _pipeline_exception_chain(exc)
    for item in chain:
        if isinstance(item, CapabilityApprovalError):
            return item.diagnostic()
        if isinstance(item, ProviderHardStopExceeded):
            return {
                "owner": "easyicu.providers.hard_stop_v1",
                "reason_code": "provider_budget_exhausted",
                "cause_code": item.code if item.code in {
                    "RUN_PROVIDER_ATTEMPT_LIMIT", "BATCH_PROVIDER_ATTEMPT_LIMIT",
                    "RUN_TOKEN_LIMIT", "BATCH_TOKEN_LIMIT", "BATCH_COST_LIMIT",
                    "TASK_WALL_CLOCK_EXHAUSTED", "TASK_NOT_RUNNING",
                    "PROVIDER_COMPLETION_USAGE_EXCEEDED_RESERVATION",
                    "PROVIDER_USAGE_EXCEEDED_RESERVATION",
                } else "PROVIDER_HARD_STOP_EXCEEDED",
            }

    # ``__context__`` can preserve an earlier Planner compiler finding when a
    # later Provider transport call fails while that finding is being handled.
    # The outer transport error owns the current terminal outcome; do not
    # misclassify a recoverable HTTP failure from stale compiler context.
    outer_http_status = safe_provider_http_status_code(exc)
    if outer_http_status is not None:
        return {
            "owner": "easyicu.providers.http_transport_v1",
            "reason_code": "provider_http_error",
            "status_code": outer_http_status,
        }

    if prompt_budget := prompt_transport_budget_diagnostic(chain):
        return prompt_budget

    for item in chain:
        if (
            isinstance(item, (WebScientificRuntimeProjectionError, ResearchPipelineRunError))
            and getattr(item, "code", None) == "web_scientific_runtime_columns_missing"
        ):
            details = getattr(item, "details", None)
            safe_missing = _safe_column_identifiers(
                details.get("missing_columns") if isinstance(details, Mapping) else None
            )
            projected: Dict[str, Any] = {
                "owner": "easyicu.webserver.scientific_runtime_projection_v1",
                "reason_code": "web_scientific_runtime_columns_missing",
            }
            if safe_missing:
                projected["missing_columns"] = safe_missing
                projected["details"] = {"missing_columns": list(safe_missing)}
                projected["concepts"] = list(safe_missing)
            return projected
        if isinstance(item, ExecutionCohortSchemaError):
            location = execution_failure_diagnostic(chain)
            # Execution preflight can report the phase before the first step starts.
            if location["phase"] not in {"execute", "write", "finalise"} or (
                location["phase"] == "execute" and location["step_id"] == "unknown"
            ):
                cohort_step_id = safe_execution_step_id(item.cohort_step_id)
                location.update(
                    phase="execution_input_binding",
                    step_id="cohort_definition" if cohort_step_id == "unknown" else cohort_step_id,
                    runner_kind="not_started",
                )
            return {
                **location,
                "owner": "easyicu.execution.cohort_authority_v1",
                "reason_code": "execution_cohort_schema_invalid",
                "exception_type": "ExecutionCohortSchemaError",
            }
        if isinstance(item, (CurrentCaseScientificAuthorityError, BaselineAssociationAuthorityError)):
            return {
                "owner": "easyicu.current_case_scientific_authority_v1",
                "reason_code": (
                    item.reason_code
                    if item.reason_code in BaselineAssociationAuthorityError.reason_codes
                    or item.reason_code in {
                        "landmark_spline_binary_sensitivity_unsupported",
                        "landmark_spline_risk_ratio_unsupported",
                        "association_model_grid_risk_ratio_unsupported",
                    }
                    else "current_case_scientific_authority_invalid"
                ),
                "exception_type": type(item).__name__,
                **({"mismatch_fields": list(item.mismatch_fields),
                    "step_id": item.step_id if item.step_id in {"plan", "cohort_definition", "table_one", "measurement_audit", "adjusted_association", "absolute_risk_context", "visualization", "report"} else "plan",
                    "phase": "plan_validation", "runner_kind": "not_started"}
                   if isinstance(item, BaselineAssociationAuthorityError) else {}),
            }
        if revision_diagnostic := revision_scope_diagnostic(item):
            return revision_diagnostic
        if isinstance(item, ValidationError):
            coordinates: List[Dict[str, Any]] = []
            for error in item.errors(
                include_url=False,
                include_context=False,
                include_input=False,
            )[:8]:
                error_type = error.get("type")
                location = error.get("loc")
                if (
                    not isinstance(error_type, str)
                    or _SAFE_SCHEMA_ERROR_TYPE_RE.fullmatch(error_type) is None
                    or not isinstance(location, tuple)
                ):
                    continue
                safe_location: List[Any] = []
                for part in location[:12]:
                    if isinstance(part, int) and not isinstance(part, bool):
                        if 0 <= part <= 10_000:
                            safe_location.append(part)
                        continue
                    if isinstance(part, str) and _SAFE_COMPILER_COORDINATE_RE.fullmatch(
                        part
                    ):
                        safe_location.append(part)
                coordinates.append(
                    {
                        "location": safe_location,
                        "error_type": error_type,
                    }
                )
            return {
                "owner": "easyicu.schema_validation_v1",
                "reason_code": "pydantic_contract_validation_failed",
                "error_count": min(item.error_count(), 10_000),
                "coordinates": coordinates,
            }
        raw = getattr(item, "easyicu_safe_diagnostic", None)
        if not isinstance(raw, Mapping):
            continue
        owner = raw.get("owner")
        if owner == "easyicu.planning.family_spec_v1" and raw.get("reason_code") == "family_spec_reader_label_missing":
            names = _safe_column_identifiers([raw.get("stated_variable")])
            return {"owner": owner, "reason_code": raw["reason_code"], "path": "reader_display_labels",
                    **({"stated_variable": names[0]} if names else {})}
        if owner == "easyicu.planning.cohort_authority_v1" and raw.get("reason_code") == "caller_bound_population_mode_conflict":
            return {"owner": owner, "reason_code": raw["reason_code"]}
        if owner == "easyicu.execution.host_plan_v1" and raw.get("reason_code") == "research_pipeline_plan_step_needs_sandbox":
            coordinates = safe_stop_coordinates({"step_id": raw.get("step_id")})
            return {"owner": owner, "reason_code": raw["reason_code"], **coordinates}
        if owner == "easyicu.planning.dependence_authority_v1":
            from easyicu.research_agent.planning.dependence_authority import DEPENDENCE_REASON_CODES

            if raw.get("reason_code") in DEPENDENCE_REASON_CODES:
                return {"owner": owner, "reason_code": raw["reason_code"]}
        if owner == _TARGET_TRIAL_CONFIRMATION_OWNER:
            from easyicu.research_agent.planning.target_trial_configuration import (
                TARGET_TRIAL_CONFIRMATION_REASON_CODES,
            )

            if raw.get("reason_code") in TARGET_TRIAL_CONFIRMATION_REASON_CODES:
                return {"owner": owner, "reason_code": raw["reason_code"]}
        if owner == "easyicu.planning.progressive_compiler_v1":
            reason_code = raw.get("reason_code")
            if not isinstance(reason_code, str) or not re.fullmatch(
                r"[a-z][a-z0-9_]{2,79}", reason_code
            ):
                continue
            projected: Dict[str, Any] = {
                "owner": owner,
                "reason_code": reason_code,
                **safe_stop_coordinates(raw),
            }
            step_id = raw.get("step_id")
            if isinstance(step_id, str) and re.fullmatch(
                r"[a-z0-9][a-z0-9_]{0,79}", step_id
            ):
                projected["step_id"] = step_id
            step_index = raw.get("step_index")
            if (
                isinstance(step_index, int)
                and not isinstance(step_index, bool)
                and 0 <= step_index <= 10_000
            ):
                projected["step_index"] = step_index
            path = raw.get("path")
            if isinstance(path, str) and _SAFE_COMPILER_COORDINATE_RE.fullmatch(path):
                projected["path"] = path
            cause_code = raw.get("cause_code")
            if isinstance(cause_code, str) and re.fullmatch(
                r"[a-z][a-z0-9_]{2,79}", cause_code
            ):
                projected["cause_code"] = cause_code
            concepts = raw.get("concepts")
            if isinstance(concepts, (list, tuple)):
                safe_concepts = [
                    concept for concept in concepts[:16]
                    if isinstance(concept, str)
                    and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", concept)
                ]
                if safe_concepts:
                    projected["concepts"] = safe_concepts
            metrics = raw.get("metrics")
            if isinstance(metrics, Mapping):
                # The compiler's own boundary measurement. Keys are canonical
                # snake_case and values non-negative integers, so a size finding
                # can be acted on without re-failing the run to learn its numbers.
                safe_metrics: Dict[str, int] = {}
                for key, value in metrics.items():
                    if (
                        isinstance(key, str)
                        and re.fullmatch(r"[a-z][a-z0-9_]{2,63}", key)
                        and type(value) is int
                        and 0 <= value <= 10**12
                    ):
                        safe_metrics[key] = value
                if safe_metrics:
                    projected["metrics"] = safe_metrics
            return projected
        if owner == "easyicu.providers.planner_efficiency_budget_v1":
            reason = raw.get("reason")
            reason_code = raw.get("reason_code")
            calls = raw.get("calls")
            reported_tokens = raw.get("reported_tokens")
            elapsed_seconds = raw.get("elapsed_seconds")
            limits = raw.get("limits")
            if (
                reason_code != "planner_efficiency_budget_exhausted"
                or reason not in _SAFE_PLANNER_BUDGET_REASONS
                or not isinstance(calls, int)
                or isinstance(calls, bool)
                or calls < 0
                or not isinstance(reported_tokens, int)
                or isinstance(reported_tokens, bool)
                or reported_tokens < 0
                or not isinstance(elapsed_seconds, (int, float))
                or isinstance(elapsed_seconds, bool)
                or not math.isfinite(float(elapsed_seconds))
                or float(elapsed_seconds) < 0
                or not isinstance(limits, Mapping)
            ):
                continue
            max_calls = limits.get("max_calls")
            max_reported_tokens = limits.get("max_reported_tokens")
            max_wall_seconds = limits.get("max_wall_seconds")
            if (
                not isinstance(max_calls, int)
                or isinstance(max_calls, bool)
                or max_calls <= 0
                or not isinstance(max_reported_tokens, int)
                or isinstance(max_reported_tokens, bool)
                or max_reported_tokens <= 0
                or not isinstance(max_wall_seconds, (int, float))
                or isinstance(max_wall_seconds, bool)
                or not math.isfinite(float(max_wall_seconds))
                or float(max_wall_seconds) <= 0
            ):
                continue
            return {
                "owner": owner,
                "reason_code": reason_code,
                "reason": reason,
                "calls": calls,
                "reported_tokens": reported_tokens,
                "elapsed_seconds": round(float(elapsed_seconds), 6),
                "limits": {
                    "max_calls": max_calls,
                    "max_reported_tokens": max_reported_tokens,
                    "max_wall_seconds": float(max_wall_seconds),
                },
            }
        if owner == "easyicu.providers.codex_app_server_v1":
            reason_code = raw.get("reason_code")
            if reason_code in _SAFE_CODEX_APP_SERVER_REASONS:
                projected = {
                    "owner": owner,
                    "reason_code": reason_code,
                }
                # The service's closed error kind and code stay readable in
                # the receipt; its free-text message never crosses here.
                for key in ("error_kind", "provider_error_code"):
                    value = raw.get(key)
                    if isinstance(value, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", value):
                        projected[key] = value
                http_status = raw.get("http_status")
                if type(http_status) is int and 100 <= http_status <= 599:
                    projected["http_status"] = http_status
                return projected
        if owner == _EXECUTION_RUNTIME_DIAGNOSTIC_OWNER:
            reason_code = raw.get("reason_code")
            runner_kind = raw.get("runner_kind")
            # The backend's own wording names a host socket path, so only the
            # closed reason code and backend name cross this boundary. The
            # image reference is already carried by the run's config receipt.
            if (
                reason_code not in _SAFE_RUNNER_UNAVAILABLE_REASONS
                or not isinstance(runner_kind, str)
                or re.fullmatch(r"[a-z][a-z0-9_]{0,31}", runner_kind) is None
            ):
                continue
            projected = {
                "owner": owner,
                "reason_code": reason_code,
                "runner_kind": runner_kind,
            }
            if raw.get("probe_phase") == "image_inspect":
                projected["probe_phase"] = "image_inspect"
            exit_code = raw.get("exit_code")
            if isinstance(exit_code, int) and not isinstance(exit_code, bool) and -128 <= exit_code <= 255:
                projected["exit_code"] = exit_code
            return projected
    for item in chain:
        status_code = safe_provider_http_status_code(item)
        if status_code is not None:
            return {
                "owner": "easyicu.providers.http_transport_v1",
                "reason_code": "provider_http_error",
                "status_code": status_code,
            }
    if execution_fallback is None:
        execution_fallback = any(
            isinstance(getattr(item, "easyicu_failure_location", None), FailureLocation)
            for item in chain
        )
    # Fallback coordinates come from the host boundary and traceback. An
    # exception's diagnostic mapping cannot assert this owner or its fields.
    if execution_fallback:
        return execution_failure_diagnostic(chain)
    return {}


def _pipeline_failure_category(exc: BaseException) -> str:
    """Return a closed diagnostic category for one bounded exception chain."""

    typed_failure = _safe_pipeline_typed_failure(exc)
    if typed_failure.get(
        "owner"
    ) == "easyicu.providers.codex_app_server_v1" and "timeout" in str(
        typed_failure.get("reason_code") or ""
    ):
        return "timeout"
    categories = [
        safe_provider_error_category(item) for item in _pipeline_exception_chain(exc)
    ]
    for preferred in (
        "provider_budget",
        "timeout",
        "rate_limit",
        "connection",
        "provider_http",
        "authorization",
        "structured_response",
        "validation",
        "parse",
    ):
        if preferred in categories:
            return preferred
    return "error"


def _receipt_typed_failure(exc: BaseException, code: str) -> Dict[str, Any]:
    execution_fallback = code in EXECUTION_FAILURE_CODES
    typed = _safe_pipeline_typed_failure(exc, execution_fallback=execution_fallback)
    if typed.get("owner") == PIPELINE_FAILURE_OWNER:
        return typed
    if execution_fallback or code == "research_pipeline_provider_timeout":
        return {**execution_failure_diagnostic(
            _pipeline_exception_chain(exc),
            observed_coordinates_only=code == "research_pipeline_provider_timeout",
        ), **typed}
    return typed


def _safe_per_attempt_reasons(
    attempts: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Project bounded typed per-attempt reasons (codes, field paths, error types, unknown keys).

    Never includes exception prose, raw responses, prompts, or rejected values.
    """

    rows: List[Dict[str, Any]] = []
    for item in list(attempts)[:16]:
        if not isinstance(item, Mapping):
            continue
        issues = item.get("validation_issues")
        issue_list = issues if isinstance(issues, list) else []
        field_paths: List[str] = []
        error_types: List[str] = []
        unknown_keys: List[str] = []
        issue_reasons: List[str] = []
        for issue in issue_list[:16]:
            if not isinstance(issue, Mapping):
                continue
            loc = issue.get("location")
            if isinstance(loc, list) and loc:
                path = ".".join(str(part) for part in loc[:8])
                if path and path not in field_paths:
                    field_paths.append(path)
            issue_type = issue.get("issue_type")
            if isinstance(issue_type, str) and issue_type and issue_type not in error_types:
                error_types.append(issue_type)
            unknown_key = issue.get("unknown_key")
            if isinstance(unknown_key, str) and unknown_key and unknown_key not in unknown_keys:
                unknown_keys.append(unknown_key)
            issue_reason = issue.get("reason_code")
            if isinstance(issue_reason, str) and issue_reason and issue_reason not in issue_reasons:
                issue_reasons.append(issue_reason)
        reason_code = item.get("reason_code")
        if not isinstance(reason_code, str) or not reason_code:
            reason_code = issue_reasons[0] if issue_reasons else None
        row: Dict[str, Any] = {
            "attempt": int(item.get("attempt") or (len(rows) + 1)),
            "error_class": item.get("error_class"),
            "reason_code": reason_code,
            "field_paths": field_paths,
            "error_types": error_types,
        }
        if unknown_keys:
            row["unknown_keys"] = unknown_keys
        stage = item.get("validation_stage")
        if isinstance(stage, str) and stage:
            row["validation_stage"] = stage
        rows.append(row)
    return rows


def _write_pipeline_failure_diagnostic(
    *,
    wrapper_dir: Path,
    exc: BaseException,
    code: str,
    execution_retry_id: Optional[str] = None,
) -> Optional[str]:
    """Persist bounded host diagnostics for a failed real pipeline run.

    Exception messages and notes are never public diagnostic channels: either
    can contain provider echoes, prompt fragments, validator inputs, private
    reasoning, paths, patient text, or credentials.
    """

    attempts = _safe_pipeline_attempt_metadata(exc)
    typed = _receipt_typed_failure(exc, code)
    chain = _pipeline_exception_chain(exc)
    exception_types = [
        name for item in chain
        if (name := _recorded_exception_type(item, verify_definition=True)) is not None
    ]
    if code in EXECUTION_FAILURE_CODES and not exception_types:
        exception_types.append(typed["exception_type"])
    diagnostic_message = "The governed Research Agent operation failed."
    message_sha256 = hashlib.sha256(
        f"{type(exc).__name__}: {exc}".encode("utf-8")
    ).hexdigest()
    retry_history = next((
        safe_structured_attempt_metadata(rows)
        for item in _pipeline_exception_chain(exc)
        if isinstance(rows := getattr(item, "easyicu_compile_retry_metadata", None), list) and rows
    ), attempts)
    typed_details = typed.get("details")
    payload = {
        "schema_version": "easyicu.web-research-pipeline-failure/4",
        "status": "failed",
        "code": code,
        "failure_type": _pipeline_failure_category(exc),
        "typed_failure": typed,
        **(
            {"details": dict(typed_details)}
            if isinstance(typed_details, Mapping) and typed_details
            else {}
        ),
        "exception_types": exception_types,
        # Bounded code coordinates make an otherwise generic RuntimeError
        # attributable without persisting exception messages, prompts, paths,
        # provider output, or patient data.
        "traceback_frames": safe_traceback_frames(chain),
        "message": diagnostic_message,
        "message_sha256": message_sha256,
        "structured_retry_history": retry_history,
        "structured_attempts": attempts,
        "attempt_reasons": _safe_per_attempt_reasons(retry_history),
        **safe_stop_coordinates({"plan_repair": plan_repair_receipt(exc)}),
        "raw_model_output_recorded": False,
        "prompt_recorded": False,
        "patient_rows_recorded": False,
        "secrets_recorded": False,
    }
    # A stopped outline is validated planning text, already registered by the
    # checkpoint owner. Preserve its typed receipt in this private diagnostic;
    # the public gate still uses only _safe_pipeline_typed_failure's codes.
    from easyicu.research_agent.planning.capability_gap import CapabilityGapDiagnostic

    if payload["typed_failure"].get("reason_code") in {
        "progressive_capability_gap",
        "progressive_capability_gap_confirmation_required",
    }:
        for item in _pipeline_exception_chain(exc):
            gap = getattr(item, "easyicu_planning_capability_gap", None)
            if isinstance(gap, CapabilityGapDiagnostic):
                payload["capability_gap"] = gap.model_dump(mode="json")
                break
    relative = "diagnostics/research_pipeline_failure.json"
    if execution_retry_id is not None:
        attempt_digest = hashlib.sha256(execution_retry_id.encode("utf-8")).hexdigest()
        relative = f"diagnostics/execution_retries/{attempt_digest}.json"
    from easyicu.research_agent.reporting.host_delivery_receipt import write_pipeline_failure_receipt
    from easyicu.webserver.hosted import require_instance_path

    return write_pipeline_failure_receipt(
        wrapper_dir, payload, relative=relative, check_path=require_instance_path,
    )


def _foundation_selection_failure(selection: Any, wrapper_dir: Path) -> dict[str, Any]:
    from easyicu.research_agent.acquisition.foundation import ConceptSelectionFailure

    failure = getattr(selection, "failure", None)
    if not isinstance(failure, ConceptSelectionFailure):
        return {}
    typed = {
        "stage": "data_foundation",
        "reason_code": "concept_selection_failed",
        "attempt_count": failure.attempt_count,
        "provider_outcome": failure.provider_outcome,
    }
    payload = {
        "schema_version": "easyicu.web-research-pipeline-failure/4",
        "status": "failed",
        "code": "data_foundation_blocked",
        "failure_type": "concept_selection",
        "typed_failure": typed,
        "raw_model_output_recorded": False,
        "prompt_recorded": False,
        "patient_rows_recorded": False,
        "secrets_recorded": False,
    }
    path = wrapper_dir / "diagnostics/research_pipeline_failure.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(path, payload)
    except OSError:
        diagnostic_available = False
    else:
        diagnostic_available = True
    return {
        "failure_code": payload["code"],
        "failure_type": payload["failure_type"],
        "diagnostic_available": diagnostic_available,
        "analysis_started": False,
        "typed_failure": typed,
    }


def _repairable_plan_check(exc: Exception) -> Mapping[str, Any]:
    """Feed back only checks owned by the plan compiler or host plan validator."""
    from easyicu.research_agent.planning.capability_gap import CapabilityGapDiagnostic

    code = _pipeline_failure_code(exc)
    if code not in {
        "research_pipeline_progressive_compile_failed", "research_pipeline_plan_step_needs_sandbox",
        "research_pipeline_plan_contract_exhausted",
    }:
        return {}
    check = _safe_pipeline_typed_failure(exc)
    if check.get("owner") not in {
        "easyicu.planning.progressive_compiler_v1", "easyicu.execution.host_plan_v1",
    }:
        return {}
    if (check.get("metrics") or {}).get("planner_provider_calls") == 0:
        return {}
    if check.get("reason_code") in {
        "progressive_family_result_contract_unwritable",
        "progressive_capability_gap_confirmation_required",
        "progressive_outline_repair_authority_changed",
    }:
        return {}  # The Planner cannot change sealed authority or human decisions.
    for error in _pipeline_exception_chain(exc):
        gap = getattr(error, "easyicu_rejected_planning_capability_gap", None) or getattr(
            error, "easyicu_planning_capability_gap", None,
        )
        if isinstance(gap, CapabilityGapDiagnostic):
            if gap.verification == "verified":
                return {}
            return {**check, "capability_gap": gap.model_dump(mode="json", exclude={"rationale"})}
        requirement = getattr(error, "easyicu_question_requirement_gap", None)
        if isinstance(requirement, dict):
            return {**check, "requirement": requirement}
    return check


def _failure_gate_detail(
    reason_code: str, cause_code: Optional[str], concepts: Sequence[str] = (),
    *, action_coordinates: Mapping[str, Any] | None = None,
    missing_columns: Sequence[str] = (),
) -> Dict[str, Any]:
    """A failed run's typed reason, its cause and the concepts the stop names."""

    safe_missing_columns = _safe_column_identifiers(missing_columns)
    return {
        **safe_stop_coordinates(action_coordinates),
        "reason_code": reason_code,
        **({"cause_code": cause_code} if cause_code else {}),
        **({"missing_concepts": list(concepts)} if concepts else {}),
        **({"missing_columns": safe_missing_columns} if safe_missing_columns else {}),
    }


def _typed_failure_concepts(typed: Mapping[str, Any]) -> tuple[str, ...]:
    concepts = typed.get("concepts")
    return tuple(concepts) if isinstance(concepts, list) else ()


def _write_pipeline_failure_projection(
    *,
    wrapper_dir: Path,
    study: Mapping[str, Any],
    provider: Mapping[str, Any],
    code: str,
    failure_type: str,
    diagnostic: Optional[str],
    detail_reason_code: Optional[str] = None,
    detail_cause_code: Optional[str] = None,
    detail_concepts: Sequence[str] = (),
    detail_missing_columns: Sequence[str] = (),
    detail_action_coordinates: Mapping[str, Any] | None = None,
    analysis_started: bool = False,
    plan_decision: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Write a fail-closed terminal receipt that Project Monitor can index.

    ``detail_reason_code`` is the owner's typed reason beneath ``code``; the
    gate carries it, with the reason's own cause when it names one, as its
    detail so the run record can name what stopped the run instead of the
    generic wording for ``code``.
    """

    run_id = wrapper_dir.name
    provider_public = {
        key: provider.get(key)
        for key in (
            "provider",
            "model",
            "client",
            "provider_gate",
            "credential_fingerprint",
        )
        if provider.get(key) is not None
    }
    gate = {
        "status": "blocked",
        "reason": code,
        "reportable": False,
        "draft_unlocked": False,
        "checks": [
            {
                "id": "research_pipeline_execution",
                "label": "Research Agent pipeline reached a governed result",
                "passed": False,
                "reason_code": code,
            }
        ],
        **(
            {"detail": _failure_gate_detail(
                detail_reason_code, detail_cause_code, detail_concepts,
                action_coordinates=detail_action_coordinates,
                missing_columns=detail_missing_columns,
            )}
            if detail_reason_code
            else {}
        ),
    }
    source = study.get("data_source")
    gate["next_actions"] = project_stop_next_actions(
        gate, database=source.get("database") if isinstance(source, Mapping) else None,
    )
    payloads: Dict[str, Dict[str, Any]] = {
        "run_context.json": {
            "run_id": run_id,
            "study_id": _clean_text(study.get("id"), 160),
            "scientific_configuration_sha256": (
                study_context_owner.scientific_configuration_sha256(study)
            ),
            "mode": "research_agent_pipeline",
            "run_type": "full",
            "engine": "easyicu.research_agent.pipeline",
            "summary": {
                "execution_complete": False,
                "analysis_started": analysis_started,
            },
            "local_first": {"uploads": 0},
        },
        "quality_gate.json": {"gate": gate, "quality": []},
        "source_run_manifest.json": {
            "schema_version": "easyicu.web-research-pipeline-projection/1",
            "engine": "easyicu.research_agent.pipeline",
            "run_id": run_id,
            "status": "failed",
            "failure_code": code,
            "failure_type": failure_type,
            "diagnostic_available": bool(diagnostic),
            "provider_usage": _provider_usage_projection(wrapper_dir),
            "provider": provider_public,
            "path_values_returned": False,
            "analysis_started": analysis_started,
            "publication_authorized": False,
        },
    }
    if plan_decision is not None:
        from easyicu.webserver.pi_copilot.plan_decisions import (
            COVARIATE_OPERATIONALIZATION_DECISION,
        )

        gate.update(reason="plan_scientific_changes_required", next_actions=[])
        if plan_decision.get("decision_code") == COVARIATE_OPERATIONALIZATION_DECISION:
            gate["detail"] = {
                **(gate.get("detail") if isinstance(gate.get("detail"), Mapping) else {}),
                "reason_code": code,
                "field": "covariate_operationalizations",
                "missing_operationalizations": list(
                    plan_decision.get("missing_covariates") or ()
                ),
                "candidate_columns": dict(
                    plan_decision.get("candidate_columns") or {}
                ),
                "resolution_status": dict(
                    plan_decision.get("resolution_status") or {}
                ),
                "decision_code": COVARIATE_OPERATIONALIZATION_DECISION,
                "decision_card": dict(plan_decision),
            }
        payloads["source_run_manifest.json"].update(
            status="plan_decision_pending", plan_decision=dict(plan_decision),
        )
    privacy_scan = run_artifact_disclosure.scan_browser_projection(payloads)
    if not privacy_scan["passed"]:
        provider_public = {}
        payloads["source_run_manifest.json"]["provider"] = {}
        privacy_scan = run_artifact_disclosure.scan_browser_projection(payloads)
    if not privacy_scan["passed"]:
        return False
    try:
        for name, payload in payloads.items():
            _write_json(wrapper_dir / name, payload)
        artifacts = [_artifact_record(wrapper_dir / name) for name in payloads]
        _write_json(
            wrapper_dir / "evidence_ledger.json",
            {
                "schema_version": "easyicu.web-research-pipeline-ledger/1",
                "run_id": run_id,
                "run_type": "full",
                "engine": "easyicu.research_agent.pipeline",
                "status": "blocked",
                "artifacts": artifacts,
                "provider": provider_public,
                "pipeline_evidence_count": 0,
                "privacy": {
                    "patient_rows_in_projection": False,
                    "path_values_returned": False,
                    "projection_scan_passed": bool(privacy_scan["passed"]),
                },
            },
        )
    except OSError:
        return False
    return True


def _record_pipeline_failure(
    *,
    wrapper_dir: Path,
    study: Mapping[str, Any],
    provider: Mapping[str, Any],
    exc: BaseException,
    code: str,
    execution_retry_id: Optional[str],
) -> Optional[str]:
    """Record each retry failure without replacing the source run's results."""

    diagnostic = _write_pipeline_failure_diagnostic(
        wrapper_dir=wrapper_dir,
        exc=exc,
        code=code,
        execution_retry_id=execution_retry_id,
    )
    if execution_retry_id is None:
        # The allowlisted owner projection has already validated the code.
        typed = _receipt_typed_failure(exc, code)
        from easyicu.webserver.pi_copilot.baseline_plan_decision import baseline_stop_decision
        from easyicu.webserver.pi_copilot.plan_decisions import (
            capability_gap_stop_decision,
            covariate_operationalization_stop_decision,
        )
        from easyicu.webserver.pi_copilot.survival_plan_decision import family_stop_decision

        decision = (
            family_stop_decision(
                study, code=code, typed_failure=typed, wrapper_dir=wrapper_dir,
            )
            or capability_gap_stop_decision(study, code=code, typed_failure=typed)
            or covariate_operationalization_stop_decision(
                study, code=code, exc=exc,
            )
            or baseline_stop_decision(study, run_id=wrapper_dir.name, code=code, exc=exc)
        )
        reason_code = typed.get("reason_code")
        cause_code = typed.get("cause_code")
        coordinates = {key: value for key, value in safe_stop_coordinates(typed).items() if not (key == "step_id" and value == "unknown")}
        repair = safe_stop_coordinates({"plan_repair": plan_repair_receipt(exc)})
        if repair:
            coordinates.update(repair)
            # An outline with a verified capability gap never enters repair.
            # The private receipt retains the Planner's rejected gap claim.
            if reason_code == "progressive_capability_gap":
                reason_code = "progressive_capability_gap_claim_unverified"
            reason_code = reason_code or code
        if code == "research_pipeline_provider_timeout":
            coordinates.update(provider_timeout_coordinates(_safe_pipeline_attempt_metadata(exc)))
            reason_code = reason_code or code
        if isinstance(exc, ResearchPipelineRunError):
            coordinates.update(source_stop_coordinates(exc.details))
            if coordinates and reason_code is None:
                reason_code = code
        _write_pipeline_failure_projection(
            wrapper_dir=wrapper_dir,
            study=study,
            provider=provider,
            code=code,
            failure_type=_pipeline_failure_category(exc),
            diagnostic=diagnostic,
            detail_reason_code=reason_code if isinstance(reason_code, str) else None,
            detail_cause_code=cause_code if isinstance(cause_code, str) else None,
            detail_concepts=_typed_failure_concepts(typed),
            detail_missing_columns=tuple(typed.get("missing_columns") or ()),
            detail_action_coordinates=coordinates,
            analysis_started=typed.get("phase") in {"execute", "write", "finalise"},
            plan_decision=decision,
        )
    return diagnostic


def _write_review_resume_failure_diagnostic(
    *,
    wrapper_dir: Path,
    exc: BaseException,
    code: str,
    review_resumable: bool,
) -> Optional[str]:
    """Persist a private, bounded diagnostic for one failed review resume."""

    exception_type = (
        "pydantic_core.ValidationError" if type(exc) is ValidationError
        else safe_qualified_exception_type(exc)
    )
    payload = {
        "schema_version": "easyicu.web-research-review-resume-failure/1",
        "status": "failed",
        "code": code,
        "failure_type": _pipeline_failure_category(exc),
        "exception_type": exception_type,
        "typed_failure": _receipt_typed_failure(exc, code),
        "review_resumable": bool(review_resumable),
        "message_sha256": hashlib.sha256(
            f"{type(exc).__name__}: {exc}".encode("utf-8")
        ).hexdigest(),
        "raw_exception_recorded": False,
        "provider_output_recorded": False,
        "patient_rows_recorded": False,
        "secrets_recorded": False,
    }
    relative = "diagnostics/research_pipeline_review_resume_failure.json"
    try:
        target = wrapper_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_json(target, payload)
    except OSError:
        return None
    return relative


def _record_unresumable_review_failure(
    *,
    wrapper_dir: Path,
    code: str,
    failure_type: str,
    diagnostic: Optional[str],
    detail_reason_code: Optional[str] = None,
    detail_cause_code: Optional[str] = None,
    detail_concepts: Sequence[str] = (),
    detail_action_coordinates: Mapping[str, Any] | None = None,
    analysis_started: bool = False,
) -> bool:
    """Record a paused run whose approved resume failed and cannot resume.

    The paused projection still says that its plan awaits review. Once the
    failed resume has ended that review, no one can give the approval, and the
    workflow would read the missing authority as a plan that has to be
    regenerated for some other reason. The plan, its review and its literature
    stay as they were; the gate and the run status record, as codes, that the
    approved run failed and why.
    """

    quality = _read_json(wrapper_dir / "quality_gate.json", {})
    manifest = _read_json(wrapper_dir / "source_run_manifest.json", {})
    if (
        not isinstance(quality, dict)
        or not isinstance(manifest, dict)
        or manifest.get("status") != "human_review_pending"
    ):
        return False
    gate = {
        key: value
        for key, value in dict(quality.get("gate") or {}).items()
        if key != "detail"
    }
    gate.update(status="blocked", reason=code, reportable=False, draft_unlocked=False)
    if detail_reason_code:
        gate["detail"] = _failure_gate_detail(
            detail_reason_code, detail_cause_code, detail_concepts, action_coordinates=detail_action_coordinates,
        )
    payloads: Dict[str, Dict[str, Any]] = {
        "quality_gate.json": {**quality, "gate": gate},
        "source_run_manifest.json": {
            **manifest,
            "status": "failed",
            "failure_code": code,
            "failure_type": failure_type,
            "diagnostic_available": bool(diagnostic),
            "analysis_started": analysis_started,
            "pending_reviews": [],
            "plan_approval_allowed": False,
        },
    }
    if not run_artifact_disclosure.scan_browser_projection(payloads)["passed"]:
        return False
    ledger_path = wrapper_dir / "evidence_ledger.json"
    try:
        for name, payload in payloads.items():
            _write_json(wrapper_dir / name, payload)
        ledger = _read_json(ledger_path, {})
        if isinstance(ledger, dict):
            ledger["artifacts"] = [
                _artifact_record(wrapper_dir / str(row.get("name")))
                if isinstance(row, Mapping) and row.get("name") in payloads
                else row
                for row in list(ledger.get("artifacts") or [])
            ]
            _write_json(ledger_path, ledger)
    except OSError:
        return False
    return True


def _safe_relative(root: Path, raw: Any) -> Optional[Path]:
    text = str(raw or "").strip().replace("\\", "/")
    if not text or text.startswith("/") or "\0" in text:
        return None
    parts = text.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        return None
    candidate = root.joinpath(*parts)
    try:
        resolved_root = root.resolve()
        resolved = candidate.resolve()
        resolved.relative_to(resolved_root)
    except (OSError, ValueError):
        return None
    if candidate.is_symlink() or not resolved.is_file():
        return None
    return resolved


def _metadata_only_patient_grouping_authority(
    patient_grouping: Optional[PatientGroupingBinding],
) -> Optional[Dict[str, Any]]:
    if patient_grouping is None:
        return None
    coordinates = dict(patient_grouping.authority_coordinates)
    if (
        coordinates.get("schema_version")
        != "easyicu.patient_grouping_runtime_authority/1"
        or not isinstance(coordinates.get("authority_ref"), str)
        or not coordinates.get("authority_ref")
        or coordinates.get("mapping_sha256") != patient_grouping.mapping_sha256
        or coordinates.get("grouping_derivation") != "prefix_before_:s"
        or coordinates.get("provider_visible_values") is not False
    ):
        raise ResearchPipelineRunError(
            "research_pipeline_planning_patient_grouping_authority_invalid",
            "The verified patient-grouping authority cannot be projected into "
            "the metadata-only planning schema.",
        )
    safe_coordinates = {
        key: coordinates[key]
        for key in (
            "schema_version",
            "authority_ref",
            "database",
            "export_manifest_file",
            "export_manifest_sha256",
            "mapping_sha256",
            "grouping_derivation",
            "provider_visible_values",
        )
        if key in coordinates
    }
    return {
        "output_identity_column": patient_grouping.output_identity_column,
        "mapping_file_sha256": patient_grouping.mapping_sha256,
        "mapped_cohort_rows": 0,
        "patient_group_derivation": {
            "algorithm": "prefix_before_:s",
            "delimiter": ":s",
        },
        "authority_coordinates": safe_coordinates,
    }


def _native_metadata_planning_authority(*, database: str, export_path: str | Path | None) -> Any:
    """Use the shared metadata-only native export authority."""
    if export_path is None:
        return None
    from easyicu.webserver.raw_preparation_dependencies import native_planning_metadata
    return native_planning_metadata(export_path=Path(export_path), database=database)


def _verified_demo_planning_output_identity(*, study, source_identity, database, export_path):
    """Bind signed raw Demo choice to the host materializer's output schema."""
    if not study.get("demo_planning_authority_ref"):
        return None
    from easyicu.webserver import sources
    from easyicu.webserver.pi_copilot.demo_planning_authority import resolve_choice
    from easyicu.research_agent.cohort.primitives import ID_COL
    chosen = resolve_choice(study)
    if chosen is None or chosen != source_identity or str((study.get("data_source") or {}).get("path") or "") != str(export_path):
        raise ValueError("demo_planning_output_identity_source_changed")
    registered = sources.stored_source_path_for_identity(chosen)
    if registered is None:
        raise ValueError("demo_planning_output_identity_source_unregistered")
    from easyicu.webserver.raw_preparation_dependencies import (
        declared_native_export_inventory, _declared_typed_export_columns,
    )
    from easyicu.webserver.durable_research_store import runtime_digest
    from easyicu.research_agent.authority.filesystem import AnchoredDirectory
    from easyicu.database_config import ID_COLUMNS
    from easyicu.research_agent.concept_availability import normalize_database_name
    import hashlib
    import json
    root = Path(registered)
    with AnchoredDirectory.open(root) as directory:
        manifest = directory.read_bytes("_manifest.json", max_bytes=16 * 1024 * 1024)
        directory.assert_still_selected()
    inventory = declared_native_export_inventory(
        export_path=root, expected_manifest_sha256=hashlib.sha256(manifest).hexdigest(),
        expected_database=database,
    )
    declared = _declared_typed_export_columns(export_path=root, inventory=inventory)
    source_db = normalize_database_name(database).removesuffix("_demo")
    source_ids = ID_COLUMNS.get(source_db, [])
    if not source_ids or not declared["files"] or any(
        item.get("identity_column") != source_ids[0] for item in declared["files"]
    ):
        raise ValueError("demo_planning_source_identity_unverified")
    body = {"source": chosen.to_dict(), "output_identity_column": ID_COL,
            "choice_ref": study["demo_planning_authority_ref"],
            "manifest_sha256": inventory["manifest_sha256"],
            "sidecar_sha256": declared["sidecar_sha256"],
            "materializer_runtime_sha256": runtime_digest()}
    return {"output_identity_column": ID_COL,
            "sha256": hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}


def _metadata_only_planning_catalog(
    *, database: str, export_path: str | Path | None = None,
    _native_metadata: Any = None,
) -> Any:
    """Use the same source-aware menu for initial planning and restoration."""
    from easyicu.research_agent.acquisition.catalog import (
        AvailableCatalog,
        CatalogConcept,
        build_available_catalog,
        build_database_capability_catalog,
    )
    from easyicu.outcome_availability import structural_outcome_unavailability
    from easyicu.research_agent.concept_availability import normalize_database_name

    catalog = build_database_capability_catalog(database)
    if export_path is not None:
        package_path = Path(export_path).expanduser()
        manifest_path = package_path / "easyicu_export_manifest.json"
        entry_mode = ""
        if manifest_path.is_file() and not manifest_path.is_symlink():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                manifest = {}
            if isinstance(manifest, Mapping):
                entry_mode = str(manifest.get("entry_mode") or "").strip()
        native_metadata = (_native_metadata if _native_metadata is not None else
                           _native_metadata_planning_authority(database=database, export_path=export_path))
        if native_metadata is not None:
            source_catalog = native_metadata["catalog"]
        else:
            try:
                source_catalog = build_available_catalog(package_path)
            except (FileNotFoundError, OSError, ValueError):
                source_catalog = None
        if entry_mode == "study_local_prepared_cohort":
            # This source is the complete prepared input, not a raw database
            # from which the later extraction owner can obtain more concepts.
            # Advertising the database-wide menu here creates zero-row columns
            # that a candidate plan mistakes for physically materialized data.
            if source_catalog is None:
                raise ResearchPipelineRunError(
                    "research_pipeline_prepared_source_catalog_unavailable",
                    "The bound prepared cohort has no verifiable physical concept catalog.",
                )
            catalog = AvailableCatalog(
                source=source_catalog.source,
                concepts=list(source_catalog.concepts),
                enrichment_degraded=source_catalog.enrichment_degraded,
            )
        if source_catalog is not None:
            if entry_mode != "study_local_prepared_cohort":
                carried = {item.concept_id for item in source_catalog.concepts}
                by_id = {
                    # The capability menu says what a later narrow extraction
                    # could produce; it is not evidence that THIS source has
                    # it.  Say which is which, so a plan that requests a
                    # re-extraction does so knowingly instead of discovering it
                    # after acquisition has run.
                    item.concept_id: replace(
                        item, present_in_bound_source=item.concept_id in carried
                    )
                    for item in catalog.concepts
                }
                # Exact source metadata takes precedence without reading values.
                by_id.update((item.concept_id, item) for item in source_catalog.concepts)
                catalog.concepts = list(by_id.values())
    # Source metadata may refine a supported concept or add a local variable,
    # but a physical column cannot revoke an explicit negative source contract.
    # Keep unknown local concepts: absence from the canonical menu alone is not
    # evidence that a source-owned measurement is structurally unavailable.
    normalized_database = normalize_database_name(database)
    from easyicu.concept.catalog import PLANNER_HIDDEN_CONCEPTS

    catalog.concepts = [
        item for item in catalog.concepts
        if item.concept_id not in PLANNER_HIDDEN_CONCEPTS
        and structural_outcome_unavailability(item.concept_id, normalized_database) is None
    ]
    # A declared cross-concept reading is offered exactly when this source
    # carries every receipt it needs.  It is not a database capability -- no
    # extraction produces the column -- so it can only appear once the inputs
    # are physically present, and it never displaces a real concept.
    from easyicu.research_agent.contracts.host_derivations import HOST_DERIVATIONS

    by_id = {item.concept_id: item for item in catalog.concepts}
    for derivation in HOST_DERIVATIONS.values():
        if not set(derivation.source_concepts) <= set(by_id):
            continue
        for output in derivation.outputs:
            if not output.selectable or output.column in by_id:
                continue
            # A derived column belongs beside the concepts it reads, so the
            # planner meets it while looking at that part of the menu rather
            # than in an "uncategorized" tail.
            primary = by_id.get(output.primary_concept)
            entry = CatalogConcept(
                output.column,
                description=output.description or derivation.summary,
                category=primary.category if primary is not None else "",
                file_name=primary.file_name if primary is not None else "",
                resolved_column=output.column,
                # Typed by declaration: the derivation contract fixes this
                # column's role.  Coverage resolves only typed owners once a
                # catalog has any, so an untyped entry was listed on the menu
                # yet could never be selected -- a proposed strict exposure
                # then vanished from the zero-row planning schema.
                typed_metadata=True,
                column_role=output.role.value,
            )
            catalog.concepts.append(entry)
            by_id[output.column] = entry
    return catalog


def _source_concepts_without_values(export_path: str | Path | None) -> tuple[str, ...]:
    """The concepts the bound export lists but holds no value of; none without one."""

    from easyicu.research_agent.intake.export_package import (
        concepts_without_values,
        is_export_package,
    )

    if export_path is None:
        return ()
    package_path = Path(export_path).expanduser()
    if not is_export_package(package_path):
        return ()
    try:
        return concepts_without_values(package_path)
    except (OSError, ValueError):
        # An unreadable manifest gives the planning catalog no source menu
        # either (``_metadata_only_planning_catalog``); each runtime owner
        # still refuses a column without a value.
        return ()


def _metadata_only_planning_acquisition(
    *,
    database: str,
    export_path: str | Path | None = None,
    question: str,
    llm: Any,
    output_dir: Path,
    target_outcome: Optional[str] = None,
    confirmed_mortality_scope: Optional[str] = None,
    endpoint: Any = None,
    required_concepts: Sequence[str] = (),
    patient_grouping: Optional[PatientGroupingBinding] = None,
    patient_grouping_status: Optional[tuple[str, Optional[str]]] = None,
    operationalized_columns: Sequence[str] = (),
    plan_change_request: PlanChangeRequest | None = None,
    first_icu_stay: Any = None,
    first_icu_stay_per_hospitalization: Any = None,
    required_coordinates: Sequence[Optional[str]] = (),
    _demo_output_identity: Optional[Mapping[str, str]] = None,
) -> Any:
    """Select a planning catalog without reading patient data.

    This is the Planner-only counterpart of ``acquire_universe_for_question``:
    the same data-foundation model chooses a parsimonious concept set, but its
    menu comes from EasyICU's database capability registry rather than files in
    an export package. The resulting parquet has schema only and zero rows. It
    can inform a reviewable plan, but it cannot authorize execution or support
    denominator, missingness, event-rate, or effect claims.
    ``required_coordinates`` are the context's exposure and outcome columns;
    the selection is blocked before the Planner when the schema lacks one.
    """

    import pandas as pd

    from easyicu.research_agent.acquisition.catalog import (
        assess_coverage,
    )
    from easyicu.research_agent.acquisition.foundation import (
        AcquisitionResult,
        ConceptSelection,
        DataFoundationAgent,
    )
    from easyicu.database_config import ID_COLUMNS
    from easyicu.research_agent.concept_availability import normalize_database_name
    from easyicu.research_agent.contracts.concept_values import (
        CONCEPTS_WITHOUT_VALUES_KEY,
    )
    from easyicu.outcome_availability import structural_outcome_unavailability

    native_metadata = _native_metadata_planning_authority(database=database, export_path=export_path)
    catalog = _metadata_only_planning_catalog(database=database, export_path=export_path,
                                               _native_metadata=native_metadata)
    without_values = _source_concepts_without_values(export_path)
    stated_outcomes = explicit_outcome_concepts(question, confirmed_mortality_scope=confirmed_mortality_scope)
    required_source_failures = [
        receipt
        for concept in dict.fromkeys((
            *required_concepts, *stated_outcomes, target_outcome or "",
        ))
        if (receipt := structural_outcome_unavailability(
            concept, normalize_database_name(database),
        )) is not None
    ]
    if required_source_failures:
        raise ResearchPipelineRunError(
            "research_pipeline_required_concept_structurally_unavailable",
            "Required scientific inputs have no supported source contract. "
            "Keep the question and requirements; resolve source support or "
            "review an explicit design change before planning.",
            details={
                "database": normalize_database_name(database),
                "required_concepts": [r.concept_id for r in required_source_failures],
                "source_findings": [{
                    "concept_id": r.concept_id, "reason_code": r.reason_code,
                    "supported_databases": list(r.supported_databases),
                } for r in required_source_failures],
            },
        )
    # A concept the bound export lists but holds no value of cannot be read by
    # any step (``contracts.concept_values``): a required one stops here, as a
    # structurally unavailable one does, and an optional one leaves the menu.
    required_without_values = [
        concept
        for concept in dict.fromkeys((
            *required_concepts, *stated_outcomes, target_outcome or "",
        ))
        if concept and concept in without_values
    ]
    if required_without_values:
        raise ResearchPipelineRunError(
            "research_pipeline_required_concept_without_values",
            "A variable the study requires is listed by its data source, but the "
            "source holds no value of it. Change the variable, or use a source "
            "that records it, before planning.",
            details={
                "database": normalize_database_name(database),
                "required_concepts": required_without_values,
            },
        )
    if without_values:
        catalog.concepts = [
            item for item in catalog.concepts if item.concept_id not in without_values
        ]
    if not catalog.concepts:
        raise ResearchPipelineRunError(
            "research_pipeline_planning_catalog_unavailable",
            "EasyICU has no metadata-only concept catalog for this database.",
            details={"database": database},
        )
    if plan_change_request is not None and plan_change_request.source_requirements is not None:
        required = plan_change_request.source_requirements
        required_coverage = assess_coverage(required.planning_concepts, catalog)
        if required_coverage.missing:
            raise ResearchPipelineRunError(
                "plan_change_required_concepts_unavailable",
                "The source-bound amendment requirements are not supported by the current planning catalog; "
                "do not silently drop them or read old patient inputs.",
                details={"concepts": sorted(required_coverage.missing)},
            )
        required_concepts = (*required_concepts, *required_coverage.available)
        operationalized_columns = (*operationalized_columns, *required.operationalized_columns)
    # The zero-row schema also carries the operationalized columns (below):
    # a study coordinate that is one of them (a reviewed candidate's
    # aggregated exposure, e.g. ``lact_max`` of ``lact``) is carried even
    # though no menu entry is named after it (B15, UX leg 3 en 2026-11-20).
    carried_columns = {str(column or "").strip() for column in operationalized_columns}
    # A study coordinate no menu entry resolves to fails every plan whatever
    # the model selects (the check after selection below): stop before the
    # selection call. The availability owner says whose gap it is: the source
    # lacks it, or the menu lacks a concept the source provides.
    absent_coordinates = [
        value
        for value in dict.fromkeys(str(item or "").strip() for item in required_coordinates)
        if value and value not in carried_columns and not assess_coverage([value], catalog).sufficient
    ]
    if absent_coordinates:
        from easyicu.research_agent.concept_availability import explain_concept_availability

        owner = {
            value: explain_concept_availability(
                concept=value, database=normalize_database_name(database),
            )
            for value in absent_coordinates
        }
        unrecognized = [value for value, found in owner.items() if found.reason == "concept_not_found"]
        menu_gaps = [value for value, found in owner.items() if found.available]
        return AcquisitionResult(
            universe_path=None,
            provenance_path=None,
            selection=ConceptSelection(selected_concepts=[]),
            materialized_concepts=[],
            coverage=assess_coverage([], catalog),
            blocked=True,
            blocked_reason_code=(
                STUDY_COORDINATE_UNRECOGNIZED if unrecognized
                else PLANNING_MENU_MISSING_SUPPORTED_CONCEPT if menu_gaps
                else STUDY_COORDINATE_UNAVAILABLE
            ),
            missing_concepts=tuple(unrecognized or menu_gaps or absent_coordinates),
            note=(
                "The study's exposure or outcome is not on this source's planning "
                f"menu: {absent_coordinates}"
                + (f"; the source provides {menu_gaps}" if menu_gaps else "")
                + ". No model call was made and no patient data were read."
            ),
        )
    selection = DataFoundationAgent(llm).select_concepts(
        question=question,
        catalog=catalog,
        target_outcome=target_outcome,
        planning_context=plan_change_request.planner_context() if plan_change_request else "",
        retry=True,
    )
    if not selection.selection_succeeded:
        return AcquisitionResult(
            universe_path=None,
            provenance_path=None,
            selection=selection,
            materialized_concepts=[],
            coverage=selection.coverage or assess_coverage([], catalog),
            blocked=True,
            blocked_reason_code="concept_selection_failed",
            note="Metadata-only concept selection failed before Planner launch; no patient data were read.",
        )
    if plan_change_request is not None:
        # Widen only the schema menu, never the scientific execution roster.
        required_concepts = (*required_concepts, *plan_change_request.reference_concepts(set(catalog.ids())))
    # This catalog is the host's complete executable menu for planning, not a
    # partial user export. Ground ordinary clinical spellings through the
    # dictionary's unique aliases and discard any remaining model-only names.
    # Keeping those names as "missing data" made one optional hallucinated
    # covariate block the Planner before it could choose a supported design.
    # A malformed/empty selection still fails closed below.
    unavailable_model_concepts: list[str] = []
    if selection.selected_concepts:
        from easyicu.research_agent.concept_catalog import load_concept_catalog

        dictionary_catalog = load_concept_catalog(restrict_to=catalog.ids())
        alias_owners: Dict[str, list[str]] = {}
        for concept_id, aliases in dictionary_catalog.concept_aliases.items():
            if concept_id not in catalog.ids():
                continue
            for alias in aliases:
                normalized_alias = re.sub(r"\s+", " ", str(alias).strip()).casefold()
                if normalized_alias:
                    alias_owners.setdefault(normalized_alias, []).append(concept_id)
        available_ids = set(catalog.ids())
        grounded: list[str] = []
        for proposed in selection.selected_concepts:
            if proposed in available_ids:
                resolved = proposed
            else:
                owners = list(
                    dict.fromkeys(
                        alias_owners.get(
                            re.sub(r"\s+", " ", proposed.strip()).casefold(),
                            (),
                        )
                    )
                )
                resolved = owners[0] if len(owners) == 1 else ""
            if resolved:
                if resolved not in grounded:
                    grounded.append(resolved)
            else:
                unavailable_model_concepts.append(proposed)
        selection.selected_concepts = grounded
        selection.coverage = assess_coverage(grounded, catalog)
    # Patient grouping is not always present in a published research export.
    # Keep the owner-issued readmission coordinate (this stay follows an
    # earlier ICU stay; not the icu_readmission outcome) in the zero-row
    # planning schema when it exists so the Agent can propose a dependence
    # sensitivity without looking at patient values or asking the user to
    # discover fields.
    from easyicu.research_agent.planning.sensitivity_authority import NON_READMISSION_INDICATOR

    planning_required_concepts = (*required_concepts, NON_READMISSION_INDICATOR)
    resolvable_required = [
        value.strip()
        for value in planning_required_concepts
        if isinstance(value, str)
        and value.strip()
        and assess_coverage([value.strip()], catalog).sufficient
    ]
    # A concept the registry lists but this source cannot provide (a receipt
    # marks it unavailable for the database or export) is an optional model
    # pick like a hallucinated name: it leaves the menu and is recorded, it
    # does not block the Planner. Only a *required* concept -- the configured
    # outcome, exposure, covariates or an amendment's source requirement --
    # or an empty selection fails closed. Measured 2026-09-22 on the official
    # eICU demo: one unavailable optional pick (``icu_unit_type``) blocked the
    # whole run with a reason the browser could not name.
    unavailable_source_concepts = [
        concept
        for concept in selection.selected_concepts
        if concept not in resolvable_required
        and not assess_coverage([concept], catalog).sufficient
    ]
    if unavailable_source_concepts:
        unavailable_model_concepts.extend(unavailable_source_concepts)
        selection.selected_concepts = [
            concept
            for concept in selection.selected_concepts
            if concept not in unavailable_source_concepts
        ]
    selection.selected_concepts = list(
        dict.fromkeys(
            [
                *selection.selected_concepts,
                *resolvable_required,
            ]
        )
    )
    selection.coverage = assess_coverage(selection.selected_concepts, catalog)
    coverage = selection.coverage or assess_coverage(
        selection.selected_concepts,
        catalog,
    )
    selected = list(dict.fromkeys(coverage.available))
    required_missing = [
        value.strip()
        for value in planning_required_concepts
        if isinstance(value, str)
        and value.strip()
        and value.strip() != NON_READMISSION_INDICATOR
        and value.strip() not in resolvable_required
    ]
    # Unresolvable required concepts keep their historical handling here (the
    # scientific configuration owner validates them before this call); they are
    # named in the receipt so a block is diagnosable, not silently absorbed.
    # The study's exposure and outcome columns are different: the primary-
    # result gate requires a plan to bind them exactly, so a coordinate the
    # zero-row schema cannot carry fails every plan. Stop before the Planner.
    unavailable_coordinates = [
        value
        for value in dict.fromkeys(
            str(item or "").strip() for item in required_coordinates
        )
        if value and value not in selected and value not in carried_columns
    ]
    blocked_reason_code = (
        "no_available_concepts"
        if not selected or not coverage.sufficient
        else "required_concepts_unavailable"
        if unavailable_coordinates
        else ""
    )
    if blocked_reason_code:
        return AcquisitionResult(
            universe_path=None,
            provenance_path=None,
            selection=selection,
            materialized_concepts=[],
            coverage=coverage,
            blocked=True,
            blocked_reason_code=blocked_reason_code,
            missing_concepts=tuple(
                dict.fromkeys(
                    [*unavailable_coordinates, *required_missing, *coverage.missing]
                )
            ),
            note=(
                "Metadata-only concept selection failed before Planner launch; "
                "no patient data were read."
                + (
                    f" Missing required concepts: {required_missing}."
                    if required_missing
                    else ""
                )
            ),
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    universe_path = output_dir / "planner_catalog.parquet"
    normalized_database = normalize_database_name(database)
    # Demo releases share their family's ICU-stay identity (eicu_demo → eicu).
    # ``normalize_database_name`` keeps the suffix so source contracts can tell
    # them apart, but the identity registry is keyed by family only.
    database_id_columns = (
        ID_COLUMNS.get(normalized_database)
        or ID_COLUMNS.get(normalized_database.removesuffix("_demo"), [])
    )
    if not database_id_columns:
        raise ResearchPipelineRunError(
            "research_pipeline_planning_identity_unavailable",
            "EasyICU has no canonical ICU-stay identity for metadata-only "
            "planning on this database.",
            details={"database": normalized_database},
        )
    row_identity_column = (
        _demo_output_identity["output_identity_column"] if _demo_output_identity is not None
        else "stay_id" if native_metadata is not None else database_id_columns[0]
    )
    normalized_operationalized = _normalized_metadata_planning_operationalized_columns(
        operationalized_columns
    )
    replacement_row_identity = _metadata_only_patient_grouping_authority(
        patient_grouping
    )
    projected_patient_identity = (
        patient_grouping.output_identity_column
        if patient_grouping is not None
        and patient_grouping.output_identity_column != row_identity_column
        else None
    )
    planning_columns: Dict[str, Any] = {row_identity_column: pd.Series(dtype="int64")}
    if projected_patient_identity:
        # This is schema authority only. The private stay-to-patient mapping is
        # applied later by the governed materializer and no identifier values
        # cross the Planner boundary.
        planning_columns[projected_patient_identity] = pd.Series(dtype="string")
    planning_columns.update(
        {
            column: pd.Series(dtype="float64")
            for column in normalized_operationalized
            if column not in planning_columns
        }
    )
    planning_columns.update(
        {
            concept: pd.Series(dtype="float64")
            for concept in selected
            if concept not in planning_columns
        }
    )
    planning_catalog = pd.DataFrame(planning_columns)
    # A verified first-stay coordinate tells the reviewer the host will keep
    # one ICU stay per patient; only its digest crosses into the catalog.
    first_icu_stay_restriction = (
        {
            "schema_version": FIRST_ICU_STAY_RESTRICTION_SCHEMA,
            "coordinate_sha256": first_icu_stay.coordinate_sha256,
            "provider_visible_values": False,
        }
        if first_icu_stay is not None
        else None
    )
    hospital_first_restriction = None
    if first_icu_stay_per_hospitalization is not None:
        authority = first_icu_stay_per_hospitalization.authority_coordinates
        hospital_first_restriction = {
            "schema_version": "easyicu.first_icu_stay_per_hospitalization_restriction/1",
            "coordinate_sha256": first_icu_stay_per_hospitalization.coordinate_sha256,
            "provider_visible_values": False,
            **{key: authority[key] for key in (
                "selection_rule", "missing_hospitalization_policy",
                "invalid_or_duplicate_ordinal_policy", "unknown_unit_type_policy",
                "prior_unit_coverage_policy", "non_icu_unit_policy",
                "icu_unit_types", "non_icu_unit_types", "establishes_patient_independence",
            ) if key in authority},
        }
    stated_grouping: Dict[str, Any] = (
        {
            PATIENT_GROUPING_STATUS_KEY: patient_grouping_status[0],
            **(
                {PATIENT_GROUPING_AUTHORITY_ERROR_KEY: patient_grouping_status[1]}
                if patient_grouping_status[1] is not None
                else {}
            ),
        }
        if patient_grouping_status is not None
        else {}
    )
    planning_catalog.attrs["easyicu_planning_authority"] = {
        "kind": "metadata_only_planning_catalog",
        "patient_rows_read": False,
        **(
            {"replacement_row_identity": replacement_row_identity}
            if replacement_row_identity is not None
            else {}
        ),
        **(
            {"first_icu_stay_restriction": first_icu_stay_restriction}
            if first_icu_stay_restriction is not None
            else {}
        ),
        # What the source can provide, beside a context that binds no grouping
        # (run_patient_grouping.planning_patient_grouping_status); a status only.
        **stated_grouping,
        **(
            {CONCEPTS_WITHOUT_VALUES_KEY: list(without_values)}
            if without_values
            else {}
        ),
    }
    if hospital_first_restriction is not None:
        planning_catalog.attrs["easyicu_planning_authority"]["first_icu_stay_per_hospitalization_restriction"] = hospital_first_restriction
    planning_catalog.to_parquet(universe_path, index=False)
    provenance_path = output_dir / "planner_catalog_receipt.json"
    _write_json(
        provenance_path,
        {
            "schema_version": "easyicu.metadata-only-planning-catalog/1",
            "database": database,
            "catalog_source": catalog.source,
            "row_identity_column": row_identity_column,
            **({"demo_output_identity": dict(_demo_output_identity)} if _demo_output_identity is not None else {}),
            "patient_identity_column": projected_patient_identity,
            "operationalized_columns": list(normalized_operationalized),
            "replacement_row_identity": replacement_row_identity,
            **({"first_icu_stay_per_hospitalization_restriction": hospital_first_restriction}
               if hospital_first_restriction is not None else {}),
            **(
                {"first_icu_stay_restriction": first_icu_stay_restriction}
                if first_icu_stay_restriction is not None
                else {}
            ),
            **stated_grouping,
            "selected_concepts": selected,
            "unavailable_model_concepts": unavailable_model_concepts,
            **(
                {CONCEPTS_WITHOUT_VALUES_KEY: list(without_values)}
                if without_values
                else {}
            ),
            "selected_concepts_sha256": hashlib.sha256(
                json.dumps(
                    selected,
                    ensure_ascii=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest(),
            "patient_rows_read": False,
            "patient_rows_written": False,
            "observed_feasibility_claims": False,
            "execution_authorized": False,
            "planning_target_outcome": target_outcome,
            "planning_endpoint": (
                endpoint.model_dump(mode="json")
                if endpoint is not None and hasattr(endpoint, "model_dump")
                else None
            ),
        },
    )
    return AcquisitionResult(
        universe_path=universe_path,
        provenance_path=provenance_path,
        selection=selection,
        materialized_concepts=[],
        coverage=coverage,
        blocked=False,
        endpoint=endpoint,
        note=(
            "Metadata-only planning catalog; no patient rows were read and "
            "execution requires a separately prepared package."
        ),
    )


def _restore_metadata_only_planning_acquisition(
    *,
    database: str,
    export_path: str | Path | None = None,
    profile: _DevelopmentResumeAcquisition,
    output_dir: Path,
    endpoint: Any = None,
    patient_grouping: Optional[PatientGroupingBinding] = None,
    patient_grouping_status: Optional[tuple[str, Optional[str]]] = None,
    operationalized_columns: Sequence[str] = (),
    _demo_identity_study: Optional[Mapping[str, Any]] = None,
    _demo_identity_source: Any = None,
) -> Any:
    """Replay and restage one verified zero-row catalog without an LLM call.

    Each continuation owns a fresh immutable wrapper. Restaging the verified
    catalog and receipt into that wrapper lets a later budget-bounded
    continuation resume from this run as well, instead of losing acquisition
    authority after exactly one hop.
    """

    from easyicu.research_agent.acquisition.catalog import (
        assess_coverage,
    )
    from easyicu.research_agent.acquisition.foundation import (
        AcquisitionResult,
        ConceptSelection,
    )

    if (
        profile.kind != "metadata_only_planning_catalog"
        or profile.universe_path is None
        or profile.provenance_path is None
        or not profile.selected_concepts
        or not profile.universe_sha256
        or not profile.provenance_sha256
    ):
        raise ResearchPipelineRunError(
            "research_pipeline_development_resume_acquisition_invalid",
            "The Planner checkpoint has no restorable metadata-only catalog.",
        )
    catalog = _metadata_only_planning_catalog(database=database, export_path=export_path)
    coverage = assess_coverage(profile.selected_concepts, catalog)
    if not coverage.sufficient:
        raise ResearchPipelineRunError(
            "research_pipeline_development_resume_acquisition_authority_mismatch",
            "The prior Planner catalog is no longer available in the current "
            "database and selected-source metadata catalogs.",
        )
    try:
        universe_raw = profile.universe_path.read_bytes()
        provenance_raw = profile.provenance_path.read_bytes()
    except OSError as exc:
        raise ResearchPipelineRunError(
            "research_pipeline_development_resume_acquisition_unreadable",
            "The verified Planner catalog could not be restaged.",
        ) from exc
    if (
        hashlib.sha256(universe_raw).hexdigest() != profile.universe_sha256
        or hashlib.sha256(provenance_raw).hexdigest() != profile.provenance_sha256
    ):
        raise ResearchPipelineRunError(
            "research_pipeline_development_resume_acquisition_digest_mismatch",
            "The verified Planner catalog changed before it could be restaged.",
        )
    import pyarrow.parquet as pq

    receipt = _read_json(profile.provenance_path, {})
    schema_columns = set(pq.read_schema(profile.universe_path).names)
    _demo_output_identity = None
    if receipt.get("demo_output_identity") is not None:
        if _demo_identity_study is None:
            raise ValueError("demo_planning_output_identity_missing")
        _demo_output_identity = _verified_demo_planning_output_identity(
            study=_demo_identity_study, source_identity=_demo_identity_source,
            database=database, export_path=export_path,
        )
        if _demo_output_identity is None:
            raise ValueError("demo_planning_output_identity_missing")
    expected_patient_identity = (
        patient_grouping.output_identity_column
        if patient_grouping is not None
        else None
    )
    expected_replacement = _metadata_only_patient_grouping_authority(patient_grouping)
    expected_operationalized = _normalized_metadata_planning_operationalized_columns(
        operationalized_columns
    )
    if (
        (receipt.get("demo_output_identity") is not None
         and receipt.get("demo_output_identity") != _demo_output_identity)
        or (receipt.get("demo_output_identity") is not None and (
            receipt.get("row_identity_column") != _demo_output_identity["output_identity_column"]
            or _demo_output_identity["output_identity_column"] not in schema_columns
        ))
        or receipt.get("patient_identity_column") != expected_patient_identity
        or receipt.get("replacement_row_identity") != expected_replacement
        # A catalog written before the status existed states none.
        or receipt.get(PATIENT_GROUPING_STATUS_KEY)
        not in (None, (patient_grouping_status or (None,))[0])
        or tuple(receipt.get("operationalized_columns") or ())
        != expected_operationalized
        or (
            expected_patient_identity is not None
            and expected_patient_identity not in schema_columns
        )
        or any(column not in schema_columns for column in expected_operationalized)
    ):
        raise ResearchPipelineRunError(
            "research_pipeline_development_resume_identity_authority_mismatch",
            "The prior Planner catalog does not match the current patient "
            "grouping and operationalized planning schema.",
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    universe_path = output_dir / "planner_catalog.parquet"
    provenance_path = output_dir / "planner_catalog_receipt.json"
    universe_path.write_bytes(universe_raw)
    provenance_path.write_bytes(provenance_raw)
    selection = ConceptSelection(
        selected_concepts=list(profile.selected_concepts),
        rationale=(
            "Restored from the verified metadata-only Planner checkpoint catalog."
        ),
        coverage=coverage,
        selection_authority="host_exact",
    )
    return AcquisitionResult(
        universe_path=universe_path,
        provenance_path=provenance_path,
        selection=selection,
        materialized_concepts=[],
        coverage=coverage,
        blocked=False,
        endpoint=endpoint,
        note=(
            "Verified metadata-only Planner replay; no patient rows were read "
            "and execution remains unauthorized."
        ),
    )


def _resolve_materialized_primary_exposure(
    *,
    configured: Optional[str],
    source_concept: Optional[str],
    aggregation: Optional[str] = None,
    acquisition: Any,
) -> Optional[str]:
    """Resolve only an owner-issued materialized exposure coordinate."""

    if not configured:
        return None
    source = source_concept or configured
    if aggregation:
        operational = f"{source}_{aggregation}"
        materialized = set(getattr(acquisition, "materialized_columns", ()) or ())
        return operational if operational in materialized else None
    if configured == source:
        return (getattr(acquisition, "analysis_columns", {}) or {}).get(source)
    materialized = set(getattr(acquisition, "materialized_columns", ()) or ())
    return configured if configured in materialized else None


def _resolve_planner_proposed_primary_exposure(
    *, source_concept: str, acquisition: Any
) -> Optional[str]:
    """Choose one reviewable, executable representation for a Planner proposal.

    This is deliberately separate from ``_resolve_materialized_primary_exposure``:
    that function enforces an already user-approved aggregation. Here the user
    named the scientific concept in the question but asked EasyICU to propose
    the study design first. We therefore consult the case-neutral ICU
    aggregation policy, select the first representation the sealed materialized
    universe actually provides, and leave the choice inside the candidate Plan
    for human review. The StudyContext is not mutated.
    """

    from easyicu.research_agent.icu_rules import aggregation_rule_for
    from easyicu.research_agent.research_context.concept_hints import (
        classify_variable,
    )
    from easyicu.research_agent.schema import AggregationRule
    from easyicu.concept_output_sources import COMPOSITE_CONCEPT_OUTPUT_SOURCES

    analysis_columns = dict(getattr(acquisition, "analysis_columns", {}) or {})
    materialized = set(getattr(acquisition, "materialized_columns", ()) or ())

    suffixes = {
        AggregationRule.MEAN_MEDIAN: ("mean", "median"),
        AggregationRule.MEDIAN_ONLY: ("median",),
        AggregationRule.MAX_LAST: ("max", "last"),
        AggregationRule.FIRST_VALUE: ("first",),
        AggregationRule.SUM: ("sum",),
        AggregationRule.NONE: ("",),
        AggregationRule.ANY: ("mean", "median", "max", "last", "first"),
    }

    def resolve_output(output_concept: str) -> Optional[str]:
        direct = str(analysis_columns.get(output_concept) or "").strip()
        if direct:
            return direct if direct in materialized else None
        hint = classify_variable(output_concept, "float64")
        ordered_rules = list(
            dict.fromkeys(
                [
                    hint.aggregation_default,
                    *aggregation_rule_for(hint.role, hint.kind),
                ]
            )
        )
        for rule in ordered_rules:
            for suffix in suffixes.get(rule, ()):
                candidate = (
                    output_concept
                    if not suffix
                    else f"{output_concept}_{suffix}"
                )
                if candidate in materialized:
                    return candidate
        return None

    direct = resolve_output(source_concept)
    if direct:
        return direct

    # Composite loaders can expose a public output whose name differs from
    # the user-facing source concept (for example, one source can publish a
    # versioned clinical definition).  Bind only through the declarative
    # concept owner and only when the materialized universe proves exactly one
    # executable candidate; ambiguous multi-output loaders remain fail-closed.
    composite_candidates = {
        resolved
        for output_concept, declared_source in COMPOSITE_CONCEPT_OUTPUT_SOURCES.items()
        if declared_source == source_concept
        if (resolved := resolve_output(output_concept))
    }
    return next(iter(composite_candidates)) if len(composite_candidates) == 1 else None


def _resolve_materialized_target_outcome(
    *, source_concept: str, acquisition: Any
) -> Optional[str]:
    """Resolve a concept-level outcome to its owner-issued cohort column.

    Event-status concepts such as ``death`` are normalized by the data
    foundation to a stable stay-level coordinate such as ``death_max``.  The
    Research Agent must receive that materialized coordinate rather than the
    pre-materialization concept id; otherwise cohort validation incorrectly
    reports that a present outcome is missing.
    """

    analysis_columns = dict(getattr(acquisition, "analysis_columns", {}) or {})
    materialized = set(getattr(acquisition, "materialized_columns", ()) or ())
    resolved = str(analysis_columns.get(source_concept) or "").strip()
    if resolved:
        return resolved if resolved in materialized else None
    return source_concept if source_concept in materialized else None


def _resolve_materialized_outcome_columns(
    *,
    source_concepts: Sequence[str],
    acquisition: Any,
) -> tuple[str, ...]:
    """Resolve every reviewed outcome through the data-foundation owner.

    A candidate plan can legitimately contain more than its primary endpoint.
    Preserve that complete reviewed roster when patient data are materialized;
    silently falling back to only ``target_outcome`` changes the question
    before the package-bound Planner sees it.
    """

    resolved: list[str] = []
    missing: list[str] = []
    for source_concept in source_concepts:
        column = _resolve_materialized_target_outcome(
            source_concept=str(source_concept),
            acquisition=acquisition,
        )
        if column:
            if column not in resolved:
                resolved.append(column)
        else:
            missing.append(str(source_concept))
    if missing:
        raise ResearchPipelineRunError(
            "research_pipeline_plan_outcome_materialization_unavailable",
            "A reviewed candidate-plan outcome is unavailable in the materialized cohort.",
            details={
                "missing_source_concepts": missing,
                "available_analysis_columns": dict(
                    getattr(acquisition, "analysis_columns", {}) or {}
                ),
            },
        )
    return tuple(resolved)


def _resolve_planning_outcome_columns(
    *, source_concepts: Sequence[str], acquisition: Any
) -> tuple[str, ...]:
    """Bind intent to a zero-row catalog, not to patient-data availability."""

    selected = set(acquisition.selection.selected_concepts)
    requested = tuple(dict.fromkeys(source_concepts))
    if not set(requested).issubset(selected):
        raise ResearchPipelineRunError(
            "research_pipeline_plan_outcome_catalog_unavailable",
            "An explicitly requested outcome is absent from the planning catalog.",
            details={"missing_source_concepts": sorted(set(requested) - selected)},
        )
    return requested


def _compile_data_constraints(constraints: Mapping[str, Any]) -> str:
    """Serialize the study's data constraints without silent key loss.

    Returns the complete JSON or fails closed. A study whose constraints do
    not fit is a configuration the user must shorten; neither list elision
    nor text truncation may change the population handed to the Research Agent.
    """

    payload = json.dumps(constraints, ensure_ascii=False, sort_keys=True)
    if len(payload) <= _MAX_DATA_CONSTRAINTS_CHARS:
        return payload
    raise ResearchPipelineRunError(
        "research_pipeline_data_constraints_too_large",
        "The configured study constraints are too large to transport to the "
        "Research Agent without dropping part of them. Shorten the longest "
        "cohort text fields and retry.",
        details={
            "field": "data_constraints",
            "limit_chars": _MAX_DATA_CONSTRAINTS_CHARS,
            "serialized_chars": len(payload),
            "section_chars": {
                str(key): len(json.dumps(value, ensure_ascii=False, sort_keys=True))
                for key, value in constraints.items()
            },
        },
    )


def _study_concept_cohort_window(study: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The window a concept-derived study population is decided by, or ``None``.

    It is the window an export of this study records
    (``cohort_execution.concept_cohort_window``): a stay enters on a positive
    concept row at or before ``window_end_hours`` after ICU admission.  A
    cohort Data Extraction cannot compile has none here; extraction refuses it
    with its own reason.
    """

    try:
        execution = dataio.export_cohort_execution(compile_study_cohort(study))
    except dataio.ExportCohortError:
        return None
    window = execution["concept_cohort_window"]
    if window is None:
        return None
    return {
        "definition": str(window["definition"]),
        "window_end_hours": int(window["window_end_hours"]),
    }


def _research_user_preferences(
    study: Mapping[str, Any],
    *,
    patient_grouping: Optional[PatientGroupingBinding] = None,
    cohort_study: Optional[Mapping[str, Any]] = None,
    source_selection_basis: Optional[SelectionBasis] = None,
    event_time_semantics: Optional[Mapping[str, str]] = None,
    source_selection_report: Optional[Mapping[str, Any]] = None,
    source_identity: Optional[Mapping[str, str]] = None,
    host_applied_verified: bool = False,
    question_named_concepts: Sequence[Mapping[str, Any]] = (),
    question_substance_forms: Sequence[Mapping[str, Any]] = (),
    exposure_decisions: Sequence[Mapping[str, Any]] = (),
) -> Dict[str, Any]:
    """Compile StudyContext into the existing strict preference contract.

    ``cohort_study`` is the StudyContext whose cohort the bound export was
    extracted for and the launch compared it with: the study before the
    neutral materialization scope fills an absent ``time_window``.  A
    concept-derived population is selected by that study's window, never by
    the neutral one.  ``source_selection_basis`` says how the host knows the
    selection that produced the bound export's rows
    (``bound_export_selection_basis``); ``data_constraints.source_selection``
    carries it, with the declared criteria the host applies itself.
    ``source_selection_report`` is the export's own count of the stays its
    selection kept (``bound_export_selection_report``); the record carries it
    as ``export_report`` only when the selection is recorded, since only then
    do its counts describe this study's rows.
    ``event_time_semantics`` is what each event time the bound export issues
    is, as its producer labels it (``bound_export_event_time_semantics``);
    ``data_constraints.event_time_semantics`` carries it, empty when the
    export labels none.
    ``source_identity`` is the selected registration frozen by launch
    preparation, including only its recorded release coordinates. The context
    builder copies it into cohort provenance before the run seals its evidence.
    """

    preferences: Dict[str, Any] = {}
    purpose = _clean_text(study.get("purpose"), 1_200)
    analysis_goal = _clean_text(study.get("analysis_goal"), 1_200)
    comparator = _clean_text(study.get("comparator"), 800)
    if purpose:
        preferences["extra_notes"] = purpose
    if analysis_goal:
        preferences["must_have_outputs"] = analysis_goal
    if comparator:
        # A comparator is the estimand's contrast, not a request for subgroup
        # analyses. Filed as `subgroup_sensitivity` it reached the Planner as
        # "Include subgroup/sensitivity requests: <comparator>"
        # (`skills.py::_preference_rationale_note`), turning a stated reference
        # group into extra analyses nobody asked for. The inbound contract has
        # no comparator field -- the contrast belongs to the Planner's own
        # `PlannedModelRequirement.exposure_reference_level` -- so it travels as
        # a declared statement the Planner may honour, not as an instruction.
        preferences["extra_notes"] = "\n".join(
            part
            for part in (
                preferences.get("extra_notes"),
                f"Comparator stated by the researcher: {comparator}",
            )
            if part
        )
    analysis_design = resolve_study_analysis_design(study)
    confirmations = study.get("confirmations")
    if (
        isinstance(confirmations, Mapping)
        and confirmations.get("plan_timing_descriptive_only") is True
    ):
        # Scope was resolved by the same owner used by execution above. A
        # descriptive confirmation never silently replaces an explicit model.
        # This choice also declines a time-aligned association estimand.  Make
        # that boundary explicit in the existing timing/design authority so a
        # Planner cannot describe a landmark population while compiling only
        # an unconditional descriptive distribution.
        preferences["timing_and_design"] = json.dumps(
            {
                "analysis_scope": "descriptive_distribution_only",
                "association_timing": "not_authorized",
                "landmark": "not_authorized",
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    analysis_family = _clean_text(analysis_design.get("analysis_family"), 80)
    if analysis_family:
        from easyicu.research_agent.planning.analysis_types import (
            canonical_analysis_family,
        )

        if canonical_analysis_family(analysis_family) != analysis_family:
            raise ResearchPipelineRunError(
                "research_pipeline_analysis_family_invalid",
                "The typed StudyContext analysis family is not a canonical Research Agent family.",
                details={"field": "analysis_design.analysis_family"},
            )
        # ResearchContext already owns a typed family coordinate. Populate it
        # from the typed StudyContext instead of asking free-text
        # keyword inference to reinterpret a descriptive risk contrast.
        preferences["inferred_analysis_family"] = analysis_family
    covariates = _configured_covariates(study)
    selection = _configured_covariate_selection(study)
    if selection == "exact":
        # An exact roster is owned either by an explicit user decision or by a
        # complete Agent Plan compiled for whole-plan review. Preserve that
        # owner instead of collapsing both paths into fabricated user consent.
        preferences["covariates"] = list(covariates)
        preferences["covariate_selection"] = "exact"
        if study.get("covariate_authority") is not None:
            # A question-stated roster is user-authored in the sealed Agent
            # schema. StudyContext retains its more specific provenance.
            authority = study.get("covariate_authority")
            preferences["covariate_authority"] = "user" if authority == "researcher_stated" else authority
        preferences["covariate_rationales"] = dict(
            study.get("covariate_rationales") or {}
        )
        preferences["covariate_temporal_roles"] = dict(
            study.get("covariate_temporal_roles") or {}
        )
        preferences["covariate_operationalizations"] = dict(
            study.get("covariate_operationalizations") or {}
        )
    elif covariates:
        preferences["covariates"] = list(covariates)

    from easyicu.webserver.skill_setup import skill_planning_constraints
    from easyicu.webserver.mention_setup import mention_planning_constraints

    constraints: Dict[str, Any] = skill_planning_constraints(study)
    constraints.update(mention_planning_constraints(study))
    candidate_outcome = _clean_text(study.get("outcome"), 500)
    executable = study.get("execution_concepts")
    executable_outcome = executable.get("outcome") if isinstance(executable, Mapping) else None
    confirmed_scope = study.get("confirmed_outcome_scope")
    if isinstance(confirmed_scope, Mapping) and executable_outcome and confirmed_scope.get("concept") == executable_outcome:
        constraints["confirmed_outcome_scope"] = dict(confirmed_scope)
    if candidate_outcome and not executable_outcome:
        # A user-facing research label remains useful for searching prior art
        # when no source-backed executable outcome column exists. This is not
        # a concept mapping, endpoint binding, or permission to analyze data.
        constraints["candidate_outcome_for_literature"] = {
            "label": candidate_outcome,
            "origin": "study_context.outcome",
            "source_binding": "unverified",
        }
    if source_identity is not None:
        constraints["source_identity"] = dict(source_identity)
    from easyicu.research_agent.planning.adjustment_authority import (
        COVARIATE_OPERATIONALIZATION_OMISSIONS,
    )
    from easyicu.webserver.study_scientific_configuration import ScientificConfiguration

    omissions = study.get(COVARIATE_OPERATIONALIZATION_OMISSIONS)
    if omissions:
        constraints[COVARIATE_OPERATIONALIZATION_OMISSIONS] = dict(omissions)
    for field, statements in (
        ("stated_adjustments", ScientificConfiguration.inspect(study).effective_stated_adjustments()),
        ("stated_subgroups", study.get("stated_subgroups")),
    ):
        if statements:
            from easyicu.webserver.research_launch_scientific import (
                _stated_reading,
                checked_stated_variables,
            )

            # Recheck against the bound source, including studies saved before
            # source selection. Both metadata and prepared runs use this compiler.
            constraints[field] = checked_stated_variables(
                [_stated_reading(item) for item in statements],
                question=str(study.get("question") or ""),
                source=study.get("data_source") or {},
                recheck=True,
            )
    cohort = study.get("cohort")
    if isinstance(cohort, Mapping) and cohort:
        constraints["cohort"] = dict(cohort)
        # This is the same host owner that decides whether extraction applies
        # ICD filtering. No text or model-proposed code is treated as a choice.
        if primary_cohort.icd_source_proof_required(cohort):
            constraints["host_icd_source_proof_required"] = True
    concept_window = _study_concept_cohort_window(
        cohort_study if cohort_study is not None else study
    )
    if concept_window is not None:
        # Planning refuses a plan whose time zero comes before this window ends.
        constraints["concept_cohort_window"] = concept_window
    if source_selection_basis is not None:
        # How the host knows what selected the bound export's rows, and which
        # declared criteria the host applies itself.  Without it, a context
        # that declares none cannot tell an export that selected no one from
        # one whose selection is not known, or from a package that declares
        # itself the study's cohort.
        constraints["source_selection"] = {
            "basis": source_selection_basis,
            "host_applied": (_host_applied_criteria(
                cohort_study if cohort_study is not None else study
            ) if host_applied_verified else []),
        }
        if (
            source_selection_basis == "export_contract"
            and source_selection_report is not None
        ):
            constraints["source_selection"]["export_report"] = dict(
                source_selection_report
            )
    if event_time_semantics is not None:
        # What the bound export's death time is (a recorded time, a date, a
        # proxy or none): a prediction's risk set reads deaths before its
        # prediction time only by a time recorded to the hour.
        constraints["event_time_semantics"] = dict(event_time_semantics)
    if isinstance(confirmations, Mapping) and confirmations:
        constraints["confirmations"] = dict(confirmations)
    if analysis_design:
        constraints["analysis_design"] = dict(analysis_design)
        if analysis_design.get("analysis_family") and study.get("data_source"):
            from .research_capability_scope import study_requirements

            constraints["database_study_requirements"] = study.get("_database_study_requirements") or study_requirements(
                study, family=analysis_design["analysis_family"], question=str(study.get("question") or ""),
            ).model_dump(mode="json")
    if patient_grouping is not None:
        coordinates = dict(patient_grouping.authority_coordinates)
        constraints["verified_patient_grouping"] = {
            "coordinate": patient_grouping.output_identity_column,
            "group_derivation": "prefix_before_:s",
            "authority_ref": coordinates.get("authority_ref"),
            "mapping_sha256": patient_grouping.mapping_sha256,
            "provider_visible_values": False,
        }
    time_window = study.get("time_window")
    if isinstance(time_window, Mapping) and time_window:
        # StudyContext.time_window is owned by the Web materialization
        # contract.  It bounds the physical feature extraction coordinate; it
        # is not the phenotype's clinical definition anchor or the outcome
        # follow-up horizon.  Keep it in data constraints so the Research
        # Agent can audit the executed window without interpreting its ICU-
        # admission anchor as the study's clinical time zero.
        constraints["materialization_window"] = {
            "role": "outer_observation_window",
            **dict(time_window),
        }
    from .research_launch_population import stated_population_constraints

    if stated_conditions := stated_population_constraints(study):
        # The recorded conditions the question restricts its patients to: the
        # plan applies or lists each, else the host states it (S1757).
        constraints["stated_population_conditions"] = stated_conditions
    if question_named_concepts:
        # The concepts the question names (the planning coordinates' reading):
        # the plan states what the question asks of each, or the review says
        # it does not.
        constraints["question_named_concepts"] = [
            {"concepts": list(item["concepts"]), "evidence": str(item["evidence"])}
            for item in question_named_concepts
        ]
    if exposure_decisions:
        # The researcher's answers to an exposure-arrangement choice (B29):
        # the plan is judged on them instead of asking again.
        constraints[EXPOSURE_DECISIONS_KEY] = [dict(item) for item in exposure_decisions]
    if question_substance_forms:
        # A substance the question names as given or as measured: a plan that
        # reads it in the other form stops (planning.question_interpretation).
        constraints[QUESTION_SUBSTANCE_FORMS_KEY] = [
            {
                "concepts": list(item["concepts"]),
                "form": str(item["form"]),
                "other": list(item["other"]),
                "evidence": str(item["evidence"]),
            }
            for item in question_substance_forms
        ]
    if study.get("quick_answer_handoff"):
        constraints["quick_answer_handoff"] = study["quick_answer_handoff"]
    if constraints:
        preferences["data_constraints"] = _compile_data_constraints(constraints)
    sensitivity_specs = _configured_sensitivity_specs(study)
    if sensitivity_specs:
        preferences["sensitivity_specs"] = [
            spec.model_dump(mode="json") for spec in sensitivity_specs
        ]
        landmarks = {
            float(spec.landmark_hours)
            for spec in sensitivity_specs
            if spec.strategy == "landmark" and spec.landmark_hours is not None
        }
        if len(landmarks) > 1:
            raise ResearchPipelineRunError(
                "research_pipeline_landmark_authority_ambiguous",
                "The configured sensitivities declare more than one landmark origin.",
                details={
                    "field": "sensitivity_specs",
                    "landmark_hours": sorted(landmarks),
                },
            )
        if landmarks:
            preferences["landmark_hours"] = next(iter(landmarks))
    return preferences


def _declared_time_windows(
    window: tuple[float, float], study: Mapping[str, Any]
) -> List[TimeWindow]:
    """Declare the materialized window as the study's analysis window.

    ``pipeline.run`` accepts ``time_windows`` and the outbound Planner contract
    publishes it as a first-class list, but the Web caller never sent one. With
    none supplied the context builder falls back to
    ``inferred_windows or default_time_windows()`` -- a generic roster whose
    third entry is ``full_stay`` 0-720h. So a study materialized to the opening
    24 hours offered the Planner a whole-stay window the data cannot support,
    while the researcher's own confirmed window was dropped.

    The tuple passed here is the same one that bounded materialization, so the
    plan cannot name a window the cohort does not carry. ``_cohort_window`` has
    already fail-closed on a missing duration and on any anchor the materializer
    cannot honour, which is what lets the anchor be stated as ICU admission.
    """

    start, end = float(window[0]), float(window[1])
    raw = study.get("time_window")
    stated = raw if isinstance(raw, Mapping) else {}
    label = _clean_text(stated.get("label"), 120)
    return [
        TimeWindow(
            name=label or f"icu_admission_0_{end:g}h",
            anchor="icu_admission",
            start_hours=start,
            end_hours=end,
            rationale=(
                "Outer feature-materialization window bound by the host before "
                "this run; the cohort carries no observation outside it."
            ),
        )
    ]


def _diagnosis_filter_applies(cohort: Mapping[str, Any]) -> bool:
    """Will the export actually run a diagnosis filter for this cohort?

    Ask the primary-cohort owner instead of restating what the conversation
    happened to type. ``primary_cohort.normalize_execution_cohort`` decides what
    counts as an executable diagnosis predicate -- it treats a structured
    include/exclude list as one in its own right, and it refuses a cohort it
    cannot execute at all (an ``icd`` preset carrying no tokens, an unsupported
    preset). Reading the owner keeps this declaration true whichever way that
    rule moves.

    What it prevents: declaring a criterion no row was ever measured against.
    The cohort ledger draws its exclusion stage from this declaration, so an
    unexecutable filter would surface in the write-up as a stage that ran --
    the same unearned claim the idea handoff used to make about an adult cohort
    nobody had chosen.
    """

    try:
        contract = dataio.normalize_export_cohort_contract(cohort)
    except Exception:  # noqa: BLE001 - an unverifiable filter is declared as none
        return False
    return bool(contract.get("icd_enabled"))


def _diagnosis_criteria(
    cohort: Mapping[str, Any], keys: tuple[str, ...], prefix: str
) -> List[str]:
    """Declare one diagnosis criterion, in the same precedence the export uses.

    ``dataio`` reads ``icd_include or include_diagnoses`` (and the exclusion
    mirror); the researcher's own wording is kept rather than the expanded token
    roster, because a stated range is what they would recognise in the write-up.

    The declaration is bounded by the same roster the export executes rather
    than by a separate literal. A private cap of 20 declared 20 of 35 stated
    criteria while 39 codes actually ran, and the cohort ledger and the
    manuscript's inclusion criteria both read this declaration -- so the
    write-up stated a narrower cohort than the one that was analysed. If a
    roster is ever still trimmed here, the declaration says so instead of
    ending silently.
    """

    if not _diagnosis_filter_applies(cohort):
        return []
    for key in keys:
        values = cohort.get(key)
        if isinstance(values, str):
            values = [part for part in values.replace(";", ",").split(",")]
        if not isinstance(values, list):
            continue
        clean = [_clean_text(item, 120) for item in values]
        clean = [item for item in clean if item]
        if not clean:
            continue
        shown = clean[: primary_cohort.MAX_DIAGNOSIS_TOKENS]
        undeclared = len(clean) - len(shown)
        stated = ", ".join(shown)
        if undeclared:
            stated += f" (+{undeclared} further stated criteria not declared)"
        return [f"{prefix}: {stated}"]
    return []


def _inclusion_criteria(
    study: Mapping[str, Any], *, export_recorded: bool = True
) -> List[str]:
    """Compile only the criteria that say who ENTERS the cohort.

    Everything the researcher set used to arrive here, exclusions included:
    ``exclude_diagnoses`` was sent as "exclude diagnoses: ..." inside the
    inclusion list, and a readmission exclusion as "first eligible ICU stay per
    patient". The ResearchContext has carried an ``exclusion_criteria`` field
    the whole time -- the CLI fills it from ``--exclusion`` and the outbound
    Planner context publishes it as ``exclusion_contract`` -- so the Web caller
    was the only consumer that had no exclusion channel. Across 52 recorded
    plans not one carried a single exclusion predicate, and a cohort-flow
    figure cannot draw an exclusion stage that was never declared as one.

    Each criterion is a typed field that Data Extraction executes, so the
    study's export already applies it. The study's own wording (``review``,
    ``label``) is not one: nothing executes prose, and the Planner reads these
    criteria as already applied to its input rows. A study whose cohort read
    "Adults with septic shock" therefore kept every stay of an all-ICU export,
    under a cohort named for the population it never selected. The wording
    still reaches the Planner, in ``data_constraints.cohort``, as a population
    its predicates apply.

    Each field is declared as Data Extraction executes it
    (``primary_cohort.normalize_execution_cohort``), not as the raw field
    reads: a legacy ``adult_first`` preset executes an adult age bound with
    no age field set, and an age bound of 0 or 100 executes none.  Only an
    export whose manifest records the contract it was extracted for
    (``bound_export_selection_basis`` is ``export_contract``) is known to
    have applied them.
    For any other package (``export_recorded`` false) nothing is declared:
    the typed bounds reach the Planner only in ``data_constraints.cohort``,
    where a family template re-applies them and a progressive plan applies
    them through its predicates.
    """

    raw = study.get("cohort")
    cohort = raw if isinstance(raw, Mapping) else {}
    executed = _executed_cohort(cohort)
    if not export_recorded or executed is None:
        return []
    rows: List[str] = []
    age_min = executed["age_min"] if executed["age_min"] > 0 else None
    age_max = executed["age_max"] if executed["age_max"] < 100 else None
    if age_min is not None or age_max is not None:
        rows.append(
            f"age range: {age_min if age_min is not None else '*'} to {age_max if age_max is not None else '*'}"
        )
    minimum_los = executed["min_icu_los_hours"]
    if minimum_los > 0:
        rows.append(f"minimum ICU length of stay: {minimum_los} hours")
    rows.extend(
        _diagnosis_criteria(
            cohort, ("icd_include", "include_diagnoses"), "include diagnoses"
        )
    )
    return rows[:32]


def _exclusion_criteria(
    study: Mapping[str, Any], *, export_recorded: bool = True
) -> List[str]:
    """Compile the criteria that say who is REMOVED from the cohort.

    Compile the host's requested first-ICU-stay restriction and the diagnosis
    exclusions the export records. The caller must establish whether the host
    restriction was actually applied before declaring it as an input contract.
    ``exclusion_statement`` is the study's own wording of a removal.
    It has its own slot because the conversation often writes the cohort as
    one free-text ``review`` blob, where a removal ("excluding stays that ended
    before the landmark") would read as an inclusion. Like the rest of the
    wording it reaches the Planner in ``data_constraints.cohort``, as a removal
    the plan applies, not one the input rows already reflect.

    ``primary_cohort.first_icu_stay_only`` identifies the requested host rule
    (including the legacy ``adult_first`` preset). The diagnosis exclusions
    are declared only for an export that records its extraction contract
    (see ``_inclusion_criteria``).
    """

    raw = study.get("cohort")
    cohort = raw if isinstance(raw, Mapping) else {}
    rows: List[str] = list(_host_applied_criteria(study))
    if export_recorded:
        rows.extend(
            _diagnosis_criteria(
                cohort, ("icd_exclude", "exclude_diagnoses"), "exclude diagnoses"
            )
        )
    return rows[:32]


#: The requested exclusion; materialization evidence governs whether it can
#: be declared as already applied in the context.
_FIRST_ICU_STAY_EXCLUSION = (
    "each patient's later ICU stays across the bound source"
)


def _host_applied_criteria(study: Mapping[str, Any]) -> List[str]:
    """The criteria requested for host selection, regardless of the export.

    These strings identify the host-owned rules; they are not evidence that
    the rules were applied. The caller checks materialization separately.
    """

    raw = study.get("cohort")
    cohort = raw if isinstance(raw, Mapping) else {}
    try:
        executed = primary_cohort.normalize_execution_cohort(cohort)
        if primary_cohort.first_icu_stay_only(executed):
            return [_FIRST_ICU_STAY_EXCLUSION]
        first_per_hospitalization = (
            primary_cohort.first_icu_stay_per_hospitalization_only(executed)
        )
    except primary_cohort.PrimaryCohortContractError:
        # Diagnostics declare nothing; execution admission owns the refusal.
        return []
    if first_per_hospitalization:
        return [
            "later ICU stays within each hospitalization; non-ICU units and stays with "
            "unverifiable hospitalization identity, unit order, type or preceding "
            "unit history; repeated patients across hospitalizations remain possible"
        ]
    return []


def _executed_cohort(cohort: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The cohort as Data Extraction executes it, or ``None`` when it cannot.

    A cohort extraction cannot execute is refused at launch with its own
    reason; here, like an unverifiable diagnosis filter, it declares nothing.
    """

    try:
        return primary_cohort.normalize_execution_cohort(dict(cohort))
    except primary_cohort.PrimaryCohortContractError:
        return None


def _verified_first_icu_stay_or_none(study: Mapping[str, Any]) -> Any:
    """The verified coordinate of a first-stay study, or ``None`` without refusing.

    A candidate plan may still be proposed on a source that cannot prove each
    patient's first stay; the launch refuses the restriction later.
    """

    try:
        return _first_icu_stay_for_cohort(study)
    except ResearchPipelineRunError:
        return None


def _verified_hospital_first_stay_or_none(study: Mapping[str, Any]) -> Any:
    try:
        return _first_icu_stay_per_hospitalization_for_cohort(study)
    except ResearchPipelineRunError:
        return None


def _require_first_icu_stay_materialized(acquisition: Any, binding: Any, *, per_hospitalization: bool = False) -> None:
    """Refuse a universe whose provenance does not carry the bound restriction."""

    try:
        provenance = json.loads(
            Path(acquisition.provenance_path).read_text(encoding="utf-8")
        )
    except (TypeError, OSError, UnicodeDecodeError, json.JSONDecodeError):
        provenance = {}
    restriction = (
        provenance.get("first_icu_stay_per_hospitalization_restriction" if per_hospitalization else "first_icu_stay_restriction")
        if isinstance(provenance, Mapping)
        else None
    )
    if (
        not isinstance(restriction, Mapping)
        or restriction.get("coordinate_sha256") != binding.coordinate_sha256
        or (per_hospitalization and restriction.get("schema_version") != "easyicu.first_icu_stay_per_hospitalization_restriction/1")
    ):
        raise ResearchPipelineRunError(
            "research_pipeline_first_stay_restriction_not_materialized",
            "The prepared universe does not carry the verified first ICU stay restriction.",
            details={"field": "cohort.first_icu_stay_per_hospitalization" if per_hospitalization else "cohort.exclude_readmissions"},
        )


def research_context_declarations(
    scientific: PreparedScientificLaunch, *, export_path: str,
    source_identity: Optional[Mapping[str, str]] = None,
    acquisition: Any = None,
    exposure_decisions: Sequence[Mapping[str, Any]] = (),
) -> Dict[str, Any]:
    """What a run declares on its research context besides its rows and coordinates.

    The criteria as the bound export executed them, the window the run
    materialized, the patient grouping, the study's preferences and its goal.
    A run passes them to the pipeline; the host's compile for a target trial's
    card builds its context with the same (:func:`target_trial_research_context`).
    """

    study = scientific.study
    patient_grouping = scientific.patient_grouping
    selection_basis = bound_export_selection_basis(study, export_path)
    recorded = selection_basis == "export_contract"
    from easyicu.webserver.run_population_proof import verified_first_stay_applied

    host_applied_verified = verified_first_stay_applied(
        scientific, acquisition, export_path=export_path, source_identity=source_identity,
    )
    exclusions = _exclusion_criteria(study, export_recorded=recorded)
    if not host_applied_verified:
        # The requested first-stay rule remains in the study's typed cohort and
        # wording below. An export's selection receipt does not prove that the
        # host actually materialized this separately bound restriction.
        host_criteria = set(_host_applied_criteria(study))
        exclusions = [criterion for criterion in exclusions if criterion not in host_criteria]
    return {
        "cohort_name": f"web_{_slug(study.get('id'))}",
        "inclusion_criteria": _inclusion_criteria(study, export_recorded=recorded),
        "exclusion_criteria": exclusions,
        # The scope the run materialized under names its window.
        "time_windows": _declared_time_windows(
            scientific.cohort_window, scientific.materialization_study
        ),
        "id_columns": (
            [patient_grouping.output_identity_column]
            if patient_grouping is not None
            else None
        ),
        # The identity column's description is agent guidance by contract;
        # reader-label projections skip row identities
        # (``reporting.manuscript_labels``), so it never reaches a figure,
        # table, or manuscript label.
        "concept_descriptions": (
            {
                patient_grouping.output_identity_column: (
                    "Host-verified unique ICU-stay identity. Derive the "
                    "patient cluster only from the prefix before ':s'; "
                    "never report identifier values."
                )
            }
            if patient_grouping is not None
            else None
        ),
        "user_preferences": _research_user_preferences(
            scientific.materialization_study,
            patient_grouping=patient_grouping,
            cohort_study=study,
            source_selection_basis=selection_basis,
            event_time_semantics=bound_export_event_time_semantics(export_path),
            source_selection_report=bound_export_selection_report(export_path),
            source_identity=source_identity,
            host_applied_verified=host_applied_verified,
            question_named_concepts=(
                scientific.metadata_planning_coordinates.get("question_named_concepts")
                or ()
            ),
            question_substance_forms=(
                scientific.metadata_planning_coordinates.get("question_substance_forms")
                or ()
            ),
            exposure_decisions=exposure_decisions,
        ),
        "notes": _clean_text(study.get("analysis_goal"), 1_200) or None,
    }


def acquire_target_trial_universe(
    scientific: PreparedScientificLaunch,
    *,
    export_path: str,
    llm: Any,
    output_dir: Path,
) -> Any:
    """Acquire what the study's target trial reads, for its run or its card's compile.

    Every concept is the host's; covariates are summarized over ``[0, T0)``
    and the treatment's onsets read over ``[0, T0 + G)``
    (``TargetTrialLaunchInputs``).  A first ICU stay the study binds must be
    on the universe, as for any run.
    """

    from easyicu.research_agent.acquisition.foundation import (
        acquire_universe_for_question,
    )

    inputs = scientific.target_trial_inputs
    if inputs is None:
        raise ValueError("the launch prepared no target trial")
    acquisition = acquire_universe_for_question(
        export_dir=Path(export_path).expanduser(),
        question=scientific.question,
        llm=llm,
        output_dir=output_dir,
        stem="web_research_universe",
        **inputs.acquisition_arguments(
            database=scientific.database,
            patient_grouping=scientific.patient_grouping,
        ),
    )
    first_icu_stay = inputs.foundation_profile.get("first_icu_stay")
    if first_icu_stay is not None and not acquisition.blocked:
        _require_first_icu_stay_materialized(acquisition, first_icu_stay)
    return acquisition


def target_trial_run_coordinates(
    scientific: PreparedScientificLaunch, acquisition: Any
) -> Dict[str, Any]:
    """The coordinates a run of the study's approved trial names on its context.

    The trial's event, as the acquisition materialized it, is the outcome and
    the only one.  The run names no endpoint or exposure of its own: the
    signed suite binds its time-to-event endpoint, and the treatment is a
    strategy the suite emulates, not a column.
    """

    inputs = scientific.target_trial_inputs
    if inputs is None:
        raise ValueError("the launch prepared no target trial")
    target = _resolve_materialized_target_outcome(
        source_concept=inputs.target_outcome, acquisition=acquisition
    )
    if not target:
        raise ResearchPipelineRunError(
            "research_pipeline_target_outcome_materialization_unavailable",
            "The trial's outcome is not available as a verified analysis column "
            "in the materialized cohort.",
            details={
                "concept_id": inputs.target_outcome,
                "available_analysis_columns": dict(
                    getattr(acquisition, "analysis_columns", {}) or {}
                ),
            },
        )
    return {
        "target_outcome": target,
        "outcome_columns": (target,),
        "endpoint": None,
        "primary_exposure": None,
    }


def target_trial_research_context(
    scientific: PreparedScientificLaunch,
    acquisition: Any,
    *,
    export_path: str,
    endpoint: Any,
) -> Any:
    """The research context a run of the study's trial builds on ``acquisition``.

    The pipeline builds it from what the run passes
    (:func:`research_context_declarations`, :func:`target_trial_run_coordinates`)
    once the signed suite bound its endpoint onto them; ``endpoint`` is that
    endpoint (``target_trial_context_endpoint``), which a compile before
    approval states without a suite.
    """

    from easyicu.research_agent.research_context.builder import (
        build_research_context,
    )

    coordinates = target_trial_run_coordinates(scientific, acquisition)
    source_identity = sources.registered_source_identity(export_path)
    declarations = research_context_declarations(
        scientific, export_path=export_path, acquisition=acquisition,
        source_identity=source_identity.to_dict() if source_identity is not None else None,
    )
    return build_research_context(
        research_question=scientific.question,
        cohort=Path(acquisition.universe_path),
        cohort_name=declarations["cohort_name"],
        database=scientific.database,
        target_outcome=coordinates["target_outcome"],
        endpoint=endpoint,
        primary_exposure=coordinates["primary_exposure"],
        inclusion_criteria=declarations["inclusion_criteria"],
        exclusion_criteria=declarations["exclusion_criteria"],
        id_columns=declarations["id_columns"],
        outcome_columns=coordinates["outcome_columns"],
        concept_descriptions=declarations["concept_descriptions"],
        time_windows=declarations["time_windows"],
        user_preferences=declarations["user_preferences"],
        notes=declarations["notes"],
        trajectory_binding=None,
    )


def _primary_cohort_selection_mode(study: Mapping[str, Any]) -> str:
    """Compile the user-owned Web cohort choice to the pipeline contract.

    The acquisition owner has already materialised the configured source,
    modules, outcome, and exposure.  Descriptive labels such as "has a
    Sepsis-3 determination" must not become a second, Planner-invented row
    filter.  Only explicit structured filtering fields in the StudyContext
    authorize a predicate-filtered primary cohort; otherwise every bound input
    row is the prespecified denominator.
    """

    return study_context_owner.primary_cohort_selection_mode(study)


def _planner_cohort_selection_mode(study: Mapping[str, Any]) -> str:
    """The same owner's mode for the rows a Planner still selects.

    A first-ICU-stay restriction is applied by the host to the universe with
    its verified coordinate, so it is not a predicate the Planner writes.
    """

    return study_context_owner.primary_cohort_selection_mode(
        {**study, "cohort": primary_cohort.planner_selectable_cohort(study.get("cohort"))}
    )


#: Public name for the same policy. Copilot's eligibility question has to say
#: what the study would run as, and re-deriving that from the cohort fields is
#: how two layers drift apart; it reads this instead.
primary_cohort_selection_mode = _primary_cohort_selection_mode


def _progress(job: Any, *, step: str, label: str, **extra: Any) -> None:
    event: Dict[str, Any] = {
        "type": "progress",
        "step": _clean_text(step, 80),
        "label": _clean_text(label, 240),
    }
    for key in ("current", "total", "status", "run_id", "timestamp", "step_id",
                "actor", "planning_unit", "retry_phase", "current_step", "total_steps",
                *TRACE_ACTION_KEYS):
        if extra.get(key) is not None:
            event[key] = extra[key]
    job.emit(event)
    if getattr(job, "cancel_requested", False):
        raise ResearchPipelineRunError(
            "research_pipeline_cancelled",
            "The Research Agent run was cancelled by the user.",
        )


def _pipeline_progress(job: Any, event: Mapping[str, Any]) -> None:
    step = str(
        event.get("step") or event.get("stage") or event.get("phase") or "research_pipeline"
    )
    label = str(event.get("label") or event.get("message") or "Research Agent working")
    # The same closed action facts the finished run's audit projection
    # carries; the event's own typed coordinates take precedence.
    extra: Dict[str, Any] = trace_action(step, label, event)
    extra.update({key: event[key] for key in (
        "current", "total", "status", "run_id", "timestamp", "step_id", "actor",
        "planning_unit", "retry_phase", "current_step", "total_steps",
    ) if event.get(key) is not None})
    _progress(job, step=step, label=label, **extra)


def _safe_claims(run_dir: Path) -> List[Dict[str, Any]]:
    path = run_dir / "claim_ledger.csv"
    try:
        if not path.is_file() or path.stat().st_size > 512_000:
            return []
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))[:40]
    except (OSError, UnicodeDecodeError, csv.Error):
        return []
    claims: List[Dict[str, Any]] = []
    for row in rows:
        text = _clean_text(row.get("claim_text"), 2_000)
        if not text:
            continue
        refs = [
            _clean_text(item, 160)
            for item in re.split(r"[;,|]", str(row.get("evidence_refs") or ""))[:40]
            if _clean_text(item, 160)
        ]
        claims.append(
            {
                "id": _clean_text(row.get("claim_id"), 160),
                "text": text,
                "evidence_ids": refs,
                "status": _clean_text(row.get("status"), 120) or "evidence_bound_draft",
                "note": _clean_text(row.get("note"), 800),
            }
        )
    return claims


def _manuscript_provenance_projection(run_dir: Path) -> Dict[str, Any]:
    """Load only the host-generated, digest-bound reader projection."""

    path = run_dir / "manuscript_provenance.json"
    manuscript_path = run_dir / "manuscript_scaffold_bound.md"
    try:
        raw = path.read_bytes()
        manuscript_raw = manuscript_path.read_bytes()
        if len(raw) > _MAX_JSON_BYTES or len(manuscript_raw) > _MAX_JSON_BYTES:
            return {}
        payload = json.loads(raw.decode("utf-8"))
    except (FileNotFoundError, OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    if payload.get("schema_version") != "easyicu.manuscript-provenance/1":
        return {}
    if payload.get("manuscript_sha256") != hashlib.sha256(manuscript_raw).hexdigest():
        return {}
    integrity = payload.get("integrity")
    if not isinstance(integrity, Mapping):
        return {}
    if any(
        integrity.get(key) is not False
        for key in (
            "path_values_returned",
            "patient_rows_returned",
            "raw_data_returned",
        )
    ):
        return {}
    return payload


def _figure_export_locators(run_dir: Path, row: Mapping[str, Any]) -> Dict[str, Any]:
    from easyicu.webserver.run_figure_exports import figure_export_locators

    return figure_export_locators(run_dir, row)


def _figure_projection(run_dir: Path) -> Dict[str, Any]:
    canonical_source = _read_json(run_dir / "figure_gallery.json", {})
    source = (
        verified_presentation_gallery(run_dir, canonical_source)
        if isinstance(canonical_source, Mapping)
        else None
    ) or canonical_source
    figures = source.get("figures") if isinstance(source, Mapping) else []
    public: List[Dict[str, Any]] = []
    embedded_total = 0
    for row in figures[:24] if isinstance(figures, list) else []:
        if not isinstance(row, Mapping):
            continue
        relative = _clean_text(row.get("relative_path"), 300)
        item: Dict[str, Any] = {
            "label": _clean_text(row.get("label") or row.get("figure_id"), 240),
            "caption": str(row.get("caption") or "").strip(),
            "export_locators": _figure_export_locators(run_dir, row),
            "name": Path(relative).name if relative else "figure",
            "relative_path": relative,
            "status": _clean_text(row.get("status"), 120) or "available",
            "tier": _clean_text(row.get("tier"), 120),
            "panel_roles": [
                _clean_text(value, 120)
                for value in list(row.get("panel_roles") or [])[:12]
                if _clean_text(value, 120)
            ],
            "chart_types": [
                _clean_text(value, 120)
                for value in list(row.get("chart_types") or [])[:12]
                if _clean_text(value, 120)
            ],
        }
        path = _safe_relative(run_dir, relative)
        if path is not None and path.suffix.lower() == ".png":
            try:
                size = path.stat().st_size
                if (
                    0 < size <= _MAX_FIGURE_EMBED_BYTES
                    and embedded_total + size <= _MAX_FIGURE_EMBED_TOTAL
                ):
                    item["data_url"] = "data:image/png;base64," + base64.b64encode(
                        path.read_bytes()
                    ).decode("ascii")
                    embedded_total += size
            except OSError:
                pass
        public.append(item)
    presentation_variant = (
        isinstance(source, Mapping)
        and source.get("schema_version") == "easyicu.presentation-figure-gallery/1"
    )
    return {
        "kind": "figure_gallery",
        "schema_version": "easyicu.web-pipeline-figure-gallery/1",
        "status": _clean_text(
            source.get("status") if isinstance(source, Mapping) else "", 120
        )
        or ("available" if public else "no_figures"),
        "figures": public,
        "primary_count": int(source.get("primary_count") or 0)
        if isinstance(source, Mapping)
        else 0,
        "supporting_count": int(source.get("supporting_count") or 0)
        if isinstance(source, Mapping)
        else len(public),
        "embedded_count": sum(1 for row in public if row.get("data_url")),
        "presentation_variant": presentation_variant,
        "authority_ceiling": "analysis_only" if presentation_variant else "",
        "original_run_figures_preserved": presentation_variant,
    }


_TABLE_PREVIEW_PRIORITY_COLUMNS = (
    "row_role",
    "concept",
    "variable",
    "label",
    "exposure_level",
    "n_rows",
    "n_total",
    "n_before",
    "n_excluded",
    "n_remaining",
    "exposure_denominator",
    "exposure_pct",
    "outcome_events",
    "outcome_denominator",
    "outcome_rate_pct",
    "interval_method",
    "eligible_n",
    "not_applicable_n",
    "value_missing_n",
    "event_present_n",
    "event_absent_n",
    "before_origin_n",
    "indicator_semantics",
    "missingness_kind",
)


#: The adjusted-association producer's typed estimate table, as the browser's
#: result summary identifies it, and the columns that name its primary
#: contrast.  Bounded to the first twelve columns, the preview had dropped
#: ``is_primary_contrast``, ``reference_level`` and ``contrast`` (they come
#: last), so every answer card fell back to a bare "OR x" (pilot1 A2).
_ESTIMATE_TABLE_COLUMNS = (
    "fit_status", "estimate", "ci_low", "ci_high", "effect_scale", "is_primary_contrast",
)
_ESTIMATE_PREVIEW_COLUMNS = (
    *_ESTIMATE_TABLE_COLUMNS, "exposure", "exposure_level", "reference_level", "contrast",
    "analysis_role", "n",
)
_RISK_PREVIEW_COLUMNS = (
    "exposure", "group_type", "group_value", "outcome", "n_denominator", "outcome_n",
    "outcome_missing_n", "outcome_event_n", "outcome_risk_pct",
    "outcome_risk_ci_low_pct", "outcome_risk_ci_high_pct", "label",
)
#: The exposure-outcome distribution writes each rate's interval
#: (``ci_low_pct``/``ci_high_pct``) and its missing counts after the
#: exposure-share columns, so the generic twelve dropped exactly what an
#: answer quoting "rate (95% CI)" needs (11-03 MIMIC walk).  The answer reads
#: every column here, so this table keeps all of them.
_DISTRIBUTION_TABLE_COLUMNS = ("row_role", "outcome_rate_pct", "ci_low_pct", "ci_high_pct")
_DISTRIBUTION_PREVIEW_COLUMNS = (
    "row_role", "exposure_level", "n_rows", "exposure_denominator", "exposure_pct",
    "outcome_events", "outcome_denominator", "outcome_missing_n", "outcome_rate_pct",
    "ci_low_pct", "ci_high_pct", "interval_method", "missing_exposure_excluded_n",
)


def _table_preview_indices(headers: List[str]) -> List[int]:
    """Keep review-critical aggregate columns when a wide table is bounded."""

    distribution = all(name in headers for name in _DISTRIBUTION_TABLE_COLUMNS)
    priority = (
        _ESTIMATE_PREVIEW_COLUMNS
        if all(name in headers for name in _ESTIMATE_TABLE_COLUMNS)
        else _RISK_PREVIEW_COLUMNS if "outcome_risk_pct" in headers
        else _DISTRIBUTION_PREVIEW_COLUMNS if distribution
        else _TABLE_PREVIEW_PRIORITY_COLUMNS
    )
    limit = max(_MAX_TABLE_COLUMNS, len(_DISTRIBUTION_PREVIEW_COLUMNS)) if distribution else _MAX_TABLE_COLUMNS
    selected = [
        headers.index(name)
        for name in priority
        if name in headers
    ][:limit]
    for index in range(len(headers)):
        if len(selected) >= limit:
            break
        if index not in selected:
            selected.append(index)
    return selected


def _table_projection(
    run_dir: Path, *, plan: Optional[Mapping[str, Any]] = None
) -> Dict[str, Any]:
    evidence = _read_json(run_dir / "evidence" / "evidence_index.json", [])
    secondary_tables = requested_secondary_tables(run_dir, plan or {}, evidence)
    secondary_steps = requested_secondary_step_ids(plan or {})
    tables: List[Dict[str, Any]] = []
    skipped_sensitive = 0
    # In a prediction study the model's own result tables follow the
    # population flow, so supporting audits cannot take their places.
    prediction_steps = prediction_result_step_ids(plan or {})
    primary_steps = {
        str(step.get("step_id") or "") for step in (plan or {}).get("steps") or ()
        if isinstance(step, Mapping) and step.get("planned_analysis_role") == "primary"
    }

    def review_priority(record: Mapping[str, Any]) -> tuple[int, int]:
        """Rank semantic result tables before bounded support/audit previews."""

        name = Path(str(record.get("relative_path") or "")).stem.casefold()
        description = str(record.get("description") or "").casefold()
        step = str(record.get("produced_by_step") or "").casefold()
        haystack = " ".join((name, description, step))
        if record.get("is_source_copy"):
            rank = 9
        elif str(record.get("evidence_id") or "") in secondary_tables:
            rank = -1  # The requested comparison must survive the table cap.
        elif "population_flow" in haystack or "cohort_flow" in haystack:
            rank = 0
        elif str(record.get("produced_by_step") or "").strip() in prediction_steps | primary_steps:
            rank = 1
        elif any(
            token in haystack
            for token in (
                "primary_association",
                "adjusted_association",
                "time_varying_cox_estimates",
                "rcs_contrast",
                "rcs_curve",
                "absolute_risk",
            )
        ):
            rank = 1
        elif "robustness_matrix" in haystack or "robustness_summary" in haystack:
            rank = 2
        elif any(
            token in haystack
            for token in ("table_one", "exposure_outcome_distribution", "cohort_flow")
        ):
            rank = 3
        elif "measurement" in haystack or "analytic_denominators" in haystack or "missingness" in haystack:
            rank = 4
        elif "probe" in haystack:
            rank = 8
        else:
            rank = 5
        return rank, int(record.get("_projection_order") or 0)

    # A grouped Table 1 names each group by its level in a ``group`` column;
    # the table carries the column it is grouped by, so a reader can name them.
    table_one_group_by: Dict[str, str] = {}
    for step in (plan or {}).get("steps") or ():
        spec = step.get("table_one_spec") if isinstance(step, Mapping) else None
        if isinstance(spec, Mapping) and str(spec.get("group_by") or "").strip():
            table_one_group_by[str(step.get("step_id") or "").strip()] = _clean_text(
                spec.get("group_by"), 160
            )

    candidates = []
    evidence_id_counts: Dict[str, int] = {}
    for index, raw_record in enumerate(evidence if isinstance(evidence, list) else []):
        if not isinstance(raw_record, Mapping):
            continue
        evidence_id = str(raw_record.get("evidence_id") or "")
        evidence_id_counts[evidence_id] = evidence_id_counts.get(evidence_id, 0) + 1
        if str(raw_record.get("kind")) != "table":
            continue
        # These are producer-declared copies, not models deduplicated by value.
        copy_identity = " ".join(str(raw_record.get(key) or "") for key in ("relative_path", "description", "evidence_id"))
        is_copy = bool(re.search(r"source_data|publication_figure_source_|copied beside a promoted publication figure", copy_identity, re.I))
        candidates.append({**dict(raw_record), "_projection_order": index, "is_source_copy": is_copy})
    candidates.sort(key=review_priority)

    for record in candidates:
        if (str(record.get("produced_by_step") or "") in secondary_steps
                and str(record.get("evidence_id") or "") not in secondary_tables):
            continue
        path = _safe_relative(run_dir, record.get("relative_path"))
        if path is None or path.suffix.lower() != ".csv":
            continue
        try:
            if path.stat().st_size > 1_500_000:
                continue
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                source_headers = next(reader, [])
                # Scan the complete header before bounding the preview. An
                # identifier beyond the visible column cap is still sensitive.
                if any(is_identifier_column(value) for value in source_headers):
                    skipped_sensitive += 1
                    continue
                # Hash and parse the same bounded snapshot. Never invent a
                # registry digest, and never summarize changed source bytes.
                handle.seek(0)
                raw = handle.read(1_500_001)
                if len(raw.encode("utf-8")) > 1_500_000:
                    continue
                digest = str(record.get("sha256") or "").strip().lower()
                if digest and (not re.fullmatch(r"[a-f0-9]{64}", digest)
                               or hashlib.sha256(raw.encode("utf-8")).hexdigest() != digest):
                    continue
                reader = csv.reader(io.StringIO(raw, newline=""))
                source_headers = next(reader, [])
                if any(is_identifier_column(value) for value in source_headers):
                    skipped_sensitive += 1
                    continue
                column_indices = _table_preview_indices(source_headers)
                headers = [source_headers[index] for index in column_indices]
                source_rows = [row for _, row in zip(range(_MAX_TABLE_ROWS + 1), reader)]
                rows = [
                    [row[index] if index < len(row) else "" for index in column_indices]
                    for row in source_rows
                ]
        except (OSError, UnicodeDecodeError, csv.Error):
            continue
        group_by = table_one_group_by.get(
            str(record.get("produced_by_step") or "").strip(), ""
        )
        evidence_id = str(record.get("evidence_id") or "")
        verified = bool(digest and re.fullmatch(r"[A-Za-z0-9_.-]{1,160}", evidence_id)
                        and evidence_id_counts.get(evidence_id) == 1)
        landmark_open_item = None
        legacy_header = "icu_observation_shorter_than_landmark_n"
        if legacy_header in headers:
            from easyicu.research_agent.reporting.manuscript_finding_classes import (
                LANDMARK_REGISTRATION_MISSING, editorial_open_item_instruction,
            )
            from easyicu.research_agent.reporting.manuscript_tables import registered_landmark_sensitivity_label

            source_record = {key: value for key, value in record.items() if key not in {"_projection_order", "is_source_copy"}}
            label = (
                registered_landmark_sensitivity_label(run_dir, source_record, evidence, legacy_header)
                if verified else None
            )
            headers[headers.index(legacy_header)] = label or "Observation shorter than the landmark"
            if label is None:
                landmark_open_item = {
                    "code": LANDMARK_REGISTRATION_MISSING, "section": "Tables",
                    "instruction": editorial_open_item_instruction(LANDMARK_REGISTRATION_MISSING, section="Tables"),
                }
        # Answer aggregates come from the complete verified snapshot, not a
        # display preview that may stop before later groups or their units.
        try:
            summary = descriptive_summary_projection(raw) if (
                verified and not record["is_source_copy"]
                and str(record.get("produced_by_step") or "") in primary_steps
            ) else None
        except csv.Error:
            summary = None
        try:
            stratified = stratified_summary(raw, secondary_tables[evidence_id]) if (
                verified and not record["is_source_copy"] and evidence_id in secondary_tables
            ) else None
        except csv.Error:
            stratified = None
        if summary is not None:
            summary["variable_display"] = bound_descriptive_variables(
                run_dir, str(record.get("produced_by_step") or ""), summary,
            )
        tables.append(
            {
                "evidence_id": _clean_text(record.get("evidence_id"), 160),
                "produced_by_step": _clean_text(record.get("produced_by_step"), 160),
                "label": _clean_text(record.get("description"), 300) or path.stem,
                "name": path.name,
                "is_source_copy": record["is_source_copy"],
                "source_status": "current" if verified else "unavailable",
                **({"sha256": digest} if verified else {}),
                **({"descriptive_summary": summary} if summary is not None else {}),
                **({"stratified_summary": stratified} if stratified is not None else {}),
                **({"editorial_open_items": [landmark_open_item]} if landmark_open_item is not None else {}),
                "headers": [_clean_text(value, 160) for value in headers],
                "rows": [[_clean_text(value, 500) for value in row] for row in rows[:_MAX_TABLE_ROWS]],
                "preview_truncated": len(rows) > _MAX_TABLE_ROWS,
                "preview_columns_truncated": len(source_headers) > len(headers),
                # Model identity must survive a display-column cap. It is
                # not a new estimate, and is never inferred from equal values.
                **({"row_model_ids": [
                    _clean_text(row[source_headers.index("model_id")], 160)
                    if len(row) > source_headers.index("model_id") else ""
                    for row in source_rows[:_MAX_TABLE_ROWS]
                ]} if "model_id" in source_headers else {}),
                **({"group_by": group_by} if group_by else {}),
            }
        )
        if len(tables) >= 12:
            break
    return {
        "schema_version": "easyicu.web-pipeline-result-tables/1",
        "tables": tables,
        "table_count": len(tables),
        "unpreviewed_table_count": len(candidates) - len(tables),
        "skipped_identifier_tables": skipped_sensitive,
        "preview_policy": "aggregate_tables_only_no_identifier_columns",
    }


def _readiness_axes(run_dir: Path) -> Dict[str, Any]:
    manifest = _read_json(run_dir / "manifest.json", {})
    status = _read_json(run_dir / "run_status.json", {})
    readiness = manifest.get("readiness") if isinstance(manifest, Mapping) else {}
    if not isinstance(readiness, Mapping):
        readiness = {}
    gates = status.get("gates") if isinstance(status, Mapping) else {}
    if not isinstance(gates, Mapping):
        gates = {}
    merged = dict(gates)
    merged.update(readiness)
    axes = {
        key: merged.get(key)
        for key in (
            "execution_complete",
            "step_scientific_requirements_complete",
            "artifact_valid",
            "scientific_requirement_complete",
            "evidence_complete",
            "numeric_verified",
            "analysis_validated",
            "manuscript_ready",
            "manuscript_generated",
            "manuscript_draft_with_open_items",
            "manuscript_open_editorial_items",
            "manuscript_open_editorial_item_count",
            "manuscript_editorial_reason_codes",
            "publication_ready",
            "paper_authorized",
            "display_suite_complete",
            "display_suite_errors",
            "publication_figure_visual_qa_passed",
            "publication_figure_visual_qa_layout_only_failure",
            "publication_figure_visual_qa_error_count",
            "publication_figure_visual_qa_layout_error_count",
            "publication_figure_visual_qa_layout_errors",
            "publication_figure_visual_qa_data_error_count",
            "missing_evidence_count",
            "numeric_error_count",
            "evidence_error_count",
            "analysis_error_count",
            "failed_steps",
            "optional_render_failures",
            "missing_steps",
            "plan_truncated",
            "analysis_errors",
            "writer_stop",
            "manuscript_table_projection_concern",
            "manuscript_critique_concern",
            "manuscript_integrity_stop",
            "manuscript_requested",
            "host_delivery_steps",
            "deliverables_selection",
            "host_delivery_failure",
        )
        if key in merged
    }
    if not axes.get("manuscript_integrity_stop"):
        from easyicu.research_agent.reporting.completion import recorded_manuscript_integrity_stop

        if stop := recorded_manuscript_integrity_stop(run_dir, axes):
            axes["manuscript_integrity_stop"] = stop
    return axes


def _provider_usage_projection(wrapper_dir: Path) -> Optional[Dict[str, Any]]:
    from easyicu.webserver.research_run_usage import research_run_usage

    return research_run_usage(wrapper_dir)


#: The axes a finished run must satisfy, in the order it reaches them; the
#: first one a failed-closed run did not satisfy names what stopped it.
_FAILED_CLOSED_AXES = (
    "execution_complete",
    "analysis_validated",
    "evidence_complete",
    "numeric_verified",
)
#: The axes a run that has no draft fails; a stop the Writer named is their
#: cause (``reporting.writer_stop``).
_DRAFT_AXES = frozenset({"evidence_complete", "numeric_verified"})


def _failed_closed_detail(axes: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """What stopped a failed-closed run, as codes.

    When the first failed step's executor named its stop
    (``contracts.executor_stop``), readiness carries the stop's reason and
    lower-layer cause on that step.  Otherwise the first axis the run did not
    satisfy names it: a run can complete every step and still not be
    reportable.  When that axis is one a missing draft fails and the Writer
    named its stop, the stop names it, with the transport's typed status and
    attempts; why the transport stopped retrying is its cause.
    """

    failed = [entry for entry in axes.get("failed_steps") or [] if isinstance(entry, Mapping)]
    if failed:
        from easyicu.research_agent.execution.failure_classification import DECLARED_EXPOSURE_LEVEL_EMPTY
        from easyicu.research_agent.execution.standard_executor_diagnostics import STANDARD_EXECUTOR_FAILURE_REASONS

        if (
            failed[0].get("reason_code") == "deterministic_standard_executor_failed_closed"
            and failed[0].get("cause_code") in STANDARD_EXECUTOR_FAILURE_REASONS
        ):
            return {key: failed[0][key] for key in ("reason_code", "cause_code", "step_id", "step_title") if key in failed[0]}
        if failed[0].get("reason_code") == DECLARED_EXPOSURE_LEVEL_EMPTY:
            return {"reason_code": DECLARED_EXPOSURE_LEVEL_EMPTY}
        stop = registered_executor_stop(
            failed[0].get("reason_code"), failed[0].get("cause_code")
        )
        if stop is not None:
            detail: Dict[str, Any] = {"reason_code": stop[0]}
            if stop[1] is not None:
                detail["cause_code"] = stop[1]
            return detail
    for axis in _FAILED_CLOSED_AXES:
        if not axes.get(axis):
            writer = (
                writer_stop(axes.get("writer_stop")) if axis in _DRAFT_AXES else None
            )
            if writer is None:
                if (
                    axis == "evidence_complete"
                    and axes.get("missing_evidence_count") == 0
                    and (axes.get("evidence_error_count") or 0) > 0
                ):
                    # Every evidence error is a manuscript check (readiness
                    # ``_MANUSCRIPT_ERROR_VALIDATORS``) and no claim lacks
                    # its evidence: the analysis stands, the draft does not.
                    return {"reason_code": "manuscript_checks_not_passed"}
                return {"reason_code": f"{axis}_not_satisfied"}
            exhausted = writer.pop("transport_retry_exhausted", None)
            return {**writer, "cause_code": exhausted} if exhausted else writer
    if axes.get("plan_truncated") is True:
        return {"reason_code": "planned_products_missing"}
    return None


def _gate_from_axes(axes: Mapping[str, Any], *, pending: bool) -> Dict[str, Any]:
    from easyicu.research_agent.reporting.completion import (
        MANUSCRIPT_CRITIQUE_BLOCKED, MANUSCRIPT_INTEGRITY_BLOCKED, MANUSCRIPT_TABLE_PROJECTION_BLOCKED,
        completion_outcomes, host_delivery_checks_apply,
    )

    outcomes = completion_outcomes(axes, pending=pending)
    delivery_failure = axes.get("host_delivery_failure") if not pending and host_delivery_checks_apply(axes) else None
    manuscript = outcomes["manuscript_outcome"]
    writer_failed = manuscript["reason_code"] in WRITER_FAILURE_CODES
    integrity_blocked = (
        manuscript["reason_code"] == MANUSCRIPT_INTEGRITY_BLOCKED and bool(manuscript.get("reason_codes"))
    )
    projection_blocked = writer_failed or manuscript["reason_code"] in {
        MANUSCRIPT_CRITIQUE_BLOCKED, MANUSCRIPT_TABLE_PROJECTION_BLOCKED,
    }
    blocked_reason = (
        "research_agent_pipeline_failed_closed" if integrity_blocked else
        manuscript["reason_code"] if projection_blocked else delivery_failure
    )
    analysis_complete = outcomes["analysis_outcome"]["status"] == "completed"
    status = "analysis_only" if analysis_complete and not blocked_reason else "blocked"
    reason = blocked_reason or (
        "human_plan_review_required" if pending else
        "research_agent_pipeline_complete_human_interpretation_required"
        if status == "analysis_only" else "research_agent_pipeline_failed_closed"
    )
    check_labels = {
        "execution_complete": "execution complete",
        "analysis_validated": "automated analysis validation",
        "evidence_complete": "evidence references complete",
        "numeric_verified": "reported numbers verified",
        # The Research Agent's manuscript_ready axis means that an
        # evidence-bound draft exists.  It is deliberately not the publication
        # axis; the old generic label made those two states look equivalent.
        "manuscript_ready": "evidence-bound draft generated",
        "publication_ready": "publication package ready",
        "paper_authorized": "exact-run paper authority granted",
    }
    checks = []
    for key, label in check_labels.items():
        passed = bool(axes.get(key))
        checks.append(
            {
                "id": key,
                "label": label,
                "passed": passed,
                "reason": None if passed else f"{key}_not_satisfied",
            }
        )
    return {
        **outcomes,
        **({"manuscript_detail": {key: value for key, value in manuscript.items() if key != "status"}}
           if projection_blocked or integrity_blocked else {}),
        **({"detail": writer_stop(axes.get("writer_stop"))} if writer_failed else {}),
        **({"detail": {
            "reason_code": "manuscript_checks_not_passed",
            "cause_code": MANUSCRIPT_INTEGRITY_BLOCKED,
            "reason_codes": manuscript["reason_codes"],
        }} if integrity_blocked else {}),
        "status": status,
        "reason": reason,
        "reportable": False,
        "draft_unlocked": False,
        "checks": checks,
        "limitations": list(axes.get("optional_render_failures") or []),
    }


def _artifact_record(path: Path) -> Dict[str, Any]:
    raw = path.read_bytes()
    document_spec = _RUN_DOCUMENT_SPECS.get(path.name)
    return {
        "name": path.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "kind": "document" if document_spec is not None else "json",
        "media_type": (
            document_spec[0] if document_spec is not None else "application/json"
        ),
    }


def _validated_manuscript_documents(
    run_dir: Optional[Path],
) -> tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load only renderer-receipt-bound draft documents from a pipeline run."""

    if run_dir is None:
        return None, []
    # A prior receipt can still validate old PDF bytes after the current draft
    # was blocked. Keep the historical files, but do not project them as the
    # current report while the current critique rejects delivery.
    critique_path = run_dir / "manuscript_critique.json"
    try:
        critique_info = critique_path.lstat()
    except FileNotFoundError:
        critique_info = None  # Legacy runs may have no critique at all.
    except OSError:
        return None, []
    if critique_info is not None:
        if not stat.S_ISREG(critique_info.st_mode) or stat.S_ISLNK(critique_info.st_mode):
            return None, []
        from easyicu.research_agent.schema import CritiqueReport
        try:
            critique = CritiqueReport.model_validate(_read_json(critique_path, None))
        except (TypeError, ValueError):
            return None, []
        if critique.status == "blocked":
            return None, []
    receipt_path = run_dir / "manuscript_pdf_receipt.json"
    if not receipt_path.exists():
        return None, []
    receipt = _read_json(receipt_path, {})
    security = receipt.get("security") if isinstance(receipt, Mapping) else None
    if (
        not isinstance(receipt, dict)
        or receipt.get("schema_version") != "easyicu.manuscript_pdf_receipt.v1"
        or receipt.get("status") != "rendered"
        or receipt.get("draft_watermark") is not True
        or not isinstance(security, Mapping)
        or security.get("network_allowed") is not False
        or security.get("shell_escape_allowed") is not False
        or security.get("untrusted_input_mode") is not True
    ):
        raise ResearchPipelineRunError(
            "research_pipeline_pdf_receipt_invalid",
            "The manuscript PDF receipt is missing its draft or sandbox authority.",
        )

    # A legacy receipt has no draft binding. It remains readable only if the
    # run has neither a critique nor a bound manuscript; otherwise it cannot
    # establish that old PDF bytes belong to the current draft.
    bound_path = run_dir / "manuscript_scaffold_bound.md"
    try:
        bound_info = bound_path.lstat()
    except FileNotFoundError:
        bound_info = None
    except OSError:
        return None, []
    declared_digest = receipt.get("bound_manuscript_sha256")
    if "bound_manuscript_sha256" not in receipt:
        if critique_info is not None or bound_info is not None:
            return None, []
    else:
        if (critique_info is None or bound_info is None
                or not isinstance(declared_digest, str)
                or not re.fullmatch(r"[0-9a-f]{64}", declared_digest)
                or not stat.S_ISREG(bound_info.st_mode)
                or stat.S_ISLNK(bound_info.st_mode)
                or bound_info.st_size > _MAX_JSON_BYTES):
            return None, []
        try:
            digest = hashlib.sha256(bound_path.read_bytes()).hexdigest()
        except OSError:
            return None, []
        if declared_digest != digest:
            return None, []

    receipt_rows = {
        "manuscript_scaffold.pdf": receipt.get("pdf"),
        "manuscript_scaffold.tex": receipt.get("source"),
        "manuscript_scaffold.bib": receipt.get("bibliography"),
        "manuscript_audit_appendix.md": receipt.get("audit_appendix"),
    }
    documents: List[Dict[str, Any]] = []
    root = run_dir.resolve(strict=True)
    for name, receipt_row in receipt_rows.items():
        optional_audit = name == "manuscript_audit_appendix.md"
        if receipt_row is None and (name == "manuscript_scaffold.bib" or optional_audit):
            continue
        if (
            not isinstance(receipt_row, Mapping)
            or receipt_row.get("name") != name
            or not re.fullmatch(r"[0-9a-f]{64}", str(receipt_row.get("sha256") or ""))
        ):
            if optional_audit:
                continue
            raise ResearchPipelineRunError(
                "research_pipeline_pdf_receipt_binding_invalid",
                f"The PDF receipt does not bind {name}.",
            )
        source = run_dir / name
        try:
            metadata = source.lstat()
            resolved = source.resolve(strict=True)
            resolved.relative_to(root)
        except (FileNotFoundError, OSError, ValueError) as exc:
            if optional_audit:
                continue
            raise ResearchPipelineRunError(
                "research_pipeline_pdf_document_missing",
                f"The receipt-bound manuscript document {name} is unavailable.",
            ) from exc
        _media_type, max_bytes = _MANUSCRIPT_DOCUMENT_SPECS[name]
        if (
            stat.S_ISLNK(metadata.st_mode)
            or not stat.S_ISREG(metadata.st_mode)
            or metadata.st_size > max_bytes
        ):
            if optional_audit:
                continue
            raise ResearchPipelineRunError(
                "research_pipeline_pdf_document_unsafe",
                f"The manuscript document {name} failed the file boundary.",
            )
        try:
            raw = source.read_bytes()
        except OSError:
            if optional_audit:
                continue
            raise
        if hashlib.sha256(raw).hexdigest() != receipt_row.get("sha256"):
            if optional_audit:
                continue
            raise ResearchPipelineRunError(
                "research_pipeline_pdf_document_digest_mismatch",
                f"The manuscript document {name} no longer matches its receipt.",
            )
        if name.endswith(".pdf") and not raw.startswith(b"%PDF"):
            raise ResearchPipelineRunError(
                "research_pipeline_pdf_signature_invalid",
                "The receipt-bound manuscript PDF has an invalid signature.",
            )
        documents.append(
            {
                "name": name,
                "content": raw,
                "media_type": _MANUSCRIPT_DOCUMENT_SPECS[name][0],
            }
        )
    return receipt, documents


def register_system_validation_pdf(wrapper_dir: Path) -> Dict[str, Any]:
    """Bind an externally rendered PDF to an existing system report projection."""

    root = wrapper_dir.resolve(strict=True)
    paths = {
        "report": root / "system_validation_report.json",
        "receipt": root / "system_validation_report_receipt.json",
        "html": root / "system_validation_report.html",
        "pdf": root / "system_validation_report.pdf",
    }
    raw: Dict[str, bytes] = {}
    limits = {
        "report": _MAX_JSON_BYTES,
        "receipt": _MAX_JSON_BYTES,
        "html": _SYSTEM_VALIDATION_DOCUMENT_SPECS["system_validation_report.html"][1],
        "pdf": _SYSTEM_VALIDATION_DOCUMENT_SPECS["system_validation_report.pdf"][1],
    }
    try:
        root_descriptor = SecureDirectory(root)
    except OSError as exc:
        raise ResearchPipelineRunError(
            "system_validation_document_missing",
            "The system validation document directory is unavailable.",
        ) from exc
    try:
        file_flags = (
            os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        )
        for key, path in paths.items():
            descriptor = -1
            try:
                descriptor = root_descriptor.open(path.name, file_flags)
                metadata = os.fstat(descriptor)
                if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > limits[key]:
                    raise ResearchPipelineRunError(
                        "system_validation_document_unsafe",
                        f"The system validation {key} document failed its file boundary.",
                    )
                with os.fdopen(descriptor, "rb", closefd=True) as handle:
                    descriptor = -1
                    content = handle.read(limits[key] + 1)
                if len(content) > limits[key]:
                    raise ResearchPipelineRunError(
                        "system_validation_document_unsafe",
                        f"The system validation {key} document failed its file boundary.",
                    )
                raw[key] = content
            except FileNotFoundError as exc:
                raise ResearchPipelineRunError(
                    "system_validation_document_missing",
                    f"The system validation {key} document is unavailable.",
                ) from exc
            except OSError as exc:
                raise ResearchPipelineRunError(
                    "system_validation_document_unsafe",
                    f"The system validation {key} document failed its file boundary.",
                ) from exc
            finally:
                if descriptor >= 0:
                    os.close(descriptor)
    finally:
        root_descriptor.close()
    if not raw["pdf"].startswith(b"%PDF"):
        raise ResearchPipelineRunError(
            "system_validation_pdf_signature_invalid",
            "The system validation PDF has an invalid signature.",
        )
    try:
        import fitz  # type: ignore

        with fitz.open(stream=raw["pdf"], filetype="pdf") as document:
            pdf_privacy_text = "\n".join(
                [
                    *(page.get_text() for page in document),
                    *(
                        value
                        for value in document.metadata.values()
                        if isinstance(value, str)
                    ),
                ]
            )
    except (ImportError, RuntimeError, ValueError, TypeError) as exc:
        raise ResearchPipelineRunError(
            "system_validation_pdf_parse_invalid",
            "The system validation PDF could not be parsed for privacy review.",
        ) from exc
    try:
        report_payload = json.loads(raw["report"].decode("utf-8"))
        report = SystemValidationReport.model_validate(report_payload)
        existing_receipt = json.loads(raw["receipt"].decode("utf-8"))
        html_text = raw["html"].decode("utf-8")
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ResearchPipelineRunError(
            "system_validation_report_invalid",
            "The system validation report does not match its typed schema.",
        ) from exc
    if report.authority_class != "engineering_validation_only":
        raise ResearchPipelineRunError(
            "system_validation_authority_invalid",
            "The system validation report has an invalid authority class.",
        )
    report_payload_digest = projection_payload_sha256(report_payload)
    html_binding = (
        f'<meta name="easyicu-report-payload-sha256" content="{report_payload_digest}">'
    )
    compact_pdf_text = re.sub(r"\s+", "", pdf_privacy_text)
    normalized_pdf_text = re.sub(r"\s+", " ", pdf_privacy_text).strip()
    status_label = (
        "REVIEWER DEMONSTRATION COMPLETE"
        if report.status == "engineering_validation_complete"
        else "ENGINEERING VALIDATION INCOMPLETE"
    )
    required_pdf_text = (
        report.title,
        report.subtitle,
        report.executive_summary,
        report.thesis,
        f"Run {report.run_id}",
        "authority=engineering_validation_only",
        "publication_authorized=false",
        status_label,
        "ENGINEERING VALIDATION ONLY · NOT A CLINICAL MANUSCRIPT",
    )
    if (
        html_binding not in html_text
        or report_payload_digest not in compact_pdf_text
        or any(
            re.sub(r"\s+", " ", value).strip() not in normalized_pdf_text
            for value in required_pdf_text
        )
    ):
        raise ResearchPipelineRunError(
            "system_validation_pdf_content_binding_mismatch",
            "The system validation PDF does not bind the registered report content.",
        )
    if (
        not isinstance(existing_receipt, Mapping)
        or existing_receipt.get("schema_version")
        != "easyicu.system-validation-report-receipt/1"
    ):
        raise ResearchPipelineRunError(
            "system_validation_receipt_invalid",
            "The existing system validation receipt is unavailable or invalid.",
        )
    for key in ("report", "html"):
        binding = existing_receipt.get(key)
        expected_sha256 = (
            str(binding.get("sha256") or "").lower()
            if isinstance(binding, Mapping)
            else ""
        )
        expected_bytes = binding.get("bytes") if isinstance(binding, Mapping) else None
        if (
            not re.fullmatch(r"[a-f0-9]{64}", expected_sha256)
            or expected_sha256 != hashlib.sha256(raw[key]).hexdigest()
            or expected_bytes != len(raw[key])
        ):
            raise ResearchPipelineRunError(
                "system_validation_receipt_digest_mismatch",
                f"The existing system validation {key} bytes do not match their receipt.",
            )
    ledger_path = root / "evidence_ledger.json"
    ledger = _read_json(ledger_path, {})
    if (
        not isinstance(ledger, dict)
        or ledger.get("schema_version") != "easyicu.web-research-pipeline-ledger/1"
        or not isinstance(ledger.get("artifacts"), list)
    ):
        raise ResearchPipelineRunError(
            "system_validation_ledger_invalid",
            "The run evidence ledger cannot register the system validation PDF.",
        )
    ledger_by_name = {
        str(row.get("name") or ""): row
        for row in ledger["artifacts"]
        if isinstance(row, Mapping)
    }
    for key, name in (
        ("report", "system_validation_report.json"),
        ("receipt", "system_validation_report_receipt.json"),
        ("html", "system_validation_report.html"),
    ):
        binding = ledger_by_name.get(name)
        expected_sha256 = (
            str(binding.get("sha256") or "").lower()
            if isinstance(binding, Mapping)
            else ""
        )
        if key == "receipt" and (
            not re.fullmatch(r"[a-f0-9]{64}", expected_sha256)
            or expected_sha256 != hashlib.sha256(raw[key]).hexdigest()
        ):
            # A crash after the receipt replacement but before the ledger
            # replacement is recoverable because the receipt's report/HTML
            # bindings were independently verified above.
            continue
        if (
            not re.fullmatch(r"[a-f0-9]{64}", expected_sha256)
            or expected_sha256 != hashlib.sha256(raw[key]).hexdigest()
        ):
            raise ResearchPipelineRunError(
                "system_validation_ledger_digest_mismatch",
                f"The existing {name} bytes do not match the run evidence ledger.",
            )
    privacy = run_artifact_disclosure.scan_browser_projection(
        {
            "system_validation_report.json": report_payload,
            "system_validation_report.html": html_text,
            "system_validation_report.pdf": pdf_privacy_text,
        }
    )
    if not privacy["passed"]:
        raise ResearchPipelineRunError(
            "system_validation_projection_privacy_blocked",
            "The system validation document failed the browser privacy boundary.",
        )
    receipt = build_system_validation_receipt(
        report_payload=report_payload,
        html_bytes=raw["html"],
        pdf_bytes=raw["pdf"],
        report_bytes=raw["report"],
    )
    receipt_path = root / "system_validation_report_receipt.json"
    _write_json(receipt_path, receipt)
    names = {
        "system_validation_report.json",
        "system_validation_report_receipt.json",
        "system_validation_report.html",
        "system_validation_report.pdf",
    }
    artifacts = [
        row
        for row in ledger["artifacts"]
        if isinstance(row, Mapping) and row.get("name") not in names
    ]
    registered = [
        _artifact_record(root / name)
        for name in (
            "system_validation_report.json",
            "system_validation_report_receipt.json",
            "system_validation_report.html",
            "system_validation_report.pdf",
        )
    ]
    ledger["artifacts"] = [*artifacts, *registered]
    _write_json(ledger_path, ledger)
    return {
        "ok": True,
        "authority_class": report.authority_class,
        "claim_ceiling": report.claim_ceiling,
        "publication_authorized": False,
        "artifacts": registered,
    }


def _system_validation_figure_gallery(
    *,
    wrapper_dir: Path,
    run_dir: Path,
    plan: Mapping[str, Any],
    figure_gallery: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    """Reproject legacy data-quality figures with explicit applicability.

    Finalized pipeline outputs remain immutable. This report-only projection
    reuses the exact resolved audit-table binding and current deterministic
    renderer so conditional event prevalence cannot appear as a measurement
    rate. New runs already emit the corrected source figure.
    """

    source_rows = [
        dict(row)
        for row in list(figure_gallery.get("figures") or [])
        if isinstance(row, Mapping)
    ]
    target_index = next(
        (
            index
            for index, row in enumerate(source_rows)
            if row.get("name") == "data_quality.png"
        ),
        None,
    )
    if target_index is None:
        return None
    figure_step = next(
        (
            row
            for row in list(plan.get("steps") or [])
            if isinstance(row, Mapping)
            and "figure:data_quality" in set(row.get("expected_outputs") or [])
        ),
        None,
    )
    if not isinstance(figure_step, Mapping):
        return None
    step_id = str(figure_step.get("step_id") or "").strip()
    table_inputs = [
        str(value).strip()
        for value in list(figure_step.get("inputs") or [])
        if str(value).strip().startswith("table:")
    ]
    if not step_id or len(table_inputs) != 1:
        return None
    resolved_inputs = run_dir / "resolved_inputs" / f"{step_id}.json"
    correction = {
        "code": "CONDITIONAL_EVENT_TIME_APPLICABILITY_SEPARATED",
        "source_figure": "data_quality.png",
        "renderer": "deterministic_measurement_missingness_figure",
    }
    try:
        out_dir = wrapper_dir / ".runtime" / "system_validation_figures"
        summary = run_measurement_missingness_figure(
            out_dir=out_dir,
            run_dir=run_dir,
            resolved_inputs=resolved_inputs,
            step_id=step_id,
            figure_product="data_quality",
            input_key=table_inputs[0],
        )
        image_bytes = (out_dir / "data_quality.png").read_bytes()
        source_sha256 = str(
            (summary.get("source_sha256") or {}).get(table_inputs[0]) or ""
        )
        source_rows[target_index].update(
            {
                "data_url": "data:image/png;base64,"
                + base64.b64encode(image_bytes).decode("ascii"),
                "label": (
                    "figure:data quality · applicability-aware semantic correction"
                ),
                "status": "supporting_corrected_projection",
                "projection_note": (
                    "Conditional event times separate applicable events, true "
                    "missingness within applicable stays, and non-applicable stays."
                ),
                "source_input": table_inputs[0],
                "source_sha256": source_sha256,
            }
        )
        correction.update(
            {
                "status": "corrected",
                "source_input": table_inputs[0],
                "source_sha256": source_sha256,
            }
        )
    except Exception as exc:  # fail closed by withholding the ambiguous figure
        source_rows.pop(target_index)
        correction.update(
            {
                "status": "withheld",
                "reason_code": "semantic_correction_render_failed",
                "error_type": type(exc).__name__,
            }
        )
    return {
        **dict(figure_gallery),
        "schema_version": "easyicu.system-validation-figure-gallery/1",
        "figures": source_rows,
        "embedded_count": len(source_rows),
        "source_gallery_sha256": projection_payload_sha256(figure_gallery),
        "projection_corrections": [correction],
    }


def _check_host_manuscript_delivery(
    *,
    run_dir: Path,
    plan: Mapping[str, Any],
    owners: Mapping[HostDeliveryKind, str],
    axes: Mapping[str, Any],
    gate: Dict[str, Any],
    manuscript_text: str,
    provenance: Mapping[str, Any],
    documents: List[Dict[str, Any]],
    pdf_receipt: Optional[Dict[str, Any]],
) -> set[str]:
    from easyicu.research_agent.contracts.product_files import (
        EMPTY_BIBTEX, confirmed_host_delivery_kinds, host_delivery_failure_code, verified_host_deliveries,
    )
    from easyicu.research_agent.reporting.completion import (
        MANUSCRIPT_CRITIQUE_BLOCKED, blocked_article_preview_detail, blocked_manuscript_critique_detail, completion_outcomes,
    )

    requested = confirmed_host_delivery_kinds(plan) if "deliverables" in plan else tuple(owners)
    if not requested:
        return set()
    verified = verified_host_deliveries(
        run_dir, run_id=run_dir.name, plan_sha256=canonical_sha256(plan), owners=owners,
    ) if plan else {}
    # Treat the public products as part of delivery too. Reuse the existing
    # PDF and article-provenance readers, with the same verified bytes.
    preview = verified.get("article_preview")
    preview_stop = blocked_article_preview_detail(run_dir, axes) if "article_preview" in requested else {}
    if preview_stop:
        verified.pop("article_preview", None)
    elif preview and (
        not manuscript_text.strip() or not provenance
        or not preview["manuscript_scaffold_bound.md"].startswith(manuscript_text.encode("utf-8"))
        or provenance != json.loads(preview["manuscript_provenance.json"])
    ):
        verified.pop("article_preview")
    pdf = verified.get("manuscript_pdf")
    critique_stop = blocked_manuscript_critique_detail(run_dir) if "manuscript_pdf" in requested else {}
    if critique_stop or (pdf and (
        pdf_receipt != json.loads(pdf["manuscript_pdf_receipt.json"])
        or not any(row["name"] == "manuscript_scaffold.pdf" and row["content"] == pdf["manuscript_scaffold.pdf"]
                   for row in documents)
    )):
        verified.pop("manuscript_pdf", None)
    if bibliography := verified.get("references"):
        name = "manuscript_scaffold.bib"
        documents[:] = [row for row in documents if row["name"] != name]
        documents.append({"name": name, "content": bibliography[name], "media_type": _MANUSCRIPT_DOCUMENT_SPECS[name][0]})
        if bibliography[name] == EMPTY_BIBTEX.encode("utf-8"):
            gate.setdefault("deliverable_dispositions", []).append({
                "kind": "references", "reason_code": "no_citable_references",
            })

    failures = {kind: {"reason_code": host_delivery_failure_code(kind)} for kind in requested if kind not in verified}
    if preview_stop:
        failures["article_preview"] = preview_stop
    if critique_stop:
        failures["manuscript_pdf"] = critique_stop
    gate["host_delivery_steps"] = [
        {"kind": kind, "step_id": step_id, "status": "verified" if kind in verified else "unverified",
         **failures.get(kind, {"reason_code": None})}
        for kind, step_id in owners.items()
    ]
    if failures:
        detail = preview_stop or critique_stop or next(iter(failures.values()))
        reason = detail["reason_code"]
        concern = {"manuscript_critique_concern": detail["concern"]} if reason == MANUSCRIPT_CRITIQUE_BLOCKED else {}
        gate.update(completion_outcomes({**axes, **concern, "host_delivery_failure": reason}))
        gate.update(status="blocked", reportable=False, draft_unlocked=False)
        if gate["reason"] not in WRITER_FAILURE_CODES:
            gate.update(reason=reason, manuscript_detail=detail)
        for check in gate["checks"]:
            if check["id"] in {"manuscript_ready", "publication_ready", "paper_authorized"}:
                check.update(passed=False, reason=reason)
    return set(failures)


def _projection_time_window_hours(study: Mapping[str, Any]) -> Optional[float]:
    """Project an explicit study window without inventing Planner authority."""

    if not isinstance(study.get("time_window"), Mapping) or not study.get(
        "time_window"
    ):
        return None
    return _cohort_window(study)[1]


def _write_projection(
    *,
    wrapper_dir: Path,
    study: Mapping[str, Any],
    provider: Mapping[str, Any],
    acquisition: Any,
    run_dir: Optional[Path],
    pending: Optional[Any] = None,
    blocked_reason: Optional[str] = None,
    plan_revision_source_run_id: str = "",
    plan_repair: Mapping[str, Any] | None = None,
    compiled_configuration_source_run_id: str = "",
    host_derived_covariate_bindings: Sequence[Mapping[str, Any]] = (),
) -> Dict[str, Any]:
    wrapper_dir.mkdir(parents=True, exist_ok=True)
    run_id = str(
        getattr(pending, "run_id", "")
        or (run_dir.name if run_dir else wrapper_dir.name)
    )
    axes = _readiness_axes(run_dir) if run_dir is not None else {}
    gate = _gate_from_axes(axes, pending=pending is not None)
    if "deliverables_selection" in axes:
        gate["deliverables_selection"] = axes["deliverables_selection"]
    if blocked_reason:
        gate["status"] = "blocked"
        gate["reason"] = blocked_reason
    selection = getattr(acquisition, "selection", None)
    selected_concepts = list(getattr(selection, "selected_concepts", []) or [])
    coverage = getattr(acquisition, "coverage", None)
    foundation_failure = {}
    # A blocked data foundation names its lower-layer cause as codes: the
    # acquisition owner's reason and the concept ids it could not source.
    # Concept ids are dictionary vocabulary, never patient values or paths;
    # the owner's prose ``note`` stays in the host log.
    if blocked_reason == "data_foundation_blocked":
        gate["detail"] = {
            "reason_code": _clean_text(
                getattr(acquisition, "blocked_reason_code", "")
                or "data_foundation_blocked",
                80,
            ),
            "missing_concepts": [
                _clean_text(concept, 80)
                for concept in list(
                    getattr(acquisition, "missing_concepts", ()) or ()
                )[:16]
            ],
        }
        if gate["detail"]["reason_code"] == "concept_selection_failed":
            foundation_failure = _foundation_selection_failure(selection, wrapper_dir)
    # Read after any blocked reason replaced the gate's own: a detail names
    # the cause of the reason it sits beside.
    if gate.get("reason") == "research_agent_pipeline_failed_closed" and "detail" not in gate:
        failed_closed = _failed_closed_detail(axes)
        if failed_closed is not None:
            gate["detail"] = failed_closed
    if gate["manuscript_outcome"]["status"] == "not_passed" and "manuscript_detail" not in gate:
        gate["manuscript_detail"] = _failed_closed_detail(axes)
    source = study.get("data_source")
    source = source if isinstance(source, Mapping) else {}
    reader_label = source_reader_label(source)
    run_context = {
        "run_id": run_id,
        "study_id": _clean_text(study.get("id"), 160),
        "scientific_configuration_sha256": (
            study_context_owner.scientific_configuration_sha256(study)
        ),
        "mode": "research_agent_pipeline",
        "run_type": "full",
        "engine": "easyicu.research_agent.pipeline",
        "question": _clean_text(study.get("question"), 1_200),
        "source": {
            "label": _clean_text(
                reader_label if sources.is_demo_source(source) else source.get("label"), 160,
            ),
            "database": _clean_text(source.get("database"), 64),
            # The database as readers know it ("eICU v2.0"); the registered
            # label above may carry an export id or a commit.
            "reader_label": reader_label,
            **({"stays": source["stays"]} if "stays" in source else {}),
        },
        "summary": {
            "selected_concepts": selected_concepts[:64],
            "materialized_concept_count": len(
                list(getattr(acquisition, "materialized_concepts", []) or [])
            ),
            "coverage_sufficient": bool(getattr(coverage, "sufficient", False)),
        },
        "local_first": {"uploads": 0},
        "plan_revision_source_run_id": _clean_text(
            plan_revision_source_run_id, 160
        ),
        **({"compiled_configuration_source_run_id": _clean_text(compiled_configuration_source_run_id, 160)}
           if compiled_configuration_source_run_id else {}),
    }
    cohort_summary = {
        "summary": run_context["summary"],
        "cohort": {
            "criteria": _inclusion_criteria(study),
            "exclusion_criteria": _exclusion_criteria(study),
            "target_outcome": _target_outcome(study),
            "time_window_hours": _projection_time_window_hours(study),
        },
    }
    from .research_population_summary import prepared_population_summary

    preparation = prepared_population_summary(acquisition)
    if preparation is not None:
        run_context["population_preparation"] = preparation
        cohort_summary["population_preparation"] = preparation
    # At a plan-review pause the final manifest does not exist yet.  Recover
    # the plan only from the digest-bound review authority; never fall back to
    # the mutable initial file for this browser projection.
    plan = (
        _pending_plan_authority(pending)
        if pending is not None
        else (load_current_plan_authority(run_dir) if run_dir else {})
    )
    exposure_groups = (
        project_exposure_groups(recorded_exposure_group_labels(run_dir, plan=plan))
        if run_dir is not None else None
    )
    if exposure_groups is not None:
        run_context["exposure_groups"] = exposure_groups
    from easyicu.webserver.pi_copilot.plan_decisions import (
        host_derived_covariate_bindings_for_card,
    )

    projected_host_bindings = host_derived_covariate_bindings_for_card(
        host_derived_covariate_bindings
    )
    if projected_host_bindings:
        run_context["host_derived_covariate_bindings"] = projected_host_bindings
    plan_recommendation_complete = _plan_has_complete_reviewable_recommendation(plan)
    literature_evidence = (
        load_run_literature_projection(
            run_dir=run_dir,
            run_id=run_id,
            plan=plan,
        )
        if run_dir
        else {
            "schema_version": "easyicu.web-literature-evidence/5",
            "scope": "research_plan",
            "run_id": run_id,
            "status": "unavailable",
            "citations": [],
            "step_citation_map": [],
            "mapping_status": "not_applicable",
            "integrity": {
                "path_values_returned": False,
                "patient_rows_returned": False,
            },
        }
    )
    scientific_plan_review = _load_pending_scientific_review(run_dir, pending)
    question_requirements = _load_question_requirements(run_dir, plan)
    from easyicu.webserver.pi_copilot.population_acceptance import current_review_study, population_acceptance_proposal

    proposal_study = current_review_study(study) if pending is not None else None
    population_acceptance = population_acceptance_proposal(study=proposal_study, pending=pending) if proposal_study is not None else None
    current_review_approval_allowed = _pending_plan_approval_allowed(
        run_dir=run_dir,
        pending=pending,
        plan_recommendation_complete=plan_recommendation_complete,
        population_acceptance=population_acceptance,
    )
    manuscript_path = run_dir / "manuscript_scaffold_bound.md" if run_dir else None
    manuscript_text = ""
    if manuscript_path is not None:
        try:
            manuscript_text = manuscript_path.read_text(encoding="utf-8")[
                :_MAX_MANUSCRIPT_PREVIEW
            ]
        except (FileNotFoundError, OSError, UnicodeDecodeError):
            manuscript_text = ""
    claims = _safe_claims(run_dir) if run_dir else []
    manuscript_provenance = (
        _manuscript_provenance_projection(run_dir) if run_dir else {}
    )
    figure_gallery = (
        _figure_projection(run_dir)
        if run_dir
        else {
            "kind": "figure_gallery",
            "schema_version": "easyicu.web-pipeline-figure-gallery/1",
            "status": "not_available",
            "figures": [],
            "primary_count": 0,
            "supporting_count": 0,
            "embedded_count": 0,
        }
    )
    result_tables = (
        _table_projection(run_dir, plan=plan if isinstance(plan, Mapping) else {})
        if run_dir
        else {
            "schema_version": "easyicu.web-pipeline-result-tables/1",
            "tables": [],
            "table_count": 0,
            "skipped_identifier_tables": 0,
            "preview_policy": "aggregate_tables_only_no_identifier_columns",
        }
    )
    # A static prediction run's answer is its primary model's registered
    # performance, under the authority this projection already computed.
    prediction_performance = (
        prediction_performance_projection(
            run_dir,
            plan=plan if isinstance(plan, Mapping) else {},
            gate_status=str(gate.get("status") or ""),
            paper_authorized=axes.get("paper_authorized") is True,
        )
        if run_dir
        else None
    )
    if prediction_performance is not None:
        result_tables["prediction_performance"] = prediction_performance
    evidence_index = (
        _read_json(run_dir / "evidence" / "evidence_index.json", []) if run_dir else []
    )
    evidence_count = len(evidence_index) if isinstance(evidence_index, list) else 0
    from easyicu.research_agent.contracts.product_files import (
        host_delivery_omissions, host_delivery_owners, recorded_host_delivery_owners,
    )
    from easyicu.research_agent.reporting.completion import MANUSCRIPT_CRITIQUE_BLOCKED, host_delivery_checks_apply

    delivery_active = (
        run_dir is not None and pending is None and not blocked_reason and host_delivery_checks_apply(axes)
    )
    delivery_owners = host_delivery_owners(plan)
    if run_dir is not None and not plan:
        delivery_owners = recorded_host_delivery_owners(run_dir, run_id=run_dir.name)
        delivery_owners.update(host_delivery_owners({"steps": [
            {"host_delivery_kind": row.get("kind"), "step_id": row.get("step_id")}
            for row in (axes.get("host_delivery_steps") or ()) if isinstance(row, Mapping)
        ]}))
    planned_pdf = "manuscript_pdf" in delivery_owners
    explicit_delivery = isinstance(plan.get("deliverables"), Mapping)
    omissions = host_delivery_omissions(plan)
    if omissions and pending is None and gate["analysis_outcome"]["status"] == "completed":
        gate["deliverable_dispositions"] = omissions
    try:
        pdf_receipt, manuscript_documents = _validated_manuscript_documents(
            None if (planned_pdf and not delivery_active) or (explicit_delivery and not planned_pdf) else run_dir
        )
    except ResearchPipelineRunError:
        if not planned_pdf:
            raise
        pdf_receipt, manuscript_documents = None, []
    if delivery_active:
        failed_deliveries = _check_host_manuscript_delivery(
            run_dir=run_dir, plan=plan, owners=delivery_owners, axes=axes, gate=gate, manuscript_text=manuscript_text,
            provenance=manuscript_provenance, documents=manuscript_documents, pdf_receipt=pdf_receipt,
        )
        if failed_deliveries:
            axes = {
                **axes,
                "manuscript_ready": False,
                "manuscript_draft_with_open_items": False,
                "publication_ready": False,
                "paper_authorized": False,
            }
        if "article_preview" in failed_deliveries:
            manuscript_text, manuscript_provenance, claims = "", {}, []
        if "manuscript_pdf" in failed_deliveries:
            pdf_receipt = None
            manuscript_documents = [row for row in manuscript_documents if row["name"] not in {
                "manuscript_scaffold.pdf", "manuscript_scaffold.tex", "manuscript_audit_appendix.md",
            }]
        if "references" in failed_deliveries:
            manuscript_documents = [row for row in manuscript_documents if row["name"] != "manuscript_scaffold.bib"]
    if explicit_delivery:
        if "article_preview" not in delivery_owners or not delivery_active:
            manuscript_text, manuscript_provenance, claims = "", {}, []
        if "references" not in delivery_owners or not delivery_active:
            manuscript_documents = [row for row in manuscript_documents if row["name"] != "manuscript_scaffold.bib"]

    scientific_readiness = build_scientific_readiness_projection(
        run_id=run_id,
        run_dir=run_dir,
        axes=axes,
        literature_evidence=literature_evidence,
        study=study,
    ).model_dump(mode="json")
    pending_requests = []
    if pending is not None:
        pending_requests = [
            {
                "review_id": request.review_id,
                "kind": request.kind,
                "reason_code": _clean_text(
                    _pending_review_reason_code(
                        request=request,
                        plan_recommendation_complete=plan_recommendation_complete,
                        scientific_plan_review=scientific_plan_review,
                        population_acceptance=population_acceptance,
                        host_icd_source_required=_pending_icd_source_required(run_dir, pending),
                    ),
                    160,
                ),
                "summary": run_artifact_disclosure.browser_review_summary(request.summary),
                "authority_sha256": request.authority_sha256,
                "approval_allowed": plan_recommendation_complete and current_review_approval_allowed,
                "review_score": (
                    request.payload.get("review_score")
                    if isinstance(request.payload, Mapping)
                    else None
                ),
                "finding_codes": (
                    list(
                        dict.fromkeys(
                            [
                                *list(request.payload.get("finding_codes") or ()),
                                *(
                                    ["REVIEWABLE_PLAN_SPECIFICATION_MISSING"]
                                    if not plan_recommendation_complete
                                    else []
                                ),
                            ]
                        )
                    )[:40]
                    if isinstance(request.payload, Mapping)
                    else []
                ),
            }
            for request in pending.requests
        ]
    repair_detail = safe_stop_coordinates({"plan_repair": plan_repair})
    if repair_detail:
        gate["detail"] = {**(gate.get("detail") or {}), "reason_code": gate["reason"], **repair_detail}
    source = study.get("data_source")
    if run_dir is not None and (failure := writer_stop(axes.get("writer_stop"))) and failure.get("stage") == "write":
        from easyicu.webserver.hosted import require_instance_path

        write_writer_failure_receipt(wrapper_dir, failure, check_path=require_instance_path)
    gate["next_actions"] = project_stop_next_actions(
        gate, pending_reason_codes=[item["reason_code"] for item in pending_requests],
        database=source.get("database") if isinstance(source, Mapping) else None,
        report_rewrite_available=(
            run_dir is not None and gate["reason"] in {MANUSCRIPT_CRITIQUE_BLOCKED, *WRITER_FAILURE_CODES}
            and gate["analysis_outcome"]["status"] == "completed"
            and _report_rewrite_inputs_ready(wrapper_dir, run_dir)
        ),
    )
    system_validation_applicable = bool(
        run_dir is not None
        and axes.get("execution_complete")
        and not axes.get("manuscript_ready")
        and not axes.get("paper_authorized")
    )
    source_manifest = {
        "schema_version": "easyicu.web-research-pipeline-projection/1",
        **(_exhausted_plan_review_projection(pending) if current_review_approval_allowed else {}),
        "source": run_context["source"],
        "submission_profile_ref": recorded_submission_profile_ref(
            manifest=_read_json(run_dir / "manifest.json", {}) if run_dir else None,
            requests=pending.requests if pending is not None else (),
        ),
        "engine": "easyicu.research_agent.pipeline",
        "run_id": run_id,
        "status": "human_review_pending" if pending is not None else gate["status"],
        "resume_scope": getattr(pending, "resume_scope", None),
        "research_input_state": research_input_state(run_dir),
        "plan_revision_source_run_id": _clean_text(
            plan_revision_source_run_id, 160
        ),
        "plan_revision_nonconvergent": any(
            item.get("reason_code") == "agent_plan_revision_nonconvergent"
            for item in pending_requests
        ),
        "pending_reviews": pending_requests,
        "trace_timings": _trace_timings_projection(
            run_dir, source=run_context.get("source"), plan=plan,
        ),
        "plan_approval_allowed": bool(
            pending_requests
            and all(item.get("approval_allowed", True) for item in pending_requests)
            and plan_recommendation_complete
            and current_review_approval_allowed
        ),
        "scientific_plan_review_status": (
            scientific_plan_review.get("status")
            if plan_recommendation_complete
            else "changes_required"
        ),
        "scientific_plan_review_score": scientific_plan_review.get("score"),
        "readiness": axes,
        "scientific_readiness_status": scientific_readiness["status"],
        "evidence_count": evidence_count,
        "result_table_count": result_tables.get("table_count", 0),
        "figure_count": len(figure_gallery.get("figures") or []),
        "manuscript_document_count": len(manuscript_documents),
        "draft_pdf_available": any(
            row.get("name") == "manuscript_scaffold.pdf" for row in manuscript_documents
        ),
        "system_validation_report_available": system_validation_applicable,
        "system_validation_document_count": (1 if system_validation_applicable else 0),
        "provider": {
            key: provider.get(key)
            for key in (
                "provider",
                "model",
                "client",
                "provider_gate",
                "credential_fingerprint",
            )
            if provider.get(key) is not None
        },
        "path_values_returned": False,
        "provider_usage": _provider_usage_projection(wrapper_dir),
        **foundation_failure,
        **(
            {"host_derived_covariate_bindings": projected_host_bindings}
            if projected_host_bindings
            else {}
        ),
    }
    from .scientific_review_metadata import recorded_review_metadata

    source_manifest["scientific_review"] = recorded_review_metadata(run_dir, source)
    if manuscript_provenance:
        source_manifest["scientific_review"]["manuscript_preview"] = {
            "sha256": hashlib.sha256(manuscript_text.encode("utf-8")).hexdigest(),
            "manuscript_sha256": manuscript_provenance["manuscript_sha256"],
        }
    payloads: Dict[str, Dict[str, Any]] = {
        "run_context.json": run_context,
        "cohort_summary.json": cohort_summary,
        "quality_gate.json": {"gate": gate, "quality": []},
        "agent_plan.json": dict(plan) if isinstance(plan, Mapping) else {},
        "literature_evidence.json": literature_evidence,
        **(
            {"scientific_plan_review.json": scientific_plan_review}
            if scientific_plan_review
            else {}
        ),
        **question_requirements,
        "scientific_readiness.json": scientific_readiness,
        "manuscript_draft.json": {
            "run_id": run_id,
            "status": "locked_pending_human_review",
            "question": run_context["question"],
            "claims": claims,
            "sentences": [],
            "markdown_preview": manuscript_text,
            "source": "research_agent_manuscript_scaffold_bound",
        },
        **(
            {"manuscript_provenance.json": manuscript_provenance}
            if manuscript_provenance
            else {}
        ),
        "figure_gallery.json": figure_gallery,
        "result_tables.json": result_tables,
        "source_run_manifest.json": source_manifest,
    }
    if explicit_delivery and "article_preview" not in delivery_owners:
        payloads.pop("manuscript_draft.json")
    if pending is None and any(row["kind"] == "references" for row in omissions):
        payloads.pop("literature_evidence.json")
        (wrapper_dir / "literature_evidence.json").unlink(missing_ok=True)
    from .data_provenance_projection import load_data_provenance_projection
    payloads["data_provenance.json"] = load_data_provenance_projection(run_dir)
    system_figure_gallery = None
    if run_dir is not None and axes.get("execution_complete"):
        system_figure_gallery = _system_validation_figure_gallery(
            wrapper_dir=wrapper_dir,
            run_dir=run_dir,
            plan=plan if isinstance(plan, Mapping) else {},
            figure_gallery=figure_gallery,
        )
        if system_figure_gallery is not None:
            payloads["system_validation_figure_gallery.json"] = system_figure_gallery
    if pdf_receipt is not None:
        payloads["manuscript_pdf_receipt.json"] = pdf_receipt
    system_validation_html: Optional[str] = None
    privacy_scan = run_artifact_disclosure.scan_browser_projection(payloads)
    if privacy_scan["passed"] and system_validation_applicable:
        system_report = build_system_validation_report(
            run_id=run_id,
            projections=payloads,
            run_status=_read_json(run_dir / "run_status.json", {}),
            review_checkpoint=_read_json_with_digest(
                run_dir / "human_review_checkpoint.json"
            ),
            provider_usage=(
                source_manifest["provider_usage"]
                if (source_manifest["provider_usage"] or {}).get("accounting_complete")
                else None
            ),
            projection_privacy_passed=True,
        )
        system_report_payload = system_report.model_dump(mode="json")
        system_validation_html = render_system_validation_html(
            system_report,
            figure_gallery=system_figure_gallery or figure_gallery,
        )
        system_validation_receipt = build_system_validation_receipt(
            report_payload=system_report_payload,
            html_bytes=system_validation_html.encode("utf-8"),
        )
        payloads["system_validation_report.json"] = system_report_payload
        payloads["system_validation_report_receipt.json"] = system_validation_receipt
        privacy_scan = run_artifact_disclosure.scan_browser_projection(
            {
                **payloads,
                "system_validation_report.html": system_validation_html,
            }
        )
    if not privacy_scan["passed"]:
        payloads = run_artifact_disclosure.privacy_blocked_projection(
            run_context=run_context,
            scan=privacy_scan,
        )
        gate = dict(payloads["quality_gate.json"]["gate"])
        source_manifest = {
            "schema_version": "easyicu.web-research-pipeline-projection/1",
            "engine": "easyicu.research_agent.pipeline",
            "run_id": run_id,
            "status": "blocked",
            "provider": source_manifest["provider"],
            "path_values_returned": False,
            "projection_withheld": True,
        }
        payloads["source_run_manifest.json"] = source_manifest
        system_validation_html = None
    for name, payload in payloads.items():
        _write_json(wrapper_dir / name, payload)
    # A resumed wrapper can still contain exports from its last projection.
    # Purge those without a current validated document or JSON payload.
    for name in (*_RUN_DOCUMENT_SPECS, "manuscript_draft.json", "manuscript_provenance.json", "manuscript_pdf_receipt.json"):
        if name not in payloads:
            (wrapper_dir / name).unlink(missing_ok=True)
    document_rows: List[Dict[str, Any]] = []
    if privacy_scan["passed"]:
        for document in manuscript_documents:
            target = wrapper_dir / str(document["name"])
            target.write_bytes(bytes(document["content"]))
            document_rows.append(_artifact_record(target))
        if system_validation_html is not None:
            target = wrapper_dir / "system_validation_report.html"
            target.write_text(system_validation_html, encoding="utf-8")
            document_rows.append(_artifact_record(target))
    artifact_rows = [
        *[_artifact_record(wrapper_dir / name) for name in payloads],
        *document_rows,
    ]
    ledger = {
        "schema_version": "easyicu.web-research-pipeline-ledger/1",
        "run_id": run_id,
        "run_type": "full",
        "engine": "easyicu.research_agent.pipeline",
        "status": gate["status"],
        "artifacts": artifact_rows,
        "provider": source_manifest["provider"],
        "pipeline_evidence_count": evidence_count,
        "privacy": {
            "patient_rows_in_projection": False,
            "identifier_columns_withheld": (
                result_tables.get("skipped_identifier_tables", 0)
                if privacy_scan["passed"]
                else True
            ),
            "path_values_returned": False,
            "projection_scan_passed": bool(privacy_scan["passed"]),
        },
    }
    _write_json(wrapper_dir / "evidence_ledger.json", ledger)
    artifacts = [*artifact_rows, _artifact_record(wrapper_dir / "evidence_ledger.json")]
    return {
        "run_id": run_id,
        "study_id": run_context["study_id"],
        "mode": "research_agent_pipeline",
        "run_type": "full",
        "engine": "easyicu.research_agent.pipeline",
        "project_dir": str(wrapper_dir),
        "gate": gate,
        "provider": source_manifest["provider"],
        "research_input_state": project_research_input_state(
            source_manifest.get("research_input_state")
        ),
        "artifacts": artifacts,
        "human_review_pending": pending is not None,
        "pending_reviews": pending_requests,
        "trace_timings": source_manifest.get("trace_timings") or [],
        "uploads": 0,
    }


def _remove_local_recovery(wrapper_dir: Path) -> None:
    remove_recovery_seed(wrapper_dir)
    unregister_pipeline_work_root_if_unused(Path(wrapper_dir).parent.parent)


def _register_recoverable_work_root(root: Path) -> None:
    """Register ``root`` for review discovery, or stop under the owner's reason."""

    try:
        register_pipeline_work_root(root)
    except WebReviewWorkRootCapacityError as exc:
        raise ResearchPipelineRunError(
            "research_pipeline_review_recovery_capacity_full",
            "Every project folder kept for plan-review recovery may still hold a "
            "paused review that the recovery index has not recorded, so this run "
            "could not keep its own review recoverable. No plan was generated and "
            "no analysis was run. Reopen the paused reviews of earlier projects, "
            "or reconnect the storage that holds them, and start the run again.",
        ) from exc


def _start_web_provider_hard_stop(
    *,
    wrapper_dir: Path,
    job_id: str,
    declaration_sha256: str,
    budget_mode: str = "full_reviewed",
    ledger_name: str = "provider_hard_stop_ledger.json",
) -> Any:
    """Start the one durable Provider task shared by acquisition and Pipeline."""

    from easyicu.research_agent.authority.provider_hard_stop import (
        ProviderHardStopLedger,
    )

    runtime_dir = wrapper_dir / ".runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        runtime_dir.chmod(0o700)
    except OSError:
        pass
    task_id = f"web-{_slug(job_id)}"
    safe_ledger_name = Path(str(ledger_name or "")).name
    if not safe_ledger_name.endswith(".json"):
        raise ResearchPipelineRunError(
            "research_pipeline_provider_ledger_name_invalid",
            "The server-owned Provider ledger name is invalid.",
        )
    ledger = ProviderHardStopLedger(
        path=(runtime_dir / safe_ledger_name).resolve(),
        task_ids=(task_id,),
        limits=provider_adapter.web_research_agent_hard_stop_limits(budget_mode),
        batch_id=task_id,
        declaration_sha256=declaration_sha256,
    )
    return ledger.start_task(task_id)


def _web_provider_progress_task(task: Any, job: Any) -> Any:
    """Observe this job's transport attempts without changing its ledger."""
    from easyicu.research_agent.authority.provider_hard_stop import TaskProviderHardStop

    def observe(event: Mapping[str, object]) -> None:
        phase = event.get("phase")
        call_id = event.get("call_id")
        attempt = event.get("attempt")
        if (phase not in {"failed", "waiting", "started", "continued"}
                or not isinstance(call_id, str)
                or not re.fullmatch(r"[0-9a-f]{32}", call_id)
                or type(attempt) is not int or not 1 <= attempt <= 1000):
            return
        payload: Dict[str, Any] = {
            "type": "progress", "step": "provider_transport_retry",
            "status": "complete" if phase == "continued" else "running",
            "retry_phase": phase, "retry_id": call_id, "current": attempt,
        }
        wait = event.get("wait_seconds")
        if isinstance(wait, (int, float)) and not isinstance(wait, bool) and math.isfinite(wait) and 0 <= wait <= 86400:
            payload["wait_seconds"] = wait
        job.emit(payload)

    return TaskProviderHardStop(task.ledger, task.task_id, observer=observe)


def _web_provider_task_for_job(job: Any, *, existing: Any, start: Callable[[], Any]) -> Any:
    """Keep the recovery owner's exact task object when a job continues."""
    return existing if existing is not None else _web_provider_progress_task(start(), job)


def _finish_web_provider_hard_stop(
    task: Optional[Any],
    *,
    error: Optional[str] = None,
) -> None:
    """Idempotently close one Web task with a closed diagnostic category."""

    if task is None:
        return
    snapshot = task.ledger.snapshot()
    rows = snapshot.get("tasks")
    current = next(
        (
            row
            for row in (rows if isinstance(rows, list) else [])
            if isinstance(row, Mapping) and row.get("task_id") == task.task_id
        ),
        None,
    )
    if isinstance(current, Mapping) and current.get("status") in {
        "completed",
        "failed",
        "batch_canary_blocked",
        "budget_exhausted",
    }:
        return
    task.finish(error=error)


def _write_terminal_projection(*, job: Any, provider_task: Any, **kwargs: Any) -> Dict[str, Any]:
    """Settle terminal usage, retaining an active task only for recovery."""
    run_dir = kwargs["run_dir"]
    axes = _readiness_axes(run_dir)
    gate = _gate_from_axes(axes, pending=False)
    gate["detail"] = _failed_closed_detail(axes)
    try:
        recoverable_execution_stop(job, run_dir, {"gate": gate})
    except RecordedProviderStop:
        _write_projection(**kwargs)
        raise
    _finish_web_provider_hard_stop(provider_task)
    return _write_projection(**kwargs)


def raw_preparation_review_owner(run_id: Any, study_context_id: str) -> tuple[Any, Mapping[str, Any]]:
    """Return the host's exact paused review and study, without deciding it."""
    key = _clean_text(run_id, 160)
    entry = _PENDING_REVIEWS.get(key)
    if entry is not None:
        pending, study = entry.pending, entry.study
    else:
        try:
            record = get_review_recovery_record(key)
            if record is None:
                raise ValueError("raw_preparation_review_unavailable")
            pending, study = pending_from_record(record), record.study
        except WebReviewRecoveryError as exc:
            raise ValueError("raw_preparation_review_unavailable") from exc
    if (not isinstance(study, Mapping) or _clean_text(study.get("id"), 160) != study_context_id
            or str(pending.run_id) != key):
        raise ValueError("raw_preparation_review_study_mismatch")
    return pending, study


def _deferred_review_scope(*, pending: Any, study_context_id: str) -> Optional[Dict[str, Any]]:
    """Expose and reverify only a recipe bound by the paused request authority."""
    marked = any(
        isinstance(getattr(request, "payload", None), Mapping)
        and isinstance(request.payload.get("plan_review_authority"), Mapping)
        and "first_observed_deferred_recipe" in (
            request.payload["plan_review_authority"].get("evidence_sha256") or {}
        )
        for request in pending.requests
    )
    if not marked:
        return None
    from easyicu.webserver.first_observed_deferred_recipe import project_pending_first_observed_review
    try:
        result = project_pending_first_observed_review(
            run_dir=Path(pending.run_dir), pending=pending, study_context_id=study_context_id,
        )
        if not isinstance(result, dict):
            raise ValueError("deferred_review_projection_invalid")
        return result
    except Exception:
        return {"schema_version": "easyicu.first-observed-review-scope/1", "verified": False}


def pending_review(run_id: Any) -> Optional[Dict[str, Any]]:
    from easyicu.webserver.research_append_run import pending_append_review
    from easyicu.webserver.pi_copilot.population_preparation import population_preparation_proposal

    key = _clean_text(run_id, 160)
    if key.startswith("append-"):
        return pending_append_review(key)
    entry = _PENDING_REVIEWS.get(key)
    if entry is None:
        try:
            record = get_review_recovery_record(key)
            if record is None:
                return None
            pending = pending_from_record(record)
            study = record.study
            credential_source = record.credential_source
            budget_mode = record.budget_mode
            provider_name = _clean_text(record.provider_meta.get("provider"), 64)
            wrapper_dir = Path(record.wrapper_dir)
        except WebReviewRecoveryError:
            return None
    else:
        pending = entry.pending
        study = entry.study
        credential_source = entry.credential_source
        budget_mode = entry.budget_mode
        provider_name = _clean_text(entry.provider.get("provider"), 64)
        wrapper_dir = entry.wrapper_dir
    source_manifest = _read_json(wrapper_dir / "source_run_manifest.json", {})
    revision_nonconvergent = bool(
        isinstance(source_manifest, Mapping)
        and source_manifest.get("plan_revision_nonconvergent") is True
    )
    reviewed_plan = _pending_plan_authority(pending)
    plan_recommendation_complete = _plan_has_complete_reviewable_recommendation(reviewed_plan)
    run_dir = Path(pending.run_dir)
    scientific_plan_review = _load_pending_scientific_review(run_dir, pending)
    from easyicu.webserver.pi_copilot.population_acceptance import current_review_study, population_acceptance_proposal
    from easyicu.webserver.pi_copilot.population_spec_review import host_stated_population, reviewed_population_spec

    proposal_study = current_review_study(study) if pending is not None else None
    population_acceptance = population_acceptance_proposal(study=proposal_study, pending=pending) if proposal_study is not None else None
    current_review_approval_allowed = _pending_plan_approval_allowed(
        run_dir=run_dir,
        pending=pending,
        plan_recommendation_complete=plan_recommendation_complete,
        population_acceptance=population_acceptance,
    )
    deferred_scope = _deferred_review_scope(pending=pending, study_context_id=_clean_text(study.get("id"), 160))
    if deferred_scope is not None and deferred_scope.get("verified") is not True:
        current_review_approval_allowed = False
    return {
        **({"deferred_input_scope": deferred_scope} if deferred_scope is not None else {}),
        **(_exhausted_plan_review_projection(pending) if current_review_approval_allowed else {}),
        "run_id": pending.run_id,
        "plan_sha256": canonical_sha256(reviewed_plan) if reviewed_plan else None,
        "deliverables": reviewed_plan.get("deliverables"),
        "deliverables_require_article": (
            (reviewed_plan.get("design_selection") or {}).get("execution_tier") == "first_result"
            or any(request.payload.get("reason") == "first_result_delivery_requires_article" for request in pending.requests)
        ),
        "study_id": _clean_text(study.get("id"), 160),
        "scientific_configuration_sha256": (
            study_context_owner.scientific_configuration_sha256(study)
        ),
        "resume_scope": pending.resume_scope,
        "credential_source": credential_source,
        "provider": provider_name,
        "budget_mode": budget_mode,
        "submission_profile_ref": recorded_submission_profile_ref(requests=pending.requests),
        "research_input_state": (
            project_research_input_state(source_manifest["research_input_state"])
            if isinstance(source_manifest, Mapping) and "research_input_state" in source_manifest
            else research_input_state(run_dir)
        ),
        "resumable_here": bool(pending.resumable_here),
        "requests": [
            {
                "review_id": request.review_id,
                "kind": request.kind,
                "summary": run_artifact_disclosure.browser_review_summary(request.summary),
                "authority_sha256": request.authority_sha256,
                "reason_code": _clean_text(
                    "plan_icd_source_unverified"
                    if not scientific_plan_review and _pending_icd_source_required(run_dir, pending)
                    else "agent_plan_revision_nonconvergent"
                    if revision_nonconvergent
                    else _pending_review_reason_code(
                        request=request,
                        plan_recommendation_complete=plan_recommendation_complete,
                        scientific_plan_review=scientific_plan_review,
                        population_acceptance=population_acceptance,
                        host_icd_source_required=_pending_icd_source_required(run_dir, pending),
                    ),
                    160,
                ),
                "approval_allowed": plan_recommendation_complete and current_review_approval_allowed,
                "review_score": (
                    request.payload.get("review_score")
                    if isinstance(request.payload, Mapping)
                    else None
                ),
                "finding_codes": (
                    list(
                        dict.fromkeys(
                            [
                                *list(request.payload.get("finding_codes") or ()),
                                *(
                                    ["REVIEWABLE_PLAN_SPECIFICATION_MISSING"]
                                    if not plan_recommendation_complete
                                    else []
                                ),
                            ]
                        )
                    )[:40]
                    if isinstance(request.payload, Mapping)
                    else []
                ),
            }
            for request in pending.requests
        ],
        "plan_approval_allowed": plan_recommendation_complete and current_review_approval_allowed,
        "scientific_plan_review": scientific_plan_review,
        "population_preparation": population_preparation_proposal(
            study=proposal_study, run_id=pending.run_id, requests=pending.requests,
        ) if proposal_study is not None else None,
        "population_acceptance": population_acceptance,
        "reviewed_population_spec": reviewed_population_spec(
            run_dir=run_dir, pending=pending, study_context_id=_clean_text(study.get("id"), 160)
        ),
        "host_stated_population": host_stated_population(run_dir=run_dir, pending=pending),
        "planning_coordinate_readings": planning_coordinate_readings.load_planning_coordinate_readings(
            wrapper_dir,
            context_columns=planning_coordinate_readings.planned_context_columns(run_dir),
        ),
        **_pending_question_requirements(run_dir, pending),
        # What each level code of a grouped exposure names; ``None`` when the
        # run's grouping record cannot be read, which the card reports.
        "exposure_group_labels": recorded_exposure_group_labels(
            run_dir, plan=_pending_plan_authority(pending),
        ),
        "exposure_group_labels_recorded": (
            run_dir / EXPOSURE_GROUPINGS_FILENAME
        ).is_file(),
        **(
            {"host_derived_covariate_bindings": list(source_manifest["host_derived_covariate_bindings"])}
            if isinstance(source_manifest, Mapping)
            and isinstance(source_manifest.get("host_derived_covariate_bindings"), list)
            and source_manifest.get("host_derived_covariate_bindings")
            else {}
        ),
    }


def _load_plan_revision_source_review(
    *,
    study: Mapping[str, Any],
    project_root: Optional[str],
    source_run_id: str,
) -> PlanScientificReview:
    """Load the exact digest-verified review that seeds one plan revision."""

    history = agent_runs.list_run_history(
        study_id=_clean_text(study.get("id"), 160),
        project_root=project_root,
        limit=100,
    )
    source_row = next(
        (
            row
            for row in history.get("runs", [])
            if _clean_text(row.get("run_id"), 160) == source_run_id
        ),
        None,
    )
    if not isinstance(source_row, Mapping):
        raise ResearchPipelineRunError(
            "plan_revision_source_not_found",
            "The exact prior scientific review could not be found.",
        )
    current_digest = study_context_owner.scientific_configuration_sha256(study)
    if _clean_text(source_row.get("scientific_configuration_sha256"), 80) != (
        current_digest
    ):
        raise ResearchPipelineRunError(
            "plan_revision_source_configuration_superseded",
            "The scientific setup changed after the reviewed plan; its repair contract cannot be reused.",
        )
    source_record = agent_runs.read_run_record(str(source_row.get("project_dir") or ""))
    review_payload = (
        None
        if isinstance(source_record, RunRecordReadError)
        else source_record.artifact_payloads.get("scientific_plan_review.json")
    )
    if not isinstance(review_payload, Mapping):
        raise ResearchPipelineRunError(
            "plan_revision_scientific_review_missing",
            "The prior run has no digest-verified scientific review to compile.",
        )
    parsed_review = PlanScientificReview.model_validate(review_payload)
    if parsed_review.approval_allowed:
        raise ResearchPipelineRunError(
            "plan_revision_source_not_changes_required",
            "Only a non-approvable scientific review may seed a fresh plan revision.",
        )
    if plan_revision_blocker_codes(parsed_review.findings):
        raise ResearchPipelineRunError(
            "plan_revision_owner_resolution_required",
            "The prior review contains blocking findings outside Planner ownership. "
            "Resolve the runtime, source, authority or independent-review gap "
            "before requesting another plan from the unchanged study.",
        )
    return parsed_review


def _carried_exposure_decisions(
    *,
    study: Mapping[str, Any],
    project_root: Optional[str],
    change_request: Optional[PlanChangeRequest],
    source_run_id: str,
) -> list[dict[str, Any]]:
    """The researcher's exposure-arrangement answers a revised plan is judged on (B29).

    The answer this request carries, any typed ``ROSTER_ARRANGEMENT_CHOICE``
    confirmation recorded on ``study``, and those the source plan's own
    planning record carried, so a later revision of the same study does not
    ask again. A source record that cannot be read carries none: the choice
    is then offered again, never assumed.
    """

    from easyicu.webserver.pi_copilot import plan_decisions, plan_review_progress

    decisions: list[dict[str, Any]] = []
    if change_request is not None and change_request.exposure_decision is not None:
        decisions.append(change_request.exposure_decision.model_dump(mode="json"))
    run_ids = list(
        dict.fromkeys(
            value
            for value in (
                change_request.source_run_id if change_request is not None else "",
                source_run_id,
            )
            if value
        )
    )
    has_typed_arrangement = plan_decisions.decision_is_resolved(
        study, plan_decisions.ROSTER_ARRANGEMENT_DECISION
    )
    rows: list[Any] = []
    if run_ids or has_typed_arrangement:
        rows = list(
            agent_runs.list_run_history(
                study_id=_clean_text(study.get("id"), 160),
                project_root=project_root,
                limit=100,
            ).get("runs", [])
        )
    records_by_run_id: dict[str, Mapping[str, Any]] = {}

    def _payloads_for_run(candidate_run_id: str) -> Mapping[str, Any]:
        if candidate_run_id in records_by_run_id:
            return records_by_run_id[candidate_run_id]
        row = next(
            (item for item in rows if _clean_text(item.get("run_id"), 160) == candidate_run_id),
            None,
        )
        record = (
            agent_runs.read_run_record(str(row.get("project_dir") or ""))
            if isinstance(row, Mapping)
            else None
        )
        loaded = (
            {}
            if record is None or isinstance(record, RunRecordReadError)
            else record.artifact_payloads
        )
        records_by_run_id[candidate_run_id] = loaded
        return loaded

    if has_typed_arrangement:
        progress_receipt = plan_review_progress._receipt(study)
        progress_run_id = (
            progress_receipt.run_id
            if progress_receipt is not None
            and progress_receipt.study_id == str(study.get("id") or "")
            else ""
        )
        system_option = (
            progress_receipt.system_choices.get(plan_decisions.ROSTER_ARRANGEMENT_DECISION)
            if progress_run_id else None
        )
        ordered_candidates = list(
            dict.fromkeys(
                value
                for value in (
                    progress_run_id if system_option else "",
                    *run_ids,
                    progress_run_id,
                    *(_clean_text(item.get("run_id"), 160) for item in rows if isinstance(item, Mapping)),
                )
                if value
            )
        )
        for candidate_run_id in ordered_candidates:
            pair = plan_decisions.extract_roster_arrangement_pair(
                _payloads_for_run(candidate_run_id)
            )
            if pair is None:
                continue
            primary_col, additional_cols = pair
            recorded = plan_decisions.recorded_roster_arrangement_decision(
                study,
                primary=primary_col,
                additional=additional_cols,
                source_run_id=candidate_run_id,
            )
            if recorded is not None:
                if candidate_run_id == progress_run_id and recorded["option"] == system_option:
                    recorded["source"] = "system"
                decisions.append(recorded)
                break
    for run_id in run_ids:
        payload = _payloads_for_run(run_id).get(QUESTION_REQUIREMENTS_FILENAME)
        try:
            carried = (
                recorded_exposure_decisions(thaw_payload(payload))
                if isinstance(payload, Mapping)
                else ()
            )
        except ValueError:
            carried = ()
        decisions.extend(item.model_dump(mode="json") for item in carried)
    unique: dict[frozenset[str], dict[str, Any]] = {}
    for item in decisions:
        # One answer per exposure set: the newest (this request's or recorded confirmation) wins.
        unique.setdefault(frozenset((item["primary"], *item["additional"])), item)
    return list(unique.values())


def _agent_plan_revision_codes(
    review: PlanScientificReview | Mapping[str, Any],
) -> tuple[str, ...]:
    """Return the exact system-owned defect set from one scientific review."""

    facts = (
        review.facts
        if isinstance(review, PlanScientificReview)
        else review.get("facts")
    )
    facts = facts if isinstance(facts, Mapping) else {}
    buckets = facts.get("remediation_buckets")
    buckets = buckets if isinstance(buckets, Mapping) else {}
    return tuple(
        sorted(
            {
                _clean_text(value, 160)
                for value in list(buckets.get("agent_plan_revision") or ())
                if _clean_text(value, 160)
            }
        )
    )


def _mark_nonconvergent_plan_revision(
    pending: Any,
    *,
    source_codes: Sequence[str],
    current_review: Mapping[str, Any],
) -> Any:
    """Stop an automatic revision whose Agent-owned defects did not shrink."""

    source = frozenset(_clean_text(value, 160) for value in source_codes)
    current = frozenset(_agent_plan_revision_codes(current_review))
    if not source or current < source:
        return pending
    if current_review.get("approval_allowed") is True:
        # No blocker remains: the codes that did not shrink are non-blocking
        # review items. They do not stop approval; the plan's revision log
        # records that the automatic revision did not converge on them.
        return pending.model_copy(update={"requests": tuple(
            request.model_copy(update={"payload": {
                **(dict(request.payload) if isinstance(request.payload, Mapping) else {}),
                "revision_log": [
                    *list(
                        (request.payload or {}).get("revision_log") or ()
                        if isinstance(request.payload, Mapping) else ()
                    ),
                    {
                        "event": "agent_plan_revision_not_converged_non_blocking",
                        "source_agent_plan_revision_codes": sorted(source),
                        "current_agent_plan_revision_codes": sorted(current),
                    },
                ],
            }})
            for request in pending.requests
        )})
    requests = tuple(
        request.model_copy(
            update={
                "payload": {
                    **(
                        dict(request.payload)
                        if isinstance(request.payload, Mapping)
                        else {}
                    ),
                    "reason": "agent_plan_revision_nonconvergent",
                    "approval_allowed": False,
                    "source_agent_plan_revision_codes": sorted(source),
                    "current_agent_plan_revision_codes": sorted(current),
                }
            }
        )
        for request in pending.requests
    )
    return pending.model_copy(update={"requests": requests})


def _compile_plan_revision_contract(
    *,
    study: Mapping[str, Any],
    project_root: Optional[str],
    source_run_id: str,
) -> str:
    """Compile an exact prior review into an Agent-owned revision contract.

    An empty return value is intentional: it means the prior non-approvable
    review contains only study-authority, external-evidence, or independent-
    review findings, so the next attempt must be a fully fresh Plan rather than
    a constrained revision of the old one.
    """

    review = _load_plan_revision_source_review(
        study=study,
        project_root=project_root,
        source_run_id=source_run_id,
    )
    return render_agent_plan_revision_contract(review)


@dataclass(frozen=True)
class _CandidatePlanMaterializationAuthority:
    """Exact metadata-only Plan coordinates accepted for data preparation."""

    primary_exposure: Optional[str]
    target_outcome: Optional[str]
    outcome_concepts: tuple[str, ...]
    contract: str
    primary_cohort_selection_mode: CohortSelectionMode
    primary_exposure_aggregation: Optional[str] = None
    baseline_requirements: Optional[AcceptedBaselineRequirements] = None
    population_requirements: Optional[PlanPopulationRequirements] = None
    analysis_inputs: Optional[AcceptedAnalysisInputs] = None
    # The exposure groupings the candidate formed, when its run was asked.
    exposure_groupings: Optional[PlanningRunGroupings] = None
    # The accepted steps that cannot run without patient groups
    # (``contracts.patient_grouping_need.steps_needing_patient_groups``).
    patient_grouping_steps: tuple[str, ...] = ()
    primary_cohort_definition: Optional[Mapping[str, Any]] = None
    source_time_axis: Any = None
    # The literature the candidate was planned on, bound by its checkpoint.
    preplan_literature: Optional[dict[str, Any]] = None
    # The criteria the candidate stated but could not apply, carried into the
    # execution plan by the host (planning.carried_population, S1751).
    carried_population_limitations: Optional[dict[str, Any]] = None


def _reviewed_candidate_literature(checkpoint: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """The package-bound Planner plans again on the literature the researcher reviewed.

    The candidate checkpoint binds its plan handoff, which carries the exact
    pre-plan bundle.  Seeding the preparation run with it replaces a second
    live search (11-03 eICU walk: 3.4 minutes, twice) whose results could
    differ from the reviewed plan.  A checkpoint without a handoff seeds
    nothing, and the run searches as before.
    """
    if "plan_handoff" not in checkpoint:
        return None
    from easyicu.research_agent.literature import LiteratureBundle
    from easyicu.research_agent.orchestration.human_review_checkpoint import HumanReviewCheckpoint

    try:
        raw = HumanReviewCheckpoint.model_validate(checkpoint).plan_handoff.get("preplan_literature")
        bundle = LiteratureBundle.model_validate(raw) if raw is not None else None
    except ValueError as exc:
        raise ResearchPipelineRunError(
            "candidate_plan_materialization_authority_invalid",
            "The candidate plan's reviewed literature failed its checkpoint binding.",
        ) from exc
    return bundle.model_dump(mode="json") if bundle is not None else None


def _candidate_population_limitations(cohort, checkpoint: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """The candidate's unapplied criteria, with concepts from its sealed population review."""
    from easyicu.research_agent.orchestration.human_review_checkpoint import HumanReviewCheckpoint
    from easyicu.research_agent.planning.carried_population import candidate_population_limitations

    try:
        requests = HumanReviewCheckpoint.model_validate(checkpoint).requests
    except ValueError:
        # An unreadable review keeps every criterion, carried by its words alone.
        requests = ()
    return candidate_population_limitations(
        cohort_unapplied=cohort.unapplied_population_criteria, review_requests=requests,
    )


def _require_no_unsigned_case_duration(review):
    """A pending candidate cannot authorize SIC landmark case-field reads."""
    if review.facts.get("database_case_duration_review") is not None:
        raise ResearchPipelineRunError(
            "case_duration_plan_approval_required",
            "The selected case-duration landmark needs the complete signed research plan before case fields can be read.",
        )


def _reviewed_candidate_source_time_axis(*, review, preferences, export_path):
    """Reverify reviewed source coordinates; this grants no analysis authority."""
    from easyicu.databases.research_approval import TIME_ORIGIN_REVIEW_FIELD
    from easyicu.databases.research_requirements import TimeOriginSelection
    from easyicu.databases.time_origin import SourceTimeAxisBinding
    from easyicu.research_agent.research_context.export_selection import SourceIdentity
    from easyicu.webserver.time_origin_source_authority import attest_registered_export_time_origin

    fact = review.facts.get(TIME_ORIGIN_REVIEW_FIELD)
    if fact is None:
        return None
    try:
        if (not review.approval_allowed or not isinstance(fact, Mapping)
                or fact.get("disposition") != "proposed_not_approved"
                or fact.get("execution_contract_available") is not True):
            raise ValueError("time_origin_not_selected")
        selection = TimeOriginSelection.model_validate(fact.get("selection"))
        axis = SourceTimeAxisBinding(**fact.get("registered_export_receipt", {}))
        constraints = preferences.get("data_constraints")
        constraints = json.loads(constraints) if isinstance(constraints, str) else constraints
        if not isinstance(constraints, Mapping):
            raise ValueError("time_origin_source_identity_missing")
        selected_in_context = TimeOriginSelection.model_validate(
            constraints.get("database_time_origin_selection")
        )
        identity = SourceIdentity.from_record(constraints.get("source_identity"))
        if (identity is None or selected_in_context != selection
                or selection.source_identity_sha256 != canonical_sha256(identity.to_dict())
                or axis.source_identity_sha256 != selection.source_identity_sha256
                or axis.selected_origin != selection.selected_origin
                or selection.source_field.table != "cases"
                or selection.source_field.column != "ICUOffset"
                or not export_path):
            raise ValueError("time_origin_selection_binding_drift")
        actual = attest_registered_export_time_origin(export_path, expected_identity=identity)
        if actual.to_dict() != {
            "source_identity_sha256": axis.source_identity_sha256,
            "export_authority_sha256": axis.export_authority_sha256,
            "manifest_sha256": axis.manifest_sha256,
            "selected_origin": axis.selected_origin,
        }:
            raise ValueError("time_origin_export_receipt_mismatch")
        return axis
    except (TypeError, ValueError, OSError) as exc:
        raise ResearchPipelineRunError(
            "candidate_plan_time_origin_binding_invalid",
            "The reviewed time origin or its registered export changed; data preparation was not started.",
        ) from exc


def _candidate_analysis_inputs(
    authority: _CandidatePlanMaterializationAuthority,
) -> tuple[str, ...]:
    """The concepts a run following ``authority`` prepares for its analysis.

    The accepted candidate's primary-analysis inputs, and the values its
    exposure groups are formed from.
    """

    return (
        *(
            authority.analysis_inputs.concepts
            if authority.analysis_inputs is not None
            else ()
        ),
        *(
            authority.exposure_groupings.concepts
            if authority.exposure_groupings is not None
            else ()
        ),
    )


def _exposure_grouping_config(
    *,
    metadata_only_planning: bool,
    development_continuation: bool,
    candidate_groupings: Optional[PlanningRunGroupings],
) -> Dict[str, Any]:
    """Whether a run asks for the study's exposure groupings, and those it binds.

    A planning run asks; the run that follows an accepted or configured candidate forms the
    candidate's groupings again without asking.  A development continuation
    is not asked: its replayed outline is the source run's.
    """

    return {
        "enable_exposure_grouping": (
            True
            if (metadata_only_planning and not development_continuation)
            or candidate_groupings is not None
            else None
        ),
        "bound_exposure_groupings": (
            candidate_groupings.candidate.model_dump(mode="json")
            if candidate_groupings is not None
            else None
        ),
    }


def _candidate_plan_contract(
    *,
    review: PlanScientificReview,
    plan: Mapping[str, Any],
) -> str:
    """Render a bounded seed for the package-bound Planner pass.

    The candidate Plan itself cannot execute because it was produced against a
    zero-row capability catalog. Preserve its reviewable scientific choices
    while the next Planner pass binds owner-issued package columns.
    """
    seed_json = json.dumps(
        reference_plan_content(plan),
        ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    )
    if len(seed_json.encode("utf-8")) > 64_000:
        raise ResearchPipelineRunError(
            "candidate_plan_seed_too_large",
            "The complete reviewable candidate exceeds the bounded Planner seed; no scientific requirements were truncated.",
        )
    return "\n".join(
        (
            "DIGEST-BOUND CANDIDATE PLAN DATA-BINDING CONTRACT (host-derived):",
            f"- source_plan_sha256: {review.plan_sha256}",
            f"- source_context_sha256: {review.context_sha256}",
            "- scope: generate a package-bound version of this reviewable "
            "metadata-only candidate; do not execute the old zero-row plan.",
            "- preserve the research question, cohort mode, analysis type, "
            "endpoint, scientific roles, step roster, and typed sensitivity "
            "and literature requirements unless the sealed package proves "
            "one item non-executable; disclose any required divergence.",
            "- replace proposal names only through owner-issued materialized "
            "coordinates; do not invent variables, definitions, or patient rows.",
            "- candidate_plan_seed_json: " + seed_json,
        )
    )


def _load_candidate_plan_materialization_authority(
    *,
    study: Mapping[str, Any],
    project_root: Optional[str],
    source_run_id: str,
    database: str,
    covariates: Sequence[str],
    export_path: Optional[str] = None,
) -> Optional[_CandidatePlanMaterializationAuthority]:
    """Validate an approvable metadata-only Plan before reading patient rows.

    ``None`` means the source is a non-approvable plan-revision request and is
    intentionally left to ``_compile_plan_revision_contract``.  An approvable
    source either yields an exact materialization grant or raises fail-closed.
    """

    history = agent_runs.list_run_history(
        study_id=_clean_text(study.get("id"), 160),
        project_root=project_root,
        limit=100,
    )
    source_row = next(
        (
            row
            for row in history.get("runs", [])
            if _clean_text(row.get("run_id"), 160) == source_run_id
        ),
        None,
    )
    if not isinstance(source_row, Mapping):
        raise ResearchPipelineRunError(
            "plan_revision_source_not_found",
            "The exact reviewed candidate plan could not be found.",
        )
    current_digest = study_context_owner.scientific_configuration_sha256(study)
    if _clean_text(source_row.get("scientific_configuration_sha256"), 80) != (
        current_digest
    ):
        raise ResearchPipelineRunError(
            "plan_revision_source_configuration_superseded",
            "The scientific setup changed after the candidate plan; its data-preparation authority cannot be reused.",
        )
    project_dir = Path(str(source_row.get("project_dir") or "")).expanduser().resolve()
    source_review = agent_runs.read_run_review(str(project_dir))
    payloads = source_review.get("artifact_payloads") if source_review.get("ok") else None
    review_payload = (
        payloads.get("scientific_plan_review.json")
        if isinstance(payloads, Mapping)
        else None
    )
    if not isinstance(review_payload, Mapping):
        raise ResearchPipelineRunError(
            "plan_revision_scientific_review_missing",
            "The candidate plan has no digest-verified scientific review.",
        )
    parsed_review = PlanScientificReview.model_validate(review_payload)
    if not parsed_review.approval_allowed:
        return None
    plan = payloads.get("agent_plan.json") if isinstance(payloads, Mapping) else None
    if not isinstance(plan, Mapping):
        raise ResearchPipelineRunError(
            "candidate_plan_materialization_authority_invalid",
            "The reviewed candidate plan payload is unavailable.",
        )

    inner_run = project_dir / "pipeline" / source_run_id
    checkpoint = _read_json(inner_run / "human_review_checkpoint.json", {}) or {}
    capsule_path = inner_run / "run_input_capsule.json"
    try:
        capsule_raw = capsule_path.read_bytes()
    except OSError as exc:
        raise ResearchPipelineRunError(
            "candidate_plan_materialization_authority_invalid",
            "The candidate plan input authority is unavailable.",
        ) from exc
    expected_capsule_sha = _clean_text(
        checkpoint.get("run_input_capsule_sha256"), 80
    )
    if (
        checkpoint.get("state") != "pending"
        or expected_capsule_sha != hashlib.sha256(capsule_raw).hexdigest()
        or len(capsule_raw) > _MAX_JSON_BYTES
    ):
        raise ResearchPipelineRunError(
            "candidate_plan_materialization_authority_invalid",
            "The candidate plan input authority failed its digest check.",
        )
    # A pending review is a candidate, not a signed clinical decision. In
    # particular it cannot authorize loading the added SIC case fields.
    # The approved execute-phase owner performs its own signed gate first.
    _require_no_unsigned_case_duration(parsed_review)
    try:
        capsule = json.loads(capsule_raw)
    except (TypeError, ValueError) as exc:
        raise ResearchPipelineRunError(
            "candidate_plan_materialization_authority_invalid",
            "The candidate plan input authority is not valid JSON.",
        ) from exc
    try:
        # Its groups are declared on the input the capsule sealed.
        exposure_groupings = planning_run_groupings(
            inner_run, cohort_sha256=_clean_text(capsule.get("cohort_sha256"), 80)
        )
    except (OSError, ValueError) as exc:
        raise ResearchPipelineRunError(
            "candidate_plan_materialization_authority_invalid",
            "The candidate plan's exposure groupings do not match its sealed input.",
            details={"field": "exposure_groupings", "cause": str(exc)},
        ) from exc
    identity = capsule.get("scientific_identity")
    identity = identity if isinstance(identity, Mapping) else {}
    preferences = identity.get("user_preferences")
    preferences = preferences if isinstance(preferences, Mapping) else {}
    source_time_axis = _reviewed_candidate_source_time_axis(
        review=parsed_review, preferences=preferences, export_path=export_path,
    )
    proposed = _metadata_only_planning_coordinates(
        question=_clean_text(study.get("question"), 1_200),
        database=database,
        export_path=export_path,
        configured_outcome=_target_outcome(study),
        stated_exposure=_clean_text(study.get("primary_exposure"), 300),
        stated_exposure_concept=study.get("primary_exposure_concept"),
        declared_covariates=_configured_covariates(study),
        analysis_family=study_design_family(study),
        study=study,
    )
    primary_exposure = _clean_text(identity.get("primary_exposure"), 160)
    target_outcome = _clean_text(identity.get("target_outcome"), 160)
    candidate_covariates = tuple(
        _clean_text(value, 160)
        for value in list(preferences.get("covariates") or ())
        if _clean_text(value, 160)
    )
    receipt = _read_json(
        project_dir / "pipeline_input" / "planner_catalog_receipt.json", {}
    ) or {}
    selected_concepts = {
        _clean_text(value, 160)
        for value in list(receipt.get("selected_concepts") or ())
        if _clean_text(value, 160)
    }
    operationalized_columns = {
        _clean_text(value, 160)
        for value in list(receipt.get("operationalized_columns") or ())
        if _clean_text(value, 160)
    }
    planning_schema_coordinates = selected_concepts | operationalized_columns
    requested_outcomes = tuple(
        dict.fromkeys(
            _clean_text(value, 160)
            for value in list(parsed_review.facts.get("requested_outcomes") or ())
            if _clean_text(value, 160)
        )
    )
    if not requested_outcomes and target_outcome:
        requested_outcomes = (target_outcome,)
    for identity_key in ("row_identity_column", "patient_identity_column"):
        coordinate = _clean_text(receipt.get(identity_key), 160)
        if coordinate:
            planning_schema_coordinates.add(coordinate)
    proposed_primary_exposure = _clean_text(
        proposed.get("primary_exposure"), 160
    )
    # The text parser supplies a proposal, while an explicitly configured
    # StudyContext exposure is the digest-bound scientific coordinate.  A
    # prepared source may materialize a more specific column than the broad
    # concept named in the question (for example an observed strict stage).
    # The capsule, selected source roster and zero-row schema below must all
    # agree on that configured coordinate before it can be used.
    configured_primary_exposure = (
        _clean_text(_primary_exposure(study), 160) or proposed_primary_exposure
    )
    aggregation = _clean_text(_primary_exposure_aggregation(study), 16)
    if not aggregation and configured_primary_exposure == proposed_primary_exposure:
        aggregation = _clean_text(proposed.get("primary_exposure_aggregation"), 16)
    expected_primary_exposure = configured_primary_exposure
    if configured_primary_exposure and aggregation:
        expected_primary_exposure = f"{configured_primary_exposure}_{aggregation}"
    # A design without an exposure role (a prediction model, a phenotype
    # discovery) has no exposure coordinate on either side.  Launch
    # preparation requires one only when the StudyContext configures it, and
    # the sealed candidate must agree with that configuration
    # (``primary_exposure != expected_primary_exposure`` below).  A
    # measurement's distribution has no outcome role either: the candidate
    # and the question's own reading must then both name none
    # (``target_outcome != expected_outcome`` below).  Every other coordinate
    # stays mandatory.
    proposed_outcome = _clean_text(proposed.get("target_outcome"), 160)
    expected_outcome = _clean_text(
        getattr(proposed.get("endpoint"), "name", None), 160
    ) or proposed_outcome
    # The endpoint owner binds an explicitly summarized measurement to its
    # analysis column. Verify that column, but prepare its source concept.
    # Every other requested outcome still needs its own selected source.
    source_outcomes = tuple(dict.fromkeys(
        proposed_outcome if name == expected_outcome else name
        for name in requested_outcomes
    ))
    source_required_concepts = tuple(
        dict.fromkeys(
            (
                *((configured_primary_exposure,) if configured_primary_exposure else ()),
                *((proposed_outcome,) if proposed_outcome or target_outcome else ()),
                *source_outcomes,
                *covariates,
            )
        )
    )
    planned_analysis_coordinates = tuple(
        dict.fromkeys(
            (
                *((primary_exposure,) if primary_exposure else ()),
                *((target_outcome,) if target_outcome or proposed_outcome else ()),
                *requested_outcomes,
                *candidate_covariates,
            )
        )
    )
    catalog_path = project_dir / "pipeline_input" / "planner_catalog.parquet"
    try:
        import pyarrow.parquet as pq

        catalog_file = pq.ParquetFile(catalog_path)
        catalog_rows = catalog_file.metadata.num_rows
        catalog_columns = set(catalog_file.schema_arrow.names)
    except (OSError, ValueError) as exc:
        raise ResearchPipelineRunError(
            "candidate_plan_materialization_authority_invalid",
            "The candidate plan catalog could not be verified.",
        ) from exc
    if (
        _clean_text(identity.get("question"), 1_200)
        != _clean_text(study.get("question"), 1_200)
        or _clean_text(identity.get("database"), 64) != database
        # Compare the sealed analysis column with the explicit StudyContext
        # source coordinate and its declared aggregation.  The text parser's
        # broader proposal is not an authority to rename a prepared column.
        or primary_exposure != expected_primary_exposure
        or target_outcome != expected_outcome
        or (bool(target_outcome) and target_outcome not in requested_outcomes)
        or not set(explicit_outcome_concepts(
            str(study.get("question") or ""), confirmed_mortality_scope=_target_outcome(study),
        )).issubset(source_outcomes)
        or candidate_covariates != tuple(covariates)
        or not all(source_required_concepts)
        or not set(source_required_concepts).issubset(selected_concepts)
        or not all(planned_analysis_coordinates)
        or not set(planned_analysis_coordinates).issubset(
            planning_schema_coordinates
        )
        or not set(planned_analysis_coordinates).issubset(catalog_columns)
        or catalog_rows != 0
    ):
        raise ResearchPipelineRunError(
            "candidate_plan_materialization_authority_invalid",
            "The candidate plan does not match the current question, covariates, or zero-row planning catalog.",
        )
    try:
        with cohort_concept_id_scope(catalog_columns):
            candidate_cohort = coerce_cohort_definition(plan.get("cohort"))
        if candidate_cohort is None or not cohort_definition_has_explicit_selection(
            candidate_cohort
        ):
            raise ValueError("The candidate has no explicit population selection.")
        from .research_launch_population import sealed_candidate_population_mode, stated_population_mode

        stated_mode = stated_population_mode(study)
        if stated_mode is not None and candidate_cohort.selection_mode != stated_mode:

            stated_mode = sealed_candidate_population_mode(inner_run=inner_run, capsule=capsule, stated_mode=stated_mode)
        if stated_mode is not None and candidate_cohort.selection_mode != stated_mode:
            raise ValueError("The candidate contradicts the stated population mode.")
    except (TypeError, ValueError) as exc:
        raise ResearchPipelineRunError(
            "candidate_plan_materialization_authority_invalid",
            "The candidate plan has no valid population authority matching the stated scope.",
            details={"field": "cohort", "cause": str(exc)},
        ) from exc
    try:
        population_requirements = candidate_population_requirements(plan, parsed_review.plan_sha256)
    except (TypeError, ValueError) as exc:
        raise ResearchPipelineRunError(
            "candidate_plan_materialization_authority_invalid",
            "The accepted descriptive population lacks a unique typed result binding.",
            details={"field": "population_scope", "cause": str(exc)},
        ) from exc
    try:
        baseline_requirements = candidate_baseline_requirements(
            plan=plan,
            source_plan_sha256=parsed_review.plan_sha256,
            selected_concepts=tuple(selected_concepts),
            # A table may be grouped by the study's exposure groups.
            catalog_columns=(
                *catalog_columns,
                *(exposure_groupings.variables if exposure_groupings else ()),
            ),
        )
    except (TypeError, ValueError) as exc:
        raise ResearchPipelineRunError(
            "candidate_plan_materialization_authority_invalid",
            "The accepted baseline content does not match the verified planning catalog.",
            details={"field": "table_one_spec", "cause": str(exc)},
        ) from exc
    try:
        analysis_inputs = candidate_analysis_inputs(
            plan=plan,
            source_plan_sha256=parsed_review.plan_sha256,
            selected_concepts=tuple(selected_concepts),
            excluded=(
                primary_exposure,
                configured_primary_exposure,
                target_outcome,
                *requested_outcomes,
                *(
                    _clean_text(receipt.get(key), 160)
                    for key in ("row_identity_column", "patient_identity_column")
                ),
            ),
        )
    except (TypeError, ValueError) as exc:
        raise ResearchPipelineRunError(
            "candidate_plan_materialization_authority_invalid",
            "The accepted primary-analysis inputs do not match the verified planning catalog.",
            details={"field": "steps.inputs", "cause": str(exc)},
        ) from exc
    return _CandidatePlanMaterializationAuthority(
        primary_exposure=primary_exposure or None,
        target_outcome=proposed_outcome or None,
        outcome_concepts=source_outcomes,
        contract=_candidate_plan_contract(review=parsed_review, plan=plan),
        primary_cohort_selection_mode=candidate_cohort.selection_mode,
        primary_cohort_definition=candidate_cohort.to_dict(),
        carried_population_limitations=_candidate_population_limitations(candidate_cohort, checkpoint),
        primary_exposure_aggregation=aggregation or None,
        baseline_requirements=baseline_requirements,
        population_requirements=population_requirements,
        analysis_inputs=analysis_inputs,
        exposure_groupings=exposure_groupings,
        patient_grouping_steps=steps_needing_patient_groups(plan),
        source_time_axis=source_time_axis,
        preplan_literature=_reviewed_candidate_literature(checkpoint),
    )


@dataclass(frozen=True)
class _ExecutionResumeTarget:
    """Exact Web wrapper and inner pipeline checkpoint selected for retry."""

    wrapper_dir: Path
    pipeline_run_id: str
    pipeline_config_sha256: str
    resume_from_step_id: Optional[str] = None


@dataclass(frozen=True)
class _ExecutionResumeInputs:
    """Verified sealed inputs selected by an exact execution retry.

    A retry must enter the pipeline with the cohort bytes that were sealed when
    the plan was approved.  Re-materializing the same logical cohort can change
    Parquet bytes after a dtype or writer upgrade and would then contradict the
    run-input capsule's immutable identity.
    """

    cohort_path: Path
    cohort_authority_path: Optional[Path]
    cohort_authority_ref: Optional[Dict[str, Any]]
    trajectory_path: Optional[Path]
    trajectory_authority_path: Optional[Path]
    trajectory_authority_ref: Optional[Dict[str, Any]]
    scientific_identity: Dict[str, Any]


def _execution_retry_source_dir(wrapper_dir: Path, file_name: str) -> Path:
    """The declared input directory holding an approved run's source authority.

    A run normally declares the input it materialized under its own wrapper.
    A fresh plan revision instead declares the prepared input of the run it
    revises, in that run's wrapper, and its capsule keeps only the source
    authority's content-addressed name and digest.  That name is looked up in
    the wrapper's own input directory first, then in the other run wrappers
    of the same study, never beyond it; the caller verifies the digest.
    """

    own = wrapper_dir / "pipeline_input"
    if (own / file_name).is_file():
        return own
    for sibling in sorted(wrapper_dir.parent.iterdir()):
        candidate = sibling / "pipeline_input"
        if sibling != wrapper_dir and (candidate / file_name).is_file():
            return candidate
    return own


def _execution_retry_source_cohort(
    wrapper_dir: Path, raw_ref: Any
) -> tuple[Path, Path, Dict[str, Any]]:
    """The typed source cohort the approved run declared, verified again."""

    from easyicu.research_agent.intake.materialized_metadata import (
        MaterializedCohortAuthority,
        MaterializedCohortAuthorityRef,
        MaterializedMetadataError,
        load_verified_materialized_cohort_authority,
    )

    try:
        ref = MaterializedCohortAuthorityRef.from_dict(raw_ref)
        source_dir = _execution_retry_source_dir(wrapper_dir, ref.file)
        authority_path = source_dir / ref.file
        authority = MaterializedCohortAuthority.from_dict(
            json.loads(authority_path.read_text(encoding="utf-8"))
        )
        cohort_path = source_dir / authority.cohort_file
        source = load_verified_materialized_cohort_authority(
            cohort_path, expected_authority=ref
        )
    except (OSError, TypeError, ValueError, MaterializedMetadataError) as exc:
        raise ResearchPipelineRunError(
            "research_pipeline_execution_retry_input_invalid",
            "The approved run's source cohort could not be verified; start a new run.",
        ) from exc
    if source is None:
        raise ResearchPipelineRunError(
            "research_pipeline_execution_retry_input_invalid",
            "The approved run's source cohort could not be verified; start a new run.",
        )
    return cohort_path, authority_path, ref.to_dict()


def _execution_retry_source_trajectory(
    wrapper_dir: Path, raw_ref: Any
) -> tuple[Path, Path, Dict[str, Any]]:
    """The typed source trajectory the approved run declared, verified again."""

    from easyicu.research_agent.intake.materialized_trajectory import (
        MaterializedTrajectoryAuthority,
        MaterializedTrajectoryAuthorityRef,
        MaterializedTrajectoryError,
        load_verified_materialized_trajectory_authority,
    )

    try:
        ref = MaterializedTrajectoryAuthorityRef.from_dict(raw_ref)
        source_dir = _execution_retry_source_dir(wrapper_dir, ref.file)
        authority_path = source_dir / ref.file
        authority = MaterializedTrajectoryAuthority.from_dict(
            json.loads(authority_path.read_text(encoding="utf-8"))
        )
        trajectory_path = source_dir / authority.trajectory_file
        source = load_verified_materialized_trajectory_authority(
            trajectory_path, expected_authority=ref
        )
    except (OSError, TypeError, ValueError, MaterializedTrajectoryError) as exc:
        raise ResearchPipelineRunError(
            "research_pipeline_execution_retry_input_invalid",
            "The approved run's source trajectory could not be verified; start a new run.",
        ) from exc
    if source is None:
        raise ResearchPipelineRunError(
            "research_pipeline_execution_retry_input_invalid",
            "The approved run's source trajectory could not be verified; start a new run.",
        )
    return trajectory_path, authority_path, ref.to_dict()


def _verified_execution_resume_inputs(
    target: _ExecutionResumeTarget,
) -> _ExecutionResumeInputs:
    """Load one retry's sealed input paths without mutating its run."""

    run_dir = (
        target.wrapper_dir / "pipeline" / target.pipeline_run_id
    ).resolve()
    capsule_path = run_dir / "run_input_capsule.json"
    try:
        raw = _read_json(capsule_path, {}) or {}
        scientific_identity = raw.get("scientific_identity")
        if not isinstance(scientific_identity, Mapping):
            raise RunInputIdentityError(
                "Cannot resume safely: capsule scientific identity is absent."
            )
        verified = load_verified_run_input_capsule(
            run_dir=run_dir,
            scientific_identity=dict(scientific_identity),
        )
    except (OSError, ValueError, TypeError, RunInputIdentityError) as exc:
        raise ResearchPipelineRunError(
            "research_pipeline_execution_retry_input_invalid",
            "The failed run's sealed input could not be verified; start a new run.",
        ) from exc

    capsule = verified.capsule
    cohort_path = run_dir / capsule.cohort_relative_path
    cohort_authority_path: Optional[Path] = None
    cohort_authority_ref: Optional[Dict[str, Any]] = None
    # A typed run seals a staged copy of each declared input and keeps the
    # declared source's authority in its scientific identity.  Resuming
    # declares those sources again, exactly as the approved run did, and the
    # pipeline proves each staged copy still descends from its source.  The
    # staged copy's own authority can never pass that proof.
    if isinstance(capsule, RunInputCapsuleV2):
        cohort_path, cohort_authority_path, cohort_authority_ref = (
            _execution_retry_source_cohort(
                target.wrapper_dir,
                scientific_identity.get("materialized_cohort_authority_ref"),
            )
        )

    trajectory_path = (
        run_dir / capsule.trajectory_relative_path
        if capsule.trajectory_relative_path is not None
        else None
    )
    trajectory_authority_path: Optional[Path] = None
    trajectory_authority_ref: Optional[Dict[str, Any]] = None
    if isinstance(capsule, RunInputCapsuleV3):
        trajectory_path, trajectory_authority_path, trajectory_authority_ref = (
            _execution_retry_source_trajectory(
                target.wrapper_dir,
                scientific_identity.get(
                    "materialized_trajectory_authority_ref"
                ),
            )
        )

    return _ExecutionResumeInputs(
        cohort_path=cohort_path,
        cohort_authority_path=cohort_authority_path,
        cohort_authority_ref=cohort_authority_ref,
        trajectory_path=trajectory_path,
        trajectory_authority_path=trajectory_authority_path,
        trajectory_authority_ref=trajectory_authority_ref,
        scientific_identity=dict(scientific_identity),
    )


def _execution_resume_acquisition_projection(
    inputs: _ExecutionResumeInputs,
) -> Any:
    """Project already-verified sealed inputs without materializing them again."""

    import pyarrow.parquet as pq

    from easyicu.research_agent.acquisition.catalog import CoverageReport
    from easyicu.research_agent.acquisition.foundation import (
        AcquisitionResult,
        ConceptSelection,
    )
    from easyicu.research_agent.contracts.endpoint import EndpointSpec

    identity = inputs.scientific_identity
    try:
        materialized_columns = tuple(pq.read_schema(inputs.cohort_path).names)
    except (OSError, ValueError) as exc:
        raise ResearchPipelineRunError(
            "research_pipeline_execution_retry_input_invalid",
            "The failed run's sealed cohort schema could not be read.",
        ) from exc
    preferences = identity.get("user_preferences")
    preferences = preferences if isinstance(preferences, Mapping) else {}
    operationalizations = preferences.get("covariate_operationalizations")
    operationalizations = (
        operationalizations if isinstance(operationalizations, Mapping) else {}
    )
    requested = list(
        dict.fromkeys(
            str(value).strip()
            for value in (
                identity.get("primary_exposure"),
                identity.get("target_outcome"),
                *(identity.get("outcome_columns") or ()),
                # An exact covariate is sealed as its concept plus the
                # reviewed materialized column it binds to; the analysis read
                # that column, so the retry checks it, not the concept id.
                *(
                    operationalizations.get(name) or name
                    for name in (preferences.get("covariates") or ())
                ),
            )
            if str(value or "").strip()
        )
    )
    missing = [value for value in requested if value not in materialized_columns]
    if missing:
        raise ResearchPipelineRunError(
            "research_pipeline_execution_retry_input_invalid",
            "The failed run's sealed cohort no longer exposes its analysis columns.",
            details={"missing_column_count": len(missing)},
        )
    coverage = CoverageReport(
        requested=requested,
        resolved={value: value for value in requested},
        available=requested,
        missing=[],
    )
    endpoint_payload = identity.get("endpoint")
    try:
        endpoint = (
            EndpointSpec.model_validate(endpoint_payload)
            if isinstance(endpoint_payload, Mapping)
            else None
        )
    except ValueError as exc:
        raise ResearchPipelineRunError(
            "research_pipeline_execution_retry_input_invalid",
            "The failed run's sealed endpoint contract is invalid.",
        ) from exc
    return AcquisitionResult(
        universe_path=inputs.cohort_path,
        provenance_path=None,
        selection=ConceptSelection(
            selected_concepts=requested,
            rationale="Reused from the digest-verified execution checkpoint.",
            coverage=coverage,
            selection_authority="host_exact",
        ),
        materialized_concepts=requested,
        coverage=coverage,
        blocked=False,
        endpoint=endpoint,
        analysis_columns={value: value for value in requested},
        materialized_columns=materialized_columns,
        note=(
            "Digest-verified execution retry projection; sealed cohort and "
            "trajectory bytes were not materialized again."
        ),
    )


WRITER_TRANSPORT_UNAVAILABLE = "writer_provider_transport_unavailable"


def writer_never_reached(row: Mapping[str, Any]) -> bool:
    """A completed analysis whose Writer could not reach the model service.

    Its sealed results stand; only the report is missing, so a report-only
    rewrite is its one remedy (11-03 eICU walk: a proxy outage during the
    Writer left a validated analysis with no draft and no way to retry).
    """
    outcome = row.get("manuscript_outcome")
    return bool(
        _clean_text(row.get("run_status"), 80) == "completed"
        and isinstance(outcome, Mapping)
        and outcome.get("status") == "not_passed"
        and outcome.get("reason_code") == WRITER_TRANSPORT_UNAVAILABLE
    )


def _writing_stop_needs_report_rewrite(row: Mapping[str, Any]) -> bool:
    from easyicu.research_agent.reporting.completion import MANUSCRIPT_CRITIQUE_BLOCKED

    analysis, manuscript = row.get("analysis_outcome"), row.get("manuscript_outcome")
    return (
        isinstance(analysis, Mapping) and analysis.get("status") == "completed"
        and isinstance(manuscript, Mapping) and manuscript.get("status") in {"not_passed", "draft_with_open_items"}
        and manuscript.get("reason_code") in {MANUSCRIPT_CRITIQUE_BLOCKED, *WRITER_FAILURE_CODES}
    )


def completed_run_needs_report_rewrite(row: Mapping[str, Any]) -> bool:
    return writer_never_reached(row) or (
        row.get("run_status") == "completed" and _writing_stop_needs_report_rewrite(row)
    )


def _resolve_execution_resume_wrapper(
    *,
    study: Mapping[str, Any],
    project_root: Optional[str],
    source_run_id: str,
    report_only: bool = False,
) -> _ExecutionResumeTarget:
    """Resolve one failed, approved execution checkpoint for exact-plan retry.

    Report-only rewrites can use a completed run with a recognized writing stop.
    """

    root = Path(str(project_root or "")).expanduser().resolve()
    history = agent_runs.list_run_history(
        study_id=_clean_text(study.get("id"), 160),
        project_root=str(root),
        limit=100,
    )
    source_row = next(
        (
            row
            for row in history.get("runs", [])
            if _clean_text(row.get("run_id"), 160) == source_run_id
        ),
        None,
    )
    if not isinstance(source_row, Mapping):
        raise ResearchPipelineRunError(
            "research_pipeline_execution_retry_source_not_found",
            "The failed approved run could not be found.",
        )
    current_digest = study_context_owner.scientific_configuration_sha256(study)
    if _clean_text(source_row.get("scientific_configuration_sha256"), 80) != (
        current_digest
    ):
        raise ResearchPipelineRunError(
            "research_pipeline_execution_retry_configuration_superseded",
            "The study configuration changed after approval; generate a new plan.",
        )
    failed_execution = _clean_text(
        source_row.get("gate_reason"), 160
    ) in EXECUTION_RETRY_REPLAYABLE_GATE_REASONS and _clean_text(
        source_row.get("run_status"), 80
    ) in {"blocked", "failed"}
    if not failed_execution and not (report_only and completed_run_needs_report_rewrite(source_row)):
        raise ResearchPipelineRunError(
            "research_pipeline_execution_retry_source_not_failed_execution",
            "Only a failed-closed approved execution can resume without replanning.",
        )
    wrapper_dir = Path(str(source_row.get("project_dir") or "")).resolve()
    try:
        wrapper_dir.relative_to(root)
    except ValueError as exc:
        raise ResearchPipelineRunError(
            "research_pipeline_execution_retry_path_invalid",
            "The failed run is outside the governed project workspace.",
        ) from exc
    pipeline_root = (wrapper_dir / "pipeline").resolve()
    candidate_dirs = []
    direct = pipeline_root / source_run_id
    if direct.is_dir():
        candidate_dirs.append(direct)
    candidate_dirs.extend(
        path
        for path in sorted(pipeline_root.glob("run_*"), reverse=True)
        if path.is_dir() and path not in candidate_dirs
    )
    resumable: List[tuple[Path, Any, Mapping[str, Any]]] = []
    from easyicu.research_agent.orchestration.human_review_checkpoint import (
        load_checkpoint,
    )

    for run_dir in candidate_dirs:
        checkpoint_path = run_dir / "human_review_checkpoint.json"
        status_path = run_dir / "run_status.json"
        if not checkpoint_path.is_file() or not status_path.is_file():
            continue
        try:
            checkpoint = load_checkpoint(checkpoint_path, require_pending=False)
        except Exception:
            continue
        approved = list(checkpoint.approved_decisions or ())
        status = _read_json(status_path, {}) or {}
        gates = status.get("gates") if isinstance(status, Mapping) else {}
        execution_failed = bool(
            isinstance(gates, Mapping) and list(gates.get("failed_steps") or ())
        )
        completed_execution_repair = bool(
            isinstance(gates, Mapping)
            and gates.get("execution_complete") is True
            and not list(gates.get("failed_steps") or ())
            and any(
                gates.get(gate_name) is False
                for gate_name in (
                    "artifact_valid",
                    "evidence_complete",
                    "numeric_verified",
                    "analysis_validated",
                    "manuscript_ready",
                )
            )
        )
        if (
            checkpoint.state == "completed"
            and approved
            and all(str(item.get("decision") or "") == "approved" for item in approved)
            and (execution_failed or completed_execution_repair)
        ):
            resumable.append((run_dir, checkpoint, status))
    if not resumable:
        raise ResearchPipelineRunError(
            "research_pipeline_execution_retry_checkpoint_missing",
            "The failed run has no complete approved execution checkpoint.",
        )
    if len(resumable) != 1:
        raise ResearchPipelineRunError(
            "research_pipeline_execution_retry_checkpoint_ambiguous",
            "The failed run contains more than one resumable execution checkpoint.",
        )
    run_dir, checkpoint, status = resumable[0]
    gates = status.get("gates") if isinstance(status, Mapping) else {}
    failed_steps = (
        list(gates.get("failed_steps") or ())
        if isinstance(gates, Mapping)
        else []
    )
    first_failed = failed_steps[0] if failed_steps else None
    resume_from_step_id = (
        _clean_text(first_failed.get("step_id"), 160)
        if isinstance(first_failed, Mapping)
        else ""
    )
    return _ExecutionResumeTarget(
        wrapper_dir=wrapper_dir,
        pipeline_run_id=run_dir.name,
        pipeline_config_sha256=str(checkpoint.pipeline_config_sha256),
        resume_from_step_id=resume_from_step_id or None,
    )


def report_rewrite_ready(
    *, study: Mapping[str, Any], project_root: Optional[str], source_run_id: str,
) -> bool:
    """Whether a report-only rewrite of that run still holds its approved configuration.

    Runs that finished before the configuration was kept for this stop have
    none, so no rewrite is offered for them; nor for a run whose sealed
    report inputs changed, which the rewrite would refuse at once.
    """
    try:
        target = _resolve_execution_resume_wrapper(
            study=study, project_root=project_root, source_run_id=source_run_id, report_only=True,
        )
        return _report_rewrite_inputs_ready(
            target.wrapper_dir, target.wrapper_dir / "pipeline" / target.pipeline_run_id,
        )
    except (ResearchPipelineRunError, WebReviewRecoveryError):
        return False


def _report_rewrite_inputs_ready(wrapper_dir: Path, run_dir: Path) -> bool:
    from easyicu.research_agent.reporting.registered_report_inputs import registered_report_inputs_intact

    try:
        return load_recovery_seed(wrapper_dir) is not None and registered_report_inputs_intact(run_dir)
    except WebReviewRecoveryError:
        return False


def execution_resume_checkpoint(
    *, study: Mapping[str, Any], project_root: Optional[str], source_run_id: str,
) -> Dict[str, Any] | None:
    """Verified checkpoint coordinates from the exact-plan launch owner."""
    try:
        target = _resolve_execution_resume_wrapper(
            study=study, project_root=project_root, source_run_id=source_run_id,
        )
        _verified_execution_resume_inputs(target)
    except ResearchPipelineRunError:
        return None
    path = target.wrapper_dir / "pipeline" / target.pipeline_run_id / "human_review_checkpoint.json"
    return {"kind": "execution", "run_id": target.pipeline_run_id,
            "path": path.relative_to(target.wrapper_dir).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def execution_retry_assessment(
    *,
    study: Mapping[str, Any],
    project_root: Optional[str],
    source_run_id: str,
    runner_image: Optional[str] = None,
    max_age_seconds: float = execution_retry_policy.ASSESSMENT_MAX_AGE_SECONDS,
) -> execution_retry_policy.ExecutionRetryAssessment:
    """Whether retrying one failed approved run could change its outcome.

    The failed step is resolved exactly as the retry resolves it, so the
    policy's answer and the retry's own typed refusals cannot disagree.
    """

    def failed_step() -> tuple[Path, Optional[str]]:
        target = _resolve_execution_resume_wrapper(
            study=study,
            project_root=project_root,
            source_run_id=source_run_id,
        )
        return (
            target.wrapper_dir / "pipeline" / target.pipeline_run_id,
            target.resume_from_step_id,
        )

    return execution_retry_policy.assess_execution_retry(
        source_run_id=source_run_id,
        configuration_sha256=study_context_owner.scientific_configuration_sha256(
            dict(study)
        ),
        resolve_failed_step=failed_step,
        runner_image=runner_image,
        max_age_seconds=max_age_seconds,
    )


def _validated_execution_retry_config(
    *,
    current_config: Any,
    target: _ExecutionResumeTarget,
    recovery_seed: Optional[WebReviewRecoverySeed],
    current_scientific_digest: str,
    prepared_package_binding: Optional[Mapping[str, Any]],
) -> Any:
    """Restore the approved config, or prove the rebuilt config is identical."""

    from easyicu.research_agent.orchestration.config import PipelineConfig

    if recovery_seed is None:
        candidates = [current_config]
        # A live-search plan may bind its retrieved literature into StudyContext
        # after approval. Rebuilding from that updated context selects the
        # no-search profile, even though the approved config used the live-search
        # profile. Reconstruct that one known pre-approval variant and let the
        # checkpoint digest decide; the resumed pipeline reuses the registered
        # exact literature and performs no second retrieval.
        from easyicu.research_agent.orchestration.profiles import (
            get_submission_profile,
        )

        live_profile = get_submission_profile(
            _submission_profile_ref(
                budget_mode="full_reviewed",
                live_pubmed=True,
                runner_kind=current_config.runner_kind,
            )
        )
        live_payload = current_config.recovery_payload()
        live_payload.update(live_profile.pipeline_options())
        live_payload["bound_preplan_literature"] = None
        try:
            candidates.append(PipelineConfig(**live_payload))
        except (TypeError, ValueError):
            pass
        for candidate in candidates:
            if candidate.canonical_digest() == target.pipeline_config_sha256:
                return candidate
        raise ResearchPipelineRunError(
            "research_pipeline_execution_retry_recovery_seed_missing",
            "The approved run's exact recovery configuration is missing and "
            "the bounded reconstructed variants do not match its checkpoint; "
            "generate a new plan.",
        )
    if (
        recovery_seed.scientific_configuration_sha256
        != current_scientific_digest
        or recovery_seed.prepared_package_binding
        != prepared_package_binding
        or recovery_seed.pipeline_config_sha256
        != target.pipeline_config_sha256
    ):
        raise ResearchPipelineRunError(
            "research_pipeline_execution_retry_recovery_seed_superseded",
            "The approved run's recovery configuration no longer binds the "
            "current study, prepared package, and checkpoint; generate a new plan.",
        )
    try:
        restored = PipelineConfig.from_recovery_payload(
            recovery_seed.pipeline_config,
            expected_digest=recovery_seed.pipeline_config_sha256,
        )
    except ValueError as exc:
        raise ResearchPipelineRunError(
            "research_pipeline_execution_retry_recovery_seed_invalid",
            "The approved run's exact recovery configuration is invalid; "
            "generate a new plan.",
        ) from exc
    if Path(restored.workdir).resolve() != (
        target.wrapper_dir / "pipeline"
    ).resolve():
        raise ResearchPipelineRunError(
            "research_pipeline_execution_retry_recovery_seed_invalid",
            "The approved run's recovery configuration points outside the "
            "selected pipeline.",
        )
    return restored


def _cleanup_recovery_after_projection(
    *,
    wrapper_dir: Path,
    projection: Mapping[str, Any],
) -> None:
    """Keep retry authority for failed execution; prune it after a true finish.

    A recognized writing stop retains the source for a report-only rewrite.
    """

    gate = projection.get("gate")
    gate = gate if isinstance(gate, Mapping) else {}
    if gate.get("reason") not in EXECUTION_RETRY_REPLAYABLE_GATE_REASONS:
        from easyicu.webserver.research_append_source import retain_completed_append_source

        sealed = retain_completed_append_source(wrapper_dir=wrapper_dir, projection=projection)
        manuscript = gate.get("manuscript_outcome")
        keep_report_source = _writing_stop_needs_report_rewrite(gate) or (
            isinstance(manuscript, Mapping) and manuscript.get("reason_code") == WRITER_TRANSPORT_UNAVAILABLE
        )
        # A seal that failed keeps the seed, so the source can be sealed again (B34).
        if sealed != "failed" and not keep_report_source:
            _remove_local_recovery(wrapper_dir)


def _materialization_concept_roster(
    *,
    foundation_profile: Mapping[str, Any],
    development_resume_acquisition: Optional[_DevelopmentResumeAcquisition],
    baseline_requirements: Optional[AcceptedBaselineRequirements] = None,
    exposure_decisions: Sequence[Mapping[str, Any]] = (),
    protected_concepts: Sequence[str] = (),
    runtime_required_concepts: Sequence[str] = (),
) -> Dict[str, tuple[str, ...]]:
    """Resolve the patient-level roster for a reviewed execution.

    A metadata-only checkpoint proves the planning catalog but contains no
    patient-level roster.  It must therefore keep the current host-owned
    foundation profile instead of replacing it with empty tuples.
    """

    materialized = (
        development_resume_acquisition
        if (
            development_resume_acquisition is not None
            and development_resume_acquisition.kind
            == "materialized_patient_universe"
        )
        else None
    )
    roster = {
        "outcome_concepts": tuple(
            materialized.outcome_concepts
            if materialized is not None
            else foundation_profile["outcome_concepts"]
        ),
        "required_feature_concepts": tuple(
            materialized.feature_concepts
            if materialized is not None
            else foundation_profile["required_feature_concepts"]
        ),
        "static_concepts": tuple(
            materialized.static_concepts
            if materialized is not None
            else foundation_profile["static_concepts"]
        ),
    }
    if (exposure_decisions or runtime_required_concepts) and materialized is None:
        from easyicu.webserver.research_launch_scientific import (
            _source_concept_for_operational_column,
        )
        from easyicu.webserver.scientific_runtime_projection import (
            host_derived_design_sources,
        )

        available_concepts = tuple(foundation_profile.get("available_concepts") or ())
        available_map = {str(item): item for item in available_concepts if str(item or "").strip()}
        available_set = set(available_map)
        already_classified = set(roster["static_concepts"]) | set(roster["outcome_concepts"])
        protected = (
            {str(item).strip() for item in protected_concepts if str(item or "").strip()}
            | {str(item).strip() for item in runtime_required_concepts if str(item or "").strip()}
            | already_classified
        )
        feature_list = list(roster["required_feature_concepts"])

        def _resolve_available_concept(column: str) -> Optional[str]:
            clean = str(column or "").strip()
            if not clean or not available_map:
                return None
            return _source_concept_for_operational_column(clean, by_id=available_map)

        # Follow the same optional-carry discipline as ``cohort_optional_robustness_concepts``:
        # only concepts verified in the bound export catalog are added; never invent a column.
        for decision in exposure_decisions:
            if not isinstance(decision, Mapping):
                continue
            option = str(decision.get("option") or "").strip()
            primary_col = str(decision.get("primary") or "").strip()
            additional_cols = [
                str(item or "").strip()
                for item in (decision.get("additional") or ())
                if str(item or "").strip()
            ]
            resolved_primary = _resolve_available_concept(primary_col)
            if option in {"analyse_both", "primary_and_secondary"}:
                for col in (primary_col, *additional_cols):
                    resolved_col = _resolve_available_concept(col)
                    if (
                        resolved_col is not None
                        and resolved_col not in already_classified
                        and resolved_col not in feature_list
                    ):
                        feature_list.append(resolved_col)
            elif option == "only_primary":
                if (
                    resolved_primary is not None
                    and resolved_primary not in already_classified
                    and resolved_primary not in feature_list
                ):
                    feature_list.append(resolved_primary)
                omitted = {
                    resolved_col
                    for col in additional_cols
                    if (resolved_col := _resolve_available_concept(col)) is not None
                    and resolved_col != resolved_primary
                    and resolved_col not in protected
                }
                if omitted:
                    feature_list = [col for col in feature_list if col not in omitted]
        for concept in runtime_required_concepts:
            clean = str(concept or "").strip()
            if not clean or clean in already_classified or clean in feature_list:
                continue
            derived_sources = host_derived_design_sources(clean)
            if derived_sources is not None:
                if available_set and set(derived_sources) <= available_set:
                    feature_list.append(clean)
                continue
            resolved_col = _resolve_available_concept(clean)
            if (
                resolved_col is not None
                and resolved_col not in already_classified
                and resolved_col not in feature_list
            ):
                feature_list.append(resolved_col)
        roster["required_feature_concepts"] = tuple(dict.fromkeys(feature_list))
    if baseline_requirements is not None:
        from easyicu.concept_output_sources import resolve_composite_concept_output
        from easyicu.webserver.scientific_runtime_projection import (
            host_derived_design_sources,
        )

        available = foundation_profile.get("available_concepts", ())
        already_classified = set(roster["static_concepts"]) | set(roster["outcome_concepts"])
        requested = {
            coordinate.source_concept
            for table in baseline_requirements.tables
            for coordinate in (table.group_by, *table.variables)
            if coordinate is not None and coordinate.source_concept is not None
        }

        def resolve(concept: str) -> Optional[str]:
            # A declared derived variable (a Table 1 grouped by the strict
            # KDIGO stage) is produced by its derivation, which the
            # acquisition owner runs for any roster name it declares; it is
            # available exactly when every concept the derivation reads is.
            derived_sources = host_derived_design_sources(concept)
            if derived_sources is not None:
                return concept if set(derived_sources) <= set(available) else None
            return resolve_composite_concept_output(concept, available)

        resolved = {concept: resolve(concept) for concept in requested}
        if any(value is None for value in resolved.values()):
            raise ResearchPipelineRunError(
                "accepted_baseline_source_unresolved",
                "An accepted baseline concept has no unique owner-declared "
                "output in the selected prepared-data modules.",
                details={"concepts": sorted(key for key, value in resolved.items() if value is None)},
            )
        baseline_concepts = set(resolved.values()) - already_classified
        if materialized is not None and baseline_concepts - set(roster["required_feature_concepts"]):
            raise ResearchPipelineRunError(
                "accepted_baseline_resume_materialization_mismatch",
                "The frozen resume roster cannot be widened to satisfy a different accepted baseline.",
            )
        roster["required_feature_concepts"] = tuple(dict.fromkeys((
            *roster["required_feature_concepts"], *sorted(baseline_concepts),
        )))
    return roster


def make_research_pipeline_run_runner(
    *,
    export_path: str,
    study_context: Mapping[str, Any],
    project_root: Optional[str],
    provider: Mapping[str, Any],
    provider_environment: Optional[Mapping[str, str]] = None,
    credential_source: str = "pi_verified",
    literature_search_authorized: bool = False,
    plan_revision_source_run_id: str = "",
    execution_resume_source_run_id: str = "",
    development_resume_source_job_id: str = "",
    allow_environment_resume: bool = True,
    no_automatic_retries: bool = False,
    expected_provider_public: Optional[Mapping[str, Any]] = None,
    budget_mode: str = "planner_canary",
    _deferred_stage: Any = None,
    runner_image: Optional[str] = None,
    plan_change_request: Optional[PlanChangeRequest] = None,
    on_prepared_study: Optional[Callable[[Mapping[str, Any]], None]] = None,
) -> Any:
    """Build the JobManager runner for a real, evidence-bound pipeline run."""

    if budget_mode == "deferred_reviewed":
        from easyicu.webserver.first_observed_deferred_recipe import FirstObservedDeferredReviewStage
        if (type(_deferred_stage) is not FirstObservedDeferredReviewStage
                or _deferred_stage.study_context_id != str(study_context.get("id") or "")
                or not no_automatic_retries or allow_environment_resume
                or not development_resume_source_job_id or plan_revision_source_run_id
                or execution_resume_source_run_id or plan_change_request is not None):
            raise ValueError("deferred_reviewed_stage_binding_required")
    elif _deferred_stage is not None:
        raise ValueError("deferred_stage_requires_distinct_reviewed_mode")
    request = ResearchPipelineLaunchRequest(
        export_path=export_path,
        study_context=study_context,
        project_root=project_root,
        provider=provider,
        provider_environment=provider_environment,
        credential_source=credential_source,
        literature_search_authorized=literature_search_authorized,
        plan_revision_source_run_id=plan_revision_source_run_id,
        execution_resume_source_run_id=execution_resume_source_run_id,
        development_resume_source_job_id=development_resume_source_job_id,
        allow_environment_resume=allow_environment_resume,
        no_automatic_retries=no_automatic_retries,
        expected_provider_public=expected_provider_public,
        budget_mode=budget_mode,
        runner_image=runner_image,
        plan_change_request=plan_change_request,
    )
    prepared = prepare_research_pipeline_run(
        request, **({"_deferred_stage": _deferred_stage} if _deferred_stage is not None else {}),
    )
    if _deferred_stage is not None:
        source_record = get_review_recovery_record(_deferred_stage.preparation_run_id)
        if (source_record is None or source_record.budget_mode != "planner_canary"
                or Path(source_record.wrapper_dir).name != f"run_{development_resume_source_job_id}"
                or prepared.execution.development_resume_acquisition is None
                or prepared.execution.development_resume_acquisition.kind != "metadata_only_planning_catalog"):
            raise ValueError("deferred_reviewed_source_binding_invalid")
        from easyicu.webserver.durable_research import current_service
        from easyicu.webserver.durable_research_store import runtime_digest
        durable_source = current_service()
        command = durable_source.store.get(development_resume_source_job_id) if durable_source else None
        if (not command or command.get("status") != "terminal"
                or command.get("code_sha256") != runtime_digest()):
            raise ValueError("deferred_reviewed_source_engine_changed")
    # Launch can persist system-owned design/timing decisions. Handoff and
    # recovery must bind the same snapshot the runner actually plans from.
    request = replace(request, study_context=prepared.scientific.study)
    if on_prepared_study is not None:
        on_prepared_study(prepared.scientific.study)
    if prepared.execution.execution_resume_source_run_id:
        # The page hides a futile retry, but a stale page or a direct request
        # can still ask.  Answer afresh, against the image this launch would
        # use, before a job or a run record exists.
        retry = execution_retry_assessment(
            study=prepared.scientific.study,
            project_root=prepared.execution.project_root,
            source_run_id=prepared.execution.execution_resume_source_run_id,
            runner_image=prepared.execution.runner_image or None,
            max_age_seconds=0.0,
        )
        if retry.state == "futile":
            raise ResearchPipelineRunError(
                "research_pipeline_execution_retry_futile",
                (
                    "The failed step stopped for a reason its data and approved "
                    "plan determine, and nothing it runs on changed since; a "
                    "retry would stop the same way. Generate a fresh plan, or "
                    "update EasyICU before retrying."
                )
                if retry.reason_code == "execution_retry_repeats_typed_stop"
                else (
                    "The failed step has used its automatic repairs and nothing it "
                    "runs on changed since; a retry would repeat the failure. "
                    "Generate a fresh plan, or update EasyICU before retrying."
                ),
                details=retry.public(),
            )

    from .demo_source_storage import public_demo_egress_scope

    @public_demo_egress_scope(export_path)
    def runner(job: Any) -> Dict[str, Any]:
        if _deferred_stage is not None:
            from easyicu.webserver.research_job_recovery import existing_provider_task
            stage_task = existing_provider_task(job)
            rows = stage_task.ledger.snapshot().get("tasks", []) if stage_task is not None else []
            row = next((item for item in rows if item.get("task_id") == source_record.hard_stop_task_id), None)
            if (stage_task is None or stage_task.task_id != source_record.hard_stop_task_id
                    or stage_task.ledger.path.resolve() != Path(source_record.hard_stop_ledger_path).resolve()
                    or not row or row.get("deferred_stage_no_send") is not True
                    or row.get("deferred_stage_job_id") != str(job.id)):
                raise ValueError("deferred_reviewed_original_task_required")
        scientific = prepared.scientific
        authority = prepared.authority
        execution = prepared.execution
        export_path = execution.export_path
        study = scientific.study
        project_root = execution.project_root
        provider = authority.provider
        literature_search_authorized = authority.literature_search_authorized
        question = scientific.question
        database = scientific.database
        selected_budget_mode = execution.budget_mode
        configured_primary_exposure = scientific.configured_primary_exposure
        target = scientific.target
        primary_exposure = scientific.primary_exposure
        covariates = scientific.covariates
        covariate_selection = scientific.covariate_selection
        sensitivity_specs = scientific.sensitivity_specs
        window = scientific.cohort_window
        validated_analysis_design = scientific.validated_analysis_design
        patient_grouping = scientific.patient_grouping
        metadata_only_planning = scientific.metadata_only_planning
        candidate_planning_study = scientific.materialization_study
        metadata_planning_coordinates = scientific.metadata_planning_coordinates
        execution_concepts = scientific.execution_concepts
        planning_exposure_source = scientific.planning_exposure_source
        metadata_operationalized_columns = scientific.metadata_operationalized_columns
        prepared_package_binding = scientific.prepared_package_binding
        foundation_profile = scientific.foundation_profile
        # Validated by the launch preparation; its concepts and window shape
        # the materialization below, and its owner signs the projection.
        trajectory_design = _validate_trajectory_design(study)
        trajectory_concepts = (
            (*trajectory_design.required_concepts, *trajectory_design.population_concepts)
            if trajectory_design is not None else ()
        )
        selected_credential_source = authority.credential_source
        development_resume_binding = execution.development_resume_binding
        development_resume_acquisition = execution.development_resume_acquisition
        development_resume_literature = execution.development_resume_literature
        grouped_continuation = None
        if execution.development_resume_scope is not None and execution.development_resume_scope.prepared_grouping is not None:
            from easyicu.webserver.research_launch_resume import _development_resume_launch_scope

            # Preparation just rehearsed this launch uncached. Recheck its
            # content-bound receipt before side effects, without another copy.
            grouped_continuation = _development_resume_launch_scope(
                project_root=project_root, study=study,
                source_job_id=development_resume_binding[0].parents[2].name.removeprefix("run_"),
                previously_verified=execution.development_resume_scope,
            ).prepared_grouping
            if grouped_continuation != execution.development_resume_scope.prepared_grouping:
                raise ResearchPipelineRunError(
                    "research_pipeline_development_resume_scope_mismatch",
                    "The saved preparation changed after continuation was offered.",
                )
        publication_skill_flags = authority.publication_skill_flags
        user_extension_activation = authority.user_extension_activation
        research_provider_environment = authority.provider_environment
        bound_change_request = execution.plan_change_request
        if bound_change_request is not None:
            from easyicu.webserver.plan_change_requirements import bind_plan_change_requirements

            # Recheck before directory/Provider side effects: preparation is
            # not permission to continue after source or configuration drift.
            bound_change_request = bind_plan_change_requirements(
                bound_change_request, study=study, project_root=project_root,
            )
        source_run_id = execution.plan_revision_source_run_id
        execution_resume_run_id = execution.execution_resume_source_run_id
        selected_runner_image = execution.runner_image
        if prepared_package_binding is not None and grouped_continuation is None:
            try:
                dataio.validate_research_pipeline_source(
                    export_path,
                    database=database,
                    expected_binding=prepared_package_binding,
                )
            except dataio.ExportCohortError as exc:
                raise ResearchPipelineRunError(
                    str(exc.detail.get("error") or "research_pipeline_source_invalid"),
                    "The prepared data package changed after launch validation.",
                ) from exc
        root = Path(project_root).expanduser().resolve()
        execution_resume_target = (
            _resolve_execution_resume_wrapper(
                study=study,
                project_root=project_root,
                source_run_id=execution_resume_run_id,
            )
            if execution_resume_run_id
            else None
        )
        execution_resume_inputs = (
            _verified_execution_resume_inputs(execution_resume_target)
            if execution_resume_target is not None
            else None
        )
        prepared_revision = prepared.prepared_plan_revision
        # The input verifier grants no execution authority. A scientific
        # revision uses its sealed bytes in a NEW run and NEW review, never
        # the approved-execution resume path or an old approval decision.
        if prepared_revision is not None:
            from easyicu.webserver.research_plan_revision import load_prepared_plan_revision

            current_revision = load_prepared_plan_revision(
                study=study, project_root=project_root, source_run_id=source_run_id,
            )
            if current_revision != prepared_revision:
                raise ResearchPipelineRunError(
                    "prepared_plan_revision_source_invalid",
                    "The prepared revision binding changed after launch validation.",
                )
            execution_resume_inputs = _verified_execution_resume_inputs(
                _ExecutionResumeTarget(
                    wrapper_dir=prepared_revision.run_dir.parents[1],
                    pipeline_run_id=prepared_revision.run_dir.name,
                    pipeline_config_sha256=prepared_revision.pipeline_config_sha256,
                )
            )
        wrapper_dir = (
            execution_resume_target.wrapper_dir
            if execution_resume_target is not None
            else RunDirectory.create(root, study.get("id"), job.id).path
        )
        wrapper_dir.mkdir(parents=True, exist_ok=True)
        bound_plan_revision_contract = (
            bound_change_request.planner_context()
            if bound_change_request is not None
            else ""
        )
        trial_run = scientific.target_trial_inputs is not None
        # A trial's outcome is the event its statement names, which the
        # compile already read from the question.
        candidate_outcome_concepts = (
            () if trial_run else explicit_outcome_concepts(
                question, confirmed_mortality_scope=_target_outcome(study),
            )
        )
        candidate_exposure_aggregation: Optional[str] = None
        candidate_authority: Optional[_CandidatePlanMaterializationAuthority] = None
        bound_baseline_requirements = (
            bound_change_request.baseline_requirements()
            if bound_change_request is not None else None
        )
        bound_population_requirements = (
            bound_change_request.population_requirements()
            if bound_change_request is not None else None
        )
        bound_analysis_inputs: Optional[AcceptedAnalysisInputs] = None
        carried_population_limitations: Optional[dict[str, Any]] = None
        source_agent_plan_revision_codes: tuple[str, ...] = ()
        plan_revision_guard = None
        if prepared_revision is not None and prepared_revision.failed_execution_replan:
            bound_plan_revision_contract = prepared_revision.prior_plan_contract or ""
            bound_baseline_requirements = prepared_revision.baseline_requirements
            bound_population_requirements = prepared_revision.population_requirements
        elif source_run_id:
            candidate_authority = _load_candidate_plan_materialization_authority(
                study=study,
                project_root=project_root,
                source_run_id=source_run_id,
                database=database,
                covariates=covariates,
                export_path=export_path,
            )
            if candidate_authority is not None:
                # The visible acceptance granted data preparation for the exact
                # metadata-only candidate.  It did not mutate StudyContext and
                # did not approve analysis.  Rebuild only the materialization
                # roster with those verified coordinates; the package-bound
                # Planner must still pause for a second review.
                target = candidate_authority.target_outcome
                primary_exposure = candidate_authority.primary_exposure
                candidate_outcome_concepts = candidate_authority.outcome_concepts
                candidate_exposure_aggregation = candidate_authority.primary_exposure_aggregation
                bound_baseline_requirements = candidate_authority.baseline_requirements
                bound_population_requirements = candidate_authority.population_requirements
                bound_analysis_inputs = candidate_authority.analysis_inputs
                carried_population_limitations = candidate_authority.carried_population_limitations
                foundation_profile = _data_foundation_profile(
                    export_path=export_path,
                    study=candidate_planning_study,
                    target=target,
                    primary_exposure=primary_exposure,
                    require_target=True,
                    require_primary_exposure=True,
                    covariates=covariates,
                    sensitivity_specs=sensitivity_specs,
                    additional_outcomes=candidate_outcome_concepts,
                    analysis_inputs=_candidate_analysis_inputs(candidate_authority),
                    trajectory_concepts=trajectory_concepts,
                    source_study=study,
                )
                bound_plan_revision_contract = candidate_authority.contract
                if patient_grouping is None:
                    # An accepted step that cannot run without patient groups
                    # binds the source's verified grouping, or stops here,
                    # before anything is materialized.
                    patient_grouping = run_patient_grouping.execution_patient_grouping(
                        study, step_ids=candidate_authority.patient_grouping_steps
                    )
            else:
                source_review = _load_plan_revision_source_review(
                    study=study,
                    project_root=project_root,
                    source_run_id=source_run_id,
                )
                inherited_population = source_review.facts.get("plan_population_requirements")
                if inherited_population is not None and bound_population_requirements is None:
                    bound_population_requirements = PlanPopulationRequirements.model_validate(inherited_population)
                inherited_baseline = source_review.facts.get("accepted_baseline_requirements")
                if inherited_baseline is not None:
                    bound_baseline_requirements = AcceptedBaselineRequirements.model_validate(inherited_baseline)
                source_agent_plan_revision_codes = _agent_plan_revision_codes(
                    source_review
                )
                from easyicu.webserver.research_plan_revision import load_plan_revision_guard

                plan_revision_guard = load_plan_revision_guard(
                    study=study, project_root=project_root,
                    source_run_id=source_run_id, review=source_review,
                )
                bound_plan_revision_contract = render_agent_plan_revision_contract(
                    source_review
                )
                bound_plan_revision_contract += "\n\n" + plan_revision_guard.prompt_contract()
                if prepared_revision is not None and prepared_revision.prior_plan_contract:
                    bound_plan_revision_contract = "\n\n".join((
                        prepared_revision.prior_plan_contract,
                        bound_plan_revision_contract,
                    ))
        from easyicu.webserver.scientific_runtime_projection import (
            filter_executable_exposure_groupings as _filter_executable_exposure_groupings,
            landmark_runtime_column_spec as _landmark_runtime_column_spec,
        )

        bound_exposure_groupings = _filter_executable_exposure_groupings(
            candidate_authority.exposure_groupings if candidate_authority else None,
            primary_exposure=primary_exposure,
        )
        if not source_run_id and execution_resume_inputs is None and development_resume_binding is None:
            from easyicu.webserver.research_plan_revision import load_configured_plan_groupings

            bound_exposure_groupings = _filter_executable_exposure_groupings(
                load_configured_plan_groupings(study=study, project_root=project_root),
                primary_exposure=primary_exposure,
            )
            if bound_exposure_groupings is not None and not metadata_only_planning:
                foundation_profile = _data_foundation_profile(
                    export_path=export_path, study=candidate_planning_study,
                    target=target, primary_exposure=primary_exposure,
                    require_target=True, require_primary_exposure=True,
                    covariates=covariates, sensitivity_specs=sensitivity_specs,
                    additional_outcomes=candidate_outcome_concepts,
                    analysis_inputs=bound_exposure_groupings.concepts,
                    trajectory_concepts=trajectory_concepts,
                    source_study=study,
                )
        if bound_analysis_inputs is None and prepared_revision is not None:
            # A repair on the same prepared input is still bound to the
            # accepted candidate's primary-analysis inputs.  Without them the
            # Planner roster falls back to relevance ranking and can lose the
            # reviewed inputs before any Provider call.
            bound_analysis_inputs = prepared_revision.analysis_inputs
        if execution.development_resume_scope is not None:
            from easyicu.webserver.research_launch_resume import (
                _development_resume_plan_contract,
                development_resume_requirement,
            )

            bound_plan_revision_contract = _development_resume_plan_contract(
                scope=execution.development_resume_scope,
                current_contract=bound_plan_revision_contract,
            )
            restored = []
            for name, current, model in (
                ("bound_baseline_requirements", bound_baseline_requirements, AcceptedBaselineRequirements),
                ("bound_population_requirements", bound_population_requirements, PlanPopulationRequirements),
                ("bound_analysis_inputs", bound_analysis_inputs, AcceptedAnalysisInputs),
            ):
                raw = development_resume_requirement(execution.development_resume_scope, name, current)
                restored.append(model.model_validate(raw) if raw is not None else None)
            bound_baseline_requirements, bound_population_requirements, bound_analysis_inputs = restored
        elif metadata_only_planning and execution_resume_inputs is None and bound_baseline_requirements is not None:
            from easyicu.webserver.pi_copilot.baseline_plan_decision import baseline_after_confirmation

            retained_baseline = baseline_after_confirmation(study, bound_baseline_requirements)
            if retained_baseline is None:
                bound_plan_revision_contract += (
                    "\n\nThe researcher confirmed using the signed design's baseline scope. "
                    "The previous baseline roster is no longer a requirement for this candidate."
                )
            bound_baseline_requirements = retained_baseline
        _progress(job, step="provider", label="Research Agent provider authorized")
        request_timeout, request_hard_timeout = _provider_request_timeouts_for_budget(
            selected_budget_mode
        )
        client, provider_public = provider_adapter.build_research_agent_provider_client(
            dict(provider),
            request_timeout=request_timeout,
            request_hard_timeout=request_hard_timeout,
            environ=research_provider_environment,
            **({"single_transport_attempt": True} if request.no_automatic_retries else {}),
        )
        if request.expected_provider_public is not None:
            provider_identity_keys = ("provider", "model", "credential_fingerprint",
                                      "endpoint_fingerprint", "credential_header",
                                      "base_url_endpoint", "session_binding_sha256")
            if any(provider_public.get(key) != request.expected_provider_public.get(key)
                   for key in provider_identity_keys):
                raise ResearchPipelineRunError("controlled_candidate_provider_identity_changed",
                                               "The original provider identity changed.")
        provider_hard_stop = None
        try:
            from easyicu.research_agent import ResearchAgentPipeline
            from easyicu.research_agent.acquisition.foundation import (
                acquire_universe_for_question,
            )
            from easyicu.research_agent.execution.runner import DockerRunner
            from easyicu.research_agent.orchestration.config import PipelineConfig
            from easyicu.research_agent.orchestration.profiles import (
                get_submission_profile,
            )
            from easyicu.research_agent.orchestration.services import PipelineServices
            from easyicu.research_agent.orchestration.workflow import HumanReviewPending
            from easyicu.research_agent.providers.hard_stop import HardStopClient

            from easyicu.webserver.research_job_recovery import bind_provider_recovery, existing_provider_task

            provider_hard_stop = _web_provider_task_for_job(
                job, existing=existing_provider_task(job),
                start=lambda: _start_web_provider_hard_stop(
                    wrapper_dir=wrapper_dir,
                    job_id=str(job.id),
                    declaration_sha256=(
                        study_context_owner.scientific_configuration_sha256(study)
                    ),
                    budget_mode=selected_budget_mode,
                    ledger_name=(
                        f"provider_hard_stop_retry_{_slug(job.id)}.json"
                        if execution_resume_target is not None
                        else "provider_hard_stop_ledger.json"
                    ),
                ),
            )
            bind_provider_recovery(job, wrapper_dir=wrapper_dir, task=provider_hard_stop, client=client)
            # The full review seed is only available after acquisition. For a
            # fresh metadata-only plan, freeze the smaller pre-call authority
            # before acquisition can dispatch its first Provider request.
            # An interrupted unknown request is never made replayable by this
            # seed; the restart owner independently checks the durable ledger.
            from easyicu.webserver.durable_research import current_service
            from easyicu.webserver.research_early_resume import fresh_seed_scope

            if (
                current_service() is not None
                and metadata_only_planning
                and selected_budget_mode == "planner_canary"
                and selected_credential_source == "pi_verified"
                and prepared.source_identity is not None
                and prepared_revision is None
                and execution_resume_target is None
                and development_resume_binding is None
                and fresh_seed_scope(scope=execution.development_resume_scope,
                                     acquisition=development_resume_acquisition,
                                     literature=development_resume_literature)
                and bound_change_request is None
                and not source_run_id
            ):
                from easyicu.webserver.research_early_resume import create_seed

                create_seed(
                    wrapper=wrapper_dir, study_id=str(study["id"]),
                    scientific_sha256=study_context_owner.scientific_configuration_sha256(study),
                    credential_source=selected_credential_source,
                    budget_mode=selected_budget_mode, provider_public=provider_public,
                    database=database, export_path=str(export_path),
                    runner_image=selected_runner_image,
                    original_source_identity=prepared.source_identity.to_dict(),
                    hard_stop_ledger_path=str(provider_hard_stop.ledger.path.resolve()),
                    hard_stop_task_id=str(provider_hard_stop.task_id),
                    hard_stop_declaration_sha256=study_context_owner.scientific_configuration_sha256(study),
                    study=study,
                )
            provider_public["provider_hard_stop"] = {
                "schema_version": "easyicu.web-provider-hard-stop-policy/1",
                "required": True,
                "enforced": True,
                "scope": "acquisition_through_pipeline_terminal",
            }
            hard_stop_limits = provider_hard_stop.ledger.limits
            acquisition_transport = client
            from easyicu.webserver.metadata_provider_client import (
                guarded_acquisition_supported, guarded_metadata_resume_scope,
            )

            if (
                current_service() is not None and metadata_only_planning
                and selected_budget_mode == "planner_canary"
                and selected_credential_source == "pi_verified"
                and prepared.source_identity is not None
                and prepared_revision is None and execution_resume_target is None
                and bound_change_request is None
                and not source_run_id and research_provider_environment is not None
                and guarded_acquisition_supported()
                and guarded_metadata_resume_scope(
                    has_checkpoint=development_resume_binding is not None,
                    scope=execution.development_resume_scope,
                    acquisition=development_resume_acquisition,
                )
            ):
                from easyicu.webserver.metadata_provider_client import MetadataProviderClient

                acquisition_transport = MetadataProviderClient(
                    inner=client, task=provider_hard_stop, provider=provider,
                    environment=research_provider_environment, public=provider_public,
                    timeout=request_timeout,
                )
                # Provider outage probes are part of this metadata-only run.
                # Guard them too: an interrupted probe has an unknown remote
                # outcome and must retain the same ledger and capacity slot.
                bind_provider_recovery(
                    job, wrapper_dir=wrapper_dir, task=provider_hard_stop,
                    client=acquisition_transport,
                )
            acquisition_client = HardStopClient(
                acquisition_transport,
                role="acquisition",
                task=provider_hard_stop,
            )

            _progress(
                job,
                step="data_foundation",
                label=(
                    "Reusing the digest-verified prepared input for a fresh "
                    "plan revision; new plan approval is still required"
                    if prepared_revision is not None
                    else
                    "Reusing the digest-verified cohort and trajectory from the "
                    "approved execution checkpoint"
                    if execution_resume_inputs is not None
                    else "Selecting concepts from database metadata; no patient data "
                    "will be read"
                    if metadata_only_planning
                    else "Selecting concepts and materializing a typed analysis universe"
                ),
            )
            # Descriptive intervals read source grouping even when the saved
            # design's variance does not; planning and execution share its owner.
            planning_grouping_status = None
            if metadata_only_planning and execution_resume_inputs is None:
                # The launch study, captured at launch: an in-flight run never
                # rereads the stored study for its identity (Carbon b15r2).
                patient_grouping, planning_grouping_status = run_patient_grouping.planning_patient_grouping(
                    study, bound=patient_grouping,
                    first_icu_stay_restricted=_verified_first_icu_stay_or_none(study) is not None,
                )
            carried_exposure_decisions = _carried_exposure_decisions(
                study=study,
                project_root=project_root,
                change_request=bound_change_request,
                source_run_id=source_run_id,
            )
            pre_acquisition_exposure = primary_exposure
            pre_acquisition_exposure_source = str(
                foundation_profile.get("primary_exposure_source_concept")
                or planning_exposure_source
                or primary_exposure
                or ""
            ).strip() or None
            if metadata_only_planning:
                pre_acquisition_exposure = (
                    _clean_text(execution_concepts.get("primary_exposure"), 160)
                    or metadata_planning_coordinates.get("primary_exposure")
                    or primary_exposure
                )
                pre_acq_agg = metadata_planning_coordinates.get(
                    "primary_exposure_aggregation"
                )
                if pre_acquisition_exposure and pre_acq_agg:
                    pre_acquisition_exposure = (
                        f"{pre_acquisition_exposure}_{pre_acq_agg}"
                    )
            elif configured_primary_exposure or primary_exposure:
                mat_agg = (
                    _primary_exposure_aggregation(study)
                    or candidate_exposure_aggregation
                )
                base_exposure = configured_primary_exposure or primary_exposure
                if (
                    base_exposure
                    and mat_agg
                    and not str(base_exposure).endswith(f"_{mat_agg}")
                ):
                    pre_acquisition_exposure = f"{base_exposure}_{mat_agg}"
            pre_acquisition_target = (
                (
                    getattr(metadata_planning_coordinates.get("endpoint"), "name", None)
                    if _clean_text(execution_concepts.get("outcome"), 160)
                    in {"", metadata_planning_coordinates.get("target_outcome")}
                    else None
                )
                or _clean_text(execution_concepts.get("outcome"), 160)
                or metadata_planning_coordinates.get("target_outcome")
                or target
                if metadata_only_planning
                else target
            )
            pre_acquisition_dependence = run_patient_grouping.runtime_patient_dependence(
                patient_grouping,
                validated_analysis_design,
                study=candidate_planning_study,
            )
            landmark_column_spec = _landmark_runtime_column_spec(
                study=candidate_planning_study,
                sensitivity_specs=sensitivity_specs,
                primary_exposure=pre_acquisition_exposure,
                primary_exposure_source=pre_acquisition_exposure_source,
                target_outcome=pre_acquisition_target,
                declared_covariates=covariates,
                covariate_operationalizations=dict(
                    study.get("covariate_operationalizations") or {}
                ),
                dependence=pre_acquisition_dependence,
                exposure_groupings=bound_exposure_groupings,
            )
            if execution_resume_inputs is not None:
                acquisition = _execution_resume_acquisition_projection(
                    execution_resume_inputs
                )
            elif grouped_continuation is not None:
                acquisition = grouped_continuation.acquisition()
            elif (
                metadata_only_planning
                and development_resume_acquisition is not None
                and development_resume_acquisition.kind
                == "metadata_only_planning_catalog"
            ):
                acquisition = _restore_metadata_only_planning_acquisition(
                    database=database,
                    export_path=export_path,
                    profile=development_resume_acquisition,
                    _demo_identity_study=scientific.study,
                    _demo_identity_source=prepared.source_identity,
                    output_dir=wrapper_dir / "pipeline_input",
                    endpoint=metadata_planning_coordinates.get("endpoint"),
                    patient_grouping=patient_grouping,
                    patient_grouping_status=planning_grouping_status,
                    operationalized_columns=tuple(
                        dict.fromkeys(
                            (
                                *metadata_operationalized_columns,
                                *(
                                    landmark_column_spec.operationalized_columns
                                    if landmark_column_spec is not None
                                    else ()
                                ),
                            )
                        )
                    ),
                )
            elif metadata_only_planning:
                arrangement_added: list[str] = []
                arrangement_omitted: set[str] = set()
                for decision in carried_exposure_decisions:
                    opt = str(decision.get("option") or "").strip()
                    p_col = str(decision.get("primary") or "").strip()
                    add_cols = [
                        str(item or "").strip()
                        for item in (decision.get("additional") or ())
                        if str(item or "").strip()
                    ]
                    if opt in {"analyse_both", "primary_and_secondary"}:
                        arrangement_added.extend([p_col, *add_cols])
                    elif opt == "only_primary":
                        if p_col:
                            arrangement_added.append(p_col)
                        arrangement_omitted.update(c for c in add_cols if c != p_col)
                acquisition = _metadata_only_planning_acquisition(
                    database=database,
                    export_path=export_path,
                    question=question,
                    llm=acquisition_client,
                    _demo_output_identity=_verified_demo_planning_output_identity(
                        study=scientific.study, source_identity=prepared.source_identity,
                        database=database, export_path=export_path,
                    ),
                    output_dir=wrapper_dir / "pipeline_input",
                    plan_change_request=bound_change_request,
                    target_outcome=metadata_planning_coordinates.get("target_outcome"),
                    confirmed_mortality_scope=_target_outcome(study),
                    endpoint=metadata_planning_coordinates.get("endpoint"),
                    required_concepts=(
                        target,
                        primary_exposure,
                        metadata_planning_coordinates.get("target_outcome"),
                        metadata_planning_coordinates.get("primary_exposure"),
                        # Every concept the question names reaches the roster,
                        # except additional exposures explicitly omitted by a recorded choice.
                        *(
                            column
                            for item in metadata_planning_coordinates.get(
                                "question_named_concepts"
                            )
                            or ()
                            for column in item["concepts"]
                            if column not in arrangement_omitted
                        ),
                        *arrangement_added,
                        *candidate_outcome_concepts,
                        *(metadata_planning_coordinates.get("required_adjustment_concepts") or ()),
                        *(metadata_planning_coordinates.get("required_subgroup_concepts") or ()),
                        *covariates,
                        *(
                            variable
                            for spec in sensitivity_specs
                            for variable in spec.source_materialization_variables
                        ),
                        *(
                            landmark_column_spec.source_concepts
                            if landmark_column_spec is not None
                            else ()
                        ),
                        *primary_cohort.cohort_required_concepts(
                            study.get("cohort"), study.get("analysis_design")
                        ),
                        # A declared trajectory design is admitted on the
                        # catalog's columns, so its concepts, and those its
                        # population reads, must be on it.
                        *trajectory_concepts,
                    ),
                    patient_grouping=patient_grouping,
                    patient_grouping_status=planning_grouping_status,
                    operationalized_columns=tuple(
                        dict.fromkeys(
                            (
                                *metadata_operationalized_columns,
                                *(
                                    landmark_column_spec.operationalized_columns
                                    if landmark_column_spec is not None
                                    else ()
                                ),
                            )
                        )
                    ),
                    first_icu_stay=_verified_first_icu_stay_or_none(study),
                    first_icu_stay_per_hospitalization=_verified_hospital_first_stay_or_none(study),
                    required_coordinates=(primary_exposure, target),
                )
            elif trial_run:
                # What the compile for the trial's card acquired, so the run
                # compiles the approved record again on its own context.
                acquisition = acquire_target_trial_universe(
                    scientific,
                    export_path=export_path,
                    llm=acquisition_client,
                    output_dir=wrapper_dir / "pipeline_input",
                )
            else:
                materialization_roster = _materialization_concept_roster(
                    foundation_profile=foundation_profile,
                    development_resume_acquisition=development_resume_acquisition,
                    baseline_requirements=bound_baseline_requirements,
                    exposure_decisions=carried_exposure_decisions,
                    protected_concepts=(
                        target or "",
                        *covariates,
                        *(
                            variable
                            for spec in sensitivity_specs
                            for variable in spec.source_materialization_variables
                        ),
                    ),
                    runtime_required_concepts=(
                        landmark_column_spec.source_concepts
                        if landmark_column_spec is not None
                        else ()
                    ),
                )
                from easyicu.webserver.scientific_runtime_projection import (
                    required_host_derivations as _required_host_derivations,
                )

                acquisition = acquire_universe_for_question(
                    export_dir=Path(export_path).expanduser(),
                    question=question,
                    llm=acquisition_client,
                    output_dir=wrapper_dir / "pipeline_input",
                    stem="web_research_universe",
                    target_outcome=target,
                    target_outcome_aggregation=metadata_planning_coordinates.get("target_outcome_aggregation"),
                    primary_exposure_concept=(
                        foundation_profile.get("primary_exposure_source_concept")
                        or primary_exposure
                    ),
                    outcome_concepts=materialization_roster["outcome_concepts"],
                    required_feature_concepts=materialization_roster[
                        "required_feature_concepts"
                    ],
                    static_concepts=materialization_roster["static_concepts"],
                    allowed_modules=foundation_profile["allowed_modules"],
                    concept_selection_authority=(
                        "host_exact"
                        if (
                            covariate_selection == "exact"
                            or development_resume_acquisition is not None
                        )
                        else "agent_selectable"
                    ),
                    retry_concept_selection=True,
                    cohort_window=window,
                    # The long panel spans the declared trajectory window,
                    # which the design owner reviewed; otherwise the outer
                    # materialization window.
                    trajectory_window=(
                        (
                            float(trajectory_design.window_start_hours),
                            float(trajectory_design.window_end_hours),
                        )
                        if trajectory_design is not None
                        else window
                    ),
                    database=database,
                    require_outcome=foundation_profile["require_outcome"],
                    emit_trajectory=(
                        # Signed trajectories use the same opaque stay keys as
                        # the grouped cohort. The materializer binds both tiers.
                        (trajectory_design is not None or patient_grouping is None
                         or any(spec.strategy == "time_varying" for spec in sensitivity_specs))
                        and _analysis_requires_longitudinal_trajectory(
                            candidate_planning_study,
                            validated_design=validated_analysis_design,
                        )
                    ),
                    # The time-varying input owner applies the private grouping
                    # to both row spaces together and emits opaque identifiers.
                    patient_grouping=(None if any(spec.strategy == "time_varying" for spec in sensitivity_specs) else patient_grouping),
                    # A reviewed design may name a cross-concept reading (for
                    # example an observability-preserving KDIGO stage) that no
                    # single concept can express.  Materialize exactly the
                    # declared derivations its variables require.
                    host_derivations=_required_host_derivations(
                        *(
                            landmark_column_spec.host_derivation_columns
                            if landmark_column_spec is not None
                            else ()
                        ),
                        primary_exposure,
                        foundation_profile.get("primary_exposure_source_concept"),
                        target,
                    ),
                    first_icu_stay=foundation_profile.get("first_icu_stay"),
                    first_icu_stay_per_hospitalization=foundation_profile.get("first_icu_stay_per_hospitalization"),
                    **({"source_time_axis": candidate_authority.source_time_axis}
                       if candidate_authority is not None and candidate_authority.source_time_axis is not None
                       else {}),
                )
                if (
                    foundation_profile.get("first_icu_stay") is not None
                    and not acquisition.blocked
                ):
                    _require_first_icu_stay_materialized(
                        acquisition, foundation_profile["first_icu_stay"]
                    )
                if foundation_profile.get("first_icu_stay_per_hospitalization") is not None and not acquisition.blocked:
                    _require_first_icu_stay_materialized(
                        acquisition, foundation_profile["first_icu_stay_per_hospitalization"], per_hospitalization=True,
                    )
                if not acquisition.blocked and any(spec.strategy == "time_varying" for spec in sensitivity_specs):
                    from easyicu.webserver.time_varying_runtime_projection import materialize_web_time_varying_input

                    source_exposure = foundation_profile.get("primary_exposure_source_concept") or primary_exposure
                    aggregation = _primary_exposure_aggregation(study)
                    acquisition = materialize_web_time_varying_input(
                        acquisition, specs=sensitivity_specs, export_path=Path(export_path).expanduser(),
                        database=database, patient_grouping=patient_grouping,
                        exposure_column=f"{source_exposure}_{aggregation}" if aggregation else str(source_exposure),
                    )
                elif not acquisition.blocked:
                    from easyicu.webserver.time_varying_runtime_projection import materialize_web_hospital_followup

                    acquisition = materialize_web_hospital_followup(acquisition,
                        specs=sensitivity_specs, export_path=Path(export_path).expanduser(), database=database)
            if acquisition.blocked or acquisition.universe_path is None:
                _finish_web_provider_hard_stop(
                    provider_hard_stop,
                    error="data_foundation_blocked",
                )
                return _write_projection(
                    wrapper_dir=wrapper_dir,
                    study=study,
                    provider=provider_public,
                    acquisition=acquisition,
                    run_dir=None,
                    blocked_reason="data_foundation_blocked",
                    plan_revision_source_run_id=source_run_id,
                    compiled_configuration_source_run_id=execution.compiled_configuration_source_run_id,
                )
            resolved_primary_exposure = primary_exposure
            if grouped_continuation is not None:
                resolved_primary_exposure = grouped_continuation.scientific_identity.get("primary_exposure")
            elif execution_resume_inputs is not None:
                # Exact execution retries reuse the reviewed scientific request;
                # fresh proposal heuristics may now select another aggregation.
                resolved_primary_exposure = execution_resume_inputs.scientific_identity.get(
                    "primary_exposure"
                )
            elif (
                not metadata_only_planning
                and (configured_primary_exposure or candidate_exposure_aggregation)
            ):
                resolved_primary_exposure = _resolve_materialized_primary_exposure(
                    configured=configured_primary_exposure or primary_exposure,
                    source_concept=foundation_profile.get(
                        "primary_exposure_source_concept"
                    ),
                    aggregation=(
                        _primary_exposure_aggregation(study)
                        or candidate_exposure_aggregation
                    ),
                    acquisition=acquisition,
                )
                if not resolved_primary_exposure:
                    raise ResearchPipelineRunError(
                        "research_pipeline_primary_exposure_aggregation_required",
                        "The configured primary exposure requires an explicit "
                        "analysis aggregation before planning can start.",
                    )
            elif primary_exposure and not metadata_only_planning:
                resolved_primary_exposure = _resolve_planner_proposed_primary_exposure(
                    source_concept=str(
                        foundation_profile.get("primary_exposure_source_concept")
                        or primary_exposure
                    ),
                    acquisition=acquisition,
                )
                if not resolved_primary_exposure:
                    raise ResearchPipelineRunError(
                        "research_pipeline_planner_exposure_proposal_unavailable",
                        "The Planner could not bind a reviewable materialized representation for the exposure named in the research question.",
                    )
            pipeline_target = target
            pipeline_outcome_columns: tuple[str, ...] | None = None
            if grouped_continuation is not None:
                pipeline_target = grouped_continuation.scientific_identity.get("target_outcome")
                pipeline_outcome_columns = tuple(grouped_continuation.scientific_identity.get("outcome_columns") or ())
            elif execution_resume_inputs is not None:
                pipeline_target = execution_resume_inputs.scientific_identity.get(
                    "target_outcome"
                )
                sealed_outcomes = execution_resume_inputs.scientific_identity.get(
                    "outcome_columns"
                )
                pipeline_outcome_columns = (
                    tuple(sealed_outcomes) if sealed_outcomes is not None else None
                )
            elif target and not metadata_only_planning:
                pipeline_target = _resolve_materialized_target_outcome(
                    source_concept=str(target),
                    acquisition=acquisition,
                )
                if not pipeline_target:
                    raise ResearchPipelineRunError(
                        "research_pipeline_target_outcome_materialization_unavailable",
                        "The selected outcome is not available as a verified analysis column in the materialized cohort.",
                        details={
                            "source_concept": str(target),
                            "available_analysis_columns": dict(
                                getattr(acquisition, "analysis_columns", {}) or {}
                            ),
                        },
                    )
            if metadata_only_planning and execution_resume_inputs is None:
                execution_concepts = study.get("execution_concepts")
                execution_concepts = (
                    execution_concepts
                    if isinstance(execution_concepts, Mapping)
                    else {}
                )
                # A configured concept still uses its endpoint's requested
                # analysis column (for example a window maximum).
                pipeline_target = (
                    (
                        getattr(metadata_planning_coordinates.get("endpoint"), "name", None)
                        if _clean_text(execution_concepts.get("outcome"), 160) in {
                            "", metadata_planning_coordinates.get("target_outcome"),
                        }
                        else None
                    )
                    or _clean_text(execution_concepts.get("outcome"), 160)
                    or metadata_planning_coordinates.get("target_outcome")
                    or None
                )
                resolved_primary_exposure = (
                    _clean_text(
                        execution_concepts.get("primary_exposure"),
                        160,
                    )
                    or metadata_planning_coordinates.get("primary_exposure")
                    or None
                )
                aggregation = metadata_planning_coordinates.get(
                    "primary_exposure_aggregation"
                )
                if resolved_primary_exposure and aggregation:
                    resolved_primary_exposure = (
                        f"{resolved_primary_exposure}_{aggregation}"
                    )
                planning_coordinate_readings.write_planning_coordinate_readings(
                    wrapper_dir,
                    planning_coordinate_readings.context_readings(
                        metadata_planning_coordinates.get("coordinate_readings") or (),
                        columns={"outcome": pipeline_target, "exposure": resolved_primary_exposure},
                        configured={
                            "outcome": bool(execution_concepts.get("outcome") or _target_outcome(study)),
                            "exposure": bool(execution_concepts.get("primary_exposure") or configured_primary_exposure),
                        },
                    ),
                    hints=(
                        reading
                        for reading in metadata_planning_coordinates.get("coordinate_readings") or ()
                        if reading.get("role") == "measurement"
                    ),
                )
            if candidate_outcome_concepts and execution_resume_inputs is None and grouped_continuation is None:
                resolve_outcomes = (
                    _resolve_planning_outcome_columns
                    if metadata_only_planning
                    else _resolve_materialized_outcome_columns
                )
                source_target = pipeline_target if metadata_only_planning else target
                pipeline_outcome_columns = resolve_outcomes(
                    source_concepts=tuple(dict.fromkeys((
                        *candidate_outcome_concepts,
                        *([str(source_target)] if source_target else []),
                    ))),
                    acquisition=acquisition,
                )
                if pipeline_target and pipeline_target not in pipeline_outcome_columns:
                    raise ResearchPipelineRunError(
                        "research_pipeline_plan_primary_outcome_missing",
                        "The requested outcome roster lost its primary endpoint.",
                    )
            elif (
                pipeline_outcome_columns is None
                and pipeline_target
                and not metadata_only_planning
                and not trial_run
                and execution_resume_inputs is None
                and grouped_continuation is None
            ):
                # Keep host-carried non-analysis stay columns (such as optional
                # ``los_icu`` for early-stay robustness replay) from being
                # guessed into ``cohort.outcome_columns`` when the question did
                # not name explicit outcome phrases.
                pipeline_outcome_columns = (str(pipeline_target),)
            if trial_run and execution_resume_inputs is None:
                # The coordinates the compile for the trial's card named.
                trial_coordinates = target_trial_run_coordinates(scientific, acquisition)
                pipeline_target = trial_coordinates["target_outcome"]
                pipeline_outcome_columns = trial_coordinates["outcome_columns"]
                resolved_primary_exposure = trial_coordinates["primary_exposure"]
            try:
                bound_preplan_literature = idea_mining.load_bound_prior_art_literature(
                    dict(study.get("idea_handoff") or {}),
                    research_question=question,
                )
            except idea_mining.IdeaMiningWebError as exc:
                detail = exc.detail
                raise ResearchPipelineRunError(
                    str(detail.get("error") or "prior_art_binding_invalid"),
                    str(
                        detail.get("reason")
                        or "The accepted Idea Mining literature receipt is invalid."
                    ),
                ) from exc
            if bound_preplan_literature is None:
                try:
                    bound_preplan_literature = (
                        literature_authority.load_bound_literature(
                            study=study,
                            research_question=question,
                        )
                    )
                except literature_authority.LiteratureAuthorityError as exc:
                    raise ResearchPipelineRunError(exc.code, exc.message) from exc
            reviewed_literature = candidate_authority.preplan_literature if candidate_authority else None
            # A bundle read for another question seeds nothing.
            if bound_preplan_literature is None and reviewed_literature is not None and str(
                    reviewed_literature.get("research_question") or "").strip() == question.strip():
                bound_preplan_literature = reviewed_literature
            if development_resume_literature is not None:
                bound_preplan_literature = development_resume_literature
            live_pubmed_requested = (
                bool(literature_search_authorized) and bound_preplan_literature is None
            )
            submission_profile_ref = _submission_profile_ref(
                budget_mode=selected_budget_mode,
                live_pubmed=live_pubmed_requested,
                runner_kind=execution.runner_kind,
            )
            submission_profile = get_submission_profile(submission_profile_ref)
            profile_options = submission_profile.pipeline_options()
            profile_options.update(
                {
                    "require_human_plan_review": True,
                    "enable_memory": False,
                    "enable_experience_bank": False,
                    "enable_reviewed_memory": False,
                    "reviewed_memory_namespaces": (),
                    # Copilot presents one complete digest-bound plan for the
                    # operator to approve. Runtime replanning would replace
                    # that approved plan without a second durable review.
                    "enable_replanning": False,
                }
            )
            from easyicu.webserver.scientific_runtime_projection import (
                WebScientificRuntimeProjectionError,
                compile_web_scientific_runtime_projection,
                resolve_operational_covariates,
            )
            from easyicu.research_agent.literature import (
                LiteratureBundle,
                manuscript_citable_keys,
            )

            try:
                runtime_literature = (
                    LiteratureBundle.model_validate(bound_preplan_literature)
                    if bound_preplan_literature is not None else None
                )
            except ValueError as exc:
                raise ResearchPipelineRunError(
                    "bound_literature_schema_invalid",
                    "The bound literature cannot satisfy the typed scientific contract.",
                ) from exc

            planning_endpoint = metadata_planning_coordinates.get("endpoint")
            runtime_primary_exposure_source = str(
                foundation_profile.get("primary_exposure_source_concept")
                or planning_exposure_source
                or primary_exposure
                or ""
            ).strip()
            runtime_projection_specs = _runtime_projection_sensitivity_specs(
                sensitivity_specs,
                primary_exposure_source=runtime_primary_exposure_source,
                primary_exposure=str(resolved_primary_exposure or ""),
                universe_path=Path(acquisition.universe_path),
                exposure_groupings=bound_exposure_groupings,
            )
            runtime_literature_keys = manuscript_citable_keys(runtime_literature)
            runtime_direct_comparator_keys = tuple(
                decision.citation_key
                for decision in (
                    runtime_literature.screening_decisions
                    if runtime_literature is not None
                    else ()
                )
                if decision.disposition == "include"
                and decision.evidence_role == "direct_comparator"
            )
            host_derived_bindings: tuple[dict[str, Any], ...] = ()
            try:
                universe_path = Path(acquisition.universe_path)
                if (
                    covariate_selection == "exact" and covariates
                    and candidate_planning_study.get("covariate_authority") == "agent_plan"
                    and scientific.target_trial_inputs is None
                    and universe_path.is_file()
                ):
                    resolution = resolve_operational_covariates(
                        universe_path, declared_covariates=covariates,
                        operationalizations=candidate_planning_study.get("covariate_operationalizations") or {},
                        study=candidate_planning_study,
                    )
                    candidate_planning_study = resolution.study_with_optional_omissions(
                        candidate_planning_study,
                        sealed_preferences=(
                            (execution_resume_inputs.scientific_identity.get("user_preferences") or {})
                            if execution_resume_inputs is not None else None
                        ),
                    )
                    covariates = _configured_covariates(candidate_planning_study)
                    if bound_analysis_inputs is not None and resolution.omitted_optional:
                        omitted = dict(resolution.omitted_optional)
                        retained_inputs = tuple(
                            name for name in bound_analysis_inputs.concepts if name not in omitted
                        )
                        bound_analysis_inputs = (
                            bound_analysis_inputs.model_copy(update={"concepts": retained_inputs})
                            if retained_inputs else None
                        )
                runtime_dependence = run_patient_grouping.runtime_patient_dependence(
                    patient_grouping, validated_analysis_design, study=candidate_planning_study,
                )
                runtime_projection = compile_web_scientific_runtime_projection(
                    exposure_groupings=bound_exposure_groupings,
                    exposure_decisions=carried_exposure_decisions,
                    exposure_analysis_columns=getattr(acquisition, "analysis_columns", None),
                    study=candidate_planning_study,
                    source_study=study,
                    sensitivity_specs=runtime_projection_specs,
                    primary_exposure=resolved_primary_exposure,
                    primary_exposure_source=runtime_primary_exposure_source,
                    target_outcome=pipeline_target,
                    declared_covariates=covariates,
                    covariate_operationalizations=dict(
                        candidate_planning_study.get("covariate_operationalizations") or {}
                    ),
                    target_is_event_status=(
                        bool(foundation_profile.get("require_outcome"))
                        or (
                            metadata_only_planning
                            and str(getattr(planning_endpoint, "kind", ""))
                            .strip()
                            .casefold()
                            == "binary"
                        )
                    ),
                    # The owner states dependence for designs and descriptive intervals.
                    dependence=runtime_dependence,
                    universe_path=universe_path,
                    scientific_configuration_sha256=(
                        study_context_owner.scientific_configuration_sha256(study)
                    ),
                    literature_citation_keys=runtime_literature_keys,
                    direct_comparator_literature_keys=(
                        runtime_direct_comparator_keys
                    ),
                )
                if runtime_projection is not None:
                    host_derived_bindings = tuple(
                        runtime_projection.host_derived_covariate_bindings
                    )
                if (
                    not host_derived_bindings
                    and covariate_selection == "exact"
                    and covariates
                    and not metadata_only_planning
                    and execution_resume_inputs is None
                    and Path(acquisition.universe_path).is_file()
                ):
                    # Display-only: the plan card lists host-derived bindings. A universe or
                    # binding the runtime compile cannot resolve is reported by that compile
                    # at its own owner, never by this projection.
                    try:
                        cov_resolution = resolve_operational_covariates(
                            Path(acquisition.universe_path),
                            declared_covariates=covariates,
                            operationalizations=dict(
                                candidate_planning_study.get("covariate_operationalizations") or {}
                            ),
                        )
                    except WebScientificRuntimeProjectionError:
                        cov_resolution = None
                    if cov_resolution is not None:
                        host_derived_bindings = tuple(
                            binding.to_dict()
                            for binding in cov_resolution.host_derived_bindings
                        )
            except WebScientificRuntimeProjectionError as exc:
                raise ResearchPipelineRunError(
                    exc.code,
                    str(exc),
                    details=exc.details,
                ) from exc
            if runtime_projection is not None:
                profile_options.update(
                    {
                        "current_case_scientific_runtime_authority": (
                            runtime_projection.authority
                        ),
                        "scientific_runtime_projection_sha256": (
                            runtime_projection.projection_sha256
                        ),
                    }
                )
            from easyicu.webserver.trajectory_runtime_projection import (
                compile_web_trajectory_runtime_projection,
            )

            try:
                trajectory_projection = compile_web_trajectory_runtime_projection(
                    dependence=runtime_dependence,
                    study=candidate_planning_study,
                    universe_path=Path(acquisition.universe_path),
                    scientific_configuration_sha256=(
                        study_context_owner.scientific_configuration_sha256(study)
                    ),
                    planning_catalog=metadata_only_planning,
                )
            except WebScientificRuntimeProjectionError as exc:
                raise ResearchPipelineRunError(
                    exc.code,
                    str(exc),
                    details=exc.details,
                ) from exc
            if trajectory_projection is not None:
                if runtime_projection is not None:
                    # Two sealed suites would each claim to be the run's one
                    # deterministic contract, and the executors share a single
                    # projection digest. Refuse rather than let the later
                    # assignment silently decide which design executed.
                    raise ResearchPipelineRunError(
                        "research_pipeline_conflicting_sealed_suites",
                        (
                            "This study compiles both a current-case suite and a "
                            "longitudinal trajectory suite; one run carries one "
                            "sealed scientific contract."
                        ),
                        details={
                            "field": "analysis_design",
                            "current_case_projection_sha256": (
                                runtime_projection.projection_sha256
                            ),
                            "trajectory_projection_sha256": (
                                trajectory_projection.projection_sha256
                            ),
                        },
                    )
                profile_options.update(
                    {
                        "trajectory_scientific_runtime_authority": (
                            trajectory_projection.authority
                        ),
                        "scientific_runtime_projection_sha256": (
                            trajectory_projection.projection_sha256
                        ),
                    }
                )
            runtime_analysis_only = bool(
                runtime_projection is not None and runtime_projection.analysis_only_execution
            )
            from easyicu.webserver.study_scientific_configuration import ScientificConfiguration

            capability_downgraded = (
                ScientificConfiguration.inspect(study).capability_downgraded_to_analysis_only()
            )
            if capability_downgraded:
                from easyicu.webserver.research_launch_runtime import (
                    capability_downgrade_profile_overrides,
                )

                profile_options.update(
                    capability_downgrade_profile_overrides(study, submission_profile)
                )
            analysis_only_execution = runtime_analysis_only or capability_downgraded
            if development_resume_binding is not None:
                profile_options.update(
                    {
                        "development_progressive_resume_checkpoint_path": (
                            development_resume_binding[0]
                        ),
                        "development_progressive_resume_checkpoint_sha256": (
                            development_resume_binding[1]
                        ),
                        "development_progressive_resume_reuse_bound_literature": True,
                    }
                )
            if (
                execution.development_resume_scope is not None
                and "required_primary_cohort_selection_mode" in execution.development_resume_scope.planning_requirements
            ):
                required_cohort_mode = execution.development_resume_scope.planning_requirements.get(
                    "required_primary_cohort_selection_mode"
                )
            elif prepared_revision is not None:
                required_cohort_mode = prepared_revision.required_primary_cohort_selection_mode
            elif candidate_authority is not None:
                required_cohort_mode = candidate_authority.primary_cohort_selection_mode
                if candidate_authority.primary_cohort_definition is not None:
                    from .research_launch_population import carried_population_mode, prepared_candidate_selection_mode

                    required_cohort_mode = carried_population_mode(
                        required_cohort_mode, candidate_definition=candidate_authority.primary_cohort_definition,
                    )
                    required_cohort_mode = prepared_candidate_selection_mode(
                        candidate_definition=candidate_authority.primary_cohort_definition,
                        required_mode=required_cohort_mode,
                        source_basis=bound_export_selection_basis(study, export_path),
                        source_report=bound_export_selection_report(export_path),
                        database=database,
                    )
            elif metadata_only_planning:
                from .research_launch_population import stated_population_mode

                required_cohort_mode = stated_population_mode(study)
            else:
                from .research_launch_population import question_population_mode

                required_cohort_mode = question_population_mode(
                    _planner_cohort_selection_mode(study), study=study, question=question,
                )
            declarations = research_context_declarations(
                replace(scientific, patient_grouping=patient_grouping, covariates=covariates,
                        materialization_study=candidate_planning_study),
                export_path=export_path, acquisition=acquisition,
                source_identity=prepared.source_identity.to_dict() if prepared.source_identity is not None else None,
                exposure_decisions=carried_exposure_decisions,
            )
            from .research_launch_population import resolved_launch_population_mode

            required_cohort_mode = resolved_launch_population_mode(
                required_mode=required_cohort_mode, question=question, database=database,
                acquisition=acquisition, declarations=declarations,
            )
            config = PipelineConfig(
                workdir=wrapper_dir / "pipeline",
                no_automatic_retries=True if request.no_automatic_retries else None,
                enable_publication_figure_skill=publication_skill_flags[
                    "nature_figure_enabled"
                ],
                enable_nature_writing_skill=publication_skill_flags[
                    "nature_writing_enabled"
                ],
                extension_activation=user_extension_activation,
                # Strict manuscript enforcement can only bind the host's
                # typed ScientificClaim placeholders when the writer receives
                # the claim-aware v2 evidence digest.  The primary-only v1
                # digest omits that authority and would make an otherwise
                # valid Web analysis fail at the writing boundary.
                # This explicit development-only owner may execute without
                # implying reportable science. All other Web routes retain
                # their existing reportable-capability requirement.
                require_reportable_scientific_capability=not analysis_only_execution,
                development_diagnostic=runtime_analysis_only,
                required_primary_cohort_selection_mode=required_cohort_mode,
                enable_pdf_render=(
                    submission_profile.generate_manuscript is not False
                    and not capability_downgraded
                ),
                latex_draft_watermark=True,
                bound_preplan_literature=bound_preplan_literature,
                bound_plan_revision_contract=(bound_plan_revision_contract or None),
                bound_plan_deliverables=study.get("plan_deliverables"),
                infer_plan_deliverables=(
                    True if not analysis_only_execution and selected_budget_mode in {"planner_canary", "full_reviewed"}
                    else None
                ),
                default_plan_deliverables=(
                    None if analysis_only_execution else reviewed_article_deliverable_defaults(
                        submission_profile, budget_mode=selected_budget_mode,
                    )
                ),
                bound_population_requirements=(
                    bound_population_requirements.model_dump(mode="json")
                    if bound_population_requirements is not None else None
                ),
                carried_unapplied_population_criteria=carried_population_limitations,
                bound_baseline_requirements=(
                    bound_baseline_requirements.model_dump(mode="json")
                    if bound_baseline_requirements is not None
                    else None
                ),
                bound_analysis_inputs=(
                    bound_analysis_inputs.model_dump(mode="json")
                    if bound_analysis_inputs is not None
                    else None
                ),
                bound_target_trial=(
                    runtime_projection.bound_target_trial
                    if runtime_projection is not None
                    else None
                ),
                **_exposure_grouping_config(
                    metadata_only_planning=metadata_only_planning,
                    development_continuation=development_resume_binding is not None,
                    candidate_groupings=bound_exposure_groupings,
                ),
                # Live PubMed is frozen by the selected additive profile, not
                # passed as an ad-hoc override. When an accepted Idea handoff
                # already supplies a digest-bound receipt, the no-search
                # profile above prevents a silent second retrieval.
                runner_kind=submission_profile.requires_runner,
                runner_image=(selected_runner_image or DockerRunner.DEFAULT_IMAGE),
                runner_network="none",
                max_provider_attempts_per_run=(
                    hard_stop_limits.max_provider_attempts_per_run
                ),
                max_provider_attempts_per_batch=(
                    hard_stop_limits.max_provider_attempts_per_batch
                ),
                max_total_tokens_per_run=hard_stop_limits.max_total_tokens_per_run,
                max_total_tokens_per_batch=(
                    hard_stop_limits.max_total_tokens_per_batch
                ),
                max_estimated_cost_usd_per_batch=(
                    hard_stop_limits.max_estimated_cost_usd_per_batch
                ),
                max_wall_clock_seconds_per_task=(
                    hard_stop_limits.max_wall_clock_seconds_per_task
                ),
                provider_input_cost_usd_per_million_tokens=(
                    hard_stop_limits.input_cost_usd_per_million_tokens
                ),
                provider_output_cost_usd_per_million_tokens=(
                    hard_stop_limits.output_cost_usd_per_million_tokens
                ),
                # User-requested Web planning is already bounded by the durable
                # provider hard stop above.  The smaller routine-E1 iteration
                # envelope is intentionally not applied here: progressive plans
                # can require more than six valid, checkpointed calls even when
                # every remaining step succeeds on its first attempt.
                development_planner_efficiency_max_calls=None,
                development_planner_efficiency_max_reported_tokens=None,
                development_planner_efficiency_max_wall_seconds=None,
                **profile_options,
            )
            original_recovery_seed = (
                load_recovery_seed(wrapper_dir)
                if execution_resume_target is not None
                else None
            )
            execution_runtime_revision = None
            if execution_resume_target is not None:
                current_scientific_digest = (
                    study_context_owner.scientific_configuration_sha256(study)
                )
                config = _validated_execution_retry_config(
                    current_config=config,
                    target=execution_resume_target,
                    recovery_seed=original_recovery_seed,
                    current_scientific_digest=current_scientific_digest,
                    prepared_package_binding=prepared_package_binding,
                )
                from easyicu.research_agent.orchestration.runtime_revision import (
                    prepare_execution_runtime_revision,
                )

                config, execution_runtime_revision = prepare_execution_runtime_revision(
                    approved_config=config,
                    runner_image=selected_runner_image or DockerRunner.DEFAULT_IMAGE,
                    run_dir=wrapper_dir / "pipeline" / execution_resume_target.pipeline_run_id,
                )
            from easyicu.webserver.time_origin_source_authority import attest_case_duration_for_review, review_time_origin_attestor
            from easyicu.webserver.case_duration_materialization import (
                attest_case_duration_metadata, materialize_approved_case_duration_universe,
            )

            planning_client = client
            if acquisition_transport is not client:
                # The metadata-only plan uses the guarded transport for its
                # Planner role only. Other roles and reviewed execution retain
                # their existing client and authority.
                from easyicu.research_agent.providers.llm import LLMRouter

                planning_client = LLMRouter(default=client, planner=acquisition_transport)
            from functools import partial
            from easyicu.webserver.first_observed_deferred_execution import (
                consume_approved_first_observed_input, publish_approved_source_flow,
            )

            create_pipeline = partial(
                ResearchAgentPipeline.from_config,
                config,
                services=PipelineServices(
                    llm=planning_client,
                    deferred_first_observed_consumer=partial(
                        consume_approved_first_observed_input, provider_task=provider_hard_stop,
                    ),
                    deferred_first_observed_late_publisher=publish_approved_source_flow,
                    deferred_first_observed_stage=_deferred_stage,
                    metadata_outline_journal_task=(
                        provider_hard_stop if acquisition_transport is not client else None
                    ),
                    metadata_outline_guard_verifier=(
                        acquisition_transport.verify_outline_retry_guard
                        if acquisition_transport is not client else None
                    ),
                    time_origin_attestor=review_time_origin_attestor,
                    case_duration_attestor=attest_case_duration_for_review,
                    case_duration_metadata_attestor=attest_case_duration_metadata,
                    approved_case_duration_materializer=materialize_approved_case_duration_universe,
                    human_review_gate=_WebHumanReviewGate(),
                    provider_hard_stop=provider_hard_stop,
                    execution_runtime_revision=execution_runtime_revision,
                    plan_revision_guard=plan_revision_guard,
                ),
            )
            try:
                config_payload = config.recovery_payload()
                PipelineConfig.from_recovery_payload(
                    config_payload,
                    expected_digest=config.canonical_digest(),
                )
            except ValueError as exc:
                raise ResearchPipelineRunError(
                    "research_pipeline_review_config_not_recoverable",
                    "The run configuration cannot be reconstructed safely.",
                ) from exc
            recovery_seed = original_recovery_seed
            if recovery_seed is None:
                recovery_seed = WebReviewRecoverySeed.create(
                    wrapper_dir=str(wrapper_dir.resolve()),
                    study=study,
                    scientific_configuration_sha256=(
                        study_context_owner.scientific_configuration_sha256(study)
                    ),
                    provider_meta=dict(provider),
                    provider_public=dict(provider_public),
                    credential_source=selected_credential_source,
                    budget_mode=selected_budget_mode,
                    prepared_package_binding=prepared_package_binding,
                    pipeline_config=config_payload,
                    pipeline_config_sha256=config.canonical_digest(),
                    acquisition_projection=(
                        _acquisition_recovery_projection(acquisition)
                    ),
                    hard_stop_ledger_path=str(
                        provider_hard_stop.ledger.path.resolve()
                    ),
                    hard_stop_task_id=str(provider_hard_stop.task_id),
                    hard_stop_declaration_sha256=(
                        study_context_owner.scientific_configuration_sha256(study)
                    ),
                    created_at=time.time(),
                )
                # This local seed precedes Planner execution. If the process dies
                # after the pipeline checkpoint but before the global index update,
                # bounded reconciliation can still discover the exact pause.
                _register_recoverable_work_root(root)
                put_recovery_seed(recovery_seed)
            _progress(
                job,
                step="research_pipeline",
                label=(
                    "Research Agent planning started; execution remains blocked "
                    "pending human plan review"
                ),
            )
            run_arguments = dict(
                question=question,
                cohort=(
                    execution_resume_inputs.cohort_path
                    if execution_resume_inputs is not None
                    else acquisition.universe_path
                ),
                cohort_authority_path=(
                    execution_resume_inputs.cohort_authority_path
                    if execution_resume_inputs is not None
                    else acquisition.cohort_authority_path
                ),
                cohort_authority_ref=(
                    execution_resume_inputs.cohort_authority_ref
                    if execution_resume_inputs is not None
                    else (
                        acquisition.cohort_authority_ref.to_dict()
                        if acquisition.cohort_authority_ref is not None
                        else None
                    )
                ),
                trajectory_path=(
                    execution_resume_inputs.trajectory_path
                    if execution_resume_inputs is not None
                    else acquisition.trajectory_path
                ),
                trajectory_authority_path=(
                    execution_resume_inputs.trajectory_authority_path
                    if execution_resume_inputs is not None
                    else acquisition.trajectory_authority_path
                ),
                trajectory_authority_ref=(
                    execution_resume_inputs.trajectory_authority_ref
                    if execution_resume_inputs is not None
                    else (
                        acquisition.trajectory_authority_ref.to_dict()
                        if acquisition.trajectory_authority_ref is not None
                        else None
                    )
                ),
                database=database,
                target_outcome=pipeline_target,
                outcome_columns=pipeline_outcome_columns,
                # A trial run names no endpoint: its signed suite binds one.
                endpoint=None if trial_run else acquisition.endpoint,
                primary_exposure=resolved_primary_exposure,
                **declarations,
                resume_run_id=(
                    execution_resume_target.pipeline_run_id
                    if execution_resume_target is not None
                    else None
                ),
                resume_from_step_id=(
                    execution_resume_target.resume_from_step_id
                    if execution_resume_target is not None
                    else None
                ),
                progress_callback=lambda event: _pipeline_progress(job, event),
                stop_after_analysis=analysis_only_execution,
            )
            if prepared_revision is not None:
                # Preserve the sealed scientific input coordinates rather
                # than infer a new window, endpoint or aggregation from prose.
                # A fresh plan is nevertheless generated and reviewed normally.
                from easyicu.research_agent.schema import UserPreferences

                identity = execution_resume_inputs.scientific_identity
                for name in (
                    "cohort_name", "database", "inclusion_criteria",
                    "exclusion_criteria", "id_columns", "concept_descriptions", "notes",
                ):
                    if name in identity:
                        run_arguments[name] = identity[name]
                run_arguments["time_windows"] = [
                    TimeWindow.model_validate(item) for item in identity.get("time_windows", ())
                ]
                sealed_preferences = dict(identity.get("user_preferences") or {})
                UserPreferences.model_validate(sealed_preferences)
                run_arguments["user_preferences"] = sealed_preferences
            if grouped_continuation is not None:
                run_arguments.update(grouped_continuation.run_arguments())
            # The live verifier is server-owned and scoped to this study. It
            # checks actual staged cohort bytes and signed preparation on each
            # population compilation; no request-supplied proof is trusted.
            from easyicu.webserver.first_observed_run_guard import host_first_observed_review_scope

            from easyicu.research_agent.orchestration.profiles import is_paper_facing_profile
            from easyicu.research_agent.orchestration.workflow import PLAN_REPAIR_LIMIT, run_plan_with_repairs

            def invoke_candidate():
                attempted_pipeline = create_pipeline()
                result = call_with_failure_location(attempted_pipeline.run, runner_kind=execution.runner_kind, **run_arguments)
                return attempted_pipeline, result

            with host_first_observed_review_scope(study_context_id=str(study["id"])):
                (pipeline, outcome), plan_repair = run_plan_with_repairs(
                    invoke_candidate,
                    check_failure=_repairable_plan_check,
                    notify=lambda attempt: _progress(
                        job, step="planning", label="Revising the candidate plan after an EasyICU check.",
                        current=attempt, total=PLAN_REPAIR_LIMIT, actor="system",
                        planning_unit="plan", retry_phase="rejected",
                    ),
                    enabled=(
                        config.require_human_plan_review and not config.no_automatic_retries
                        and execution_resume_target is None and development_resume_binding is None
                        and grouped_continuation is None and not analysis_only_execution
                    ),
                    offer_exhausted_review=not config.planner_only and not is_paper_facing_profile(submission_profile.name),
                )
            if execution_resume_target is not None and isinstance(
                outcome, HumanReviewPending
            ):
                raise ResearchPipelineRunError(
                    "research_pipeline_execution_retry_unexpected_plan_review",
                    "The exact-plan execution retry unexpectedly requested a new "
                    "plan review; no approval was created or overwritten.",
                )
            if isinstance(outcome, HumanReviewPending):
                run_dir = Path(outcome.run_dir)
                if source_agent_plan_revision_codes and exhausted_plan_review(outcome.requests) is None:
                    outcome = _mark_nonconvergent_plan_revision(
                        outcome,
                        source_codes=source_agent_plan_revision_codes,
                        current_review=_load_pending_scientific_review(
                            run_dir, outcome
                        ),
                    )
                put_review_recovery_record(recovery_seed.record(str(outcome.run_id)))
                entry = _PendingRun(
                    pipeline=pipeline,
                    provider_client=client,
                    pending=outcome,
                    wrapper_dir=wrapper_dir,
                    study=study,
                    provider=provider_public,
                    acquisition=acquisition,
                    created_at=time.time(),
                    credential_source=selected_credential_source,
                    budget_mode=selected_budget_mode,
                    prepared_package_binding=prepared_package_binding,
                    provider_hard_stop=provider_hard_stop,
                )
                _PENDING_REVIEWS.register(entry)
                return _write_projection(
                    wrapper_dir=wrapper_dir,
                    study=study,
                    provider=provider_public,
                    acquisition=acquisition,
                    run_dir=run_dir,
                    pending=outcome,
                    plan_revision_source_run_id=source_run_id,
                    compiled_configuration_source_run_id=execution.compiled_configuration_source_run_id,
                    host_derived_covariate_bindings=host_derived_bindings,
                    **({"plan_repair": plan_repair} if plan_repair is not None else {}),
                )
            projection = _write_terminal_projection(
                job=job,
                provider_task=provider_hard_stop,
                wrapper_dir=wrapper_dir,
                study=study,
                provider=provider_public,
                acquisition=acquisition,
                run_dir=Path(outcome.manifest_path).parent,
                plan_revision_source_run_id=source_run_id,
                compiled_configuration_source_run_id=execution.compiled_configuration_source_run_id,
                host_derived_covariate_bindings=host_derived_bindings,
            )
            _cleanup_recovery_after_projection(
                wrapper_dir=wrapper_dir,
                projection=projection,
            )
            return projection
        except ResearchPipelineRunError as exc:
            if isinstance(exc, RecordedProviderStop):
                raise
            from easyicu.webserver.provider_job_recovery import defer_provider_failure

            if not defer_provider_failure(job, exc):
                _finish_web_provider_hard_stop(
                    provider_hard_stop,
                    error="research_pipeline_error",
                )
            _record_pipeline_failure(
                wrapper_dir=wrapper_dir,
                study=study,
                provider=provider_public,
                exc=exc,
                code=exc.code,
                execution_retry_id=(
                    str(job.id) if execution_resume_target is not None else None
                ),
            )
            from easyicu.webserver.pi_copilot.plan_decisions import (
                covariate_operationalization_stop_result,
            )

            decision_result = covariate_operationalization_stop_result(wrapper_dir)
            if decision_result is not None:
                return decision_result
            raise
        except Exception as exc:
            from easyicu.webserver.provider_job_recovery import defer_provider_failure

            if not defer_provider_failure(job, exc):
                _finish_web_provider_hard_stop(
                    provider_hard_stop,
                    error=_pipeline_failure_category(exc),
                )
            code = _pipeline_failure_code(exc, budget_mode=selected_budget_mode)
            diagnostic = _record_pipeline_failure(
                wrapper_dir=wrapper_dir,
                study=study,
                provider=provider_public,
                exc=exc,
                code=code,
                execution_retry_id=(
                    str(job.id) if execution_resume_target is not None else None
                ),
            )
            from easyicu.webserver.pi_copilot.baseline_plan_decision import baseline_stop_result
            from easyicu.webserver.pi_copilot.plan_decisions import capability_gap_stop_result
            from easyicu.webserver.pi_copilot.survival_plan_decision import family_stop_result

            decision_result = (
                family_stop_result(wrapper_dir)
                or capability_gap_stop_result(wrapper_dir)
                or baseline_stop_result(wrapper_dir)
            )
            if decision_result is not None:
                return decision_result
            if code == "research_pipeline_provider_timeout":
                _progress(
                    job,
                    step="planning",
                    label=(
                        "The model provider timed out; the run stopped without "
                        "approving a plan or starting analysis."
                    ),
                    status="error",
                )
                message = (
                    "The configured model provider timed out while the Research "
                    "Agent was generating a contract-valid plan. No analysis was run."
                )
            elif code == "research_pipeline_metadata_provider_capacity_unavailable":
                message = (
                    "A previous metadata model request still occupies the allowed "
                    "capacity. This request was not sent. Preserve the run record; "
                    "the previous request may still be running at the model service. "
                    "EasyICU frees the slot on its own once the earlier worker has "
                    "surely ended. If this persists after a restart, quit EasyICU, "
                    "move ~/.easyicu/metadata-provider-slots.sqlite3 aside (keep it, "
                    "do not delete it) and start again."
                )
            elif code == "research_pipeline_metadata_shared_scope_unavailable":
                message = (
                    "The configured shared model coordination scope could not be "
                    "verified. This request was not sent. Check the enrolled homes "
                    "and preserve all earlier request records."
                )
            elif code == "research_pipeline_plan_contract_exhausted":
                message = (
                    "The model used every bounded planning attempt without producing "
                    "a contract-valid plan. No analysis was run."
                )
            elif code == "research_pipeline_planner_efficiency_budget_exhausted":
                message = (
                    "The development Planner reached its call, token, or time budget. "
                    "Its validated checkpoint prefix was preserved; no analysis was run."
                )
            elif code == "research_pipeline_planner_provider_unavailable":
                message = (
                    "The model provider became temporarily unavailable while the "
                    "Planner was running. Its validated checkpoint prefix was "
                    "preserved; no analysis was run."
                )
            elif code == "research_pipeline_progressive_compile_failed":
                message = _progressive_compile_failure_message(exc)
            elif code == "prompt_transport_budget_exceeded":
                message = "The request exceeded the model transport size limit."
            elif code == "research_pipeline_execution_runtime_unavailable":
                # A host-environment failure, not a scientific one. Saying so
                # is the whole point: the generic wording sent the researcher
                # looking for a problem in their study. Reported through the
                # raised code and message only -- ``_progress`` raises on a
                # pending cancellation, which would replace this cause.
                message = (
                    "The container runtime that executes analysis code was not "
                    "available, so no analysis was run. Start it and run again."
                )
            elif code == "research_pipeline_plan_step_needs_sandbox":
                message = (
                    "This step needs code the desktop app cannot run safely. "
                    "Remove or change this step before approving the plan. No analysis was run."
                )
            elif code == "research_pipeline_trajectory_authority_refused":
                message = (
                    "The plan departed from the trajectory design EasyICU signed "
                    "for this study (its signed steps, their order and methods, "
                    "or the sealed population), so the host refused it and the "
                    "run stopped before producing a governed result."
                )
            elif code == "research_pipeline_scientific_authority_refused":
                message = (
                    "The plan departed from the analysis design EasyICU signed "
                    "for this study (for example its landmark, exposure coding "
                    "or model set), so the host refused it before any analysis "
                    "ran."
                )
            elif code == "research_pipeline_runner_image_mismatch":
                message = (
                    "The analysis runner image was built from different EasyICU "
                    "source or dependencies than this checkout, so no analysis "
                    "was run. Rebuild it from the current commit and restart "
                    "the service."
                )
            else:
                message = (
                    "The Research Agent pipeline stopped before it could produce a "
                    f"governed result ({_pipeline_failure_category(exc)})."
                )
            raise ResearchPipelineRunError(
                code,
                message,
                details={
                    "failure_type": _pipeline_failure_category(exc),
                    "diagnostic": diagnostic,
                },
            ) from exc

    from easyicu.webserver.research_job_recovery import wrap_pipeline_runner

    return wrap_pipeline_runner(runner, request)


@recover_review
def resume_research_pipeline(
    *,
    run_id: str,
    study_context_id: str,
    decision: str,
    reviewer: str,
    note: str,
    job: Any,
    current_study_context: Optional[Mapping[str, Any]] = None,
    provider_environment: Optional[Mapping[str, str]] = None,
    require_recorded_decision: bool = False,
    confirm_recommended_default: bool = False,
) -> Dict[str, Any]:
    """Resume one digest-bound plan review, including after host restart."""

    if str(run_id).startswith("append-"):
        from easyicu.webserver.research_append_run import resume_append_review

        return resume_append_review(run_id=run_id, study_context_id=study_context_id,
                                    decision=decision, reviewer=reviewer, note=note,
                                    current_study=current_study_context, job=job,
                                    require_recorded_decision=require_recorded_decision)
    key = _clean_text(run_id, 160)
    resolved = str(decision or "").strip().lower()
    if resolved not in {"approved", "rejected"}:
        raise ResearchPipelineRunError(
            "research_pipeline_review_decision_invalid",
            "Choose approved or rejected for the pending plan review.",
        )
    entry = _PENDING_REVIEWS.get(key)
    if entry is None:
        try:
            entry = recover_pending_review(
                key,
                provider_environment=provider_environment,
                reviewer_identity=server_reviewer_identity(),
                rejection_only=resolved == "rejected",
            )
        except Exception as exc:
            raise ResearchPipelineRunError(
                "research_pipeline_review_recovery_failed",
                "The saved plan review could not be restored safely.",
                details={"failure_type": _pipeline_failure_category(exc)},
            ) from exc
        if entry is None:
            raise ResearchPipelineRunError(
                "research_pipeline_review_not_resumable",
                "No saved plan review exists for this run.",
            )
        entry = _PENDING_REVIEWS.install_recovered(key, entry)
    if _clean_text(entry.study.get("id"), 160) != _clean_text(study_context_id, 160):
        raise ResearchPipelineRunError(
            "research_pipeline_review_study_mismatch",
            "The pending review belongs to a different research project.",
        )
    if resolved == "approved":
        deferred_scope = _deferred_review_scope(pending=entry.pending, study_context_id=study_context_id)
        if deferred_scope is not None and deferred_scope.get("verified") is not True:
            raise ResearchPipelineRunError(
                "research_pipeline_deferred_review_unverified",
                "The deferred input scope could not be verified for this review.",
            )
        if (entry.budget_mode == "deferred_reviewed") != (deferred_scope is not None):
            raise ResearchPipelineRunError(
                "research_pipeline_deferred_review_stage_mismatch",
                "The review stage does not match its verified deferred input scope.",
            )
        from easyicu.webserver.scientific_runtime_projection import (
            kdigo_observability_authority_missing,
        )

        runtime_authorities = getattr(
            entry.pipeline, "_scientific_runtime_authorities", None
        )
        runtime_authority = getattr(runtime_authorities, "current_case", None)
        materialized_exposure = getattr(runtime_authority, "exposure_column", None)
        if kdigo_observability_authority_missing(
            _primary_exposure(entry.study), materialized_exposure
        ):
            # Report which remedy applies by reading the staged cohort's
            # schema: the receipts either exist and the strict exposure can be
            # materialized from them, or the renal module must be re-extracted.
            from easyicu.webserver.research_launch_scientific import (
                source_authority_export_path,
            )
            from easyicu.webserver.scientific_runtime_projection import (
                export_kdigo_strict_derivation_available,
            )

            # A raw official-Demo study's receipts live in its registered
            # export, not the raw folder (S1540 sweep, Carbon b14r1). This
            # only words the remedy: an export that cannot be resolved reads
            # as not derivable and the typed stop stands (Carbon b14r2).
            try:
                remedy_export = source_authority_export_path(entry.study) or None
            except (ResearchPipelineRunError, dataio.ExportCohortError, OSError, ValueError, KeyError, TypeError):
                remedy_export = None
            derivable = export_kdigo_strict_derivation_available(remedy_export)
            raise ResearchPipelineRunError(
                "research_pipeline_kdigo_observability_authority_missing",
                "This KDIGO plan uses an exposure that can collapse incomplete observation evidence into stage 0. "
                + (
                    "Change the exposure to aki_stage_strict, which this source can materialize, and re-plan."
                    if derivable
                    else "Re-extract the renal module so it carries the per-component KDIGO evidence receipts, then re-plan."
                ),
                details={
                    "required_binding": "aki_stage_strict",
                    "strict_derivation_available": derivable,
                },
            )
    if resolved == "approved" and current_study_context is not None:
        planned_digest = study_context_owner.scientific_configuration_sha256(
            entry.study
        )
        current_digest = study_context_owner.scientific_configuration_sha256(
            dict(current_study_context)
        )
        if current_digest != planned_digest:
            _PENDING_REVIEWS.discard(key, expected=entry)
            remove_review_recovery_record(key)
            _remove_local_recovery(entry.wrapper_dir)
            _finish_web_provider_hard_stop(
                entry.provider_hard_stop,
                error="configuration_superseded",
            )
            raise ResearchPipelineRunError(
                "research_pipeline_review_configuration_superseded",
                "The scientific setup changed after this plan was generated; the old plan cannot be approved.",
                details={
                    "planned_scientific_configuration_sha256": planned_digest,
                    "current_scientific_configuration_sha256": current_digest,
                },
            )
    if resolved == "approved" and entry.budget_mode == "planner_canary":
        raise ResearchPipelineRunError(
            "research_pipeline_planner_canary_execution_blocked",
            "A Planner-only canary cannot approve or execute its proposed plan.",
        )
    if confirm_recommended_default and (
        resolved != "approved" or exhausted_plan_review(entry.pending.requests) is None
    ):
        raise ResearchPipelineRunError(
            "research_pipeline_review_decision_invalid",
            "The current review has no recommended partial-plan confirmation.",
        )
    if resolved == "approved" and not _plan_has_complete_reviewable_recommendation(
        _pending_plan_authority(entry.pending)
    ):
        raise ResearchPipelineRunError(
            "research_pipeline_reviewable_plan_required",
            "This candidate predates the complete reviewable-plan contract and "
            "must be regenerated before it can be approved.",
        )
    if resolved == "approved":
        current_review = _load_pending_scientific_review(
            Path(entry.pending.run_dir), entry.pending
        )
        if not current_review and _pending_icd_source_required(Path(entry.pending.run_dir), entry.pending):
            raise ResearchPipelineRunError(
                "scientific_plan_review_changes_required",
                "The configured diagnosis-code population is not verifiable in the current version.",
            )
        if not current_review:
            raise ResearchPipelineRunError(
                "scientific_plan_review_policy_stale",
                "This plan was reviewed under an older scientific policy and must be regenerated before approval.",
            )
        if not _scientific_review_allows_covered_plan(current_review, entry.pending.requests):
            raise ResearchPipelineRunError(
                "scientific_plan_review_changes_required",
                "The current scientific review requires plan changes before approval.",
            )
        # A first-observed ICU coordinate is constructible and is not a grant.
        # Before this population can run, the selected actual input capsule
        # must lead back to the signed, consumed preparation of that source.
        if entry.budget_mode != "deferred_reviewed":
            from easyicu.webserver.first_observed_run_guard import verify_first_observed_execution_inputs
            try:
                verify_first_observed_execution_inputs(pending=entry.pending, study_context_id=study_context_id)
            except Exception as exc:
                raise ResearchPipelineRunError(
                    "research_pipeline_first_observed_input_binding_unavailable",
                    "The reviewed first-observed ICU population is not bound to a verified preparation and actual input; analysis cannot start.",
                ) from exc
    if resolved == "approved":
        source = entry.study.get("data_source")
        source = source if isinstance(source, Mapping) else {}
        if entry.budget_mode != "deferred_reviewed":
            if not entry.prepared_package_binding:
                raise ResearchPipelineRunError(
                    "research_pipeline_package_binding_missing",
                    "The paused run has no exact prepared-package authority.",
                )
            try:
                dataio.validate_research_pipeline_source(
                    str(source.get("path") or ""),
                    database=source.get("database"),
                    expected_binding=entry.prepared_package_binding,
                )
            except dataio.ExportCohortError as exc:
                raise ResearchPipelineRunError(
                    str(exc.detail.get("error") or "research_pipeline_package_binding_changed"),
                    "The prepared package changed after planning and cannot be approved.",
                ) from exc
        run_patient_grouping.require_patient_groups_for_approval(
            _pending_plan_authority(entry.pending),
            context_path=Path(entry.pending.run_dir) / "research_context.json",
        )
    stored_decisions: List[Dict[str, Any]] = []
    checkpoint_file = Path(entry.pending.run_dir) / "human_review_checkpoint.json"
    if checkpoint_file.is_file():
        from easyicu.research_agent.orchestration.human_review_checkpoint import (
            load_checkpoint,
        )

        checkpoint = load_checkpoint(checkpoint_file, require_pending=False)
        if checkpoint.state not in {
            "pending",
            "approved_pending_execution",
            "executing",
        }:
            raise ResearchPipelineRunError(
                "research_pipeline_review_checkpoint_not_resumable",
                f"The saved review is in non-resumable phase {checkpoint.state!r}.",
            )
        stored_decisions = [dict(item) for item in checkpoint.approved_decisions]
    if require_recorded_decision and not stored_decisions:
        raise ResearchPipelineRunError(
            "research_pipeline_recorded_approval_required",
            "Automatic continuation requires the original persisted approval.",
        )
    if stored_decisions:
        stored_kinds = {str(item.get("decision") or "") for item in stored_decisions}
        if stored_kinds != {resolved}:
            raise ResearchPipelineRunError(
                "research_pipeline_review_decision_already_recorded",
                "This review already has a different durable decision.",
            )
        decisions = stored_decisions
    elif confirm_recommended_default:
        decisions = [recommended_plan_review_decision(entry.pending.requests[0]).model_dump(mode="json")]
    else:
        decided_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        from easyicu.webserver.pi_copilot.population_acceptance import (
            accepted_ids_for_request, current_review_study, population_acceptance_proposal,
        )

        choice_study = current_study_context or current_review_study(entry.study)
        population_choice = population_acceptance_proposal(study=choice_study, pending=entry.pending) if resolved == "approved" and choice_study is not None else None
        decisions = [
            {
                **({"population_criterion_acceptances": list(accepted_ids_for_request(population_choice, request))}
                   if accepted_ids_for_request(population_choice, request) else {}),
                "review_id": request.review_id,
                "authority_sha256": request.authority_sha256,
                "decision": resolved,
                "reviewer": _clean_text(reviewer, 200) or "local_web_reviewer",
                "decided_at": decided_at,
                "note": _clean_text(note, 1_000),
            }
            for request in entry.pending.requests
        ]
    _progress(
        job,
        step="human_review",
        label=f"Applying {resolved} decision to the digest-bound Research Agent plan",
    )
    from easyicu.webserver.research_job_recovery import bind_review_recovery

    bind_review_recovery(job, entry, provider_environment)
    try:
        with track_failure_location(
            runner_kind=getattr(getattr(entry.pipeline, "_config", None), "runner_kind", None),
            progress_callback=lambda event: _pipeline_progress(job, event),
        ) as progress_callback:
            resume_result = resume_pending_review(
                _PENDING_REVIEWS, entry, decisions, run_id=key,
                progress_callback=progress_callback,
            )
    except PendingReviewResumeInProgress as exc:
        raise ResearchPipelineRunError(
            "research_pipeline_review_resume_in_progress",
            "This plan review is already being resumed by another job.",
        ) from exc
    except PendingReviewResumeFailure as failure:
        exc = failure.cause
        remains_resumable = failure.resumable
        typed_failure = _safe_pipeline_typed_failure(exc)
        runtime_unavailable = (
            typed_failure.get("owner") == _EXECUTION_RUNTIME_DIAGNOSTIC_OWNER
        )
        image_mismatch = (
            runtime_unavailable
            and typed_failure.get("reason_code") in _RUNNER_IMAGE_MISMATCH_REASONS
        )
        # A failure that leaves the review open keeps the paused run, so the
        # same plan can be approved again. One that ends the review is the
        # approved run's own failure, recorded on the run under this code.
        code = (
            "research_pipeline_runner_image_mismatch"
            if image_mismatch
            else "research_pipeline_execution_runtime_unavailable"
            if runtime_unavailable
            else "research_pipeline_review_resume_failed"
            if remains_resumable
            else "research_pipeline_approved_run_failed"
        )
        typed_failure = _receipt_typed_failure(exc, code)
        diagnostic = _write_review_resume_failure_diagnostic(
            wrapper_dir=entry.wrapper_dir,
            exc=exc,
            code=code,
            review_resumable=remains_resumable,
        )
        if not remains_resumable:
            from easyicu.webserver.provider_job_recovery import defer_provider_failure

            if not defer_provider_failure(job, exc):
                _finish_web_provider_hard_stop(
                    entry.provider_hard_stop,
                    error=_pipeline_failure_category(exc),
                )
                remove_review_recovery_record(key)
                _remove_local_recovery(entry.wrapper_dir)
            reason_code = typed_failure.get("reason_code")
            _record_unresumable_review_failure(
                wrapper_dir=entry.wrapper_dir,
                code=code,
                failure_type=_pipeline_failure_category(exc),
                diagnostic=diagnostic,
                detail_reason_code=(
                    reason_code if isinstance(reason_code, str) else None
                ),
                detail_cause_code=(
                    typed_failure.get("cause_code")
                    if isinstance(typed_failure.get("cause_code"), str)
                    else None
                ),
                detail_concepts=_typed_failure_concepts(typed_failure),
                detail_action_coordinates={key: value for key, value in safe_stop_coordinates(typed_failure).items() if not (key == "step_id" and value == "unknown")},
                analysis_started=typed_failure.get("phase") in {"execute", "write", "finalise"},
            )
        next_step = "resume again" if remains_resumable else "generate a fresh plan"
        raise ResearchPipelineRunError(
            code,
            (
                "The analysis runner image was built from different EasyICU "
                "source or dependencies than this checkout, so the approved "
                "plan did not run. Rebuild it from the current commit, restart "
                f"the service, and {next_step}."
                if image_mismatch
                else "The container runtime that executes analysis code was not "
                "available, so the approved plan did not run. Start it and "
                f"{next_step}."
                if runtime_unavailable
                else "The governed Research Agent run could not resume after "
                "plan review."
                if remains_resumable
                else "The approved Research Agent run stopped before it "
                "finished and cannot resume; it is recorded as failed."
            ),
            details={
                "failure_type": _pipeline_failure_category(exc),
                "review_resumable": remains_resumable,
                "diagnostic": diagnostic,
            },
        ) from exc
    compiled_source = _launch_compiled_source(entry.wrapper_dir)
    if resume_result.state == "rejected":
        remove_review_recovery_record(key)
        _remove_local_recovery(entry.wrapper_dir)
        _finish_web_provider_hard_stop(
            entry.provider_hard_stop,
            error="human_review_rejected",
        )
        return _write_projection(
            wrapper_dir=entry.wrapper_dir,
            study=entry.study,
            provider=entry.provider,
            acquisition=entry.acquisition,
            run_dir=Path(entry.pending.run_dir),
            blocked_reason="human_plan_review_rejected",
            compiled_configuration_source_run_id=compiled_source,
        )
    if resume_result.state == "pending":
        outcome = resume_result.outcome
        return _write_projection(
            wrapper_dir=entry.wrapper_dir,
            study=entry.study,
            provider=entry.provider,
            acquisition=entry.acquisition,
            run_dir=Path(outcome.run_dir),
            pending=outcome,
            compiled_configuration_source_run_id=compiled_source,
        )
    if resolved == "approved":
        from easyicu.webserver.study_family_pin import record_approved_plan_family

        # The approved plan's family is kept for the next launch of this question.
        record_approved_plan_family(
            entry.study, plan=_pending_plan_authority(entry.pending), run_id=key
        )
    outcome = resume_result.outcome
    projection = _write_terminal_projection(
        job=job,
        provider_task=entry.provider_hard_stop,
        wrapper_dir=entry.wrapper_dir,
        study=entry.study,
        provider=entry.provider,
        acquisition=entry.acquisition,
        run_dir=Path(outcome.manifest_path).parent,
        compiled_configuration_source_run_id=compiled_source,
    )
    remove_review_recovery_record(key)
    _cleanup_recovery_after_projection(
        wrapper_dir=entry.wrapper_dir,
        projection=projection,
    )
    return projection


def refresh_literature_evidence_projection(wrapper_dir: Path) -> Dict[str, Any]:
    """Backfill the path-free literature projection for one existing Web run.

    This is a development migration for runs produced before the projection was
    added.  The pipeline's fixed run id selects the only source directory; no
    model- or browser-supplied path participates.
    """

    root = Path(wrapper_dir).expanduser().resolve()
    context = _read_json(root / "run_context.json", {})
    run_id = _clean_text(context.get("run_id"), 160)
    plan = _read_json(root / "agent_plan.json", {})
    if not run_id:
        raise ResearchPipelineRunError(
            "research_pipeline_literature_run_id_missing",
            "The Web projection has no pipeline run id.",
        )
    pipeline_run = RunDirectory(root).pipeline_run(run_id).resolve()
    try:
        pipeline_run.relative_to((root / "pipeline").resolve())
    except ValueError as exc:
        raise ResearchPipelineRunError(
            "research_pipeline_literature_path_invalid",
            "The pipeline literature source is outside the bound run.",
        ) from exc
    payload = load_run_literature_projection(
        run_dir=pipeline_run,
        run_id=run_id,
        plan=plan if isinstance(plan, Mapping) else {},
    )
    if not run_artifact_disclosure.scan_browser_projection(
        {"literature_evidence.json": payload}
    )["passed"]:
        raise ResearchPipelineRunError(
            "research_pipeline_literature_projection_privacy_failed",
            "The literature projection failed the Web privacy boundary.",
        )
    target = root / "literature_evidence.json"
    _write_json(target, payload)
    ledger_path = root / "evidence_ledger.json"
    ledger = _read_json(ledger_path, {})
    if isinstance(ledger, dict):
        artifacts = [
            row
            for row in list(ledger.get("artifacts") or [])
            if isinstance(row, Mapping)
            and row.get("name") != "literature_evidence.json"
        ]
        artifacts.append(_artifact_record(target))
        ledger["artifacts"] = artifacts
        _write_json(ledger_path, ledger)
    return payload


__all__ = [
    "ResearchPipelineRunError",
    "execution_resume_checkpoint",
    "make_research_pipeline_run_runner",
    "pending_review",
    "refresh_literature_evidence_projection",
    "resume_research_pipeline",
    "validate_analysis_design_for_execution",
]
