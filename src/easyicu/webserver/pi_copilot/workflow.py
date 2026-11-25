"""Typed project-level research workflow projection for Pi Copilot.

This module owns only orchestration state.  Idea Mining, extraction, Research
Agent execution, evidence gates, and manuscript artefacts keep their existing
owners; the Copilot shell receives an immutable, path-free projection of those
owners' receipts.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from easyicu.research_agent.contracts.product_files import HOST_DELIVERY_CLARIFICATION, HOST_DELIVERY_KINDS
from easyicu.research_agent.planning.approval_stops import DELIVERY_APPROVAL_STOPS, PLAN_APPROVAL_STOPS
from easyicu.webserver import agent_pipeline_runs, agent_runs, jobs, sources
from easyicu.webserver import host_action_starting
from easyicu.webserver.host_action_contracts import (
    ExecutionRetryDecision,
    HostActionStarting,
    HostDecisionOffers,
    PlanReviewDecision,
    PlanTransitionDecision,
    review_authority_sha256,
)
from easyicu.webserver import study_contexts as study_context_owner
from easyicu.webserver.research_evidence_preview import project_review_evidence_refs
from easyicu.webserver.research_launch_scientific import (
    ExportCohortRefusal,
    bound_export_cohort_refusal,
)
from easyicu.webserver.study_scientific_configuration import (
    ScientificConfiguration,
    SetupFacts,
)
from easyicu.webserver.target_trial_card import (
    TARGET_TRIAL_HOLDS_PLAN,
    target_trial_card,
    target_trial_next_action,
)
from easyicu.webserver.target_trial_setup import (
    latest_target_trial_compile,
    target_trial_family_declared,
)
from easyicu.webserver.planning_coordinate_readings import project_coordinate_readings
from easyicu.webserver.study_family_scope import bound_study_family_gap
from easyicu.webserver.stop_next_actions import (
    STOP_POLICIES,
    StopNextAction,
    project_stop_next_actions,
    safe_stop_coordinates,
    stop_reason_codes,
)

from . import cohort_eligibility, extraction_handoff, plan_decisions, plan_review_progress
from .contracts import (
    EXECUTION_RETRY_REPLAYABLE_GATE_REASONS,
    PLAN_RESUME_OFFER_GATE_REASONS,
    plan_approval_allowed,
)
from .plan_projection import project_plan_conversation_preview
from .deliverables_default import deliverables_default_card
from .exposure_group_notes import project_exposure_groups
from .question_requirement_notes import (
    REQUIREMENT_REVIEW_DECISION_CODES,
    exposure_arrangement_offer,
    has_requirement_records,
    pending_plan_checks,
    phenotyping_open_scope,
    project_question_requirement_notes,
    reviewed_requirement_forward_decision,
)
from .population_preparation import (
    UNSOURCED_FIRST_STAY_DROPPED, current_population_preparation, study_for_next_plan,
)
from .population_acceptance import current_population_acceptance
from .population_spec_review import POPULATION_DECISION, population_missing_policy_question
from .survival_plan_decision import SurvivalLandmarkDecision, pending_survival_decision
from .source_adjustments import current_source_adjustments
from .projections import (
    StudySetupReceipt,
    ensure_safe_projection,
    gate_detail_projection,
    project_job,
    project_revision_timestamp,
    project_run_outcome,
    project_study_setup_receipt,
    stable_code,
)
from .run_authority import (
    list_bound_run_history,
    research_pipeline_project_root,
    workflow_authoritative_run,
)
from .workflow_attempts import (
    PreservedPlanFailure,
    preserved_plan_failure,
    research_job_has_execution_progress,
    research_job_has_report_repair_progress,
)

_LOG = logging.getLogger(__name__)

WorkflowStatus = Literal[
    "blocked",
    "ready",
    "running",
    "complete",
    "optional",
    "review_required",
]


class ResearchWorkflowStage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: Literal[
        "question",
        "idea",
        "setup",
        "extraction",
        "plan",
        "analysis",
        "interpretation",
        "manuscript",
    ]
    label: str
    status: WorkflowStatus
    owner: str
    reason_code: str
    required_for_completion: bool = True


class ResearchWorkflowSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["easyicu.pi-research-workflow/1"] = (
        "easyicu.pi-research-workflow/1"
    )
    current_stage: str
    next_action_code: str
    next_actions: List[StopNextAction] = Field(default_factory=list, max_length=17)
    missing_concepts: List[str] = Field(default_factory=list, max_length=16)
    missing_setup_fields: List[str] = Field(default_factory=list, max_length=20)
    planning_prerequisites_missing: List[str] = Field(
        default_factory=list, max_length=8
    )
    stages: List[ResearchWorkflowStage] = Field(min_length=8, max_length=8)
    completed_required_stages: int = Field(ge=0, le=7)
    required_stage_count: Literal[7] = 7
    scientific_authority: Literal["EasyICU"] = "EasyICU"
    pi_role: Literal["conversation_and_orchestration"] = (
        "conversation_and_orchestration"
    )
    study_setup_receipt: StudySetupReceipt
    bound_export_updated_at: Optional[str] = None
    # Read-only source facts for the *current* project and registration;
    # never an applied endpoint or a grant to prepare or execute data.
    source_boundary_review: Optional[Mapping[str, Any]] = None
    plan_review_summary: Optional[Mapping[str, Any]] = None
    plan_decision: Optional[SurvivalLandmarkDecision] = None
    plan_conversation_preview: Optional[Mapping[str, Any]] = None
    plan_execution_ready: bool = False
    #: Whether preparing a reviewed candidate's data can read the study's
    #: source (research_run_submission.execution_input_available); a raw
    #: source must be extracted first (B18).
    execution_input_available: bool = True
    #: The one tool that moves this state forward when the host knows it: a
    #: verified official Demo raw study on the raw-source plan card extracts
    #: its own data package next (B19). A hint for the conversation, never a
    #: grant: the tool still needs the researcher's own extraction turn.
    next_tool: Optional[Literal["easyicu_start_extraction"]] = None
    #: The latest run was itself the data preparation of a candidate, yet it
    #: ends asking for that preparation again: it ran on metadata only, so no
    #: cohort was materialized (null cohort/materialization hashes). It is
    #: never a success, and the card says so instead of returning unchanged.
    preparation_read_no_data: bool = False
    analysis_validation_retry_available: bool = False
    #: A writing stop allows another report from the same sealed analysis.
    report_rewrite_available: bool = False
    latest_attempt_failure: Optional[PreservedPlanFailure] = None
    #: Path-free retry assessment for a failed approved execution: whether a
    #: retry could change the outcome, and the counts and codes saying why.
    execution_retry: Optional[Mapping[str, Any]] = None
    #: The launch's refusal of the bound export as this study's rows: the
    #: error a new plan or run on it meets and the codes saying why.
    bound_export_cohort_refusal: Optional[Mapping[str, Any]] = None
    #: A causal study's latest target trial compile job: its id, status,
    #: reason, record digest and detail (``target_trial_setup``).
    target_trial_compile: Optional[Mapping[str, Any]] = None
    #: Why v1 does not offer the study's family on its bound database, codes
    #: only (``study_family_scope``); the plan step names it instead of a plan.
    study_family_gap: Optional[Mapping[str, Any]] = None
    metadata_only_candidate_with_unresolved_gap: bool = False
    #: The outcome the conversation proposed but did not save; planning waits
    #: until the researcher confirms this exact label or names another.
    unconfirmed_outcome: Optional[str] = None
    outcome_confirmation: Optional[plan_decisions.PrimaryOutcomeConfirmation] = None
    #: What the bound source offers instead of each patient's first ICU stay,
    #: when it cannot select it (raw_source_authority); None when it can.
    patient_first_stay_substitutes: Optional[List[str]] = None


class ProjectWorkflowProjection(BaseModel):
    """One adapter-neutral projection compiled from raw owner receipts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    workflow: ResearchWorkflowSnapshot
    active_job: Mapping[str, Any]
    latest_run: Mapping[str, Any]
    # Newest-first, path-free rows for every governed run bound to the study
    # (bounded), so the workspace can show the project's run record rather
    # than only the run that currently owns the workflow.
    runs: Sequence[Mapping[str, Any]] = ()
    # The decision each job-starting host button can answer now.  The browser
    # echoes the one it acts on; they are coordinates, not permissions
    # (``webserver.host_action_contracts``).  Kept beside the snapshot, which
    # the conversation's model also reads.
    host_decisions: HostDecisionOffers = Field(default_factory=HostDecisionOffers)
    # A host decision whose job this process is starting; the browser's
    # projection then names ``starting`` as the next action.
    starting: Optional[HostActionStarting] = None
    # The approval card of a causal study's target trial, as its owner
    # computes it (``target_trial_card``); for the browser only.
    target_trial_card: Optional[Mapping[str, Any]] = None
    # A pending preparation request is informational until the actual producer
    # and its complete read set can be proved. It is never an offered decision.
    raw_preparation: Optional[Mapping[str, Any]] = None
    raw_preparation_candidate_run_id: Optional[str] = None


RUN_HISTORY_LIMIT = 10
RUN_HISTORY_ARTIFACT_NAMES = 40


def project_run_history(
    rows: Sequence[Mapping[str, Any]],
    *,
    authoritative_run_id: str = "",
) -> list[Dict[str, Any]]:
    """Project run history rows to the facts the workspace may show.

    Status, type, timing, gate reason code, and artifact names cross; the
    run directory, gate check details, and every payload stay behind.
    """

    projected: list[Dict[str, Any]] = []
    for row in list(rows)[:RUN_HISTORY_LIMIT]:
        run_id = str(row.get("run_id") or "").strip()
        if not run_id:
            continue
        names = [
            str(item) for item in (row.get("artifact_names") or []) if str(item)
        ][:RUN_HISTORY_ARTIFACT_NAMES]
        pending = [
            stable_code(item)
            for item in (row.get("pending_review_reason_codes") or [])
            if stable_code(item)
        ][:16]
        entry: Dict[str, Any] = {
            "run_id": run_id,
            "run_type": str(row.get("run_type") or ""),
            "engine": str(row.get("engine") or ""),
            "run_status": str(row.get("run_status") or ""),
            "gate_status": str(row.get("gate_status") or ""),
            "gate_reason_code": stable_code(row.get("gate_reason")),
            "readiness_status": str(row.get("readiness_status") or ""),
            "artifact_count": int(row.get("artifact_count") or len(names)),
            "artifact_names": names,
            "plan_available": bool(row.get("plan_available")),
            "pending_review_reason_codes": pending,
            "updated_at": str(row.get("updated_at") or ""),
            "authoritative": run_id == authoritative_run_id,
        }
        entry.update(gate_detail_projection(row.get("gate_detail")))
        entry["next_actions"] = project_stop_next_actions(
            {"status": row.get("gate_status"), "reason": row.get("gate_reason"),
             "detail": row.get("gate_detail"), "next_actions": row.get("next_actions")},
            pending_reason_codes=pending,
        )
        projected.append(entry)
    return ensure_safe_projection(projected)


def active_export_matches_study(
    study: Optional[Mapping[str, Any]], active_export_path: Any
) -> bool:
    """Return whether the source owner's active export belongs to this study."""

    study_row: Mapping[str, Any] = study or {}
    source = study_row.get("data_source")
    source = source if isinstance(source, Mapping) else {}
    expected = str(source.get("path") or "").strip()
    active = str(active_export_path or "").strip()
    return bool(expected and active and expected == active)


def registered_export_matches_study(
    study: Optional[Mapping[str, Any]], registry: Optional[Mapping[str, Any]]
) -> bool:
    """Return whether the project's exact bound export is still registered."""

    return _registered_export_for_study(study, registry) is not None


def _registered_export_for_study(
    study: Optional[Mapping[str, Any]], registry: Optional[Mapping[str, Any]],
) -> Optional[Mapping[str, Any]]:
    study_row: Mapping[str, Any] = study or {}
    confirmations = study_row.get("confirmations")
    confirmations = confirmations if isinstance(confirmations, Mapping) else {}
    if confirmations.get("extraction_completed") is not True:
        return None
    source = study_row.get("data_source")
    source = source if isinstance(source, Mapping) else {}
    expected = str(source.get("path") or "").strip()
    if not expected:
        return None
    registry_row: Mapping[str, Any] = registry or {}
    return next((
        row for row in (registry_row.get("sources") or [])
        if isinstance(row, Mapping) and row.get("ok") and str(row.get("path") or "").strip() == expected
    ), None)


def _study_with_registered_source_identity(
    study: Mapping[str, Any], registry: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Attach the exact path-free registry id to the workflow projection.

    StudyContext owns the host-side path, while source-query tools require the
    registry id. Resolve that bridge once here so a model never has to guess an
    id from a display label such as ``MIIV``.
    """

    source = study.get("data_source")
    source = source if isinstance(source, Mapping) else {}
    expected_path = str(source.get("path") or "").strip()
    if not expected_path:
        return study
    registered = next(
        (
            row
            for row in (registry.get("sources") or [])
            if isinstance(row, Mapping)
            and bool(row.get("ok"))
            and str(row.get("path") or "").strip() == expected_path
            and str(row.get("id") or "").strip()
        ),
        None,
    )
    if registered is None:
        return study
    return {
        **dict(study),
        "data_source": {
            **dict(source),
            "source_id": str(registered.get("id") or "").strip(),
        },
    }


def _demo_source_reconfirmation(study: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The raw official-Demo choice to confirm again, or ``None`` when none is needed.

    ``{}`` (no offer) when the choice cannot be offered again; the card then
    names the other ways forward.
    """
    from .demo_planning_source import (
        raw_choice_needs_reconfirmation,
        resolve_demo_planning_reconfirmation,
    )

    if not study or study.get("active_job_id") or not raw_choice_needs_reconfirmation(study):
        return None
    offer = resolve_demo_planning_reconfirmation(study)
    return {"planning_source": dict(offer.offer)} if offer is not None else {}


def _source_boundary_review(study: Mapping[str, Any], registry: Mapping[str, Any],
                            study_id: str) -> Optional[Mapping[str, Any]]:
    """Current bound source's limitations; fail closed on ambiguity or drift."""
    from easyicu.databases import normalize_database_key
    from easyicu.databases.research_capabilities import research_capability_profile

    if not study_id or str(study.get("id") or "").strip() != study_id:
        return None
    revision = study.get("revision")
    if type(revision) is not int or revision < 0:
        return None
    source = study.get("data_source")
    if not isinstance(source, Mapping):
        return None
    selected_path = str(source.get("path") or "").strip()
    if not selected_path:
        return None
    try:
        database = normalize_database_key(str(source.get("database") or ""))
        profile = research_capability_profile(database)
    except KeyError:
        return None
    start, end = profile.care_unit_admission_proxy, profile.case_close_proxy
    if start is None or end is None:
        return None
    matches = [row for row in registry.get("sources", ()) if isinstance(row, Mapping)
               and row.get("ok") and str(row.get("path") or "").strip() == selected_path]
    if len(matches) != 1 or not str(matches[0].get("id") or "").strip():
        return None
    try:
        if normalize_database_key(str(matches[0].get("database") or "")) != database:
            return None
    except KeyError:
        return None
    return {
        "schema": "easyicu.source-boundary-discussion/1",
        "study_context_id": study_id,
        "study_revision": revision,
        "registration_id": str(matches[0]["id"])[:160],
        "database": database,
        "status": "discussion_only_not_approved_not_executable",
        "start_column": start.column,
        "end_column": end.column,
        "reference": "https://www.sicdb.com/Documentation/Table%3A_Cases",
    }


# These are Planner proposal fields, not pre-plan setup questions.  The
# researcher reviews the complete candidate plan; they should not have to
# invent an endpoint contract or a sensitivity implementation before seeing
# that plan.  Full execution still requires the reviewed proposal to be
# promoted into typed StudyContext authority.
_PLANNER_PROPOSAL_FINDING_CODES = frozenset(
    {
        "OUTCOME_DEFINITION_UNRESOLVED",
        "POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED",
        "REPEATED_STAY_METHOD_NOT_DECLARED",
        "ROBUSTNESS_AUTHORITY_NOT_PRESPECIFIED",
    }
)


#: Plan-stage actions that continue a sealed run on the package it bound.  The
#: launch exempts them from its bound-export cohort check; any other start is
#: a new plan or run on the bound export's rows.
_RESUMING_PLAN_ACTIONS = frozenset(
    {
        "planner_checkpoint_resume_available",
        "failed_pipeline_execution_retry_available",
    }
)


def _identified_data_source(study: Mapping[str, Any]) -> bool:
    """Whether the study is bound to a data source EasyICU has identified."""

    source = study.get("data_source")
    if not isinstance(source, Mapping):
        return False
    return bool(str(source.get("database") or "").strip())


def _patient_first_stay_substitutes(study: Mapping[str, Any]) -> Optional[List[str]]:
    from easyicu.webserver.raw_source_authority import patient_first_icu_stay_substitutes

    source = study.get("data_source")
    database = str(source.get("database") or "") if isinstance(source, Mapping) else ""
    substitutes = patient_first_icu_stay_substitutes(database)
    return list(substitutes) if substitutes else None


def _execution_input_available(study: Mapping[str, Any]) -> bool:
    from easyicu.webserver.research_run_submission import execution_input_available

    return execution_input_available(study)


def build_research_workflow_snapshot(
    *,
    study: Optional[Mapping[str, Any]],
    active_export_present: bool,
    active_job: Optional[Mapping[str, Any]],
    latest_run: Optional[Mapping[str, Any]],
    plan_review_authority: Optional[Mapping[str, Any]] = None,
    continuing_review_choices: bool = False,
    latest_attempt: Optional[Mapping[str, Any]] = None,
    report_revision_ready: bool = False,
    execution_retry: Optional[Mapping[str, Any]] = None,
    export_cohort_refusal: Optional[ExportCohortRefusal] = None,
    target_trial_compile: Optional[Mapping[str, Any]] = None,
    demo_source_reconfirmation: Optional[Mapping[str, Any]] = None,
) -> ResearchWorkflowSnapshot:
    """Compile owner receipts into one deterministic Copilot workflow state."""

    study_row: Mapping[str, Any] = study or {}
    job_row: Mapping[str, Any] = active_job or {}
    run_row: Mapping[str, Any] = latest_run or {}
    question_ready = bool(str(study_row.get("question") or "").strip())
    idea_handoff = study_row.get("idea_handoff")
    idea_handoff = idea_handoff if isinstance(idea_handoff, Mapping) else {}
    idea_accepted = bool(
        idea_handoff.get("status") == "accepted"
        and str(idea_handoff.get("run_id") or "").strip()
        and str(idea_handoff.get("idea_id") or "").strip()
        and len(str(idea_handoff.get("canonical_handoff_sha256") or "")) == 64
    )
    idea_recommendation = str(idea_handoff.get("go_no_go") or "").strip()
    idea_blocks_execution = bool(idea_accepted and idea_recommendation != "recommend")
    assessment = ScientificConfiguration.inspect(study_row).assess_setup(
        SetupFacts(
            active_export_present=bool(active_export_present),
            eligibility_stated=cohort_eligibility.eligibility_stated(study_row),
            dependence_finding=study_context_owner.analysis_dependence_finding(
                dict(study_row)
            ),
            window_finding=study_context_owner.materialization_window_finding(
                dict(study_row)
            ),
            source_modules_resolved=bool(
                not study_row.get("modules")
                and extraction_handoff.official_demo_raw_source(study_row)
            ),
        )
    )
    missing = list(assessment.missing_fields)
    planning_prerequisites_missing = list(assessment.planning_prerequisites_missing)
    setup_ready = not missing
    job_kind = str(job_row.get("kind") or "")
    job_status = str(job_row.get("status") or "")
    extraction_running = job_kind == "extract" and job_status == "running"
    pipeline_running = job_kind == "agent-run" and job_status == "running"
    report_repair_running = pipeline_running and research_job_has_report_repair_progress(job_row)
    analysis_running = (
        pipeline_running and not report_repair_running
        and research_job_has_execution_progress(job_row)
    )
    planning_running = pipeline_running and not analysis_running and not report_repair_running
    artifact_names = {
        str(item) for item in (run_row.get("artifact_names") or []) if item
    }
    run_type = str(run_row.get("run_type") or "")
    run_engine = str(run_row.get("engine") or "")
    plan_available = run_row.get("plan_available")
    has_plan = (
        bool(plan_available)
        if isinstance(plan_available, bool)
        else "agent_plan.json" in artifact_names
    )
    has_evidence = "evidence_ledger.json" in artifact_names
    has_outputs = bool(
        artifact_names
        & {
            "result_tables.json",
            "table1_summary.json",
            "missingness_audit.json",
            "roc_curve.json",
            "calibration_curve.json",
            "figure_gallery.json",
        }
    )
    manuscript_artifact_present = "manuscript_draft.json" in artifact_names
    full_run = run_type == "full"
    pipeline_run = run_engine == "easyicu.research_agent.pipeline"
    pipeline_receipt = "source_run_manifest.json" in artifact_names
    gate_status = str(run_row.get("gate_status") or "")
    gate_reason = str(run_row.get("gate_reason") or run_row.get("gate_reason_code") or "")
    run_blocked = gate_status == "blocked"
    raw_gate_checks = run_row.get("gate_checks")
    gate_checks = dict(raw_gate_checks) if isinstance(raw_gate_checks, Mapping) else {}
    # The projection always writes a bounded manuscript_draft.json, including
    # a diagnostic explanation when Writer fails closed.  Only the Research
    # Agent's manuscript_ready gate or a separately verified report revision
    # proves availability for review. Neither is a completed human review.
    manuscript_outcome_row = run_row.get("manuscript_outcome")
    manuscript_draft_open_items = bool(
        isinstance(manuscript_outcome_row, Mapping)
        and manuscript_outcome_row.get("status") == "draft_with_open_items"
    )
    has_manuscript = bool(
        manuscript_artifact_present and (
            gate_checks.get("manuscript_ready") is True
            or report_revision_ready
            or manuscript_draft_open_items
        )
    )
    executed_analysis_validated = bool(
        gate_checks.get("execution_complete") is True
        and gate_checks.get("analysis_validated") is True
    )
    analysis_outputs_available = bool(
        full_run
        and pipeline_run
        and pipeline_receipt
        and has_plan
        and has_evidence
        and has_outputs
        and gate_checks.get("execution_complete") is True
        and (
            gate_checks.get("analysis_validated") is True
            or (
                gate_checks.get("evidence_complete") is True
                and gate_checks.get("numeric_verified") is True
            )
        )
    )
    preflight_complete = bool(
        run_type == "preflight"
        and has_evidence
        and gate_status == "analysis_only"
        and str(run_row.get("readiness_status") or "") == "awaiting_human_signoff"
    )
    # A completed local preflight is an owner-issued receipt that the exact
    # bound registered export was resolved and reviewed.  Treat it as stronger
    # evidence than a legacy StudyContext extraction flag so prepared-export
    # reuse cannot fall backward to extraction after preflight succeeds.
    prepared_export_receipted = bool(active_export_present or preflight_complete)
    # Planning starts from the user's question plus a data source EasyICU has
    # identified -- a prepared export or a bound, identified local database.
    # The Planner proposes unresolved analysis choices, including population
    # eligibility, in its reviewable plan; Copilot must not create a shadow
    # plan or turn those proposals into a pre-plan questionnaire.
    planning_data_ready = bool(
        prepared_export_receipted or _identified_data_source(study_row)
    )
    eligibility_confirmation_required = bool(
        (
            "cohort_eligibility" in planning_prerequisites_missing
            # Initial planning may propose eligibility. Once a plan exists, a
            # StudyContext change invalidates that receipt and must be
            # reconfirmed before regenerating or executing the old plan.
            or (has_plan and "cohort_eligibility" in missing)
        )
        and question_ready
        and planning_data_ready
    )
    plan_generation_ready = bool(
        question_ready
        and planning_data_ready
        and not planning_prerequisites_missing
        and not has_plan
    )
    # The only thing between the study and a candidate plan is the outcome the
    # conversation proposed: the plan step asks for it rather than offering a
    # plan the launch refuses.
    outcome_confirmation_required = bool(
        question_ready
        and planning_data_ready
        and not has_plan
        and planning_prerequisites_missing == ["outcome_confirmation"]
    )
    outcome_confirmation = (
        plan_decisions.primary_outcome_confirmation(study_row) if outcome_confirmation_required else None
    )
    review_authority = (
        plan_review_authority if isinstance(plan_review_authority, Mapping) else {}
    )
    authority_requests = review_authority.get("requests")
    authority_reason_codes = {
        str(item.get("reason_code") or "").strip()
        for item in (authority_requests if isinstance(authority_requests, list) else [])
        if isinstance(item, Mapping) and str(item.get("reason_code") or "").strip()
    }
    pending_review_reason_codes = authority_reason_codes or {
        str(item).strip()
        for item in (run_row.get("pending_review_reason_codes") or [])
        if str(item).strip()
    }
    plan_review_codes = {
        "operator_plan_approval_required",
        "plan_scientific_changes_required",
        "scientific_plan_review_policy_stale",
        "plan_icd_source_unverified",
        "agent_plan_revision_nonconvergent",
        # The plan is reviewed, but its population or an analysis the question
        # asks for refuses its approval (``approval_stops.PLAN_APPROVAL_STOPS``).
        *PLAN_APPROVAL_STOPS,
    }
    active_plan_review_codes = sorted(pending_review_reason_codes & plan_review_codes)
    plan_review_declared = bool(
        has_plan
        and str(run_row.get("run_status") or "") == "human_review_pending"
        and active_plan_review_codes
    )
    raw_scientific_review = review_authority.get("scientific_plan_review")
    raw_scientific_review = (
        raw_scientific_review if isinstance(raw_scientific_review, Mapping) else {}
    )
    dimension_scores = raw_scientific_review.get("dimension_scores")
    dimension_scores = dimension_scores if isinstance(dimension_scores, Mapping) else {}
    review_findings = raw_scientific_review.get("findings")
    review_findings = review_findings if isinstance(review_findings, list) else []
    raw_facts = raw_scientific_review.get("facts")
    raw_facts = raw_facts if isinstance(raw_facts, Mapping) else {}
    raw_remediation_buckets = raw_facts.get("remediation_buckets")
    raw_remediation_buckets = (
        raw_remediation_buckets if isinstance(raw_remediation_buckets, Mapping) else {}
    )
    remediation_routes = (
        "agent_plan_revision", "runtime_capability", "study_authority_change",
        "external_evidence", "independent_review",
    )
    explicit_routes = {
        str(item.get("code") or "")[:120]: str(item.get("remediation_route"))
        for item in review_findings[:40]
        if isinstance(item, Mapping)
        and str(item.get("code") or "").strip()
        and str(item.get("remediation_route") or "") in remediation_routes
    }
    # Legacy proposal migration must not override a route already assigned by
    # the scientific owner, or make one finding belong to two repair lanes.
    legacy_proposal_codes = [
        str(item.get("code") or "")[:120]
        for item in review_findings[:40]
        if isinstance(item, Mapping)
        and str(item.get("code") or "") in _PLANNER_PROPOSAL_FINDING_CODES
        and str(item.get("code") or "")[:120] not in explicit_routes
    ]
    raw_revision_blockers = raw_facts.get("automatic_revision_blockers")
    raw_revision_blockers = raw_revision_blockers if isinstance(raw_revision_blockers, list) else []
    raw_study_authority_codes = raw_remediation_buckets.get(
        "study_authority_change"
    )
    resolved_study_authority_codes = {
        str(code).strip()
        for code in (
            raw_study_authority_codes
            if isinstance(raw_study_authority_codes, list)
            else []
        )
        if str(code).strip()
        and explicit_routes.get(str(code)[:120], "study_authority_change")
        == "study_authority_change"
        and plan_decisions.decision_is_resolved(study_row, str(code))
    }

    def projected_remediation_codes(route: str) -> List[str]:
        values = raw_remediation_buckets.get(route)
        rows = [
            str(code)[:120]
            for code in (values if isinstance(values, list) else [])[:40]
            if str(code).strip()
            and explicit_routes.get(str(code)[:120], route) == route
        ]
        rows = list(dict.fromkeys([
            *rows, *(code for code, owner in explicit_routes.items() if owner == route),
        ]))[:40]
        if route == "study_authority_change":
            return [
                code
                for code in rows
                if code not in legacy_proposal_codes
                and code not in resolved_study_authority_codes
            ]
        if route == "agent_plan_revision":
            return list(
                dict.fromkeys(
                    [*rows, *legacy_proposal_codes, *sorted(resolved_study_authority_codes)]
                )
            )[:40]
        return rows

    def projected_authorization_question(item: Mapping[str, Any]) -> Dict[str, Any]:
        code = str(item.get("code") or "")[:120]
        question_text = str(item.get("authorization_question") or "").strip()
        if not question_text and code in plan_decisions._AUTHORIZATION_DECISION_SPECS:
            question_text = (
                str(item.get("remediation") or "").strip()
                or str(item.get("message") or "").strip()
            )
        row: Dict[str, Any] = {
            "code": code,
            "question": question_text[:1_200],
        }
        evidence = str(item.get("message") or "").strip()
        if evidence:
            row["evidence"] = evidence[:1_600]
        evidence_refs = item.get("evidence_refs")
        if isinstance(evidence_refs, list):
            refs = [
                str(value)[:240] for value in evidence_refs[:12] if str(value).strip()
            ]
            if refs:
                row["evidence_refs"] = refs
        remediation = str(item.get("remediation") or "").strip()
        if remediation:
            row["remediation"] = remediation[:1_600]
        return row

    # What the question asks of the plan under review; only a run that wrote a
    # record of it carries the card's view (question_requirement_notes).
    question_notes = project_question_requirement_notes(
        review_authority.get("question_requirements"),
        recorded=review_authority.get("question_requirements_recorded") or (),
    )
    # The plan's exposure groupings; a run whose record cannot be read says so
    # (``None`` beside ``exposure_group_labels_recorded``), one that made none
    # adds nothing (exposure_group_notes).
    recorded_groups = review_authority.get("exposure_group_labels")
    exposure_groups = project_exposure_groups(
        recorded_groups
        if recorded_groups is not None
        or review_authority.get("exposure_group_labels_recorded") is True
        else ()
    )
    coordinate_readings = project_coordinate_readings(
        review_authority.get("planning_coordinate_readings", [])
    )
    population_preparation = current_population_preparation(study_row, review_authority)
    population_acceptance = current_population_acceptance(study_row, review_authority)
    source_adjustments = current_source_adjustments(review_authority)
    raw_host_bindings = review_authority.get("host_derived_covariate_bindings")
    host_derived_bindings = (
        plan_decisions.host_derived_covariate_bindings_for_card(raw_host_bindings)
        if isinstance(raw_host_bindings, (list, tuple))
        else []
    )
    plan_review_summary = (
        {
            "run_id": str(review_authority.get("run_id") or "")[:160],
            **({"exhausted_plan_review": review_authority["exhausted_plan_review"]}
               if review_authority.get("exhausted_plan_review") else {}),
            **(
                {"submission_profile_ref": review_authority.get("submission_profile_ref")}
                if review_authority.get("submission_profile_ref")
                else {}
            ),
            "status": str(raw_scientific_review.get("status") or "")[:40],
            "score": raw_scientific_review.get("score"),
            "top_journal_candidate": bool(
                raw_scientific_review.get("top_journal_candidate")
            ),
            "review_scope": str(
                raw_scientific_review.get("review_scope") or "pre_execution_plan"
            )[:80],
            "rendered_outputs_assessed": bool(
                raw_scientific_review.get("rendered_outputs_assessed")
            ),
            "dimension_scores": {
                str(key)[:80]: int(value)
                for key, value in list(dimension_scores.items())[:12]
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            },
            "finding_codes": [
                str(item.get("code") or "")[:120]
                for item in review_findings[:40]
                if isinstance(item, Mapping) and str(item.get("code") or "").strip()
            ],
            "automatic_revision_blockers": [
                str(code)[:120]
                for code in raw_revision_blockers[:40]
                if isinstance(code, str)
                and code not in resolved_study_authority_codes
            ],
            "authorization_questions": [
                projected_authorization_question(item)
                for item in review_findings[:40]
                if isinstance(item, Mapping)
                and item.get("requires_user_authorization") is True
                and str(item.get("code") or "") not in legacy_proposal_codes
                and str(item.get("code") or "")
                not in resolved_study_authority_codes
                and (
                    str(item.get("authorization_question") or "").strip()
                    or str(item.get("code") or "") in plan_decisions._AUTHORIZATION_DECISION_SPECS
                )
            ],
            "remediation_buckets": {
                route: projected_remediation_codes(route)
                for route in remediation_routes
            },
            **(
                {"question_requirements": question_notes}
                if question_notes is not None
                else {}
            ),
            # The plan's exposure groupings, named in the study's words.
            **(
                {"exposure_groups": exposure_groups}
                if exposure_groups is not None
                else {}
            ),
            **({"coordinate_readings": coordinate_readings} if coordinate_readings is not None else {}),
            **({"population_preparation": population_preparation} if population_preparation is not None else {}),
            **({"population_acceptance": population_acceptance} if population_acceptance is not None else {}),
            **({"deferred_input_scope": dict(review_authority["deferred_input_scope"])}
               if isinstance(review_authority.get("deferred_input_scope"), Mapping) else {}),
            **({"reviewed_population_spec": review_authority["reviewed_population_spec"]}
               if isinstance(review_authority.get("reviewed_population_spec"), Mapping) else {}),
            **({"host_stated_population": review_authority["host_stated_population"]}
               if isinstance(review_authority.get("host_stated_population"), list)
               and review_authority["host_stated_population"] else {}),
            # A first-stay restriction the system took off before planning (S1782).
            **({"population_first_stay_dropped": True}
               if isinstance(study_row.get("confirmations"), Mapping)
               and study_row["confirmations"].get(UNSOURCED_FIRST_STAY_DROPPED) is True else {}),
            # How the selected database changes the study (db capability review).
            **({"source_adjustments": source_adjustments} if source_adjustments is not None else {}),
            **({"host_derived_covariate_bindings": host_derived_bindings} if host_derived_bindings else {}),
        }
        if raw_scientific_review or isinstance(review_authority.get("deliverables"), Mapping)
        else None
    )
    current_scientific_digest = study_context_owner.scientific_configuration_sha256(
        study_row
    )
    latest_attempt_failure = preserved_plan_failure(
        latest_attempt=latest_attempt or {}, candidate=run_row,
        study_id=str(study_row.get("id") or ""),
        scientific_configuration_sha256=current_scientific_digest,
    )
    planned_scientific_digest = str(
        review_authority.get("scientific_configuration_sha256")
        or run_row.get("scientific_configuration_sha256")
        or ""
    ).strip()
    review_authority_available = bool(
        review_authority
        and str(review_authority.get("run_id") or "").strip()
        == str(run_row.get("run_id") or "").strip()
        and bool(review_authority.get("resumable_here"))
    )
    plan_configuration_matches = bool(
        (len(planned_scientific_digest) == 64
         and planned_scientific_digest == current_scientific_digest)
        # Append approval binds the source run and its earlier export, not a
        # newly registered export. Its runtime rechecks those sealed digests.
        or (review_authority_available and review_authority.get("is_append_run") is True)
    )
    plan_review_pending = bool(
        plan_review_declared
        and review_authority_available
        and plan_configuration_matches
        and not (planning_running or analysis_running)
    )
    if plan_review_pending and plan_review_summary is not None:
        deliverables = review_authority.get("deliverables")
        if isinstance(deliverables, Mapping):
            plan_review_summary["deliverables"] = {
                **deliverables,
                "article_required": review_authority.get("deliverables_require_article") is True,
            }
            fields = [kind for kind in HOST_DELIVERY_KINDS if kind in (deliverables.get("check") or ())]
            recommended = deliverables_default_card(study_row, run_row, review_authority)
            if recommended is not None:
                card, selection = recommended
                plan_review_summary["deliverables_recommendation"] = card
                plan_review_summary["deliverables"]["recommended_default"] = selection.recommended_default.model_dump(mode="json")
            elif HOST_DELIVERY_CLARIFICATION in active_plan_review_codes and fields:
                plan_review_summary["delivery_clarification"] = {
                    "type": "human_stop", "field": "plan_deliverables",
                    "pending_fields": fields, "allowed_values": ["yes", "no"],
                    "location": "plan_review_deliverables",
                }
    # Sibling choices may continue across host-receipted edits, but the
    # superseded candidate still cannot be approved or executed.
    choices_pending = bool(
        continuing_review_choices
        and plan_review_declared
        and "plan_scientific_changes_required" in active_plan_review_codes
        and "scientific_plan_review_policy_stale" not in active_plan_review_codes
        and not (planning_running or analysis_running)
    )
    plan_execution_ready = bool(
        plan_review_pending
        and not pipeline_running
        and not choices_pending
        and plan_approval_allowed(review_authority)
        and str(review_authority.get("budget_mode") or "full_reviewed")
        != "planner_canary"
    )
    delivery_reason = next((code for code in DELIVERY_APPROVAL_STOPS if code in active_plan_review_codes), None)
    live_plan_reason = (
        delivery_reason
        if delivery_reason
        else "plan_icd_source_unverified"
        if "plan_icd_source_unverified" in active_plan_review_codes
        else "agent_plan_revision_nonconvergent"
        if "agent_plan_revision_nonconvergent" in active_plan_review_codes
        else "scientific_plan_review_policy_stale"
        if "scientific_plan_review_policy_stale" in active_plan_review_codes
        else "plan_scientific_changes_required"
        if "plan_scientific_changes_required" in active_plan_review_codes
        # An extraction of the study's own population (BX) can lift the stop;
        # unapplied inclusions need explicit acceptance before full-plan review;
        # analyses the plan does not answer still require a new plan.
        else next(
            (code for code in PLAN_APPROVAL_STOPS if code in active_plan_review_codes),
            None,
        )
        or (
            "operator_plan_approval_required"
            if plan_execution_ready
            else "plan_execution_upgrade_required"
        )
    )
    plan_review_reason_code = (
        "plan_scientific_changes_required"
        if choices_pending and not delivery_reason
        else live_plan_reason
        if plan_review_pending
        else "plan_configuration_superseded"
        if plan_review_declared
        and planned_scientific_digest
        and not plan_configuration_matches
        else "plan_review_not_resumable"
        if plan_review_declared
        else ""
    )
    if (
        plan_review_reason_code == "plan_execution_upgrade_required"
        and latest_attempt_failure is not None
        and latest_attempt_failure.checkpoint_resume_available
    ):
        plan_review_reason_code = "planner_checkpoint_resume_available"
    if (
        plan_review_reason_code == "plan_execution_upgrade_required"
        and latest_attempt_failure is not None
        and latest_attempt_failure.reason == "plan_bindings_invalid"
    ):
        # This attempt exhausted planning repair after data preparation. Its
        # retained metadata candidate is historical; offer the existing fresh
        # planning action instead of sending the researcher to extraction.
        plan_review_reason_code = "failed_pipeline_requires_fresh_plan"
    # A live, digest-matching review is an approval gate. A stale or
    # non-resumable plan remains historical evidence, but the next governed
    # action is a fresh planning run rather than approval or in-place editing.
    plan_attention_required = bool(plan_review_pending or choices_pending)
    plan_regeneration_required = bool(
        plan_review_declared and not plan_attention_required
        and not (planning_running or analysis_running)
    )
    analysis_complete = bool(
        full_run
        and pipeline_run
        and pipeline_receipt
        and has_plan
        and has_evidence
        and has_outputs
        and (gate_status == "analysis_only" or executed_analysis_validated)
    )
    # A question or setup changed after an analysis leaves that run as
    # history: it answered the earlier configuration, so the next governed
    # action is a fresh plan, as for a superseded plan review.
    analysis_superseded = bool(
        (analysis_complete or analysis_outputs_available)
        and len(planned_scientific_digest) == 64
        and planned_scientific_digest != current_scientific_digest
        and not pipeline_running
    )
    if analysis_superseded:
        analysis_complete = analysis_outputs_available = False
        plan_regeneration_required = True
    # A completed, validated full run is a stronger downstream receipt than
    # legacy blank setup slots. The approved Agent plan owns the exact study
    # design used for execution, so an older StudyContext must not pull the
    # visible workflow backward from result interpretation to setup.
    setup_receipted = bool(
        setup_ready or analysis_complete or analysis_outputs_available
    )
    input_state = (
        review_authority.get("research_input_state")
        if review_authority.get("run_id") == run_row.get("run_id")
        and "research_input_state" in review_authority
        else run_row.get("research_input_state")
    )
    bound_input_prepared = bool(
        input_state == "prepared" and pipeline_run and pipeline_receipt and has_plan
        and len(planned_scientific_digest) == 64
        and planned_scientific_digest == current_scientific_digest
    )
    # A registered export is a planning source, not a receipt for this
    # question's materialized input. Keep successful downstream/preflight
    # receipts stronger than legacy setup flags without completing zero-row
    # metadata-only candidates.
    extraction_receipted = bool(
        bound_input_prepared or preflight_complete
        or analysis_complete or analysis_outputs_available
    )
    pipeline_attempt_blocked = bool(
        full_run
        and pipeline_run
        and pipeline_receipt
        and run_blocked
        and not analysis_complete
        and not analysis_outputs_available
    )
    # A terminal fail-closed run is historical evidence, not a completed
    # analysis stage.  The ordinary Copilot journey must return to a fresh Plan
    # confirmation instead of advancing to interpretation (where the user can
    # only be told that the old run failed).  The failed run stays immutable;
    # a newly authorized provider turn receives a new run id and Plan review.
    failed_pipeline_regeneration_required = bool(
        pipeline_attempt_blocked and not pipeline_running and not plan_review_declared
    )
    failed_stop_superseded = bool(
        failed_pipeline_regeneration_required
        and len(planned_scientific_digest) == 64
        and planned_scientific_digest != current_scientific_digest
    )
    failed_execution_retry_available = bool(
        failed_pipeline_regeneration_required
        and has_plan
        and has_evidence
        and gate_reason in EXECUTION_RETRY_REPLAYABLE_GATE_REASONS
        and len(planned_scientific_digest) == 64
        and planned_scientific_digest == current_scientific_digest
    )
    analysis_validation_retry_available = bool(
        analysis_outputs_available
        and run_blocked
        and gate_reason in EXECUTION_RETRY_REPLAYABLE_GATE_REASONS
        and len(planned_scientific_digest) == 64
        and planned_scientific_digest == current_scientific_digest
    )
    report_rewrite_available = bool(
        analysis_outputs_available
        and job_status != "running"
        and (not has_manuscript or (manuscript_draft_open_items and not report_revision_ready))
        and agent_pipeline_runs.completed_run_needs_report_rewrite(run_row)
        and len(planned_scientific_digest) == 64
        and planned_scientific_digest == current_scientific_digest
    )
    # Offering "resume this plan" is narrower than seeding a fresh planning run
    # from a preserved prefix (PLANNER_CHECKPOINT_GATE_REASONS): only a
    # budget-exhausted plan is itself still intact.
    planner_checkpoint_resume_available = bool(
        failed_pipeline_regeneration_required
        and str(run_row.get("gate_reason") or "") in PLAN_RESUME_OFFER_GATE_REASONS
        and bool(run_row.get("development_planner_checkpoint_available"))
        and len(planned_scientific_digest) == 64
        and planned_scientific_digest == current_scientific_digest
    )
    plan_regeneration_required = bool(
        plan_regeneration_required or failed_pipeline_regeneration_required
    )
    # The run stopped because its source cannot provide the study's own
    # exposure or outcome (``agent_pipeline_runs.STUDY_COORDINATE_UNAVAILABLE``).
    # A fresh plan on the same configuration repeats that stop, so none is
    # offered while the availability owner still says so; a changed source or
    # question, or a build that now provides it, offers one again.
    gate_detail = run_row.get("gate_detail")
    gate_detail = gate_detail if isinstance(gate_detail, Mapping) else {}
    gate_codes = stop_reason_codes(gate_reason, gate_detail)
    source_coordinate_stop = (
        next(
            (code for code in gate_codes if code in {"study_coordinate_unavailable", "study_coordinate_unrecognized"}),
            "",
        )
        if failed_pipeline_regeneration_required and not failed_stop_superseded
        else ""
    )
    coordinate_stop, coordinate_detail = (
        _recheck_source_coordinates(gate_detail, study_row, reason=source_coordinate_stop)
        if source_coordinate_stop else ("", {})
    )
    # A retry resumes the failed step's sealed code with its restored repair
    # budget.  When that budget is spent and nothing it runs on changed, the
    # retry can only repeat the failure, so it is not offered.
    execution_retry_futile = bool(
        failed_execution_retry_available
        and isinstance(execution_retry, Mapping)
        and execution_retry.get("state") == "futile"
    )
    metadata_admission_reason = (
        str(run_row.get("gate_reason") or "")
        if failed_pipeline_regeneration_required and str(run_row.get("gate_reason") or "") in {
            "research_pipeline_metadata_provider_capacity_unavailable",
            "research_pipeline_metadata_shared_scope_unavailable",
        }
        else ""
    )
    metadata_capacity_blocked = bool(
        failed_pipeline_regeneration_required
        and metadata_admission_reason
    )
    plan_regeneration_reason_code = (
        metadata_admission_reason
        if metadata_capacity_blocked
        else "planner_checkpoint_resume_available"
        if planner_checkpoint_resume_available
        else "failed_pipeline_execution_retry_futile"
        if execution_retry_futile
        else "failed_pipeline_execution_retry_available"
        if failed_execution_retry_available
        else "failed_pipeline_requires_fresh_plan"
        if failed_pipeline_regeneration_required
        else "plan_configuration_superseded"
        if analysis_superseded
        else plan_review_reason_code
    )
    # A new plan or run analyzes the bound export's rows as the study's own,
    # and the launch refuses an export extracted for another cohort or under
    # an earlier rule (``bound_export_cohort_refusal``); only a resumed run
    # keeps the package its sealed plan bound.  A fresh plan the launch would
    # refuse is not offered: the study's cohort is extracted, or another
    # source chosen, first.
    # A raw official-Demo study whose signed choice a configuration write
    # cleared plans only after the researcher confirms that source again
    # (demo_planning_source.raw_choice_needs_reconfirmation); the launch
    # refuses it otherwise.
    export_cohort_reason_code = (
        "demo_planning_source_reconfirm_required"
        if demo_source_reconfirmation is not None
        else ""
        if export_cohort_refusal is None
        else "bound_export_cohort_invalid"
        if export_cohort_refusal.code == "research_pipeline_export_cohort_invalid"
        else "bound_export_cohort_mismatch"
    )
    # The plan step offers a regeneration ahead of a first plan (a failed
    # planning run may have left no plan behind).
    fresh_plan_offered = (
        plan_regeneration_reason_code not in _RESUMING_PLAN_ACTIONS
        if plan_regeneration_required
        else plan_generation_ready
    )
    export_cohort_blocks_plan = bool(export_cohort_reason_code and fresh_plan_offered)
    # The launch also refuses a study family v1 does not offer on the bound
    # database (``study_family_scope``): a fresh plan is not offered, and the
    # plan step names the gap.
    family_gap = (
        bound_study_family_gap(study_row)
        if fresh_plan_offered and not export_cohort_blocks_plan
        else None
    )
    from easyicu.webserver.study_family_scope import metadata_only_sic_definition_gap
    source_for_scope = study_row.get("data_source")
    metadata_candidate_gap = metadata_only_sic_definition_gap(
        str(source_for_scope.get("database") or "") if isinstance(source_for_scope, Mapping) else "", family_gap
    )
    legacy_full_scaffold = bool(full_run and not pipeline_run and has_plan)

    stages = [
        ResearchWorkflowStage(
            id="idea",
            required_for_completion=False,
            label="Idea mining",
            status=(
                "review_required"
                if idea_blocks_execution
                else "complete"
                if idea_accepted
                else "optional"
                if question_ready
                else "ready"
            ),
            owner="easyicu.webserver.ideas.mining",
            reason_code=(
                "idea_feasibility_refresh_required"
                if idea_blocks_execution
                else "idea_handoff_accepted"
                if idea_accepted
                else "idea_mining_available"
            ),
        ),
        ResearchWorkflowStage(
            id="question",
            label="Scientific question",
            status="complete" if question_ready else "ready",
            owner="easyicu.webserver.study_contexts",
            reason_code=("question_bound" if question_ready else "question_required"),
        ),
        ResearchWorkflowStage(
            id="setup",
            label="Study setup",
            status="complete"
            if setup_receipted
            else ("ready" if question_ready else "blocked"),
            owner="easyicu.webserver.study_contexts",
            reason_code=(
                "approved_plan_setup_receipt"
                if (analysis_complete or analysis_outputs_available) and not setup_ready
                else "study_setup_complete"
                if setup_ready
                else "cohort_eligibility_confirmation_required"
                if eligibility_confirmation_required
                else "study_setup_incomplete"
            ),
        ),
        ResearchWorkflowStage(
            id="plan",
            label="Analysis plan",
            status=(
                "blocked"
                if idea_blocks_execution
                else "review_required"
                if plan_attention_required
                else "running"
                if planning_running
                else "blocked"
                if export_cohort_blocks_plan or (family_gap is not None and not metadata_candidate_gap) or coordinate_stop or metadata_capacity_blocked
                else "ready"
                if plan_regeneration_required
                else "complete"
                if has_plan
                else "ready"
                if plan_generation_ready
                else "blocked"
            ),
            owner="easyicu.research_agent.planning",
            reason_code=(
                "idea_feasibility_refresh_required"
                if idea_blocks_execution
                else plan_review_reason_code
                if plan_attention_required
                else "research_planning_running"
                if planning_running
                else export_cohort_reason_code
                if export_cohort_blocks_plan
                else family_gap["code"]
                if family_gap is not None and not metadata_candidate_gap
                else coordinate_stop
                if coordinate_stop
                else plan_regeneration_reason_code
                if plan_regeneration_required
                else "agent_plan_ready"
                if has_plan
                else "provider_ready_to_generate_plan"
                if plan_generation_ready
                else outcome_confirmation.code
                if outcome_confirmation is not None
                else "cohort_eligibility_confirmation_required"
                if eligibility_confirmation_required
                else "active_export_or_setup_required"
            ),
        ),
        ResearchWorkflowStage(
            id="extraction",
            label="Research data preparation",
            status=(
                "complete"
                if extraction_receipted
                else "running"
                if extraction_running
                else "ready"
                if setup_ready
                else "blocked"
            ),
            owner="easyicu.webserver.routes.jobs",
            reason_code=(
                "approved_analysis_input_receipt"
                if analysis_complete or analysis_outputs_available
                else "bound_research_input_prepared"
                if bound_input_prepared
                else "active_export_ready"
                if preflight_complete
                else "extraction_running"
                if extraction_running
                else "metadata_only_input_not_prepared"
                if input_state == "metadata_only"
                else "research_input_preparation_required"
                if active_export_present
                else "extraction_ready"
                if setup_ready
                else "study_setup_incomplete"
            ),
        ),
        ResearchWorkflowStage(
            id="analysis",
            label="Analysis and validation",
            status=(
                "blocked"
                if idea_blocks_execution
                else "blocked"
                if planning_running
                else "blocked"
                if plan_attention_required or plan_regeneration_required
                else "running"
                if analysis_running
                else "complete"
                if analysis_complete
                else "review_required"
                if analysis_outputs_available
                else "review_required"
                if pipeline_attempt_blocked
                else "ready"
                if prepared_export_receipted and setup_ready
                else "blocked"
            ),
            owner="easyicu.research_agent.pipeline",
            reason_code=(
                "idea_feasibility_refresh_required"
                if idea_blocks_execution
                else "research_planning_running"
                if planning_running
                else (
                    plan_review_reason_code
                    if plan_attention_required
                    else plan_regeneration_reason_code
                )
                if plan_attention_required or plan_regeneration_required
                else "analysis_running"
                if analysis_running
                else "validated_analysis_ready"
                if analysis_complete
                else "analysis_outputs_require_validation"
                if analysis_outputs_available
                else "analysis_gate_blocked"
                if pipeline_attempt_blocked
                else "research_pipeline_required"
                if legacy_full_scaffold
                else "analysis_ready"
                if prepared_export_receipted and setup_ready
                else "active_export_or_setup_required"
            ),
        ),
        ResearchWorkflowStage(
            id="interpretation",
            label="Result interpretation",
            status=(
                "review_required"
                if analysis_complete or analysis_outputs_available
                else "blocked"
            ),
            owner="easyicu.research_agent.reporting",
            reason_code=(
                "evidence_bound_interpretation_ready"
                if analysis_complete or analysis_outputs_available
                else "validated_analysis_required"
            ),
        ),
        ResearchWorkflowStage(
            id="manuscript",
            label="Manuscript",
            status=(
                "running" if report_repair_running
                else "review_required" if analysis_complete and has_manuscript else "blocked"
            ),
            owner="easyicu.research_agent.reporting",
            reason_code=(
                "report_repair_running"
                if report_repair_running
                else "report_revision_ready_for_review"
                if analysis_complete and has_manuscript and report_revision_ready
                else "manuscript_draft_with_open_items"
                if analysis_complete and has_manuscript and manuscript_draft_open_items
                else "manuscript_draft_ready_for_review"
                if analysis_complete and has_manuscript
                else (run_row.get("manuscript_outcome") or {}).get("reason_code")
                if analysis_complete and (run_row.get("manuscript_outcome") or {}).get("status") == "not_passed"
                else "full_agent_manuscript_required"
            ),
        ),
    ]

    required = [row for row in stages if row.required_for_completion]
    # ``review_required`` is an outstanding human action, never a completed
    # stage.  Counting it as done made analysis-only runs appear as 7/7 even
    # though their interpretation and manuscript were still awaiting review.
    completed = sum(1 for row in required if row.status == "complete")
    if pipeline_running:
        next_stage = next(
            row for row in required if row.id == (
                "manuscript" if report_repair_running
                else "analysis" if analysis_running else "plan"
            )
        )
    elif (
        eligibility_confirmation_required
        and not plan_attention_required
        and not plan_regeneration_required
        and not analysis_complete
        and not analysis_outputs_available
    ):
        # A StudyContext change invalidates its cohort receipt by design, but a
        # candidate-plan regeneration is still plan-only authority.  Keep that
        # transition ahead of a standalone eligibility card so Agent-owned
        # configuration can be incorporated into one coherent plan review.
        # Only a study with no live or superseded candidate at all is routed to
        # the legacy standalone eligibility decision.
        next_stage = next(row for row in required if row.id == "setup")
    elif (
        plan_attention_required
        or plan_regeneration_required
        or ((plan_generation_ready or outcome_confirmation_required) and not idea_blocks_execution)
    ):
        next_stage = next(row for row in required if row.id == "plan")
    elif not question_ready and not idea_accepted:
        # A blank project starts in divergent Idea Mining. The researcher may
        # still state a complete scientific question directly, but the progress
        # rail must not imply that question construction precedes exploration.
        next_stage = next(row for row in stages if row.id == "idea")
    else:
        next_stage = next(
            (row for row in required if row.status != "complete"),
            stages[-1],
        )
    next_action = next_stage.reason_code
    if all(row.status == "complete" for row in required):
        next_action = "human_review_and_reporting"
    trial_action = (
        target_trial_next_action(study_row, target_trial_compile)
        if next_stage.id == "plan" and next_stage.status == "ready"
        else None
    )
    if trial_action is not None:
        # A causal study states and approves its target trial before it
        # plans, and then plans on its data: the plan step says so as well.
        next_action = trial_action
        next_stage = next_stage.model_copy(update={"reason_code": trial_action})
        stages = [next_stage if row.id == "plan" else row for row in stages]
    stop_gate = {
        "status": gate_status, "reason": gate_reason,
        "detail": gate_detail, "next_actions": run_row.get("next_actions"),
    }
    if failed_stop_superseded or (source_coordinate_stop and not coordinate_stop):
        stop_gate = {}
        if next_action.startswith("failed_pipeline_"):
            stop_gate = {"status": "blocked", "reason": next_action}
    if next_action in STOP_POLICIES and next_action != "operator_plan_approval_required":
        review_stop = gate_reason == "human_plan_review_required" and next_action in active_plan_review_codes
        if next_action not in gate_codes and not review_stop:
            stop_gate = {}
        stop_gate.update(status="blocked", reason=next_action)
    if family_gap is not None and not metadata_candidate_gap:
        stop_gate["detail"] = family_gap
    if coordinate_stop and next_action == coordinate_stop:
        stop_gate = {"status": "blocked", "reason": coordinate_stop, "detail": coordinate_detail}
    planning_source = None
    if next_action == "bound_export_cohort_mismatch":
        from .demo_planning_source import resolve_demo_planning_source

        planning_source = resolve_demo_planning_source(study_row)
    execution_input_available = (
        plan_review_reason_code != "plan_execution_upgrade_required"
        or _execution_input_available(study_row)
    )
    return ResearchWorkflowSnapshot(
        current_stage=next_stage.id,
        next_action_code=next_action,
        next_actions=project_stop_next_actions(
            stop_gate,
            execution_retry_available=next_action == "failed_pipeline_execution_retry_available",
            report_rewrite_available=report_rewrite_available,
            pending_reason_codes=run_row.get("pending_review_reason_codes") or (),
            database=(study_row.get("data_source") or {}).get("database")
            if isinstance(study_row.get("data_source"), Mapping) else None,
        ) if job_status != "running" else [],
        missing_concepts=(
            safe_stop_coordinates(coordinate_detail).get("missing_concepts", [])
            if next_action == coordinate_stop else []
        ),
        planning_prerequisites_missing=planning_prerequisites_missing,
        missing_setup_fields=missing,
        unconfirmed_outcome=(
            str(study_row.get("unconfirmed_outcome") or "").strip()[:160] or None
        ),
        outcome_confirmation=(
            outcome_confirmation if outcome_confirmation and next_action == outcome_confirmation.code else None
        ),
        patient_first_stay_substitutes=_patient_first_stay_substitutes(study_row),
        stages=stages,
        completed_required_stages=completed,
        study_setup_receipt=project_study_setup_receipt(study_row),
        plan_review_summary=plan_review_summary,
        plan_execution_ready=plan_execution_ready,
        execution_input_available=execution_input_available,
        next_tool=(
            "easyicu_start_extraction"
            if not execution_input_available
            and extraction_handoff.official_demo_raw_source(study_row)
            else None
        ),
        preparation_read_no_data=bool(
            plan_review_reason_code == "plan_execution_upgrade_required"
            and str(run_row.get("plan_revision_source_run_id") or "").strip()
        ),
        analysis_validation_retry_available=(analysis_validation_retry_available),
        report_rewrite_available=report_rewrite_available,
        latest_attempt_failure=latest_attempt_failure,
        execution_retry=(
            dict(execution_retry)
            if failed_execution_retry_available and isinstance(execution_retry, Mapping)
            else None
        ),
        bound_export_cohort_refusal=(
            {
                "code": "demo_planning_source_reconfirm_required", "reason_codes": [],
                **({"planning_source": dict(demo_source_reconfirmation["planning_source"])}
                   if demo_source_reconfirmation.get("planning_source") else {}),
            }
            if demo_source_reconfirmation is not None
            else {
                "code": export_cohort_refusal.code,
                "reason_codes": list(export_cohort_refusal.reason_codes),
                **({"planning_source": dict(planning_source.offer)} if planning_source else {}),
            }
            if export_cohort_refusal is not None
            else None
        ),
        target_trial_compile=(
            dict(target_trial_compile) if target_trial_compile is not None else None
        ),
        study_family_gap=family_gap,
        metadata_only_candidate_with_unresolved_gap=metadata_candidate_gap,
    )


def _recheck_source_coordinates(
    detail: Mapping[str, Any], study_row: Mapping[str, Any], *, reason: str,
) -> tuple[str, Mapping[str, Any]]:
    """Reclassify recorded coordinates using the current source's owner."""

    from easyicu.research_agent.concept_availability import explain_concept_availability

    source = study_row.get("data_source")
    database = str(source.get("database") or "").strip() if isinstance(source, Mapping) else ""
    missing = detail.get("missing_concepts")
    if not isinstance(missing, (tuple, list)) or not missing:
        missing = (detail.get("concept"),)
    concepts = [value for value in missing if isinstance(value, str) and value.strip()]
    unchecked_detail = {**detail, "missing_concepts": concepts}
    unavailable = "study_coordinate_unavailable"
    if not database or not concepts:
        return reason, unchecked_detail
    try:
        found = [(value, explain_concept_availability(concept=value, database=database)) for value in concepts]
    except (KeyError, ValueError):
        return reason, unchecked_detail
    absent = [value for value, item in found if not item.available and item.reason != "concept_not_found"]
    if absent:
        return unavailable, {"missing_concepts": absent}
    unrecognized = [value for value, item in found if not item.available]
    if unrecognized:
        return "study_coordinate_unrecognized", {"missing_concepts": unrecognized}
    return "", {}


#: Runtime findings an approvable candidate may still carry that the Host
#: compiler closes from the plan itself once the bound source groups stays.
_SOURCE_RESOLVABLE_UPGRADE_FINDINGS = frozenset(
    {"REPEATED_STAY_IDENTITY_UNAVAILABLE"}
)


@functools.lru_cache(maxsize=32)
def _source_groups_stays_at(export_path: str, database: str, _stamp: int) -> bool:
    from easyicu.webserver import source_identity_authority

    try:
        grouping = source_identity_authority.resolve_study_patient_grouping(
            export_path=export_path,
            database=database,
        )
    except source_identity_authority.PatientGroupingAuthorityError:
        return False
    return grouping is not None


def _study_source_groups_stays(study: Mapping[str, Any]) -> bool:
    """Whether the bound source resolves a verified patient grouping.

    Resolution may read and digest the source's identity table, so a polled
    workflow asks once per export state; the compiler resolves it again
    before it writes anything.
    """

    from easyicu.webserver.research_launch_scientific import source_authority_export_path

    source = study.get("data_source")
    source = source if isinstance(source, Mapping) else {}
    # A raw Demo study's signed choice answers from the registered export
    # (B9, S1506); otherwise this is the bound path.
    export_path = source_authority_export_path(study)
    database = str(source.get("database") or "").strip()
    if not export_path or not database:
        return False
    try:
        stamp = Path(export_path).expanduser().stat().st_mtime_ns
    except OSError:
        return False
    return _source_groups_stays_at(export_path, database, stamp)


def _repeated_stays_decided(study: Mapping[str, Any]) -> bool:
    design = study.get("analysis_design")
    design = design if isinstance(design, Mapping) else {}
    cohort = study.get("cohort")
    cohort = cohort if isinstance(cohort, Mapping) else {}
    return (
        study_context_owner.analysis_design_reads_patient_grouping(design)
        or cohort.get("exclude_readmissions") is True
    )


def _enrich_plan_review(
    snapshot: ResearchWorkflowSnapshot,
    *,
    study: Mapping[str, Any],
    review: Mapping[str, Any],
    exposure_groups: Any = None,
    run: Mapping[str, Any] | None = None,
) -> ResearchWorkflowSnapshot:
    """Attach conversational Plan review fields after workflow compilation.

    ``exposure_groups`` are the reviewed run's grouping rows, from which the
    host compiler reads the measured column a grouped exposure is formed from.
    """

    payloads = review.get("artifact_payloads")
    payloads = payloads if isinstance(payloads, Mapping) else {}
    from .baseline_plan_decision import baseline_choice_confirmed, pending_baseline_question

    if snapshot.next_action_code in {"failed_pipeline_requires_fresh_plan", "plan_scientific_changes_required"}:
        baseline_question = pending_baseline_question(study, payloads)
        if baseline_question is not None:
            return snapshot.model_copy(update={
                "next_action_code": "plan_scientific_changes_required",
                "next_actions": [],
                "plan_execution_ready": False,
                "stages": [
                    stage.model_copy(update={
                        "status": "review_required", "reason_code": "plan_scientific_changes_required",
                    }) if stage.id == "plan" else stage
                    for stage in snapshot.stages
                ],
                "plan_review_summary": {"authorization_questions": [baseline_question]},
            })
        if baseline_choice_confirmed(study, payloads):
            return snapshot.model_copy(update={
                "next_action_code": "plan_configuration_superseded", "plan_execution_ready": False,
                "next_actions": [], "plan_review_summary": None,
            })
    decision = pending_survival_decision(
        study, payloads, wrapper_dir=Path(review["project_dir"]) if review.get("project_dir") else None,
    )
    gap_decision = (
        plan_decisions.pending_capability_gap_decision(study, payloads)
        if decision is None
        else None
    )
    covariate_question = (
        plan_decisions.pending_covariate_operationalization_card(study, payloads)
        if decision is None and gap_decision is None
        else None
    )
    pending_card = decision or gap_decision
    if pending_card is not None and (
        snapshot.next_action_code == "failed_pipeline_requires_fresh_plan"
        or (gap_decision is not None and snapshot.next_action_code == "plan_scientific_changes_required")
    ):
        requirements = (
            [plan_decisions.capability_gap_requirement_item(gap_decision)]
            if gap_decision is not None else []
        )
        requirement_copy = {"requirements": requirements} if requirements else {}
        return snapshot.model_copy(update={
            "next_action_code": "plan_scientific_changes_required",
            "next_actions": [],
            **({"plan_decision": decision} if decision is not None else {}),
            "plan_execution_ready": False,
            "stages": [
                stage.model_copy(update={
                    "status": "review_required", "reason_code": "plan_scientific_changes_required",
                }) if stage.id == "plan" else stage
                for stage in snapshot.stages
            ],
            "plan_review_summary": {
                **requirement_copy,
                "authorization_questions": [{
                    "code": pending_card.decision_code, "requires_user_authorization": True,
                    "decision_context": pending_card.model_dump(mode="json"),
                    **requirement_copy,
                }],
            },
        })
    if covariate_question is not None and (
        snapshot.next_action_code == "failed_pipeline_requires_fresh_plan"
        or (
            snapshot.next_action_code == "plan_scientific_changes_required"
            and snapshot.plan_review_summary is None
        )
    ):
        return snapshot.model_copy(update={
            "next_action_code": "plan_scientific_changes_required",
            "next_actions": [],
            "plan_execution_ready": False,
            "stages": [
                stage.model_copy(update={
                    "status": "review_required", "reason_code": "plan_scientific_changes_required",
                }) if stage.id == "plan" else stage
                for stage in snapshot.stages
            ],
            "plan_review_summary": {"authorization_questions": [covariate_question]},
        })
    agent_plan = payloads.get("agent_plan.json")
    review_summary = snapshot.plan_review_summary
    if isinstance(review_summary, Mapping):
        requirement_offer = reviewed_requirement_forward_decision(study, payloads)
        summary = dict(review_summary)
        notes = summary.get("question_requirements")
        if isinstance(notes, Mapping):
            notes = {key: value for key, value in notes.items() if key != "forward_decision"}
            if notes.get("partial_answer") is True and snapshot.next_action_code in {
                "operator_plan_approval_required", "plan_execution_upgrade_required",
            }:
                context = plan_decisions.plan_decision_context({}, "QUESTION_REQUIREMENT_NOT_COVERED")
                notes["forward_decision"] = {
                    "code": "QUESTION_REQUIREMENT_NOT_COVERED",
                    "decision_context": {
                        **context, "options": [
                            option for option in context["options"] if option["kind"] == "prefill"
                        ],
                    },
                }
                if snapshot.next_action_code == "plan_execution_upgrade_required":
                    notes["preparation_required"] = True
            if requirement_offer is not None and snapshot.next_action_code in {
                "plan_scientific_changes_required",
                "agent_plan_revision_nonconvergent",
                "question_requirement_not_covered",
                "question_requirement_capability_gap",
                "agent_plan_configuration_required",
            }:
                notes["forward_decision"] = requirement_offer
                if requirement_offer.get("requirements"):
                    summary["requirements"] = requirement_offer["requirements"]
            if notes.get("judged_on_plan_under_review") is True and (scope := phenotyping_open_scope(payloads)):
                notes["items"] = [
                    {**item, "open_item": scope}
                    if item.get("kind") == "phenotyping" and item.get("disposition") == "not_covered"
                    else item for item in notes.get("items") or ()
                ]
            summary["question_requirements"] = notes
        if run is not None and snapshot.next_action_code in {
            "plan_execution_upgrade_required", "operator_plan_approval_required", "plan_scientific_changes_required",
            HOST_DELIVERY_CLARIFICATION,
        }:
            if checks := pending_plan_checks(study, run, payloads):
                summary["pending_plan_checks"] = checks
        if has_requirement_records(payloads):
            # The bound judgment owns these options when present.
            summary["authorization_questions"] = [
                item for item in (summary.get("authorization_questions") or ())
                if isinstance(item, Mapping) and item.get("code") not in REQUIREMENT_REVIEW_DECISION_CODES
            ]
        review_summary = summary
        snapshot = snapshot.model_copy(update={"plan_review_summary": summary})
    if (
        isinstance(review_summary, Mapping)
        and isinstance(agent_plan, Mapping)
        # Once StudyContext changes, the immutable review is historical
        # evidence.  Its old authorization questions must not replace the
        # host-owned ``plan_configuration_superseded`` action or ask the user
        # to answer a decision that no longer exists in current authority.
        and snapshot.next_action_code == "plan_scientific_changes_required"
    ):
        questions = plan_decisions.pending_authorization_questions(
            study,
            review_summary.get("authorization_questions"),
        )
        enriched_questions = []
        for question in questions:
            item = dict(question) if isinstance(question, Mapping) else {}
            decision_context = plan_decisions.plan_decision_context(
                agent_plan,
                str(item.get("code") or ""),
                study,
            )
            if decision_context:
                item["decision_context"] = decision_context
            if item.get("code") == "ADJUSTMENT_SET_NOT_USER_CONFIRMED":
                item["proposed_covariates"] = plan_decisions.proposed_adjustment_set(
                    agent_plan
                )
            enriched_questions.append(item)
        snapshot = snapshot.model_copy(
            update={
                **(
                    {"next_action_code": "plan_scientific_changes_required"}
                    if enriched_questions
                    else {}
                ),
                "plan_review_summary": {
                    **dict(review_summary),
                    "authorization_questions": enriched_questions,
                },
            }
        )
    summary_view = snapshot.plan_review_summary if isinstance(snapshot.plan_review_summary, Mapping) else {}
    finding_codes = summary_view.get("finding_codes")
    asked = summary_view.get("authorization_questions")
    # Only the host marks a researcher choice; a review artifact cannot.
    asked = [
        {key: value for key, value in item.items() if key != "researcher_choice"}
        for item in asked if isinstance(item, Mapping)
    ] if isinstance(asked, (list, tuple)) else []
    timing_question = (
        plan_decisions.landmark_unavailable_timing_question(
            study if isinstance(study, Mapping) else {}, agent_plan,
            [str(code) for code in finding_codes] if isinstance(finding_codes, (list, tuple)) else (),
        )
        if isinstance(agent_plan, Mapping) and summary_view
        and snapshot.next_action_code
        in {"plan_scientific_changes_required", "agent_plan_revision_nonconvergent"}
        else None
    )
    if timing_question is not None:
        # B2: the host cannot close this timing gap, so the researcher chooses
        # on the timing card instead of facing a paused review with no way on.
        # A question the reviewer already asked keeps its own wording.
        marker = {"researcher_choice": timing_question["researcher_choice"]}
        reviewer_asked = any(item.get("code") == timing_question["code"] for item in asked)
        summary = dict(summary_view)
        summary["authorization_questions"] = (
            [{**item, **marker} if item.get("code") == timing_question["code"] else item for item in asked]
            if reviewer_asked else [timing_question, *asked]
        )
        snapshot = snapshot.model_copy(update={
            "next_action_code": "plan_scientific_changes_required", "plan_review_summary": summary,
        })
    elif isinstance(summary_view.get("authorization_questions"), (list, tuple)):
        snapshot = snapshot.model_copy(update={"plan_review_summary": {**dict(summary_view), "authorization_questions": asked}})
    if isinstance(snapshot.plan_review_summary, Mapping):
        summary_cur = dict(snapshot.plan_review_summary)
        cur_questions = [
            dict(item)
            for item in (summary_cur.get("authorization_questions") or ())
            if isinstance(item, Mapping)
        ]
        summary_changed = False
        roster_resolved = plan_decisions.decision_is_resolved(
            study, plan_decisions.ROSTER_ARRANGEMENT_DECISION
        )
        if roster_resolved:
            filtered = [
                item
                for item in cur_questions
                if str(item.get("code") or "").strip() != plan_decisions.ROSTER_ARRANGEMENT_DECISION
            ]
            if len(filtered) != len(cur_questions):
                cur_questions = filtered
                summary_changed = True
            if "exposure_arrangement" in summary_cur:
                summary_cur.pop("exposure_arrangement", None)
                summary_changed = True
        elif snapshot.next_action_code in {
            "plan_scientific_changes_required",
            "question_requirement_not_covered",
            "agent_plan_revision_nonconvergent",
        }:
            roster_card = plan_decisions.pending_roster_arrangement_card(
                study, payloads, review_summary=summary_cur,
            )
            if roster_card is not None:
                replaced = False
                for idx, item in enumerate(cur_questions):
                    if str(item.get("code") or "").strip() == plan_decisions.ROSTER_ARRANGEMENT_DECISION:
                        cur_questions[idx] = roster_card
                        replaced = True
                        break
                if not replaced:
                    cur_questions.append(roster_card)
                summary_changed = True
        if (
            covariate_question is not None
            and snapshot.next_action_code in {
                "plan_scientific_changes_required",
                "agent_plan_revision_nonconvergent",
            }
        ):
            replaced = False
            for idx, item in enumerate(cur_questions):
                if str(item.get("code") or "").strip() == plan_decisions.COVARIATE_OPERATIONALIZATION_DECISION:
                    cur_questions[idx] = covariate_question
                    replaced = True
                    break
            if not replaced:
                cur_questions.append(covariate_question)
            summary_changed = True
        elif covariate_question is None and any(
            str(item.get("code") or "").strip() == plan_decisions.COVARIATE_OPERATIONALIZATION_DECISION
            for item in cur_questions
        ):
            cur_questions = [
                item
                for item in cur_questions
                if str(item.get("code") or "").strip() != plan_decisions.COVARIATE_OPERATIONALIZATION_DECISION
            ]
            summary_changed = True
        if summary_changed:
            summary_cur["authorization_questions"] = cur_questions
            snapshot = snapshot.model_copy(update={"plan_review_summary": summary_cur})
    review_facts, runtime_codes = plan_decisions.runtime_configuration_review(payloads)
    # A candidate reviewed before the study chose clustered inference was
    # planned without the source's patient grouping, so it is approvable only
    # with a "patient identity unavailable" limitation.  When the bound source
    # does group stays, the reviewer's remedy is available now: the compiler
    # persists the clustered design from this plan and a fresh plan follows,
    # rather than offering the limited plan for approval.
    source_resolvable_upgrade = bool(
        snapshot.next_action_code == "plan_execution_upgrade_required"
        and isinstance(runtime_codes, list)
        and runtime_codes
        and {str(code) for code in runtime_codes}
        <= _SOURCE_RESOLVABLE_UPGRADE_FINDINGS
        and not _repeated_stays_decided(study)
        and _study_source_groups_stays(study)
    )
    runtime_review_active = (
        isinstance(agent_plan, Mapping)
        and isinstance(snapshot.plan_review_summary, Mapping)
        and isinstance(runtime_codes, list)
        and runtime_codes
        and (
            snapshot.next_action_code == "agent_plan_revision_nonconvergent"
            or snapshot.next_action_code == "plan_scientific_changes_required"
            or source_resolvable_upgrade
        )
    )
    trajectory_card = None
    if runtime_review_active and isinstance(run, Mapping) and not plan_review_progress.compile_loop_stopped(study, run):
        # This compiler installs a missing trajectory declaration. A preceding
        # compile for other coordinates does not supply this owner.
        trajectory_card = plan_decisions.trajectory_runtime_card(
            study=study, run=run, payloads=payloads,
        )
    if trajectory_card is not None:
        snapshot = snapshot.model_copy(update={
            "next_action_code": "plan_scientific_changes_required",
            "plan_review_summary": {
                **snapshot.plan_review_summary,
                "authorization_questions": [{
                    "code": plan_decisions.TRAJECTORY_OWNER_DECISION,
                    "decision_context": trajectory_card,
                }, *(snapshot.plan_review_summary.get("authorization_questions") or ())],
            },
        })
    elif (
        runtime_review_active
        # One host compile per configuration: a plan made on the compiled
        # configuration that still has runtime gaps goes to its review (B10).
        and not (
            isinstance(run, Mapping)
            and plan_review_progress.planned_on_compiled_configuration(
                study, run, compiled_source_run_id=plan_review_progress.recorded_compiled_source_run_id(review),
            )
        )
        and plan_decisions.agent_plan_configuration_available(
            study=study,
            agent_plan=agent_plan,
            runtime_finding_codes=runtime_codes,
            review_facts=review_facts,
            exposure_groups=exposure_groups if isinstance(exposure_groups, list) else None,
        )
    ):
        # The plan has already made a typed scientific selection and the
        # reviewer attributes the remaining gap to the runtime owner.  Route
        # the next action to the Host compiler instead of asking the researcher
        # for internal method coordinates or spending another provider turn.
        if isinstance(run, Mapping) and plan_review_progress.compile_loop_stopped(study, run):
            # S1542 backstop: this run was compiled twice with no planning
            # run in between. Offering a third compile would loop; the card
            # stops and offers the plan's own next steps instead.
            _LOG.warning(
                "agent_plan_configuration_loop_stopped %s",
                plan_review_progress.compile_lineage_state(study, run, review),
            )
            snapshot = snapshot.model_copy(
                update={"next_action_code": "agent_plan_configuration_loop_stopped"}
            )
        else:
            snapshot = snapshot.model_copy(update={"next_action_code": "agent_plan_configuration_required"})
    if (
        isinstance(snapshot.plan_review_summary, Mapping)
        and isinstance(agent_plan, Mapping)
        and snapshot.next_action_code
        in {"plan_scientific_changes_required", "agent_plan_revision_nonconvergent"}
    ):
        scientific_review_payload = payloads.get("scientific_plan_review.json")
        raw_findings = (
            scientific_review_payload.get("findings")
            if isinstance(scientific_review_payload, Mapping)
            and isinstance(scientific_review_payload.get("findings"), list)
            else []
        )
        summary_dict = dict(snapshot.plan_review_summary)
        current_questions = list(summary_dict.get("authorization_questions") or ())
        existing_codes = {
            str(q.get("code") or "").strip()
            for q in current_questions
            if isinstance(q, Mapping)
        }
        blocker_codes = set(
            str(code).strip()
            for code in (summary_dict.get("automatic_revision_blockers") or ())
            if str(code).strip()
        )
        projected_forward_actions: list[Dict[str, Any]] = [
            dict(q) for q in current_questions if isinstance(q, Mapping)
        ]
        for finding in raw_findings[:40]:
            if not isinstance(finding, Mapping):
                continue
            code = str(finding.get("code") or "").strip()
            if not code or code in existing_codes:
                continue
            is_non_planner_blocker = (
                code in blocker_codes
                or (
                    finding.get("severity") == "blocker"
                    and str(finding.get("remediation_route") or "") != "agent_plan_revision"
                )
            )
            include_for_nonconvergent = (
                snapshot.next_action_code == "agent_plan_revision_nonconvergent"
                and finding.get("severity") == "blocker"
            )
            if not (is_non_planner_blocker or include_for_nonconvergent
                    or code == "TRAJECTORY_LONGITUDINAL_OWNER_NOT_SEALED"):
                continue
            forward_item = plan_decisions.blocker_forward_action_item(
                finding, plan=agent_plan, study=study
            )
            if forward_item is None:
                continue
            existing_codes.add(code)
            projected_forward_actions.append(forward_item)
            if snapshot.next_action_code == "plan_scientific_changes_required":
                current_questions.append(forward_item)
        if (
            not projected_forward_actions
            and snapshot.next_action_code == "plan_scientific_changes_required"
            and list(
                (summary_dict.get("remediation_buckets") or {}).get("agent_plan_revision")
                or ()
            )
        ):
            projected_forward_actions.append(
                {
                    "kind": "regenerate_plan",
                    "codes": list(
                        (summary_dict.get("remediation_buckets") or {}).get(
                            "agent_plan_revision"
                        )
                        or ()
                    ),
                }
            )
        updated_summary = {
            **summary_dict,
            "authorization_questions": current_questions,
            **(
                {"forward_actions": projected_forward_actions}
                if projected_forward_actions
                else {}
            ),
        }
        snapshot = snapshot.model_copy(update={"plan_review_summary": updated_summary})
    plan_preview = project_plan_conversation_preview(
        agent_plan, study=study, review_summary=snapshot.plan_review_summary,
        exposure_groups=(snapshot.plan_review_summary or {}).get("exposure_groups"),
    )
    append = (payloads.get("source_run_manifest.json") or {}).get("append")
    if isinstance(append, Mapping) and isinstance(append.get("source_preview"), Mapping):
        plan_preview = {**append["source_preview"], "append": {key: value for key, value in append.items() if key != "source_preview"}}
    if plan_preview:
        snapshot = snapshot.model_copy(
            update={"plan_conversation_preview": plan_preview}
        )
    # The repeated-stay route the system chose on its own, for the card to
    # name; plan_decisions owns the rule and the card does not infer it.
    summary = snapshot.plan_review_summary
    route = plan_decisions.repeated_stays_system_default_route(study)
    if isinstance(summary, Mapping) and route:
        snapshot = snapshot.model_copy(
            update={
                "plan_review_summary": {
                    **dict(summary),
                    "repeated_stays_system_default": route,
                }
            }
        )
    # A population the question restricts to, with no condition EasyICU
    # records, is named on the card when the reviewed population lists none.
    summary = snapshot.plan_review_summary
    unlisted = (
        plan_decisions.unlisted_question_population(study, summary.get("reviewed_population_spec"))
        if isinstance(summary, Mapping) else []
    )
    # A recorded condition the plan selects on nowhere is named the same way,
    # e.g. on an export without its column (S1743).
    plan_payload = payloads.get("agent_plan.json")
    unlisted += [
        words for words in plan_decisions.unselected_question_conditions(study, plan_payload)
        if words not in unlisted
    ] if isinstance(summary, Mapping) else []
    if unlisted:
        snapshot = snapshot.model_copy(
            update={"plan_review_summary": {**dict(summary), "question_population_unlisted": unlisted[:4]}}
        )
    # A recorded all-rows eligibility decision against the question's
    # recorded condition: both statements go on the card (S1743).
    summary = snapshot.plan_review_summary
    conflict = plan_decisions.question_population_conflict(study) if isinstance(summary, Mapping) else []
    if conflict:
        snapshot = snapshot.model_copy(
            update={"plan_review_summary": {**dict(summary), "question_population_conflict": conflict}}
        )
    # A first-stay setting the reviewed population does not list is named on
    # the card, so the study's cohort setting never restricts it silently.
    summary = snapshot.plan_review_summary
    first_stay = (
        plan_decisions.unlisted_first_stay_setting(study, summary.get("reviewed_population_spec"))
        if isinstance(summary, Mapping) else None
    )
    if first_stay:
        from easyicu.webserver.raw_source_authority import extraction_applies_first_stay_recipe

        source = study.get("data_source")
        database = str(source.get("database") or "") if isinstance(source, Mapping) else ""
        snapshot = snapshot.model_copy(
            update={"plan_review_summary": {
                **dict(summary),
                "first_stay_setting_unlisted": first_stay,
                # MIMIC: the first ICU stay within this database's record (B20),
                # the host recipe extraction and the run both apply.
                "first_stay_within_database_record": bool(
                    first_stay == "first_icu_stay"
                    and extraction_applies_first_stay_recipe(database)
                ),
            }}
        )
    summary = snapshot.plan_review_summary
    if isinstance(summary, Mapping) and not summary.get("host_derived_covariate_bindings"):
        manifest_payload = payloads.get("source_run_manifest.json")
        run_context_payload = payloads.get("run_context.json")
        raw_bindings = (
            manifest_payload.get("host_derived_covariate_bindings")
            if isinstance(manifest_payload, Mapping)
            and isinstance(manifest_payload.get("host_derived_covariate_bindings"), (list, tuple))
            else (
                run_context_payload.get("host_derived_covariate_bindings")
                if isinstance(run_context_payload, Mapping)
                and isinstance(run_context_payload.get("host_derived_covariate_bindings"), (list, tuple))
                else None
            )
        )
        if raw_bindings:
            projected_bindings = plan_decisions.host_derived_covariate_bindings_for_card(raw_bindings)
            if projected_bindings:
                snapshot = snapshot.model_copy(
                    update={
                        "plan_review_summary": {
                            **dict(summary),
                            "host_derived_covariate_bindings": projected_bindings,
                        }
                    }
                )
    summary = snapshot.plan_review_summary
    if snapshot.next_action_code == POPULATION_DECISION and summary is not None:
        population_question = population_missing_policy_question(summary.get("reviewed_population_spec"), study=study)
        revision_question = {
            "code": snapshot.next_action_code,
            "question": (
                "How should the plan apply the population criteria when values are missing or "
                "indeterminate, and what units should any measurement thresholds use?"
            ),
            "question_zh": "人群条件中的数值缺失或无法判定时，计划应如何处理？需要阈值的测量应使用什么单位？",
            "requires_user_authorization": True,
            "decision_context": {"options": [{
                "option_id": "specify_population_criteria",
                "kind": "prefill",
                "label_en": "Specify how to apply the population criteria",
                "label_zh": "明确人群条件的判定方式",
                "draft_en": (
                    "Please revise the candidate plan for a new review. "
                    "For each unresolved criterion, specify how to handle missing or indeterminate "
                    "values and give the units for any applicable measurement thresholds. "
                    "My instructions are as follows. "
                ),
                "draft_zh": (
                    "请修订候选计划并重新提交审核。"
                    "请按以下方式处理各项条件中缺失或无法判定的数值，并注明适用的测量阈值单位。 "
                ),
            }]},
        }
        if population_question is not None:
            population_question["decision_context"]["options"].extend(
                revision_question["decision_context"]["options"]
            )
        snapshot = snapshot.model_copy(update={
            "next_action_code": "plan_scientific_changes_required",
            "plan_execution_ready": False,
            "plan_review_summary": {
                **summary,
                "authorization_questions": [
                    population_question or revision_question, *(summary.get("authorization_questions") or ()),
                ],
            },
        })
    return snapshot


def _scientific_review_references(review: Mapping[str, Any]) -> List[str]:
    """Collect the bounded file labels cited by the scientific review."""

    payloads = review.get("artifact_payloads")
    payloads = payloads if isinstance(payloads, Mapping) else {}
    readiness = payloads.get("scientific_readiness.json")
    readiness = readiness if isinstance(readiness, Mapping) else {}
    references: List[str] = []
    for section in ("domains", "findings"):
        rows = readiness.get(section)
        if not isinstance(rows, list):
            continue
        for row in rows[:40]:
            if not isinstance(row, Mapping):
                continue
            values = row.get("evidence_refs")
            if not isinstance(values, list):
                continue
            for value in values[:8]:
                text = str(value or "").strip()
                if text and text not in references:
                    references.append(text)
    return references[:80]


def host_decision_offers(
    snapshot: ResearchWorkflowSnapshot,
    *,
    study: Mapping[str, Any],
    latest_run: Optional[Mapping[str, Any]],
    plan_review_authority: Optional[Mapping[str, Any]],
) -> HostDecisionOffers:
    """The decision each job-starting host button can answer in this state."""

    if not str(study.get("id") or "").strip():
        return HostDecisionOffers()
    digest = study_context_owner.scientific_configuration_sha256(dict(study))
    run = latest_run or {}
    run_id = str(run.get("run_id") or "").strip()
    review = plan_review_authority if isinstance(plan_review_authority, Mapping) else {}
    requests = review.get("requests")
    authority = (
        review_authority_sha256(requests) if isinstance(requests, list) else None
    )
    offers: Dict[str, Any] = {}
    # A state whose coordinates do not fit the contract offers nothing to
    # echo; the button then submits without a host decision, as before.  A
    # causal study plans only once its target trial is approved.
    try:
        if snapshot.next_action_code not in TARGET_TRIAL_HOLDS_PLAN:
            offers["plan_transition"] = PlanTransitionDecision(
                next_action_code=snapshot.next_action_code,
                scientific_configuration_sha256=digest,
                source_run_id=run_id,
            )
    except ValidationError:
        pass
    if (
        snapshot.next_action_code == "operator_plan_approval_required"
        and authority
        and str(review.get("run_id") or "").strip() == run_id
    ):
        try:
            offers["plan_review"] = PlanReviewDecision(
                run_id=run_id,
                scientific_configuration_sha256=digest,
                review_authority_sha256=authority,
            )
        except ValidationError:
            pass
    if run_id:
        try:
            offers["execution_retry"] = ExecutionRetryDecision(
                source_run_id=run_id,
                gate_reason=str(run.get("gate_reason") or ""),
                scientific_configuration_sha256=digest,
            )
        except ValidationError:
            pass
    return HostDecisionOffers(**offers)


def build_project_workflow_projection(
    *,
    study_context_id: Optional[str],
    study_override: Optional[Mapping[str, Any]] = None,
    include_starting: bool = False,
) -> ProjectWorkflowProjection:
    """Collect raw receipts once, compile once, and project only at the end.

    ``include_starting`` is for the browser's projection alone: while a host
    decision's job is being started its next action is ``starting``.  Every
    authority read keeps the state that decision answers.
    """

    clean_study_id = str(study_context_id or "").strip()
    from easyicu.webserver.raw_preparation_projection import pending_preparation_projection
    exact_bound_study_id = clean_study_id if study_override is None else ""
    if study_override is not None:
        study: Mapping[str, Any] = dict(study_override)
    elif clean_study_id:
        study = study_context_owner.get_context(clean_study_id) or {}
    else:
        study = study_context_owner.get_active_context() or {}
    if not clean_study_id:
        clean_study_id = str(study.get("id") or "").strip()

    registry = sources.load_registry(planning_metadata_only=True)
    projected_study = _study_with_registered_source_identity(study, registry)
    bound_export = _registered_export_for_study(study, registry)
    active_job: Optional[Mapping[str, Any]] = None
    active_job_id = str(study.get("active_job_id") or "").strip()
    if active_job_id:
        job = jobs.MANAGER.get(active_job_id)
        active_job = job.snapshot() if job else None
    rows = list_bound_run_history(
        study_context_id=clean_study_id or None,
        project_root=research_pipeline_project_root(clean_study_id or None),
        limit=10,
    )
    latest_run = workflow_authoritative_run(rows)
    plan_review_authority = (
        agent_pipeline_runs.pending_review(str(latest_run.get("run_id") or ""))
        if latest_run
        else None
    )
    preparation_pending = None
    if latest_run and plan_review_authority and clean_study_id:
        try:
            preparation_pending, _ = agent_pipeline_runs.raw_preparation_review_owner(
                str(latest_run.get("run_id") or ""), clean_study_id,
            )
        except ValueError:
            pass

    review = (
        agent_runs.read_run_review(str(latest_run.get("project_dir") or ""))
        if latest_run else {}
    )
    review_evidence = (
        project_review_evidence_refs(
            str(latest_run.get("project_dir") or ""),
            _scientific_review_references(review),
        )
        if latest_run
        else []
    )
    latest_run_outcome = project_run_outcome(
        review,
        review_evidence_refs=review_evidence,
    )
    bound_source = study.get("data_source")
    bound_source = bound_source if isinstance(bound_source, Mapping) else {}
    trial_compile = (
        latest_target_trial_compile(clean_study_id)
        if clean_study_id and target_trial_family_declared(study)
        else None
    )

    snapshot_inputs: Dict[str, Any] = dict(
        study=study,
        active_export_present=bound_export is not None,
        active_job=active_job,
        latest_run=latest_run,
        latest_attempt=rows[0] if rows else None,
        report_revision_ready=latest_run_outcome.get("report_revision_ready") is True,
        plan_review_authority=plan_review_authority,
        continuing_review_choices=plan_review_progress.has_pending_choices(
            study, latest_run or {}, review,
        ),
        # The launch reads the study's bound export by this same path, and
        # drafts a first plan on the study's stated first-stay scope.
        export_cohort_refusal=bound_export_cohort_refusal(
            study_for_next_plan(study, after_run=bool(latest_run)),
            str(bound_source.get("path") or "").strip(),
        ),
        target_trial_compile=trial_compile,
        demo_source_reconfirmation=_demo_source_reconfirmation(study),
    )
    snapshot = build_research_workflow_snapshot(**snapshot_inputs)
    snapshot = snapshot.model_copy(update={
        "source_boundary_review": _source_boundary_review(study, registry, exact_bound_study_id),
    })
    if (
        latest_run
        and snapshot.next_action_code == "failed_pipeline_execution_retry_available"
    ):
        # Only this state pays for the assessment: it reads the failed step's
        # records and, when its budget is spent and the code is unchanged,
        # asks Docker for the current runner image.
        assessment = agent_pipeline_runs.execution_retry_assessment(
            study=study,
            project_root=research_pipeline_project_root(clean_study_id or None),
            source_run_id=str(latest_run.get("run_id") or ""),
        )
        snapshot = build_research_workflow_snapshot(
            **snapshot_inputs, execution_retry=assessment.public()
        )
        snapshot = snapshot.model_copy(update={
            "source_boundary_review": _source_boundary_review(study, registry, exact_bound_study_id),
        })
    if bound_export is not None:
        timestamps = (project_revision_timestamp(bound_export.get(key)) for key in ("generated", "registered_at"))
        snapshot = snapshot.model_copy(update={
            "bound_export_updated_at": max((stamp for stamp in timestamps if stamp), default=None),
        })
    if snapshot.report_rewrite_available and not agent_pipeline_runs.report_rewrite_ready(
        study=study,
        project_root=research_pipeline_project_root(clean_study_id or None),
        source_run_id=str((latest_run or {}).get("run_id") or ""),
    ):
        snapshot = snapshot.model_copy(update={
            "report_rewrite_available": False,
            "next_actions": [
                action for action in snapshot.next_actions if action.kind != "regenerate_manuscript"
            ],
        })
    if projected_study is not study:
        snapshot = snapshot.model_copy(
            update={
                "study_setup_receipt": project_study_setup_receipt(
                    projected_study
                )
            }
        )
    if latest_run:
        snapshot = _enrich_plan_review(
            snapshot, study=study, review=review, run=latest_run,
            exposure_groups=(
                plan_review_authority.get("exposure_group_labels")
                if isinstance(plan_review_authority, Mapping) else None
            ),
        )
    review_summary = snapshot.plan_review_summary or {}
    arrangement = (
        None
        if plan_decisions.decision_is_resolved(study, plan_decisions.ROSTER_ARRANGEMENT_DECISION)
        or any(item.get("code") == plan_decisions.ROSTER_ARRANGEMENT_DECISION
               for item in review_summary.get("authorization_questions") or ())
        else exposure_arrangement_offer(snapshot.next_action_code, review_summary)
    )
    if arrangement is not None:
        snapshot = snapshot.model_copy(update={
            "plan_review_summary": {**review_summary, "exposure_arrangement": arrangement}
        })
    host_decisions = host_decision_offers(
        snapshot,
        study=study,
        latest_run=latest_run,
        plan_review_authority=plan_review_authority,
    )
    preparation_recovery_session = None
    if preparation_pending is not None:
        from easyicu.webserver.raw_preparation_candidate import available_host_review, recoverable_first_observed_review
        try:
            choice, _, _, _ = available_host_review(
                run_id=str(preparation_pending.run_id), study_context_id=clean_study_id,
            )
            host_decisions = host_decisions.model_copy(update={"raw_preparation_review": choice})
        except (OSError, ValueError, TypeError, RuntimeError):
            try:
                choice, preparation_recovery_session = recoverable_first_observed_review(
                    run_id=str(preparation_pending.run_id), study_context_id=clean_study_id,
                )
                host_decisions = host_decisions.model_copy(update={"raw_preparation_review": choice})
            except (OSError, KeyError, ValueError, TypeError, RuntimeError):
                pass  # No proven original decision means no action.
    preparation_projection = pending_preparation_projection(
        {"run_id": preparation_pending.run_id, "project_dir": preparation_pending.run_dir}
        if preparation_pending else None, study_context_id=clean_study_id,
    )
    if preparation_recovery_session and preparation_projection:
        preparation_projection = {**preparation_projection, "recovery_session_id": preparation_recovery_session}
    starting = (
        host_action_starting.starting_for(clean_study_id)
        if include_starting and clean_study_id
        else None
    )
    if starting is not None and (active_job or {}).get("status") == "running":
        # The job exists and the projection names it; the entry is cleared
        # once the job is tagged.
        starting = None
    if starting is not None:
        snapshot = snapshot.model_copy(update={"next_action_code": "starting"})

    return ProjectWorkflowProjection(
        workflow=snapshot,
        active_job=project_job(active_job),
        latest_run=latest_run_outcome,
        runs=project_run_history(
            rows,
            authoritative_run_id=str((latest_run or {}).get("run_id") or ""),
        ),
        host_decisions=host_decisions,
        starting=(
            HostActionStarting(
                action_code=starting.action_code,
                started_at=starting.started_at,
            )
            if starting is not None
            else None
        ),
        target_trial_card=target_trial_card(study, trial_compile),
        raw_preparation=preparation_projection,
        raw_preparation_candidate_run_id=(
            str(plan_review_authority.get("run_id") or "")
            if isinstance(plan_review_authority, Mapping)
            and str(plan_review_authority.get("study_id") or "") == clean_study_id
            and str(plan_review_authority.get("run_id") or "") == str((latest_run or {}).get("run_id") or "")
            else None
        ),
    )


__all__ = [
    "ProjectWorkflowProjection",
    "project_run_history",
    "ResearchWorkflowSnapshot",
    "ResearchWorkflowStage",
    "StudySetupReceipt",
    "WorkflowStatus",
    "active_export_matches_study",
    "registered_export_matches_study",
    "build_research_workflow_snapshot",
    "build_project_workflow_projection",
    "host_decision_offers",
]
