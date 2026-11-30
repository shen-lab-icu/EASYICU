"""Research Agent control, review, and artifact API routes."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import ValidationError

from easyicu.research_agent.planning.approval_stops import PLAN_APPROVAL_STOPS
from easyicu.webserver import state_paths
from easyicu.webserver import agent_runs
from easyicu.webserver import agent_pipeline_runs
from easyicu.webserver import capabilities
from easyicu.webserver import dataio
from easyicu.webserver import host_action_jobs
from easyicu.webserver.agent_run_refusals import logged_refusal
from easyicu.webserver import provider_adapter
from easyicu.webserver import research_run_submission
from easyicu.webserver import run_refs
from easyicu.webserver import codex_account_sessions
from easyicu.webserver import settings as settings_store
from easyicu.webserver import sources as source_store
from easyicu.webserver import study_contexts as context_store
from easyicu.webserver.host_action_contracts import (
    HostActionRequest,
    retry_options_sha256,
)
from easyicu.webserver.ideas.mining import EXECUTION_GATE_BLOCKERS
from easyicu.webserver.pi_copilot.contracts import (
    plan_approval_allowed,
)
from easyicu.webserver.pi_copilot.run_authority import (
    research_pipeline_workspace,
)
from easyicu.webserver.pi_copilot.workflow import (
    build_project_workflow_projection,
)
from easyicu.webserver.routes.jobs import submit_job
from easyicu.webserver.routes.request_parsing import body_bool, body_int

control_router = APIRouter()
artifact_router = APIRouter()
# Compatibility export for focused tests and older local integrations. The
# class object is shared with the deep submission owner; no policy lives here.
PiProviderConfigStore = research_run_submission.PiProviderConfigStore

_CANDIDATE_PLAN_WORKFLOW_CODES = frozenset(
    {
        "provider_ready_to_generate_plan",
        "planner_checkpoint_resume_available",
        "plan_scientific_changes_required",
        "failed_pipeline_requires_fresh_plan",
        "plan_configuration_superseded",
        "plan_review_not_resumable",
        "scientific_plan_review_policy_stale",
        # S1542: a stopped compile loop continues with a fresh candidate plan.
        "agent_plan_configuration_loop_stopped",
        # A reviewed plan that refuses its approval.
        *PLAN_APPROVAL_STOPS,
    }
)


def _candidate_plan_only_authorized(body: Mapping[str, Any]) -> bool:
    """Resolve candidate-plan authority from the server-owned workflow.

    The Guided host control deliberately does not send a client-selected
    budget.  Its visible action is projected from the current workflow, so the
    HTTP adapter must recover that same authority before submitting the run.
    Otherwise a candidate-plan click is silently promoted to reviewed analysis
    and reads patient rows before plan review.
    """

    if body_bool(body, "candidate_plan_only"):
        return True
    planner_start_mode = str(
        body.get("planner_start_mode") or ""
    ).strip().lower()
    # ``auto`` may select a digest-verified Planner checkpoint after a failed
    # candidate run, while the dedicated recovery control names that operation
    # explicitly as ``resume_checkpoint``. Both remain candidate-plan authority
    # when the current server-owned workflow says so. Dropping the explicit
    # mode here silently promoted a plan-only recovery to reviewed analysis and
    # started execution-runtime preflight before any plan review.
    if planner_start_mode not in {"fresh", "auto", "resume_checkpoint"}:
        return False
    study_context_id = str(body.get("study_context_id") or "").strip()
    if not study_context_id:
        return False
    try:
        projection = build_project_workflow_projection(
            study_context_id=study_context_id,
        )
    except Exception:
        return False
    action_code = projection.workflow.next_action_code
    if action_code not in _CANDIDATE_PLAN_WORKFLOW_CODES:
        return False
    # Candidate-plan authority belongs to this requested transition, not to
    # whatever an older immutable run happened to materialize.  A prior export
    # package or failed execution attempt must never promote a fresh/revised
    # plan to reviewed-analysis authority before the new plan is approved.
    return True


def _server_research_pipeline_budget_mode() -> str:
    """Compatibility adapter for the submission owner's budget policy."""

    try:
        return research_run_submission.server_research_pipeline_budget_mode()
    except research_run_submission.ResearchRunSubmissionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


def _research_pipeline_budget_mode_for_source(
    *,
    prepared_manifest: Optional[Path],
    metadata_only_planning_authorized: bool,
) -> str:
    """Compatibility adapter for the submission owner's source policy."""

    try:
        return research_run_submission.research_pipeline_budget_mode_for_source(
            prepared_manifest=prepared_manifest,
            metadata_only_planning_authorized=metadata_only_planning_authorized,
        )
    except research_run_submission.ResearchRunSubmissionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


def _provider_environment_for_agent_run(
    *,
    credential_source: str,
    engine: str,
    run_type: str,
    external_llm_opt_in: bool,
    llm_provider: str = "",
    account_environment: Optional[Mapping[str, str]] = None,
) -> Optional[Mapping[str, str]]:
    try:
        return research_run_submission.provider_environment_for_agent_run(
            credential_source=credential_source,
            engine=engine,
            run_type=run_type,
            external_llm_opt_in=external_llm_opt_in,
            llm_provider=llm_provider,
            account_environment=account_environment,
        )
    except research_run_submission.ResearchRunSubmissionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


def submit_agent_run(
    body: Dict[str, Any],
    *,
    account_environment: Optional[Mapping[str, str]] = None,
    metadata_only_planning_authorized: bool = False,
) -> dict:
    """Start a registry-backed local Research Agent run.

    The default run is deterministic and local: it consumes the active export
    summary, writes bounded artifacts, and stops at an evidence gate. The
    optional ``run_type=full`` path can use either the legacy bounded summary
    profile or the real ResearchAgentPipeline engine after canonical AI
    opt-in, per-run opt-in, and credential checks.
    """
    requested_engine = str(body.get("engine") or "native_summary").strip().lower()
    if requested_engine == "research_agent_pipeline":
        if "budget_mode" in body:
            raise HTTPException(
                status_code=400,
                detail={"error": "research_pipeline_budget_mode_server_owned"},
            )
        try:
            request = research_run_submission.ResearchRunSubmissionRequest(
                study_context_id=str(body.get("study_context_id") or "").strip(),
                provider=str(body.get("llm_provider") or body.get("provider") or "mock"),
                credential_source=str(body.get("credential_source") or ""),
                external_llm_opt_in=body_bool(body, "external_llm_opt_in"),
                intent=(
                    "candidate_plan"
                    if metadata_only_planning_authorized
                    else "reviewed_analysis"
                ),
                planner_start_mode=str(body.get("planner_start_mode") or "auto"),
                plan_revision_source_run_id=str(
                    body.get("plan_revision_source_run_id") or ""
                ),
                execution_resume_source_run_id=str(
                    body.get("execution_resume_source_run_id") or ""
                ),
                report_only=body_bool(body, "report_only"),
                literature_search_authorized=body_bool(
                    body, "literature_search_authorized"
                ),
                compute_target=str(body.get("compute_target") or "local"),
            )
            receipt = research_run_submission.submit_research_run(
                request,
                account_environment=account_environment,
            )
            return receipt.model_dump(mode="json")
        except ValidationError as exc:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "research_run_submission_request_invalid",
                    "fields": sorted(
                        {
                            str(item.get("loc", ["request"])[0])
                            for item in exc.errors()
                        }
                    ),
                },
            ) from exc
        except research_run_submission.ResearchRunSubmissionError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    path = str(body.get("path") or "")
    if not path:
        path = str(source_store.load_registry().get("active_path") or "")
    if not path:
        raise HTTPException(status_code=400, detail={"error": "no_active_export"})

    desc = dataio.describe_export_source(path)
    if not desc.get("ok"):
        raise HTTPException(status_code=400, detail=desc)
    study_context_id = str(body.get("study_context_id") or "").strip()
    study_context = None
    if study_context_id:
        try:
            study_context = context_store.get_context(study_context_id)
        except context_store.StudyContextError as exc:
            raise HTTPException(status_code=400, detail=exc.detail) from exc
        if study_context is None:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "study_context_not_found",
                    "study_context_id": study_context_id,
                },
            )
    project_seed_dir = str(
        body.get("project_seed_dir") or body.get("project_seed_path") or ""
    ).strip()
    if project_seed_dir:
        seed_check = _validate_agent_project_seed_for_run(project_seed_dir, path)
        if not seed_check.get("ok"):
            raise HTTPException(status_code=400, detail=seed_check)

    run_type = str(
        body.get("run_type") or ("full" if body_bool(body, "full_run") else "preflight")
    )
    engine = requested_engine
    if engine != "native_summary":
        raise HTTPException(
            status_code=400,
            detail={"error": "unsupported_agent_run_engine", "engine": engine},
        )
    planner_start_mode = str(body.get("planner_start_mode") or "auto").strip().lower()
    if planner_start_mode != "auto":
        raise HTTPException(
            status_code=400,
            detail={"error": "planner_start_mode_research_pipeline_only"},
        )
    budget_mode = "planner_canary"
    llm_provider = str(body.get("llm_provider") or body.get("provider") or "mock")
    external_llm_opt_in = body_bool(body, "external_llm_opt_in")
    literature_search_authorized = body_bool(
        body,
        "literature_search_authorized",
    )
    if literature_search_authorized:
        raise HTTPException(
            status_code=400,
            detail={"error": "literature_search_authorization_scope_invalid"},
        )
    default_credential_source = (
        "codex_user_auth"
        if provider_adapter.is_user_account_provider(llm_provider)
        else "scientific_provider"
    )
    credential_source = str(
        body.get("credential_source") or default_credential_source
    ).strip()
    if (
        provider_adapter.is_user_account_provider(llm_provider)
        and account_environment is None
    ):
        raise HTTPException(
            status_code=400,
            detail={"error": "codex_auth_login_required"},
        )
    provider_environment = _provider_environment_for_agent_run(
        credential_source=credential_source,
        engine=engine,
        run_type=run_type,
        external_llm_opt_in=external_llm_opt_in,
        llm_provider=llm_provider,
        account_environment=account_environment,
    )
    settings = settings_store.load_settings()
    compute = capabilities.validate_compute_target(body)
    if not compute.get("ok"):
        raise HTTPException(status_code=400, detail=compute)
    try:
        if study_context is not None:
            context_store.build_agent_context_binding(
                study_context,
                export_path=path,
                request_question=body.get("question"),
            )
        project_root = body.get("project_root") or _agent_seed_run_root(
            project_seed_dir
        )
        base_runner = agent_runs.make_agent_run_runner(
            export_path=path,
            study_id=str(
                (study_context or {}).get("id") or body.get("study_id") or "study"
            ),
            mode=str(body.get("mode") or "analysis"),
            question=body.get("question"),
            project_root=project_root,
            run_type=run_type,
            llm_provider=llm_provider,
            external_llm_opt_in=external_llm_opt_in,
            ai_enabled=bool(settings.get("ai_enabled")),
            study_context=study_context,
            provider_environment=provider_environment,
        )
    except context_store.StudyContextError as exc:
        raise HTTPException(status_code=400, detail=exc.detail) from exc
    except agent_runs.AgentRunConfigError as exc:
        raise HTTPException(status_code=400, detail=exc.detail) from exc
    start_gate = threading.Event()
    start_abort: Dict[str, Any] = {}

    def runner(job: Any) -> dict:
        # ``submit`` starts its daemon thread immediately. Hold execution until
        # the route has bound the returned job id to StudyContext, then always
        # clear that active pointer at the terminal boundary.
        start_gate.wait()
        if start_abort:
            error = str(start_abort.get("error") or "study_context_sync_failed")
            raise RuntimeError(f"agent_run_start_blocked:{error}")
        terminal_stage = "agent_failed"
        result: Dict[str, Any] | None = None
        try:
            result = base_runner(job)
            if job.cancel_requested:
                terminal_stage = "agent_cancelled"
            elif (result.get("gate") or {}).get("status") == "blocked":
                terminal_stage = "review_blocked"
            else:
                terminal_stage = "review"
            return result
        finally:
            if study_context is not None:
                try:
                    cleanup = context_store.clear_active_job_if(
                        study_context_id,
                        job.id,
                        current_stage=terminal_stage,
                        last_route="agent",
                    )
                    if isinstance(result, dict):
                        result["study_context_revision"] = int(
                            cleanup["context"].get("revision") or 0
                        )
                except Exception:
                    # Metadata cleanup must never turn a completed analysis
                    # into a failed job. The job snapshot remains authoritative.
                    pass

    job = submit_job("agent-run", runner)
    synced_context = None
    try:
        if study_context is not None:
            synced_context = context_store.handoff_context(
                study_context_id,
                current_stage="analyze",
                last_route="agent",
                active_job_id=job.id,
                expected_revision=int(study_context.get("revision") or 0),
            )
    except context_store.StudyContextError as exc:
        if study_context is not None:
            start_abort.update(exc.detail)
    except Exception as exc:
        if study_context is not None:
            # A failure to record the active job is not UI metadata. Without
            # that reservation the context does not know an analysis is
            # running, a second request can start another one against the same
            # revision, and the terminal cleanup has no job id to match. The
            # run is blocked rather than allowed to proceed unbound —
            # including for OSError, which used to be downgraded to a warning
            # here while the runner was released anyway.
            start_abort.update(
                {
                    "error": "study_context_active_job_sync_failed",
                    "reason": type(exc).__name__,
                }
            )
    finally:
        start_gate.set()

    if start_abort:
        error = str(start_abort.get("error") or "study_context_sync_failed")
        status_code = 409 if error.startswith("study_context_revision_") else 500
        raise HTTPException(
            status_code=status_code,
            detail={
                **start_abort,
                "job_id": job.id,
                "job_started": False,
            },
        )

    audit_warning = None
    try:
        capabilities.record_tool_event(
            "agent_run_submitted",
            {
                "job_id": job.id,
                "run_type": run_type,
                "engine": engine,
                "llm_provider": llm_provider,
                "budget_mode": budget_mode,
                "compute_target": compute.get("compute_target"),
                "study_context_id": study_context_id or None,
                "planner_start_mode": None,
                "development_resume_source_job_id": None,
            },
        )
    except Exception:
        # The analysis is already running; an audit-log filesystem failure is
        # a warning, not a false 500 that loses the job id for the caller. The
        # audit helper also reads JSON settings, so malformed local metadata
        # can raise non-I/O exceptions after submission.
        audit_warning = {
            "error": "agent_run_audit_write_failed",
            "job_id": job.id,
        }
    return {
        "job_id": job.id,
        "kind": job.kind,
        "status": job.status,
        "engine": engine,
        "study_context_id": study_context_id or None,
        "study_context_revision": (
            int(synced_context.get("revision") or 0) if synced_context else None
        ),
        "planner_start_mode": None,
        "development_resume_source_job_id": None,
        "audit_warning": audit_warning,
    }


def _host_action(body: Mapping[str, Any]) -> Optional[HostActionRequest]:
    try:
        return host_action_jobs.parse_host_action(body.get("host_action"))
    except host_action_jobs.HostActionJobError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


def _submit_host_decision(
    host_action: HostActionRequest,
    body: Mapping[str, Any],
    submit: Callable[[], Mapping[str, Any]],
    **key_inputs: str,
) -> dict:
    """One job per host decision of a study (``webserver.host_action_jobs``)."""

    try:
        return host_action_jobs.submit_with_host_action(
            host_action,
            study_context_id=str(body.get("study_context_id") or ""),
            submit=submit,
            **key_inputs,
        )
    except host_action_jobs.HostActionJobError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@control_router.post("/api/jobs/agent-run")
def jobs_agent_run(body: Dict[str, Any], request: Request) -> dict:
    """Log typed refusals at the HTTP owner, once for every admission path."""
    try:
        return _jobs_agent_run(body, request)
    except HTTPException as exc:
        if exc.status_code not in {400, 409}:
            raise
        raise logged_refusal(exc, body) from exc


def _account_environment(
    request: Request, host_action: Optional[HostActionRequest], body: Mapping[str, Any]
) -> Mapping[str, str]:
    """The browser's account; a Copilot decision runs on its conversation's research model.

    The conversation owner holds the model the researcher selected, so a run
    started from it uses that one selection.  Without a conversation, or with
    another account bound to it, the account default stays.
    """

    environment = codex_account_sessions.environment_for_request(request)
    if host_action is None:
        return environment
    from easyicu.webserver.pi_copilot.contracts import PiCopilotError

    try:
        selected = host_action_jobs.get_pi_copilot_service().host_action_research_provider(
            host_action.session_id, project_id=host_action.project_id,
            study_context_id=str(body.get("study_context_id") or "").strip(),
        )
    except PiCopilotError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    binding = environment.get("EASYICU_CODEX_SESSION_SHA256")
    if selected.credential_source != "codex_user_auth" or not binding or selected.account_session_sha256 != binding:
        return environment
    return codex_account_sessions.environment_for_binding(binding, model=selected.model)


def _jobs_agent_run(body: Dict[str, Any], request: Request) -> dict:
    """HTTP adapter that resolves only the current browser's account authority."""

    host_action = _host_action(body)
    if host_action is not None:
        try:
            host_action_jobs.check_agent_run_request(host_action, body)
        except host_action_jobs.HostActionJobError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    llm_provider = str(body.get("llm_provider") or body.get("provider") or "mock")
    account_environment: Optional[Mapping[str, str]] = None
    if provider_adapter.is_user_account_provider(llm_provider):
        try:
            account_environment = _account_environment(request, host_action, body)
        except codex_account_sessions.CodexAccountSessionError as exc:
            raise HTTPException(
                status_code=400,
                detail=codex_account_sessions.error_detail(exc.code),
            ) from exc

    def submit() -> dict:
        return submit_agent_run(
            body,
            account_environment=account_environment,
            # The browser cannot grant execution or select a permissive budget.
            # Candidate-plan authority is recovered from the current
            # server-owned workflow; the legacy boolean can only narrow to a
            # zero-row canary.
            metadata_only_planning_authorized=_candidate_plan_only_authorized(body),
        )

    if host_action is None:
        return submit()
    return _submit_host_decision(
        host_action,
        body,
        submit,
        retry_options=retry_options_sha256(
            report_only=body_bool(body, "report_only"),
            provider=llm_provider,
            credential_source=str(body.get("credential_source") or ""),
        ),
    )


@control_router.post("/api/jobs/raw-preparation-candidate")
def raw_preparation_candidate(body: Dict[str, Any]) -> dict:
    """Review-only source dependency preview; never starts a producer."""
    from easyicu.webserver.pi_copilot.contracts import PiCopilotError
    from easyicu.webserver.pi_copilot.service import get_pi_copilot_service
    from easyicu.webserver.raw_preparation_candidate import create_candidate_for_review

    run_id = str(body.get("run_id") or "").strip()
    study_id = str(body.get("study_context_id") or "").strip()
    session_id = str(body.get("session_id") or "").strip()
    project_id = str(body.get("project_id") or "").strip()
    if not all((run_id, study_id, session_id, project_id)):
        raise HTTPException(status_code=400, detail={"error": "raw_preparation_coordinates_required"})
    try:
        get_pi_copilot_service().host_action_session(session_id, project_id=project_id, study_context_id=study_id)
        return create_candidate_for_review(run_id=run_id, study_context_id=study_id)
    except PiCopilotError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except (OSError, ValueError, TypeError) as exc:
        # Paths and review payloads are not exposed to the browser.
        reason = str(exc)
        if not reason.startswith(("raw_preparation_", "dependency_")) or len(reason) > 120:
            reason = "raw_preparation_review_unavailable"
        return {"status": "blocked", "blocker_codes": [reason]}


@control_router.post("/api/jobs/raw-preparation-review")
def raw_preparation_review(body: Dict[str, Any]) -> dict:
    """Record one host-reviewed preparation scope; never start analysis."""
    from easyicu.research_agent.authority.filesystem import AnchoredDirectory
    from easyicu.research_agent.authority.raw_preparation import RawPreparationCheckpoint
    from easyicu.webserver import jobs
    from easyicu.webserver.host_action_contracts import RawPreparationReviewDecision
    from easyicu.webserver.raw_preparation_candidate import available_host_review
    from easyicu.webserver.raw_preparation_decisions import (
        RawPreparationHostBinding, record_host_review, recover_host_review,
    )

    action = _host_action(body)
    study_id = str(body.get("study_context_id") or "").strip()
    decision = str(body.get("decision") or "").strip().lower()
    if (action is None or action.action_code != "review_raw_preparation"
            or not isinstance(action.decision, RawPreparationReviewDecision)
            or not study_id or decision not in {"approved", "rejected"}):
        raise HTTPException(status_code=400, detail={"error": "raw_preparation_review_request_invalid"})
    try:
        try:
            current, checkpoint, preparation_scope, run_dir = available_host_review(
                run_id=action.decision.run_id, study_context_id=study_id)
        except ValueError:
            # Only an already approved, host-signed first-observed request can
            # enter this recovery path. It does not expose a new review offer.
            if decision != "approved":
                raise
            recovered = _recover_approved_first_observed_handoff(action=action, study_id=study_id)
            if recovered is None:
                raise
            return recovered
        if current != action.decision:
            raise ValueError("raw_preparation_pending_stale")
        receipt = _submit_host_decision(action, body,
            lambda: {"job_id": jobs.MANAGER.reserve("raw-preparation-review").id}, review_decision=decision)
        if receipt.get("reused"):
            # A host decision can be signed immediately before the process
            # dies, leaving the pending checkpoint on disk. Reconstruct only
            # that exact decision; never launch a new worker from a replay.
            if decision != "approved":
                return receipt
            job_id = str(receipt.get("job_id") or "")
            binding = RawPreparationHostBinding(project_id=action.project_id, session_id=action.session_id,
                study_context_id=study_id, run_id=current.run_id, nonce=current.nonce)
            decision_path = state_paths.state_root() / "private-preparation-decisions" / (current.nonce + ".json")
            if not decision_path.exists() and not decision_path.is_symlink():
                return {**receipt, "preparation_status": "review_recording", "analysis_authorized": False}
            decided = recover_host_review(pending=checkpoint, binding=binding, scope=preparation_scope,
                                          job_id=job_id, run_dir=run_dir)
            with AnchoredDirectory.open(run_dir) as directory:
                latest = RawPreparationCheckpoint.model_validate_json(directory.read_bytes(
                    "raw_preparation_checkpoint.json", max_bytes=1024 * 1024))
                if latest.checkpoint_sha256 == checkpoint.checkpoint_sha256:
                    directory.replace_bytes("raw_preparation_checkpoint.json", decided.model_dump_json().encode())
                elif latest.checkpoint_sha256 != decided.checkpoint_sha256:
                    raise ValueError("raw_preparation_pending_stale")
                directory.assert_still_selected()
            return {**receipt, "decision": "approved", "preparation_status": "review_recorded",
                    "analysis_authorized": False}
        job_id = str(receipt.get("job_id") or "")
        try:
            if not (receipt.get("host_action") or {}).get("recorded"):
                raise ValueError("raw_preparation_host_action_unrecorded")
            decided = record_host_review(host_action=action, pending=checkpoint, decision=decision,
                study_context_id=study_id, job_id=job_id, run_id=current.run_id,
                scientific_configuration_sha256=current.scientific_configuration_sha256)
            with AnchoredDirectory.open(run_dir) as directory:
                latest = RawPreparationCheckpoint.model_validate_json(directory.read_bytes(
                    "raw_preparation_checkpoint.json", max_bytes=1024 * 1024))
                if latest.checkpoint_sha256 == checkpoint.checkpoint_sha256:
                    directory.replace_bytes("raw_preparation_checkpoint.json", decided.model_dump_json().encode())
                elif latest.checkpoint_sha256 != decided.checkpoint_sha256:
                    raise ValueError("raw_preparation_pending_stale")
                directory.assert_still_selected()
        except Exception:
            def failed(_job):
                raise ValueError("raw_preparation_review_not_recorded")
            jobs.MANAGER.run_reserved(job_id, failed)
            raise
        result = {**receipt, "decision": decision, "analysis_authorized": False}
        if decision == "approved" and preparation_scope.get("adapter_id") == "eicu-demo-first-observed-single-hospital-adult/1":
            from easyicu.webserver.durable_research import current_service

            service = current_service()
            if service is None:
                raise ValueError("raw_preparation_durable_service_unavailable")
            binding = RawPreparationHostBinding(project_id=action.project_id, session_id=action.session_id,
                study_context_id=study_id, run_id=current.run_id, nonce=current.nonce)
            # A failure after the signed decision is recorded is recoverable
            # through the same review action; it is never a new approval.
            service.activate_preparation_handoff(job_id, checkpoint=decided, binding=binding,
                                                 scope=dict(preparation_scope), timeout=300.0)
            result.update(preparation_job_id=job_id, preparation_status="preparing", cohort_complete=False)
        elif decision == "approved" and preparation_scope.get("adapter_id") == "registered-csv-projection/1":
            import threading
            from easyicu.webserver import study_contexts
            from easyicu.webserver.raw_preparation_decisions import RawPreparationHostBinding
            from easyicu.webserver.reviewed_csv_projection import run_reviewed_csv_projection

            binding = RawPreparationHostBinding(project_id=action.project_id, session_id=action.session_id,
                study_context_id=study_id, run_id=current.run_id, nonce=current.nonce)

            def prepare(_job):
                study = study_contexts.get_context(study_id)
                if not study or study_contexts.scientific_configuration_sha256(study) != current.scientific_configuration_sha256:
                    raise ValueError("raw_preparation_scientific_context_changed")
                output = run_reviewed_csv_projection(checkpoint=decided, binding=binding,
                    scope=preparation_scope, host_work_root=run_dir)
                deliverable = (output / "projection.csv").stat().st_size <= 64 * 1024 * 1024
                return {"preparation_status": "single_table_complete", "artifact_name": "projection.csv",
                        "artifact_delivery": "api_only" if deliverable else "size_limit_exceeded",
                        "delivery_max_bytes": 64 * 1024 * 1024,
                        "cohort_complete": False, "analysis_authorized": False}

            threading.Thread(target=jobs.MANAGER.run_reserved, args=(job_id, prepare), daemon=True).start()
            result.update(preparation_job_id=job_id,
                          preparation_status="single_table_preparing", cohort_complete=False)
        else:
            jobs.MANAGER.run_reserved(job_id, lambda _job: {"decision": decision, "analysis_authorized": False})
        return result
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        reason = str(exc)
        if not reason.startswith("raw_preparation_") or len(reason) > 120:
            reason = "raw_preparation_review_unavailable"
        raise HTTPException(status_code=409, detail={"error": reason}) from exc


def _recover_approved_first_observed_handoff(*, action: HostActionRequest, study_id: str) -> dict | None:
    """Resume one existing host decision, never accept a fresh approval."""
    from easyicu.research_agent.authority.filesystem import AnchoredDirectory
    from easyicu.research_agent.authority.raw_preparation import RawPreparationCheckpoint
    from easyicu.research_agent.canonical_json import canonical_sha256
    from easyicu.webserver.durable_research import current_service
    from easyicu.webserver.first_observed_preparation import _ADAPTER, _SCOPE_KEY
    from easyicu.webserver.host_action_contracts import decision_key
    from easyicu.webserver.pi_copilot.service import get_pi_copilot_service
    from easyicu.webserver.raw_preparation_decisions import RawPreparationHostBinding

    pending, _ = agent_pipeline_runs.raw_preparation_review_owner(action.decision.run_id, study_id)
    run_dir = Path(pending.run_dir)
    with AnchoredDirectory.open(run_dir) as directory:
        if directory.is_absent("raw_preparation_checkpoint.json"):
            return None
        checkpoint = RawPreparationCheckpoint.model_validate_json(directory.read_bytes(
            "raw_preparation_checkpoint.json", max_bytes=1024 * 1024))
        directory.assert_still_selected()
    scope = checkpoint.request.payload.get(_SCOPE_KEY)
    if checkpoint.state != "approved" or not isinstance(scope, Mapping) or scope.get("adapter_id") != _ADAPTER:
        return None
    original = checkpoint.model_dump(mode="json", exclude={"checkpoint_sha256"})
    original.update(state="pending", decision=None)
    if (canonical_sha256(original) != action.decision.checkpoint_sha256
            or checkpoint.request.authority_sha256 != action.decision.review_authority_sha256
            or canonical_sha256(dict(scope)) != action.decision.scope_sha256):
        raise ValueError("raw_preparation_recovery_action_mismatch")
    owner = get_pi_copilot_service()
    owner.host_action_session(action.session_id, project_id=action.project_id, study_context_id=study_id)
    key = decision_key(action.decision, review_decision="approved")
    row = owner.host_action_child_job(action.session_id, project_id=action.project_id, action_key=key)
    job_id = str((row or {}).get("child_job_id") or "")
    if not job_id:
        raise ValueError("raw_preparation_recovery_job_missing")
    service = current_service()
    if service is None:
        raise ValueError("raw_preparation_recovery_service_unavailable")
    binding = RawPreparationHostBinding(project_id=action.project_id, session_id=action.session_id,
        study_context_id=study_id, run_id=action.decision.run_id, nonce=action.decision.nonce)
    result = service.recover_approved_preparation_handoff(job_id, checkpoint=checkpoint, binding=binding,
                                                           scope=dict(scope), timeout=300.0)
    return {**result, "reused": True, "decision": "approved", "analysis_authorized": False}


@control_router.post("/api/jobs/raw-preparation-projection-download")
def raw_preparation_projection_download(body: Dict[str, Any], request: Request) -> Response:
    """Deliver one completed host-approved single-table projection, read-only."""
    import os
    import re
    from urllib.parse import urlsplit
    from easyicu.research_agent.authority.filesystem import AnchoredDirectory, AuthorityFilesystemError
    from easyicu.research_agent.authority.raw_preparation import RawPreparationCheckpoint
    from easyicu.webserver import host_security, study_contexts
    from easyicu.webserver.pi_copilot.contracts import PiCopilotError
    from easyicu.webserver.pi_copilot.service import get_pi_copilot_service
    from easyicu.webserver.raw_preparation_decisions import RawPreparationHostBinding, verify_consumed_host_review
    from easyicu.webserver.reviewed_csv_projection import read_verified_projection

    try:
        origin = urlsplit(request.headers.get("origin", ""))
        target = host_security.public_origin() or urlsplit(str(request.base_url))
        if (origin.scheme not in {"http", "https"} or origin.username or origin.password or origin.path
                or origin.query or origin.fragment
                or (origin.scheme, origin.hostname, origin.port or (443 if origin.scheme == "https" else 80))
                != (target.scheme, target.hostname, target.port or (443 if target.scheme == "https" else 80))):
            raise HTTPException(status_code=403, detail={"error": "raw_preparation_origin_blocked"})
    except ValueError as exc:
        raise HTTPException(status_code=403, detail={"error": "raw_preparation_origin_blocked"}) from exc
    keys = {"project_id", "session_id", "study_context_id", "run_id", "job_id"}
    if set(body) != keys or any(not isinstance(body[key], str) or not body[key].strip() or len(body[key]) > 160 for key in keys):
        raise HTTPException(status_code=400, detail={"error": "raw_preparation_coordinates_invalid"})
    project, session, study_id, run_id, job_id = (body[key].strip() for key in ("project_id", "session_id", "study_context_id", "run_id", "job_id"))
    try:
        owner = get_pi_copilot_service()
        owner.host_action_session(session, project_id=project, study_context_id=study_id)
        pending, _ = agent_pipeline_runs.raw_preparation_review_owner(run_id, study_id)
        root = Path(pending.run_dir)
        if not root.is_absolute() or ".." in root.parts:
            raise ValueError("raw_preparation_delivery_root_invalid")
        with AnchoredDirectory.open(root) as directory:
            checkpoint = RawPreparationCheckpoint.model_validate_json(directory.read_bytes("raw_preparation_checkpoint.json", max_bytes=1024 * 1024))
            names = os.listdir(root)
            if len(names) > 10000:
                raise ValueError("raw_preparation_delivery_roster_too_large")
            directory.assert_still_selected()
        scope = checkpoint.request.payload.get("raw_preparation_scope")
        if not isinstance(scope, dict) or scope.get("adapter_id") != "registered-csv-projection/1":
            raise ValueError("raw_preparation_delivery_scope_invalid")
        candidates = []
        for name in names:
            if not re.fullmatch(r"reviewed-csv-projection-[a-z0-9_]{8}", name):
                continue
            candidate = root / name
            try:
                with AnchoredDirectory.open(candidate) as directory:
                    binding = RawPreparationHostBinding.model_validate_json(directory.read_bytes("delivery-binding.json", max_bytes=8192))
                    directory.assert_still_selected()
                if (binding.project_id, binding.session_id, binding.study_context_id, binding.run_id) != (project, session, study_id, run_id):
                    continue
                receipt = verify_consumed_host_review(checkpoint=checkpoint, binding=binding, scope=scope)
                if receipt.get("job_id") != job_id:
                    continue
                action = owner.host_action_child_job(session, project_id=project, action_key=receipt["decision_key"])
                if not action or action.get("child_job_id") != job_id:
                    continue
                study = study_contexts.get_context(study_id)
                if not study or study_contexts.scientific_configuration_sha256(study) != receipt.get("scientific_configuration_sha256"):
                    continue
                data = read_verified_projection(root=candidate, checkpoint_sha256=checkpoint.checkpoint_sha256,
                                                binding=binding, scope=scope)
                candidates.append(data)
            except (AuthorityFilesystemError, OSError, ValueError, TypeError, KeyError, ValidationError):
                continue
        if len(candidates) != 1:
            raise ValueError("raw_preparation_delivery_unavailable")
    except (PiCopilotError, AuthorityFilesystemError, OSError, ValueError, TypeError, KeyError, ValidationError) as exc:
        raise HTTPException(status_code=404, detail={"error": "raw_preparation_delivery_unavailable"}) from exc
    return Response(content=candidates[0], media_type="text/csv", headers={
        "Content-Disposition": 'attachment; filename="single-table-projection.csv"',
        "Cache-Control": "private, no-store", "Pragma": "no-cache", "X-Content-Type-Options": "nosniff",
        "X-EasyICU-Artifact-Scope": "single-table-preparation; cohort-incomplete; analysis-not-authorized"})


@control_router.post("/api/jobs/agent-run-review")
def jobs_agent_run_review(body: Dict[str, Any], request: Request) -> dict:
    """HTTP adapter that resolves only this browser's account authority."""

    host_action = _host_action(body)
    if body.get("confirm_recommended_default") is True and host_action is None:
        raise HTTPException(
            status_code=409, detail={"error": "host_action_request_mismatch", "field": "host_action"},
        )
    if host_action is not None:
        try:
            host_action_jobs.check_review_request(host_action, body)
        except host_action_jobs.HostActionJobError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    run_id = str(body.get("run_id") or "").strip()
    pending = agent_pipeline_runs.pending_review(run_id) if run_id else None
    account_environment: Optional[Mapping[str, str]] = None
    if pending and provider_adapter.is_user_account_provider(
        str(pending.get("provider") or "")
    ):
        try:
            account_environment = _account_environment(request, host_action, body)
        except codex_account_sessions.CodexAccountSessionError as exc:
            raise HTTPException(
                status_code=400,
                detail=codex_account_sessions.error_detail(exc.code),
            ) from exc

    def submit() -> dict:
        return submit_agent_run_review(
            body,
            account_environment=account_environment,
        )

    if host_action is None:
        return submit()
    return _submit_host_decision(
        host_action,
        body,
        submit,
        review_decision=str(body.get("decision") or "").strip().lower(),
    )


def submit_agent_run_review(
    body: Dict[str, Any],
    *,
    account_environment: Optional[Mapping[str, str]] = None,
) -> dict:
    """Resume one same-process digest-bound Research Agent plan review."""

    run_id = str(body.get("run_id") or "").strip()
    study_context_id = str(body.get("study_context_id") or "").strip()
    decision = str(body.get("decision") or "").strip().lower()
    confirm_recommended_default = body.get("confirm_recommended_default") is True
    if not run_id or not study_context_id:
        raise HTTPException(
            status_code=400,
            detail={"error": "research_pipeline_review_coordinates_required"},
        )
    if decision not in {"approved", "rejected"}:
        raise HTTPException(
            status_code=400,
            detail={"error": "research_pipeline_review_decision_invalid"},
        )
    if not body_bool(body, "external_llm_opt_in"):
        raise HTTPException(
            status_code=400,
            detail={"error": "research_pipeline_review_external_opt_in_required"},
        )
    if not bool(settings_store.load_settings().get("ai_enabled")):
        raise HTTPException(
            status_code=400,
            detail={"error": "ai_not_enabled"},
        )
    pending = agent_pipeline_runs.pending_review(run_id)
    if not pending:
        raise HTTPException(
            status_code=409,
            detail={"error": "research_pipeline_review_not_resumable"},
        )
    if pending.get("study_id") != study_context_id:
        raise HTTPException(
            status_code=409,
            detail={"error": "research_pipeline_review_study_mismatch"},
        )
    if not pending.get("resumable_here"):
        raise HTTPException(
            status_code=409,
            detail={"error": "research_pipeline_review_not_resumable_here"},
        )
    if confirm_recommended_default and (decision != "approved" or not pending.get("exhausted_plan_review")):
        raise HTTPException(
            status_code=409, detail={"error": "research_pipeline_review_decision_invalid"},
        )
    if decision == "approved" and pending.get("budget_mode") == "planner_canary":
        raise HTTPException(
            status_code=409,
            detail={"error": "research_pipeline_planner_canary_execution_blocked"},
        )
    if decision == "approved" and not plan_approval_allowed(pending):
        # Name the blockers the researcher has to clear. A bare 409 here is a
        # dead end: the plan looks approvable in the conversation and the only
        # signal is a refusal with no owner and no remediation coordinate.
        review = pending.get("scientific_plan_review")
        review = review if isinstance(review, Mapping) else {}
        blocking_codes = [
            str(finding.get("code") or "")
            for finding in (review.get("findings") or [])
            if isinstance(finding, Mapping) and finding.get("severity") == "blocker"
        ]
        raise HTTPException(
            status_code=409,
            detail={
                "error": "scientific_plan_review_changes_required",
                "blocking_codes": [code for code in blocking_codes if code],
                "scientific_plan_review_status": review.get("status"),
            },
        )
    pending_provider = str(pending.get("provider") or "")
    if (
        provider_adapter.is_user_account_provider(pending_provider)
        and account_environment is None
    ):
        raise HTTPException(
            status_code=400,
            detail={"error": "codex_auth_login_required"},
        )
    provider_environment = {} if pending.get("is_append_run") else _provider_environment_for_agent_run(
        credential_source=str(
            pending.get("credential_source") or "scientific_provider"
        ),
        engine="research_agent_pipeline",
        run_type="full",
        external_llm_opt_in=True,
        llm_provider=pending_provider,
        account_environment=account_environment,
    )
    try:
        study_context = context_store.get_context(study_context_id)
    except context_store.StudyContextError as exc:
        raise HTTPException(status_code=400, detail=exc.detail) from exc
    if study_context is None:
        raise HTTPException(
            status_code=400,
            detail={"error": "study_context_not_found"},
        )
    current_scientific_digest = context_store.scientific_configuration_sha256(
        study_context
    )
    if not pending.get("is_append_run") and pending.get("scientific_configuration_sha256") != current_scientific_digest:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "research_pipeline_review_configuration_superseded",
                "run_id": run_id,
            },
        )
    start_gate = threading.Event()
    start_abort: Dict[str, Any] = {}

    def runner(job: Any) -> dict:
        start_gate.wait()
        if start_abort:
            raise RuntimeError(
                "agent_review_start_blocked:"
                + str(start_abort.get("error") or "study_context_sync_failed")
            )
        result: Dict[str, Any] | None = None
        terminal_stage = "agent_failed"
        try:
            result = agent_pipeline_runs.resume_research_pipeline(
                run_id=run_id,
                study_context_id=study_context_id,
                decision=decision,
                reviewer=agent_pipeline_runs.server_reviewer_identity(),
                note=str(body.get("note") or ""),
                job=job,
                current_study_context=study_context,
                provider_environment=provider_environment,
                require_recorded_decision=bool(pending.get("is_append_run") and decision == "approved"),
                **({"confirm_recommended_default": True} if confirm_recommended_default else {}),
            )
            terminal_stage = (
                "review_blocked"
                if (result.get("gate") or {}).get("status") == "blocked"
                else "review"
            )
            return result
        finally:
            try:
                cleanup = context_store.clear_active_job_if(
                    study_context_id,
                    job.id,
                    current_stage=terminal_stage,
                    last_route="agent",
                )
                if isinstance(result, dict):
                    result["study_context_revision"] = int(
                        cleanup["context"].get("revision") or 0
                    )
            except Exception:
                pass

    from easyicu.webserver.durable_research import current_service
    from easyicu.webserver.research_auto_resume import prepare_descriptor
    from easyicu.webserver.jobs import JobCapacityError

    durable = current_service() if decision == "approved" else None
    if durable is None:
        job = submit_job("agent-run", runner)
    else:
        try:
            descriptor = prepare_descriptor(
                study=study_context,
                project_root=str(research_pipeline_workspace().project_root(study_context_id)),
                credential_source=str(pending.get("credential_source") or ""),
                budget_mode=str(pending.get("budget_mode") or ""),
                external_llm_opt_in=True,
                execution_resume_source_run_id=run_id,
            )
            job = durable.reserve(descriptor)
        except JobCapacityError as exc:
            raise HTTPException(status_code=429, detail={"error": "job_capacity_exceeded",
                                "running": exc.running, "max_running": exc.max_running}) from exc
    synced_context = None
    try:
        synced_context = context_store.handoff_context(
            study_context_id,
            current_stage="analyze",
            last_route="agent",
            active_job_id=job.id,
            expected_revision=int(study_context.get("revision") or 0),
        )
        if pending.get("is_append_run") and decision == "approved":
            from easyicu.webserver.research_append_dispatch import stage_append_approval

            stage_append_approval(run_id=run_id, study=study_context,
                                  reviewer=agent_pipeline_runs.server_reviewer_identity(),
                                  note=str(body.get("note") or ""))
        if durable is not None:
            durable.activate(job.id, runner)
    except context_store.StudyContextError as exc:
        start_abort.update(exc.detail)
    except Exception as exc:
        start_abort.update(
            {
                "error": "study_context_active_job_sync_failed",
                "reason": type(exc).__name__,
            }
        )
    finally:
        start_gate.set()
        if durable is not None and start_abort:
            durable.abandon(job.id)
    if start_abort:
        error = str(start_abort.get("error") or "study_context_sync_failed")
        raise HTTPException(
            status_code=409 if error.startswith("study_context_revision_") else 500,
            detail={**start_abort, "job_id": job.id, "job_started": False},
        )
    return {
        "job_id": job.id,
        "kind": job.kind,
        "status": job.status,
        "engine": "research_agent_pipeline",
        "review_run_id": run_id,
        "study_context_id": study_context_id,
        "study_context_revision": int(synced_context.get("revision") or 0),
    }


def _validate_agent_project_seed_for_run(
    project_seed_dir: str, export_path: str
) -> Dict[str, Any]:
    """Fail closed when an Idea-derived Agent seed is not ready to run."""
    from easyicu.webserver.hosted import require_instance_path

    seed_path = Path(project_seed_dir).expanduser() / "project_seed.json"
    require_instance_path(seed_path)
    try:
        seed = json.loads(seed_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {
            "ok": False,
            "error": "agent_project_seed_not_found",
            "project_seed_dir": project_seed_dir,
        }
    except json.JSONDecodeError:
        return {
            "ok": False,
            "error": "agent_project_seed_invalid_json",
            "project_seed_dir": project_seed_dir,
        }
    except (OSError, UnicodeDecodeError):
        # NotADirectoryError/IsADirectoryError/PermissionError/bad encoding:
        # keep the structured seed-error contract instead of raising a 500.
        return {
            "ok": False,
            "error": "agent_project_seed_unreadable",
            "project_seed_dir": project_seed_dir,
        }

    gate = seed.get("execution_gate") or {}
    if _idea_seed_requires_gate(seed) and not gate:
        return {
            "ok": False,
            "error": "agent_project_execution_gate_missing",
            "blockers": [
                "refresh Agent project from Idea Mining so preflight checks are available"
            ],
            "blocker_codes": ["seed_gate_missing"],
        }
    blockers = [str(item) for item in gate.get("blockers") or [] if item]
    if gate and not gate.get("agent_run_ready_after_human_confirmation"):
        return {
            "ok": False,
            "error": "agent_project_execution_gate_blocked",
            "blockers": blockers,
            # Seeds written before mining.py emitted codes carry only the
            # sentence; recover the code by exact lookup rather than letting
            # the UI regex-match prose to guess what to tell the user.
            "blocker_codes": _blocker_codes(gate, blockers),
            "execution_gate": gate,
        }

    contract = seed.get("active_export_contract") or {}
    if contract.get("demo_like"):
        return {
            "ok": False,
            "error": "agent_project_demo_export_blocked",
            "blockers": ["prepare or select a real EasyICU export"],
            "blocker_codes": ["export_not_real"],
            "active_export_contract": contract,
        }
    contract_status = str(contract.get("status") or "").lower()
    if contract_status and contract_status != "ready":
        return {
            "ok": False,
            "error": "agent_project_export_contract_not_ready",
            "blockers": ["re-extract or confirm missing required concepts"],
            "blocker_codes": ["required_concepts_missing"],
            "active_export_contract": contract,
        }

    expected_hash = str(contract.get("path_hash") or "")
    if expected_hash:
        active_hash = hashlib.sha256(
            str(export_path or "").encode("utf-8")
        ).hexdigest()[:16]
        if active_hash != expected_hash:
            return {
                "ok": False,
                "error": "agent_project_active_export_changed",
                "blockers": ["select the same active export used by Idea Mining"],
                "blocker_codes": ["active_export_changed"],
                "expected_path_hash": expected_hash,
                "active_path_hash": active_hash,
            }
    return {"ok": True}


def _blocker_codes(gate: Dict[str, Any], blockers: List[str]) -> List[str]:
    """Prefer the gate's own codes; recover legacy seeds by exact sentence."""
    codes = [str(code) for code in gate.get("blocker_codes") or [] if code]
    if codes:
        return codes
    legacy = {text: code for code, text in EXECUTION_GATE_BLOCKERS.items()}
    # An unrecognised sentence stays unrecognised. Guessing a remedy from
    # prose is how the UI ended up regex-matching English to decide what to
    # tell a clinician to do next.
    return [legacy[text] for text in blockers if text in legacy]


def _idea_seed_requires_gate(seed: Dict[str, Any]) -> bool:
    return bool(
        seed.get("source_run_id")
        or seed.get("source_idea_id")
        or seed.get("status") == "seeded_from_idea"
    )


def _agent_seed_run_root(project_seed_dir: str) -> str | None:
    if not project_seed_dir:
        return None
    return str(Path(project_seed_dir).expanduser() / "runs")


@control_router.get("/api/agent-runs/codex-auth/status")
def get_agent_run_codex_auth_status(request: Request) -> dict:
    """Return only this browser session's sanitized ChatGPT auth state."""

    return {"ok": True, "auth": codex_account_sessions.status(request)}


@control_router.post("/api/agent-runs/codex-auth/login")
def post_agent_run_codex_auth_login(
    request: Request,
    response: Response,
) -> dict:
    """Start official Codex-managed ChatGPT device authentication."""

    try:
        return codex_account_sessions.start_login(request, response)
    except codex_account_sessions.CodexAccountSessionError as exc:
        raise HTTPException(status_code=400, detail=codex_account_sessions.error_detail(exc.code)) from exc


@control_router.post("/api/agent-runs/codex-auth/cancel")
def post_agent_run_codex_auth_cancel(request: Request) -> dict:
    try:
        return codex_account_sessions.cancel_login(request)
    except codex_account_sessions.CodexAccountSessionError as exc:
        raise HTTPException(status_code=400, detail=codex_account_sessions.error_detail(exc.code)) from exc


@control_router.post("/api/agent-runs/codex-auth/logout")
def post_agent_run_codex_auth_logout(request: Request) -> dict:
    try:
        return codex_account_sessions.logout(request)
    except codex_account_sessions.CodexAccountSessionError as exc:
        raise HTTPException(status_code=400, detail=codex_account_sessions.error_detail(exc.code)) from exc


@control_router.get("/api/agent-runs/provider-status")
def get_agent_run_provider_status(
    request: Request,
    provider: str = "openai",
) -> dict:
    """Return sanitized external-provider readiness for UI controls.

    This endpoint never constructs a model client and never returns credential
    values. It only reports whether the expected environment variables are
    present and whether global AI opt-in is enabled.
    """
    settings = settings_store.load_settings()
    environment = None
    auth_status = None
    if provider_adapter.is_user_account_provider(provider):
        auth_status = codex_account_sessions.status(request)
        if auth_status.get("authentication_verified"):
            try:
                environment = codex_account_sessions.environment_for_request(request)
            except codex_account_sessions.CodexAccountSessionError:
                environment = None
    readiness = provider_adapter.provider_readiness(
        provider,
        ai_enabled=bool(settings.get("ai_enabled")),
        environ=environment,
    )
    if auth_status is not None:
        readiness.update(
            {
                key: auth_status.get(key)
                for key in (
                    "authentication_mode",
                    "authentication_verified",
                    "account_session_present",
                    "account_session_status",
                    "plan_type",
                    "account_label",
                )
            }
        )
        readiness["ready"] = bool(
            readiness.get("ready") and auth_status.get("authentication_verified")
        )
    return {
        "ok": True,
        "provider_status": readiness,
    }


@control_router.post("/api/agent-runs/provider-config")
def post_agent_run_provider_config(body: Dict[str, Any]) -> dict:
    """Persist a private provider config without returning secrets."""
    provider = str(body.get("provider") or "openai")
    enable_ai = body_bool(body, "enable_ai")
    try:
        meta = provider_adapter.write_provider_config(
            provider,
            api_key=str(body.get("api_key") or ""),
            base_url=str(body.get("base_url") or ""),
            model=str(body.get("model") or ""),
            max_tokens=str(body.get("max_tokens") or ""),
            json_format_style=str(body.get("json_format_style") or ""),
            force=True,
        )
    except provider_adapter.ProviderAdapterError as exc:
        raise HTTPException(status_code=400, detail=exc.detail) from exc

    # Fail closed: writing provider credentials must not silently flip the
    # global AI opt-in — only an explicit enable_ai=true may enable it.
    settings = settings_store.update_settings({"ai_enabled": enable_ai})
    return {
        **meta,
        "settings": {**settings, "about": settings_store.about()},
        "provider_status": provider_adapter.provider_readiness(
            provider,
            ai_enabled=bool(settings.get("ai_enabled")),
        ),
        "secrets_returned": False,
    }


def _run_coordinate(body: Mapping[str, Any]) -> tuple[str, str]:
    """The run directory a request names, and the ref it was named by.

    The conversation names a run by the opaque ``run_ref`` its history
    listing issued (``run_refs``) and never sees the directory; a
    ``project_dir`` is the classic workspace's local coordinate.
    """

    ref = str(body.get("run_ref") or "").strip()
    if not ref:
        return str(body.get("project_dir") or ""), ""
    project_dir = run_refs.resolve(ref)
    if project_dir is None:
        raise HTTPException(
            status_code=404, detail={"ok": False, "error": "run_ref_unknown"}
        )
    return project_dir, ref


def _addressed(result: Mapping[str, Any], ref: str) -> Dict[str, Any]:
    return run_refs.path_free_result(result, ref) if ref else dict(result)


@control_router.post("/api/agent-runs/review")
def post_agent_run_review(body: Dict[str, Any]) -> dict:
    """Read a bounded local artifact bundle for human review."""
    project_dir, ref = _run_coordinate(body)
    result = agent_runs.read_run_review(project_dir)
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=_addressed(result, ref))
    return _addressed(result, ref)


@control_router.post("/api/agent-runs/scientific-review")
def post_agent_run_scientific_review(body: Dict[str, Any]) -> dict:
    """Read one bounded review page using the same run coordinate as review."""
    from easyicu.webserver.scientific_review import read_scientific_review

    project_dir, ref = _run_coordinate(body)
    result = read_scientific_review(project_dir, offset=body.get("offset", 0), limit=body.get("limit", 50))
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=_addressed(result, ref))
    return _addressed(result, ref)


@control_router.post("/api/agent-runs/signoff")
def post_agent_run_signoff(body: Dict[str, Any]) -> dict:
    """Write a local human signoff artifact without unlocking the draft."""
    project_dir, ref = _run_coordinate(body)
    result = agent_runs.create_human_signoff(
        project_dir,
        reviewer=agent_pipeline_runs.server_reviewer_identity(),
        confirmations=(
            body.get("confirmations")
            if isinstance(body.get("confirmations"), list)
            else []
        ),
        note=body.get("note"),
    )
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=_addressed(result, ref))
    return _addressed(result, ref)


@control_router.post("/api/agent-runs/history")
def post_agent_run_history(body: Dict[str, Any]) -> dict:
    """List local agent run directories by reading bounded artifacts only."""
    # Idea-seeded projects store runs under <seed>/runs (see jobs_agent_run);
    # derive the same root here so their history survives a reload.
    seed_dir = str(
        body.get("project_seed_dir") or body.get("project_seed_path") or ""
    ).strip()
    study_id = str(body.get("study_id") or "").strip() or None
    limit = body_int(body, "limit", 50, min_value=1, max_value=200)
    explicit_root = body.get("project_root") or _agent_seed_run_root(seed_dir)
    # The conversation's run files ask for rows that name each run by an
    # opaque ref; the directories stay on the server (``run_refs``).
    path_free = body.get("path_free") is True
    if explicit_root:
        history = agent_runs.list_run_history(
            study_id=study_id,
            project_root=explicit_root,
            limit=limit,
        )
        return _path_free_history(history) if path_free else history

    histories = [
        agent_runs.list_run_history(study_id=study_id, limit=200),
    ]
    if study_id:
        pipeline_root = research_pipeline_workspace().existing_project_root(study_id)
        if pipeline_root is not None:
            histories.append(
                agent_runs.list_run_history(
                    study_id=study_id,
                    project_root=str(pipeline_root),
                    limit=200,
                )
            )

    rows_by_dir: Dict[str, Dict[str, Any]] = {}
    for history in histories:
        for row in history.get("runs", []):
            project_dir = str(row.get("project_dir") or "")
            if project_dir:
                rows_by_dir[project_dir] = row
    rows = sorted(
        rows_by_dir.values(),
        key=lambda row: row.get("updated_at_epoch") or 0,
        reverse=True,
    )
    merged = {
        "ok": True,
        "project_root": str(state_paths.projects_root().resolve()),
        "project_roots": [history.get("project_root") for history in histories],
        "study_id": study_id,
        "runs": rows[:limit],
        "count": len(rows),
    }
    return _path_free_history(merged) if path_free else merged


def _path_free_history(history: Mapping[str, Any]) -> Dict[str, Any]:
    rows = [run_refs.path_free_row(row) for row in history.get("runs") or []]
    public = {
        key: value for key, value in history.items() if key not in run_refs.PATH_FIELDS
    }
    public["runs"] = [row for row in rows if row is not None]
    return public


@artifact_router.post("/api/agent-runs/artifact")
def post_agent_run_artifact(body: Dict[str, Any]) -> dict:
    """Return a bounded JSON viewer payload for one whitelisted artifact."""
    project_dir, ref = _run_coordinate(body)
    result = agent_runs.read_run_artifact(
        project_dir,
        str(body.get("artifact") or body.get("name") or ""),
    )
    if not result.get("ok"):
        status_code = 409 if result.get("error") == "artifact_privacy_scan_failed" else 400
        raise HTTPException(status_code=status_code, detail=_addressed(result, ref))
    return _addressed(result, ref)


@artifact_router.post("/api/agent-runs/download-artifact")
def post_agent_run_download_artifact(body: Dict[str, Any]) -> Response:
    """Download one allowed run artifact or registry-validated aggregate figure."""
    project_dir, ref = _run_coordinate(body)
    if "figure_export" in body:
        result = agent_runs.read_run_artifact_bytes(
            project_dir, "", figure_export=body["figure_export"],
        )
    else:
        result = agent_runs.read_run_artifact_bytes(
            project_dir,
            str(body.get("artifact") or body.get("name") or ""),
        )
    if not result.get("ok"):
        status_code = 409 if result.get("error") == "artifact_privacy_scan_failed" else 400
        raise HTTPException(status_code=status_code, detail=_addressed(result, ref))
    filename = str(result.get("name") or "artifact.json").replace('"', "")
    return Response(
        content=result["content"],
        media_type=str(result.get("media_type") or "application/octet-stream"),
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@artifact_router.post("/api/agent-runs/download-bundle")
def post_agent_run_download_bundle(body: Dict[str, Any]) -> Response:
    """Download a zip bundle of whitelisted artifacts for one local run."""
    project_dir, ref = _run_coordinate(body)
    result = agent_runs.build_run_bundle(project_dir)
    if not result.get("ok"):
        status_code = 409 if result.get("error") == "artifact_privacy_scan_failed" else 400
        raise HTTPException(status_code=status_code, detail=_addressed(result, ref))
    filename = str(result.get("name") or "agent_run_artifacts.zip").replace('"', "")
    return Response(
        content=result["content"],
        media_type=str(result.get("media_type") or "application/zip"),
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


__all__ = ["artifact_router", "control_router"]
