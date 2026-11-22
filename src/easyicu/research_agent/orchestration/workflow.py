"""Explicit state-machine orchestration for the research-agent pipeline.

This module owns the one production phase dispatcher:
``plan → human review → execute → write → finalise``. EasyICU receipts,
capsules, evidence and checkpoints remain the sole scientific and replay
authority.

Why this design:

* The workflow receives **invoker callables** rather than raw kwargs. The
  pipeline closes over its prelude locals (audit logger, progress
  emitter, run dir, etc.) when constructing these callables, so the
  workflow itself stays free of pipeline-specific argument plumbing.
* Phase handoffs retain their real ``PlanPhaseResult`` /
  ``ExecutePhaseResult`` / ``WritePhaseResult`` contracts. There is no
  second shadow state or process-local lookup table pretending to be a
  durable checkpoint.
* Aborts during planning return directly without running
  execute/write/finalise. The pipeline's own ``_finalise_aborted`` has
  already been called inside ``_run_plan_phase`` in that branch.

This deliberately chooses an explicit state machine over a half-adopted graph
framework. A pause is cross-process only when the pipeline has written and
verified the complete typed phase handoff; legacy/test pauses remain honestly
``same_process``.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any,
    Callable,
    Literal,
    NotRequired,
    Optional,
    Protocol,
    TypedDict,
    TypeVar,
    Union,
    runtime_checkable,
)

from pydantic import BaseModel, ConfigDict, Field

from ..authority.plan_lifecycle import load_approved_executable_plan
from ..authority.plan_review import (
    HumanReviewDecision, HumanReviewRequest, PlanReviewAuthority, ReviewExecutionAuthority,
)
from ..canonical_json import canonical_sha256
from ..contracts.product_files import neutral_delivery_kinds
from ..contracts.runtime import (
    ExecutePhaseResult,
    PlanPhaseResult,
    WritePhaseResult,
)
from ..planning.approval_stops import DELIVERY_APPROVAL_STOPS, delivery_approval_stop, judged_on_plan_under_review
from ..planning.question_quote import normalize_question_quote
from ..providers.structured_retry import automatic_retry_limit
from ..schema import AnalysisPlan, PipelineResult


__all__ = [
    "HUMAN_REVIEW_FINDING_REASONS",
    "HUMAN_REVIEW_RESUME_SCOPE",
    "DURABLE_HUMAN_REVIEW_RESUME_SCOPE",
    "HumanReviewAuthorityError",
    "HumanReviewDecision",
    "HumanReviewPending",
    "PlannerDesignCanaryComplete",
    "HumanReviewRejected",
    "HumanReviewRequest",
    "HumanReviewStateDrift",
    "OrchestrationRuntimeReceipt",
    "PipelineRunOutcome",
    "PipelineWorkflow",
    "WorkflowEngine",
    "WorkflowCompleted",
    "WorkflowPaused",
    "build_pipeline_workflow",
    "human_review_requests_for_plan",
    "orchestration_runtime_receipt",
    "PLAN_REPAIR_LIMIT",
    "PlanRepairReceipt",
    "check_plan_requirements_for_repair",
    "plan_repair_receipt",
    "planning_repair_prompt",
    "run_plan_with_repairs",
]


#: What a caller may assume about resuming a paused run.
#:
#: ``same_process`` is the honest label for what exists today. The plan handoff
#: contains a live ``EvidenceStore``, provider resolver and run-scoped services.
#: Those objects have no complete artifact-rehydration contract, so a new
#: process cannot reconstruct the paused workflow from a run id alone.
#:
#: This is a declared property of the pause rather than a docstring so an
#: operator UI can read it and decline to present the run as durably
#: resumable. Making it durable requires reconstructible phase handoffs.
HUMAN_REVIEW_RESUME_SCOPE = "same_process"
DURABLE_HUMAN_REVIEW_RESUME_SCOPE = "durable_checkpoint"


class HumanReviewAuthorityError(RuntimeError):
    """Raised when a review request cannot be bound to the state it approves.

    Distinct from a validation error: nothing about the plan is wrong. The run
    simply cannot prove *what* a reviewer would be signing, and an approval
    that binds nothing would cover anything.
    """


class HumanReviewStateDrift(RuntimeError):
    """Raised when what was approved is no longer what would execute.

    A decision's ``authority_sha256`` proves it answers *the request that was
    made*. It cannot prove the run still holds the plan that request described:
    the plan handoff is a live mutable object held across the pause, so
    anything that touched it while the operator was deciding would execute
    under a signature that never covered it. Resume therefore re-derives the
    authority from the live handoff and refuses when it no longer matches.

    Distinct from :class:`HumanReviewAuthorityError`, which means the run
    cannot *tell* what is bound (transient, still resumable). Drift is a
    definitive integrity violation and terminalizes the run.
    """


class HumanReviewRejected(RuntimeError):
    """Terminal operator rejection of one or more paused review requests."""

    def __init__(self, review_ids: Sequence[str]) -> None:
        self.review_ids = tuple(str(item) for item in review_ids)
        super().__init__(
            "human review rejected request(s): " + ", ".join(self.review_ids)
        )


def _review_digest(payload: Mapping[str, Any]) -> str:
    """Hash a JSON-compatible review payload with the shared canonical owner."""

    return canonical_sha256(dict(payload))


class HumanReviewPending(BaseModel):
    """What :meth:`ResearchAgentPipeline.run` returns when the run paused.

    A paused run has *no* ``PipelineResult`` — the workflow stopped before
    execution and nothing downstream has run. Returning a typed object makes
    the pause a supported outcome instead of an absent-result error.

    ``thread_id`` is the resume coordinate: pass it (or the whole object) back
    to :meth:`ResearchAgentPipeline.resume_human_review` together with one
    decision per request.

    ``resume_scope`` states the boundary explicitly rather than leaving a
    caller to discover it: see :data:`HUMAN_REVIEW_RESUME_SCOPE`. A UI that
    hands the pause to a different worker, or persists it across a restart,
    must read this field and refuse rather than find out at resume time.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["easyicu.human_review_pending/3"] = (
        "easyicu.human_review_pending/3"
    )
    run_id: str
    thread_id: str
    run_dir: str
    requests: tuple[HumanReviewRequest, ...]
    #: Literal, not a free string: widening it is a deliberate edit here, not
    #: something a caller can assert by passing a different value.
    resume_scope: Literal["same_process", "durable_checkpoint"] = (
        HUMAN_REVIEW_RESUME_SCOPE
    )
    #: The process that can answer this pause. A caller comparing it to its own
    #: pid knows before prompting a human whether the answer can be delivered.
    resume_pid: Optional[int] = Field(default_factory=os.getpid)

    @property
    def review_ids(self) -> tuple[str, ...]:
        return tuple(item.review_id for item in self.requests)

    @property
    def resumable_here(self) -> bool:
        """True when this process is the one that can accept the decisions."""

        return self.resume_scope == DURABLE_HUMAN_REVIEW_RESUME_SCOPE or (
            self.resume_pid == os.getpid()
        )


class PlannerDesignCanaryComplete(BaseModel):
    """Terminal outline-only result; it is neither a plan nor an execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["easyicu.planner_design_canary_complete/1"] = (
        "easyicu.planner_design_canary_complete/1"
    )
    run_id: str
    run_dir: str
    receipt_path: str
    receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: Literal["design_outline_complete"] = "design_outline_complete"
    reason_code: Literal["progressive_design_canary_complete"] = (
        "progressive_design_canary_complete"
    )
    claim_ceiling: Literal["analysis_only"] = "analysis_only"
    paper_authority: Literal[False] = False
    candidate_design_count: int = Field(ge=2, le=4)
    selected_design_count: Literal[1] = 1
    rejected_design_count: int = Field(ge=1, le=3)
    selected_literature_dimension_count: int = Field(ge=0, le=7)
    provider_calls: int = Field(ge=0)
    reported_tokens: int = Field(ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)


#: What :meth:`ResearchAgentPipeline.run` and its wrappers actually return.
#:
#: Annotating those entry points as ``PipelineResult`` alone was a promise the
#: pipeline does not keep: a run that stops for review returns
#: :class:`HumanReviewPending` instead, and nothing downstream of the pause has
#: produced a result to return. A caller typed against the narrower annotation
#: reads ``.manuscript`` off the pause and fails at runtime with an attribute
#: error rather than being told at the type level to handle the pause.
PipelineRunOutcome = Union[
    PipelineResult,
    HumanReviewPending,
    PlannerDesignCanaryComplete,
]


#: Plan-phase finding reasons that must not be walked past unattended, mapped
#: to the review kind they raise. Keyed on the typed ``detail["reason"]`` rather
#: than on message text so a reworded finding cannot silently drop out of the
#: gate. A finding may also opt in directly with
#: ``detail["human_review_required"] = True``.
HUMAN_REVIEW_FINDING_REASONS: Mapping[str, str] = {
    "capability_review_required": "capability_request",
    "raw_ehr_provenance_unavailable": "protocol_claim",
    "plan_scientific_changes_required": "scientific_stop",
    "resume_scientific_migration_requires_review": "scientific_stop",
    "scientific_stop": "scientific_stop",
}


def _plan_authority_payload(
    plan: Any,
    evidence: Any,
    execution_authority: ReviewExecutionAuthority | Mapping[str, Any] | None,
) -> dict[str, Any]:
    """The plan state a reviewer's signature is a signature *of*.

    The nested :class:`PlanReviewAuthority` owns the complete typed plan rather
    than a hand-maintained subset.  Compatibility fields remain at the top
    level for existing clients, but they are derived from the same validated
    packet and are not the security boundary.
    """

    digests: dict[str, str] = {}
    if evidence is not None:
        try:
            verified_records = getattr(evidence, "verified_records", None)
            records = (
                verified_records()
                if callable(verified_records)
                else evidence.records()
            )
            for record in records:
                digests[str(record.evidence_id)] = str(record.sha256)
        except Exception as exc:  # noqa: BLE001 - re-raised as a typed blocker
            # Swallowing this produced an approval request whose authority
            # digest bound *no evidence at all*, which is exactly the state a
            # signature is supposed to be a signature of. A reviewer would then
            # be approving a plan the run cannot show them. Fail closed: no
            # readable evidence, no review request.
            raise HumanReviewAuthorityError(
                "cannot build a human-review authority digest: the evidence "
                f"store is unreadable ({exc}). An approval that binds no "
                "evidence would cover any plan, so the review is not offered."
            ) from exc
    try:
        authority = PlanReviewAuthority.create(
            plan=plan,
            evidence_sha256=digests,
            execution=execution_authority,
        )
    except Exception as exc:  # noqa: BLE001 - translated into a control-plane block
        raise HumanReviewAuthorityError(
            "cannot build a human-review authority digest from a complete "
            f"typed analysis plan ({exc}). A partial plan must not be approved."
        ) from exc

    plan_payload = authority.plan_payload
    return {
        "plan_revision": plan_payload["revision"],
        "plan_step_ids": [
            str(step["step_id"]) for step in plan_payload.get("steps", ())
        ],
        "plan_evidence_sha256": dict(authority.evidence_sha256),
        "plan_review_authority": authority.model_dump(mode="json"),
    }


def _shared_plan_authority(
    requests: Sequence[HumanReviewRequest],
) -> Optional[dict[str, Any]]:
    """Return the one plan-authority packet every request in a pause shares.

    ``_plan_authority_payload`` is computed once per pause and spread into
    every request's payload, so any single request carries the whole approved
    plan. Reading it back is how resume compares what was approved with what
    the run currently holds.
    """

    return _shared_plan_authority_payload(
        {"payload": request.payload} for request in requests
    )


def _shared_plan_authority_payload(
    records: Iterable[Mapping[str, Any]],
) -> Optional[dict[str, Any]]:
    """Same lookup over serialized request records rather than live models.

    Resume reads the *approved* authority out of its private snapshot, which
    holds plain dicts, and the *live* one out of the current requests. Both go
    through this so the two sides cannot drift apart in how they are read.
    """

    for record in records:
        payload = record.get("payload")
        if not isinstance(payload, Mapping):
            continue
        authority = payload.get("plan_review_authority")
        if isinstance(authority, Mapping):
            return dict(authority)
    return None


def human_review_requests_for_plan(
    *,
    findings: Sequence[Any],
    plan: Any = None,
    evidence: Any = None,
    execution_authority: ReviewExecutionAuthority | Mapping[str, Any] | None = None,
    require_plan_review: bool = False,
    question: str | None = None,
    article_allowed: bool = True,
) -> tuple[HumanReviewRequest, ...]:
    """Derive the review requests a completed plan phase implies.

    Deliberately derived from *typed finding state* rather than from a caller
    flag: the point of the gate is that the run itself decides when a human is
    required, so an operator cannot disable it by not asking for it.

    ``evidence`` binds the approval to the artefacts the plan rests on. Passing
    it is what makes the authority digest change when the underlying evidence
    changes, so a stale approval cannot be replayed onto revised work.
    """

    root = getattr(evidence, "root", None)
    if isinstance(plan, AnalysisPlan) and root is not None:
        # The requests offer this plan, which the pipeline shaped after the
        # plan phase judged its stops: they are judged again on it.
        findings = judged_on_plan_under_review(
            findings or (), plan=plan, run_dir=Path(root), question=question,
        )
    delivery_stop = (
        delivery_approval_stop(plan, article_allowed=article_allowed)
        if isinstance(plan, AnalysisPlan) else None
    )
    if delivery_stop is not None:
        delivery_reason = delivery_stop.detail["reason"]
        if delivery_reason in DELIVERY_APPROVAL_STOPS:
            findings = [finding for finding in findings if (finding.detail or {}).get("reason") != delivery_reason]
        findings = [delivery_stop, *findings]
    reviewable: list[tuple[Any, str, str, Mapping[str, Any]]] = []
    for finding in findings or ():
        # Severity is the run's own statement about whether the state blocks.
        # The same reason code can be raised as a warning by a development
        # profile that makes no claim about it (raw-EHR provenance is the live
        # example), and a warning must not halt a run waiting for a signature.
        if str(getattr(finding, "severity", "") or "") != "error":
            continue
        detail = getattr(finding, "detail", None) or {}
        reason = str(detail.get("reason") or "")
        kind = HUMAN_REVIEW_FINDING_REASONS.get(reason)
        if kind is None and detail.get("human_review_required"):
            kind = "scientific_stop"
        if kind is None:
            continue
        reviewable.append((finding, reason, kind, detail))

    if not reviewable and not require_plan_review:
        return ()

    # Some pauses are requests to *change the study*, not requests whose
    # current plan may be approved.  Offering the generic approval request
    # alongside such a stop implies that clicking Approve can waive a
    # deterministic scientific blocker.  It cannot.
    approval_allowed = not any(
        detail.get("approval_allowed") is False
        for _finding, _reason, _kind, detail in reviewable
    )

    requests: list[HumanReviewRequest] = []
    seen: set[str] = set()
    plan_authority = _plan_authority_payload(
        plan,
        evidence,
        execution_authority,
    )
    if require_plan_review and approval_allowed:
        payload = {
            "validator": "operator_plan_review_policy",
            "severity": "error",
            "reason": "operator_plan_approval_required",
            "evidence_ids": [],
            "capability_request_sha256": None,
            **plan_authority,
        }
        request = HumanReviewRequest.create(
            kind="scientific_stop",
            summary=(
                "Review and explicitly approve the complete digest-bound "
                "analysis plan before any analysis step executes."
            ),
            authority_sha256=_review_digest(payload),
            payload=payload,
        )
        seen.add(request.review_id)
        requests.append(request)
    for finding, reason, kind, detail in reviewable:
        payload = {
            "validator": getattr(finding, "validator", None),
            "severity": getattr(finding, "severity", None),
            "reason": reason or "human_review_required",
            "evidence_ids": list(getattr(finding, "evidence_ids", ()) or ()),
            # A capability request is the thing being approved in the
            # ``capability_request`` case, so its own digest is part of what
            # the signature covers.
            "capability_request_sha256": detail.get("capability_request_sha256"),
            "approval_allowed": detail.get("approval_allowed", True),
            "review_status": detail.get("review_status"),
            "review_score": detail.get("review_score"),
            "top_journal_candidate": detail.get("top_journal_candidate"),
            "finding_codes": list(detail.get("finding_codes") or ()),
            "review_evidence_id": detail.get("review_evidence_id"),
            **({"deliverable_kinds": detail["deliverable_kinds"]} if "deliverable_kinds" in detail else {}),
            "user_authorization_requests": list(
                detail.get("user_authorization_requests") or ()
            ),
            **(
                {
                    "population_compile": detail["population_compile"],
                    "population_compile_sha256": detail.get("population_compile_sha256"),
                }
                if reason in {
                    "population_inclusion_requires_extraction",
                    "population_inclusion_not_applied",
                }
                and isinstance(detail.get("population_compile"), Mapping)
                else {}
            ),
            **plan_authority,
        }
        request = HumanReviewRequest.create(
            kind=kind,  # type: ignore[arg-type]
            summary=str(getattr(finding, "message", "") or reason)[:1_000],
            authority_sha256=_review_digest(payload),
            payload=payload,
        )
        if request.review_id in seen:
            continue
        seen.add(request.review_id)
        requests.append(request)

    if root is not None:
        restored = check_plan_requirements_for_repair(Path(root), requests)
        if restored:
            restored_request = restored_requirements_request(restored, plan_authority)
            if not any(
                (request.payload or {}).get("reason") == restored_request.payload["reason"]
                for request in requests
            ):
                requests.append(restored_request)
    return tuple(requests)


def restored_requirements_request(
    restored: Sequence[Mapping[str, Any]], plan_authority: Mapping[str, Any],
) -> HumanReviewRequest:
    """The stop for requirements the revised draft dropped and the host put back.

    The revised plan cannot be approved while the question still asks for what
    no step answers, whichever draft carried the requirement.
    """

    from ..planning.question_requirements import QUESTION_REQUIREMENT_APPROVAL_STOPS

    all_gaps = all(row.get("gap") is not None for row in restored)
    reason = QUESTION_REQUIREMENT_APPROVAL_STOPS["capability_gap" if all_gaps else "not_covered"]
    quotes = " ".join(f"\u201c{row['quote']}\u201d" for row in restored)
    payload = {
        "validator": "question_requirements",
        "severity": "error",
        "reason": reason,
        "evidence_ids": ["analysis_plan"],
        "capability_request_sha256": None,
        "approval_allowed": False,
        "review_status": None,
        "review_score": None,
        "top_journal_candidate": None,
        "finding_codes": [],
        "review_evidence_id": None,
        "user_authorization_requests": [],
        "restored_by_host": True,
        **plan_authority,
    }
    return HumanReviewRequest.create(
        kind="scientific_stop",
        summary=(
            "This plan cannot be approved: the research question asks for "
            + ("an analysis " if len(restored) == 1 else "analyses ")
            + ("this plan cannot answer. " if all_gaps else "that no step of the plan answers. ")
            + "The revised draft left it out, so the host restored it from the previous draft: "
            + quotes
        )[:1_000],
        authority_sha256=_review_digest(payload),
        payload=payload,
    )


def _human_review_decision_record(
    *,
    request: HumanReviewRequest,
    decision: HumanReviewDecision,
    reviewer_identity: Optional[str],
) -> dict[str, Any]:
    """Build the auditable record for one human-review decision.

    ``reviewer`` and ``decided_at`` arrive in the resume payload, so they are
    whatever the client typed. They are kept for context but are not the
    authority: ``reviewer_identity`` comes from the caller's authentication
    layer (``None`` when the deployment has none, which is itself recorded),
    and ``server_decided_at`` is stamped here so a decision cannot be
    backdated by editing the payload.
    """

    request_payload = request.model_dump(mode="json")
    decision_payload = decision.model_dump(mode="json")
    record: dict[str, Any] = {
        "schema": "easyicu.human_review_decision/1",
        "review_id": decision.review_id,
        "authority_sha256": decision.authority_sha256,
        "decision": decision.decision,
        "claimed_reviewer": decision.reviewer,
        "claimed_decided_at": decision.decided_at,
        "reviewer_identity": reviewer_identity,
        "reviewer_identity_source": (
            "authenticated" if reviewer_identity else "unauthenticated_client_claim"
        ),
        "server_decided_at": datetime.now(timezone.utc).isoformat(),
        "note": decision.note,
        "request_sha256": canonical_sha256(request_payload),
        "decision_sha256": canonical_sha256(decision_payload),
    }
    if decision.population_criterion_acceptances:
        from ..planning.population_review import acceptance_record

        record["population_acceptance"] = acceptance_record(
            request, decision.population_criterion_acceptances,
        )
    return record


class OrchestrationRuntimeReceipt(BaseModel):
    """Non-scientific receipt identifying the sole phase dispatcher."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["easyicu.orchestration_runtime/2"] = (
        "easyicu.orchestration_runtime/2"
    )
    backend: Literal["explicit_state_machine"] = "explicit_state_machine"
    backend_version: Literal["1"] = "1"
    phase_order: tuple[str, ...] = (
        "plan",
        "human_review",
        "execute",
        "write",
        "finalise",
    )
    checkpoint_authority: Literal["easyicu_receipt_capsule_checkpoint"] = (
        "easyicu_receipt_capsule_checkpoint"
    )
    scientific_authority: Literal["easyicu_host_control_plane"] = (
        "easyicu_host_control_plane"
    )


def orchestration_runtime_receipt() -> OrchestrationRuntimeReceipt:
    """Return the exact dispatcher identity without changing scientific state."""

    return OrchestrationRuntimeReceipt()


@dataclass(frozen=True)
class WorkflowCompleted:
    """Terminal workflow outcome."""

    final_result: PipelineResult | PlannerDesignCanaryComplete
    human_review_decisions: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class WorkflowPaused:
    """Supported non-terminal outcome awaiting operator decisions."""

    requests: tuple[HumanReviewRequest, ...]


@runtime_checkable
class WorkflowEngine(Protocol):
    """Stable orchestration seam independent of a framework implementation.

    A future durable engine may implement this interface after it can
    rehydrate every phase handoff from artifact references. Callers should
    depend on this contract, not on :class:`PipelineWorkflow` internals.
    """

    @property
    def state(self) -> str:
        """Return the engine's current lifecycle state."""

    def start(self) -> WorkflowCompleted | WorkflowPaused:
        """Run until completion or an explicit human-review pause."""

    def resume(
        self,
        decisions: Sequence[HumanReviewDecision | Mapping[str, Any]],
    ) -> WorkflowCompleted:
        """Validate the active pause, continuing only when every item is approved.

        A valid rejection raises :class:`HumanReviewRejected` after its
        evidence record is persisted and permanently terminalizes the engine.
        """


class PipelineWorkflow:
    """Single-owner state machine for one pipeline run.

    The object intentionally retains the live plan handoff only while a review
    is paused. It does not claim that a generic checkpointer can serialize an
    ``EvidenceStore`` or provider resolver.
    """

    def __init__(
        self,
        *,
        plan_invoker: Callable[
            [], PlanPhaseResult | PlannerDesignCanaryComplete
        ],
        execute_invoker: Callable[[PlanPhaseResult], ExecutePhaseResult],
        write_invoker: Callable[
            [PlanPhaseResult, ExecutePhaseResult], WritePhaseResult
        ],
        finalise_invoker: Callable[
            [PlanPhaseResult, ExecutePhaseResult, WritePhaseResult],
            PipelineResult,
        ],
        provenance_hook: Optional[Callable[[PlanPhaseResult], None]] = None,
        human_review_invoker: Optional[
            Callable[[PlanPhaseResult], Sequence[HumanReviewRequest]]
        ] = None,
        human_review_recorder: Optional[
            Callable[[Sequence[Mapping[str, Any]]], None]
        ] = None,
        human_review_decision_prepare: Optional[
            Callable[[Sequence[Mapping[str, Any]]], None]
        ] = None,
        human_review_execution_commit: Optional[
            Callable[[Sequence[Mapping[str, Any]]], None]
        ] = None,
        human_review_prepare_inputs: Optional[Callable[[PlanPhaseResult, str, str, str], PlanPhaseResult]] = None,
        human_review_execution_start: Optional[Callable[[], None]] = None,
        human_review_write_start: Optional[Callable[[], None]] = None,
        human_review_finalize_start: Optional[Callable[[], None]] = None,
        reviewer_identity_resolver: Optional[Callable[[], str]] = None,
    ) -> None:
        self._plan_invoker = plan_invoker
        self._execute_invoker = execute_invoker
        self._write_invoker = write_invoker
        self._finalise_invoker = finalise_invoker
        self._provenance_hook = provenance_hook
        self._human_review_invoker = human_review_invoker
        self._human_review_recorder = human_review_recorder
        self._human_review_decision_prepare = human_review_decision_prepare
        self._human_review_execution_commit = human_review_execution_commit
        self._human_review_prepare_inputs = human_review_prepare_inputs
        self._human_review_execution_start = human_review_execution_start
        self._human_review_write_start = human_review_write_start
        self._human_review_finalize_start = human_review_finalize_start
        self._reviewer_identity_resolver = reviewer_identity_resolver
        self._state = "created"
        self._plan_result: Optional[PlanPhaseResult] = None
        self._requests: tuple[HumanReviewRequest, ...] = ()
        #: The pause exactly as it was offered, as JSON-serialized deep copies.
        #:
        #: ``HumanReviewRequest`` is ``frozen=True``, which freezes its
        #: *attributes* -- it does not stop anyone holding the request from
        #: mutating the ``payload`` dict in place. Reading the approved plan
        #: back out of the live request therefore compares the run against a
        #: value the run itself no longer controls: rewrite that dict to
        #: describe the new plan and the comparison is mutated-against-live,
        #: which passes. These copies are private, are never handed out, and
        #: are what resume compares against.
        self._pause_snapshot: tuple[dict[str, Any], ...] = ()
        self._pause_digest: str = ""
        self._approved_plan_sha256: str = ""
        self._approved_decision_sha256: str = ""
        self._approved_deferred_recipe_sha256: str = ""
        #: Built decision records, keyed by the digest of the decision set that
        #: produced them. See :meth:`_decision_records_for` for why a resubmitted
        #: decision must not be re-stamped.
        self._decision_record_cache: dict[str, tuple[dict[str, Any], ...]] = {}

    def restore_paused(
        self,
        *,
        plan_result: PlanPhaseResult,
        requests: Sequence[HumanReviewRequest | Mapping[str, Any]],
        decision_payloads: Sequence[Mapping[str, Any]] = (),
        decision_records: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        """Restore one already-verified typed pause without re-running Plan.

        The caller owns artifact/digest verification.  This method deliberately
        accepts the same real ``PlanPhaseResult`` used by ``start`` rather than
        a shadow workflow schema, then re-derives the review authority before
        making the pause answerable.  A mismatched checkpoint therefore fails
        before any decision can be recorded or any analysis can execute.
        """

        if self._state != "created":
            raise RuntimeError(
                f"workflow restore requires state 'created', found {self._state!r}"
            )
        parsed = tuple(HumanReviewRequest.model_validate(item) for item in requests)
        if not parsed:
            raise HumanReviewAuthorityError(
                "a durable human-review checkpoint contains no review requests"
            )
        request_ids = [item.review_id for item in parsed]
        if len(request_ids) != len(set(request_ids)):
            raise HumanReviewAuthorityError(
                "durable human-review requests must have unique review ids"
            )
        self._plan_result = plan_result
        self._requests = parsed
        self._pause_snapshot = tuple(
            item.model_dump(mode="json") for item in parsed
        )
        self._pause_digest = canonical_sha256(list(self._pause_snapshot))
        if decision_payloads or decision_records:
            if not decision_payloads or not decision_records:
                raise HumanReviewAuthorityError(
                    "restored decision cache requires payloads and records"
                )
            key = canonical_sha256([dict(item) for item in decision_payloads])
            self._decision_record_cache[key] = tuple(
                dict(item) for item in decision_records
            )
        self._state = "paused"
        try:
            self._verify_pause_still_binds_live_state()
        except Exception:
            self._discard_live_pause(state="failed")
            raise

    @property
    def state(self) -> str:
        return self._state

    def start(self) -> WorkflowCompleted | WorkflowPaused:
        """Run from planning until completion or an explicit review pause."""

        if self._state != "created":
            raise RuntimeError(
                f"workflow start requires state 'created', found {self._state!r}"
            )
        try:
            plan_result = self._plan_invoker()
            if isinstance(plan_result, PlannerDesignCanaryComplete):
                self._state = "completed"
                return WorkflowCompleted(final_result=plan_result)
            aborted_result = (
                plan_result.get("aborted_result")
                if isinstance(plan_result, Mapping)
                else plan_result.aborted_result
            )
            if aborted_result is not None:
                self._state = "completed"
                return WorkflowCompleted(final_result=aborted_result)
            if self._provenance_hook is not None:
                self._provenance_hook(plan_result)
            self._plan_result = plan_result
            requests = (
                tuple(self._human_review_invoker(plan_result))
                if self._human_review_invoker is not None
                else ()
            )
            request_ids = [item.review_id for item in requests]
            if len(request_ids) != len(set(request_ids)):
                raise ValueError(
                    "human review requests must have unique review_id values"
                )
            if requests:
                self._requests = requests
                # Take the snapshot before the pause is visible to anyone, so
                # what resume compares against is what the operator was asked.
                self._pause_snapshot = tuple(
                    item.model_dump(mode="json") for item in requests
                )
                self._pause_digest = canonical_sha256(list(self._pause_snapshot))
                self._state = "paused"
                return WorkflowPaused(requests=requests)
            return self._finish(())
        except Exception:
            if self._state != "paused":
                self._state = "failed"
            raise

    def resume(
        self,
        decisions: Sequence[HumanReviewDecision | Mapping[str, Any]],
    ) -> WorkflowCompleted:
        """Validate decisions for the exact pause and continue the run."""

        if self._state != "paused" or self._plan_result is None:
            raise RuntimeError(
                f"workflow resume requires state 'paused', found {self._state!r}"
            )
        # Before any comparison that reads the requests: the requests must
        # still be the ones that were offered. Everything below compares a
        # decision against `self._requests`, so a request rewritten during the
        # pause would be checked against itself and agree with itself.
        try:
            self._verify_requests_match_the_pause_offered()
        except HumanReviewStateDrift:
            self._discard_live_pause(state="failed")
            raise
        parsed = tuple(HumanReviewDecision.model_validate(item) for item in decisions)
        decision_ids = [item.review_id for item in parsed]
        if len(decision_ids) != len(set(decision_ids)):
            raise ValueError("human review decisions must have unique review_id values")
        expected = {item.review_id: item for item in self._requests}
        observed = {item.review_id: item for item in parsed}
        if set(observed) != set(expected):
            raise ValueError("human review decisions must cover exact paused requests")

        # Request order is the host-owned order. Client map/list ordering must
        # not change evidence record order or downstream manifest digests.
        ordered = tuple(observed[request.review_id] for request in self._requests)
        from ..planning.population_review import request_allows_approval

        for request, decision in zip(self._requests, ordered):
            if decision.authority_sha256 != request.authority_sha256:
                raise ValueError("human review decision authority digest mismatch")
            if (
                decision.decision == "approved"
                and not request_allows_approval(
                    request, decision.population_criterion_acceptances,
                )
            ):
                raise ValueError(
                    "this scientific-stop request cannot be approved; create "
                    "a new study/plan version that resolves or explicitly "
                    "re-authorizes the listed scientific findings, or reject "
                    "the current plan"
                )

        # A matching digest proves the decision answers the request that was
        # made. It says nothing about whether the run still holds the plan that
        # request described, and the plan handoff is live and mutable across
        # the pause. Re-derive the authority from the current handoff before
        # anything is recorded or executed.
        try:
            self._verify_pause_still_binds_live_state()
        except HumanReviewStateDrift:
            # Definitive: the approved state and the executable state differ.
            # Terminalize rather than leave a pause that a caller could retry
            # into executing unapproved work.
            self._discard_live_pause(state="failed")
            raise

        records = self._decision_records_for(ordered)
        rejected_ids = [
            decision.review_id
            for decision in ordered
            if decision.decision == "rejected"
        ]
        approved_authority = _shared_plan_authority_payload(self._pause_snapshot)
        recipe_digests = []
        for snapshot in self._pause_snapshot:
            payload = snapshot.get("payload") or {}
            authority = payload.get("plan_review_authority") or {}
            evidence = authority.get("evidence_sha256") or {}
            recipe_digests.append(evidence.get("first_observed_deferred_recipe"))
        if any(recipe_digests) and (not all(recipe_digests) or len(set(recipe_digests)) != 1):
            raise HumanReviewAuthorityError("deferred recipe review authority differs between requests")
        approval_source = None
        approved_handoff = None
        if (
            not rejected_ids
            and approved_authority is not None
            and self._human_review_execution_commit is not None
        ):
            approved_handoff = self._snapshot_plan_handoff()
            approval_source = self._approved_plan_source(
                approved_authority, approved_handoff
            )

        # Recording the decision and acting on it are separate acts, and only
        # the second one is irreversible. The recorder writes two files and
        # registers two evidence entries, so a full disk, a permission change
        # or an evidence-store hiccup can fail it -- and discarding the live
        # handoff there would throw away Planner work the operator already
        # paid for, to recover from a transient write. Stay paused instead:
        # `_requests` and `_plan_result` are intact, so the same decision can
        # be resubmitted. Only a failure past this point is terminal.
        if self._human_review_decision_prepare is not None:
            # The checkpoint receives the exact server-stamped records first.
            # A crash in the evidence writer can then replay byte-identical
            # records rather than generating a colliding timestamp on restart.
            self._human_review_decision_prepare(tuple(records))
        self._record_human_review(records)
        if self._human_review_execution_commit is not None:
            # Commit only after decision evidence is durable. Rejections and
            # approvals share this transition so both crash windows converge.
            self._human_review_execution_commit(tuple(records))
        if rejected_ids:
            self._discard_live_pause(state="rejected")
            raise HumanReviewRejected(rejected_ids)
        if approval_source is not None:
            run_dir, evidence, revision, plan_sha256 = approval_source
            self._verify_review_bound_evidence(approved_authority, evidence)
            approved = load_approved_executable_plan(
                run_dir=run_dir,
                evidence=evidence,
                revision=revision,
                expected_plan_sha256=plan_sha256,
                expected_decision_set_sha256=canonical_sha256(
                    [item.model_dump(mode="json") for item in ordered]
                ),
            )
            assert approved_handoff is not None
            if (
                tuple(getattr(approved_handoff, "cohort_concept_ids", ()))
                != approved.cohort_concept_ids
            ):
                raise HumanReviewAuthorityError(
                    "approved cohort concept authority differs from the reviewed "
                    "Plan handoff"
                )
            approved_handoff.plan = approved.analysis_plan()
            approved_handoff.cohort_concept_ids = approved.cohort_concept_ids
            self._plan_result = approved_handoff
            self._approved_plan_sha256 = approved.plan_sha256
            self._approved_decision_sha256 = canonical_sha256(
                [item.model_dump(mode="json") for item in ordered]
            )
            self._approved_deferred_recipe_sha256 = str(recipe_digests[0] or "") if recipe_digests else ""
        try:
            return self._finish(tuple(records))
        except Exception:
            self._discard_live_pause(state="failed")
            raise

    def _approved_plan_source(
        self,
        authority: Mapping[str, Any],
        handoff: Any,
    ) -> tuple[Any, Any, int, str]:
        """Capture immutable lookup coordinates before an approval callback runs."""

        if handoff is None:
            raise HumanReviewAuthorityError(
                "approved execution has no typed plan handoff to reconstruct"
            )
        plan_payload = authority.get("plan_payload")
        if not isinstance(plan_payload, Mapping):
            raise HumanReviewAuthorityError(
                "approved review authority has no complete plan payload"
            )
        try:
            run_dir = handoff.plan_path.parent
            evidence = handoff.evidence
            revision = int(plan_payload["revision"])
            plan_sha256 = str(authority["plan_sha256"])
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise HumanReviewAuthorityError(
                "approved execution cannot locate its persisted plan authority"
            ) from exc
        return run_dir, evidence, revision, plan_sha256

    def _snapshot_plan_handoff(self) -> Any:
        """Copy every plan-phase field that callbacks must not rewrite."""

        if self._plan_result is None:
            raise HumanReviewAuthorityError(
                "approved execution has no typed plan handoff to snapshot"
            )
        snapshot = copy(self._plan_result)
        for name in (
            "context",
            "agent_context",
            "plan",
            "preplan_literature",
            "aborted_result",
        ):
            value = getattr(self._plan_result, name, None)
            if value is not None:
                setattr(
                    snapshot,
                    name,
                    value.model_copy(deep=True)
                    if isinstance(value, BaseModel)
                    else deepcopy(value),
                )
        for name in ("findings", "prompt_files", "resume_state"):
            if hasattr(self._plan_result, name):
                setattr(snapshot, name, deepcopy(getattr(self._plan_result, name)))
        for name in (
            "context_path",
            "evidence",
            "plan_path",
            "llm_signature",
            "used_mock_llm",
            "prompt_version",
            "role_resolver",
            "cost_meter",
            "repro_envelope",
            "started_at",
            "allowed_literature_citation_keys",
            "direct_comparator_literature_keys",
        ):
            if hasattr(self._plan_result, name):
                setattr(snapshot, name, getattr(self._plan_result, name))
        return snapshot

    def _verify_requests_match_the_pause_offered(self) -> None:
        """Refuse when the paused requests are not the ones that were offered.

        ``authority_sha256`` and ``review_id`` are frozen strings, but the
        ``payload`` they bind is a plain dict that anything holding the pause
        can rewrite in place -- including the embedded plan authority that
        :meth:`_verify_pause_still_binds_live_state` reads back as "what was
        approved". Rewriting it to describe the new plan makes that check
        compare the new plan with itself, so the drift guard passes and
        unapproved work executes under the old signature.

        Comparing the live requests with the private snapshot closes both that
        rewrite and a wholesale swap of the request tuple, because it checks
        the bytes rather than any single field. It is a definitive integrity
        violation, so it terminalizes like other drift.
        """

        if not self._pause_digest:
            return
        live = [item.model_dump(mode="json") for item in self._requests]
        if canonical_sha256(live) == self._pause_digest:
            return
        offered = {item["review_id"] for item in self._pause_snapshot}
        present = {str(item.get("review_id") or "") for item in live}
        if offered != present:
            detail = (
                f"the pause offered {sorted(offered)} but the run now holds "
                f"{sorted(present)}"
            )
        else:
            changed = sorted(
                item["review_id"]
                for item, was in zip(live, self._pause_snapshot)
                if item != was
            )
            detail = f"request(s) {changed} were modified after the pause"
        raise HumanReviewStateDrift(
            "the paused review request is not the one that was offered for "
            f"review ({detail}). A decision can only authorize the request the "
            "operator was actually shown."
        )

    def _verify_pause_still_binds_live_state(self) -> None:
        """Re-derive the approved authority and refuse if the run has moved.

        The three parts are compared differently, on purpose:

        * ``plan_sha256`` must be **identical** -- it is the scientific plan
          the reviewer read.
        * The execution identity must be **identical** -- pipeline config,
          capability activation, submission profile and run input capsule are
          the environment the reviewer signed off.
        * Evidence is checked as a **subset**: every artefact bound at the
          pause must still be present with the same digest, but additions are
          allowed. Resubmitting a decision after a failed recorder write
          legitimately adds the decision log itself, and treating that growth
          as tampering would deadlock the retry this engine promises.
        """

        if self._plan_result is None:
            return
        # Read the approved side from the private snapshot, never from the live
        # request: the request's payload is mutable in place, so deriving both
        # sides from it would compare the run against a value the run does not
        # own. `_verify_requests_match_the_pause_offered` already refuses a
        # rewritten request; this keeps the comparison correct on its own.
        approved = _shared_plan_authority_payload(self._pause_snapshot)
        if approved is None:
            return
        approved_plan = str(approved.get("plan_sha256") or "")
        try:
            current_plan = canonical_sha256(
                AnalysisPlan.model_validate(self._plan_result.plan).model_dump(mode="json")
            )
        except Exception as exc:
            raise HumanReviewStateDrift(
                "the restored analysis plan is no longer a complete typed plan"
            ) from exc
        if current_plan != approved_plan:
            raise HumanReviewStateDrift(
                "the analysis plan changed after it was sent for review "
                f"(approved plan_sha256={approved_plan[:8]}, live "
                f"plan_sha256={current_plan[:8]}). The decision on record "
                "approves the earlier plan, so the current one must not execute under it."
            )
        current_evidence = self._verify_review_bound_evidence(
            approved, self._plan_result.evidence
        )
        if self._human_review_invoker is None:
            return
        try:
            current_requests = tuple(self._human_review_invoker(self._plan_result))
        except Exception as exc:  # noqa: BLE001 - re-raised as a typed blocker
            # The run cannot *tell* what is bound. That is the transient,
            # still-resumable case: same class the recorder uses, so the
            # operator can retry rather than lose the Planner work.
            raise HumanReviewAuthorityError(
                "cannot re-derive the human-review authority from the live run "
                f"state ({exc}), so an approval cannot be shown to still bind "
                "what would execute. The pause is left resumable."
            ) from exc
        current = _shared_plan_authority(current_requests)
        if current is None:
            raise HumanReviewStateDrift(
                "the human-review condition that paused this run no longer "
                "derives from its own plan state, so the decision on record "
                "approves a run state that no longer exists."
            )
        if str(current.get("plan_sha256") or "") != approved_plan:
            raise HumanReviewStateDrift("the re-derived review authority changed plans")
        if current.get("execution") != approved.get("execution"):
            raise HumanReviewStateDrift(
                "the execution identity changed after the plan was sent for "
                "review (pipeline config, capability activation, submission "
                "profile or run input capsule). The approval covers the "
                "identity the reviewer saw, not this one."
            )
        rederived_evidence = dict(current.get("evidence_sha256") or {})
        if rederived_evidence != current_evidence:
            raise HumanReviewStateDrift(
                "the re-derived review authority does not match physically verified evidence"
            )

    def _verify_review_bound_evidence(
        self,
        approved: Mapping[str, Any],
        evidence: Any,
    ) -> dict[str, str]:
        """Verify physical bytes for every evidence digest bound into review."""

        try:
            verified_records = getattr(evidence, "verified_records", None)
            records = (
                verified_records() if callable(verified_records) else evidence.records()
            )
        except Exception as exc:
            raise HumanReviewAuthorityError(
                "cannot re-derive review authority because the physical bytes of "
                "every review-bound evidence record cannot be verified"
            ) from exc
        current_evidence = {
            str(record.evidence_id): str(record.sha256) for record in records
        }
        approved_evidence = dict(approved.get("evidence_sha256") or {})
        for evidence_id, digest in sorted(approved_evidence.items()):
            live = current_evidence.get(evidence_id)
            if live is None:
                raise HumanReviewStateDrift(
                    f"evidence {evidence_id!r} was bound into the approved "
                    "authority but is no longer in the run's evidence store, "
                    "so the approval rests on an artefact the run cannot show."
                )
            if str(live) != str(digest):
                raise HumanReviewStateDrift(
                    f"evidence {evidence_id!r} changed after review (approved "
                    f"sha256={str(digest)[:8]}, live sha256={str(live)[:8]})."
                )
        return current_evidence

    def _decision_records_for(
        self,
        ordered: Sequence[HumanReviewDecision],
    ) -> list[dict[str, Any]]:
        """Build the auditable records once per decision set, then reuse them.

        Building is *not* idempotent on its own: every build stamps a fresh
        ``server_decided_at``, which changes the decision file's bytes and so
        its SHA-256. The recorder registers that file under a fixed evidence
        id, and the evidence store refuses a fixed id whose digest changed.
        A resubmission after a partially failed write would therefore have been
        rejected forever -- turning the resumable pause this engine promises
        into a permanent deadlock. Caching by decision-set digest makes a retry
        present byte-identical content, which the store accepts as the same
        artefact.

        A genuinely *different* decision set gets its own fresh record, so the
        cache cannot backdate a decision the operator has not made yet.
        """

        key = canonical_sha256([item.model_dump(mode="json") for item in ordered])
        cached = self._decision_record_cache.get(key)
        if cached is not None:
            return [dict(record) for record in cached]
        reviewer_identity = (
            self._reviewer_identity_resolver()
            if self._reviewer_identity_resolver is not None
            else None
        )
        records = [
            _human_review_decision_record(
                request=request,
                decision=decision,
                reviewer_identity=reviewer_identity,
            )
            for request, decision in zip(self._requests, ordered)
        ]
        self._decision_record_cache[key] = tuple(dict(item) for item in records)
        return records

    def _record_human_review(self, records: list[dict[str, Any]]) -> None:
        """Persist the decision, leaving the pause resumable if that fails."""

        if self._human_review_recorder is not None:
            self._human_review_recorder(tuple(records))

    def _discard_live_pause(self, *, state: str) -> None:
        """Terminalize the engine and release non-rehydratable live handoffs."""

        self._state = state
        self._requests = ()
        self._pause_snapshot = ()
        self._pause_digest = ""
        self._approved_plan_sha256 = ""
        self._approved_decision_sha256 = ""
        self._approved_deferred_recipe_sha256 = ""
        self._plan_result = None
        # The run is over; nothing can be resubmitted, so the retry cache has
        # no remaining purpose and should not outlive the decisions it holds.
        self._decision_record_cache.clear()

    def _finish(
        self,
        decisions: tuple[dict[str, Any], ...],
    ) -> WorkflowCompleted:
        if self._plan_result is None:
            raise RuntimeError("workflow cannot execute without a plan result")
        if self._human_review_prepare_inputs is not None:
            self._plan_result = self._human_review_prepare_inputs(
                self._plan_result, self._approved_plan_sha256, self._approved_decision_sha256,
                self._approved_deferred_recipe_sha256
            )
            if self._approved_plan_sha256 and canonical_sha256(
                AnalysisPlan.model_validate(self._plan_result.plan).model_dump(mode="json")
            ) != self._approved_plan_sha256:
                raise HumanReviewStateDrift("approved plan changed while binding execution input")
        if self._human_review_execution_start is not None:
            self._human_review_execution_start()
        execute_result = self._execute_invoker(self._plan_result)
        if self._approved_plan_sha256:
            plans = [self._plan_result.plan]
            executed_plan = getattr(execute_result, "plan", None)
            if executed_plan is not None:
                plans.append(executed_plan)
            if any(
                canonical_sha256(
                    AnalysisPlan.model_validate(plan).model_dump(mode="json")
                )
                != self._approved_plan_sha256
                for plan in plans
            ):
                raise HumanReviewStateDrift(
                    "the approved plan payload changed during Execute; Write was not started"
                )
        if self._human_review_write_start is not None:
            self._human_review_write_start()
        write_result = self._write_invoker(self._plan_result, execute_result)
        if self._human_review_finalize_start is not None:
            self._human_review_finalize_start()
        final_result = self._finalise_invoker(
            self._plan_result,
            execute_result,
            write_result,
        )
        completed = WorkflowCompleted(
            final_result=final_result,
            human_review_decisions=decisions,
        )
        self._discard_live_pause(state="completed")
        return completed


def build_pipeline_workflow(
    *,
    plan_invoker: Callable[[], PlanPhaseResult | PlannerDesignCanaryComplete],
    execute_invoker: Callable[[PlanPhaseResult], ExecutePhaseResult],
    write_invoker: Callable[[PlanPhaseResult, ExecutePhaseResult], WritePhaseResult],
    finalise_invoker: Callable[
        [PlanPhaseResult, ExecutePhaseResult, WritePhaseResult],
        PipelineResult,
    ],
    provenance_hook: Optional[Callable[[PlanPhaseResult], None]] = None,
    human_review_invoker: Optional[
        Callable[[PlanPhaseResult], Sequence[HumanReviewRequest]]
    ] = None,
    human_review_recorder: Optional[
        Callable[[Sequence[Mapping[str, Any]]], None]
    ] = None,
    human_review_decision_prepare: Optional[
        Callable[[Sequence[Mapping[str, Any]]], None]
    ] = None,
    human_review_execution_commit: Optional[
        Callable[[Sequence[Mapping[str, Any]]], None]
    ] = None,
    human_review_prepare_inputs: Optional[Callable[[PlanPhaseResult, str, str, str], PlanPhaseResult]] = None,
    human_review_execution_start: Optional[Callable[[], None]] = None,
    human_review_write_start: Optional[Callable[[], None]] = None,
    human_review_finalize_start: Optional[Callable[[], None]] = None,
    reviewer_identity_resolver: Optional[Callable[[], str]] = None,
) -> WorkflowEngine:
    """Build the explicit phase dispatcher for one pipeline run."""

    return PipelineWorkflow(
        plan_invoker=plan_invoker,
        execute_invoker=execute_invoker,
        write_invoker=write_invoker,
        finalise_invoker=finalise_invoker,
        provenance_hook=provenance_hook,
        human_review_invoker=human_review_invoker,
        human_review_recorder=human_review_recorder,
        human_review_decision_prepare=human_review_decision_prepare,
        human_review_execution_commit=human_review_execution_commit,
        human_review_prepare_inputs=human_review_prepare_inputs,
        human_review_execution_start=human_review_execution_start,
        human_review_write_start=human_review_write_start,
        human_review_finalize_start=human_review_finalize_start,
        reviewer_identity_resolver=reviewer_identity_resolver,
    )


PLAN_REPAIR_LIMIT = 2
_T = TypeVar("_T")
_RequirementKey = tuple[str, str]


class PlanRepairReceipt(TypedDict):
    repairs: int
    limit: int
    outcome: Literal["repeated_failure", "budget_exhausted"]


class _RequirementRepair(TypedDict):
    requirement_id: str
    quote: str
    gap: Mapping[str, Any] | None
    host_verdict: str
    host_fact: str | None
    reason_code: NotRequired[str]
    kind: NotRequired[str]
    deliverable_kinds: NotRequired[Sequence[str]]
    effect_measure: NotRequired[str]
    clause_quotes: NotRequired[Sequence[str]]
    uncovered_clauses: NotRequired[tuple[str, ...]]


def _requirement_key(row: Mapping[str, Any]) -> _RequirementKey:
    return normalize_question_quote(row["quote"]), row.get("effect_measure") or ""


@dataclass(frozen=True)
class _ObservedRequirement:
    feedback: _RequirementRepair
    clauses: frozenset[str]
    verified: bool
    kind: str
    deliverable_kinds: tuple[str, ...]
    exposure_choice: bool = False

    @classmethod
    def from_feedback(
        cls, feedback: _RequirementRepair, *, verified: bool, exposure_choice: bool = False,
    ) -> _ObservedRequirement:
        return cls(
            feedback=feedback,
            clauses=frozenset(map(normalize_question_quote, feedback.get("clause_quotes") or ())),
            verified=verified,
            kind=feedback.get("kind") or "",
            deliverable_kinds=tuple(sorted(feedback.get("deliverable_kinds") or ())),
            exposure_choice=exposure_choice,
        )


def _unmatched_requirements(
    previous: Sequence[_ObservedRequirement], current: Sequence[_ObservedRequirement],
) -> list[_RequirementRepair]:
    """Match distinct siblings, allowing a later judgment to add clauses."""
    assigned: dict[int, int] = {}

    def match(index: int, seen: set[int]) -> bool:
        prior = previous[index]
        for position, row in enumerate(current):
            if position in seen:
                continue
            if not row.exposure_choice:
                if not prior.clauses <= row.clauses:
                    continue
                if prior.verified and (
                    not row.verified or prior.kind != row.kind or prior.deliverable_kinds != row.deliverable_kinds
                ):
                    continue
                if not prior.verified and (row.kind == "delivery" or row.deliverable_kinds):
                    kinds = set(neutral_delivery_kinds(prior.feedback["quote"]))
                    if not kinds or not kinds.issuperset(row.deliverable_kinds):
                        continue
            seen.add(position)
            if position not in assigned or match(assigned[position], seen):
                assigned[position] = index
                return True
        return False

    return [row.feedback for index, row in enumerate(previous) if not match(index, set())]


def plan_repair_receipt(error: BaseException) -> PlanRepairReceipt | None:
    """Find a repair receipt across a bounded exception chain."""
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen and len(seen) < 8:
        if receipt := getattr(current, "easyicu_plan_repair", None):
            return receipt
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return None


@dataclass(frozen=True)
class _Feedback:
    code: str
    requirements: tuple[_RequirementRepair, ...] = ()
    check: Mapping[str, Any] | None = None

    @property
    def signature(self) -> tuple[str, tuple[tuple[_RequirementKey, str, tuple[str, ...], str], ...]]:
        # The Planner can reassign IDs. Retain the multiplicity of unmet rows
        # and clauses so that resolving one of several siblings is progress.
        uncovered = sorted(
            (_requirement_key(row), row.get("kind") or "",
             tuple(sorted(row.get("deliverable_kinds") or ())), normalize_question_quote(quote))
            for row in self.requirements
            for quote in (row.get("uncovered_clauses") or (row["quote"] or row.get("reason_code", ""),))
        )
        return self.code, tuple(uncovered)

    def payload(self) -> dict[str, Any]:
        if self.check is not None:
            return {"check": dict(self.check), "requirements": self.requirements}
        return {"check_code": self.code, "requirements": self.requirements}


class _RetryPlan(Exception):
    """Internal handoff before a draft becomes a resumable human review."""


@dataclass
class _Repair:
    limit: int
    history: list[_Feedback] = field(default_factory=list)
    observed: list[dict[_RequirementKey, list[_ObservedRequirement]]] = field(default_factory=list)
    receipt: PlanRepairReceipt | None = None
    planner_started: bool = False

    def retry(self, feedback: _Feedback) -> bool:
        repeated = any(previous.signature == feedback.signature for previous in self.history)
        if repeated or len(self.history) >= self.limit:
            self.receipt = {
                "repairs": len(self.history), "limit": self.limit,
                "outcome": "repeated_failure" if repeated else "budget_exhausted",
            }
            return False
        self.history.append(feedback)
        return True


_ACTIVE_REPAIR: ContextVar[_Repair | None] = ContextVar("active_plan_repair", default=None)


def planning_repair_prompt() -> str:
    """Mark Planner entry and return only the host's typed repair feedback."""
    state = _ACTIVE_REPAIR.get()
    if state is None:
        return ""
    state.planner_started = True
    if not state.history:
        return ""
    return (
        "Host plan repair feedback (JSON data). Fix the failed checks and keep each quoted "
        "requirement verbatim in the requirement record. Preserve the original study question, "
        "source, outcome, estimand and human decisions. A quote is evidence of what the user "
        "asked. Preserve host-verified classifications. Correct an unverified classification "
        "without dropping or weakening the quoted requirement.\n"
        + json.dumps([feedback.payload() for feedback in state.history], ensure_ascii=False, separators=(",", ":"))
    )


def check_plan_requirements_for_repair(
    run_dir: Path, requests: Sequence[HumanReviewRequest]
) -> tuple[_RequirementRepair, ...]:
    """Read the host's judgment of the final shaped plan before it can pause.

    Returns the requirements a repaired draft dropped that the host put back
    into the review record: a repair cannot lose a requirement the host judged
    unanswered, and it cannot fail the whole plan for it either -- the
    requirement reaches the same approval stop it had.
    """
    from ..planning.question_requirements import (
        QUESTION_REQUIREMENTS_REVIEW_FILENAME,
        QUESTION_REQUIREMENT_APPROVAL_STOPS,
    )

    state = _ACTIVE_REPAIR.get()
    if state is None or not state.planner_started:
        return ()
    reasons = {request.payload.get("reason") for request in requests}
    if reasons.intersection(DELIVERY_APPROVAL_STOPS):
        return ()
    if not state.observed and not reasons.intersection(QUESTION_REQUIREMENT_APPROVAL_STOPS.values()):
        return ()
    path = run_dir / QUESTION_REQUIREMENTS_REVIEW_FILENAME
    record = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    rows = record.get("judged", ())
    present: dict[_RequirementKey, list[_ObservedRequirement]] = defaultdict(list)
    unresolved: list[_RequirementRepair] = []
    for row in rows:
        if row.get("disposition") in {
            "covered_by_default_section",
            "adopted_default_with_limitation",
        }:
            continue
        has_exposure_choice = bool(row.get("exposure_choice"))
        verdict = row.get("gap_verification")
        host_verified = row.get("verified_by_host") is True or has_exposure_choice
        # An exposure-choice row changes the estimand and produces its own human-choice stop,
        # so it is kept in ``present`` as host-verified without entering ``unresolved``.
        uncovered = not has_exposure_choice and row["disposition"] == "not_covered" and host_verified
        unverified_gap = not has_exposure_choice and row["disposition"] == "capability_gap" and verdict != "verified"
        if not (host_verified or unverified_gap):
            continue
        kinds = row.get("deliverable_kinds")
        if kinds is None and row.get("kind") in {"analysis", "delivery"} and not row.get("concepts"):
            # A bad gap can attach a concept to an otherwise delivery-only
            # quote. The check's verdict cannot redefine the requested output.
            kinds = neutral_delivery_kinds(row["quote"])
        clauses = tuple(clause["quote"] for clause in row.get("clauses", ()))
        feedback: _RequirementRepair = {
            "requirement_id": row["id"], "quote": row["quote"], "gap": row.get("gap"),
            "host_verdict": verdict or row["disposition"], "host_fact": row.get("gap_fact"),
            **({"reason_code": row["reason_code"]} if row.get("reason_code") else {}),
            **({"kind": row["kind"]} if row.get("kind") else {}),
            **({"deliverable_kinds": kinds} if kinds else {}),
            **({"effect_measure": row["effect_measure"]} if row.get("effect_measure") else {}),
            "clause_quotes": clauses,
            "uncovered_clauses": tuple(
                clause["quote"] for clause in row.get("clauses", ())
                if clause["disposition"] == "not_covered"
            ),
        }
        key = _requirement_key(feedback)
        if key[0]:
            present[key].append(
                _ObservedRequirement.from_feedback(
                    feedback, verified=host_verified, exposure_choice=has_exposure_choice,
                )
            )
        if uncovered or unverified_gap:
            unresolved.append(feedback)
    omitted_by_key: dict[_RequirementKey, list[_RequirementRepair]] = {}
    for snapshot in state.observed:
        for key, previous in snapshot.items():
            missing = _unmatched_requirements(previous, present.get(key, ()))
            if len(missing) > len(omitted_by_key.get(key, ())):
                omitted_by_key[key] = missing
    omitted = [item for missing in omitted_by_key.values() for item in missing]
    if not unresolved and not omitted:
        return ()
    feedback = _Feedback(QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"], (*unresolved, *omitted))
    if state.retry(feedback):
        state.observed.append(present)
        raise _RetryPlan()
    if omitted:
        _restore_omitted_rows(path, record, omitted)
        return tuple(omitted)
    return ()


def _plan_claim(row: Mapping[str, Any]) -> dict[str, Any]:
    """Preserve the plan's unverified attestation when the host restores a prior judgment."""

    claim: dict[str, Any] = {
        "disposition": row.get("disposition", "attested"),
        "verified_by_host": False,
    }
    for field_name in ("id", "reason_code", "claimed_coverage", "reading_step_ids", "note", "kind"):
        value = row.get(field_name)
        if value not in (None, "", []):
            claim[field_name] = value
    return claim


def _restore_omitted_rows(path: Path, record: Mapping[str, Any], omitted: Sequence[_RequirementRepair]) -> None:
    """Put each dropped requirement back into the review record, marked as the host's doing."""

    judged = [dict(row) for row in record.get("judged", ())]
    for item in omitted:
        gap = item.get("gap")
        item_key = _requirement_key(item)
        attested_index = next(
            (
                index
                for index, existing in enumerate(judged)
                if existing.get("disposition") == "attested"
                and existing.get("verified_by_host") is not True
                and not existing.get("restored_by_host")
                and isinstance(existing.get("quote"), str)
                and _requirement_key(existing) == item_key
            ),
            None,
        )
        row: dict[str, Any] = {
            "id": (judged[attested_index].get("id") if attested_index is not None else None) or item["requirement_id"],
            "quote": item["quote"],
            "disposition": "capability_gap" if gap is not None else "not_covered",
            "verified_by_host": gap is None, "restored_by_host": True,
            "clauses": [{"quote": quote, "disposition": "not_covered"} for quote in item.get("uncovered_clauses", ())],
        }
        if gap is not None:
            row.update(gap=gap, gap_verification=item["host_verdict"], gap_fact=item.get("host_fact"))
        for key in ("kind", "reason_code", "effect_measure", "deliverable_kinds"):
            if item.get(key):
                row[key] = item[key]
        if attested_index is not None:
            row["plan_claim"] = _plan_claim(judged[attested_index])
            judged[attested_index] = row
        else:
            judged.append(row)
    path.write_text(
        json.dumps({**record, "judged": judged}, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _check_feedback(check: Mapping[str, Any], state: _Repair) -> _Feedback:
    receipt = dict(check)
    requirement = receipt.pop("requirement", None)
    rows = ()
    if requirement is not None:
        key = _requirement_key(requirement)
        if key[0]:
            state.observed.append({key: [_ObservedRequirement.from_feedback(requirement, verified=False)]})
        rows = (requirement,)
    return _Feedback(str(check["reason_code"]), requirements=rows, check=receipt)


def run_plan_with_repairs(
    run: Callable[[], _T],
    *,
    check_failure: Callable[[Exception], Mapping[str, Any]],
    notify: Callable[[int], None],
    enabled: bool = True,
) -> tuple[_T, PlanRepairReceipt | None]:
    """Keep the child job and provider task while trying fresh internal drafts."""
    limit = automatic_retry_limit(PLAN_REPAIR_LIMIT) if enabled else 0
    if not limit:
        return run(), None
    state = _Repair(limit)
    token = _ACTIVE_REPAIR.set(state)
    try:
        while True:
            state.planner_started = False
            try:
                return run(), state.receipt
            except _RetryPlan:
                pass
            except Exception as error:
                if not state.planner_started or plan_repair_receipt(error):
                    raise
                check = check_failure(error)
                if not check:
                    raise
                if not state.retry(_check_feedback(check, state)):
                    error.easyicu_plan_repair = state.receipt
                    raise
            # Report the repair before sending another Planner request. A
            # cancellation raised by the host here never starts a new draft.
            notify(len(state.history))
    finally:
        _ACTIVE_REPAIR.reset(token)
