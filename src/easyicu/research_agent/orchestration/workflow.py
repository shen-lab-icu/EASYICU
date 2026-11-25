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
import re
import os
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from copy import copy, deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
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

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..authority.plan_lifecycle import load_approved_executable_plan
from ..authority.plan_review import (
    ExhaustedPlanReview, HumanReviewDecision, HumanReviewRequest, PlanReviewAuthority,
    PlanReviewOpenItem, ReviewExecutionAuthority,
    exhausted_plan_review,
)
from ..authority.runtime_artifacts import verified_run_evidence_path
from ..canonical_json import canonical_sha256
from ..contracts.analysis_design import PlanScientificReview
from ..contracts.control_signals import scientific_stage_concurrency
from ..contracts.product_files import neutral_delivery_kinds
from ..contracts.runtime import (
    ExecutePhaseResult,
    PlanPhaseResult,
    WritePhaseResult,
)
from ..planning.approval_stops import DELIVERY_APPROVAL_STOPS, delivery_approval_stop, judged_on_plan_under_review
from ..planning.outcome_requirements import OUTCOME_REQUIREMENTS_FACT, RequestedOutcomeRequirement
from ..planning.question_quote import QuestionQuoteMatcher, normalize_question_quote
from ..providers.structured_retry import automatic_retry_limit
from ..schema import AnalysisPlan, PipelineResult, ValidationFinding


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

    phase_findings = tuple(findings or ())
    root = getattr(evidence, "root", None)
    if isinstance(plan, AnalysisPlan) and root is not None:
        # The requests offer this plan, which the pipeline shaped after the
        # plan phase judged its stops: they are judged again on it.
        try:
            outcomes, context_sha256 = _bound_outcome_requirements(plan, evidence)
        except ValueError:
            findings = [*(findings or ()), ValidationFinding(
                validator="plan_scientific_review",
                severity="error",
                message="The question outcomes could not be verified against the exact plan review.",
                detail={"reason": "plan_scientific_changes_required", "approval_allowed": False},
            )]
        else:
            findings = judged_on_plan_under_review(
                findings or (), plan=plan, run_dir=Path(root), question=question,
                outcomes=outcomes, context_sha256=context_sha256,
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

    restored = ()
    if root is not None:
        restored = check_plan_requirements_for_repair(
            Path(root), requests, plan=plan, question=question,
        )
        if restored:
            restored_request = restored_requirements_request(restored, plan_authority)
            if not any(
                (request.payload or {}).get("reason") == restored_request.payload["reason"]
                for request in requests
            ):
                requests.append(restored_request)
    state = _ACTIVE_REPAIR.get()
    if (
        state is not None and state.offer_exhausted_review and state.planner_started
        and execution_authority is not None and article_allowed
        and isinstance(plan, AnalysisPlan) and plan.execution_steps
    ):
        card = _exhausted_plan_items(
            reviewable=reviewable, restored=restored, evidence=evidence,
            plan_sha256=plan_authority["plan_review_authority"]["plan_sha256"],
        )
        if card is not None:
            if state.receipt is None and state.retry(_Feedback(card.open_items[0].reason_code)):
                raise _RetryPlan()
            payload = {
                **plan_authority,
                "validator": "exhausted_plan_review",
                "reason": "operator_plan_approval_required",
                "approval_allowed": True,
                "exhausted_plan_review": card.model_dump(mode="json"),
                "open_finding_sha256": _open_plan_finding_digests(
                    phase_findings, card=card, evidence=evidence,
                    plan_sha256=plan_authority["plan_review_authority"]["plan_sha256"],
                ),
            }
            return (HumanReviewRequest.create(
                kind="scientific_stop",
                summary="Confirm the covered portion of the plan and carry the unanswered clauses into the draft as open items.",
                authority_sha256=_review_digest(payload),
                payload=payload,
            ),)
    return tuple(requests)


# This finding records an absent supplemental result. It does not change
# the cohort, exposure definition, or method of any executable step.
_OMISSION_ONLY_SCIENTIFIC_CODES = frozenset({"REQUESTED_OCCURRENCE_COVERAGE_INCOMPLETE"})


def scientific_omissions(review: PlanScientificReview) -> tuple[PlanReviewOpenItem, ...]:
    if any(finding.requires_user_authorization for finding in review.findings):
        return ()
    blockers = [finding for finding in review.findings if finding.severity == "blocker"]
    if any(finding.code not in _OMISSION_ONLY_SCIENTIFIC_CODES for finding in blockers):
        return ()
    return tuple(
        PlanReviewOpenItem(clause=finding.message, reason_code=finding.code, reason=finding.remediation)
        for finding in blockers
    )


def _registered_scientific_omissions(detail, evidence, plan_sha256):
    if detail.get("review_evidence_id") != "scientific_plan_review" or evidence is None:
        return ()
    record = evidence.get("scientific_plan_review")
    if record is None or record.evidence_id != "scientific_plan_review" or record.producer != "plan_scientific_review":
        return ()
    try:
        path = verified_run_evidence_path(Path(evidence.root), record)
        review = PlanScientificReview.model_validate_json(path.read_bytes()) if path is not None else None
    except (OSError, ValueError):
        return ()
    if review is None or review.plan_sha256 != plan_sha256 or review.approval_allowed:
        return ()
    return scientific_omissions(review)


def _clause_item(row: Mapping, summary: str) -> PlanReviewOpenItem | None:
    from ..planning.question_requirements import EFFECT_MEASURE_UNREQUESTED_REASON, QUESTION_REQUIREMENT_APPROVAL_STOPS

    quote = row.get("quote")
    reason_code = row.get("reason_code") or QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"]
    if (
        not isinstance(quote, str) or not quote.strip()
        or reason_code == EFFECT_MEASURE_UNREQUESTED_REASON
        or row.get("exposure_choice")
        or row.get("gap")
    ):
        return None
    reason = row.get("fact") or row.get("host_fact") or summary
    return PlanReviewOpenItem(clause=quote, reason_code=reason_code, reason=reason)


def _secondary_method_items(rows, evidence, plan_sha256) -> tuple[PlanReviewOpenItem, ...]:
    """Carry a verified unsupported secondary method only with a bound primary owner."""
    from ..planning.question_requirements import QUESTION_REQUIREMENTS_REVIEW_FILENAME

    if evidence is None or not rows or any(
        row.get("aim_role") != "secondary"
        or row.get("gap_verification") != "verified"
        or (row.get("gap") or {}).get("requirement") not in {
            "design_element_unsupported", "longitudinal_representation_unavailable",
        }
        or not (
            (row.get("gap") or {}).get("element") in {"analysis", "comparison"}
            or (
                (row.get("gap") or {}).get("requirement") == "longitudinal_representation_unavailable"
                and (row.get("gap") or {}).get("element") == "timing"
            )
        )
        or not all(isinstance(row.get(key), str) and row[key].strip()
                   for key in ("quote", "reason_code", "gap_fact"))
        for row in rows
    ):
        return ()
    try:
        review = json.loads((Path(evidence.root) / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_bytes())
    except (OSError, ValueError):
        return ()
    if not isinstance(review, Mapping) or review.get("plan_sha256") != plan_sha256 or not any(
        row.get("aim_role") == "primary" and row.get("disposition") == "covered"
        and row.get("verified_by_host") is True and row.get("owner_step_ids")
        for row in review.get("judged") or () if isinstance(row, Mapping)
    ):
        return ()
    items = []
    for row in rows:
        reason = row["gap_fact"]
        if row["gap"]["requirement"] == "longitudinal_representation_unavailable":
            reason = reason.rstrip(".") + ". The open analysis needs a registered time-varying variable and fixed observation window."
        items.append(PlanReviewOpenItem(clause=row["quote"], reason_code=row["reason_code"], reason=reason))
    return tuple(items)


def _exhausted_plan_items(
    *, reviewable: Sequence, restored: Sequence[Mapping], evidence, plan_sha256: str,
) -> ExhaustedPlanReview | None:
    """Keep the original refusal if any concurrent gate needs new authority."""
    from ..planning.question_requirements import EFFECT_MEASURE_UNREQUESTED_REASON, QUESTION_REQUIREMENT_APPROVAL_STOPS

    items = []
    for finding, reason, _kind, detail in reviewable:
        if reason == QUESTION_REQUIREMENT_APPROVAL_STOPS["capability_gap"]:
            if detail.get("user_authorization_requests") or not (
                method_items := _secondary_method_items(detail.get("requirements"), evidence, plan_sha256)
            ):
                return None
            items.extend(method_items)
            continue
        if reason == "plan_scientific_changes_required":
            if not (omissions := _registered_scientific_omissions(detail, evidence, plan_sha256)):
                return None
            items.extend(omissions)
            continue
        if (
            reason != QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"]
            or detail.get("reason_code") == EFFECT_MEASURE_UNREQUESTED_REASON
            or detail.get("user_authorization_requests")
        ):
            return None
        rows = detail.get("requirements") or [
            {"quote": kind, "reason_code": reason} for kind in detail.get("deliverable_kinds", ())
        ]
        if not rows:
            return None
        for row in rows:
            item = _clause_item(row, finding.message)
            if item is None:
                return None
            items.append(item)
    for row in restored:
        for quote in row.get("uncovered_clauses") or (row["quote"],):
            item = _clause_item({**row, "quote": quote}, "The latest plan does not cover this clause.")
            if item is None:
                return None
            items.append(item)
    return ExhaustedPlanReview(open_items=tuple(items)) if items else None


def _open_plan_finding_digests(
    findings: Sequence[ValidationFinding], *, card: ExhaustedPlanReview, evidence: Any, plan_sha256: str,
) -> list[str]:
    offered = {(item.clause, item.reason_code) for item in card.open_items}
    digests = []
    for finding in findings:
        if finding.severity != "error" or finding.validator not in {"question_requirements", "plan_scientific_review"}:
            continue
        detail = finding.detail or {}
        covered = _exhausted_plan_items(
            reviewable=((finding, detail.get("reason"), "scientific_stop", detail),),
            restored=(), evidence=evidence, plan_sha256=plan_sha256,
        )
        if covered is not None and all((item.clause, item.reason_code) in offered for item in covered.open_items):
            digests.append(canonical_sha256(finding.model_dump(mode="json")))
    return digests


def _bound_outcome_requirements(
    plan: AnalysisPlan, evidence: Any,
) -> tuple[tuple[RequestedOutcomeRequirement, ...], str | None]:
    """Read the outcome judgments bound to the final plan."""
    from .scientific_plan_review_gate import SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID

    get_record = getattr(evidence, "get", None)
    record = get_record(SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID) if callable(get_record) else None
    if record is None:
        return _unreviewed_outcome_requirements(plan, Path(evidence.root))
    path = verified_run_evidence_path(Path(evidence.root), record)
    if path is None:
        raise ValueError("The scientific plan review no longer matches its evidence.")
    try:
        review = PlanScientificReview.model_validate_json(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError("The scientific plan review cannot be read.") from exc
    rows = review.facts.get(OUTCOME_REQUIREMENTS_FACT)
    if rows is None:
        return _unreviewed_outcome_requirements(plan, Path(evidence.root))
    if review.plan_sha256 != canonical_sha256(plan.model_dump(mode="json")) or not isinstance(rows, list):
        raise ValueError("The outcome judgments do not bind the plan under review.")
    return tuple(RequestedOutcomeRequirement.model_validate(row) for row in rows), review.context_sha256


def _unreviewed_outcome_requirements(
    plan: AnalysisPlan, root: Path,
) -> tuple[tuple[RequestedOutcomeRequirement, ...], str | None]:
    """Recheck legacy and non-interactive plans without granting an omission."""
    from ..planning.publication_readiness import requested_outcomes
    from ..planning.scientific_review import build_plan_scientific_review
    from ..research_context.typed import parse_research_context_json

    source = root / "research_context.json"
    if not source.is_file():
        return (), None
    try:
        context = parse_research_context_json(source.read_bytes())
    except OSError as exc:
        raise ValueError("The research context cannot be read.") from exc
    if len(requested_outcomes(context)) < 2:
        return (), None
    review = build_plan_scientific_review(context=context, plan=plan)
    rows = tuple(RequestedOutcomeRequirement.model_validate(row).model_copy(
        update={"omission_accepted": False},
    ) for row in review.facts[OUTCOME_REQUIREMENTS_FACT])
    return rows, review.context_sha256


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
    system = decision.confirmation_source == "system"
    record: dict[str, Any] = {
        "schema": "easyicu.human_review_decision/1",
        "review_id": decision.review_id,
        "authority_sha256": decision.authority_sha256,
        "decision": decision.decision,
        "claimed_reviewer": None if system else decision.reviewer,
        "claimed_decided_at": None if system else decision.decided_at,
        "reviewer_identity": None if system else reviewer_identity,
        "reviewer_identity_source": (
            "system" if system else "authenticated" if reviewer_identity else "unauthenticated_client_claim"
        ),
        "server_decided_at": datetime.now(timezone.utc).isoformat(),
        "note": decision.note,
        "request_sha256": canonical_sha256(request_payload),
        "decision_sha256": canonical_sha256(decision_payload),
    }
    if decision.decision == "approved" and (card := exhausted_plan_review((request,))):
        record["plan_review_open_items"] = card.model_dump(mode="json")["open_items"]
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
            self._prepare_execution_inputs()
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

        if any(decision.confirmation_source == "system" for decision in ordered) and (
            exhausted_plan_review(self._requests) is None
            or ordered[0].decision != "approved"
            or ordered[0].population_criterion_acceptances
        ):
            raise ValueError("system confirmation requires the exact recommended plan review")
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
        paused_handoff = self._plan_result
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
        inputs_prepared = False
        try:
            self._prepare_execution_inputs()
            inputs_prepared = True
            return self._finish(tuple(records))
        except Exception as exc:
            if approval_source is not None and not inputs_prepared and isinstance(exc, ValidationError):
                # The durable decision can be replayed against the same pause.
                # Execute and the later side-effect boundaries have not started.
                self._plan_result = paused_handoff
            else:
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
            and all(decision.confirmation_source is None for decision in ordered)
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

    def _prepare_execution_inputs(self) -> None:
        if self._human_review_prepare_inputs is not None:
            prepared = self._human_review_prepare_inputs(
                self._plan_result, self._approved_plan_sha256, self._approved_decision_sha256,
                self._approved_deferred_recipe_sha256
            )
            if self._approved_plan_sha256 and canonical_sha256(
                AnalysisPlan.model_validate(prepared.plan).model_dump(mode="json")
            ) != self._approved_plan_sha256:
                raise HumanReviewStateDrift("approved plan changed while binding execution input")
            self._plan_result = prepared

    def _finish(
        self,
        decisions: tuple[dict[str, Any], ...],
    ) -> WorkflowCompleted:
        if self._plan_result is None:
            raise RuntimeError("workflow cannot execute without a plan result")
        if decisions and exhausted_plan_review(self._requests) is not None:
            open_digests = frozenset(self._requests[0].payload["open_finding_sha256"])
            self._plan_result.findings = [
                finding.model_copy(update={
                    "severity": "warning",
                    "detail": {**finding.detail, "confirmed_open_plan_item": True},
                })
                if canonical_sha256(finding.model_dump(mode="json")) in open_digests else finding
                for finding in self._plan_result.findings
            ]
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


_CARRYABLE_DISPOSITIONS = frozenset({"attested", "covered"})
_CARRYABLE_PASSED_REASON_CODES = frozenset({
    "question_requirement_attested",
    "typed_plan_owner_present",
    "host_delivery_owner_present",
    "question_methods_clauses_covered",
})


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
    aim_role: NotRequired[str]
    deliverable_kinds: NotRequired[Sequence[str]]
    effect_measure: NotRequired[str]
    clause_quotes: NotRequired[Sequence[str]]
    uncovered_clauses: NotRequired[tuple[str, ...]]
    citing_step_ids: NotRequired[tuple[str, ...]]


def _requirement_key(row: Mapping[str, Any]) -> _RequirementKey:
    return normalize_question_quote(row["quote"]), row.get("effect_measure") or ""


@dataclass(frozen=True)
class _CarriedRequirement:
    """Host-captured prior claim and citing-step digests for revision carry-forward."""

    prior_disposition: str
    citing_step_hashes: tuple[tuple[str, str], ...]
    stated: Mapping[str, Any]
    judged_row: Mapping[str, Any]
    planning_context: Mapping[str, Any]


def _coerce_analysis_plan(plan: Any, run_dir: Path) -> AnalysisPlan | None:
    if isinstance(plan, AnalysisPlan):
        return plan
    if isinstance(plan, Mapping):
        try:
            return AnalysisPlan.model_validate(plan)
        except Exception:
            return None
    if plan is None:
        plan_path = run_dir / "agent_plan.json"
        if plan_path.is_file():
            try:
                return AnalysisPlan.model_validate(
                    json.loads(plan_path.read_text(encoding="utf-8"))
                )
            except Exception:
                return None
    return None


def _step_identity_digest(step: Any) -> str:
    """Structural identity digest of a citing plan step (id, method, inputs, outputs, role/owner)."""

    return canonical_sha256({
        "step_id": str(step.step_id),
        "method": str(step.method) if step.method is not None else None,
        "inputs": sorted(str(item) for item in (step.inputs or ())),
        "expected_outputs": sorted(str(item) for item in (step.expected_outputs or ())),
        "planned_analysis_role": str(step.planned_analysis_role),
        "scientific_action_id": (
            str(step.scientific_action_id) if step.scientific_action_id is not None else None
        ),
        "host_delivery_kind": (
            str(step.host_delivery_kind) if step.host_delivery_kind is not None else None
        ),
    })


def _plan_step_hashes(plan: AnalysisPlan | None) -> dict[str, str]:
    if plan is None:
        return {}
    return {str(step.step_id): _step_identity_digest(step) for step in plan.steps}


def _citing_step_ids(row: Mapping[str, Any]) -> tuple[str, ...]:
    """Collect every step id cited by a judged requirement row (readers, owners, deliverable owners)."""

    ids: list[str] = []

    def _collect_delivery(container: Any) -> None:
        if not isinstance(container, Mapping):
            return
        for step_id in container.get("owner_step_ids") or ():
            if isinstance(step_id, str) and step_id.strip():
                ids.append(step_id.strip())
        by_kind = container.get("owner_step_ids_by_kind")
        if isinstance(by_kind, Mapping):
            for kind_steps in by_kind.values():
                for step_id in kind_steps or ():
                    if isinstance(step_id, str) and step_id.strip():
                        ids.append(step_id.strip())

    for field_name in ("reading_step_ids", "owner_step_ids"):
        for step_id in row.get(field_name) or ():
            if isinstance(step_id, str) and step_id.strip():
                ids.append(step_id.strip())
    _collect_delivery(row.get("delivery"))
    for clause in row.get("clauses") or ():
        if isinstance(clause, Mapping):
            _collect_delivery(clause.get("evidence"))
    return tuple(sorted(dict.fromkeys(ids)))


def _read_planning_record(run_dir: Path, filename: str) -> dict[str, Any]:
    path = run_dir / filename
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _extract_planning_context(planning_record: Mapping[str, Any]) -> dict[str, Any] | None:
    schema_version = planning_record.get("schema_version")
    route = planning_record.get("route")
    denoted = planning_record.get("denoted_columns")
    coverage = planning_record.get("coverage")
    if (
        not isinstance(schema_version, str)
        or route not in ("family_template", "outline")
        or not isinstance(denoted, Mapping)
        or not isinstance(coverage, Mapping)
        or not isinstance(coverage.get("context_sha256"), str)
    ):
        return None
    context: dict[str, Any] = {
        "schema_version": schema_version,
        "route": route,
        "question": planning_record.get("question"),
        "denoted_columns": deepcopy(dict(denoted)),
        "sealed": list(planning_record.get("sealed") or ()),
        "context_sha256": str(coverage["context_sha256"]),
    }
    for optional_key in ("sealed_owner_concepts", "host_facts", "exposure_decisions", "named_concepts"):
        if optional_key in planning_record and planning_record[optional_key]:
            context[optional_key] = deepcopy(planning_record[optional_key])
    return context


def _find_stated_requirement(
    row: Mapping[str, Any], stated_items: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    row_id = row.get("id")
    row_key = _requirement_key(row)
    row_kind = row.get("kind") or ""
    for item in stated_items:
        if not isinstance(item, Mapping) or not isinstance(item.get("quote"), str):
            continue
        if item.get("id") == row_id and _requirement_key(item) == row_key:
            return item
    for item in stated_items:
        if not isinstance(item, Mapping) or not isinstance(item.get("quote"), str):
            continue
        if _requirement_key(item) == row_key and (not row_kind or (item.get("kind") or "") == row_kind):
            return item
    return None


def _build_carry_candidate(
    row: Mapping[str, Any],
    *,
    plan_hashes: Mapping[str, str],
    planning_record: Mapping[str, Any],
    planning_context: Mapping[str, Any] | None,
) -> _CarriedRequirement | None:
    disposition = row.get("disposition")
    if not isinstance(disposition, str) or planning_context is None:
        return None
    citing = _citing_step_ids(row)
    stated_items = planning_record.get("stated")
    if not isinstance(stated_items, Sequence):
        return None
    stated = _find_stated_requirement(row, stated_items)
    if stated is None:
        return None
    return _CarriedRequirement(
        prior_disposition=disposition,
        citing_step_hashes=tuple((step_id, plan_hashes[step_id]) for step_id in citing)
        if all(step_id in plan_hashes for step_id in citing) else (),
        stated=deepcopy(dict(stated)),
        judged_row=deepcopy(dict(row)),
        planning_context=deepcopy(dict(planning_context)),
    )


_RequirementJudgment = tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]


def _attempt_carry_forward(
    candidate: _CarriedRequirement,
    *,
    revised_plan: AnalysisPlan | None,
    revised_plan_hashes: Mapping[str, str],
    rejudge: Callable[[_CarriedRequirement], _RequirementJudgment],
) -> _RequirementJudgment:
    """Verify citing step identity and re-judge a carried-forward requirement on the revised plan."""

    if candidate.prior_disposition not in _CARRYABLE_DISPOSITIONS or not candidate.citing_step_hashes:
        return None, None, None
    if revised_plan is None or not revised_plan_hashes:
        return (
            None,
            None,
            "Omitted requirement could not be carried forward: revised plan was unavailable for step verification.",
        )
    missing_steps = [
        step_id for step_id, _digest in candidate.citing_step_hashes
        if step_id not in revised_plan_hashes
    ]
    if missing_steps:
        return (
            None,
            None,
            "Omitted requirement could not be carried forward: citing step(s) missing in revised plan: "
            + ", ".join(missing_steps)
            + ".",
        )
    changed_steps = [
        step_id for step_id, prev_digest in candidate.citing_step_hashes
        if revised_plan_hashes[step_id] != prev_digest
    ]
    if changed_steps:
        return (
            None,
            None,
            "Omitted requirement could not be carried forward: citing step(s) changed in revised plan: "
            + ", ".join(changed_steps)
            + ".",
        )

    row, record, failure = rejudge(candidate)
    if row is None:
        return None, None, failure
    allowed = {"covered"} if candidate.prior_disposition == "covered" else _CARRYABLE_DISPOSITIONS
    if row["disposition"] not in allowed:
        return (
            None, None, "Omitted requirement failed re-judgment on the revised plan "
            f"(disposition={row['disposition']}, reason={row['reason_code']}).",
        )
    if not _citing_step_ids(row):
        return None, None, "Omitted requirement failed re-judgment on the revised plan (no citing steps confirmed)."
    return {**row, "carried_forward_by_host": True}, record, None


def _rejudge_omitted_requirement(
    candidate: _CarriedRequirement,
    *,
    revised_plan: AnalysisPlan,
    revised_planning_record: Mapping[str, Any],
    question: str | None,
) -> _RequirementJudgment:
    from ..planning.question_requirements import QuestionRequirementsError, judge_recorded_requirements

    ctx = candidate.planning_context
    denoted: dict[str, list[str]] = {
        str(concept): [str(col) for col in columns]
        for concept, columns in (ctx.get("denoted_columns") or {}).items()
        if isinstance(columns, list)
    }
    for concept, columns in (revised_planning_record.get("denoted_columns") or {}).items():
        if isinstance(columns, list):
            denoted[str(concept)] = sorted({*denoted.get(str(concept), ()), *(str(c) for c in columns)})
    sealed_owner_concepts: dict[str, list[str]] = {
        str(method): [str(concept) for concept in concepts]
        for method, concepts in (ctx.get("sealed_owner_concepts") or {}).items()
        if isinstance(concepts, list)
    }
    for method, concepts in (revised_planning_record.get("sealed_owner_concepts") or {}).items():
        if isinstance(concepts, list):
            sealed_owner_concepts[str(method)] = sorted(
                {*sealed_owner_concepts.get(str(method), ()), *(str(c) for c in concepts)}
            )
    host_facts = list(revised_planning_record.get("host_facts") or ctx.get("host_facts") or ())
    stated_copy = deepcopy(dict(candidate.stated))
    judged_seed = {
        "gap_verification": None,
        "gap_fact": None,
        **deepcopy(dict(candidate.judged_row)),
        "id": stated_copy["id"],
    }
    carry_record: dict[str, Any] = {
        "schema_version": ctx["schema_version"],
        "route": ctx["route"],
        "question": ctx.get("question") or question or revised_plan.research_question,
        "stated": [stated_copy],
        "named_concepts": list(revised_planning_record.get("named_concepts") or ctx.get("named_concepts") or ()),
        "denoted_columns": denoted,
        "sealed": list(ctx.get("sealed") or ()),
        **({"sealed_owner_concepts": sealed_owner_concepts} if sealed_owner_concepts else {}),
        **({"host_facts": host_facts} if host_facts else {}),
        "exposure_decisions": revised_planning_record.get("exposure_decisions", ctx.get("exposure_decisions", [])),
        "compiled_plan_sha256": revised_planning_record.get("compiled_plan_sha256"),
        "question_effect_measures": [],
        "judged": [judged_seed],
        "coverage": {"context_sha256": ctx["context_sha256"]},
    }
    try:
        judgment = judge_recorded_requirements(
            carry_record,
            plan=revised_plan,
            question=question,
        )
    except (QuestionRequirementsError, KeyError, TypeError, ValueError) as exc:
        return (
            None,
            None,
            f"Omitted requirement failed re-judgment on the revised plan ({type(exc).__name__}).",
        )
    if len(judgment.judged) != 1:
        return (
            None,
            None,
            "Omitted requirement failed re-judgment on the revised plan (unexpected judgment cardinality).",
        )
    return judgment.judged[0].row(), judgment.record, None


def _next_available_requirement_id(preferred: str, used_ids: set[str]) -> str:
    if preferred and preferred not in used_ids:
        return preferred
    for idx in range(1, 7):
        candidate_id = f"r{idx}"
        if candidate_id not in used_ids:
            return candidate_id
    suffix = 7
    while f"r{suffix}" in used_ids:
        suffix += 1
    return f"r{suffix}"


def _restore_decomposed_sentence(
    candidate: _CarriedRequirement,
    *,
    revised_plan: AnalysisPlan,
    revised_planning_record: Mapping[str, Any],
    question: str | None,
) -> dict[str, Any] | None:
    """Recover a failed extraction from complete, freshly verified child quotes."""
    from ..planning.question_requirements import (
        INVALID_REQUIREMENT_CLAUSES,
        QuestionRequirement,
        QuestionRequirementsError,
        judge_recorded_requirements,
    )

    stated = candidate.stated
    if (
        stated.get("extraction_issue") != INVALID_REQUIREMENT_CLAUSES
        or stated.get("analysis_exposures")
        or stated.get("gap")
    ):
        return None
    source = QuestionQuoteMatcher(question or revised_plan.research_question).find_unique(stated["quote"])
    if source is None:
        return None
    try:
        revised = judge_recorded_requirements(revised_planning_record, plan=revised_plan, question=question)
    except (QuestionRequirementsError, KeyError, TypeError, ValueError):
        return None
    matcher = QuestionQuoteMatcher(stated["quote"])
    fragments = []
    for entry in revised.judged:
        if entry.disposition != "covered" or not entry.verified_by_host or not entry.owner_step_ids:
            continue
        span = matcher.find_unique(entry.quoted_text)
        if span is not None:
            fragments.append((span.start, span.end, entry))
    fragments.sort(key=lambda fragment: (fragment[0], -fragment[1]))
    clauses = []
    kinds = set()
    cursor = 0
    for start, end, entry in fragments:
        if start < cursor:
            continue
        cursor = end
        kinds.add(entry.requirement.kind)
        clauses.append({
            "quote": entry.quoted_text, "disposition": "covered", "reason_code": entry.reason_code,
            "evidence": {
                "source": "host_verified",
                "source_ref": "question_requirements.json",
                "owner_step_ids": list(entry.owner_step_ids),
            },
        })
    if len(clauses) < 2 or ("analysis" != stated["kind"] and stated["kind"] not in kinds):
        return None
    try:
        QuestionRequirement.model_validate({
            "id": stated["id"], "kind": "analysis", "quote": stated["quote"], "coverage": "plan",
            "clauses": [clause["quote"] for clause in clauses],
        })
    except ValidationError:
        # The source-span validator rejects any substantive text left between quotes.
        return None
    return {
        **candidate.judged_row,
        "disposition": "covered", "reason_code": "question_methods_clauses_covered",
        "verified_by_host": True, "restored_by_host": True, "clauses": clauses,
        "quote": source.text, "quote_span": {"start": source.start, "end": source.end},
        "gap_fact": None,
        "owner_step_ids": list(dict.fromkeys(
            step_id for clause in clauses for step_id in clause["evidence"]["owner_step_ids"]
        )),
    }


def _attested_row_index(judged: Sequence[Mapping[str, Any]], key: _RequirementKey) -> int | None:
    return next((
        index for index, row in enumerate(judged)
        if row.get("disposition") == "attested"
        and row.get("verified_by_host") is not True
        and not row.get("restored_by_host")
        and isinstance(row.get("quote"), str)
        and _requirement_key(row) == key
    ), None)


def _persist_carried_rows(
    path: Path,
    record: Mapping[str, Any],
    carried_entries: Sequence[tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    """Write host-carried, re-judged requirement rows into the review record for audit."""

    base: dict[str, Any] = (
        deepcopy(dict(record))
        if record
        else {**deepcopy(carried_entries[0][1]), "judged": []}
    )
    judged = [dict(row) for row in base.get("judged", ())]
    used_ids = {str(row.get("id") or "") for row in judged}
    coverage = base.get("coverage")
    coverage_records = (
        list(coverage.get("records") or ())
        if isinstance(coverage, Mapping)
        else None
    )
    for carried_row, judgment_record in carried_entries:
        original_id = str(carried_row.get("id") or "")
        attested = (
            _attested_row_index(judged, _requirement_key(carried_row)) if carried_row.get("restored_by_host") else None
        )
        replaced_id = judged[attested].get("id") if attested is not None else None
        assigned_id = replaced_id or _next_available_requirement_id(original_id, used_ids)
        used_ids.add(assigned_id)
        row = {**carried_row, "id": assigned_id}
        if attested is None:
            judged.append(row)
        else:
            judged[attested] = {**row, "plan_claim": _plan_claim(judged[attested])}
            if coverage_records is not None and replaced_id:
                prefix = f"question:{replaced_id}:"
                coverage_records = [
                    value for value in coverage_records
                    if not str(value.get("requirement_id") or "").startswith(prefix)
                ]
        if coverage_records is not None and isinstance(judgment_record.get("coverage"), Mapping):
            for cov_row in judgment_record["coverage"].get("records") or ():
                if not isinstance(cov_row, Mapping):
                    continue
                cov_copy = dict(cov_row)
                req_id = str(cov_copy.get("requirement_id") or "")
                if assigned_id != original_id and original_id and req_id.startswith(f"question:{original_id}:"):
                    cov_copy["requirement_id"] = f"question:{assigned_id}:" + req_id[len(f"question:{original_id}:"):]
                coverage_records.append(cov_copy)
    if coverage_records is not None and isinstance(coverage, Mapping):
        base["coverage"] = {
            **coverage,
            "records": coverage_records,
            "complete": all(row.get("status") == "covered" for row in coverage_records),
        }
    updated = {**base, "judged": judged}
    path.write_text(
        json.dumps(updated, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return updated


@dataclass(frozen=True)
class _ObservedRequirement:
    feedback: _RequirementRepair
    clauses: frozenset[str]
    verified: bool
    kind: str
    deliverable_kinds: tuple[str, ...]
    exposure_choice: bool = False
    disposition: str = ""
    carry_candidate: _CarriedRequirement | None = None

    @classmethod
    def from_feedback(
        cls,
        feedback: _RequirementRepair,
        *,
        verified: bool,
        exposure_choice: bool = False,
        disposition: str = "",
        carry_candidate: _CarriedRequirement | None = None,
    ) -> _ObservedRequirement:
        return cls(
            feedback=feedback,
            clauses=frozenset(
                re.sub(r"^(?:and |并)", "", normalize_question_quote(clause))
                for clause in feedback.get("clause_quotes") or ()
            ),
            verified=verified,
            kind=feedback.get("kind") or "",
            deliverable_kinds=tuple(sorted(feedback.get("deliverable_kinds") or ())),
            exposure_choice=exposure_choice,
            disposition=disposition,
            carry_candidate=carry_candidate,
        )


def _unmatched_observed(
    previous: Sequence[_ObservedRequirement], current: Sequence[_ObservedRequirement],
) -> list[_ObservedRequirement]:
    """Match distinct siblings, allowing a later judgment to add clauses."""
    assigned: dict[int, int] = {}

    def match(index: int, seen: set[int]) -> bool:
        prior = previous[index]
        for position, row in enumerate(current):
            if position in seen:
                continue
            if prior.feedback.get("aim_role") == "primary" and row.feedback.get("aim_role") != "primary":
                continue
            if not row.exposure_choice:
                if row.disposition == "attested" and prior.disposition != "attested":
                    continue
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

    return [row for index, row in enumerate(previous) if not match(index, set())]


def _unmatched_requirements(
    previous: Sequence[_ObservedRequirement], current: Sequence[_ObservedRequirement],
) -> list[_RequirementRepair]:
    return [row.feedback for row in _unmatched_observed(previous, current)]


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
    offer_exhausted_review: bool = False
    history: list[_Feedback] = field(default_factory=list)
    observed: list[dict[_RequirementKey, list[_ObservedRequirement]]] = field(default_factory=list)
    pending_observed: dict[_RequirementKey, list[_ObservedRequirement]] | None = None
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
        "Host plan repair feedback (JSON data). Fix the failed checks and re-emit the full "
        "question_requirements list verbatim, keeping every prior covered, attested, and quoted "
        "requirement in the requirement record. Preserve the original study question, "
        "source, outcome, estimand and human decisions. A quote is evidence of what the user "
        "asked. Preserve host-verified classifications. Correct an unverified classification "
        "without dropping or weakening the quoted requirement.\n"
        + json.dumps([feedback.payload() for feedback in state.history], ensure_ascii=False, separators=(",", ":"))
    )


def _row_to_observed(
    row: Mapping[str, Any],
    *,
    plan_hashes: Mapping[str, str],
    planning_record: Mapping[str, Any],
    planning_context: Mapping[str, Any] | None,
) -> tuple[_RequirementKey, _ObservedRequirement, bool] | None:
    if row.get("kind") == "outcome":
        # Host endpoint rows are recomputed on the new plan.
        return None
    disposition = str(row.get("disposition") or "")
    if disposition in {
        "covered_by_default_section",
        "adopted_default_with_limitation",
    }:
        return None
    has_exposure_choice = bool(row.get("exposure_choice"))
    verdict = row.get("gap_verification")
    host_verified = row.get("verified_by_host") is True or has_exposure_choice
    # An exposure-choice row changes the estimand and produces its own human-choice stop,
    # so it is kept in ``present`` as host-verified without entering ``unresolved``.
    uncovered = not has_exposure_choice and disposition == "not_covered" and host_verified
    unverified_gap = not has_exposure_choice and disposition == "capability_gap" and verdict != "verified"
    carryable_attested = disposition == "attested" and not row.get("restored_by_host")
    if not (host_verified or unverified_gap or carryable_attested):
        return None
    kinds = row.get("deliverable_kinds")
    if kinds is None and row.get("kind") in {"analysis", "delivery"} and not row.get("concepts"):
        # A bad gap can attach a concept to an otherwise delivery-only
        # quote. The check's verdict cannot redefine the requested output.
        kinds = neutral_delivery_kinds(row["quote"])
    clauses = tuple(clause["quote"] for clause in row.get("clauses", ()))
    citing = _citing_step_ids(row)
    feedback: _RequirementRepair = {
        "requirement_id": row["id"], "quote": row["quote"], "gap": row.get("gap"),
        "host_verdict": verdict or disposition, "host_fact": row.get("gap_fact"),
        **({"reason_code": row["reason_code"]} if row.get("reason_code") else {}),
        **({"kind": row["kind"]} if row.get("kind") else {}),
        **({"aim_role": row["aim_role"]} if row.get("aim_role") else {}),
        **({"deliverable_kinds": kinds} if kinds else {}),
        **({"effect_measure": row["effect_measure"]} if row.get("effect_measure") else {}),
        **({"citing_step_ids": citing} if citing else {}),
        "clause_quotes": clauses,
        "uncovered_clauses": tuple(
            clause["quote"] for clause in row.get("clauses", ())
            if clause["disposition"] == "not_covered"
        ),
    }
    carry_candidate = _build_carry_candidate(
        row,
        plan_hashes=plan_hashes,
        planning_record=planning_record,
        planning_context=planning_context,
    )
    observed = _ObservedRequirement.from_feedback(
        feedback,
        verified=host_verified,
        exposure_choice=has_exposure_choice,
        disposition=disposition,
        carry_candidate=carry_candidate,
    )
    return _requirement_key(feedback), observed, (uncovered or unverified_gap)


def check_plan_requirements_for_repair(
    run_dir: Path,
    requests: Sequence[HumanReviewRequest],
    *,
    plan: Any = None,
    question: str | None = None,
) -> tuple[_RequirementRepair, ...]:
    """Read the host's judgment of the final shaped plan before it can pause.

    The host re-judges dropped requirements on the revised plan. Unchanged citing
    steps can carry forward a prior attestation. A fresh host-verified judgment
    can restore a covered statement after its owners have changed. Remaining
    omissions retry with located feedback and restore as approval stops.
    """
    from ..planning.question_requirements import (
        QUESTION_REQUIREMENTS_FILENAME,
        QUESTION_REQUIREMENTS_REVIEW_FILENAME,
        QUESTION_REQUIREMENT_APPROVAL_STOPS,
    )

    state = _ACTIVE_REPAIR.get()
    if state is None or not state.planner_started:
        return ()
    reasons = {request.payload.get("reason") for request in requests}
    if reasons.intersection(DELIVERY_APPROVAL_STOPS):
        return ()
    has_requirement_stop = bool(reasons.intersection(QUESTION_REQUIREMENT_APPROVAL_STOPS.values()))
    path = run_dir / QUESTION_REQUIREMENTS_REVIEW_FILENAME
    record = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    rows = record.get("judged", ())
    revised_plan = _coerce_analysis_plan(plan, run_dir)
    plan_hashes = _plan_step_hashes(revised_plan)
    planning_record = _read_planning_record(run_dir, QUESTION_REQUIREMENTS_FILENAME)
    planning_context = _extract_planning_context(planning_record)
    present: dict[_RequirementKey, list[_ObservedRequirement]] = defaultdict(list)
    unresolved: list[_RequirementRepair] = []
    for row in rows:
        parsed = _row_to_observed(
            row,
            plan_hashes=plan_hashes,
            planning_record=planning_record,
            planning_context=planning_context,
        )
        if parsed is None:
            continue
        key, observed, is_unresolved = parsed
        if key[0]:
            present[key].append(observed)
        if is_unresolved:
            unresolved.append(observed.feedback)
    if not state.observed and not has_requirement_stop:
        if present:
            state.pending_observed = present
        return ()

    # Carry forward omitted requirements whose prior review judged attested/covered,
    # whose citing steps still exist with unchanged structural identity, and that
    # pass re-judgment by the unchanged judge on the revised plan.
    carried_entries: list[tuple[dict[str, Any], dict[str, Any]]] = []
    carry_failure_facts: dict[tuple[_RequirementKey, str], str] = {}
    restoration_rows: dict[tuple[_RequirementKey, str], dict[str, Any]] = {}
    judgments: dict[str, _RequirementJudgment] = {}

    def rejudge(candidate: _CarriedRequirement) -> _RequirementJudgment:
        assert revised_plan is not None
        key = canonical_sha256((candidate.stated, candidate.judged_row, candidate.planning_context))
        if key not in judgments:
            judgments[key] = _rejudge_omitted_requirement(
                candidate, revised_plan=revised_plan, revised_planning_record=planning_record, question=question,
            )
        return judgments[key]

    for snapshot in reversed(state.observed):
        for key, previous in snapshot.items():
            missing_obs = _unmatched_observed(previous, present.get(key, ()))
            for prior in missing_obs:
                candidate = prior.carry_candidate
                if candidate is None:
                    continue
                rejudged_row, judgment_record, failure_fact = _attempt_carry_forward(
                    candidate,
                    revised_plan=revised_plan,
                    revised_plan_hashes=plan_hashes,
                    rejudge=rejudge,
                )
                if rejudged_row is None and revised_plan is not None:
                    rejudged_row = _restore_decomposed_sentence(
                        candidate, revised_plan=revised_plan,
                        revised_planning_record=planning_record, question=question,
                    )
                    if rejudged_row is not None:
                        # Each child already contributes its own coverage rows.
                        judgment_record = {}
                if rejudged_row is None and revised_plan is not None and not candidate.stated.get("gap"):
                    row, fresh_record, _ = rejudge(candidate)
                    if row is not None:
                        if stated_clauses := candidate.stated.get("clauses"):
                            row = {**row, "stated_clauses": stated_clauses}
                        if row["disposition"] in {"covered", "covered_by_default_section"}:
                            rejudged_row = {**row, "restored_by_host": True}
                            judgment_record = fresh_record
                        else:
                            restoration_rows[(key, prior.feedback["requirement_id"])] = row
                if rejudged_row is None:
                    restored = restoration_rows.setdefault((key, prior.feedback["requirement_id"]), {})
                    for field in ("concepts", "aim_role", "analysis_exposures"):
                        if value := candidate.stated.get(field):
                            restored[field] = value
                    if clauses := candidate.stated.get("clauses"):
                        restored["stated_clauses"] = clauses
                if rejudged_row is not None and judgment_record is not None:
                    carried_entries.append((rejudged_row, judgment_record))
                    carried_obs = _row_to_observed(
                        rejudged_row,
                        plan_hashes=plan_hashes,
                        planning_record={"stated": [candidate.stated]},
                        planning_context=candidate.planning_context,
                    )
                    if carried_obs is not None and carried_obs[0][0]:
                        present[carried_obs[0]].append(carried_obs[1])
                elif failure_fact is not None:
                    carry_failure_facts.setdefault((key, prior.kind), failure_fact)

    if carried_entries:
        record = _persist_carried_rows(path, record, carried_entries)

    omitted_by_key: dict[_RequirementKey, list[_RequirementRepair]] = {}
    for snapshot in state.observed:
        for key, previous in snapshot.items():
            missing_obs = _unmatched_observed(previous, present.get(key, ()))
            if len(missing_obs) > len(omitted_by_key.get(key, ())):
                enriched: list[_RequirementRepair] = []
                for prior in missing_obs:
                    item = dict(prior.feedback)
                    failure_fact = carry_failure_facts.get((key, prior.kind))
                    if failure_fact:
                        item["host_fact"] = failure_fact
                    enriched.append(item)  # type: ignore[arg-type]
                omitted_by_key[key] = enriched
    omitted = [item for missing in omitted_by_key.values() for item in missing]
    if not unresolved and not omitted:
        if present:
            state.pending_observed = present
        return ()
    feedback = _Feedback(QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"], (*unresolved, *omitted))
    if state.retry(feedback):
        state.observed.append(present)
        state.pending_observed = None
        raise _RetryPlan()
    if omitted:
        _restore_omitted_rows(path, record, omitted, restoration_rows)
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


def _restore_omitted_rows(
    path: Path, record: Mapping[str, Any], omitted: Sequence[_RequirementRepair],
    restoration_rows: Mapping[tuple[_RequirementKey, str], Mapping[str, Any]] | None = None,
) -> None:
    """Put each dropped requirement back into the review record, marked as the host's doing."""

    from ..planning.question_requirements import QUESTION_REQUIREMENT_APPROVAL_STOPS

    judged = [dict(row) for row in record.get("judged", ())]
    used_ids = {str(row.get("id") or "") for row in judged}
    for item in omitted:
        gap = item.get("gap")
        item_key = _requirement_key(item)
        attested_index = _attested_row_index(judged, item_key)
        assigned_id = (
            (judged[attested_index].get("id") if attested_index is not None else None)
            or _next_available_requirement_id(item["requirement_id"], used_ids)
        )
        used_ids.add(str(assigned_id))
        current = (restoration_rows or {}).get((item_key, item["requirement_id"]), {})
        row: dict[str, Any] = {
            **current,
            "id": assigned_id,
            "quote": item["quote"],
            "disposition": "capability_gap" if gap is not None else "not_covered",
            "verified_by_host": gap is None, "restored_by_host": True,
            "clauses": current.get("clauses") or [
                {"quote": quote, "disposition": "not_covered"}
                for quote in item.get("uncovered_clauses", ())
            ],
        }
        if gap is not None:
            row.update(gap=gap, gap_verification=item["host_verdict"], gap_fact=item.get("host_fact"))
        elif item.get("host_fact"):
            row["gap_fact"] = item["host_fact"]
        for key in ("kind", "aim_role", "reason_code", "effect_measure", "deliverable_kinds"):
            if item.get(key):
                row[key] = item[key]
        if gap is None and row.get("reason_code") in _CARRYABLE_PASSED_REASON_CODES:
            row["reason_code"] = QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"]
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


@contextmanager
def preplan_design_requests(context, *, brief, figure_strategy, execution_tier):
    """Compute independent frozen-context products while the host prepares planning inputs."""
    requests = {
        "brief": partial(brief, context, execution_tier=execution_tier),
        "figure_strategy": partial(figure_strategy, context),
    }
    workers = scientific_stage_concurrency() - 1  # The caller handles literature and know-how.
    if workers == 0:
        yield requests
        return
    with ThreadPoolExecutor(max_workers=min(workers, len(requests))) as executor:
        futures = {name: executor.submit(copy_context().run, run) for name, run in requests.items()}
        try:
            yield {name: future.result for name, future in futures.items()}
        finally:
            for future in futures.values():
                future.cancel()


def run_plan_with_repairs(
    run: Callable[[], _T],
    *,
    check_failure: Callable[[Exception], Mapping[str, Any]],
    notify: Callable[[int], None],
    enabled: bool = True,
    offer_exhausted_review: bool = False,
    max_repairs: int = PLAN_REPAIR_LIMIT,
) -> tuple[_T, PlanRepairReceipt | None]:
    """Keep the child job and provider task while trying fresh internal drafts."""
    if not 0 <= max_repairs <= PLAN_REPAIR_LIMIT:
        raise ValueError("plan repair budget exceeds its allowed range")
    limit = automatic_retry_limit(max_repairs) if enabled else 0
    if not limit:
        return run(), None
    from ..planning.preplan_literature import preplan_literature_repair_scope

    state = _Repair(limit, offer_exhausted_review=offer_exhausted_review)
    token = _ACTIVE_REPAIR.set(state)
    try:
        with preplan_literature_repair_scope():
            while True:
                state.planner_started = False
                state.pending_observed = None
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
                    if state.pending_observed:
                        state.observed.append(state.pending_observed)
                        state.pending_observed = None
                # Report the repair before sending another Planner request. A
                # cancellation raised by the host here never starts a new draft.
                notify(len(state.history))
    finally:
        _ACTIVE_REPAIR.reset(token)
