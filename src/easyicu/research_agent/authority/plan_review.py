"""Typed authority packet for human approval of an analysis plan.

Human approval is meaningful only when it binds the complete scientific plan
and the execution identity that will carry it out.  This module owns that
packet so the workflow cannot accidentally fall back to signing a short list
of step ids or a finding message.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator, model_serializer, model_validator

from ..canonical_json import canonical_sha256
from ..contracts.frozen_payload import freeze_payload, thaw_payload
from ..schema import AnalysisPlan


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ReviewExecutionAuthority(BaseModel):
    """Execution identity attached by the production pipeline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["easyicu.review_execution_authority/1"] = (
        "easyicu.review_execution_authority/1"
    )
    pipeline_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    submission_profile_ref: str | None = Field(default=None, min_length=1)
    capability_activation_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    run_input_capsule_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class PlanReviewAuthority(BaseModel):
    """Canonical, self-verifying snapshot of what a reviewer approves."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["easyicu.plan_review_authority/1"] = (
        "easyicu.plan_review_authority/1"
    )
    analysis_plan_schema_version: Literal["easyicu.analysis_plan/1"] = (
        "easyicu.analysis_plan/1"
    )
    plan_payload: Mapping[str, Any]
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    evidence_sha256: Mapping[str, str] = Field(default_factory=dict, validate_default=True)
    execution: ReviewExecutionAuthority | None = None

    @field_validator("evidence_sha256")
    @classmethod
    def _validate_evidence_digests(cls, value: Mapping[str, str]) -> Mapping[str, str]:
        cleaned: dict[str, str] = {}
        for raw_id, raw_digest in value.items():
            evidence_id = str(raw_id).strip()
            digest = str(raw_digest).strip()
            if not evidence_id:
                raise ValueError("review evidence ids must be non-empty")
            if not _SHA256_RE.fullmatch(digest):
                raise ValueError(
                    f"review evidence {evidence_id!r} must have a SHA-256 digest"
                )
            cleaned[evidence_id] = digest
        return freeze_payload(dict(sorted(cleaned.items())))

    @field_validator("plan_payload")
    @classmethod
    def _freeze_plan(cls, value: Mapping[str, Any]) -> Mapping[str, Any]:
        return freeze_payload(value)

    @field_serializer("plan_payload", "evidence_sha256")
    def _wire_payload(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return thaw_payload(value)

    @model_validator(mode="after")
    def _plan_digest_matches_payload(self) -> "PlanReviewAuthority":
        if canonical_sha256(thaw_payload(self.plan_payload)) != self.plan_sha256:
            raise ValueError("plan_sha256 does not bind plan_payload")
        return self

    @classmethod
    def create(
        cls,
        *,
        plan: AnalysisPlan | Mapping[str, Any],
        evidence_sha256: Mapping[str, str] | None = None,
        execution: ReviewExecutionAuthority | Mapping[str, Any] | None = None,
    ) -> "PlanReviewAuthority":
        """Validate and freeze one complete typed plan for review.

        A loose object with only ``revision`` or ``step_id`` fields is refused:
        accepting it would silently recreate the partial-signature bug this
        authority packet exists to close.
        """

        if isinstance(plan, AnalysisPlan):
            typed_plan = plan
        elif isinstance(plan, Mapping):
            typed_plan = AnalysisPlan.model_validate(dict(plan))
        else:
            raise TypeError(
                "human review requires a complete AnalysisPlan or its mapping"
            )
        plan_payload = typed_plan.model_dump(mode="json")
        return cls(
            plan_payload=plan_payload,
            plan_sha256=canonical_sha256(plan_payload),
            evidence_sha256=dict(evidence_sha256 or {}),
            execution=execution,
        )


class HumanReviewRequest(BaseModel):
    """Digest-bound pause request; it carries no authority by itself."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    review_id: str = Field(pattern=r"^review-[0-9a-f]{16}$")
    kind: Literal["protocol_claim", "capability_request", "scientific_stop"]
    summary: str = Field(min_length=1, max_length=1_000)
    authority_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload: dict[str, Any]

    @model_validator(mode="after")
    def _id_binds_payload(self) -> "HumanReviewRequest":
        expected = (
            "review-" + canonical_sha256(self.model_dump(exclude={"review_id"}))[:16]
        )
        if self.review_id != expected:
            raise ValueError("human-review id does not bind request contents")
        return self

    @classmethod
    def create(
        cls,
        *,
        kind: Literal["protocol_claim", "capability_request", "scientific_stop"],
        summary: str,
        authority_sha256: str,
        payload: Mapping[str, Any],
    ) -> "HumanReviewRequest":
        body = {
            "kind": kind,
            "summary": summary,
            "authority_sha256": authority_sha256,
            "payload": dict(payload),
        }
        return cls(review_id="review-" + canonical_sha256(body)[:16], **body)


class HumanReviewDecision(BaseModel):
    """An operator decision or system confirmation bound to the paused request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    review_id: str
    authority_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    decision: Literal["approved", "rejected"]
    reviewer: str = Field(min_length=1, max_length=200)
    decided_at: str = Field(min_length=1, max_length=80)
    note: str = Field(default="", max_length=1_000)
    population_criterion_acceptances: tuple[str, ...] = Field(
        default=(), max_length=100,
    )
    confirmation_source: Literal["system"] | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_serializer(mode="wrap")
    def _serialize_decision(self, handler):
        result = handler(self)
        if not self.population_criterion_acceptances:
            result.pop("population_criterion_acceptances", None)
        return result


class PlanReviewOpenItem(BaseModel):
    """A clause or gate left unresolved by the executable plan."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    clause: str = Field(min_length=1)
    reason_code: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class ExhaustedPlanReview(BaseModel):
    """Digest-bound review of the covered portion of a plan."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    recommended_option: Literal["proceed_with_covered_plan"] = "proceed_with_covered_plan"
    confirm_action: Literal["confirm_plan_review"] = "confirm_plan_review"
    open_items: tuple[PlanReviewOpenItem, ...] = Field(min_length=1)


def exhausted_plan_review(requests: Sequence[HumanReviewRequest]) -> ExhaustedPlanReview | None:
    """Recognize the host's sole partial-plan review request."""

    if len(requests) != 1:
        return None
    request = requests[0]
    payload = request.payload
    if payload.get("reason") != "operator_plan_approval_required" or payload.get("approval_allowed") is not True:
        return None
    raw = payload.get("exhausted_plan_review")
    return ExhaustedPlanReview.model_validate(raw) if raw is not None else None


def recommended_plan_review_decision(request: HumanReviewRequest) -> HumanReviewDecision:
    """Choose the offered recommendation under the host's system identity."""

    if exhausted_plan_review((request,)) is None:
        raise ValueError("no recommended plan review is available")
    return HumanReviewDecision(
        review_id=request.review_id,
        authority_sha256=request.authority_sha256,
        decision="approved",
        reviewer="easyicu_system",
        decided_at=datetime.now(timezone.utc).isoformat(),
        confirmation_source="system",
    )


__all__ = [
    "ExhaustedPlanReview",
    "HumanReviewDecision",
    "HumanReviewRequest",
    "PlanReviewAuthority",
    "PlanReviewOpenItem",
    "ReviewExecutionAuthority",
    "exhausted_plan_review",
    "recommended_plan_review_decision",
]
