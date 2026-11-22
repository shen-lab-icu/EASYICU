"""A revision whose non-blocking review items did not shrink must not stop an approvable plan."""

from __future__ import annotations

from easyicu.research_agent.orchestration.workflow import HumanReviewPending, HumanReviewRequest
from easyicu.webserver.agent_pipeline_runs import _mark_nonconvergent_plan_revision

CODES = ["ITEM_A", "ITEM_B"]


def _pending() -> HumanReviewPending:
    return HumanReviewPending(
        run_id="synthetic-revision", thread_id="synthetic-thread", run_dir="synthetic",
        requests=(HumanReviewRequest.create(
            kind="scientific_stop", summary="Review the revised plan.",
            authority_sha256="a" * 64,
            payload={"reason": "plan_scientific_changes_required"},
        ),),
    )


def _review(*, approval_allowed: bool | None) -> dict:
    review: dict = {"facts": {"remediation_buckets": {"agent_plan_revision": list(CODES)}}}
    if approval_allowed is not None:
        review["approval_allowed"] = approval_allowed
    return review


def test_no_blocker_left_records_the_nonconvergence_without_stopping_approval():
    result = _mark_nonconvergent_plan_revision(
        _pending(), source_codes=CODES, current_review=_review(approval_allowed=True),
    )
    payload = result.requests[0].payload

    assert payload["reason"] != "agent_plan_revision_nonconvergent"
    assert payload.get("approval_allowed") is not False
    log = payload["revision_log"]
    assert log[-1]["event"] == "agent_plan_revision_not_converged_non_blocking"
    assert log[-1]["current_agent_plan_revision_codes"] == sorted(CODES)


def test_a_blocker_that_did_not_shrink_still_stops_approval():
    for approval_allowed in (False, None):
        result = _mark_nonconvergent_plan_revision(
            _pending(), source_codes=CODES, current_review=_review(approval_allowed=approval_allowed),
        )
        payload = result.requests[0].payload
        assert payload["reason"] == "agent_plan_revision_nonconvergent"
        assert payload["approval_allowed"] is False


def test_a_shrinking_revision_is_left_alone():
    result = _mark_nonconvergent_plan_revision(
        _pending(), source_codes=CODES,
        current_review={"approval_allowed": True,
                        "facts": {"remediation_buckets": {"agent_plan_revision": ["ITEM_A"]}}},
    )
    assert "revision_log" not in result.requests[0].payload
