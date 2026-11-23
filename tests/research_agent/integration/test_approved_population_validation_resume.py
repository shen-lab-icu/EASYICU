"""Keep an approved review answerable when its cohort input fails validation."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.authority.plan_lifecycle import (
    NormalizedPlan,
    ProposedPlan,
    approve_normalized_plan_for_execution,
    persist_normalized_plan,
)
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.orchestration.workflow import (
    HumanReviewDecision,
    build_pipeline_workflow,
    human_review_requests_for_plan,
)
from easyicu.research_agent.schema import AnalysisPlan


def test_approved_cohort_validation_stops_before_execution_and_can_resume(tmp_path):
    plan = AnalysisPlan(research_question="Describe the synthetic analysis set.", steps=[])
    evidence = EvidenceStore(tmp_path)
    normalized = NormalizedPlan.create(
        proposed=ProposedPlan.create(plan=plan, source="synthetic"),
        plan=plan, transformation_receipts=(),
    )
    persist_normalized_plan(run_dir=tmp_path, evidence=evidence, normalized=normalized)
    handoff = SimpleNamespace(
        aborted_result=None, plan=plan, evidence=evidence, plan_path=tmp_path / "analysis_plan.json",
    )
    def review(reviewed):
        return human_review_requests_for_plan(
            findings=[], plan=reviewed.plan, evidence=reviewed.evidence, require_plan_review=True,
        )

    requests = review(handoff)
    (request,) = requests
    decision = HumanReviewDecision(
        review_id=request.review_id, authority_sha256=request.authority_sha256,
        decision="approved", reviewer="synthetic-reviewer", decided_at="2026-11-23T00:00:00Z",
    )
    calls = []

    def commit(_records):
        approve_normalized_plan_for_execution(
            run_dir=tmp_path, evidence=evidence, revision=plan.revision, review_requests=requests,
            decision_set_sha256=canonical_sha256([decision.model_dump(mode="json")]),
        )

    def prepare(reviewed, *_digests):
        calls.append("prepare")
        if calls == ["prepare"]:
            AnalysisPlan.model_validate({**plan.model_dump(mode="json"), "cohort": "unresolved"})
        return reviewed

    workflow = build_pipeline_workflow(
        plan_invoker=lambda: handoff,
        human_review_invoker=review,
        human_review_execution_commit=commit,
        human_review_prepare_inputs=prepare,
        human_review_execution_start=lambda: calls.append("execution_start"),
        execute_invoker=lambda _plan: calls.append("execute"),
        write_invoker=lambda _plan, _execution: calls.append("write"),
        finalise_invoker=lambda *_handoffs: "finished",
    )
    workflow.start()

    with pytest.raises(ValidationError) as exc:
        workflow.resume([decision])
    assert exc.value.errors(include_input=False)[0]["loc"] == ("cohort",)
    assert workflow.state == "paused"
    assert calls == ["prepare"]

    assert workflow.resume([decision]).final_result == "finished"
    assert calls == ["prepare", "prepare", "execution_start", "execute", "write"]
