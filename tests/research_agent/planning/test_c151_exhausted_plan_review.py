"""Exercise the exhausted-plan handoff with synthetic, aggregate-only inputs."""

from dataclasses import dataclass
import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.authority.plan_review import ReviewExecutionAuthority
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.contracts.analysis_design import PlanScientificFinding, PlanScientificReview
from easyicu.research_agent.orchestration import workflow
from easyicu.research_agent.orchestration.human_review_restore import persist_human_review_records
from easyicu.research_agent.orchestration.scientific_plan_review_gate import scientific_plan_review_finding
from easyicu.research_agent.planning.question_requirements import QUESTION_REQUIREMENTS_REVIEW_FILENAME
from easyicu.research_agent.reporting.manuscript_audit_repair import run_manuscript_audit_repair
from easyicu.research_agent.reporting.manuscript_draft_delivery import (
    OPEN_ITEMS_APPENDIX_HEADING, readiness_editorial_draft_state,
)
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, ValidationFinding


UNCOVERED = "question_requirement_not_covered"
CLAUSES = ("Summarize samples by collection shift", "Compare missingness by storage condition")


def _exhausted_workflow(tmp_path, monkeypatch, *, hard_reason=None, driver=False, scientific_review=None):
    terminal_plan = AnalysisPlan(
        research_question="Summarize specimen counts. " + ". ".join(CLAUSES),
        steps=[AnalysisStep(step_id="specimen_summary", intent="Summarize registered specimen counts.")],
    )
    rows = [
        {
            "id": f"rq-{index}", "quote": clause, "kind": "analysis",
            "disposition": "not_covered", "verified_by_host": True, "reason_code": UNCOVERED,
        }
        for index, clause in enumerate(CLAUSES)
    ]
    finding = ValidationFinding(
        validator="question_requirements", severity="error",
        message="The plan has unanswered clauses.",
        detail={"reason": UNCOVERED, "approval_allowed": False,
                "human_review_required": True, "requirements": rows},
    )
    evidence = EvidenceStore(tmp_path)
    findings = [finding]
    if scientific_review is not None:
        rows = []
        review = scientific_review.model_copy(update={"plan_sha256": canonical_sha256(terminal_plan.model_dump(mode="json"))})
        evidence.register_json(
            kind="log", description="Synthetic source-bound plan review",
            payload=review.model_dump(mode="json"), filename="scientific_plan_review.json",
            evidence_id="scientific_plan_review", producer="plan_scientific_review",
        )
        findings = [scientific_plan_review_finding(review)]
    if hard_reason:
        findings.append(ValidationFinding(
            validator="population_compile", severity="error", message="Source preparation is required.",
            detail={"reason": hard_reason, "human_review_required": True, "approval_allowed": False},
        ))
    monkeypatch.setattr(workflow, "judged_on_plan_under_review", lambda source, **_: list(source))
    (tmp_path / QUESTION_REQUIREMENTS_REVIEW_FILENAME).write_text(json.dumps({"judged": rows}))
    handoff = SimpleNamespace(plan=terminal_plan, evidence=evidence, aborted_result=None, findings=findings)
    execution_authority = ReviewExecutionAuthority(
        pipeline_config_sha256="a" * 64,
        capability_activation_sha256="b" * 64,
        run_input_capsule_sha256="c" * 64,
    )
    record = []
    execution = []

    def invoke():
        workflow.planning_repair_prompt()
        engine = workflow.build_pipeline_workflow(
            plan_invoker=lambda: handoff,
            human_review_invoker=lambda _: workflow.human_review_requests_for_plan(
                findings=findings, plan=terminal_plan, evidence=evidence, require_plan_review=True,
                execution_authority=execution_authority,
            ),
            human_review_recorder=record.extend,
            execute_invoker=lambda plan: execution.append(plan),
            write_invoker=lambda *_: None,
            finalise_invoker=lambda *_: "complete",
        )
        return engine, engine.start()

    (engine, pause), receipt = workflow.run_plan_with_repairs(
        invoke, check_failure=lambda _: {}, notify=lambda _: None, offer_exhausted_review=True,
    )
    assert isinstance(pause, workflow.WorkflowPaused)
    assert receipt is not None and receipt["outcome"] == "repeated_failure"
    if driver:
        from easyicu.research_agent.authority.plan_review import recommended_plan_review_decision

        (request,) = pause.requests
        result = engine.resume([recommended_plan_review_decision(request)])
        assert result.final_result == "complete"
    return engine, pause, record, execution, evidence


def test_interactive_exhaustion_offers_exact_clauses_and_waits(tmp_path, monkeypatch):
    engine, pause, records, execution, _ = _exhausted_workflow(tmp_path, monkeypatch)
    (request,) = pause.requests
    assert request.payload.get("exhausted_plan_review") is not None
    card = request.payload["exhausted_plan_review"]
    assert card["recommended_option"] == "proceed_with_covered_plan"
    assert card["confirm_action"] == "confirm_plan_review"
    assert [item["clause"] for item in card["open_items"]] == list(CLAUSES)
    assert all(item["reason_code"] == UNCOVERED for item in card["open_items"])
    assert engine.state == "paused"
    assert records == execution == []


def test_exhaustion_offers_a_verified_supplemental_coverage_finding(tmp_path, monkeypatch):
    code = "REQUESTED_OCCURRENCE_COVERAGE_INCOMPLETE"
    review = PlanScientificReview(
        status="changes_required", approval_allowed=False, top_journal_candidate=False,
        score=70, dimension_scores={}, context_sha256="a" * 64, plan_sha256="b" * 64,
        literature_sha256="c" * 64, figure_strategy_sha256="d" * 64, generated_at="synthetic",
        findings=[PlanScientificFinding(
            code=code, severity="blocker", dimension="content_completeness",
            message="The plan omits the requested storage-category distribution.",
            remediation="Register a summary of the storage categories.",
        )],
    )
    _, pause, records, _, _ = _exhausted_workflow(tmp_path, monkeypatch, scientific_review=review, driver=True)
    from easyicu.webserver.agent_pipeline_runs import _scientific_review_allows_covered_plan

    (request,) = pause.requests
    assert request.payload.get("exhausted_plan_review") is not None
    plan_sha = request.payload["plan_review_authority"]["plan_sha256"]
    assert _scientific_review_allows_covered_plan({**review.model_dump(mode="json"), "plan_sha256": plan_sha}, pause.requests)
    assert records[0]["plan_review_open_items"][0]["reason_code"] == code


def test_driver_confirmation_records_system_and_preserves_open_items(tmp_path, monkeypatch):
    from easyicu.research_agent.authority.plan_review import recommended_plan_review_decision
    from tools.walk.conversations import ConversationWalk

    engine, pause, records, execution, _ = _exhausted_workflow(tmp_path, monkeypatch)
    request = pause.requests[0]
    state = {"project_id": "synthetic-project", "session_id": "synthetic-session", "study_context_id": "synthetic-study"}

    class SyntheticDriver(ConversationWalk):
        options = SimpleNamespace(approve_test_runs=True)

        def _state(self, _key):
            return state

        def _save_item(self, _key, values):
            state.update(values)

        def _session(self, _key):
            return {"binding": {"run_id": "synthetic-run"}}

        def _snapshot(self, _key):
            return {
                "workflow": {"plan_review_summary": {"exhausted_plan_review": request.payload["exhausted_plan_review"]}},
                "host_decisions": {"plan_review": {"family": "plan_review", "run_id": "synthetic-run"}},
                "latest_run": {"execution_complete": bool(execution), "gate_status": "analysis_only"},
            }

        def request(self, method, path, body=None):
            if method == "GET":
                return {"status": "done"}
            assert path == "/api/jobs/agent-run-review"
            assert body.get("confirm_recommended_default") is True
            result = engine.resume([recommended_plan_review_decision(request)])
            assert result.final_result == "complete"
            return {"job_id": "synthetic-job"}

    driver = SyntheticDriver()
    assert driver._execute("synthetic", driver._snapshot("synthetic"))["execution_complete"]
    (record,) = records
    assert record["reviewer_identity_source"] == "system"
    assert record["claimed_reviewer"] is None
    assert [item["clause"] for item in record["plan_review_open_items"]] == list(CLAUSES)
    assert execution[0].plan.steps[0].step_id == "specimen_summary"


def test_exhaustion_keeps_a_hard_refusal_and_its_original_reason(tmp_path, monkeypatch):
    reason = "population_inclusion_requires_extraction"
    engine, pause, records, execution, _ = _exhausted_workflow(tmp_path, monkeypatch, hard_reason=reason)
    request = next((item for item in pause.requests if item.payload["reason"] == reason), None)
    assert request is not None and request.payload["approval_allowed"] is False
    assert not any(item.payload.get("exhausted_plan_review") for item in pause.requests)
    from easyicu.research_agent.authority.plan_review import recommended_plan_review_decision

    with pytest.raises(ValueError, match="no recommended plan review"):
        recommended_plan_review_decision(request)
    assert engine.state == "paused"
    assert records == execution == []


@dataclass(frozen=True)
class _BoundManuscript:
    bound: str
    bound_path: object
    numeric_binding_map: dict


def test_confirmed_plan_items_force_a_draft_even_with_a_clean_audit(tmp_path, monkeypatch):
    _, _, records, execution, evidence = _exhausted_workflow(tmp_path, monkeypatch, driver=True)
    persist_human_review_records(
        records, run_id="synthetic-plan", run_dir=tmp_path, evidence=evidence,
        submission_profile_name="",
    )
    assert evidence.get("human_review_decisions").generation_mode == "system"
    manuscript = "## Results\n\nThe covered specimen summary is available.\n"
    path = tmp_path / "manuscript_scaffold_bound.md"
    path.write_text(manuscript)
    binding = _BoundManuscript(manuscript, path, {"registered_claim": object()})
    candidate = SimpleNamespace(scaffold=manuscript, writer_error_message=None)
    _, delivered = run_manuscript_audit_repair(
        draft=lambda _: candidate, bind=lambda _: binding, section_errors=lambda *_: {},
        findings=[], run_dir=tmp_path, evidence=evidence,
    )
    assert OPEN_ITEMS_APPENDIX_HEADING in delivered.bound
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_bytes())
    draft = receipt["delivered_with_open_items"]
    assert draft["manuscript_outcome"] == "draft_with_open_items"
    assert [item["clause"] for item in draft["items"]] == list(CLAUSES)
    (finding,) = execution[0].findings
    assert finding.detail.get("confirmed_open_plan_item") is True
    axes = readiness_editorial_draft_state(
        run_dir=tmp_path, manuscript_text=delivered.bound, active_findings=[finding],
        execution_complete=True, analysis_validated=True, plan_truncated=False, manuscript_generated=True,
        numeric_verified=True, missing_evidence_count=0, manuscript_ready=False, stop_after_analysis=False,
        writer_probe_mode=False, force_diagnostic_only=False, evidence_complete=True,
    )
    assert axes["manuscript_draft_with_open_items"] is True
