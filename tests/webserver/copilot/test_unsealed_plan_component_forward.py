"""Unsealed components retain the question boundary through confirmation."""

import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.authority.plan_review import (
    ReviewExecutionAuthority,
    recommended_plan_review_decision,
)
from easyicu.research_agent.contracts.phenotyping_execution import (
    CROSS_SECTIONAL_PHENOTYPING_ACTION_OUTPUTS,
    PHENOTYPING_PRIMARY_ACTION,
)
from easyicu.research_agent.orchestration import workflow as orchestration
from easyicu.research_agent.orchestration.human_review_restore import persist_human_review_records
from easyicu.research_agent.orchestration.scientific_plan_review_gate import prepare_scientific_plan_review_gate
from easyicu.research_agent.planning.figure_strategy import build_article_figure_strategy
from easyicu.research_agent.planning.progressive_contract import ProgressiveCapabilityGap
from easyicu.research_agent.planning.question_requirements import (
    QUESTION_REQUIREMENTS_REVIEW_FILENAME,
    JudgedRequirement,
    QuestionRequirement,
    _coverage,
    question_requirements_record,
    write_question_requirements,
)
from easyicu.research_agent.reporting.manuscript_draft_delivery import confirmed_plan_review_items
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ConceptDescriptor,
    ResearchContext,
    ValidationFinding,
)
from easyicu.webserver import study_contexts
from easyicu.webserver.pi_copilot import plan_decisions, plan_review_progress, service
from easyicu.webserver.pi_copilot.contracts import AuthorityBinding, PiSessionRecord
from easyicu.webserver.pi_copilot.workflow import ResearchWorkflowSnapshot, _enrich_plan_review
from tools.walk.conversations import ConversationWalk

OWNER = "TRAJECTORY_LONGITUDINAL_OWNER_NOT_SEALED"
OPTION = "typed_runtime_projection"


def test_secondary_longitudinal_gap_runs_the_primary_and_stays_unanswered(tmp_path):
    clause = "Also compare within-stay trajectories of the specimen measurements"
    gap = ProgressiveCapabilityGap(
        requirement="longitudinal_representation_unavailable", element="timing",
        detail="The proposed supplemental trajectories require repeated fixed-window measurements.",
    )
    requirement = QuestionRequirement(
        id="r2", kind="analysis", aim_role="secondary", quote=clause,
        coverage="capability_gap", gap=gap,
    )
    secondary = JudgedRequirement(
        requirement, "capability_gap", "question_requirement_capability_gap_declared",
        host_judged=True, gap=gap, verification="verified",
        fact="The source has one summary per stay.",
    )
    primary = JudgedRequirement(
        QuestionRequirement(
            id="r1", kind="phenotyping", aim_role="primary", quote="Identify specimen profiles", coverage="plan",
        ),
        "covered", "typed_plan_owner_present", ("summary",), host_judged=True,
    )
    plan = AnalysisPlan(research_question=primary.requirement.quote + ". " + clause, analysis_type="trajectory_clustering", steps=[
        AnalysisStep(
            step_id="summary", intent="Identify specimen profiles", planned_analysis_role="primary",
            scientific_action_id=PHENOTYPING_PRIMARY_ACTION,
            inputs=["cohort:analysis_set", "marker_alpha", "marker_beta"],
            phenotyping_feature_columns=["marker_alpha", "marker_beta"],
            expected_outputs=list(CROSS_SECTIONAL_PHENOTYPING_ACTION_OUTPUTS[PHENOTYPING_PRIMARY_ACTION]),
        ),
    ])
    coverage = _coverage([primary, secondary], context_sha256="a" * 64, plan=plan)
    evidence = EvidenceStore(tmp_path)
    write_question_requirements(tmp_path, question_requirements_record(
        route="outline", plan=plan, requirements=[primary.requirement, requirement],
        named=[], judged=[primary, secondary], unstated=[], coverage=coverage,
        denoted={}, sealed=[],
    ))
    context = ResearchContext(
        research_question=plan.research_question,
        cohort=CohortDescriptor(cohort_name="Specimens", database="miiv", n_stays=0),
        variables=[ConceptDescriptor(name=name, role="lab", dtype="float64") for name in ("marker_alpha", "marker_beta")],
    )
    gate = prepare_scientific_plan_review_gate(
        context=context, plan=plan, literature=None, figure_strategy=build_article_figure_strategy(context),
        run_dir=tmp_path, evidence=evidence, model_retention=None,
    )
    assert {item.code for item in gate.review.findings}.isdisjoint({
        OWNER, "TRAJECTORY_REPRESENTATION_NOT_LONGITUDINAL", "TRAJECTORY_DESIGN_UNSUPPORTED",
    })
    finding = ValidationFinding(
        validator="question_requirements", severity="error",
        message="The secondary trajectory has no registered representation.",
        detail={
            "reason": "question_requirement_capability_gap", "approval_allowed": False,
            "human_review_required": True, "requirements": [secondary.row()],
        },
    )
    findings = [finding, gate.finding]
    handoff = SimpleNamespace(plan=plan, evidence=evidence, aborted_result=None, findings=findings)
    authority = ReviewExecutionAuthority(
        pipeline_config_sha256="a" * 64,
        capability_activation_sha256="b" * 64,
        run_input_capsule_sha256="c" * 64,
    )
    executed, records = [], []

    def invoke():
        orchestration.planning_repair_prompt()
        engine = orchestration.build_pipeline_workflow(
            plan_invoker=lambda: handoff,
            human_review_invoker=lambda _: orchestration.human_review_requests_for_plan(
                findings=findings, plan=plan, evidence=evidence, require_plan_review=True,
                execution_authority=authority,
            ),
            human_review_recorder=records.extend,
            execute_invoker=lambda phase: executed.append(phase.plan),
            write_invoker=lambda *_: None,
            finalise_invoker=lambda *_: "complete",
        )
        return engine, engine.start()

    (engine, pause), _ = orchestration.run_plan_with_repairs(
        invoke, check_failure=lambda _: {}, notify=lambda _: None, offer_exhausted_review=True,
    )
    (request,) = pause.requests
    assert "exhausted_plan_review" in request.payload
    assert executed == []
    engine.resume([recommended_plan_review_decision(request)])
    assert executed == [plan]
    persist_human_review_records(
        records, run_id="synthetic-run", run_dir=tmp_path, evidence=evidence, submission_profile_name="",
    )
    (open_item,) = confirmed_plan_review_items(evidence)
    assert open_item.plan_review_item.clause == clause
    assert "fixed observation window" in open_item.plan_review_item.reason
    assert "time-varying variable" in open_item.plan_review_item.reason
    reviewed = json.loads((tmp_path / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text())["coverage"]
    [unanswered] = [row for row in reviewed["records"] if row["concept_identity"] == "r2"]
    assert unanswered["status"] == "unsupported" and not unanswered["owner_step_ids"]
    assert reviewed["complete"] is False


@pytest.fixture
def review_case(monkeypatch, tmp_path):
    study = {
        "id": "synthetic-study", "revision": 4, "question": "Which specimen profiles evolve over time?",
        "data_source": {"database": "test", "path": "synthetic-source"},
    }
    run = {
        "run_id": "synthetic-run",
        "scientific_configuration_sha256": study_contexts.scientific_configuration_sha256(study),
        "project_dir": str(tmp_path),
    }
    payloads = {
        "agent_plan.json": {
            "analysis_type": "trajectory_clustering",
            "steps": [{"step_id": "profile_solution", "planned_analysis_role": "primary"}],
        },
        "scientific_plan_review.json": {
            "approval_allowed": False, "status": "changes_required", "plan_sha256": "a" * 64,
            "findings": [{
                "code": OWNER, "severity": "blocker", "remediation_route": "runtime_capability",
            }],
            "facts": {"remediation_buckets": {"runtime_capability": [OWNER]},
                      "trajectory_representation": {"longitudinal_owner": None, "executable": True,
                                                    "trajectory_window": {"source": "design_default"}}},
        },
    }
    design = {
        "coordinate_concepts": ["marker_alpha", "marker_beta"],
        "window_start_hours": 0, "window_end_hours": 36, "grid_width_hours": 6,
    }

    def compile_configuration(**kwargs):
        assert kwargs["runtime_finding_codes"] == [OWNER]
        return plan_decisions.CompiledAgentPlanConfiguration(
            patch={"trajectory_design": design}, runtime_finding_codes=(OWNER,),
        )

    monkeypatch.setattr(plan_decisions, "compile_agent_plan_configuration", compile_configuration)
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path))
    before = {**study, "revision": study["revision"] - 1, "confirmations": {"feature_time_window": False}}
    earlier = {
        "run_id": "earlier-compile",
        "scientific_configuration_sha256": study_contexts.scientific_configuration_sha256(before),
    }
    code, option = plan_review_progress.AGENT_PLAN_CONFIGURATION_CHOICE
    plan_review_progress.record_choice(
        before=before, after=study, run=earlier, decision_code=code, option_id=option,
    )
    payloads["run_context.json"] = {"compiled_configuration_source_run_id": earlier["run_id"]}
    assert plan_review_progress.planned_on_compiled_configuration(
        study, run, compiled_source_run_id=earlier["run_id"],
    )
    record = PiSessionRecord(
        session_id="synthetic-session", project_id="synthetic-project",
        binding=AuthorityBinding(study_context_id=study["id"], study_revision=study["revision"], run_id=run["run_id"]),
    )
    handler = service.PiCopilotService.__new__(service.PiCopilotService)
    monkeypatch.setattr(handler, "_scoped_record", lambda *args, **kwargs: record)
    monkeypatch.setattr(handler, "_stale_details", lambda *args: {})
    monkeypatch.setattr(handler, "_save_record", lambda *args: None)
    monkeypatch.setattr(handler, "_binding_for_context", lambda updated, run_id: AuthorityBinding(
        study_context_id=updated["id"], study_revision=updated["revision"], run_id=run_id,
    ))
    monkeypatch.setattr(study_contexts, "get_context", lambda *_: dict(study))
    monkeypatch.setattr(service, "list_bound_run_history", lambda **_: [run])
    monkeypatch.setattr(service, "research_pipeline_project_root", lambda *_: tmp_path)
    monkeypatch.setattr(service.agent_runs, "read_run_review", lambda *_: {"artifact_payloads": payloads})
    monkeypatch.setattr(service.source_identity_authority, "resolve_study_patient_grouping", lambda **_: None)
    writes = []

    def update(patch, **kwargs):
        assert kwargs["expected_revision"] == study["revision"]
        updated = {**study, **patch, "revision": study["revision"] + 1}
        writes.append(updated)
        return updated

    monkeypatch.setattr(study_contexts, "upsert_context", update)
    return SimpleNamespace(study=study, run=run, payloads=payloads, record=record, handler=handler, writes=writes)


def _snapshot(case):
    snapshot = ResearchWorkflowSnapshot.model_construct(
        next_action_code="plan_scientific_changes_required",
        plan_review_summary={"run_id": case.run["run_id"]},
        plan_execution_ready=False,
    )
    return _enrich_plan_review(
        snapshot, study=case.study, run=case.run, review={"artifact_payloads": case.payloads},
    ).model_dump(mode="json", exclude_unset=True)


def _card(snapshot):
    [row] = snapshot["plan_review_summary"]["authorization_questions"]
    return row["decision_context"]


def test_primary_trajectory_has_one_bound_recommendation_with_estimand_scope(review_case):
    snapshot = _snapshot(review_case)
    card = _card(snapshot)
    assert not snapshot["plan_execution_ready"]
    assert card.get("confirm_action") == card.get("recommended_option_id") == OPTION
    [option] = [option for option in card["options"] if option.get("recommended")]
    assert option["option_id"] == OPTION and option["kind"] == "decision"
    assert card["study_revision"] == review_case.study["revision"]
    assert len(card["card_sha256"]) == 64
    assert card["recommendation_reason"]["en"]
    assert "36 h" in card["estimand"]["en"] and "6 h" in card["estimand"]["en"]
    assert "replaces the candidate plan's single value per stay" in card["estimand"]["en"]
    assert review_case.writes == []


def _confirm(case, card_sha256):
    return case.handler.confirm_plan_decision(
        case.record.session_id, project_id=case.record.project_id, decision_code=OWNER,
        option_id=OPTION, expected_revision=case.study["revision"], run_id=case.run["run_id"],
        card_sha256=card_sha256, confirm_recommended_default=True,
    )


def test_driver_confirms_bound_trajectory_as_system(review_case):
    snapshot = _snapshot(review_case)
    card = _card(snapshot)
    with pytest.raises(service.PiCopilotError) as raised:
        _confirm(review_case, "f" * 64)
    assert raised.value.code == "plan_decision_card_mismatch"
    assert review_case.writes == []

    class Driver(ConversationWalk):
        options = SimpleNamespace(approve_test_runs=True)

        def _session(self, _key):
            return {"binding": review_case.record.binding.model_dump()}

        def _session_request(self, _key, method, suffix, body):
            assert method == "POST" and suffix == "plan-decision-selection"
            assert body["card_sha256"] == card["card_sha256"]
            assert body["confirm_recommended_default"] is True
            return _confirm(review_case, body["card_sha256"])

    assert Driver()._confirm_plan_forward_default("synthetic", {"workflow": snapshot})
    [updated] = review_case.writes
    receipt = plan_review_progress._receipt(updated)
    code, option = plan_review_progress.AGENT_PLAN_CONFIGURATION_CHOICE
    assert receipt.system_choices[code] == option == OPTION
    assert updated["question"] == review_case.study["question"]


def test_source_consent_stays_human_and_has_a_forward_action(review_case):
    card = _card(_snapshot(review_case))
    review_case.record.data_source_authorization.status = "pending"
    review_case.record.data_source_authorization.reason = "local_data_selection_required"
    with pytest.raises(service.PiCopilotError) as raised:
        _confirm(review_case, card.get("card_sha256"))
    assert raised.value.code == "pi_session_data_source_confirmation_required"
    assert raised.value.details["forward_action"] == "begin_local_selection"
    assert review_case.record.data_source_authorization.status == "pending"
    assert review_case.writes == []
