"""Synthetic Copilot review projections and bound choices."""

import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.planning.population_compile import compile_population
from easyicu.research_agent.planning.population_spec import PopulationSpec
from easyicu.research_agent.schema import (
    CohortDescriptor,
    ConceptDescriptor,
    ResearchContext,
    UserPreferences,
    VariableRole,
)
from easyicu.webserver import study_contexts
from easyicu.webserver.pi_copilot import plan_decisions, tools, workflow
from easyicu.webserver.pi_copilot.contracts import AuthorityBinding, PiSessionRecord, ToolExecutionContext
from easyicu.webserver.pi_copilot.plan_revision_intent import (
    exposure_arrangement_decision,
    requested_candidate_run,
)

_POPULATION_STOP = "population_criterion_decision_unconfirmed"
_QUESTION = "Find profiles among stays with a recorded synthetic condition."
_CRITERION = {
    "id": "c1", "source": "question", "kind": "condition_present", "role": "include",
    "quote": "a recorded synthetic condition", "concepts_all_of": ["marker_a"],
    "window": {"start_hours": 0, "end_hours": 24},
}


def test_metadata_plan_after_default_handling_exposes_partial_answer_and_revision():
    snapshot = _projection("operator_plan_approval_required", budget_mode="planner_canary", requirements={
        "question_requirements_review.json": {
            "route": "family_template", "judged_on_plan_under_review": True,
            "judged": [{"id": "r1", "kind": "analysis", "quote": "Compare outcome by profile",
                        "disposition": "adopted_default_with_limitation", "verified_by_host": True}],
        },
    })
    assert snapshot.next_action_code == "plan_execution_upgrade_required"
    assert not snapshot.plan_execution_ready
    notes = snapshot.plan_review_summary["question_requirements"]
    assert notes["partial_answer"] is True
    assert notes["forward_decision"]["decision_context"]["options"][0]["option_id"] == "regenerate_plan"


def _projection(reason, *, population=None, budget_mode="full_reviewed", requirements=None):
    study = {"id": "study-test", "question": _QUESTION}
    run = {
        "run_id": "run-test", "run_type": "full", "engine": "easyicu.research_agent.pipeline",
        "gate_status": "blocked", "gate_reason": "human_plan_review_required",
        "run_status": "human_review_pending", "pending_review_reason_codes": [reason],
        "scientific_configuration_sha256": study_contexts.scientific_configuration_sha256(study),
        "artifact_names": ["agent_plan.json", "scientific_plan_review.json", "source_run_manifest.json"],
    }
    allowed = reason == "operator_plan_approval_required"
    review = {"status": "analysis_only", "approval_allowed": True, "findings": []}
    manifest = {
        "status": run["run_status"], "plan_approval_allowed": allowed,
        "pending_reviews": [{"reason_code": reason, "approval_allowed": allowed}],
    }
    authority = {
        **run, "resumable_here": True, "requests": manifest["pending_reviews"],
        "plan_approval_allowed": allowed, "scientific_plan_review": review,
        "reviewed_population_spec": population, "budget_mode": budget_mode,
        "question_requirements": requirements,
    }
    snapshot = workflow.build_research_workflow_snapshot(
        study=study, active_export_present=True, active_job=None, latest_run=run,
        plan_review_authority=authority,
    )
    return workflow._enrich_plan_review(
        snapshot, study=study, run=run, review={"artifact_payloads": {
            "agent_plan.json": {"research_question": _QUESTION, "steps": []},
            "scientific_plan_review.json": review, "source_run_manifest.json": manifest,
        }},
    )


def test_typed_exposure_reply_targets_current_candidate_and_records_the_option():
    review = {"run_id": "run-test", "authorization_questions": [{
        "code": plan_decisions.ROSTER_ARRANGEMENT_DECISION,
        "decision_context": {
            "role": "exposure", "primary_column": "marker_a", "additional_columns": ["marker_b"],
            "options": [{"option_id": "analyse_both", "kind": "decision"}],
        },
    }]}
    projection = SimpleNamespace(
        workflow=SimpleNamespace(next_action_code="question_requirement_not_covered", plan_review_summary=review),
        latest_run={"run_id": "run-test"}, active_job=None,
        runs=[{"run_id": "run-test", "authoritative": True, "run_status": "human_review_pending",
               "artifact_names": ["agent_plan.json"]}],
    )
    assert requested_candidate_run("Analyse both", message_origin="typed", projection=projection) == "run-test"
    decision = exposure_arrangement_decision(
        "Analyse both", projection=projection, source_run_id="run-test", message_origin="typed",
    )
    assert (decision["option"], decision["primary"], decision["additional"]) == (
        "analyse_both", "marker_a", ["marker_b"],
    )
    assert not requested_candidate_run("Should we analyse both?", message_origin="typed", projection=projection)
    assert not requested_candidate_run("Analyse both", message_origin="model_option", projection=projection)


def test_exposure_reply_authorizes_the_bound_replan_and_rechecks_the_choice(monkeypatch):
    run = {"run_id": "run-test", "study_id": "study-test", "authoritative": True,
           "run_status": "human_review_pending", "artifact_names": ["agent_plan.json"]}
    arrangement = {"primary": "marker_a", "additional": ["marker_b"], "options": {"analyse_both": {"en": "Analyse both"}}}
    projection = SimpleNamespace(
        workflow=SimpleNamespace(next_action_code="question_requirement_not_covered",
                                 plan_review_summary={"run_id": "run-test", "exposure_arrangement": arrangement}),
        latest_run=run, active_job=None, runs=[run],
    )
    decision = {
        "schema_version": "easyicu.exposure-arrangement-decision/1", "source": "researcher_choice",
        "option": "analyse_both", "primary": "marker_a", "additional": ["marker_b"],
        "source_run_id": "run-test",
    }
    session = PiSessionRecord(
        session_id="pi-test", external_llm_opt_in=True,
        binding=AuthorityBinding(study_context_id="study-test"),
    )
    monkeypatch.setattr(tools, "_select_run", lambda _: run)
    monkeypatch.setattr(tools, "_bound_context", lambda _: {"id": "study-test"})
    monkeypatch.setattr(tools, "_plan_change_references", lambda *_: ())
    monkeypatch.setattr(tools, "_account_environment_for_research_provider", lambda _: (None, None))
    monkeypatch.setattr(tools, "_workflow_snapshot", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(tools, "build_project_workflow_projection", lambda **_: projection)

    def submit(request, *, authorize, **_kwargs):
        assert request.intent == "candidate_plan"
        assert request.plan_change_request.exposure_decision.model_dump(mode="json") == decision
        authorize()
        raise tools.research_run_submission.ResearchRunSubmissionError({"error": "test_admitted"})

    monkeypatch.setattr(tools.research_run_submission, "submit_research_run", submit)
    for expected in ("test_admitted", "plan_revision_source_changed"):
        context = ToolExecutionContext(
            session=session, user_message="Analyse both", allowed_actions={"provider_run"},
            expected_replan_source_run_id="run-test", expected_exposure_decision=decision,
        )
        assert tools._request_replan(context, {"strategy": "fresh"})["code"] == expected
        arrangement["additional"] = ["marker_c"]


def test_population_card_records_missing_policy_and_a_new_plan_must_apply_it():
    spec = PopulationSpec.model_validate({"criteria": [_CRITERION]})
    snapshot = _projection(_POPULATION_STOP, population={
        "plan_sha256": "a" * 64, "criteria": [{"criterion": _CRITERION, "disposition": "applied_by_plan"}],
    })
    assert not snapshot.plan_execution_ready
    card = snapshot.plan_review_summary["authorization_questions"][0]["decision_context"]
    assert [row["option_id"] for row in card["options"] if row["kind"] == "decision"] == [
        "complete_case", "treat_as_not_met", "stop",
    ]
    assert card["default_option"] == "complete_case"
    args = dict(
        decision_code=_POPULATION_STOP, option_id="stop",
        study={"question": _QUESTION}, agent_plan={}, decision_card=card,
    )
    with pytest.raises(plan_decisions.PlanDecisionError, match="changed"):
        plan_decisions.compile_plan_decision(**args, card_sha256="b" * 64)
    decision = plan_decisions.compile_plan_decision(**args, card_sha256=card["card_sha256"])
    assert decision.next_action == "replan"
    context = ResearchContext(
        research_question=_QUESTION,
        cohort=CohortDescriptor(cohort_name="synthetic", database="miiv", n_stays=10),
        variables=[ConceptDescriptor(
            name="marker_a", role=VariableRole.OTHER, dtype="int64",
            analysis_window="icu_admission[0,24]h",
            observed_domain={"is_binary": True, "levels": [0, 1]},
        )],
        user_preferences=UserPreferences(data_constraints=json.dumps(decision.patch)),
    )
    assert compile_population(spec, context).criteria[0].criterion.missing_policy == "stop"
    assert compile_population(spec, context).cohort_definition().inclusion[0].missing_policy == "stop"
    changed = PopulationSpec.model_validate({"criteria": [{
        **_CRITERION, "window": {"start_hours": 0, "end_hours": 6},
    }]})
    assert compile_population(changed, context).criteria[0].criterion.missing_policy is None


def test_population_policy_confirmation_cannot_be_written_by_a_generic_study_edit(tmp_path, monkeypatch):
    monkeypatch.setattr(study_contexts, "_CONFIG_PATH", tmp_path / "studies.json")
    study = study_contexts.upsert_context({"id": "study-test", "question": _QUESTION})
    forged = {"pop_st_" + "a" * 64: True}
    with pytest.raises(study_contexts.StudyContextError) as error:
        study_contexts.upsert_context({"id": study["id"], "confirmations": forged})
    assert error.value.detail["error"] == "study_population_missing_policy_server_owned"
