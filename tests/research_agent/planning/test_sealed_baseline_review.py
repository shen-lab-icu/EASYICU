"""An incompatible inherited baseline needs an explicit, scoped plan choice."""

import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.agents.progressive_planner import ProgressivePlannerAgent
from easyicu.research_agent.planning.baseline_requirements import (
    baseline_requirement_coverage,
    bind_baseline_requirements,
    context_baseline_requirements,
)
from easyicu.research_agent.planning.family_spec import (
    FamilyPlanSpec,
    build_family_spec_request,
    build_landmark_survival_skeleton,
)
from easyicu.research_agent.planning.family_spec.request import (
    SEALED_SURVIVAL_SUITE_MARKER,
    SEALED_TRAJECTORY_SUITE_MARKER,
)
from easyicu.research_agent.planning.progressive_compiler import compile_progressive_plan
from easyicu.research_agent.planning.progressive_contract import ProgressivePlanCompileError
from easyicu.research_agent.planning.progressive_resume import assemble_progressive_skeleton
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.schema import ResearchContext
from easyicu.webserver import agent_pipeline_runs, state_paths, study_contexts


def _input(family, *rows):
    binary = {"n_unique": 2, "is_binary": True, "levels": [0, 1]}
    trajectory = family == "trajectory_clustering"
    question = (
        "Which fixed-window trajectory classes emerge from repeated marker readings?"
        if trajectory else "Is early therapy status associated with subsequent event-free survival?"
    )
    context = ResearchContext.model_validate({
        "research_question": question,
        "cohort": {
            "cohort_name": "synthetic", "database": "miiv", "n_stays": 0,
            "id_columns": ["unit_key"],
        },
        "variables": [
            {"name": "unit_key", "role": "id", "dtype": "int64"},
            {"name": "marker", "role": "lab", "dtype": "float64"},
            {"name": "baseline_score", "role": "demographic", "dtype": "float64"},
            {"name": "entry_score", "role": "demographic", "dtype": "float64"},
            {"name": "therapy_status", "role": "intervention", "dtype": "float64",
             "observed_domain": binary},
            {"name": "therapy_hour", "role": "other", "dtype": "float64"},
            {"name": "event_flag", "role": "outcome", "dtype": "float64",
             "observed_domain": binary},
            {"name": "followup_days", "role": "outcome", "dtype": "float64"},
        ],
        "user_preferences": {"inferred_analysis_family": family},
        **({} if trajectory else {"primary_exposure": "therapy_status", "target_outcome": "event_flag"}),
    })
    context = bind_baseline_requirements(context, {
        "schema_version": "easyicu.accepted_baseline_requirements/2",
        "source_plan_sha256": "c" * 64,
        "tables": [{
            "source_step_id": "baseline_context", "group_by": None,
            "variables": [{"name": row} for row in rows],
        }],
    } if rows else None)
    if trajectory:
        marker, disclosure = SEALED_TRAJECTORY_SUITE_MARKER, {
            "sealed_representation_owner": "signed_trajectory_representation",
            "sealed_candidate_owner": "trajectory_candidate_selection",
            "coordinate_concepts": ["marker"], "window_hours": [0, 48], "grid_width_hours": 6,
            "candidate_cluster_counts": [2, 3],
            "representation_outputs": ["artifact:trajectory_representation"],
        }
    else:
        marker, disclosure = SEALED_SURVIVAL_SUITE_MARKER, {
            "sealed_primary_owner": "signed_landmark_survival_suite",
            "exposure_status_column": "therapy_status", "exposure_onset_column": "therapy_hour",
            "event_column": "event_flag", "followup_time_column": "followup_days",
            "landmark_hours": 24, "endpoint_horizon_days": 30,
            "adjustment_columns": ["baseline_score"],
            "plan_outputs": ["table:synthetic_survival"],
        }
    return context, marker + "\n" + json.dumps(disclosure)


def _request(context, disclosure):
    return build_family_spec_request(
        context, analysis_types=[context.user_preferences.inferred_analysis_family],
        variable_roster=[item.name for item in context.variables],
        allowed_literature_citation_keys=[], planning_contract_context=disclosure,
        required_primary_cohort_selection_mode="all_input_rows",
    )


def _attempt(context, disclosure, llm):
    return ProgressivePlannerAgent(llm).run_attempt(
        context, planner_strategy="family_spec_v1", planning_contract_context=disclosure,
        enforce_article_contract=True, article_contract_context=context,
        required_primary_cohort_selection_mode="all_input_rows",
    )


def _card(tmp_path, monkeypatch, context, disclosure, *, cause):
    monkeypatch.setattr(state_paths, "state_root", lambda: tmp_path)
    wrapper = tmp_path / "synthetic_run"
    wrapper.mkdir()
    study = {"id": "synthetic_study", "question": context.research_question, "revision": 1}
    llm = ScriptedMockLLMClient([])
    with pytest.raises(ProgressivePlanCompileError) as caught:
        _attempt(context, disclosure, llm)
    assert llm.calls == []
    error = caught.value
    agent_pipeline_runs._record_pipeline_failure(
        wrapper_dir=wrapper, study=study, provider={}, exc=error,
        code=agent_pipeline_runs._pipeline_failure_code(error), execution_retry_id=None,
    )
    manifest = json.loads((wrapper / "source_run_manifest.json").read_bytes())
    assert manifest["status"] == "plan_decision_pending"
    assert manifest["analysis_started"] is False
    card = manifest["plan_decision"]
    assert card["conflict"] == cause
    from easyicu.webserver.pi_copilot.baseline_plan_decision import baseline_stop_result

    result = baseline_stop_result(wrapper)
    assert result["status"] == "plan_decision_pending"
    assert result["analysis_started"] is False
    return study, manifest, wrapper


def _confirm(study, manifest, wrapper, monkeypatch):
    from easyicu.webserver.pi_copilot.baseline_plan_decision import (
        DECISION_CODE,
        OPTION_ID,
        pending_baseline_question,
    )
    from easyicu.webserver.pi_copilot import service
    from easyicu.webserver.pi_copilot.workflow import ResearchWorkflowSnapshot, _enrich_plan_review

    payloads = {"source_run_manifest.json": manifest}
    card = manifest["plan_decision"]
    run = {
        "run_id": manifest["run_id"],
        "scientific_configuration_sha256": study_contexts.scientific_configuration_sha256(study),
        "project_dir": str(wrapper),
    }
    question = pending_baseline_question(study, payloads)
    assert question["decision_context"]["options"][0]["option_id"] == OPTION_ID
    snapshot = ResearchWorkflowSnapshot.model_construct(
        next_action_code="failed_pipeline_requires_fresh_plan", stages=[],
    )
    review = {"artifact_payloads": payloads}
    pending = _enrich_plan_review(snapshot, study=study, review=review, run=run)
    assert pending.plan_review_summary["authorization_questions"] == [question]
    assert pending.plan_execution_ready is False
    record = SimpleNamespace(binding=SimpleNamespace(study_context_id=study["id"], run_id=run["run_id"]))
    host = SimpleNamespace(_scoped_record=lambda *args, **kwargs: record, _stale_details=lambda record: {})
    monkeypatch.setattr(service, "list_bound_run_history", lambda **kwargs: [run])
    monkeypatch.setattr(service.study_contexts, "get_context", lambda context_id: study)
    monkeypatch.setattr(service.agent_runs, "read_run_review", lambda path: review)
    selection = {
        "project_id": "synthetic_project", "decision_code": DECISION_CODE, "option_id": OPTION_ID,
        "expected_revision": study["revision"], "run_id": run["run_id"],
    }
    with pytest.raises(service.PiCopilotError, match="The baseline decision changed"):
        service.PiCopilotService.confirm_plan_decision(host, "synthetic_session", **selection, card_sha256="a" * 64)
    response = service.PiCopilotService.confirm_plan_decision(
        host, "synthetic_session", **selection, card_sha256=card["card_sha256"],
    )
    assert response["next_action"] == "replan"
    assert pending_baseline_question(study, payloads) is None
    confirmed = _enrich_plan_review(snapshot, study=study, review=review, run=run)
    assert confirmed.next_action_code == "plan_configuration_superseded"


def test_trajectory_roster_gets_one_confirmation_for_fresh_planning(tmp_path, monkeypatch):
    context, disclosure = _input("trajectory_clustering", "entry_score")
    study, manifest, wrapper = _card(tmp_path, monkeypatch, context, disclosure, cause="no_table")
    from easyicu.webserver.pi_copilot.baseline_plan_decision import baseline_after_confirmation

    roster = context_baseline_requirements(context)
    assert baseline_after_confirmation(study, roster) is roster
    _confirm(study, manifest, wrapper, monkeypatch)
    assert baseline_after_confirmation(study, roster) is None
    assert baseline_after_confirmation({**study, "question": "New scope"}, roster) is roster


def test_compatible_survival_roster_keeps_the_original_table(tmp_path, monkeypatch):
    context, disclosure = _input("survival", "baseline_score")
    request = _request(context, disclosure)
    assert request.sealed_survival_suite.adjustment_columns == ["baseline_score"]
    assert request.accepted_baseline_rows == []

    # A decision for another roster in the same study cannot waive this one.
    incompatible, _ = _input("survival", "entry_score")
    study, manifest, wrapper = _card(tmp_path, monkeypatch, incompatible, disclosure, cause="outside_table")
    _confirm(study, manifest, wrapper, monkeypatch)
    from easyicu.webserver.pi_copilot.baseline_plan_decision import baseline_after_confirmation

    roster = context_baseline_requirements(context)
    assert baseline_after_confirmation(study, roster) is roster
    labels = {
        "therapy_status": "Early treatment exposure",
        "therapy_status=0": "No early treatment",
        "therapy_status=1": "Received early treatment",
        "therapy_hour": "Time to first treatment (hours)",
        "event_flag": "Observed clinical event",
        "followup_days": "Follow-up time (days)",
        "baseline_score": "Initial assessment score",
    }
    payload = {
        "schema_version": "easyicu.family_plan_spec/1", "family_id": request.family_id,
        "request_sha256": request.request_sha256, "adjustment_set": [],
        "reader_display_labels": [
            {"key": key, "value": labels[key]}
            for key in dict.fromkeys([*request.required_reader_label_keys, *request.level_label_keys])
        ],
        "comparator_applications": [],
        "roster_decision_note": "The signed suite owns the adjustment set.",
    }
    draft = build_landmark_survival_skeleton(request, FamilyPlanSpec.model_validate(payload))
    skeleton = assemble_progressive_skeleton(
        outline=draft.outline, foundation=draft.foundation.foundation,
        steps=[material.step for material in draft.materializations],
    )
    plan, _ = compile_progressive_plan(skeleton=skeleton, context=context)
    assert baseline_requirement_coverage(context, plan)["status"] == "complete"


def test_survival_row_outside_the_seal_gets_the_same_review_path(tmp_path, monkeypatch):
    context, disclosure = _input("survival", "baseline_score", "entry_score")
    study, manifest, wrapper = _card(tmp_path, monkeypatch, context, disclosure, cause="outside_table")
    _confirm(study, manifest, wrapper, monkeypatch)
    from easyicu.webserver.pi_copilot.baseline_plan_decision import baseline_after_confirmation

    assert baseline_after_confirmation(study, context_baseline_requirements(context)) is None
    plain, _ = _input("survival")
    assert _request(plain, disclosure).sealed_survival_suite.adjustment_columns == ["baseline_score"]
