"""Researcher-confirmed exposure analyses on the signed landmark route."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from easyicu.research_agent.authority.current_case_scientific_runtime import (
    CurrentCaseScientificAuthorityError,
    load_current_case_scientific_runtime_authority,
)
from easyicu.research_agent.execution.runners.landmark_spline_executor import (
    landmark_spline_executor_owns_step,
    run_landmark_spline_association,
)
from easyicu.research_agent.execution.runners.selection import select_standard_executor
from easyicu.research_agent.orchestration.progressive_planning import question_requirement_outcome
from easyicu.research_agent.orchestration.workflow import (
    human_review_requests_for_plan,
    planning_repair_prompt,
    run_plan_with_repairs,
)
from easyicu.research_agent.planning.question_requirements import (
    EXPOSURE_DECISIONS_KEY,
    QUESTION_REQUIREMENTS_REVIEW_FILENAME,
    ExposureArrangementDecision,
    QuestionRequirement,
    judge_question_requirements,
)
from easyicu.research_agent.planning.sensitivity_authority import PrespecifiedSensitivitySpec
from easyicu.research_agent.schema import (
    AnalysisPlan, AnalysisStep, CohortDescriptor, ConceptDescriptor, ResearchContext, VariableRole,
)
from easyicu.webserver.pi_copilot.plan_decisions import (
    PlanDecisionError,
    ROSTER_ARRANGEMENT_DECISION,
    compile_plan_decision,
    pending_roster_arrangement_card,
)
from easyicu.webserver.scientific_runtime_projection import (
    WebScientificRuntimeProjectionError,
    compile_web_scientific_runtime_projection,
)

ASSOCIATION = "Estimate the association of marker_a and marker_b with event_y"


@pytest.fixture
def universe(tmp_path):
    rng = np.random.default_rng(44)
    n = 400
    marker_a, marker_b, adjust_q = rng.normal(size=(3, n))
    outcome = rng.binomial(1, 1 / (1 + np.exp(-(marker_a + marker_b + adjust_q) / 3)))
    frame = pd.DataFrame({
        "marker_a": marker_a, "marker_b": marker_b, "adjust_q": adjust_q,
        "event_y": outcome, "event_time_y": np.where(outcome == 1, 72.0, np.nan),
        "followup_y": np.full(n, 96.0),
    })
    path = tmp_path / "universe.parquet"
    frame.to_parquet(path, index=False)
    return path, frame


def _decision(option):
    return ExposureArrangementDecision(
        option=option, primary="marker_a", additional=("marker_b",), source_run_id="synthetic",
    )


def _project(path, decisions=()):
    specs = (
        PrespecifiedSensitivitySpec(
            spec_id="fixed_landmark", axis="timing", strategy="landmark", landmark_hours=24,
            require_alive_at_landmark=True, exclude_negative_event_times=True,
            event_time_variable="event_time_y", observation_duration_variable="followup_y",
            observation_duration_unit="hours",
        ),
        PrespecifiedSensitivitySpec(
            spec_id="exposure_curve", axis="functional_form", strategy="restricted_cubic_spline",
            execution_variables=["marker_a"],
        ),
    )
    coordinates = {
        "study": {"covariate_selection": "exact"}, "sensitivity_specs": specs,
        "primary_exposure": "marker_a", "primary_exposure_source": "marker_a",
        "target_outcome": "event_y", "declared_covariates": ("adjust_q",),
        "covariate_operationalizations": {}, "target_is_event_status": True,
        "universe_path": path, "scientific_configuration_sha256": "c" * 64,
    }
    return compile_web_scientific_runtime_projection(
        **coordinates, **({"exposure_decisions": decisions} if decisions else {}),
    )


def _draft(question=ASSOCIATION):
    return AnalysisPlan(research_question=question, steps=[
        AnalysisStep(
            step_id="initial_fit", intent="Fit the adjusted association.",
            planned_analysis_role="primary", method="adjusted_association_models",
            inputs=["artifact:analysis_cohort", "marker_a", "event_y", "adjust_q"],
            expected_outputs=["table:adjusted_association_estimates"],
        ),
    ])


def _bind(projection, draft):
    authority = load_current_case_scientific_runtime_authority(projection.authority)
    plan = AnalysisPlan.model_validate(authority.bind_plan(draft).model_dump(mode="json"))
    authority.validate_plan(plan)
    return authority, plan


def test_separate_exposures_register_and_run_the_same_design(universe, tmp_path):
    path, frame = universe
    decision = _decision("analyse_both")
    projection = _project(path, (decision,))
    authority, plan = _bind(projection, _draft())
    assert [step.planned_analysis_role for step in plan.steps] == ["primary", "secondary"]
    primary, separate = plan.steps
    assert primary.inputs == _bind(_project(path), _draft())[1].steps[0].inputs
    assert set(separate.inputs) == set(primary.inputs) - {"marker_a"} | {"marker_b"}
    assert landmark_spline_executor_owns_step(separate, plan=plan, authority=authority)
    selection = select_standard_executor(
        separate, plan=plan, current_case_scientific_runtime_authority=authority,
        scientific_runtime_projection_sha256=projection.projection_sha256,
    )
    assert selection is not None
    assert selection.consumed_input_keys == ("artifact:analysis_cohort",)
    assert "additional_exposure='marker_b'" in selection.code
    assert all(key.endswith("__marker_b") for key in separate.expected_outputs)
    result = run_landmark_spline_association(
        frame=frame, authority=authority, runtime_projection_sha256=projection.projection_sha256,
        out_dir=tmp_path / "secondary", additional_exposure="marker_b",
    )
    assert set(result["output_files"]) == set(separate.expected_outputs)
    receipt = result["scientific_runtime_receipt"]
    assert receipt["landmark_hours"] == authority.landmark_hours
    assert receipt["adjustment_columns"] == ["adjust_q"]
    assert receipt["parent_execution_contract_sha256"] == authority.execution_contract_sha256
    curve = pd.read_csv(tmp_path / "secondary" / result["output_files"]["table:landmark_rcs_curve__marker_b"])
    assert set(curve["exposure"]) == {"marker_b"}
    assert all(math.isfinite(value) for value in curve["adjusted_odds_ratio"])
    with pytest.raises(ValueError, match="knots are not distinct"):
        run_landmark_spline_association(
            frame=frame.assign(marker_b=0.0), authority=authority,
            runtime_projection_sha256=projection.projection_sha256,
            out_dir=tmp_path / "failed_fit", additional_exposure="marker_b",
        )
    assert not (tmp_path / "failed_fit").exists()
    with pytest.raises(CurrentCaseScientificAuthorityError, match="steps drifted"):
        authority.validate_plan(plan.model_copy(update={"steps": [primary]}))
    requirement = QuestionRequirement(
        id="r1", kind="analysis", aim_role="primary", quote=ASSOCIATION,
        concepts=["marker_a", "marker_b", "event_y"], analysis_exposures=["marker_a", "marker_b"],
        coverage="needs_choice",
    )
    row, = judge_question_requirements(
        [requirement], plan=plan, question=plan.research_question, family_template=True,
        relatives=lambda name: frozenset({name}), check_gap=lambda _: False,
        decisions=(decision,), sealed=("marker_a", "event_y"),
    )
    assert row.disposition == "covered"
    assert set(row.owner_step_ids) == {primary.step_id, separate.step_id}
    _assert_restored_statement(tmp_path, authority, plan, requirement, decision)


def _assert_restored_statement(tmp_path, authority, plan, requirement, decision):
    methods = "Explain the model design"
    question = f"{ASSOCIATION}. {methods}."
    question_context = ResearchContext(
        research_question=question, primary_exposure="marker_a", target_outcome="event_y",
        cohort=CohortDescriptor(cohort_name="synthetic", database="synthetic", n_stays=0),
        variables=[
            ConceptDescriptor(name="marker_a", role=VariableRole.LAB, dtype="float64"),
            ConceptDescriptor(name="marker_b", role=VariableRole.LAB, dtype="float64"),
            ConceptDescriptor(name="event_y", role=VariableRole.OUTCOME, dtype="int64"),
        ],
        user_preferences={"data_constraints": json.dumps({
            EXPOSURE_DECISIONS_KEY: [decision.model_dump(mode="json")],
        })},
    )
    other = QuestionRequirement(id="r2", kind="design_rationale", quote=methods, coverage="plan")
    initial = plan.model_copy(update={"research_question": question, "steps": [plan.steps[0]]})
    revised = plan.model_copy(update={"research_question": question})
    drafts = iter([(initial, (requirement, other)), (revised, (other,)), (revised, (other,))])

    def draft():
        planning_repair_prompt()
        candidate, requirements = next(drafts)
        findings = question_requirement_outcome(
            context=question_context, plan=candidate, run_dir=tmp_path,
            facts=SimpleNamespace(family_template=True, question_requirements=requirements),
            runtime_authority=authority,
        )
        return human_review_requests_for_plan(
            findings=findings, plan=candidate, question=question, require_plan_review=True,
            evidence=SimpleNamespace(root=tmp_path, records=lambda: ()),
        )

    requests, _ = run_plan_with_repairs(draft, check_failure=lambda _: {}, notify=lambda _: None)
    review = json.loads((tmp_path / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text())
    restored, = (item for item in review["judged"] if item["quote"] == ASSOCIATION)
    assert restored["restored_by_host"] is True
    assert restored["disposition"] == "covered"
    assert all(request.payload.get("approval_allowed") is not False for request in requests)


def test_single_exposure_projection_keeps_one_owner(universe):
    path, _ = universe
    reviewed = _project(path, (_decision("only_primary"),))
    original = _project(path)
    assert reviewed == original
    _, plan = _bind(reviewed, _draft("Estimate the association of marker_a with event_y"))
    assert len(plan.steps) == 1
    assert plan.steps[0].planned_analysis_role == "primary"


def test_primary_plus_sensitivity_registers_a_sensitivity_owner(universe):
    path, _ = universe
    authority, plan = _bind(_project(path, (_decision("primary_and_secondary"),)), _draft())
    assert [step.planned_analysis_role for step in plan.steps] == ["primary", "sensitivity"]
    step = plan.steps[1]
    assert step.model_requirements[0].analysis_role == "sensitivity"
    assert step.model_requirements[0].required_for_step_success
    assert landmark_spline_executor_owns_step(step, plan=plan, authority=authority)


def test_source_limitation_precedes_confirmation(universe, tmp_path, monkeypatch):
    from easyicu.webserver import research_launch_scientific

    _, frame = universe
    path = tmp_path / "single_exposure.parquet"
    frame.drop(columns="marker_b").to_parquet(path, index=False)
    monkeypatch.setattr(
        research_launch_scientific, "bound_source_planning_concepts",
        lambda source, **kwargs: {"marker_a", "event_y", "adjust_q"},
    )
    payloads = {"question_requirements_review.json": {"judged": [{
        "disposition": "not_covered", "quote": ASSOCIATION,
        "exposure_choice": {"primary_exposure": "marker_a", "additional_exposures": ["marker_b"]},
    }]}}
    card = pending_roster_arrangement_card({"data_source": {"path": str(path)}}, payloads)
    context = card["decision_context"]
    assert context.get("limitation", {}).get("reason_code") == "exposure_arrangement_source_unavailable"
    assert [option["option_id"] for option in context["options"]] == ["use_first_only"]
    assert "marker_b" in card["question"]
    with pytest.raises(PlanDecisionError) as rejected:
        compile_plan_decision(
            decision_code=ROSTER_ARRANGEMENT_DECISION, option_id="analyse_both", study={},
            agent_plan={}, decision_card=context, card_sha256=context["card_sha256"],
        )
    assert rejected.value.code == "plan_decision_option_unknown"
    with pytest.raises(WebScientificRuntimeProjectionError) as caught:
        _project(path, (_decision("analyse_both"),))
    assert caught.value.code == "exposure_arrangement_source_unavailable"


# Bounds of the sealed AnalysisStep clause for separate signed spline owners
# (supervisor reseal #2, 2026-11-24). The clause admits model_requirements on a
# signed_landmark_restricted_cubic_spline step only for a secondary or
# sensitivity owner with exactly one matching requirement and a runtime outcome
# contract bound to the step's ICU rules. Breaking any one condition must
# re-raise the original rejection, unchanged.

ORIGINAL_REJECTION = "model_requirements are currently supported only on"


def _separate_step_payload(universe_fixture):
    path, _ = universe_fixture
    _, plan = _bind(_project(path, (_decision("analyse_both"),)), _draft())
    separate = plan.steps[1]
    assert separate.method == "signed_landmark_restricted_cubic_spline"
    assert separate.planned_analysis_role == "secondary"
    return separate.model_dump(mode="json")


def test_the_qualifying_separate_owner_validates(universe):
    payload = _separate_step_payload(universe)
    assert AnalysisStep.model_validate(payload).model_requirements


def _break_method(payload):
    payload["method"] = "landmark_restricted_cubic_spline_unsigned"


def _break_runtime_contract(payload):
    payload["runtime_outcome_contract"] = None


def _break_rule_binding(payload):
    payload["icu_rule_refs"] = []


def _break_single_requirement(payload):
    extra = dict(payload["model_requirements"][0])
    extra["requirement_id"] = f"{extra['requirement_id']}_extra"
    payload["model_requirements"] = [*payload["model_requirements"], extra]


@pytest.mark.parametrize(
    "breaker",
    [
        _break_method,
        _break_runtime_contract,
        _break_rule_binding,
        _break_single_requirement,
    ],
    ids=["method", "runtime_contract", "rule_binding", "single_requirement"],
)
def test_each_broken_condition_reraises_the_original_rejection(universe, breaker):
    payload = _separate_step_payload(universe)
    breaker(payload)
    with pytest.raises(ValueError, match=ORIGINAL_REJECTION):
        AnalysisStep.model_validate(payload)
