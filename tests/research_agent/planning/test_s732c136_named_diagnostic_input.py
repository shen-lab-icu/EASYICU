"""A planned model diagnostic still depends on the question's named input."""

import pytest

from easyicu.research_agent.planning.question_requirements import (
    QuestionRequirement,
    judge_question_requirements,
)
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, RuntimeOutcomeContract


def test_diagnostic_outputs_do_not_replace_the_named_exposure():
    quote = "test the proportional hazards assumption"
    question = f"Model survival against marker_q, then {quote}."
    requirement = QuestionRequirement(
        id="r1", kind="analysis", quote=quote, concepts=["marker_q"], coverage="plan",
    )
    owner = "scientific_runtime_contract:" + "a" * 64
    primary = AnalysisStep(
        step_id="primary_survival",
        planned_analysis_role="primary",
        method="signed_landmark_survival_suite",
        intent="Fit the survival model and check its assumptions.",
        inputs=["event_y"],
        expected_outputs=[
            "table:landmark_cox_summary",
            "table:landmark_ph_diagnostics",
            "table:landmark_rmst_summary",
            "table:landmark_time_varying_cox_summary",
        ],
        icu_rule_refs=[owner],
        runtime_outcome_contract=RuntimeOutcomeContract(owner_ref=owner, outcomes=["event_y"]),
    )
    plan = AnalysisPlan(research_question=question, analysis_type="survival_analysis", steps=[primary])

    def disposition(candidate):
        (judged,) = judge_question_requirements(
            (requirement,), plan=candidate, family_template=True,
            relatives=lambda concept: frozenset({concept}),
            check_gap=lambda gap: pytest.fail("Unexpected gap"), question=question,
        )
        return judged.disposition

    assert disposition(plan) == "not_covered"
    bound = primary.model_copy(update={"inputs": [*primary.inputs, "marker_q"]})
    assert disposition(plan.model_copy(update={"steps": [bound]})) == "covered"
