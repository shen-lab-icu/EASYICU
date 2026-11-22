"""Synthetic regressions for statistical and clinical abbreviation readings."""

import pytest

from easyicu.research_agent.planning.question_requirements import (
    QUESTION_REQUIREMENTS_REVIEW_FILENAME,
    QuestionRequirement,
    judge_question_requirements,
)
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, RuntimeOutcomeContract
from easyicu.webserver.pi_copilot.question_requirement_notes import project_question_requirement_notes
from easyicu.webserver.research_launch_scientific import _metadata_only_planning_coordinates
from easyicu.webserver.study_intent import catalog_named_concepts, named_study_concepts


_TEST_CLAUSE = "做比例风险检验"
_FALLBACK_CLAUSE = "PH 不成立时不报告单一恒定 HR"
_QUESTION = f"用 Cox 分析胆红素与生存的关系，{_TEST_CLAUSE}；{_FALLBACK_CLAUSE}。"
_PH_OUTPUTS = (
    "table:landmark_ph_diagnostics",
    "table:landmark_rmst_summary",
    "table:landmark_time_varying_cox_summary",
)


def _study_concepts(question):
    return {concept for concepts, _ in named_study_concepts(question) for concept in concepts}


def test_methods_acronyms_do_not_bind_clinical_coordinates():
    assert "ph" not in _study_concepts(_QUESTION)
    assert not {"ph", "hr"}.intersection(catalog_named_concepts(_QUESTION))
    coordinates = _metadata_only_planning_coordinates(question=_QUESTION, database="miiv")
    assert coordinates["primary_exposure"] == "bili"
    assert not any(
        {"ph", "hr"}.intersection(row["concepts"])
        for row in coordinates["question_named_concepts"]
    )


@pytest.mark.parametrize(("token", "clinical", "statistical", "term"), [
    ("PH", "Measure arterial pH alongside survival.", "用KM估计生存并检查PH假设", "proportional_hazards"),
    ("HR", "Summarize HR in bpm.", "Report HR from a Cox model.", "hazard_ratio"),
    ("PLR", "Summarize PLR from the blood count.", "Report PLR for diagnostic accuracy.", "positive_likelihood_ratio"),
])
def test_abbreviation_resolution_is_typed_and_contextual(token, clinical, statistical, term):
    assert token.lower() in _study_concepts(clinical)
    assert token.lower() not in _study_concepts(statistical)
    assert token.lower() not in _study_concepts(f"Summarize {token}.")

    from easyicu.research_agent.research_context.question_abbreviations import (
        question_abbreviation_readings,
    )

    def reading(question):
        return next(item for item in question_abbreviation_readings(question) if item.token.upper() == token)

    assert reading(clinical).meaning == "clinical"
    assert reading(statistical).meaning == "statistical"
    assert reading(statistical).statistical_term == term
    ambiguous = reading(f"Summarize {token}.")
    assert ambiguous.meaning == "ambiguous"
    assert ambiguous.clinical_concept == token.lower()
    assert ambiguous.statistical_term == term


def _plan(question, *, outputs, intent="Execute the sealed survival suite.", inputs=("signal_a",)):
    owner = "scientific_runtime_contract:" + "a" * 64
    return AnalysisPlan(
        research_question=question,
        analysis_type="survival_analysis",
        steps=[AnalysisStep(
            step_id="primary_survival",
            planned_analysis_role="primary",
            method="signed_landmark_survival_suite",
            intent=intent,
            inputs=list(inputs),
            expected_outputs=["table:landmark_cox_summary", *outputs],
            icu_rule_refs=[owner],
            runtime_outcome_contract=RuntimeOutcomeContract(owner_ref=owner, outcomes=["event_b"]),
        )],
    )


def _judge(requirement, plan):
    return judge_question_requirements(
        [requirement], plan=plan, family_template=True,
        relatives=lambda concept: frozenset({concept}),
        check_gap=lambda gap: ("unverified", "Synthetic gap"),
        question=plan.research_question,
    )[0]


@pytest.mark.parametrize("quote", [_TEST_CLAUSE, _FALLBACK_CLAUSE])
@pytest.mark.parametrize("concepts", [[], ["ph"]])
def test_atomic_ph_requirement_needs_all_typed_outputs_and_keeps_forward_action(quote, concepts):
    requirement = QuestionRequirement(id="r1", kind="analysis", quote=quote, concepts=concepts, coverage="plan")
    present = _judge(requirement, _plan(_QUESTION, outputs=_PH_OUTPUTS))
    assert present.disposition == "covered"
    assert present.owner_step_ids == ("primary_survival",)

    partial = _judge(requirement, _plan(_QUESTION, outputs=_PH_OUTPUTS[:-1], intent=quote))
    assert partial.disposition == "not_covered"
    notes = project_question_requirement_notes({QUESTION_REQUIREMENTS_REVIEW_FILENAME: {
        "judged_on_plan_under_review": True, "route": "family_template", "judged": [partial.row()],
    }})
    forward = notes["forward_decision"]
    assert forward["code"] == "QUESTION_REQUIREMENT_NOT_COVERED"
    options = forward["decision_context"]["options"]
    assert any(option["kind"] == "prefill" for option in options)


def test_compound_ph_requirement_requires_owner_for_each_clause():
    requirement = QuestionRequirement(
        id="r1", kind="analysis", quote=f"{_TEST_CLAUSE}；{_FALLBACK_CLAUSE}", coverage="plan",
        clauses=[_TEST_CLAUSE, _FALLBACK_CLAUSE],
    )
    present = _judge(requirement, _plan(_QUESTION, outputs=_PH_OUTPUTS))
    assert present.disposition == "covered"
    assert all(row["evidence"]["source"] == "host_verified" for row in present.clauses)

    absent = _judge(requirement, _plan(_QUESTION, outputs=(), intent=_TEST_CLAUSE))
    assert absent.disposition == "not_covered"
    assert all(row["disposition"] == "not_covered" for row in absent.clauses)


def test_survival_outputs_cannot_cover_a_blood_ph_measurement_clause():
    clauses = ["Check arterial pH", "test the Cox PH assumption"]
    quote = " and ".join(clauses)
    requirement = QuestionRequirement(
        id="r1", kind="analysis", quote=quote, concepts=["ph"], coverage="plan", clauses=clauses,
    )
    assert "ph" in _study_concepts(quote)
    judged = _judge(requirement, _plan(quote, outputs=_PH_OUTPUTS, inputs=("ph",)))
    assert judged.disposition == "not_covered"
    assert [row["disposition"] for row in judged.clauses] == ["not_covered", "covered"]


def test_ph_diagnostic_on_a_named_lab_exposure_still_requires_that_input():
    question = "Model survival against arterial pH, then test the PH assumption."
    requirement = QuestionRequirement(
        id="r1", kind="analysis", quote="test the PH assumption", concepts=["ph"], coverage="plan",
    )
    present = _judge(requirement, _plan(question, outputs=_PH_OUTPUTS, inputs=("ph",)))
    assert present.disposition == "covered"
    absent = _judge(requirement, _plan(question, outputs=_PH_OUTPUTS))
    assert absent.disposition == "not_covered"
