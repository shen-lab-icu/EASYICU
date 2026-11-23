"""A verified quote in the question keeps an uncovered requirement open."""

from easyicu.research_agent.planning.question_requirements import (
    QuestionRequirement,
    judge_question_requirements,
    question_requirement_findings,
)
from easyicu.research_agent.schema import AnalysisPlan


def test_default_handling_cannot_waive_an_explicit_measurement_audit():
    quote = "Audit recording gaps for the synthetic sensor"
    question = f"Describe the synthetic sensor readings. {quote}."
    plan = AnalysisPlan(research_question=question, steps=[])
    requirement = QuestionRequirement(
        id="r1", kind="measurement_audit", quote=quote,
        concepts=["synthetic_sensor"], coverage="plan",
    )
    judged = judge_question_requirements(
        [requirement], plan=plan, family_template=True,
        relatives=lambda concept: frozenset({concept}), check_gap=lambda _: None,
        question=question, adopt_default_limitation=True,
    )
    assert judged[0].disposition == "not_covered"
    finding, = question_requirement_findings(judged)
    assert finding.detail["approval_allowed"] is False
    assert finding.detail["requirements"][0]["quote"] == quote
