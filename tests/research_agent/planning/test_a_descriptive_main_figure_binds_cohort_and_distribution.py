"""A descriptive plan's main figure is bound to the cohort ledger and the distribution (0.1.5)."""

from __future__ import annotations

from easyicu.research_agent.contracts.figure_plan import (
    COHORT_FLOW_INPUT,
    EXPOSURE_OUTCOME_DISTRIBUTION_INPUT,
)
from easyicu.research_agent.planning.figure_plan_shaping import (
    bind_deterministic_figure_panels,
    ensure_cohort_accounting_figure_step,
    ensure_descriptive_context_figure_step,
)
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, ArtifactConsumptionContract


def _producer(step_id: str, output: str, **extra) -> AnalysisStep:
    return AnalysisStep(
        step_id=step_id, planned_analysis_role="auxiliary", intent="Produce the table.",
        method="descriptive", expected_outputs=[output], **extra,
    )


def _plan(analysis_type: str, *extra: AnalysisStep, flow: bool = True) -> AnalysisPlan:
    steps = [_producer("02_distribution", EXPOSURE_OUTCOME_DISTRIBUTION_INPUT)]
    if flow:
        steps.insert(0, _producer("01_cohort", COHORT_FLOW_INPUT))
    return AnalysisPlan(
        research_question="Describe sepsis prevalence and mortality.",
        analysis_type=analysis_type, steps=[*steps, *extra],
    )


def _cohort_figure() -> AnalysisStep:
    return AnalysisStep(
        step_id="09_cohort_figure", planned_analysis_role="auxiliary", intent="Draw the ledger.",
        method="visualization", inputs=[COHORT_FLOW_INPUT], expected_outputs=["figure:cohort_flow"],
        input_consumption_contracts=[ArtifactConsumptionContract(input_key=COHORT_FLOW_INPUT, mode="all_rows")],
    )


def test_a_descriptive_plan_gets_one_figure_reading_both_tables():
    shaped, findings = ensure_descriptive_context_figure_step(plan=_plan("descriptive_epidemiology"))
    shaped, _ = bind_deterministic_figure_panels(plan=shaped)

    figure = shaped.steps[-1]
    assert figure.inputs == [COHORT_FLOW_INPUT, EXPOSURE_OUTCOME_DISTRIBUTION_INPUT]
    assert [panel.article_role for panel in figure.figure_panels] == [
        "cohort_accounting", "distribution", "descriptive_result",
    ]
    assert findings[0].detail["reason"] == "descriptive_cohort_distribution_figure_bound"


def test_the_host_does_not_add_a_second_cohort_figure_or_repeat_itself():
    shaped, _ = ensure_descriptive_context_figure_step(plan=_plan("descriptive_epidemiology"))

    again, repeated = ensure_descriptive_context_figure_step(plan=shaped)
    with_cohort, cohort_findings = ensure_cohort_accounting_figure_step(plan=shaped)

    assert again == shaped and repeated == []
    assert with_cohort == shaped and cohort_findings == []


def test_an_association_plan_keeps_the_single_source_context_figure():
    shaped, findings = ensure_descriptive_context_figure_step(plan=_plan("association_study"))

    assert shaped.steps[-1].inputs == [EXPOSURE_OUTCOME_DISTRIBUTION_INPUT]
    assert findings[0].detail["reason"] == "descriptive_context_figure_bound_to_typed_source"


def test_a_descriptive_plan_without_a_cohort_ledger_keeps_the_single_source_figure():
    shaped, _ = ensure_descriptive_context_figure_step(plan=_plan("descriptive_epidemiology", flow=False))

    assert shaped.steps[-1].inputs == [EXPOSURE_OUTCOME_DISTRIBUTION_INPUT]


def test_a_cohort_figure_the_plan_already_has_is_not_replaced():
    shaped, _ = ensure_descriptive_context_figure_step(
        plan=_plan("descriptive_epidemiology", _cohort_figure())
    )

    assert shaped.steps[-1].inputs == [EXPOSURE_OUTCOME_DISTRIBUTION_INPUT]
    assert [step.step_id for step in shaped.steps].count("09_cohort_figure") == 1

