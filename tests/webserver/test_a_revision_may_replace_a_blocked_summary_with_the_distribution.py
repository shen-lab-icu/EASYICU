"""The review's own repair of a blocked primary summary is one the revision guard admits (0.1.5).

Dev9 E1: a descriptive plan summarised an exposure and a binary outcome with the
one-measurement summary action.  Review blocked it and routed the repair to the
Planner, but carried no typed structural remediation, so the Planner's revision
was refused as an unrequested analysis and the plan stayed stuck.  The finding
now carries the replacement (the exposure/outcome distribution step, keeping the
step id), and the guard recognises that step by its typed spec.  Synthetic only.
"""

from __future__ import annotations

import pytest

from easyicu.research_agent.planning.scientific_review import build_plan_scientific_review
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    ConceptDescriptor,
    EndpointSpec,
    VariableRole,
)
from easyicu.webserver import research_plan_revision as owner
from easyicu.webserver.research_pipeline_run_errors import ResearchPipelineRunError
from tests.support.descriptive_plans import descriptive_context

SCOPE = "PRIMARY_DESCRIPTIVE_SUMMARY_SCOPE_UNRESOLVED"
SPEC = {
    "exposure": "sepsis", "exposure_levels": [0, 1], "outcome": "death", "outcome_levels": [0, 1],
    "outcome_positive_value": 1, "level_match_policy": "exact_typed",
    "denominator_policy": "observed_outcome_rows", "missing_outcome_policy": "exclude_from_denominator",
    "confidence_level": 0.95,
}
INPUTS = ["artifact:analysis_cohort", "sepsis", "death"]


def _context():
    context = descriptive_context(
        variable="lact",
        question="What proportion of adult ICU stays have sepsis and how does hospital mortality differ with sepsis?",
    )
    binary = {"levels": [0, 1], "n_unique": 2, "is_binary": True}
    context.variables.append(ConceptDescriptor(name="sepsis", role=VariableRole.OTHER, dtype="int64", observed_domain=binary))
    context.variables.append(ConceptDescriptor(name="death", role=VariableRole.OUTCOME, dtype="int64", observed_domain=binary))
    return context.model_copy(update={
        "primary_exposure": "sepsis", "target_outcome": "death",
        "endpoint": EndpointSpec(name="death", kind="binary", levels=[0, 1], absence_semantics="no_absent_rows"),
        "cohort": context.cohort.model_copy(update={"requested_outcome_columns": ["death"], "outcome_columns": ["death"]}),
    })


def _blocked_plan(context) -> AnalysisPlan:
    step = AnalysisStep(
        step_id="descriptive_sepsis_mortality", planned_analysis_role="primary", method="empirical_summary",
        scientific_action_id="descriptive.descriptive_summary", intent="Describe sepsis and mortality.",
        inputs=INPUTS, expected_outputs=["table:cohort_summary", "table:distribution_summary"],
    )
    return AnalysisPlan(research_question=context.research_question, analysis_type="descriptive_epidemiology", steps=[step])


def _revised(plan: AnalysisPlan, *steps: AnalysisStep) -> AnalysisPlan:
    return plan.model_copy(update={"steps": list(steps)})


def _distribution_step(step_id="descriptive_sepsis_mortality") -> AnalysisStep:
    return AnalysisStep(
        step_id=step_id, planned_analysis_role="primary", method="descriptive", intent="Describe sepsis and mortality.",
        inputs=INPUTS, expected_outputs=["table:exposure_outcome_distribution"], exposure_outcome_distribution_spec=SPEC,
    )


@pytest.fixture()
def blocked():
    context = _context()
    plan = _blocked_plan(context)
    review = build_plan_scientific_review(context=context, plan=plan)
    guard = owner.PlanRevisionGuard.from_review(plan=plan.model_dump(mode="json"), review=review)
    return context, plan, review, guard


def test_the_blocking_finding_carries_the_replacement_it_asks_for(blocked):
    _context_, _plan_, review, _guard = blocked
    finding = next(item for item in review.findings if item.code == SCOPE)

    (repair,) = finding.structural_remediations

    assert (repair.operation, repair.module, repair.planned_analysis_role, repair.step_id) == (
        "replace_module", "exposure_outcome_distribution", "primary", "descriptive_sepsis_mortality",
    )
    assert {"sepsis", "death"} <= set(repair.inputs)
    assert "exposure_outcome_distribution" in finding.remediation
    assert "measurement_audit" not in finding.remediation


def test_the_revision_that_follows_the_finding_is_admitted(blocked):
    context, plan, _review, guard = blocked

    receipt = guard.validate_plan(plan=_revised(plan, _distribution_step()), context=context)

    assert receipt is not None
    assert [change.finding_code for change in receipt.structural_changes] == [SCOPE]


def test_the_repair_is_single_use_and_keeps_the_step_it_replaces(blocked):
    context, plan, _review, guard = blocked

    with pytest.raises(ResearchPipelineRunError) as other_id:
        guard.validate_plan(plan=_revised(plan, _distribution_step("another_step")), context=context)
    with pytest.raises(ResearchPipelineRunError) as twice:
        guard.validate_plan(
            plan=_revised(plan, _distribution_step(), _distribution_step("second_distribution")), context=context,
        )

    assert other_id.value.code == "revision_added_unrequested_analysis"
    assert twice.value.code == "revision_added_unrequested_analysis"


def test_a_primary_measurement_audit_is_still_not_authorised_here(blocked):
    context, plan, _review, guard = blocked
    audit = AnalysisStep(
        step_id="measurement_quality_audit", planned_analysis_role="primary", method="measurement_audit",
        intent="Audit the measurements.", inputs=INPUTS, expected_outputs=["table:measurement_missingness"],
    )

    with pytest.raises(ResearchPipelineRunError) as error:
        guard.validate_plan(plan=_revised(plan, audit), context=context)

    assert error.value.code == "revision_added_unrequested_analysis"
