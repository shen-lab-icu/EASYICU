"""A blocked descriptive primary summary over {closed G, binary outcome} is repaired by exposure_outcome_distribution.

When a descriptive_epidemiology context has primary_exposure=None and a binary
target_outcome, a primary descriptive.descriptive_summary over {target_outcome, G}
(plus cohort products and optional id columns) where G has a closed domain is
repaired by replacing that step with exposure_outcome_distribution over G and the
outcome -- never by measurement_audit.  Open-domain (continuous) G and genuine
multi-measurement ungrouped questions without a binary endpoint keep the
measurement_audit path.  Synthetic metadata only.
"""

from __future__ import annotations

import pytest

from easyicu.research_agent.planning.publication_readiness import required_plan_shape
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
STEP_ID = "summary_step"
OUTCOME = "event_flag"
COHORT = "artifact:analysis_cohort"


def _binary_outcome_context(*, extra_variables: list[ConceptDescriptor]):
    context = descriptive_context(
        variable="lab_y",
        question="How does event_flag vary across groups in adult ICU stays?",
    )
    binary = {"levels": [0, 1], "n_unique": 2, "is_binary": True}
    variables = [
        v for v in context.variables if v.name == "stay_id"
    ] + [
        *extra_variables,
        ConceptDescriptor(
            name=OUTCOME, role=VariableRole.OUTCOME, dtype="int64", observed_domain=binary,
        ),
    ]
    return context.model_copy(update={
        "variables": variables,
        "primary_exposure": None,
        "target_outcome": OUTCOME,
        "endpoint": EndpointSpec(
            name=OUTCOME, kind="binary", levels=[0, 1], absence_semantics="no_absent_rows",
        ),
        "cohort": context.cohort.model_copy(
            update={"requested_outcome_columns": [OUTCOME], "outcome_columns": [OUTCOME]}
        ),
    })


def _blocked_plan(context, inputs: list[str]) -> AnalysisPlan:
    step = AnalysisStep(
        step_id=STEP_ID,
        planned_analysis_role="primary",
        method="empirical_summary",
        scientific_action_id="descriptive.descriptive_summary",
        intent="Summarize the selected columns.",
        inputs=inputs,
        expected_outputs=["table:cohort_summary", "table:distribution_summary"],
    )
    return AnalysisPlan(
        research_question=context.research_question,
        analysis_type="descriptive_epidemiology",
        steps=[step],
    )


def _distribution_step(*, grouping: str, levels: list, step_id: str = STEP_ID) -> AnalysisStep:
    return AnalysisStep(
        step_id=step_id,
        planned_analysis_role="primary",
        method="descriptive",
        intent="Describe event_flag across grouping levels.",
        inputs=[COHORT, grouping, OUTCOME],
        expected_outputs=["table:exposure_outcome_distribution"],
        exposure_outcome_distribution_spec={
            "exposure": grouping,
            "exposure_levels": levels,
            "outcome": OUTCOME,
            "outcome_levels": [0, 1],
            "outcome_positive_value": 1,
            "level_match_policy": "exact_typed",
            "denominator_policy": "observed_outcome_rows",
            "missing_outcome_policy": "exclude_from_denominator",
            "confidence_level": 0.95,
        },
    )


@pytest.mark.parametrize(
    "grouping,descriptor,include_id",
    [
        (
            "flag_a",
            ConceptDescriptor(
                name="flag_a",
                role=VariableRole.OTHER,
                dtype="int64",
                observed_domain={"levels": [0, 1], "n_unique": 2, "is_binary": True},
            ),
            False,
        ),
        (
            "ward_type",
            ConceptDescriptor(
                name="ward_type",
                role=VariableRole.DEMOGRAPHIC,
                dtype="object",
                observed_domain={"levels": ["A", "B", "C"], "n_unique": 3},
            ),
            True,
        ),
    ],
)
def test_no_exposure_binary_outcome_with_closed_grouping_gets_distribution_remediation(
    grouping, descriptor, include_id,
):
    extra = [
        descriptor,
        ConceptDescriptor(name="lab_y", role=VariableRole.LAB, dtype="float64"),
    ]
    context = _binary_outcome_context(extra_variables=extra)
    inputs = [*(["stay_id"] if include_id else []), grouping, OUTCOME, COHORT]
    plan = _blocked_plan(context, inputs)

    shape = required_plan_shape(context, analysis_type=plan.analysis_type)
    assert not [item for item in shape if item.kind == "measurement_audit"]

    review = build_plan_scientific_review(context=context, plan=plan)
    assert review.facts["required_plan_shape"] == [item.model_dump(mode="json") for item in shape]

    finding = next(item for item in review.findings if item.code == SCOPE)
    (repair,) = finding.structural_remediations
    assert (repair.operation, repair.module, repair.planned_analysis_role, repair.step_id) == (
        "replace_module", "exposure_outcome_distribution", "primary", STEP_ID,
    )
    assert set(repair.inputs) == {grouping, OUTCOME, COHORT}
    assert "exposure_outcome_distribution" in finding.remediation
    assert "measurement_audit" not in finding.remediation


def test_revision_guard_admits_distribution_replacement_and_rejects_primary_audit():
    ward = ConceptDescriptor(
        name="ward_type",
        role=VariableRole.DEMOGRAPHIC,
        dtype="object",
        observed_domain={"levels": ["A", "B", "C"], "n_unique": 3},
    )
    context = _binary_outcome_context(extra_variables=[ward])
    plan = _blocked_plan(context, ["ward_type", OUTCOME, COHORT])
    review = build_plan_scientific_review(context=context, plan=plan)
    guard = owner.PlanRevisionGuard.from_review(plan=plan.model_dump(mode="json"), review=review)

    replacement = _distribution_step(grouping="ward_type", levels=["A", "B", "C"])
    receipt = guard.validate_plan(
        plan=plan.model_copy(update={"steps": [replacement]}),
        context=context,
    )
    assert receipt is not None
    assert [change.finding_code for change in receipt.structural_changes] == [SCOPE]

    with pytest.raises(ResearchPipelineRunError) as wrong_id:
        guard.validate_plan(
            plan=plan.model_copy(
                update={"steps": [_distribution_step(grouping="ward_type", levels=["A", "B", "C"], step_id="other_id")]}
            ),
            context=context,
        )
    assert wrong_id.value.code == "revision_added_unrequested_analysis"

    for audit_step_id in (STEP_ID, "added_primary_audit"):
        audit = AnalysisStep(
            step_id=audit_step_id,
            planned_analysis_role="primary",
            method="measurement_audit",
            intent="Audit measurements.",
            inputs=[COHORT, "ward_type", OUTCOME],
            expected_outputs=["table:measurement_missingness"],
        )
        with pytest.raises(ResearchPipelineRunError) as audit_error:
            guard.validate_plan(
                plan=plan.model_copy(update={"steps": [audit]}),
                context=context,
            )
        assert audit_error.value.code == "revision_added_unrequested_analysis"


@pytest.mark.parametrize("with_unused_closed_var", [False, True])
def test_open_domain_continuous_grouping_does_not_get_distribution_remediation(with_unused_closed_var):
    extra = [
        ConceptDescriptor(name="lab_y", role=VariableRole.LAB, dtype="float64"),
    ]
    if with_unused_closed_var:
        extra.append(
            ConceptDescriptor(
                name="ward_type",
                role=VariableRole.DEMOGRAPHIC,
                dtype="object",
                observed_domain={"levels": ["A", "B"], "n_unique": 2},
            )
        )
    context = _binary_outcome_context(extra_variables=extra)
    plan = _blocked_plan(context, ["lab_y", OUTCOME, COHORT])
    review = build_plan_scientific_review(context=context, plan=plan)

    finding = next(item for item in review.findings if item.code == SCOPE)
    assert all(r.module != "exposure_outcome_distribution" for r in finding.structural_remediations)
    (repair,) = finding.structural_remediations
    assert (repair.operation, repair.module, repair.planned_analysis_role, repair.step_id) == (
        "replace_module", "measurement_audit", "primary", STEP_ID,
    )
    assert "measurement_audit" in finding.remediation
    assert "exposure_outcome_distribution" not in finding.remediation


def test_several_measurements_without_binary_endpoint_keeps_audit_unlike_closed_binary_outcome():
    audit_context = descriptive_context(
        variable="vital_x",
        question="How often were vital_x and lab_y recorded on day one?",
    )
    audit_context = audit_context.model_copy(update={
        "variables": [
            *audit_context.variables,
            ConceptDescriptor(name="lab_y", role=VariableRole.LAB, dtype="float64"),
        ],
    })
    audit_plan = _blocked_plan(audit_context, ["vital_x", "lab_y", COHORT])
    audit_shape = required_plan_shape(audit_context, analysis_type=audit_plan.analysis_type)
    assert any(item.key == "primary_audit" and item.kind == "measurement_audit" for item in audit_shape)
    audit_review = build_plan_scientific_review(context=audit_context, plan=audit_plan)
    audit_finding = next(item for item in audit_review.findings if item.code == SCOPE)
    (audit_repair,) = audit_finding.structural_remediations
    assert (audit_repair.operation, audit_repair.module, audit_repair.planned_analysis_role, audit_repair.step_id) == (
        "replace_module", "measurement_audit", "primary", STEP_ID,
    )
    assert "measurement_audit" in audit_finding.remediation

    dist_context = _binary_outcome_context(extra_variables=[
        ConceptDescriptor(
            name="flag_a",
            role=VariableRole.OTHER,
            dtype="int64",
            observed_domain={"levels": [0, 1], "n_unique": 2, "is_binary": True},
        ),
    ])
    dist_plan = _blocked_plan(dist_context, ["flag_a", OUTCOME, COHORT])
    dist_shape = required_plan_shape(dist_context, analysis_type=dist_plan.analysis_type)
    assert not any(item.kind == "measurement_audit" for item in dist_shape)
    dist_review = build_plan_scientific_review(context=dist_context, plan=dist_plan)
    dist_finding = next(item for item in dist_review.findings if item.code == SCOPE)
    (dist_repair,) = dist_finding.structural_remediations
    assert (dist_repair.operation, dist_repair.module, dist_repair.planned_analysis_role, dist_repair.step_id) == (
        "replace_module", "exposure_outcome_distribution", "primary", STEP_ID,
    )
    assert set(dist_repair.inputs) == {"flag_a", OUTCOME, COHORT}
