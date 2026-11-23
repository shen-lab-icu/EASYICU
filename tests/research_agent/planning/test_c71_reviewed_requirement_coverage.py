"""A recorded choice and a signed owner must be judged on the current plan."""

from easyicu.research_agent.planning.question_requirements import (
    ExposureArrangementDecision,
    QuestionRequirement,
    judge_question_requirements,
)
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, PlannedModelRequirement
from easyicu.research_agent.trajectory.plan_contract import OBSERVED_DATA_MIXED_MODE_LCA_METHOD


def _judge(requirement, plan, **kwargs):
    return judge_question_requirements(
        [requirement], plan=plan, family_template=True,
        relatives=lambda name: frozenset({
            name, *{"marker_a": ("reading_a",), "marker_b": ("reading_b",)}.get(name, ()),
        }),
        check_gap=lambda _: ("unverified", ""),
        adopt_default_limitation=True,
        **kwargs,
    )[0]


def test_signed_trajectory_candidate_covers_phenotyping_after_default_handling():
    requirement = QuestionRequirement(
        id="r1", kind="phenotyping", quote="Cluster longitudinal marker_a readings.",
        concepts=["marker_a"], coverage="plan",
    )
    candidate = AnalysisStep(
        step_id="candidate_fit", planned_analysis_role="primary",
        method=OBSERVED_DATA_MIXED_MODE_LCA_METHOD, intent="Fit trajectory phenotypes.",
        inputs=["artifact:trajectory_representation", "manifest:trajectory_representation_schema"],
        expected_outputs=["artifact:candidate_cluster_fits", "table:cluster_selection"],
    )
    plan = AnalysisPlan(
        research_question=requirement.quote, analysis_type="trajectory_clustering", steps=[candidate],
    )
    authority = {candidate.method: ["reading_a"]}
    verdict = _judge(requirement, plan, sealed_owner_concepts=authority)
    assert verdict.disposition == "covered"
    assert verdict.owner_step_ids == ("candidate_fit",)
    assert _judge(requirement, plan).disposition == "adopted_default_with_limitation"
    duplicate = candidate.model_copy(update={"step_id": "other_candidate"})
    ambiguous = plan.model_copy(update={"steps": [candidate, duplicate]})
    assert _judge(requirement, ambiguous, sealed_owner_concepts=authority).disposition == "adopted_default_with_limitation"


def _model(exposure, role):
    return AnalysisStep(
        step_id=f"fit_{exposure}", planned_analysis_role=role,
        method="adjusted_association_models",
        intent=f"Fit the association with {exposure}.",
        inputs=[exposure, "endpoint_y"], expected_outputs=["table:adjusted_association_estimates"],
        model_requirements=[PlannedModelRequirement(
            requirement_id=f"fit_{exposure}", outcome="endpoint_y", outcome_type="binary",
            method_family="statsmodels_glm_binomial", exposure_source=exposure,
            analysis_role=role, analysis_set="source_aware", required_for_step_success=True,
        )],
    )


def test_both_exposure_choice_follows_bound_columns_and_requires_separate_owners():
    requirement = QuestionRequirement(
        id="r1", kind="analysis", quote="Analyse marker_a and marker_b with endpoint_y.",
        concepts=["marker_a", "marker_b", "endpoint_y"],
        analysis_exposures=["marker_a", "marker_b"], coverage="needs_choice",
    )
    decision = ExposureArrangementDecision(
        option="analyse_both", primary="reading_a", additional=("reading_b",),
        source_run_id="source_candidate",
    )
    plan = AnalysisPlan(
        research_question=requirement.quote, analysis_type="association_study",
        steps=[_model("reading_a", "primary"), _model("reading_b", "secondary")],
    )
    args = {"sealed": ("reading_a", "endpoint_y"), "decisions": (decision,)}
    verdict = _judge(requirement, plan, **args)
    assert verdict.disposition == "covered"
    assert set(verdict.owner_step_ids) == {"fit_reading_a", "fit_reading_b"}

    incomplete = _judge(requirement, plan.model_copy(update={"steps": plan.steps[:1]}), **args)
    assert incomplete.disposition == "not_covered"
    assert incomplete.exposure_choice is None
    assert "marker_b" in incomplete.fact
