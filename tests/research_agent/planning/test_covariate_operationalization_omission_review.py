"""A clicked adjustment omission reaches the sealed review and Limitations."""

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.orchestration.scientific_plan_review_gate import (
    ScientificPlanReviewArtifactError,
    prepare_scientific_plan_review_gate,
)
from easyicu.research_agent.planning.adjustment_authority import (
    AdjustmentAuthorityError,
    validate_plan_against_adjustment_authority,
)
from easyicu.research_agent.reporting.manuscript_method_facts import place_manuscript_method_facts
from easyicu.research_agent.reporting.plan_review_limitations import (
    audit_bound_plan_review_limitations,
    writer_plan_review_limitations,
)
from easyicu.research_agent.schema import AnalysisPlan, ResearchContext
from easyicu.webserver.agent_pipeline_runs import _research_user_preferences

CODE = "COVARIATES_OMITTED_FOR_UNAVAILABLE_OPERATIONALIZATION"


def test_replanned_roster_and_writer_limitation_are_sealed_together(tmp_path):
    omissions = {"syn_omitted": "absent"}
    study = {
        "question": "Compare syn_outcome by syn_exposure, adjusting for syn_omitted.",
        "covariates": ["syn_retained"],
        "covariate_selection": "exact",
        "covariate_authority": "researcher_stated",
        "covariate_operationalization_omissions": omissions,
        "stated_adjustments": [{
            "variable": "syn_omitted",
            "words": "adjusting for syn_omitted",
            "concept": None,
            "source_status": "unresolved",
        }],
    }
    context = ResearchContext(
        research_question=study["question"],
        cohort={"cohort_name": "synthetic", "database": "synthetic", "n_stays": 0,
                "id_columns": ["syn_unit"], "outcome_columns": ["syn_outcome"]},
        variables=[
            {"name": name, "role": role, "dtype": "float64"}
            for name, role in (
                ("syn_unit", "id"), ("syn_exposure", "intervention"),
                ("syn_outcome", "outcome"), ("syn_retained", "demographic"),
            )
        ],
        primary_exposure="syn_exposure",
        target_outcome="syn_outcome",
        user_preferences=_research_user_preferences(study),
    )

    def plan_for(covariates):
        return AnalysisPlan.model_validate({
            "research_question": study["question"], "analysis_type": "association_study",
            "steps": [{
                "step_id": "primary_fit", "intent": "Compare the synthetic measures.",
                "method": "adjusted_association_models",
                "expected_outputs": ["table:adjusted_association_estimates"],
                "planned_analysis_role": "primary",
                "model_requirements": [{
                    "requirement_id": "primary_model", "outcome": "syn_outcome",
                    "outcome_type": "continuous", "exposure_source": "syn_exposure",
                    "method_family": "statsmodels_ols", "analysis_role": "primary",
                    "covariates": covariates, "analysis_set": "source_aware",
                }],
            }],
        })

    plan = plan_for(["syn_retained"])
    validate_plan_against_adjustment_authority(plan=plan, context=context)
    assert context.user_preferences.covariate_authority == "user"
    with pytest.raises(AdjustmentAuthorityError):
        validate_plan_against_adjustment_authority(
            plan=plan_for(["syn_retained", "syn_omitted"]), context=context,
        )

    evidence = EvidenceStore(tmp_path)

    def review(research_context, *, reuse=False):
        return prepare_scientific_plan_review_gate(
            context=research_context, plan=plan, literature=None, figure_strategy=None,
            run_dir=tmp_path, evidence=evidence, model_retention=None, reuse_existing_review=reuse,
        ).review

    approved_review = review(context)
    finding, = [finding for finding in approved_review.findings if finding.code == CODE]
    assert finding.severity == "major"
    assert not finding.requires_user_authorization
    assert approved_review.facts["covariate_operationalization_omissions"] == omissions
    assert approved_review.facts["stated_adjustment_coverage"]["records"] == []
    limitations, failure = writer_plan_review_limitations(evidence)
    assert failure is None
    omission, = [limitation for limitation in limitations if limitation.code == CODE]
    assert "residual confounding" in omission.text
    placed, _ = place_manuscript_method_facts("## Limitations\n\n## Conclusion\n", limitations)
    safe, removed = evidence.enforce_evidence_bound_scaffold(placed, per_step_records=[])
    assert not removed
    bound = evidence.bind_manuscript(safe, per_step_records=[])
    assert omission.text in bound
    assert audit_bound_plan_review_limitations(bound, evidence=evidence, per_step_records=[]) is None

    edited = context.model_copy(update={"user_preferences": context.user_preferences.model_copy(
        update={"data_constraints": None},
    )})
    with pytest.raises(ScientificPlanReviewArtifactError) as stale:
        review(edited, reuse=True)
    assert stale.value.code == "scientific_plan_review_binding_drift"
