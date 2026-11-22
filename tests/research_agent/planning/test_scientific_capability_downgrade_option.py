"""SCIENTIFIC_CAPABILITY_NOT_REPORTABLE keeps blocking and supports a typed analysis-only downgrade.

Synthetic studies, cohorts, and plans only.
"""

from __future__ import annotations

import json
from pathlib import Path

from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementMode,
    EvidenceStore,
)
from easyicu.research_agent.contracts.endpoint import EndpointSpec
from easyicu.research_agent.contracts.model_terms import ModelTermSpec
from easyicu.research_agent.orchestration.scientific_plan_review_gate import (
    SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID,
    prepare_scientific_plan_review_gate,
)
from easyicu.research_agent.planning.cohort_contract import CohortDefinition
from easyicu.research_agent.planning.design_selection import (
    ResearchDesignCandidate,
    ResearchDesignSelection,
)
from easyicu.research_agent.planning.scientific_review import (
    build_plan_scientific_review,
)
from easyicu.research_agent.reporting.manuscript_method_facts import (
    place_manuscript_method_facts,
)
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.plan_review_limitations import (
    PLAN_REVIEW_LIMITATION_SENTENCES,
    audit_bound_plan_review_limitations,
    writer_plan_review_limitations,
)
from easyicu.research_agent.reporting.readiness import (
    render_report,
    write_readiness_artifacts,
)
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ConceptDescriptor,
    MissingnessProfile,
    PlannedModelRequirement,
    ResearchContext,
    UserPreferences,
    VariableRole,
)

EXPECTED_DOWNGRADE_SENTENCE = (
    "This run was downgraded to analysis results only because the selected "
    "capability has no reportable claim ceiling"
)


def _synthetic_context(*, confirmations: dict[str, bool] | None = None) -> ResearchContext:
    constraints = {
        "cohort": {"exclude_readmissions": True},
        "confirmations": dict(
            confirmations
            or {"extraction_completed": True, "plan_robustness_analysis_only": True}
        ),
    }
    return ResearchContext(
        research_question=(
            "Estimate an interaction model between synth_marker and synth_cov_a "
            "for synth_event."
        ),
        cohort=CohortDescriptor(
            cohort_name="synthetic_u27_cohort",
            database="miiv",
            n_stays=120,
            n_patients=120,
            id_columns=["stay_id", "patient_id"],
            outcome_columns=["synth_event"],
        ),
        variables=[
            ConceptDescriptor(
                name="synth_marker",
                role=VariableRole.INTERVENTION,
                dtype="int64",
                is_ordinal=True,
                ordinal_levels=[0, 1, 2],
                observed_domain={"n_unique": 3, "is_binary": False, "levels": [0, 1, 2]},
                missingness=MissingnessProfile(n_total=120, n_missing=0, fraction_missing=0.0),
            ),
            ConceptDescriptor(
                name="synth_event",
                role=VariableRole.OUTCOME,
                dtype="int64",
                description="Synthetic binary in-hospital event.",
                analysis_window="whole_hospital_stay",
                observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
                missingness=MissingnessProfile(n_total=120, n_missing=0, fraction_missing=0.0),
            ),
            ConceptDescriptor(
                name="synth_cov_a",
                role=VariableRole.DEMOGRAPHIC,
                dtype="float64",
                observed_domain={"n_unique": 30, "min": 20.0, "max": 80.0},
                missingness=MissingnessProfile(n_total=120, n_missing=0, fraction_missing=0.0),
            ),
        ],
        primary_exposure="synth_marker",
        target_outcome="synth_event",
        endpoint=EndpointSpec(
            name="synth_event",
            kind="binary",
            absence_semantics="no_absent_rows",
            levels=[0, 1],
        ),
        user_preferences=UserPreferences(
            inferred_analysis_family="ordinal_dose_response",
            covariate_selection="exact",
            covariates=["synth_cov_a"],
            covariate_rationales={
                "synth_cov_a": "Baseline severity confounder recorded at ICU admission.",
            },
            covariate_temporal_roles={"synth_cov_a": "baseline_static"},
            data_constraints=json.dumps(constraints),
        ),
    )


def _freeform_plan(*, execution_tier: str = "article") -> AnalysisPlan:
    return AnalysisPlan(
        research_question=(
            "Estimate an interaction model between synth_marker and synth_cov_a "
            "for synth_event."
        ),
        analysis_type="ordinal_dose_response",
        cohort=CohortDefinition(name="primary", selection_mode="all_input_rows"),
        design_selection=ResearchDesignSelection(
            execution_tier=execution_tier,
            claim_ceiling="analysis_only",
            candidates=[
                ResearchDesignCandidate(
                    design_id="synthetic_ordinal_trend",
                    analysis_type="ordinal_dose_response",
                    estimand="Ordered trend of synth_marker for synth_event.",
                    time_zero="ICU admission",
                    observation_window="ICU stay",
                    primary_method="Adjusted ordered-exposure logistic regression",
                    required_variables=["synth_marker", "synth_event", "synth_cov_a"],
                    assumptions=["Baseline covariates precede exposure."],
                    novelty_positioning="Synthetic capability test.",
                    figure_role="Ordered trend plot.",
                    supports="Exploratory ordered trend estimate.",
                    cannot_prove="Causal effect.",
                    reviewable_plan=[
                        "One row per synthetic ICU stay.",
                        "Baseline ordinal synth_marker exposure.",
                        "In-stay binary synth_event outcome.",
                        "Ordered-exposure logistic model adjusted for synth_cov_a.",
                        "Complete-case disclosure.",
                        "Analysis-only scope.",
                    ],
                    disposition="selected",
                    decision_reason="Matches synthetic ordered exposure request.",
                ),
                ResearchDesignCandidate(
                    design_id="rejected_crude",
                    analysis_type="ordinal_dose_response",
                    estimand="Unadjusted comparison.",
                    time_zero="ICU admission",
                    observation_window="ICU stay",
                    primary_method="Unadjusted comparison",
                    required_variables=["synth_marker", "synth_event"],
                    assumptions=["No confounding."],
                    novelty_positioning="Comparator.",
                    figure_role="Crude contrast.",
                    supports="Crude summary.",
                    cannot_prove="Adjusted association.",
                    disposition="rejected",
                    decision_reason="Omits adjustment.",
                ),
            ],
        ),
        steps=[
            AnalysisStep(
                step_id="05_primary",
                planned_analysis_role="primary",
                intent="Fit the synthetic ordered-exposure model.",
                inputs=["synth_marker", "synth_event", "synth_cov_a"],
                expected_outputs=["table:adjusted_association_estimates"],
                method="adjusted_association_models",
                model_requirements=[
                    PlannedModelRequirement(
                        requirement_id="primary_ordinal",
                        outcome="synth_event",
                        outcome_type="binary",
                        method_family="statsmodels_logit_mle",
                        exposure_source="synth_marker",
                        exposure_levels=["0", "1", "2"],
                        exposure_reference_level="0",
                        primary_contrast_level="2",
                        analysis_role="primary",
                        analysis_set="source_aware",
                        covariates=["synth_cov_a"],
                        model_terms=[
                            ModelTermSpec(
                                name="synth_marker",
                                role="exposure",
                                coding="categorical",
                                levels=["0", "1", "2"],
                                reference_level="0",
                                transform="treatment_contrast",
                            ),
                            ModelTermSpec(
                                name="synth_cov_a",
                                role="covariate",
                                coding="continuous",
                                transform="identity",
                            ),
                        ],
                    )
                ],
            )
        ],
    )


def test_without_downgrade_decision_capability_blocker_refuses_approval() -> None:
    context = _synthetic_context()
    plan = _freeform_plan(execution_tier="article")

    review = build_plan_scientific_review(
        context=context,
        plan=plan,
        require_reportable_capability=True,
    )

    assert review.approval_allowed is False
    assert review.status == "changes_required"
    finding = next(
        f for f in review.findings if f.code == "SCIENTIFIC_CAPABILITY_NOT_REPORTABLE"
    )
    assert finding.severity == "blocker"
    assert finding.requires_user_authorization is True
    assert finding.authorization_question


def test_with_downgrade_decision_review_passes_as_analysis_only_and_records_limitation(
    tmp_path: Path,
) -> None:
    context = _synthetic_context(
        confirmations={
            "extraction_completed": True,
            "plan_robustness_analysis_only": True,
            "plan_capability_analysis_only": True,
        }
    )
    plan = _freeform_plan(execution_tier="first_result")
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)

    gate = prepare_scientific_plan_review_gate(
        context=context,
        plan=plan,
        literature=None,
        figure_strategy=None,
        run_dir=tmp_path,
        evidence=store,
        require_reportable_capability=True,
        model_retention=None,
    )
    review = gate.review
    codes = {f.code for f in review.findings}

    assert "SCIENTIFIC_CAPABILITY_NOT_REPORTABLE" not in codes
    assert "SCIENTIFIC_CAPABILITY_DOWNGRADED_TO_ANALYSIS_ONLY" in codes
    assert review.approval_allowed is True
    assert review.status == "analysis_only"
    assert review.top_journal_candidate is False
    assert review.facts["reportable_capability_required"] is False
    assert review.facts["capability_downgraded_to_analysis_only"] is True

    downgraded_finding = next(
        f
        for f in review.findings
        if f.code == "SCIENTIFIC_CAPABILITY_DOWNGRADED_TO_ANALYSIS_ONLY"
    )
    assert downgraded_finding.severity == "major"
    assert downgraded_finding.remediation_route == "study_authority_change"
    assert downgraded_finding.requires_user_authorization is False

    assert (
        PLAN_REVIEW_LIMITATION_SENTENCES[
            "SCIENTIFIC_CAPABILITY_DOWNGRADED_TO_ANALYSIS_ONLY"
        ]
        == EXPECTED_DOWNGRADE_SENTENCE
    )
    limitations, failure = writer_plan_review_limitations(store)
    assert failure is None
    assert any(
        item.code == "SCIENTIFIC_CAPABILITY_DOWNGRADED_TO_ANALYSIS_ONLY"
        and item.text == EXPECTED_DOWNGRADE_SENTENCE
        for item in limitations
    )

    placed, _ = place_manuscript_method_facts(
        "## Limitations\n\nSynthetic observational study.\n\n## Conclusion\n",
        limitations,
    )
    safe, removed = store.enforce_evidence_bound_scaffold(placed, per_step_records=[])
    assert not removed
    bound = store.bind_manuscript(safe, per_step_records=[])
    _, _, untraced = bind_numeric_values(bound, evidence=store, per_step_records=[])
    assert not untraced
    assert (
        audit_bound_plan_review_limitations(bound, evidence=store, per_step_records=[])
        is None
    )


def test_downgraded_run_readiness_axes_never_mark_manuscript_or_publication_ready(
    tmp_path: Path,
) -> None:
    context = _synthetic_context(
        confirmations={
            "extraction_completed": True,
            "plan_robustness_analysis_only": True,
            "plan_capability_analysis_only": True,
        }
    )
    plan = _freeform_plan(execution_tier="first_result")
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    prepare_scientific_plan_review_gate(
        context=context,
        plan=plan,
        literature=None,
        figure_strategy=None,
        run_dir=tmp_path,
        evidence=store,
        require_reportable_capability=True,
        model_retention=None,
    )
    table_path = tmp_path / "adjusted_association_estimates.csv"
    table_path.write_text("term,estimate\nsynth_marker,1.2\n", encoding="utf-8")
    rec = store.register_file(
        kind="table",
        source_path=table_path,
        description="Synthetic ordered trend estimates.",
        evidence_id="table_adjusted_association_estimates",
        produced_by_step="05_primary",
        producer="05_primary",
    )
    per_step_records = [
        {
            "step_id": "05_primary",
            "status": "ok",
            "returncode": 0,
            "outputs": ["table:adjusted_association_estimates"],
            "evidence_ids": [rec.evidence_id],
        }
    ]
    manuscript_path = tmp_path / "manuscript_scaffold_bound.md"
    manuscript_path.write_text(
        "# Manuscript\n\n## Abstract\n\nComplete text.\n", encoding="utf-8"
    )

    gates, _artifacts = write_readiness_artifacts(
        context=context,
        plan=plan,
        findings=[],
        per_step_records=per_step_records,
        evidence=store,
        run_dir=tmp_path,
        manuscript_path=manuscript_path,
        stop_after_analysis=False,
        execution_paper_eligible=True,
        plan_authority_verified=True,
        plan_authority_sha256="a" * 64,
    )

    assert gates["execution_complete"] is True
    assert gates["analysis_validated"] is True
    assert gates["analysis_outcome"]["status"] == "completed"
    assert gates["manuscript_outcome"]["status"] == "not_requested"
    assert gates["manuscript_requested"] is False
    assert gates["manuscript_ready"] is False
    assert gates["publication_ready"] is False
    assert gates["paper_authorized"] is False
    assert gates["execution_paper_eligible"] is False
    assert gates["completion_status"] == "analysis_only"
    assert gates["execution_tier"] == "first_result"
    assert gates["capability_downgraded_to_analysis_only"] is True

    report_md = render_report(
        context=context,
        plan=plan,
        findings=[],
        per_step_records=per_step_records,
        evidence=store,
        paused_after_analysis=True,
        readiness=gates,
    )
    assert EXPECTED_DOWNGRADE_SENTENCE in report_md
