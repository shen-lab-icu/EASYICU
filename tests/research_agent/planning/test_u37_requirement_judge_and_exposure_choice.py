"""Synthetic regression tests for U37: requirement judge false negatives,
exposure-choice over-triggers, typed host step owners, and structural capability gaps.

All fixtures use synthetic variable names and study structures.
"""

from __future__ import annotations

import json

import pytest

from easyicu.research_agent.contracts.endpoint import EndpointSpec
from easyicu.research_agent.contracts.model_terms import ModelTermSpec
from easyicu.research_agent.planning.cohort_contract import CohortDefinition
from easyicu.research_agent.planning.design_selection import (
    ResearchDesignCandidate,
    ResearchDesignSelection,
)
from easyicu.research_agent.planning.progressive_contract import ProgressiveCapabilityGap
from easyicu.research_agent.planning.question_requirements import (
    QuestionRequirement,
    analysis_plan_sha256,
    judge_question_requirements,
    judge_recorded_requirements,
    question_requirement_host_facts,
    question_requirements_record,
)
from easyicu.research_agent.planning.robustness_contract import RobustnessSpec
from easyicu.research_agent.schema import (
    AdjustmentProposal,
    AnalysisPlan,
    AnalysisStep,
    CohortDefinitionSpec,
    CohortDescriptor,
    ConceptDescriptor,
    MeasurementAuditProduct,
    MeasurementAuditSpec,
    MissingnessProfile,
    PlannedModelRequirement,
    ResearchContext,
    RobustnessReplayProduct,
    RobustnessReplaySpec,
    RuntimeOutcomeContract,
    UserPreferences,
    VariableRole,
)


def _relatives(column: str) -> frozenset[str]:
    return frozenset({column})


def _unverified_gap(_gap: ProgressiveCapabilityGap) -> tuple[str, str]:
    return ("unverified", "not a verified gap")


def _unverifiable_gap(_gap: ProgressiveCapabilityGap) -> tuple[str, str]:
    return ("unverifiable", "host could not verify this gap from study metadata alone")


def _design_selection(analysis_type: str, reviewable_plan: list[str] | None = None) -> ResearchDesignSelection:
    return ResearchDesignSelection(
        execution_tier="article",
        claim_ceiling="analysis_only",
        candidates=[
            ResearchDesignCandidate(
                design_id="synth_selected",
                analysis_type=analysis_type,
                estimand="Synthetic primary estimand.",
                time_zero="ICU admission",
                observation_window="First 24h",
                primary_method="Synthetic primary method",
                required_variables=["sig_alpha", "outcome_y"],
                assumptions=["Baseline covariates precede exposure."],
                novelty_positioning="Synthetic test.",
                figure_role="Primary figure.",
                supports="Synthetic association.",
                cannot_prove="Causal effect.",
                reviewable_plan=reviewable_plan or [
                    "One row per ICU stay.",
                    "Primary signal sig_alpha.",
                    "Binary outcome_y.",
                ],
                disposition="selected",
                decision_reason="Matches synthetic question.",
            ),
            ResearchDesignCandidate(
                design_id="synth_rejected",
                analysis_type=analysis_type,
                estimand="Unadjusted comparison.",
                time_zero="ICU admission",
                observation_window="First 24h",
                primary_method="Crude comparison",
                required_variables=["sig_alpha", "outcome_y"],
                assumptions=["None."],
                novelty_positioning="Comparator.",
                figure_role="Comparator figure.",
                supports="Unadjusted summary.",
                cannot_prove="Adjusted estimate.",
                disposition="rejected",
                decision_reason="Omits covariates.",
            ),
        ],
    )


def _association_context() -> ResearchContext:
    variables = [
        ConceptDescriptor(
            name="sig_alpha",
            role=VariableRole.LAB,
            dtype="float64",
            unit="mg/dL",
            analysis_window="icu_admission[0,24]h",
            description="Synthetic continuous biomarker alpha.",
            observed_domain={"n_unique": 50, "min": 0.1, "max": 20.0},
            missingness=MissingnessProfile(n_total=100, n_missing=5, fraction_missing=0.05),
        ),
        ConceptDescriptor(
            name="sig_beta",
            role=VariableRole.ORDINAL_SCORE,
            dtype="float64",
            analysis_window="icu_admission[0,24]h",
            description="Synthetic secondary score beta.",
            observed_domain={"n_unique": 5, "min": 0.0, "max": 4.0},
            missingness=MissingnessProfile(n_total=100, n_missing=10, fraction_missing=0.10),
        ),
        ConceptDescriptor(
            name="outcome_y",
            role=VariableRole.OUTCOME,
            dtype="int64",
            analysis_window="whole_hospital_stay",
            description="Synthetic binary hospital outcome.",
            observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
            missingness=MissingnessProfile(n_total=100, n_missing=0, fraction_missing=0.0),
        ),
        ConceptDescriptor(
            name="cov_age",
            role=VariableRole.DEMOGRAPHIC,
            dtype="float64",
            unit="years",
            description="Synthetic age covariate.",
            observed_domain={"n_unique": 40, "min": 18.0, "max": 90.0},
            missingness=MissingnessProfile(n_total=100, n_missing=0, fraction_missing=0.0),
        ),
    ]
    return ResearchContext(
        research_question=(
            "Specify sig_alpha window, units, covariates, and repeated ICU stays handling."
        ),
        cohort=CohortDescriptor(
            cohort_name="synth_cohort",
            database="miiv",
            n_stays=100,
            n_patients=90,
            id_columns=["stay_id", "patient_id"],
            outcome_columns=["outcome_y"],
        ),
        variables=variables,
        primary_exposure="sig_alpha",
        target_outcome="outcome_y",
        endpoint=EndpointSpec(
            name="outcome_y",
            kind="binary",
            absence_semantics="no_absent_rows",
            levels=[0, 1],
        ),
        user_preferences=UserPreferences(
            inferred_analysis_family="association_study",
            data_constraints=json.dumps(
                {
                    "analysis_design": {
                        "analysis_unit": "icu_stay",
                        "cluster_unit": "patient",
                        "variance_estimator": "cluster_robust",
                    },
                    "verified_patient_grouping": {
                        "authority_ref": "verified:stay_to_patient",
                        "mapping_sha256": "a" * 64,
                    },
                }
            ),
        ),
    )


def _association_plan(*, with_audit: bool = True, with_sensitivity: bool = True) -> AnalysisPlan:
    steps = [
        AnalysisStep(
            step_id="cohort_accounting",
            planned_analysis_role="auxiliary",
            method="cohort_definition_and_attrition",
            intent="Define cohort and record exclusion counts.",
            inputs=["stay_id", "sig_alpha", "outcome_y", "cov_age"],
            expected_outputs=["artifact:analysis_cohort", "table:cohort_flow"],
            cohort_definition_spec=CohortDefinitionSpec(identity_column="stay_id"),
        ),
    ]
    if with_audit:
        steps.append(
            AnalysisStep(
                step_id="measurement_audit",
                planned_analysis_role="auxiliary",
                method="measurement_missingness_audit",
                intent="Audit variable missingness and measurement structure.",
                inputs=["sig_alpha", "outcome_y", "cov_age"],
                expected_outputs=["table:missingness_audit", "table:measurement_structure"],
                measurement_audit_spec=MeasurementAuditSpec(
                    products=[
                        MeasurementAuditProduct(
                            product_id="missingness_audit",
                            audit="measurement_missingness",
                        ),
                        MeasurementAuditProduct(
                            product_id="measurement_structure",
                            audit="measurement_source",
                        ),
                    ]
                ),
            )
        )
    steps.append(
        AnalysisStep(
            step_id="primary_association",
            planned_analysis_role="primary",
            method="adjusted_association_models",
            scientific_action_id="association.adjusted_regression",
            intent="Estimate adjusted association between sig_alpha and outcome_y.",
            inputs=["sig_alpha", "outcome_y", "cov_age"],
            expected_outputs=["table:adjusted_association_estimates"],
            model_requirements=[
                PlannedModelRequirement(
                    requirement_id="primary",
                    outcome="outcome_y",
                    outcome_type="binary",
                    method_family="statsmodels_glm_binomial",
                    exposure_source="sig_alpha",
                    analysis_role="primary",
                    analysis_set="source_aware",
                    covariates=["cov_age"],
                    model_terms=[
                        ModelTermSpec(
                            name="sig_alpha",
                            role="exposure",
                            coding="continuous",
                            transform="identity",
                        ),
                        ModelTermSpec(
                            name="cov_age",
                            role="covariate",
                            coding="continuous",
                            transform="identity",
                        ),
                    ],
                    required_for_step_success=True,
                )
            ],
        )
    )
    robustness_specs = []
    if with_sensitivity:
        robustness_specs.append(
            RobustnessSpec(
                spec_id="complete_case_sensitivity",
                axis="missing",
                description="Complete-case missingness sensitivity refit.",
                missing_override={
                    "strategy": "complete_case",
                    "variables": ["sig_alpha", "outcome_y", "cov_age", "stay_id"],
                },
            )
        )
        steps.append(
            AnalysisStep(
                step_id="robustness_replay",
                planned_analysis_role="sensitivity",
                method="robustness_replay",
                scientific_action_id="robustness.complete_case",
                intent="Execute complete-case missing-data sensitivity variant.",
                inputs=["artifact:analysis_cohort", "table:adjusted_association_estimates"],
                expected_outputs=["table:robustness_summary", "statistic:complete_case_n"],
                robustness_replay_spec=RobustnessReplaySpec(
                    products=[
                        RobustnessReplayProduct(
                            product_id="robustness_summary",
                            output="robustness_summary",
                        )
                    ]
                ),
            )
        )
    return AnalysisPlan(
        research_question=(
            "Specify sig_alpha window, units, covariates, and repeated ICU stays handling."
        ),
        analysis_type="association_study",
        cohort=CohortDefinition(name="primary", selection_mode="all_input_rows"),
        endpoint=EndpointSpec(
            name="outcome_y",
            kind="binary",
            absence_semantics="no_absent_rows",
            levels=[0, 1],
        ),
        adjustment_proposal=AdjustmentProposal(
            covariates=["cov_age"],
            source_step_id="primary_association",
            source_requirement_id="primary",
        ),
        design_selection=_design_selection("association_study"),
        robustness_specs=robustness_specs,
        steps=steps,
    )


def _prediction_plan(*, valid_owner: bool = True) -> AnalysisPlan:
    return AnalysisPlan(
        research_question="Build an outcome_y prediction model from first-24h vital_a and lab_b.",
        analysis_type="prediction_model",
        cohort=CohortDefinition(name="primary", selection_mode="all_input_rows"),
        endpoint=EndpointSpec(
            name="outcome_y",
            kind="binary",
            absence_semantics="no_absent_rows",
            levels=[0, 1],
        ),
        design_selection=_design_selection("prediction_model"),
        steps=[
            AnalysisStep(
                step_id="cohort_accounting",
                planned_analysis_role="auxiliary",
                method="cohort_definition_and_attrition",
                intent="Define prediction cohort.",
                inputs=["stay_id", "vital_a", "lab_b", "outcome_y"],
                expected_outputs=["artifact:analysis_cohort", "table:cohort_flow"],
                cohort_definition_spec=CohortDefinitionSpec(identity_column="stay_id"),
            ),
            AnalysisStep(
                step_id="primary_performance",
                planned_analysis_role="primary",
                method="static_prediction_model",
                scientific_action_id=(
                    "prediction.discrimination_calibration" if valid_owner else "descriptive.summary"
                ),
                intent="Train and evaluate static binary prediction model.",
                inputs=["vital_a", "lab_b", "outcome_y", "artifact:analysis_cohort"],
                expected_outputs=(
                    ["table:prediction_scores", "table:model_performance"]
                    if valid_owner
                    else ["table:summary_only"]
                ),
            ),
        ],
    )


def _phenotyping_plan(*, valid_owner: bool = True) -> AnalysisPlan:
    return AnalysisPlan(
        research_question="Identify distinct clinical phenotypes from feat_a and feat_b.",
        analysis_type="phenotyping",
        cohort=CohortDefinition(name="primary", selection_mode="all_input_rows"),
        design_selection=_design_selection("phenotyping"),
        steps=[
            AnalysisStep(
                step_id="cohort_accounting",
                planned_analysis_role="auxiliary",
                method="cohort_definition_and_attrition",
                intent="Define phenotyping cohort.",
                inputs=["stay_id", "feat_a", "feat_b"],
                expected_outputs=["artifact:analysis_cohort", "table:cohort_flow"],
                cohort_definition_spec=CohortDefinitionSpec(identity_column="stay_id"),
            ),
            AnalysisStep(
                step_id="primary_cluster_solution",
                planned_analysis_role="primary",
                method="cross_sectional_phenotyping",
                scientific_action_id=(
                    "phenotyping.cluster_solution" if valid_owner else "descriptive.summary"
                ),
                intent="Identify cross-sectional clinical subtypes.",
                inputs=["feat_a", "feat_b", "artifact:analysis_cohort"],
                expected_outputs=(
                    ["table:phenotype_profiles", "table:phenotype_assignments"]
                    if valid_owner
                    else ["table:summary_only"]
                ),
            ),
        ],
    )


def _sealed_survival_plan(*, with_ph_outputs: bool = True) -> AnalysisPlan:
    outputs = [
        "table:landmark_km_curve",
        "table:landmark_cox_summary",
    ]
    if with_ph_outputs:
        outputs.extend(
            [
                "table:landmark_ph_diagnostics",
                "table:landmark_rmst_summary",
                "table:landmark_time_varying_cox_summary",
            ]
        )
    return AnalysisPlan(
        research_question=(
            "Assess sig_alpha and outcome_y; when PH does not hold, avoid a single constant HR."
        ),
        analysis_type="survival_analysis",
        cohort=CohortDefinition(name="primary", selection_mode="all_input_rows"),
        endpoint=EndpointSpec(
            name="outcome_y",
            kind="time_to_event",
            absence_semantics="no_absent_rows",
            time_origin="icu_admission",
            censoring_rule="discharge_or_horizon",
            levels=[0, 1],
            time_column="followup_hours",
            event_column="outcome_y",
        ),
        design_selection=_design_selection(
            "survival_analysis",
            reviewable_plan=[
                "Landmark survival suite.",
                "If PH is rejected, avoid a single constant hazard ratio and report RMST.",
            ],
        ),
        steps=[
            AnalysisStep(
                step_id="primary_survival_suite",
                planned_analysis_role="primary",
                method="signed_landmark_survival_suite",
                scientific_action_id="survival.landmark_suite",
                intent="Execute sealed landmark survival analysis.",
                inputs=["sig_alpha", "outcome_y"],
                expected_outputs=outputs,
                icu_rule_refs=["scientific_runtime_contract:" + "1" * 64],
                runtime_outcome_contract=RuntimeOutcomeContract(
                    owner_ref="scientific_runtime_contract:" + "1" * 64,
                    outcomes=["outcome_y"],
                ),
            ),
        ],
    )


def _outcomeless_trajectory_plan() -> AnalysisPlan:
    return AnalysisPlan(
        research_question=(
            "Identify longitudinal trajectory classes from sig_alpha or sig_beta "
            "and describe the association between trajectory classes and outcomes. "
            "Align all trajectories to fixed time anchor and pre-specified windows. "
            "Trajectory classes are not causal groups."
        ),
        analysis_type="trajectory_clustering",
        cohort=CohortDefinition(name="primary", selection_mode="all_input_rows"),
        endpoint=None,
        design_selection=_design_selection("trajectory_clustering"),
        steps=[
            AnalysisStep(
                step_id="01_candidates",
                planned_analysis_role="primary",
                method="signed_fixed_window_trajectory_candidates",
                scientific_action_id="trajectory.candidate_selection",
                intent="Fit fixed-window longitudinal trajectory classes.",
                inputs=["sig_alpha"],
                expected_outputs=["table:trajectory_candidates"],
                icu_rule_refs=["scientific_runtime_contract:" + "2" * 64],
                runtime_outcome_contract=RuntimeOutcomeContract(
                    owner_ref="scientific_runtime_contract:" + "2" * 64,
                    outcomes=["trajectory_class"],
                ),
            ),
        ],
    )


# ---------------------------------------------------------------------------
# (a) Judge false negatives
# ---------------------------------------------------------------------------


def test_host_facts_survive_post_compile_plan_shaping_but_reject_foreign_digest() -> None:
    """Host facts bound to compiled_plan_sha256 remain valid when review re-judges a shaped plan."""
    context = _association_context()
    compiled_plan = _association_plan()
    req = QuestionRequirement(
        id="r1",
        kind="analysis",
        quote="Specify sig_alpha window, units, covariates, and repeated ICU stays handling.",
        concepts=["sig_alpha"],
        coverage="plan",
    )
    host_facts = question_requirement_host_facts(
        context=context, plan=compiled_plan, requirements=[req]
    )
    assert host_facts, "compiled plan should record host facts for window/unit/covariates/repeated_stays"
    judged_compiled = judge_question_requirements(
        [req],
        plan=compiled_plan,
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
        host_facts=host_facts,
        sealed=("sig_alpha", "outcome_y"),
    )
    assert judged_compiled[0].disposition == "covered"

    from easyicu.research_agent.planning.question_requirements import question_requirement_coverage

    record = question_requirements_record(
        route="family_template",
        plan=compiled_plan,
        requirements=[req],
        named=[],
        judged=judged_compiled,
        unstated=[],
        coverage=question_requirement_coverage(judged_compiled, context=context, plan=compiled_plan),
        denoted={"sig_alpha": ["sig_alpha"]},
        sealed=("sig_alpha", "outcome_y"),
        host_facts=host_facts,
    )

    # Post-compile shaping appends a visualization companion step, changing analysis_plan_sha256.
    shaped_plan = compiled_plan.model_copy(
        update={
            "steps": [
                *compiled_plan.steps,
                AnalysisStep(
                    step_id="99_companion_figure",
                    planned_analysis_role="auxiliary",
                    method="visualization",
                    intent="Render companion figure.",
                    inputs=["table:adjusted_association_estimates"],
                    expected_outputs=["figure:primary_effect"],
                ),
            ]
        }
    )
    assert analysis_plan_sha256(shaped_plan) != analysis_plan_sha256(compiled_plan)

    rejudged = judge_recorded_requirements(record, plan=shaped_plan)
    assert rejudged.judged[0].disposition == "covered"
    assert all(clause["disposition"] == "covered" for clause in rejudged.judged[0].clauses)

    # Foreign digest must STILL be rejected!
    tampered_facts = [{**fact, "plan_sha256": "0" * 64} for fact in host_facts]
    tampered_record = {**record, "host_facts": tampered_facts}
    tampered = judge_recorded_requirements(tampered_record, plan=shaped_plan)
    assert tampered.judged[0].disposition == "not_covered"


def test_atomic_single_clause_non_methods_analysis_is_not_hijacked_to_not_covered() -> None:
    """A single clause identical to an atomic non-methods quote is attested, not not_covered."""
    plan = _outcomeless_trajectory_plan()
    req = QuestionRequirement(
        id="r5",
        kind="analysis",
        quote="Trajectory classes are not causal groups.",
        clauses=["Trajectory classes are not causal groups."],
        concepts=[],
        coverage="plan",
    )
    judged = judge_question_requirements(
        [req],
        plan=plan,
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
    )[0]
    assert judged.disposition == "attested"
    assert judged.clauses == ()


def test_prediction_window_and_model_clauses_covered_by_typed_owner_while_unaddressed_clause_fails() -> None:
    """Window host_facts + typed prediction primary cover prediction clauses; external validation still fails."""
    plan = _prediction_plan(valid_owner=True)
    digest = analysis_plan_sha256(plan)
    host_facts = [
        {
            "facet": "window",
            "concepts": ["vital_a"],
            "source": "host_default",
            "source_ref": "research_context.json.variables[vital_a].analysis_window",
            "statement": "icu_admission[0,24]h",
            "plan_sha256": digest,
        },
        {
            "facet": "window",
            "concepts": ["lab_b"],
            "source": "host_default",
            "source_ref": "research_context.json.variables[lab_b].analysis_window",
            "statement": "icu_admission[0,24]h",
            "plan_sha256": digest,
        },
    ]
    req = QuestionRequirement(
        id="r1",
        kind="analysis",
        quote="Build an outcome_y prediction model from first-24h vital_a and lab_b.",
        clauses=["Build an outcome_y prediction model", "from first-24h vital_a and lab_b."],
        concepts=["vital_a", "lab_b", "outcome_y"],
        coverage="plan",
    )
    judged = judge_question_requirements(
        [req],
        plan=plan,
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
        host_facts=host_facts,
    )[0]
    assert judged.disposition == "covered"
    assert all(clause["disposition"] == "covered" for clause in judged.clauses)

    # Extra unaddressed clause MUST still fail closed!
    req_extra = QuestionRequirement(
        id="r2",
        kind="analysis",
        quote="Build an outcome_y prediction model and perform external validation.",
        clauses=["Build an outcome_y prediction model", "perform external validation."],
        concepts=["vital_a", "lab_b", "outcome_y"],
        coverage="plan",
    )
    judged_extra = judge_question_requirements(
        [req_extra],
        plan=plan,
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
        host_facts=host_facts,
    )[0]
    assert judged_extra.disposition == "not_covered"


def test_sealed_survival_ph_diagnostics_clauses_require_typed_sealed_outputs() -> None:
    """PH non-constant HR clauses pass only when sealed survival primary declares PH + RMST + time-varying outputs."""
    req = QuestionRequirement(
        id="r2",
        kind="analysis",
        quote="when PH does not hold, avoid a single constant HR.",
        clauses=["when PH does not hold", "avoid a single constant HR."],
        concepts=["sig_alpha", "outcome_y"],
        coverage="plan",
    )
    covered = judge_question_requirements(
        [req],
        plan=_sealed_survival_plan(with_ph_outputs=True),
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
    )[0]
    assert covered.disposition == "covered"

    missing_outputs = judge_question_requirements(
        [req],
        plan=_sealed_survival_plan(with_ph_outputs=False),
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
    )[0]
    assert missing_outputs.disposition == "not_covered"


# ---------------------------------------------------------------------------
# (b) question_named_exposure_choice_required over-trigger vs valid trigger
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "quote",
    [
        "Align all trajectories to fixed time anchor and pre-specified windows, handling follow-up and missingness.",
        "Specify feature representation, distance or model, cluster count selection, and resampling stability.",
        "所有轨迹须对齐固定时间锚点与预先设定窗口，显式处理不等长随访、早死、缺失和长度偏倚",
        "说明特征表示、距离或模型、聚类数选择及重抽样稳定性",
        "Evaluate sig_alpha association with outcome_y adjusted for baseline demographics.",
    ],
)
def test_exposure_choice_does_not_trigger_without_competing_exposures(quote: str) -> None:
    """Design/methods/single-exposure requirements must NEVER trigger exposure arrangement choice."""
    plan = _association_plan()
    req = QuestionRequirement(
        id="r3",
        kind="analysis",
        quote=quote,
        concepts=["sig_alpha", "sig_beta"],
        analysis_exposures=["sig_alpha", "sig_beta"],
        coverage="needs_choice",
    )
    judged = judge_question_requirements(
        [req],
        plan=plan,
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
        sealed=("sig_alpha", "outcome_y"),
    )[0]
    assert judged.reason_code != "question_named_exposure_choice_required"
    assert judged.exposure_choice is None


@pytest.mark.parametrize(
    ("quote", "exposures"),
    [
        ("Assess both sig_alpha and sig_beta with outcome_y.", ["sig_alpha", "sig_beta"]),
        ("Evaluate sig_alpha status or duration with outcome_y.", ["sig_alpha", "sig_alpha_duration"]),
        ("Study the two monitored signals with the first as primary.", ["sig_alpha", "sig_beta"]),
    ],
)
def test_exposure_choice_still_triggers_when_quote_names_competing_exposures(
    quote: str, exposures: list[str]
) -> None:
    """Requirements genuinely naming competing exposures still require arrangement when unowned."""
    plan = _association_plan()
    req = QuestionRequirement(
        id="r1",
        kind="analysis",
        quote=quote,
        concepts=exposures,
        analysis_exposures=exposures,
        coverage="needs_choice",
    )
    judged = judge_question_requirements(
        [req],
        plan=plan,
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
        sealed=(exposures[0], "outcome_y"),
    )[0]
    assert judged.disposition == "not_covered"
    assert judged.reason_code == "question_named_exposure_choice_required"
    assert judged.exposure_choice is not None
    assert judged.exposure_choice["primary_exposure"] == exposures[0]
    assert judged.exposure_choice["additional_exposures"] == exposures[1:]


# ---------------------------------------------------------------------------
# (c) Verifiable structural capability gap (no silent downgrade to bare not_covered)
# ---------------------------------------------------------------------------


def test_outcomeless_trajectory_outcome_association_gap_is_verified_capability_gap() -> None:
    """When a trajectory plan binds no endpoint and no outcome step, outcome-association gap is verified."""
    plan = _outcomeless_trajectory_plan()
    req = QuestionRequirement(
        id="r2",
        kind="analysis",
        quote="describe the association between trajectory classes and outcomes",
        concepts=["sig_alpha"],
        coverage="capability_gap",
        gap=ProgressiveCapabilityGap(
            requirement="estimand_unsupported",
            element="outcome",
            detail="The trajectory-clustering family template binds no endpoint or outcome-association step.",
        ),
    )
    judged = judge_question_requirements(
        [req],
        plan=plan,
        family_template=True,
        relatives=_relatives,
        check_gap=_unverifiable_gap,
    )[0]
    assert judged.disposition == "capability_gap"
    assert judged.verification == "verified"
    assert judged.verified_by_host is True


# ---------------------------------------------------------------------------
# (d) Typed host step owners (recognized by typed owner, NOT words)
# ---------------------------------------------------------------------------


def test_typed_measurement_audit_owner_recognizes_audit_and_rejects_missing_spec_or_concept() -> None:
    req = QuestionRequirement(
        id="r2",
        kind="measurement_audit",
        quote="Audit missingness across primary inputs.",
        concepts=["sig_alpha", "outcome_y"],
        coverage="plan",
    )
    covered = judge_question_requirements(
        [req],
        plan=_association_plan(with_audit=True),
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
    )[0]
    assert covered.disposition == "covered"
    assert covered.verified_by_host is True
    assert covered.owner_step_ids == ("measurement_audit",)

    # Without measurement_audit step -> not_covered
    no_step = judge_question_requirements(
        [req],
        plan=_association_plan(with_audit=False),
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
    )[0]
    assert no_step.disposition == "not_covered"

    # Unaudited concept sig_beta -> MUST NOT mark covered
    unaudited = QuestionRequirement(
        id="r2",
        kind="measurement_audit",
        quote="Audit missingness including unaudited sig_beta.",
        concepts=["sig_alpha", "sig_beta"],
        coverage="plan",
    )
    rejected = judge_question_requirements(
        [unaudited],
        plan=_association_plan(with_audit=True),
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
    )[0]
    assert rejected.disposition == "not_covered"


def test_typed_sensitivity_analysis_owner_recognizes_complete_case_variant_and_rejects_unmodeled() -> None:
    req = QuestionRequirement(
        id="r5",
        kind="sensitivity_analysis",
        quote="Perform complete-case missing-data sensitivity analysis.",
        concepts=["sig_alpha", "outcome_y"],
        coverage="plan",
    )
    unbacked_plan = _association_plan(with_sensitivity=True)
    plan = unbacked_plan.model_copy(deep=True)
    replay = next(step for step in plan.steps if step.step_id == "robustness_replay")
    replay.robustness_replay_spec.products.append(
        RobustnessReplayProduct(product_id="complete_case_n", output="complete_case_n")
    )
    covered = judge_question_requirements(
        [req],
        plan=plan,
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
    )[0]
    assert covered.disposition == "covered"
    assert covered.verified_by_host is True
    assert covered.owner_step_ids == ("robustness_replay",)

    unbacked = judge_question_requirements(
        [req], plan=unbacked_plan, family_template=True,
        relatives=_relatives, check_gap=_unverified_gap,
    )[0]
    assert unbacked.disposition == "not_covered"

    # Without sensitivity step -> not_covered
    no_sens = judge_question_requirements(
        [req],
        plan=_association_plan(with_sensitivity=False),
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
    )[0]
    assert no_sens.disposition == "not_covered"

    # Unmodeled concept sig_beta not in missing_override.variables -> not_covered
    unmodeled = QuestionRequirement(
        id="r5",
        kind="sensitivity_analysis",
        quote="Sensitivity analysis for sig_beta.",
        concepts=["sig_alpha", "sig_beta"],
        coverage="plan",
    )
    rejected = judge_question_requirements(
        [unmodeled],
        plan=plan,
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
    )[0]
    assert rejected.disposition == "not_covered"


def test_typed_prediction_model_owner_recognizes_prediction_family_only_when_contract_valid() -> None:
    req = QuestionRequirement(
        id="r1",
        kind="prediction_model",
        quote="Predict hospital event from early signals.",
        concepts=["vital_a", "lab_b", "outcome_y"],
        coverage="plan",
    )
    covered = judge_question_requirements(
        [req],
        plan=_prediction_plan(valid_owner=True),
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
    )[0]
    assert covered.disposition == "covered"
    assert covered.verified_by_host is True
    assert covered.owner_step_ids == ("primary_performance",)

    broken = judge_question_requirements(
        [req],
        plan=_prediction_plan(valid_owner=False),
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
    )[0]
    assert broken.disposition == "not_covered"

    missing_feature = QuestionRequirement(
        id="r1",
        kind="prediction_model",
        quote="Predict with unmodeled lab_missing.",
        concepts=["vital_a", "lab_missing", "outcome_y"],
        coverage="plan",
    )
    assert (
        judge_question_requirements(
            [missing_feature],
            plan=_prediction_plan(valid_owner=True),
            family_template=True,
            relatives=_relatives,
            check_gap=_unverified_gap,
        )[0].disposition
        == "not_covered"
    )


def test_typed_phenotyping_owner_recognizes_clustering_step_only_when_contract_valid() -> None:
    req = QuestionRequirement(
        id="r2",
        kind="phenotyping",
        quote="Identify distinct clinical phenotypes.",
        concepts=["feat_a", "feat_b"],
        coverage="plan",
    )
    covered = judge_question_requirements(
        [req],
        plan=_phenotyping_plan(valid_owner=True),
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
    )[0]
    assert covered.disposition == "covered"
    assert covered.verified_by_host is True
    assert covered.owner_step_ids == ("primary_cluster_solution",)

    broken = judge_question_requirements(
        [req],
        plan=_phenotyping_plan(valid_owner=False),
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
    )[0]
    assert broken.disposition == "not_covered"


def test_concept_free_measurement_audit_request_covered_only_by_typed_audit_owner() -> None:
    req = QuestionRequirement(
        id="r2",
        kind="analysis",
        quote="Audit missingness",
        concepts=[],
        coverage="plan",
    )
    covered = judge_question_requirements(
        [req],
        plan=_association_plan(with_audit=True),
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
    )[0]
    assert covered.disposition == "covered"
    assert covered.verified_by_host is True
    assert covered.delivery is not None
    assert "measurement_audit" in covered.delivery["owner_step_ids_by_kind"]["measurement_audit"]

    missing = judge_question_requirements(
        [req],
        plan=_association_plan(with_audit=False),
        family_template=True,
        relatives=_relatives,
        check_gap=_unverified_gap,
    )[0]
    assert missing.disposition == "not_covered"


def test_family_spec_planner_rejects_ungrounded_exposure_choice_and_converges_on_retry() -> None:
    """Planner feedback rejects ungrounded needs_choice on non-competing design clauses."""
    from easyicu.research_agent.planning import question_requirements as qr_mod

    fn = getattr(qr_mod, "quote_names_competing_exposures", None)
    assert callable(fn), "quote_names_competing_exposures must be exported for planner feedback"
    assert not fn(
        "Align all trajectories to fixed time anchor and pre-specified windows.",
        ["sig_alpha", "sig_beta"],
    )
    assert not fn(
        "Specify feature representation, cluster count selection, and stability.",
        ["sig_alpha", "sig_beta"],
    )
    assert fn(
        "Assess both sig_alpha and sig_beta against outcome_y.",
        ["sig_alpha", "sig_beta"],
    )
    # Synthetic CJK qualifier stripping: display labels with trailing/leading clinical qualifiers
    plan_with_labels = _association_plan().model_copy(
        update={
            "display_labels": {
                "sig_alpha": "总甲指标",
                "sig_beta": "乙分项评分",
                "ther_flag": "辅助通气时间窗",
                "ther_mode": "辅助通气模式",
            }
        }
    )
    assert fn(
        "评估甲指标及乙分项与结局的关联",
        ["sig_alpha", "sig_beta"],
        plan=plan_with_labels,
    )
    assert fn(
        "评估辅助通气状态或持续时间与结局的关联",
        ["ther_flag", "ther_mode"],
        plan=plan_with_labels,
    )
    assert not fn(
        "对齐固定时间锚点并显式处理早死与缺失",
        ["sig_alpha", "sig_beta"],
        plan=plan_with_labels,
    )

