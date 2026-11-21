"""Plan-stage robustness blocker aligns with the single independence owner (0.1.5 U10).

A full-cohort article-tier association plan that already declares typed,
executable independent sensitivity variants (for example covariate
functional-form RCS-vs-linear refits or a valid alternative outcome override)
must not stop at the plan card with ``ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE``
merely because the host menu's ``los_icu`` column is absent from the sealed
roster and model variables have zero missing values.

Conversely, genuinely unsupported plans -- small cohorts, plans lacking both
executable non-spec sensitivities and menu prerequisites, plans whose primary
cohort already subsumes the early-stay restriction, or signed plans whose only
missing column is a conditional event time -- must keep the typed blocker.
"""

from __future__ import annotations

import json

from easyicu.research_agent.agents.progressive_planner import (
    FAMILY_SPEC_STRATEGY,
    ProgressivePlannerAgent,
)
from easyicu.research_agent.agents.progressive_variant_fill import (
    fill_foundation_variants,
)
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.contracts.endpoint import EndpointSpec
from easyicu.research_agent.contracts.model_terms import ModelTermSpec
from easyicu.research_agent.planning.cohort_contract import (
    CohortDefinition,
    ConceptPredicate,
    TimeWindow as CohortTimeWindow,
    cohort_concept_id_scope,
)
from easyicu.research_agent.planning.design_selection import (
    ResearchDesignCandidate,
    ResearchDesignSelection,
)
from easyicu.research_agent.planning.family_spec import build_family_spec_request
from easyicu.research_agent.planning.progressive_compiler import (
    progressive_cohort_concept_ids,
)
from easyicu.research_agent.planning.progressive_contract import (
    ProgressiveFoundationMaterialization,
    ProgressivePlanOutline,
)
from easyicu.research_agent.planning.robustness_contract import RobustnessSpec
from easyicu.research_agent.planning.robustness_independence import (
    robustness_spec_is_independent,
)
from easyicu.research_agent.planning.robustness_variant_menu import (
    COMPLETE_CASE_SPEC_ID,
    EARLY_STAY_SPEC_ID,
    build_variant_menu,
)
from easyicu.research_agent.planning.scientific_review import (
    build_plan_scientific_review,
)
from easyicu.research_agent.planning.sensitivity_authority import (
    PrespecifiedSensitivitySpec,
)
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ConceptDescriptor,
    MissingnessProfile,
    ObservationSemantics,
    PlannedModelRequirement,
    ResearchContext,
    TimeWindow,
    UserPreferences,
    VariableRole,
)

MODEL_VARIABLES = ["marker_flag", "event_flag", "cov_a", "cov_b"]


def _landmark_context(
    *,
    exposure_kind: str = "categorical",
    n_stays: int = 4000,
    with_los: bool = False,
    los_unit: str = "days",
    missing_cov_a: int = 0,
) -> ResearchContext:
    exposure_name = "marker_stage" if exposure_kind == "categorical" else "marker_val"
    exposure_var = (
        ConceptDescriptor(
            name="marker_stage",
            description="Categorical exposure stage in the first 24 h",
            role=VariableRole.ORDINAL_SCORE,
            dtype="float64",
            valid_range=[0.0, 2.0],
            is_ordinal=True,
            ordinal_levels=[0, 1, 2],
            source_concept="marker_stage",
            analysis_window="icu_admission[0,24]h",
            observed_domain={"n_unique": 3, "is_binary": False, "levels": [0, 1, 2]},
        )
        if exposure_kind == "categorical"
        else ConceptDescriptor(
            name="marker_val",
            description="Continuous exposure measurement in the first 24 h",
            role=VariableRole.LAB,
            dtype="float64",
            unit="mmol/L",
            source_concept="marker_val",
            analysis_window="icu_admission[0,24]h",
            observed_domain={"n_unique": 150, "min": 0.4, "max": 18.0},
            missingness=MissingnessProfile(
                fraction_missing=0.0, n_missing=0, n_total=n_stays
            ),
        )
    )
    variables = [
        ConceptDescriptor(
            name="patient_stay_id",
            description="Host-verified unique ICU-stay identity.",
            role=VariableRole.ID,
            dtype="string",
        ),
        ConceptDescriptor(
            name="cov_a",
            description="Baseline continuous covariate A",
            role=VariableRole.DEMOGRAPHIC,
            dtype="float64",
            unit="years",
            source_concept="cov_a",
            missingness=MissingnessProfile(
                fraction_missing=missing_cov_a / max(n_stays, 1),
                n_missing=missing_cov_a,
                n_total=n_stays,
            ),
        ),
        ConceptDescriptor(
            name="cov_b",
            description="Baseline binary covariate B",
            role=VariableRole.DEMOGRAPHIC,
            dtype="float64",
            source_concept="cov_b",
            observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
            missingness=MissingnessProfile(
                fraction_missing=0.0, n_missing=0, n_total=n_stays
            ),
        ),
        ConceptDescriptor(
            name="event_time_hours",
            role=VariableRole.TIME,
            dtype="float64",
            observation_semantics=ObservationSemantics(
                kind="conditional_event_time",
                event_status_column="event_flag",
                representative_column="event_time_hours",
            ),
            missingness=MissingnessProfile(
                fraction_missing=0.75,
                n_missing=int(0.75 * n_stays),
                n_total=n_stays,
            ),
        ),
        ConceptDescriptor(
            name="followup_time_hours",
            role=VariableRole.TIME,
            dtype="float64",
        ),
        exposure_var,
        ConceptDescriptor(
            name="event_flag",
            description="In-hospital binary study outcome",
            role=VariableRole.OUTCOME,
            dtype="bool",
            source_concept="event_flag",
            observed_domain={"n_unique": 2, "is_binary": True, "levels": [False, True]},
        ),
    ]
    if with_los:
        variables.append(
            ConceptDescriptor(
                name="los_icu",
                description="ICU length of stay",
                role=VariableRole.OUTCOME,
                dtype="float64",
                unit=los_unit,
                source_concept="los_icu",
            )
        )
    return ResearchContext(
        research_question=(
            f"Among adult ICU stays, how is {exposure_name} in the first 24 h "
            "associated with event_flag after a 24 h landmark?"
        ),
        cohort=CohortDescriptor(
            cohort_name="synthetic_landmark",
            database="synthetic",
            n_stays=n_stays,
            inclusion_criteria=["age range: 18 to *"],
            id_columns=["patient_stay_id"],
            outcome_columns=["event_flag"] + (["los_icu"] if with_los else []),
            requested_outcome_columns=["event_flag"],
            provenance={
                "database": "synthetic",
                "analysis_unit": "icu_stay",
                "stay_id_columns": ["patient_stay_id"],
                "patient_id_columns": [],
                "patient_identity_available": False,
                "evidence_stage": "post_extraction",
                "patient_rows_read": False,
                "replacement_row_identity": {
                    "output_identity_column": "patient_stay_id",
                    "mapping_file_sha256": "c" * 64,
                    "mapped_cohort_rows": n_stays,
                    "patient_group_derivation": {
                        "algorithm": "prefix_before_:s",
                        "delimiter": ":s",
                    },
                },
            },
        ),
        variables=variables,
        time_windows=[
            TimeWindow(
                name="first_24h",
                anchor="icu_admission",
                start_hours=0.0,
                end_hours=24.0,
                rationale="Outer feature-materialization window bound by the host.",
            )
        ],
        primary_exposure=exposure_name,
        target_outcome="event_flag",
        endpoint=EndpointSpec(
            name="event_flag",
            kind="binary",
            absence_semantics="no_absent_rows",
            levels=[False, True],
        ),
        user_preferences=UserPreferences(
            inferred_analysis_family="association_study",
            landmark_hours=24.0,
            covariates=["cov_a", "cov_b"],
            covariate_selection="exact",
            covariate_authority="user",
            covariate_rationales={
                "cov_a": "Prespecified baseline demographic confounder.",
                "cov_b": "Prespecified baseline binary confounder.",
            },
            covariate_temporal_roles={
                "cov_a": "baseline_static",
                "cov_b": "baseline_static",
            },
            covariate_operationalizations={"cov_a": "cov_a", "cov_b": "cov_b"},
            sensitivity_specs=[
                PrespecifiedSensitivitySpec(
                    spec_id="landmark_24h_primary",
                    axis="timing",
                    strategy="landmark",
                    execution_variables=("event_time_hours", "followup_time_hours"),
                    landmark_hours=24.0,
                    require_alive_at_landmark=True,
                    exclude_negative_event_times=True,
                    event_time_variable="event_time_hours",
                    observation_duration_variable="followup_time_hours",
                    observation_duration_unit="hours",
                ),
                PrespecifiedSensitivitySpec(
                    spec_id="complete_case_primary_covariates",
                    axis="missing_data",
                    strategy="complete_case",
                    execution_variables=(exposure_name, "cov_a", "cov_b", "event_flag"),
                ),
            ],
            data_constraints=json.dumps(
                {
                    "analysis_design": {
                        "analysis_family": "association_study",
                        "analysis_unit": "icu_stay",
                        "cluster_unit": "patient",
                        "variance_estimator": "cluster_robust",
                    },
                    "cohort": {"exclude_readmissions": False},
                }
            ),
        ),
    )


def _run_landmark_family_plan(context: ResearchContext) -> AnalysisPlan:
    allowed = (
        "strobe_2007",
        "record_2015",
        "suissa_immortal_time_2008",
        "anderson_landmark_1983",
        "durrleman_splines_1989",
        "sterne_missing_data_2009",
        "comparator_alpha_2020_1",
    )
    direct = ("comparator_alpha_2020_1",)
    roster = [v.name for v in context.variables]
    request = build_family_spec_request(
        context,
        analysis_types=["association_study"],
        variable_roster=roster,
        allowed_literature_citation_keys=allowed,
        direct_comparator_literature_keys=direct,
        comparison_literature_keys=direct,
        required_primary_cohort_selection_mode="all_input_rows",
        planning_contract_context="",
        cohort_concept_ids=progressive_cohort_concept_ids(context, roster),
    )
    spec_payload = {
        "schema_version": "easyicu.family_plan_spec/1",
        "family_id": request.family_id,
        "request_sha256": request.request_sha256,
        "adjustment_set": [
            {
                "name": "cov_a",
                "coding": "continuous",
                "reference_level_index": None,
                "clinical_rationale": "Prespecified baseline demographic confounder.",
            },
            {
                "name": "cov_b",
                "coding": "binary",
                "reference_level_index": 0,
                "clinical_rationale": "Prespecified baseline binary confounder.",
            },
        ],
        "reader_display_labels": [
            {"key": key, "value": f"Label for {key}"}
            for key in request.required_reader_label_keys
        ],
        "comparator_applications": [
            {
                "citation_key": key,
                "application": (
                    f"Compare this landmark design with {key} on population, exposure, "
                    "time zero, and estimand without copying its design or claiming novelty."
                ),
            }
            for key in request.direct_comparator_literature_keys
        ],
        "roster_decision_note": "Retain the bound exact adjustment roster.",
    }
    agent = ProgressivePlannerAgent(ScriptedMockLLMClient([json.dumps(spec_payload)]))
    result = agent.run_attempt(
        context,
        planner_strategy=FAMILY_SPEC_STRATEGY,
        allowed_literature_citation_keys=allowed,
        direct_comparator_literature_keys=direct,
        comparison_literature_keys=direct,
        enforce_article_contract=True,
        article_contract_context=context,
        planning_contract_context="",
        required_primary_cohort_selection_mode="all_input_rows",
    )
    return result.output


def _plain_context(
    *,
    n_stays: int = 4000,
    with_los: bool = False,
    los_unit: str = "days",
    missing_cov_a: int = 0,
    with_alt_outcome: bool = False,
    with_conditional_event_time: bool = False,
) -> ResearchContext:
    variables = [
        ConceptDescriptor(
            name="marker_flag",
            role=VariableRole.INTERVENTION,
            dtype="int64",
            analysis_window="icu_admission[0,24]h",
            observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
        ),
        ConceptDescriptor(
            name="event_flag",
            role=VariableRole.OUTCOME,
            dtype="int64",
            observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
        ),
        ConceptDescriptor(
            name="cov_a",
            role=VariableRole.DEMOGRAPHIC,
            dtype="float64",
            observed_domain={"n_unique": 60, "min": 20.0, "max": 85.0},
            missingness=MissingnessProfile(
                fraction_missing=missing_cov_a / max(n_stays, 1),
                n_missing=missing_cov_a,
                n_total=n_stays,
            ),
        ),
        ConceptDescriptor(
            name="cov_b",
            role=VariableRole.DEMOGRAPHIC,
            dtype="object",
            observed_domain={"n_unique": 2, "is_binary": False, "levels": ["L0", "L1"]},
            missingness=MissingnessProfile(
                fraction_missing=0.0, n_missing=0, n_total=n_stays
            ),
        ),
    ]
    if with_los:
        variables.append(
            ConceptDescriptor(
                name="los_icu",
                role=VariableRole.OUTCOME,
                dtype="float64",
                unit=los_unit,
                observed_domain={"n_unique": 90, "min": 0.2, "max": 40.0},
            )
        )
    if with_alt_outcome:
        variables.append(
            ConceptDescriptor(
                name="alt_outcome_flag",
                role=VariableRole.OUTCOME,
                dtype="int64",
                observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
            )
        )
    if with_conditional_event_time:
        variables.append(
            ConceptDescriptor(
                name="event_time_hours",
                role=VariableRole.TIME,
                dtype="float64",
                observation_semantics=ObservationSemantics(
                    kind="conditional_event_time",
                    event_status_column="event_flag",
                    representative_column="event_time_hours",
                ),
                missingness=MissingnessProfile(
                    fraction_missing=0.75,
                    n_missing=int(0.75 * n_stays),
                    n_total=n_stays,
                ),
            )
        )
    return ResearchContext(
        research_question=(
            "Estimate the association between marker_flag and event_flag "
            "adjusted for cov_a and cov_b."
        ),
        cohort=CohortDescriptor(
            cohort_name="primary",
            database="synthetic",
            n_stays=n_stays,
            id_columns=["stay_id"],
            outcome_columns=["event_flag"]
            + (["alt_outcome_flag"] if with_alt_outcome else []),
        ),
        variables=variables,
        primary_exposure="marker_flag",
        target_outcome="event_flag",
        endpoint=EndpointSpec(
            name="event_flag",
            kind="binary",
            absence_semantics="no_absent_rows",
            levels=[0, 1],
        ),
        user_preferences=UserPreferences(
            inferred_analysis_family="association_study",
            data_constraints=json.dumps(
                {
                    "stated_adjustments": [
                        {
                            "variable": name,
                            "concept": name,
                            "words": f"adjusted for {name}",
                            "source_status": "available",
                        }
                        for name in ("cov_a", "cov_b")
                    ]
                }
            ),
        ),
    )


def _design_selection() -> ResearchDesignSelection:
    return ResearchDesignSelection(
        execution_tier="article",
        claim_ceiling="analysis_only",
        candidates=[
            ResearchDesignCandidate(
                design_id="selected_primary",
                analysis_type="association_study",
                estimand="Adjusted marker_flag contrast for event_flag.",
                time_zero="ICU admission",
                observation_window="ICU stay",
                primary_method="Adjusted logistic regression",
                required_variables=["marker_flag", "event_flag"],
                assumptions=["Baseline covariates precede exposure."],
                novelty_positioning="Synthetic test study.",
                figure_role="Primary adjusted effect plot.",
                supports="Adjusted association.",
                cannot_prove="Causal effect.",
                reviewable_plan=[
                    "One row per synthetic ICU stay.",
                    "Baseline marker_flag.",
                    "In-stay binary event_flag.",
                    "Logistic regression adjusted for cov_a and cov_b.",
                    "Complete-case check on model variables.",
                    "Robustness replay and missingness audit.",
                ],
                disposition="selected",
                decision_reason="Matches the stated association question.",
            ),
            ResearchDesignCandidate(
                design_id="rejected_crude",
                analysis_type="association_study",
                estimand="Unadjusted marker_flag contrast.",
                time_zero="ICU admission",
                observation_window="ICU stay",
                primary_method="Unadjusted comparison",
                required_variables=["marker_flag", "event_flag"],
                assumptions=["No confounding."],
                novelty_positioning="Comparator.",
                figure_role="Crude contrast.",
                supports="Crude difference.",
                cannot_prove="Adjusted association.",
                disposition="rejected",
                decision_reason="Omits stated covariates.",
            ),
        ],
    )


def _plain_association_plan(
    *,
    robustness_specs: list[RobustnessSpec] | None = None,
    cohort: CohortDefinition | None = None,
    primary_step: AnalysisStep | None = None,
) -> AnalysisPlan:
    step = primary_step or AnalysisStep(
        step_id="05_primary",
        planned_analysis_role="primary",
        intent="Estimate the prespecified adjusted association.",
        inputs=list(MODEL_VARIABLES),
        expected_outputs=["table:adjusted_association_estimates"],
        method="adjusted_association_models",
        model_requirements=[
            PlannedModelRequirement(
                requirement_id="primary",
                outcome="event_flag",
                outcome_type="binary",
                method_family="statsmodels_glm_binomial",
                exposure_source="marker_flag",
                analysis_role="primary",
                analysis_set="source_aware",
                covariates=["cov_a", "cov_b"],
                model_terms=[
                    ModelTermSpec(
                        name="marker_flag",
                        role="exposure",
                        coding="binary",
                        levels=["0", "1"],
                        reference_level="0",
                        transform="treatment_contrast",
                    ),
                    ModelTermSpec(
                        name="cov_a",
                        role="covariate",
                        coding="continuous",
                        transform="identity",
                    ),
                    ModelTermSpec(
                        name="cov_b",
                        role="covariate",
                        coding="binary",
                        levels=["L0", "L1"],
                        reference_level="L0",
                        transform="treatment_contrast",
                    ),
                ],
            )
        ],
    )
    return AnalysisPlan(
        research_question=_plain_context().research_question,
        analysis_type="association_study",
        cohort=cohort or CohortDefinition(name="primary", selection_mode="all_input_rows"),
        design_selection=_design_selection(),
        robustness_specs=list(robustness_specs or ()),
        steps=[step],
    )


def test_full_cohort_landmark_association_with_executable_functional_form_does_not_falsely_block_without_los_icu() -> None:
    """E2/E3 shape: full cohort, no los_icu, zero model missingness, executable functional-form sensitivity."""

    for exposure_kind in ("categorical", "continuous"):
        context = _landmark_context(
            exposure_kind=exposure_kind,
            n_stays=4000,
            with_los=False,
            missing_cov_a=0,
        )
        model_vars = [context.primary_exposure, "event_flag", "cov_a", "cov_b"]
        menu = build_variant_menu(context, model_variables=model_vars)
        assert all(not entry.available for entry in menu)

        plan = _run_landmark_family_plan(context)
        # Never invent an unexecutable los_icu exclusion when los_icu is absent from the roster.
        assert all(spec.spec_id != EARLY_STAY_SPEC_ID for spec in plan.robustness_specs)

        review = build_plan_scientific_review(context=context, plan=plan)
        assert "functional_form" in review.facts["sensitivity"]["typed_executable"]
        codes = {finding.code for finding in review.findings}
        assert "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE" not in codes


def test_full_cohort_plan_with_independent_outcome_override_spec_uses_single_independence_owner() -> None:
    context = _plain_context(
        n_stays=4000, with_los=False, missing_cov_a=0, with_alt_outcome=True
    )
    outcome_spec = RobustnessSpec(
        spec_id="alt_endpoint_refit",
        axis="outcome",
        description="Refit the primary model on the prespecified alternative outcome.",
        outcome_override={"column": "alt_outcome_flag"},
    )
    plan = _plain_association_plan(robustness_specs=[outcome_spec])

    assert robustness_spec_is_independent(
        outcome_spec, context=context, plan=plan, model_variables=MODEL_VARIABLES
    )
    review = build_plan_scientific_review(context=context, plan=plan)
    codes = {finding.code for finding in review.findings}
    assert "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE" not in codes


def test_genuinely_unsupported_cases_including_cohort_subsumed_early_stay_still_stop_at_plan_card() -> None:
    restating_cc = RobustnessSpec(
        spec_id="complete_case",
        axis="missing",
        description="Refit the declared model on complete observations.",
        missing_override={
            "strategy": "complete_case",
            "variables": list(MODEL_VARIABLES),
        },
    )

    # 1. Small cohort (< 100 stays) with los_icu present and zero missing values -> blocker stays.
    small_ctx = _plain_context(n_stays=60, with_los=True, los_unit="days", missing_cov_a=0)
    small_review = build_plan_scientific_review(
        context=small_ctx, plan=_plain_association_plan(robustness_specs=[restating_cc])
    )
    assert small_review.approval_allowed is False
    assert any(
        f.code == "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
        and f.severity == "blocker"
        and f.requires_user_authorization is True
        for f in small_review.findings
    )

    # 2. Full cohort without los_icu, zero missingness, and no executable non-spec sensitivity -> blocker stays.
    no_los_ctx = _plain_context(n_stays=4000, with_los=False, missing_cov_a=0)
    no_los_review = build_plan_scientific_review(
        context=no_los_ctx, plan=_plain_association_plan(robustness_specs=[restating_cc])
    )
    assert no_los_review.approval_allowed is False
    assert any(
        f.code == "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
        and f.severity == "blocker"
        and f.requires_user_authorization is True
        for f in no_los_review.findings
    )

    # 3. Full cohort with los_icu in days where primary cohort ALREADY enforces los_icu > 1.0 d:
    #    early-stay exclusion is subsumed (a no-op) and must NOT suppress the typed blocker.
    subsumed_ctx = _plain_context(n_stays=4000, with_los=True, los_unit="days", missing_cov_a=0)
    with cohort_concept_id_scope(("los_icu",)):
        base_cohort = CohortDefinition(
            name="primary",
            selection_mode="predicate_filtered",
            inclusion=(
                ConceptPredicate(
                    concept_id="los_icu",
                    time_window=CohortTimeWindow(
                        anchor="icu_admit", start_offset_hours=0.0, end_offset_hours=24.0
                    ),
                    aggregation="first",
                    op=">",
                    value=1.0,
                ),
            ),
        )
        subsumed_spec = RobustnessSpec(
            spec_id=EARLY_STAY_SPEC_ID,
            axis="cohort",
            description="Exclude stays shorter than 24 hours.",
            cohort_override=CohortDefinition(
                name="primary__host_exclude_stays_under_24h",
                selection_mode="predicate_filtered",
                inclusion=base_cohort.inclusion,
                exclusion=(
                    ConceptPredicate(
                        concept_id="los_icu",
                        time_window=CohortTimeWindow(
                            anchor="icu_admit",
                            start_offset_hours=0.0,
                            end_offset_hours=24.0,
                        ),
                        aggregation="first",
                        op="<=",
                        value=1.0,
                    ),
                ),
            ),
        )
    subsumed_plan = _plain_association_plan(
        robustness_specs=[restating_cc, subsumed_spec], cohort=base_cohort
    )
    assert not robustness_spec_is_independent(
        subsumed_spec, context=subsumed_ctx, plan=subsumed_plan, model_variables=MODEL_VARIABLES
    )
    subsumed_review = build_plan_scientific_review(context=subsumed_ctx, plan=subsumed_plan)
    assert subsumed_review.approval_allowed is False
    finding = next(
        (
            f
            for f in subsumed_review.findings
            if f.code == "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
        ),
        None,
    )
    assert finding is not None
    assert finding.severity == "blocker"
    assert finding.requires_user_authorization is True
    assert "primary cohort already excludes" in finding.message.lower()
    assert "主队列已排除" in finding.message


def test_primary_without_model_requirements_filters_conditional_event_time_from_variant_menu() -> None:
    """When a bound primary drops model_requirements, conditional event-time nulls must not fake complete-case."""

    context = _plain_context(
        n_stays=4000,
        with_los=False,
        missing_cov_a=0,
        with_conditional_event_time=True,
    )
    restating_cc = RobustnessSpec(
        spec_id="complete_case",
        axis="missing",
        description="Refit the declared model on complete observations.",
        missing_override={
            "strategy": "complete_case",
            "variables": list(MODEL_VARIABLES),
        },
    )
    primary_without_req = AnalysisStep(
        step_id="05_primary",
        planned_analysis_role="primary",
        intent="Signed primary fit without conventional model requirements.",
        inputs=[*MODEL_VARIABLES, "event_time_hours"],
        expected_outputs=["table:adjusted_association_estimates"],
        method="adjusted_association_models",
    )
    plan = _plain_association_plan(
        robustness_specs=[restating_cc], primary_step=primary_without_req
    )

    review = build_plan_scientific_review(context=context, plan=plan)
    assert review.approval_allowed is False
    assert any(
        f.code == "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
        and f.severity == "blocker"
        and f.requires_user_authorization is True
        for f in review.findings
    )
