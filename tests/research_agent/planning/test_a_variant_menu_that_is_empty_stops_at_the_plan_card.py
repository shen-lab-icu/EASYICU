"""An empty host robustness variant menu stops at the plan card, not compile (0.1.5 U3).

When the article contract requires a robustness role, the Planner locked no
independent variant, and the host menu has no available entry, compilation must
still complete so the pre-approval scientific review can emit one
user-authorization blocker naming every missing prerequisite in English and
Chinese.
"""

from __future__ import annotations

import json

from easyicu.research_agent.agents import progressive_variant_fill
from easyicu.research_agent.agents.progressive_planner import ProgressivePlannerAgent
from easyicu.research_agent.agents.progressive_variant_fill import fill_foundation_variants
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.planning.design_selection import (
    ResearchDesignCandidate,
    ResearchDesignSelection,
)
from easyicu.research_agent.contracts.endpoint import EndpointSpec
from easyicu.research_agent.contracts.model_terms import ModelTermSpec
from easyicu.research_agent.planning.cohort_contract import (
    CohortDefinition,
    ConceptPredicate,
    TimeWindow,
    cohort_concept_id_scope,
)
from easyicu.research_agent.planning.progressive_compiler import compile_progressive_plan
from easyicu.research_agent.planning.progressive_contract import (
    ProgressiveFoundationMaterialization,
    ProgressivePlanOutline,
    ProgressivePlanSkeleton,
)
from easyicu.research_agent.planning.robustness_contract import RobustnessSpec
from easyicu.research_agent.planning.robustness_variant_menu import build_variant_menu
from easyicu.research_agent.planning.scientific_review import build_plan_scientific_review
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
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

MODEL_VARIABLES = ["marker_flag", "event_flag", "cov_a", "cov_b"]


def _context(
    *,
    n_stays: int = 180,
    with_los: bool = False,
    missing_cov_a: int = 0,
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
            missingness=(
                MissingnessProfile(
                    fraction_missing=missing_cov_a / max(n_stays, 1),
                    n_missing=missing_cov_a,
                    n_total=n_stays,
                )
                if missing_cov_a > 0
                else None
            ),
        ),
        ConceptDescriptor(
            name="cov_b",
            role=VariableRole.DEMOGRAPHIC,
            dtype="object",
            observed_domain={"n_unique": 2, "is_binary": False, "levels": ["L0", "L1"]},
        ),
    ]
    if with_los:
        variables.append(
            ConceptDescriptor(
                name="los_icu",
                role=VariableRole.OTHER,
                dtype="float64",
                unit="hours",
                observed_domain={"n_unique": 90, "min": 2.0, "max": 240.0},
            )
        )
    return ResearchContext(
        research_question=(
            "Estimate the association between marker_flag and event_flag "
            "adjusted for cov_a and cov_b."
        ),
        cohort=CohortDescriptor(
            cohort_name="synthetic_cohort",
            database="miiv",
            n_stays=n_stays,
            id_columns=["stay_id"],
            outcome_columns=["event_flag"],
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


def _skeleton_payload(*, include_complete_case: bool = True) -> dict:
    intents = (
        [
            {
                "spec_id": "complete_case",
                "axis": "missing",
                "description": "Refit the declared model on complete observations.",
                "missing_strategy": "complete_case",
                "complete_case_variables": list(MODEL_VARIABLES),
            }
        ]
        if include_complete_case
        else []
    )
    return {
        "schema_version": "easyicu.progressive_plan_skeleton/1",
        "analysis_type": "association_study",
        "cohort": {
            "name": "primary",
            "selection_mode": "all_input_rows",
            "inclusion": [],
            "exclusion": [],
        },
        "display_labels": [
            {"key": "marker_flag", "value": "Marker status"},
            {"key": "event_flag", "value": "Binary study outcome"},
            {"key": "cov_a", "value": "Baseline covariate A"},
            {"key": "cov_b", "value": "Baseline covariate B"},
            {"key": "marker_flag=0", "value": "Marker absent"},
            {"key": "marker_flag=1", "value": "Marker present"},
        ],
        "robustness_intents": intents,
        "steps": [
            {
                "step_id": "01_cohort",
                "planned_analysis_role": "auxiliary",
                "module_id": "cohort_definition",
                "objective": "Bind and account for the prespecified analysis universe.",
                "depends_on": [],
                "raw_inputs": [],
                "product_inputs": [],
                "outputs": [],
                "scientific_action_id": None,
                "custom_method": None,
                "table_one_group_by": None,
                "table_one_mode": None,
                "table_one_variables": [],
                "primary_exposure": None,
                "outcome": None,
                "outcome_type": None,
                "model_terms": [],
                "event_level_index": None,
                "reference_exposure_level_index": None,
                "comparison_exposure_level_index": None,
                "primary_contrast_level_index": None,
                "denominator_policy": None,
                "missing_exposure_policy": None,
                "missing_outcome_policy": None,
                "confidence_level": None,
                "sensitivity_spec_ids": [],
                "literature_bindings": [],
            },
            {
                "step_id": "02_table_one",
                "planned_analysis_role": "auxiliary",
                "module_id": "table_one",
                "objective": "Describe baseline covariates by marker status.",
                "depends_on": ["01_cohort"],
                "raw_inputs": ["marker_flag", "cov_a", "cov_b"],
                "product_inputs": [],
                "outputs": [],
                "scientific_action_id": None,
                "custom_method": None,
                "table_one_group_by": "marker_flag",
                "table_one_mode": "descriptive_smd_only",
                "table_one_variables": [
                    {"name": "cov_a", "summary": "median_iqr"},
                    {"name": "cov_b", "summary": "count_percent"},
                ],
                "primary_exposure": None,
                "outcome": None,
                "outcome_type": None,
                "model_terms": [],
                "event_level_index": None,
                "reference_exposure_level_index": None,
                "comparison_exposure_level_index": None,
                "primary_contrast_level_index": None,
                "denominator_policy": None,
                "missing_exposure_policy": None,
                "missing_outcome_policy": None,
                "confidence_level": None,
                "sensitivity_spec_ids": [],
                "literature_bindings": [],
            },
            {
                "step_id": "03_distribution",
                "planned_analysis_role": "secondary",
                "module_id": "exposure_outcome_distribution",
                "objective": "Estimate prevalence and absolute outcome risk by marker.",
                "depends_on": ["01_cohort"],
                "raw_inputs": ["marker_flag", "event_flag"],
                "product_inputs": [],
                "outputs": [],
                "scientific_action_id": None,
                "custom_method": None,
                "table_one_group_by": None,
                "table_one_mode": None,
                "table_one_variables": [],
                "primary_exposure": "marker_flag",
                "outcome": "event_flag",
                "outcome_type": None,
                "model_terms": [],
                "event_level_index": 1,
                "reference_exposure_level_index": 0,
                "comparison_exposure_level_index": 1,
                "primary_contrast_level_index": None,
                "denominator_policy": "all_declared_rows",
                "missing_exposure_policy": "fail_closed",
                "missing_outcome_policy": "fail_closed",
                "confidence_level": 0.95,
                "sensitivity_spec_ids": [],
                "literature_bindings": [
                    {
                        "citation_key": "strobe_2007",
                        "design_elements": ["reporting"],
                        "application": "Pre-specify reporting of cohort prevalence and absolute risks.",
                    }
                ],
            },
            {
                "step_id": "04_measurement",
                "planned_analysis_role": "auxiliary",
                "module_id": "measurement_audit",
                "objective": "Audit missingness and measurement coverage.",
                "depends_on": ["01_cohort"],
                "raw_inputs": list(MODEL_VARIABLES),
                "product_inputs": [],
                "outputs": [
                    {
                        "product_id": "table:measurement_missingness",
                        "semantic_role": "measurement_missingness",
                    },
                    {
                        "product_id": "table:measurement_process",
                        "semantic_role": "measurement_process",
                    },
                ],
                "scientific_action_id": None,
                "custom_method": None,
                "table_one_group_by": None,
                "table_one_mode": None,
                "table_one_variables": [],
                "primary_exposure": None,
                "outcome": None,
                "outcome_type": None,
                "model_terms": [],
                "event_level_index": None,
                "reference_exposure_level_index": None,
                "comparison_exposure_level_index": None,
                "primary_contrast_level_index": None,
                "denominator_policy": None,
                "missing_exposure_policy": None,
                "missing_outcome_policy": None,
                "confidence_level": None,
                "sensitivity_spec_ids": [],
                "literature_bindings": [],
            },
            {
                "step_id": "05_primary",
                "planned_analysis_role": "primary",
                "module_id": "adjusted_association",
                "objective": "Estimate the prespecified adjusted association.",
                "depends_on": ["01_cohort"],
                "raw_inputs": list(MODEL_VARIABLES),
                "product_inputs": [],
                "outputs": [],
                "scientific_action_id": "association.adjusted_association",
                "custom_method": None,
                "table_one_group_by": None,
                "table_one_mode": None,
                "table_one_variables": [],
                "primary_exposure": "marker_flag",
                "outcome": "event_flag",
                "outcome_type": "binary",
                "model_terms": [
                    {
                        "name": "marker_flag",
                        "role": "exposure",
                        "coding": "binary",
                        "reference_level_index": 0,
                    },
                    {
                        "name": "cov_a",
                        "role": "covariate",
                        "coding": "continuous",
                        "reference_level_index": None,
                        "clinical_rationale": "Pre-exposure baseline covariate A.",
                    },
                    {
                        "name": "cov_b",
                        "role": "covariate",
                        "coding": "binary",
                        "reference_level_index": 0,
                        "clinical_rationale": "Pre-exposure baseline covariate B.",
                    },
                ],
                "event_level_index": None,
                "reference_exposure_level_index": None,
                "comparison_exposure_level_index": None,
                "primary_contrast_level_index": None,
                "denominator_policy": None,
                "missing_exposure_policy": None,
                "missing_outcome_policy": None,
                "confidence_level": None,
                "sensitivity_spec_ids": [],
                "literature_bindings": [
                    {
                        "citation_key": "strobe_2007",
                        "design_elements": ["reporting"],
                        "application": "Pre-specify reporting of cohort, missingness, and adjusted model.",
                    }
                ],
            },
            {
                "step_id": "06_robustness",
                "planned_analysis_role": "sensitivity",
                "module_id": "robustness_replay",
                "objective": "Replay the prespecified robustness specification.",
                "depends_on": ["05_primary"],
                "raw_inputs": list(MODEL_VARIABLES),
                "product_inputs": [
                    {
                        "producer_step_id": "05_primary",
                        "product_id": "table:adjusted_association_estimates",
                    }
                ],
                "outputs": [],
                "scientific_action_id": None,
                "custom_method": None,
                "table_one_group_by": None,
                "table_one_mode": None,
                "table_one_variables": [],
                "primary_exposure": None,
                "outcome": None,
                "outcome_type": None,
                "model_terms": [],
                "event_level_index": None,
                "reference_exposure_level_index": None,
                "comparison_exposure_level_index": None,
                "primary_contrast_level_index": None,
                "denominator_policy": None,
                "missing_exposure_policy": None,
                "missing_outcome_policy": None,
                "confidence_level": None,
                "sensitivity_spec_ids": [],
                "literature_bindings": [
                    {
                        "citation_key": "strobe_2007",
                        "design_elements": ["reporting"],
                        "application": "Pre-specify reporting of robustness re-estimation results.",
                    }
                ],
            },
            {
                "step_id": "07_figure",
                "planned_analysis_role": "auxiliary",
                "module_id": "visualization",
                "objective": "Render the primary adjusted association figure.",
                "depends_on": ["03_distribution", "05_primary"],
                "raw_inputs": [],
                "product_inputs": [
                    {
                        "producer_step_id": "03_distribution",
                        "product_id": "table:exposure_outcome_distribution",
                    },
                    {
                        "producer_step_id": "05_primary",
                        "product_id": "table:adjusted_association_estimates",
                    },
                ],
                "outputs": [
                    {
                        "product_id": "figure:primary_results",
                        "semantic_role": "figure",
                    }
                ],
                "scientific_action_id": None,
                "custom_method": None,
                "table_one_group_by": None,
                "table_one_mode": None,
                "table_one_variables": [],
                "primary_exposure": None,
                "outcome": None,
                "outcome_type": None,
                "model_terms": [],
                "event_level_index": None,
                "reference_exposure_level_index": None,
                "comparison_exposure_level_index": None,
                "primary_contrast_level_index": None,
                "denominator_policy": None,
                "missing_exposure_policy": None,
                "missing_outcome_policy": None,
                "confidence_level": None,
                "sensitivity_spec_ids": [],
                "literature_bindings": [],
            },
        ],
        "rationale": "Separate descriptive risk summaries from the adjusted association model.",
    }


def _outline_payload(source: dict) -> dict:
    analysis_type = source["analysis_type"]
    return {
        "schema_version": "easyicu.progressive_plan_outline/1",
        "analysis_type": analysis_type,
        "cohort_objective": "Retain the declared synthetic cohort.",
        "design_selection": {
            "schema_version": "easyicu.research_design_selection/1",
            "claim_ceiling": "analysis_only",
            "candidates": [
                {
                    "design_id": "selected_primary",
                    "analysis_type": analysis_type,
                    "estimand": "Adjusted marker_flag contrast for event_flag.",
                    "time_zero": "Start of the synthetic ICU stay.",
                    "observation_window": "Synthetic episode window.",
                    "primary_method": "Adjusted regression model",
                    "required_variables": ["marker_flag", "event_flag"],
                    "assumptions": ["Baseline covariates precede exposure."],
                    "literature_citation_keys": [],
                    "novelty_positioning": "Evaluates the association in the sealed cohort.",
                    "figure_role": "Display adjusted estimates with uncertainty.",
                    "supports": "Adjusted association estimates.",
                    "cannot_prove": "Causal effects without unmeasured confounding control.",
                    "reviewable_plan": [
                        "Use the sealed cohort denominator.",
                        "Use marker_flag as the baseline exposure.",
                        "Evaluate event_flag as the binary outcome.",
                        "Adjust for cov_a and cov_b.",
                        "Audit missingness and complete-case sensitivity.",
                        "Report denominators and sensitivity estimates.",
                    ],
                    "disposition": "selected",
                    "decision_reason": "Answers the stated adjusted association question.",
                },
                {
                    "design_id": "rejected_crude",
                    "analysis_type": analysis_type,
                    "estimand": "Unadjusted marker_flag contrast for event_flag.",
                    "time_zero": "Start of the synthetic ICU stay.",
                    "observation_window": "Synthetic episode window.",
                    "primary_method": "Unadjusted comparison",
                    "required_variables": ["marker_flag", "event_flag"],
                    "assumptions": ["No confounding by baseline covariates."],
                    "literature_citation_keys": [],
                    "novelty_positioning": "Unadjusted comparator.",
                    "figure_role": "Crude contrast only.",
                    "supports": "Crude difference.",
                    "cannot_prove": "Adjusted association.",
                    "disposition": "rejected",
                    "decision_reason": "Ignores the stated adjustment covariates.",
                },
            ],
        },
        "steps": [
            {
                "step_id": step["step_id"],
                "planned_analysis_role": step["planned_analysis_role"],
                "module_id": step["module_id"],
                "objective": step["objective"],
                "depends_on": list(step["depends_on"]),
                "variable_names": list(MODEL_VARIABLES),
                "literature_citation_keys": [
                    b["citation_key"] for b in step["literature_bindings"]
                ],
                "scientific_action_id": step["scientific_action_id"],
            }
            for step in source["steps"]
        ],
        "rationale": source["rationale"],
    }


def _foundation_materialization(source: dict) -> tuple[ProgressivePlanOutline, ProgressiveFoundationMaterialization]:
    outline = ProgressivePlanOutline.model_validate(_outline_payload(source))
    foundation = ProgressiveFoundationMaterialization.model_validate(
        {
            "schema_version": "easyicu.progressive_plan_foundation/1",
            "outline_sha256": canonical_sha256(outline.model_dump(mode="json")),
            "foundation": {
                "cohort": source["cohort"],
                "display_labels": source["display_labels"],
                "robustness_intents": source["robustness_intents"],
                "know_how_decisions": [],
            },
        }
    )
    return outline, foundation


def _design_selection(execution_tier: str = "article") -> ResearchDesignSelection:
    return ResearchDesignSelection(
        execution_tier=execution_tier,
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


def _association_plan(
    *,
    robustness_specs: list[RobustnessSpec] | None = None,
    execution_tier: str = "article",
    analysis_type: str = "association_study",
) -> AnalysisPlan:
    return AnalysisPlan(
        research_question=_context().research_question,
        analysis_type=analysis_type,
        cohort=CohortDefinition(name="primary", selection_mode="all_input_rows"),
        design_selection=_design_selection(execution_tier=execution_tier),
        robustness_specs=list(robustness_specs or ()),
        steps=[
            AnalysisStep(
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
            ),
        ],
    )


def test_empty_menu_compiles_without_raising_and_stops_at_the_plan_card() -> None:
    context = _context()  # no los_icu, no missing values -> empty host menu
    assert not hasattr(progressive_variant_fill, "NO_INDEPENDENT_VARIANT")

    for include_complete_case in (True, False):
        source = _skeleton_payload(include_complete_case=include_complete_case)
        outline, foundation = _foundation_materialization(source)

        result = fill_foundation_variants(foundation, context=context, outline=outline)

        assert result == foundation

    # Compile the foundation with the Planner's restating complete-case intent.
    source = _skeleton_payload(include_complete_case=True)
    outline, foundation = _foundation_materialization(source)
    filled = fill_foundation_variants(foundation, context=context, outline=outline)
    skeleton = ProgressivePlanSkeleton.model_validate(
        {
            **source,
            "robustness_intents": [
                item.model_dump(mode="json")
                for item in filled.foundation.robustness_intents
            ],
        }
    )
    plan, _ = compile_progressive_plan(
        skeleton=skeleton,
        context=context,
        allowed_literature_citation_keys=["strobe_2007", "record_2015"],
    )

    review = build_plan_scientific_review(context=context, plan=plan)

    assert review.approval_allowed is False
    assert review.status == "changes_required"
    matches = [
        item
        for item in review.findings
        if item.code == "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
    ]
    assert len(matches) == 1
    finding = matches[0]
    assert finding.severity == "blocker"
    assert finding.dimension == "robustness"
    assert finding.remediation_route == "study_authority_change"
    assert finding.requires_user_authorization is True
    assert finding.authorization_question
    assert "analysis results only" in finding.remediation.lower()
    assert "add the variable" in finding.remediation.lower()
    assert "analysis results only" in finding.authorization_question.lower()
    assert "add the variable" in finding.authorization_question.lower()
    assert "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE" in review.facts[
        "automatic_revision_blockers"
    ]

    menu = build_variant_menu(context, model_variables=MODEL_VARIABLES)
    assert all(not entry.available for entry in menu)
    for entry in menu:
        assert entry.unavailable_en in finding.message
        assert entry.unavailable_zh in finding.message


def test_progressive_planner_run_with_empty_menu_compiles_and_review_blocks_at_plan_card() -> None:
    context = _context()
    source = _skeleton_payload(include_complete_case=True)
    outline_dict = _outline_payload(source)
    outline = ProgressivePlanOutline.model_validate(outline_dict)
    _, foundation = _foundation_materialization(source)
    materializations = [
        {
            "schema_version": "easyicu.progressive_step_materialization/1",
            "outline_step_sha256": canonical_sha256(outline_step.model_dump(mode="json")),
            "foundation": None,
            "step": step,
        }
        for outline_step, step in zip(outline.steps, source["steps"], strict=True)
    ]
    llm = ScriptedMockLLMClient(
        [
            json.dumps(outline_dict),
            json.dumps(foundation.model_dump(mode="json")),
            *[json.dumps(item) for item in materializations],
        ]
    )
    agent = ProgressivePlannerAgent(llm)

    plan = agent.run(
        context,
        enforce_article_contract=True,
        allowed_literature_citation_keys=["strobe_2007", "record_2015"],
    )

    assert isinstance(plan, AnalysisPlan)
    review = build_plan_scientific_review(context=context, plan=plan)
    assert review.approval_allowed is False
    finding = next(
        item
        for item in review.findings
        if item.code == "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
    )
    assert finding.severity == "blocker"
    assert finding.requires_user_authorization is True
    assert finding.remediation_route == "study_authority_change"
    for entry in build_variant_menu(context, model_variables=MODEL_VARIABLES):
        assert entry.unavailable_en in finding.message
        assert entry.unavailable_zh in finding.message


def test_small_cohort_empty_menu_names_cohort_size_prerequisite_in_en_and_zh() -> None:
    context = _context(n_stays=60, with_los=True, missing_cov_a=0)
    plan = _association_plan(
        robustness_specs=[
            RobustnessSpec(
                spec_id="complete_case",
                axis="missing",
                description="Refit the declared model on complete observations.",
                missing_override={
                    "strategy": "complete_case",
                    "variables": list(MODEL_VARIABLES),
                },
            )
        ]
    )

    review = build_plan_scientific_review(context=context, plan=plan)

    assert review.approval_allowed is False
    finding = next(
        item
        for item in review.findings
        if item.code == "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
    )
    menu = build_variant_menu(context, model_variables=MODEL_VARIABLES)
    assert all(not entry.available for entry in menu)
    for entry in menu:
        assert entry.unavailable_en in finding.message
        assert entry.unavailable_zh in finding.message


def test_unreadable_or_empty_robustness_specs_are_treated_as_not_independent() -> None:
    context = _context()
    unreadable_cases = [
        [],
        [
            RobustnessSpec(
                spec_id="placeholder_cohort",
                axis="cohort",
                description="Unpopulated cohort override placeholder.",
                cohort_override=CohortDefinition(name="placeholder_only"),
            )
        ],
        [
            RobustnessSpec(
                spec_id="incomplete_cc",
                axis="missing",
                description="Complete case without declared variables.",
                missing_override={"strategy": "complete_case"},
            )
        ],
        [
            RobustnessSpec(
                spec_id="alt_outcome",
                axis="outcome",
                description="Alternative outcome override.",
                outcome_override={"outcome": "other_flag"},
            )
        ],
    ]

    for specs in unreadable_cases:
        review = build_plan_scientific_review(
            context=context, plan=_association_plan(robustness_specs=specs)
        )
        assert review.approval_allowed is False
        assert any(
            item.code == "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
            and item.severity == "blocker"
            and item.requires_user_authorization is True
            for item in review.findings
        )


def test_non_empty_menu_or_independent_planner_variant_or_non_article_emits_no_finding() -> None:
    empty_context = _context()
    restating_spec = RobustnessSpec(
        spec_id="complete_case",
        axis="missing",
        description="Refit the declared model on complete observations.",
        missing_override={
            "strategy": "complete_case",
            "variables": list(MODEL_VARIABLES),
        },
    )
    baseline_plan = _association_plan(robustness_specs=[restating_spec])

    # Baseline: empty menu + non-independent Planner variant emits the blocker.
    baseline_review = build_plan_scientific_review(
        context=empty_context, plan=baseline_plan
    )
    assert any(
        item.code == "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
        for item in baseline_review.findings
    )

    # 1. Host menu non-empty (los_icu available with >= 100 stays) -> no finding.
    with_los_review = build_plan_scientific_review(
        context=_context(with_los=True, n_stays=200),
        plan=baseline_plan,
    )
    assert not any(
        item.code == "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
        for item in with_los_review.findings
    )

    # 2. Host menu non-empty (missing values on model variable) -> no finding.
    with_missing_review = build_plan_scientific_review(
        context=_context(missing_cov_a=12),
        plan=baseline_plan,
    )
    assert not any(
        item.code == "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
        for item in with_missing_review.findings
    )

    # 3. Empty menu, but Planner locked an independent restricted-cohort variant -> no finding.
    with cohort_concept_id_scope(("cov_a",)):
        independent_cohort_spec = RobustnessSpec(
            spec_id="exclude_low_cov_a",
            axis="cohort",
            description="Refit the declared model excluding low cov_a rows.",
            cohort_override=CohortDefinition(
                name="primary__exclude_low_cov_a",
                selection_mode="predicate_filtered",
                exclusion=(
                    ConceptPredicate(
                        concept_id="cov_a",
                        time_window=TimeWindow(
                            anchor="icu_admit",
                            start_offset_hours=0.0,
                            end_offset_hours=24.0,
                        ),
                        aggregation="max",
                        op="<",
                        value=25.0,
                    ),
                ),
            ),
        )
    independent_review = build_plan_scientific_review(
        context=empty_context,
        plan=_association_plan(robustness_specs=[independent_cohort_spec]),
    )
    assert not any(
        item.code == "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
        for item in independent_review.findings
    )

    # 4. Empty menu, but execution tier is first_result -> no finding.
    first_result_review = build_plan_scientific_review(
        context=empty_context,
        plan=_association_plan(
            robustness_specs=[restating_spec], execution_tier="first_result"
        ),
    )
    assert not any(
        item.code == "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
        for item in first_result_review.findings
    )

    # 5. Empty menu, but final plan family is descriptive -> no finding.
    descriptive_review = build_plan_scientific_review(
        context=empty_context,
        plan=_association_plan(
            robustness_specs=[], analysis_type="descriptive_epidemiology"
        ),
    )
    assert not any(
        item.code == "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"
        for item in descriptive_review.findings
    )
