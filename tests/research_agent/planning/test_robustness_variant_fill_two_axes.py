"""Host variant fill declares two distinct supportable axes and rejects no-op duplicates (0.1.5 U7).

When the data support two distinct executable robustness axes (restricted cohort
via ``los_icu`` and complete-case via missing model values), host variant fill
declares both instead of stopping at one.  A no-op complete-case intent on
zero-missing columns or a cohort exclusion already enforced by the primary
cohort is not counted independent, so the menu supplies another axis when
available and never pads with an unsupported variant when only one axis is
genuinely supported.
"""

from __future__ import annotations

import json

from easyicu.research_agent.agents import progressive_variant_fill
from easyicu.research_agent.agents.progressive_planner import (
    FAMILY_SPEC_STRATEGY,
    ProgressivePlannerAgent,
)
from easyicu.research_agent.agents.progressive_variant_fill import (
    fill_foundation_variants,
)
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.contracts.endpoint import EndpointSpec
from easyicu.research_agent.planning.family_spec import build_family_spec_request
from easyicu.research_agent.planning.progressive_compiler import (
    compile_progressive_plan,
    progressive_cohort_concept_ids,
)
from easyicu.research_agent.planning.progressive_contract import (
    ProgressiveCohortPredicate,
    ProgressiveFoundationMaterialization,
    ProgressivePlanOutline,
    ProgressivePlanSkeleton,
    ProgressivePredicateValue,
    ProgressiveRobustnessIntent,
)
from easyicu.research_agent.planning.robustness_variant_menu import (
    COMPLETE_CASE_SPEC_ID,
    EARLY_STAY_SPEC_ID,
)
from easyicu.research_agent.planning.scientific_review import (
    build_plan_scientific_review,
)
from easyicu.research_agent.planning.sensitivity_authority import (
    PrespecifiedSensitivitySpec,
)
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.schema import (
    CohortDescriptor,
    ConceptDescriptor,
    MissingnessProfile,
    ObservationSemantics,
    ResearchContext,
    TimeWindow,
    UserPreferences,
    VariableRole,
)

MODEL_VARIABLES = ["marker_flag", "event_flag", "cov_a", "cov_b"]


def _synthetic_context(
    *,
    n_stays: int = 200,
    with_los: bool = True,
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
                else MissingnessProfile(
                    fraction_missing=0.0,
                    n_missing=0,
                    n_total=n_stays,
                )
            ),
        ),
        ConceptDescriptor(
            name="cov_b",
            role=VariableRole.DEMOGRAPHIC,
            dtype="object",
            observed_domain={"n_unique": 2, "is_binary": False, "levels": ["L0", "L1"]},
            missingness=MissingnessProfile(
                fraction_missing=0.0,
                n_missing=0,
                n_total=n_stays,
            ),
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
            cohort_name="primary",
            database="synthetic",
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


def _complete_case_intent(spec_id: str = "complete_case") -> dict:
    return {
        "spec_id": spec_id,
        "axis": "missing",
        "description": "Refit the declared model on complete observations.",
        "missing_strategy": "complete_case",
        "complete_case_variables": list(MODEL_VARIABLES),
    }


def _cohort_intent(
    spec_id: str = "exclude_low_cov_a",
    *,
    concept_id: str = "cov_a",
    op: str = "<",
    threshold: float = 25.0,
) -> dict:
    return {
        "spec_id": spec_id,
        "axis": "cohort",
        "description": f"Refit the declared model excluding {concept_id} {op} {threshold}.",
        "missing_strategy": "none",
        "complete_case_variables": [],
        "cohort_exclusion": [
            {
                "concept_id": concept_id,
                "anchor": "icu_admission",
                "start_offset_hours": 0.0,
                "end_offset_hours": 24.0,
                "aggregation": "first",
                "op": op,
                "value": {"mode": "number", "number_value": float(threshold)},
            }
        ],
    }


def _skeleton_payload(
    *,
    intents: list[dict],
    cohort: dict | None = None,
) -> dict:
    return {
        "schema_version": "easyicu.progressive_plan_skeleton/1",
        "analysis_type": "association_study",
        "cohort": cohort
        or {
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


def _outline_and_foundation(
    source: dict,
) -> tuple[ProgressivePlanOutline, ProgressiveFoundationMaterialization]:
    outline = ProgressivePlanOutline.model_validate(
        {
            "schema_version": "easyicu.progressive_plan_outline/1",
            "analysis_type": source["analysis_type"],
            "cohort_objective": "Retain the declared synthetic cohort.",
            "design_selection": {
                "schema_version": "easyicu.research_design_selection/1",
                "claim_ceiling": "analysis_only",
                "candidates": [
                    {
                        "design_id": "selected_primary",
                        "analysis_type": source["analysis_type"],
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
                            "Audit missingness and robustness variants.",
                            "Report denominators and sensitivity estimates.",
                        ],
                        "disposition": "selected",
                        "decision_reason": "Answers the stated adjusted association question.",
                    },
                    {
                        "design_id": "rejected_crude",
                        "analysis_type": source["analysis_type"],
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
    )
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


def _compile_filled(source: dict, context: ResearchContext):
    outline, foundation = _outline_and_foundation(source)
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
    return filled, plan


def _landmark_family_context(*, n_stays: int = 200, missing_cov_a: int = 0) -> ResearchContext:
    return ResearchContext(
        research_question=(
            "Among adult ICU stays, how is marker_stage in the first 24 h "
            "associated with event_flag after a 24 h landmark?"
        ),
        cohort=CohortDescriptor(
            cohort_name="synthetic_landmark",
            database="synthetic",
            n_stays=n_stays,
            inclusion_criteria=["age range: 18 to *"],
            id_columns=["patient_stay_id"],
            outcome_columns=["event_flag", "los_icu"],
            requested_outcome_columns=["event_flag", "los_icu"],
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
        variables=[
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
                    fraction_missing=0.0,
                    n_missing=0,
                    n_total=n_stays,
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
            ConceptDescriptor(
                name="los_icu",
                description="ICU length of stay",
                role=VariableRole.OUTCOME,
                dtype="float64",
                unit="days",
                source_concept="los_icu",
            ),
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
                observed_domain={
                    "n_unique": 3,
                    "is_binary": False,
                    "levels": [0, 1, 2],
                },
            ),
            ConceptDescriptor(
                name="event_flag",
                description="In-hospital binary study outcome",
                role=VariableRole.OUTCOME,
                dtype="bool",
                source_concept="event_flag",
                observed_domain={
                    "n_unique": 2,
                    "is_binary": True,
                    "levels": [False, True],
                },
            ),
        ],
        time_windows=[
            TimeWindow(
                name="first_24h",
                anchor="icu_admission",
                start_hours=0.0,
                end_hours=24.0,
                rationale="Outer feature-materialization window bound by the host.",
            )
        ],
        primary_exposure="marker_stage",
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
                    execution_variables=("marker_stage", "cov_a", "cov_b", "event_flag"),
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


def _run_landmark_family_plan(context: ResearchContext):
    allowed_citations = (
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
        allowed_literature_citation_keys=allowed_citations,
        direct_comparator_literature_keys=direct,
        comparison_literature_keys=direct,
        required_primary_cohort_selection_mode="all_input_rows",
        planning_contract_context="",
        cohort_concept_ids=progressive_cohort_concept_ids(context, roster),
    )
    labels = {
        "marker_stage": "Marker stage in the first 24 h",
        "event_flag": "In-hospital binary study outcome",
        "event_time_hours": "Time of in-hospital event (hours)",
        "followup_time_hours": "In-hospital follow-up time (hours)",
        "los_icu": "ICU length of stay (days)",
        "cov_a": "Baseline continuous covariate A",
        "cov_b": "Baseline binary covariate B",
    }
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
            {"key": key, "value": labels.get(key, f"Label for {key}")}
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
    llm = ScriptedMockLLMClient([json.dumps(spec_payload)])
    agent = ProgressivePlannerAgent(llm)
    result = agent.run_attempt(
        context,
        planner_strategy=FAMILY_SPEC_STRATEGY,
        allowed_literature_citation_keys=allowed_citations,
        direct_comparator_literature_keys=direct,
        comparison_literature_keys=direct,
        enforce_article_contract=True,
        article_contract_context=context,
        planning_contract_context="",
        required_primary_cohort_selection_mode="all_input_rows",
    )
    return result.output


def test_noop_complete_case_on_zero_missing_is_not_independent_and_menu_supplies_cohort_axis() -> None:
    context = _synthetic_context(n_stays=200, with_los=True, missing_cov_a=0)
    cc_intent = ProgressiveRobustnessIntent.model_validate(_complete_case_intent())

    source = _skeleton_payload(intents=[_complete_case_intent()])
    filled, plan = _compile_filled(source, context)

    spec_ids = [item.spec_id for item in filled.foundation.robustness_intents]
    assert EARLY_STAY_SPEC_ID in spec_ids
    assert COMPLETE_CASE_SPEC_ID not in spec_ids

    assert hasattr(progressive_variant_fill, "variant_intent_is_independent")
    assert hasattr(progressive_variant_fill, "robustness_spec_is_independent")
    variant_intent_is_independent = progressive_variant_fill.variant_intent_is_independent
    robustness_spec_is_independent = progressive_variant_fill.robustness_spec_is_independent

    assert (
        variant_intent_is_independent(
            cc_intent, context, model_variables=MODEL_VARIABLES
        )
        is False
    )

    specs_by_id = {spec.spec_id: spec for spec in plan.robustness_specs}
    assert (
        robustness_spec_is_independent(
            specs_by_id["complete_case"], context=context, plan=plan
        )
        is False
    )
    assert (
        robustness_spec_is_independent(
            specs_by_id[EARLY_STAY_SPEC_ID], context=context, plan=plan
        )
        is True
    )

    # A cohort exclusion already enforced by the primary cohort duplicates the primary too.
    primary_with_los_bound = {
        "name": "primary",
        "selection_mode": "predicate_filtered",
        "inclusion": [
            {
                "concept_id": "los_icu",
                "anchor": "icu_admission",
                "start_offset_hours": 0.0,
                "end_offset_hours": 24.0,
                "aggregation": "first",
                "op": ">",
                "value": {"mode": "number", "number_value": 24.0},
            }
        ],
        "exclusion": [],
    }
    bound_source = _skeleton_payload(
        intents=[_complete_case_intent()],
        cohort=primary_with_los_bound,
    )
    bound_outline, bound_foundation = _outline_and_foundation(bound_source)
    early_stay_intent = ProgressiveRobustnessIntent(
        spec_id=EARLY_STAY_SPEC_ID,
        axis="cohort",
        description="Refit after excluding stays shorter than 24 hours.",
        cohort_exclusion=[
            ProgressiveCohortPredicate(
                concept_id="los_icu",
                anchor="icu_admission",
                start_offset_hours=0.0,
                end_offset_hours=24.0,
                aggregation="first",
                op="<=",
                value=ProgressivePredicateValue(mode="number", number_value=24.0),
            )
        ],
    )
    assert (
        variant_intent_is_independent(
            early_stay_intent,
            context,
            model_variables=MODEL_VARIABLES,
            base_cohort=bound_foundation.foundation.cohort,
        )
        is False
    )
    bound_filled = fill_foundation_variants(
        bound_foundation, context=context, outline=bound_outline
    )
    assert bound_filled == bound_foundation


def test_two_supportable_axes_declares_both_in_progressive_and_family_spec_plans() -> None:
    context = _synthetic_context(n_stays=200, with_los=True, missing_cov_a=16)

    # 1. Planner locked only an independent complete-case intent -> host adds cohort axis.
    source_cc_only = _skeleton_payload(intents=[_complete_case_intent()])
    filled_cc, plan_cc = _compile_filled(source_cc_only, context)
    assert [item.spec_id for item in filled_cc.foundation.robustness_intents] == [
        "complete_case",
        EARLY_STAY_SPEC_ID,
    ]
    robustness_spec_is_independent = progressive_variant_fill.robustness_spec_is_independent
    independent_axes_cc = sorted(
        {
            spec.axis
            for spec in plan_cc.robustness_specs
            if robustness_spec_is_independent(spec, context=context, plan=plan_cc)
        }
    )
    assert independent_axes_cc == ["cohort", "missing"]

    # Idempotent: filling again adds nothing more.
    outline_cc, _ = _outline_and_foundation(source_cc_only)
    assert (
        fill_foundation_variants(filled_cc, context=context, outline=outline_cc)
        == filled_cc
    )

    # 2. Planner locked only an independent cohort intent -> host adds missing axis,
    #    not a redundant second cohort entry.
    source_cohort_only = _skeleton_payload(intents=[_cohort_intent()])
    filled_cohort, plan_cohort = _compile_filled(source_cohort_only, context)
    assert [item.spec_id for item in filled_cohort.foundation.robustness_intents] == [
        "exclude_low_cov_a",
        COMPLETE_CASE_SPEC_ID,
    ]
    independent_axes_cohort = sorted(
        {
            spec.axis
            for spec in plan_cohort.robustness_specs
            if robustness_spec_is_independent(spec, context=context, plan=plan_cohort)
        }
    )
    assert independent_axes_cohort == ["cohort", "missing"]

    # 3. Family-spec landmark association planner also invokes variant fill:
    #    with two supportable axes (missing cov_a + los_icu >= 100 stays), final
    #    plan declares both axes and never pulls conditional event times into complete-case.
    family_ctx = _landmark_family_context(n_stays=200, missing_cov_a=16)
    family_plan = _run_landmark_family_plan(family_ctx)
    family_spec_ids = [spec.spec_id for spec in family_plan.robustness_specs]
    assert "complete_case_primary_covariates" in family_spec_ids
    assert EARLY_STAY_SPEC_ID in family_spec_ids
    family_axes = sorted(
        {
            spec.axis
            for spec in family_plan.robustness_specs
            if robustness_spec_is_independent(
                spec, context=family_ctx, plan=family_plan
            )
        }
    )
    assert family_axes == ["cohort", "missing"]


def test_family_spec_with_zero_missing_supplies_cohort_axis_and_does_not_count_conditional_event_time() -> None:
    # Even though event_time_hours is missing on survivors, it is a conditional
    # event time (not applicable when event_flag=False), so complete_case_primary_covariates
    # has zero missingness on model variables and is NOT independent; family_spec_planner
    # must supply the cohort axis from the host menu.
    family_ctx = _landmark_family_context(n_stays=200, missing_cov_a=0)
    family_plan = _run_landmark_family_plan(family_ctx)

    specs_by_id = {spec.spec_id: spec for spec in family_plan.robustness_specs}
    assert EARLY_STAY_SPEC_ID in specs_by_id
    assert COMPLETE_CASE_SPEC_ID not in specs_by_id
    robustness_spec_is_independent = progressive_variant_fill.robustness_spec_is_independent
    assert (
        robustness_spec_is_independent(
            specs_by_id["complete_case_primary_covariates"],
            context=family_ctx,
            plan=family_plan,
        )
        is False
    )
    assert (
        robustness_spec_is_independent(
            specs_by_id[EARLY_STAY_SPEC_ID],
            context=family_ctx,
            plan=family_plan,
        )
        is True
    )


def test_one_supportable_axis_does_not_pad_and_keeps_narrow_review_finding() -> None:
    context = _synthetic_context(n_stays=200, with_los=True, missing_cov_a=0)
    source = _skeleton_payload(intents=[_complete_case_intent()])
    filled, plan = _compile_filled(source, context)

    # Only cohort is supportable; no second unsupported variant is invented.
    assert [item.spec_id for item in filled.foundation.robustness_intents] == [
        "complete_case",
        EARLY_STAY_SPEC_ID,
    ]
    assert hasattr(progressive_variant_fill, "robustness_spec_is_independent")
    robustness_spec_is_independent = progressive_variant_fill.robustness_spec_is_independent
    independent_axes = sorted(
        {
            spec.axis
            for spec in plan.robustness_specs
            if robustness_spec_is_independent(spec, context=context, plan=plan)
        }
    )
    assert independent_axes == ["cohort"]

    review = build_plan_scientific_review(context=context, plan=plan)
    codes = {finding.code for finding in review.findings}
    assert "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE" not in codes
    assert "ROBUSTNESS_AXES_TOO_NARROW" in codes
    assert progressive_variant_fill.MIN_INDEPENDENT_ROBUSTNESS_AXES == 2
