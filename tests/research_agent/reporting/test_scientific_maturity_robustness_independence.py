"""Scientific maturity audit shares plan-stage variant independence (0.1.5 U7).

A no-op or primary-duplicating variant never counts as an independent axis in
the maturity audit.  When two supportable axes are declared and executed with
distinct estimates, neither ROBUSTNESS_AXES_TOO_NARROW nor
ROBUSTNESS_REPLAY_DUPLICATES_PRIMARY fires; when only one axis is genuinely
supported (even alongside a restating complete-case spec), the audit keeps
ROBUSTNESS_AXES_TOO_NARROW with its user-authorisation question.
"""

from __future__ import annotations

import json
from pathlib import Path

from easyicu.research_agent.agents import progressive_variant_fill
from easyicu.research_agent.agents.progressive_variant_fill import (
    fill_foundation_variants,
)
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.contracts.endpoint import EndpointSpec
from easyicu.research_agent.planning.cohort_contract import (
    CohortDefinition,
    ConceptPredicate,
    TimeWindow,
    cohort_concept_id_scope,
)
from easyicu.research_agent.planning.progressive_compiler import (
    compile_progressive_plan,
)
from easyicu.research_agent.planning.progressive_contract import (
    ProgressiveFoundationMaterialization,
    ProgressivePlanOutline,
    ProgressivePlanSkeleton,
)
from easyicu.research_agent.planning.robustness_contract import RobustnessSpec
from easyicu.research_agent.planning.robustness_variant_menu import EARLY_STAY_SPEC_ID
from easyicu.research_agent.reporting import scientific_maturity
from easyicu.research_agent.reporting.scientific_maturity import (
    _robustness_facts,
    build_scientific_maturity_audit,
)
from easyicu.research_agent.schema import (
    CohortDescriptor,
    ConceptDescriptor,
    MissingnessProfile,
    ResearchContext,
    UserPreferences,
    VariableRole,
)

MODEL_VARIABLES = ["marker_flag", "event_flag", "cov_a", "cov_b"]


def _context(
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
            description="Binary study outcome within the synthetic episode.",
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


def _compiled_plan(context: ResearchContext):
    source = {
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
        "robustness_intents": [
            {
                "spec_id": "complete_case",
                "axis": "missing",
                "description": "Refit the declared model on complete observations.",
                "missing_strategy": "complete_case",
                "complete_case_variables": list(MODEL_VARIABLES),
            }
        ],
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
    outline = ProgressivePlanOutline.model_validate(
        {
            "schema_version": "easyicu.progressive_plan_outline/1",
            "analysis_type": "association_study",
            "cohort_objective": "Retain the declared synthetic cohort.",
            "design_selection": {
                "schema_version": "easyicu.research_design_selection/1",
                "claim_ceiling": "analysis_only",
                "candidates": [
                    {
                        "design_id": "selected_primary",
                        "analysis_type": "association_study",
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
                        "cannot_prove": "Causal effects.",
                        "reviewable_plan": [
                            "Use the sealed cohort denominator.",
                            "Use marker_flag as the baseline exposure.",
                            "Evaluate event_flag as the binary outcome.",
                            "Adjust for cov_a and cov_b.",
                            "Audit missingness and robustness.",
                            "Report denominators and sensitivity estimates.",
                        ],
                        "disposition": "selected",
                        "decision_reason": "Answers the stated adjusted association question.",
                    },
                    {
                        "design_id": "rejected_crude",
                        "analysis_type": "association_study",
                        "estimand": "Unadjusted marker_flag contrast.",
                        "time_zero": "Start of the synthetic ICU stay.",
                        "observation_window": "Synthetic episode window.",
                        "primary_method": "Unadjusted comparison",
                        "required_variables": ["marker_flag", "event_flag"],
                        "assumptions": ["No confounding."],
                        "literature_citation_keys": [],
                        "novelty_positioning": "Comparator.",
                        "figure_role": "Crude contrast only.",
                        "supports": "Crude difference.",
                        "cannot_prove": "Adjusted association.",
                        "disposition": "rejected",
                        "decision_reason": "Ignores stated covariates.",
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
    return plan


def _write_panel(run_dir: Path, rows: list[dict]) -> None:
    (run_dir / "robustness_panel.json").write_text(
        json.dumps({"primary_spec_id": "primary", "rows": rows}),
        encoding="utf-8",
    )


def test_duplicate_complete_case_replay_reports_both_findings_and_zero_independent_axes(
    tmp_path: Path,
) -> None:
    # No los_icu and zero missing -> only candidate is a no-op complete-case replay.
    context = _context(n_stays=200, with_los=False, missing_cov_a=0)
    plan = _compiled_plan(context)
    _write_panel(
        tmp_path,
        [
            {
                "spec_id": "primary",
                "axis": "primary",
                "n": 200,
                "point_estimate": 1.50,
                "ci_low": 1.10,
                "ci_high": 2.05,
                "converged": True,
                "independent_variant": True,
            },
            {
                "spec_id": "complete_case",
                "axis": "missing",
                "n": 200,
                "point_estimate": 1.50,
                "ci_low": 1.10,
                "ci_high": 2.05,
                "converged": True,
                "independent_variant": False,
            },
        ],
    )

    audit = build_scientific_maturity_audit(
        context=context, plan=plan, run_dir=tmp_path
    )
    by_code = {finding.code: finding for finding in audit.findings}

    assert audit.facts["declared_axes"] == []
    assert audit.facts["all_variants_duplicate_primary"] is True
    assert "ROBUSTNESS_AXES_TOO_NARROW" in by_code
    assert by_code["ROBUSTNESS_AXES_TOO_NARROW"].requires_user_authorization is True
    assert by_code["ROBUSTNESS_AXES_TOO_NARROW"].authorization_question
    assert "ROBUSTNESS_REPLAY_DUPLICATES_PRIMARY" in by_code


def test_two_supportable_axes_clear_both_robustness_maturity_findings(
    tmp_path: Path,
) -> None:
    # Both los_icu (>= 100 stays) and missing cov_a are supported.
    context = _context(n_stays=200, with_los=True, missing_cov_a=16)
    plan = _compiled_plan(context)
    assert sorted(spec.axis for spec in plan.robustness_specs) == ["cohort", "missing"]
    assert {spec.spec_id for spec in plan.robustness_specs} == {
        "complete_case",
        EARLY_STAY_SPEC_ID,
    }

    _write_panel(
        tmp_path,
        [
            {
                "spec_id": "primary",
                "axis": "primary",
                "n": 200,
                "point_estimate": 1.50,
                "ci_low": 1.10,
                "ci_high": 2.05,
                "converged": True,
                "independent_variant": True,
            },
            {
                "spec_id": "complete_case",
                "axis": "missing",
                "n": 184,
                "point_estimate": 1.44,
                "ci_low": 1.04,
                "ci_high": 1.99,
                "converged": True,
                "independent_variant": True,
            },
            {
                "spec_id": EARLY_STAY_SPEC_ID,
                "axis": "cohort",
                "n": 172,
                "point_estimate": 1.62,
                "ci_low": 1.15,
                "ci_high": 2.28,
                "converged": True,
                "independent_variant": True,
            },
        ],
    )

    audit = build_scientific_maturity_audit(
        context=context, plan=plan, run_dir=tmp_path
    )
    codes = {finding.code for finding in audit.findings}

    assert audit.facts["declared_axes"] == ["cohort", "missing"]
    assert audit.facts["all_variants_duplicate_primary"] is False
    assert "ROBUSTNESS_AXES_TOO_NARROW" not in codes
    assert "ROBUSTNESS_REPLAY_DUPLICATES_PRIMARY" not in codes


def test_one_supportable_axis_keeps_axes_too_narrow_with_authorization_question(
    tmp_path: Path,
) -> None:
    # Only los_icu is supported; cov_a has zero missing values, so the Planner's
    # complete_case spec reproduces the primary and must not pad declared_axes to 2.
    context = _context(n_stays=200, with_los=True, missing_cov_a=0)
    plan = _compiled_plan(context)
    _write_panel(
        tmp_path,
        [
            {
                "spec_id": "primary",
                "axis": "primary",
                "n": 200,
                "point_estimate": 1.50,
                "ci_low": 1.10,
                "ci_high": 2.05,
                "converged": True,
                "independent_variant": True,
            },
            {
                "spec_id": "complete_case",
                "axis": "missing",
                "n": 200,
                "point_estimate": 1.50,
                "ci_low": 1.10,
                "ci_high": 2.05,
                "converged": True,
                "independent_variant": False,
            },
            {
                "spec_id": EARLY_STAY_SPEC_ID,
                "axis": "cohort",
                "n": 172,
                "point_estimate": 1.62,
                "ci_low": 1.15,
                "ci_high": 2.28,
                "converged": True,
                "independent_variant": True,
            },
        ],
    )

    audit = build_scientific_maturity_audit(
        context=context, plan=plan, run_dir=tmp_path
    )
    by_code = {finding.code: finding for finding in audit.findings}

    assert audit.facts["declared_axes"] == ["cohort"]
    assert audit.facts["all_variants_duplicate_primary"] is False
    assert "ROBUSTNESS_REPLAY_DUPLICATES_PRIMARY" not in by_code
    assert "ROBUSTNESS_AXES_TOO_NARROW" in by_code
    narrow = by_code["ROBUSTNESS_AXES_TOO_NARROW"]
    assert narrow.requires_user_authorization is True
    assert narrow.authorization_question


def test_plan_stage_and_maturity_stage_share_one_independence_owner(
    tmp_path: Path,
) -> None:
    # Single-owner identity: maturity imports directly from progressive_variant_fill.
    assert hasattr(scientific_maturity, "robustness_spec_is_independent")
    assert hasattr(progressive_variant_fill, "robustness_spec_is_independent")
    assert (
        scientific_maturity.robustness_spec_is_independent
        is progressive_variant_fill.robustness_spec_is_independent
    )
    assert (
        scientific_maturity.panel_row_duplicates_primary
        is progressive_variant_fill.panel_row_duplicates_primary
    )
    robustness_spec_is_independent = progressive_variant_fill.robustness_spec_is_independent
    panel_row_duplicates_primary = progressive_variant_fill.panel_row_duplicates_primary

    context = _context(n_stays=200, with_los=True, missing_cov_a=0)
    plan = _compiled_plan(context)
    primary_row = {
        "spec_id": "primary",
        "axis": "primary",
        "n": 200,
        "point_estimate": 1.50,
        "ci_low": 1.10,
        "ci_high": 2.05,
        "converged": True,
    }
    duplicate_row = {
        "spec_id": EARLY_STAY_SPEC_ID,
        "axis": "cohort",
        "n": 200,
        "point_estimate": 1.50,
        "ci_low": 1.10,
        "ci_high": 2.05,
        "converged": True,
        "independent_variant": True,
    }
    assert panel_row_duplicates_primary(duplicate_row, primary_row) is True
    cohort_spec = next(
        spec for spec in plan.robustness_specs if spec.spec_id == EARLY_STAY_SPEC_ID
    )
    # Empirically duplicating the primary revokes independence even on a cohort spec.
    assert (
        robustness_spec_is_independent(
            cohort_spec,
            context=context,
            plan=plan,
            panel_row=duplicate_row,
            primary_row=primary_row,
        )
        is False
    )

    # A cohort spec whose override equals the primary cohort is not independent either.
    with cohort_concept_id_scope(("cov_a",)):
        same_cohort = CohortDefinition(
            name="primary",
            selection_mode="predicate_filtered",
            exclusion=(
                ConceptPredicate(
                    concept_id="cov_a",
                    time_window=TimeWindow(
                        anchor="icu_admit",
                        start_offset_hours=0.0,
                        end_offset_hours=24.0,
                    ),
                    aggregation="first",
                    op="<",
                    value=25.0,
                ),
            ),
        )
        same_plan = plan.model_copy(
            update={
                "cohort": same_cohort,
                "robustness_specs": [
                    RobustnessSpec(
                        spec_id="same_cohort_variant",
                        axis="cohort",
                        description="Identical cohort exclusion as primary.",
                        cohort_override=same_cohort,
                    )
                ],
            }
        )
    assert (
        robustness_spec_is_independent(
            same_plan.robustness_specs[0], context=context, plan=same_plan
        )
        is False
    )
    facts = _robustness_facts(tmp_path, same_plan, context=context)
    assert facts["declared_axes"] == []
