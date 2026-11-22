"""U38: Landmark-categorical plan review blockers and runtime-owner closure.

Verifies on synthetic fixtures (no private data, no benchmark strings):
1. Why ``PRIMARY_POPULATION_EXECUTION_OWNER_MISSING`` and
   ``POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED`` fire on an unbound
   descriptive+association post-baseline plan (genuine runtime-binding gates in
   ``scientific_review.py``, never relaxed).
2. Compiling that plan through ``compile_agent_plan_configuration`` and binding
   the resulting 24h landmark runtime via ``compile_web_scientific_runtime_projection``
   (even when a stale unmaterializable window grouping from the prior candidate
   exists on the derived exposure) yields a signed
   ``LandmarkCategoricalAssociationRuntimeAuthority`` whose ``bind_plan`` closes
   BOTH blockers on the ``build_landmark_categorical_skeleton`` plan.
3. When the primary outcome has no landmark follow-up axis, the review blockers
   route to a typed forward card (``landmark_unavailable`` -> descriptive-only or
   in-hospital-death alternative), never a dead end.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from easyicu.research_agent.authority.current_case_scientific_runtime import (
    LandmarkCategoricalAssociationRuntimeAuthority,
    load_current_case_scientific_runtime_authority,
)
from easyicu.research_agent.contracts.dependence import PlannedDependenceRequirement
from easyicu.research_agent.contracts.exposure_group_rules import (
    EXPOSURE_GROUP_ORDINAL_TRANSFORM_ID,
    GroupContrast,
    PlannedGroupColumn,
)
from easyicu.research_agent.orchestration.exposure_grouping_phase import (
    PlanningRunGroupings,
)
from easyicu.research_agent.planning.exposure_group_compile import (
    CandidateExposureGroupings,
)
from easyicu.research_agent.planning.family_spec import (
    FamilyPlanSpec,
    build_family_spec_request,
    build_landmark_categorical_skeleton,
)
from easyicu.research_agent.planning.progressive_compiler import (
    compile_progressive_plan,
)
from easyicu.research_agent.planning.progressive_resume import (
    assemble_progressive_skeleton,
)
from easyicu.research_agent.planning.scientific_review import (
    build_plan_scientific_review,
)
from easyicu.research_agent.planning.sensitivity_authority import (
    PrespecifiedSensitivitySpec,
    normalize_prespecified_sensitivities,
)
from easyicu.research_agent.contracts.model_terms import (
    ModelTermSpec,
    PlannedModelRequirement,
)
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ConceptDescriptor,
    ResearchContext,
    UserPreferences,
)
from easyicu.webserver import scientific_runtime_projection
from easyicu.webserver.pi_copilot import plan_decisions
from easyicu.webserver.scientific_runtime_projection import (
    compile_web_scientific_runtime_projection,
)

_SHA = "b" * 64
_DEPENDENCE = PlannedDependenceRequirement(
    group_source="patient_stay_id",
    group_derivation="prefix_before_delimiter",
    delimiter=":s",
)


def _stale_derived_groupings() -> PlanningRunGroupings:
    derivation = {
        "concept": "aki_stage_strict",
        "window": {"start_hours": 0.0, "end_hours": 24.0},
        "scale": "ordinal",
        "groups": [
            {"id": "g1", "rule": {"summary": "max", "op": "<", "value": 1.0, "unit": None}},
            {"id": "g3", "rule": {"summary": "max", "op": ">=", "value": 3.0, "unit": None}},
            {"id": "g2", "rule": "otherwise"},
        ],
        "unmeasured": "exclude",
        "source_columns": {"max": "aki_stage_strict_max"},
    }
    candidate = CandidateExposureGroupings.model_validate(
        {
            "record_sha256": _SHA,
            "stated": {
                "groupings": [
                    {
                        "id": "x1",
                        "concept": "aki_stage_strict",
                        "window": {"start_hours": 0.0, "end_hours": 24.0},
                        "scale": "ordinal",
                        "groups": [
                            {
                                "id": "g1",
                                "label": "Stage 0",
                                "rule": {
                                    "summary": "max",
                                    "op": "<",
                                    "value": 1.0,
                                    "unit": None,
                                },
                            },
                            {
                                "id": "g3",
                                "label": "Stage 3",
                                "rule": {
                                    "summary": "max",
                                    "op": ">=",
                                    "value": 3.0,
                                    "unit": None,
                                },
                            },
                            {"id": "g2", "label": "Stage 1-2", "rule": "otherwise"},
                        ],
                        "unmeasured": {"handling": "exclude"},
                        "reference": None,
                        "contrast": None,
                        "quote": "Synthetic 24h kidney stage bands",
                        "source": "question",
                    }
                ]
            },
            "derivations": {"x1": _SHA},
        }
    )
    col = PlannedGroupColumn(
        variable="aki_stage_strict_group_x1",
        transform=EXPOSURE_GROUP_ORDINAL_TRANSFORM_ID,
        levels=3,
        concept="aki_stage_strict",
        window=(0.0, 24.0),
        description="Synthetic stale grouping of aki_stage_strict",
        contrast=GroupContrast(
            variable="aki_stage_strict_group_x1", reference=1, contrast=3
        ),
        labels=None,
        groupings_record_sha256=_SHA,
        parameters=derivation,
    )
    return PlanningRunGroupings(
        candidate=candidate,
        variables=("aki_stage_strict_group_x1",),
        concepts=("aki_stage_strict",),
        columns=(col,),
    )


def _synthetic_context(
    *,
    sensitivity_specs: list[dict[str, Any]],
    outcome: str = "death",
) -> ResearchContext:
    variables = [
        ConceptDescriptor(
            name="patient_stay_id", role="id", dtype="string", source_concept="patient_stay_id"
        ),
        ConceptDescriptor(
            name="aki_stage_strict",
            role="ordinal_score",
            dtype="float64",
            source_concept="aki_stage_strict",
            observed_domain={"levels": ["0", "1", "2", "3"], "n_unique": 4, "is_binary": False},
        ),
        ConceptDescriptor(
            name="death",
            role="outcome",
            dtype="int64",
            source_concept="death",
            observed_domain={"levels": ["0", "1"], "n_unique": 2, "is_binary": True},
        ),
        ConceptDescriptor(name="los_icu", role="outcome", dtype="float64", source_concept="los_icu"),
        ConceptDescriptor(
            name="death_time_hours",
            role="time",
            dtype="float64",
            source_concept="death_time",
            unit="hours",
        ),
        ConceptDescriptor(
            name="hospital_followup_time_hours",
            role="time",
            dtype="float64",
            source_concept="los_hosp",
            unit="hours",
        ),
        ConceptDescriptor(name="age", role="demographic", dtype="float64", source_concept="age"),
        ConceptDescriptor(
            name="sex",
            role="demographic",
            dtype="string",
            source_concept="sex",
            observed_domain={"levels": ["Female", "Male"], "n_unique": 2, "is_binary": True},
        ),
    ]
    constraints = {
        "materialization_window": {
            "role": "outer_observation_window",
            "anchor": "icu_admission",
            "hours": 24,
        },
        "analysis_design": {
            "analysis_family": "association_study",
            "analysis_unit": "icu_stay",
            "variance_estimator": "cluster_robust",
            "cluster_unit": "patient",
        },
        "cohort": {"exclude_readmissions": False},
        "patient_grouping": {
            "output_identity_column": "patient_stay_id",
            "delimiter": ":s",
        },
    }
    return ResearchContext(
        research_question=(
            "Among synthetic ICU patients, what is the association between first-24h "
            "derived kidney injury stage and ICU length of stay and in-hospital death?"
        ),
        cohort=CohortDescriptor(
            cohort_name="synthetic_icu",
            database="miiv",
            n_stays=120,
            id_columns=["patient_stay_id"],
            outcome_columns=["death", "los_icu"],
            provenance={
                "replacement_row_identity": {
                    "output_identity_column": "patient_stay_id",
                    "patient_group_derivation": {
                        "algorithm": "prefix_before_:s",
                        "delimiter": ":s",
                    },
                    "mapping_file_sha256": _SHA,
                }
            },
        ),
        variables=variables,
        primary_exposure="aki_stage_strict",
        target_outcome=outcome,
        user_preferences=UserPreferences(
            covariate_selection="exact",
            covariates=["age", "sex"],
            covariate_operationalizations={"age": "age", "sex": "sex"},
            sensitivity_specs=sensitivity_specs,
            data_constraints=json.dumps(constraints),
        ),
    )


def _unbound_post_baseline_plan(*, outcome: str = "death") -> AnalysisPlan:
    return AnalysisPlan(
        research_question=(
            "Among synthetic ICU patients, what is the association between first-24h "
            "derived kidney injury stage and ICU length of stay and in-hospital death?"
        ),
        analysis_type="association_study",
        design_selection={
            "schema_version": "easyicu.research_design_selection/1",
            "claim_ceiling": "analysis_only",
            "candidates": [
                {
                    "design_id": "landmark_clustered_association",
                    "analysis_type": "association_study",
                    "disposition": "selected",
                    "time_zero": "24 hours after ICU admission",
                    "observation_window": "icu_admission[0,24]h",
                    "primary_method": "Adjusted landmark association model with patient clustering",
                    "estimand": "Adjusted association of 24h stage with outcomes after landmark",
                    "required_variables": [
                        "aki_stage_strict",
                        outcome,
                        "age",
                        "sex",
                        "patient_stay_id",
                    ],
                    "assumptions": ["Landmark survival at 24h defines eligible risk set."],
                    "supports": "Observational association after 24h.",
                    "cannot_prove": "Does not establish causality.",
                    "decision_reason": "Aligns post-baseline 24h exposure before outcome follow-up.",
                    "figure_role": "Absolute risk context plus primary adjusted forest plot.",
                    "novelty_positioning": "Synthetic verification fixture.",
                    "reviewable_plan": ["Build 24h landmark cohort and fit adjusted model."],
                },
                {
                    "design_id": "naive_fullstay_association",
                    "analysis_type": "association_study",
                    "disposition": "rejected",
                    "time_zero": "ICU admission",
                    "observation_window": "icu_admission[0,24]h",
                    "primary_method": "Naive full-stay association model",
                    "estimand": "Unaligned full-stay association",
                    "required_variables": ["aki_stage_strict", outcome, "age", "sex"],
                    "assumptions": ["No early events during exposure window."],
                    "supports": "Naive benchmark comparison.",
                    "cannot_prove": "Subject to immortal time bias.",
                    "decision_reason": "Rejected because exposure is classified after admission.",
                    "figure_role": "Not displayed as primary.",
                    "novelty_positioning": "Rejected comparator.",
                },
            ],
        },
        steps=[
            AnalysisStep(
                step_id="cohort_definition",
                planned_analysis_role="auxiliary",
                method="cohort_definition_and_attrition",
                intent="Define synthetic ICU analysis cohort.",
                inputs=["patient_stay_id", "aki_stage_strict", outcome, "age", "sex"],
                expected_outputs=["artifact:analysis_cohort", "table:cohort_flow"],
            ),
            AnalysisStep(
                step_id="primary_adjusted_association",
                planned_analysis_role="primary",
                method="adjusted_association_models",
                intent="Estimate adjusted association between 24h stage and outcome.",
                inputs=["artifact:analysis_cohort", "aki_stage_strict", outcome, "age", "sex"],
                expected_outputs=["table:adjusted_association_estimates"],
                model_requirements=[
                    PlannedModelRequirement(
                        requirement_id="primary_model",
                        analysis_role="primary",
                        analysis_set="source_aware",
                        method_family=(
                            "statsmodels_logit_mle"
                            if outcome == "death"
                            else "statsmodels_ols"
                        ),
                        exposure_source="aki_stage_strict",
                        exposure_levels=["0", "1", "2", "3"],
                        exposure_reference_level="0",
                        primary_contrast_level="3",
                        outcome=outcome,
                        outcome_type="binary" if outcome == "death" else "continuous",
                        covariates=["age", "sex"],
                        covariate_rationales={
                            "age": "Baseline demographic confounder measured at ICU admission.",
                            "sex": "Baseline demographic confounder measured at ICU admission.",
                        },
                        covariate_temporal_roles={
                            "age": "baseline_static",
                            "sex": "baseline_static",
                        },
                        dependence=_DEPENDENCE,
                        model_terms=[
                            ModelTermSpec(
                                name="aki_stage_strict",
                                role="exposure",
                                coding="categorical",
                                levels=["0", "1", "2", "3"],
                                reference_level="0",
                                transform="treatment_contrast",
                            ),
                            ModelTermSpec(
                                name="age",
                                role="covariate",
                                coding="continuous",
                                transform="identity",
                            ),
                            ModelTermSpec(
                                name="sex",
                                role="covariate",
                                coding="binary",
                                levels=["Female", "Male"],
                                reference_level="Female",
                                transform="treatment_contrast",
                            ),
                        ],
                    )
                ],
            ),
            AnalysisStep(
                step_id="absolute_risk_context",
                planned_analysis_role="secondary",
                method="primary_population_absolute_risk_context",
                population_scope="primary_model",
                intent="Report absolute risk in the primary model population.",
                inputs=[
                    "aki_stage_strict",
                    outcome,
                    "artifact:analysis_cohort",
                    "table:adjusted_association_estimates",
                ],
                expected_outputs=["table:absolute_risk_context"],
            ),
        ],
    )


def test_landmark_categorical_review_blockers_close_after_compile_and_runtime_binding(
    tmp_path: Path,
) -> None:
    """Unbound plan triggers both runtime_capability blockers; compiled landmark closes both."""

    # Step 1: Unbound plan triggers both genuine runtime_capability blockers.
    unbound_context = _synthetic_context(sensitivity_specs=[])
    unbound_plan = _unbound_post_baseline_plan(outcome="death")
    unbound_review = build_plan_scientific_review(
        context=unbound_context, plan=unbound_plan
    )
    unbound_by_code = {f.code: f for f in unbound_review.findings}
    assert not unbound_review.approval_allowed
    assert "PRIMARY_POPULATION_EXECUTION_OWNER_MISSING" in unbound_by_code
    assert "POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED" in unbound_by_code
    assert unbound_by_code["PRIMARY_POPULATION_EXECUTION_OWNER_MISSING"].remediation_route == "runtime_capability"
    assert unbound_by_code["POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED"].remediation_route == "runtime_capability"

    # Step 2: Host compiler compiles both runtime_capability findings into 24h landmark config.
    base_study = {
        "id": "study-u38-review",
        "revision": 1,
        "question": unbound_context.research_question,
        "time_window": {"hours": 24, "start_hours": 0, "end_hours": 24},
        "data_source": {"database": "miiv", "path": "/synthetic"},
    }
    compiled = plan_decisions.compile_agent_plan_configuration(
        study=base_study,
        agent_plan=unbound_plan.model_dump(mode="json"),
        runtime_finding_codes=[
            "PRIMARY_POPULATION_EXECUTION_OWNER_MISSING",
            "POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED",
        ],
        patient_cluster_available=True,
    )
    compiled_study = {**base_study, **compiled.patch}
    compiled_specs = normalize_prespecified_sensitivities(
        compiled_study["sensitivity_specs"]
    )

    # Step 3: Single-owner column spec builds the universe; runtime projection succeeds even
    # with the stale _max grouping from run0 (this step fails before our U38 fix).
    col_spec = scientific_runtime_projection.landmark_runtime_column_spec(
        study=compiled_study,
        sensitivity_specs=compiled_specs,
        primary_exposure="aki_stage_strict",
        primary_exposure_source="aki_stage_strict",
        target_outcome="death",
        declared_covariates=("age", "sex"),
        covariate_operationalizations={"age": "age", "sex": "sex"},
        dependence=_DEPENDENCE,
        exposure_groupings=_stale_derived_groupings(),
    )
    assert col_spec is not None
    n = 80
    rng = np.random.default_rng(20261123)
    universe = tmp_path / "compiled_landmark.parquet"
    pd.DataFrame(
        {
            "stay_id": np.arange(1, n + 1, dtype="int64"),
            "patient_stay_id": [f"p{(i % 40) + 1}:s{i + 1}" for i in range(n)],
            "aki_stage_strict": np.tile([0.0, 1.0, 2.0, 3.0], n // 4),
            "death": rng.binomial(1, 0.25, size=n).astype("int64"),
            "los_icu": rng.uniform(0.5, 10.0, size=n),
            "death_time_hours": np.where(np.arange(n) % 4 == 0, 48.0, np.nan),
            "hospital_followup_time_hours": np.full(n, 96.0, dtype="float64"),
            "age": rng.uniform(40.0, 80.0, size=n),
            "sex": rng.choice(["Female", "Male"], size=n),
        }
    ).to_parquet(universe, index=False)

    projection = compile_web_scientific_runtime_projection(
        study=compiled_study,
        sensitivity_specs=compiled_specs,
        primary_exposure="aki_stage_strict",
        primary_exposure_source="aki_stage_strict",
        target_outcome="death",
        declared_covariates=("age", "sex"),
        covariate_operationalizations={"age": "age", "sex": "sex"},
        target_is_event_status=True,
        dependence=_DEPENDENCE,
        exposure_groupings=_stale_derived_groupings(),
        universe_path=universe,
        scientific_configuration_sha256=_SHA,
    )
    authority = load_current_case_scientific_runtime_authority(projection.authority)
    assert isinstance(authority, LandmarkCategoricalAssociationRuntimeAuthority)

    # Step 4: Landmark-categorical template skeleton + bind_plan closes BOTH blockers.
    bound_context = _synthetic_context(
        sensitivity_specs=compiled_study["sensitivity_specs"],
    )
    request = build_family_spec_request(
        bound_context,
        analysis_types=("association_study",),
        variable_roster=[v.name for v in bound_context.variables],
        allowed_literature_citation_keys=(),
    )
    spec = FamilyPlanSpec(
        family_id=request.family_id,
        request_sha256=request.request_sha256,
        adjustment_set=[],
        reader_display_labels=[
            {"key": name, "value": f"Synthetic {name.replace('_', ' ')}"}
            for name in request.variable_roster
            if name != request.identity_column
        ],
        comparator_applications=[],
        roster_decision_note="Retain the compiled exact baseline adjustment roster.",
    )
    draft = build_landmark_categorical_skeleton(request, spec)
    skeleton = assemble_progressive_skeleton(
        outline=draft.outline,
        foundation=draft.foundation.foundation,
        steps=[item.step for item in draft.materializations],
    )
    compiled_plan, _receipt = compile_progressive_plan(
        skeleton=skeleton,
        context=bound_context,
    )
    bound_plan = authority.bind_plan(compiled_plan)
    bound_review = build_plan_scientific_review(
        context=bound_context,
        plan=bound_plan,
    )
    bound_codes = {f.code for f in bound_review.findings}
    assert "PRIMARY_POPULATION_EXECUTION_OWNER_MISSING" not in bound_codes
    assert "POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED" not in bound_codes

    # Step 5: Non-landmark primary outcome produces a typed forward card, never a dead end.
    los_plan = _unbound_post_baseline_plan(outcome="los_icu").model_dump(mode="json")
    assert not plan_decisions.agent_plan_configuration_available(
        study=base_study,
        agent_plan=los_plan,
        runtime_finding_codes=[
            "PRIMARY_POPULATION_EXECUTION_OWNER_MISSING",
            "POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED",
        ],
    )
    forward_card = plan_decisions.landmark_unavailable_timing_question(
        base_study,
        los_plan,
        [
            "PRIMARY_POPULATION_EXECUTION_OWNER_MISSING",
            "POST_BASELINE_EXPOSURE_TIMING_NOT_CLOSED",
        ],
    )
    assert forward_card is not None
    assert forward_card["researcher_choice"] == "landmark_unavailable"
    assert "descriptive_only" in forward_card["decision_context"]["available_options"]
    assert "use_in_hospital_death" in forward_card["decision_context"]["alternatives"]
