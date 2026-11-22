"""U38: Single-owner landmark required-column roster and missing-column receipt projection.

All fixtures are synthetic (no private data, no benchmark strings):
- Verifies that one owner (``landmark_runtime_column_spec`` + per-family required
  column helpers) drives both the materialization/planning roster and
  ``compile_web_scientific_runtime_projection`` across all four landmark families:
  ``landmark_categorical`` (ungrouped, derived, grouped, alternate-exposure grid),
  ``landmark_spline``, ``landmark_survival``, and ``landmark_continuous_survival``.
- Verifies that a host-derived categorical exposure with a stale window-aggregated
  grouping (``<derived>_max``) does not hijack the projection onto an
  unmaterializable column, while an explicit request for the grouped column still
  fails closed naming the absent column.
- Verifies that absent runtime columns are recorded in ``typed_failure``,
  ``research_pipeline_failure.json`` (``details.missing_columns``), and
  ``quality_gate.json`` (``gate.detail`` + ``next_actions``), projected by
  ``gate_detail_projection``, and pass browser disclosure scanning.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from easyicu.concept.metadata_projection import ConceptColumnRole
from easyicu.research_agent.acquisition import catalog as catalog_owner
from easyicu.research_agent.acquisition.catalog import AvailableCatalog, CatalogConcept
from easyicu.research_agent.authority.current_case_scientific_runtime import (
    LandmarkCategoricalAssociationRuntimeAuthority,
    LandmarkSplineRuntimeAuthority,
    LandmarkSurvivalRuntimeAuthority,
    load_current_case_scientific_runtime_authority,
)
from easyicu.research_agent.authority.landmark_continuous_survival_runtime import (
    LandmarkContinuousSurvivalRuntimeAuthority,
)
from easyicu.research_agent.contracts.dependence import PlannedDependenceRequirement
from easyicu.research_agent.contracts.exposure_group_rules import (
    EXPOSURE_GROUP_ORDINAL_TRANSFORM_ID,
    GroupContrast,
    PlannedGroupColumn,
)
from easyicu.research_agent.contracts.host_derivations import (
    STRICT_KDIGO_DERIVATION_ID,
    host_derivation,
)
from easyicu.research_agent.orchestration.exposure_grouping_phase import (
    PlanningRunGroupings,
)
from easyicu.research_agent.planning.exposure_group_compile import (
    CandidateExposureGroupings,
)
from easyicu.research_agent.planning.sensitivity_authority import (
    PrespecifiedSensitivitySpec,
)
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.webserver import (
    agent_pipeline_runs,
    landmark_continuous_survival_runtime_projection,
    landmark_survival_runtime_projection,
    provider_adapter,
    research_plan_revision,
    run_artifact_disclosure,
    scientific_runtime_projection,
)
from easyicu.webserver.pi_copilot import projections
from easyicu.webserver.research_pipeline_run_errors import ResearchPipelineRunError
from easyicu.webserver.scientific_runtime_projection import (
    WebScientificRuntimeProjectionError,
    compile_web_scientific_runtime_projection,
)
from tests.support.typed_export import typed_export


_SHA = "a" * 64
_STRICT_SOURCES = host_derivation(STRICT_KDIGO_DERIVATION_ID).source_concepts
_DEPENDENCE = PlannedDependenceRequirement(
    group_source="patient_stay_id",
    group_derivation="prefix_before_delimiter",
    delimiter=":s",
)


def _landmark_spec(
    *,
    event_time: str | None = "death_time_hours",
    duration: str = "hospital_followup_time_hours",
    duration_unit: str = "hours",
    spec_id: str = "landmark_24h",
) -> PrespecifiedSensitivitySpec:
    payload: dict[str, Any] = {
        "spec_id": spec_id,
        "axis": "timing",
        "strategy": "landmark",
        "landmark_hours": 24,
        "require_alive_at_landmark": True,
        "exclude_negative_event_times": True,
        "observation_duration_variable": duration,
        "observation_duration_unit": duration_unit,
    }
    if event_time is not None:
        payload["event_time_variable"] = event_time
        payload["execution_variables"] = [event_time, duration]
    else:
        payload["execution_variables"] = [duration]
    return PrespecifiedSensitivitySpec.model_validate(payload)


def _synthetic_grouping(
    *,
    concept: str,
    variable: str,
    read_column: str,
) -> PlanningRunGroupings:
    derivation = {
        "concept": concept,
        "window": {"start_hours": 0.0, "end_hours": 24.0},
        "scale": "ordinal",
        "groups": [
            {"id": "g1", "rule": {"summary": "max", "op": "<", "value": 1.0, "unit": None}},
            {"id": "g3", "rule": {"summary": "max", "op": ">=", "value": 3.0, "unit": None}},
            {"id": "g2", "rule": "otherwise"},
        ],
        "unmeasured": "exclude",
        "source_columns": {"max": read_column},
    }
    candidate = CandidateExposureGroupings.model_validate(
        {
            "record_sha256": _SHA,
            "stated": {
                "groupings": [
                    {
                        "id": "x1",
                        "concept": concept,
                        "window": {"start_hours": 0.0, "end_hours": 24.0},
                        "scale": "ordinal",
                        "groups": [
                            {
                                "id": "g1",
                                "label": "Low band",
                                "rule": {
                                    "summary": "max",
                                    "op": "<",
                                    "value": 1.0,
                                    "unit": None,
                                },
                            },
                            {
                                "id": "g3",
                                "label": "High band",
                                "rule": {
                                    "summary": "max",
                                    "op": ">=",
                                    "value": 3.0,
                                    "unit": None,
                                },
                            },
                            {"id": "g2", "label": "Mid band", "rule": "otherwise"},
                        ],
                        "unmeasured": {"handling": "exclude"},
                        "reference": None,
                        "contrast": None,
                        "quote": f"Synthetic 24h {concept} bands",
                        "source": "question",
                    }
                ]
            },
            "derivations": {"x1": _SHA},
        }
    )
    column = PlannedGroupColumn(
        variable=variable,
        transform=EXPOSURE_GROUP_ORDINAL_TRANSFORM_ID,
        levels=3,
        concept=concept,
        window=(0.0, 24.0),
        description=f"Synthetic 3-level grouping of {concept}",
        contrast=GroupContrast(variable=variable, reference=1, contrast=3),
        labels=None,
        groupings_record_sha256=_SHA,
        parameters=derivation,
    )
    return PlanningRunGroupings(
        candidate=candidate,
        variables=(variable,),
        concepts=(concept,),
        columns=(column,),
    )


def _write_universe_from_required(
    path: Path,
    required_columns: tuple[str, ...],
    *,
    n: int = 80,
) -> Path:
    """Materialize a synthetic universe containing ONLY stay_id + required_columns."""

    rng = np.random.default_rng(20261122)
    data: dict[str, Any] = {"stay_id": np.arange(1, n + 1, dtype="int64")}
    for col in required_columns:
        if col == "patient_stay_id":
            data[col] = [f"p{(i % 40) + 1}:s{i + 1}" for i in range(n)]
        elif col == "sex":
            data[col] = rng.choice(["Female", "Male"], size=n)
        elif col in {"death", "mort_28d"}:
            data[col] = rng.binomial(1, 0.25, size=n).astype("int64")
        elif col == "mech_vent_max":
            data[col] = rng.binomial(1, 0.45, size=n).astype("int64")
        elif col == "mech_vent_onset_time":
            data[col] = np.where(
                np.arange(n) % 2 == 0, rng.uniform(1.0, 20.0, size=n), np.nan
            )
        elif col in {"aki_stage_strict", "aki_stage_creat_strict"}:
            data[col] = np.tile([0.0, 1.0, 2.0, 3.0], n // 4)
        elif col == "death_time_hours":
            data[col] = np.where(np.arange(n) % 4 == 0, 48.0, np.nan)
        elif col == "hospital_followup_time_hours":
            data[col] = np.full(n, 96.0, dtype="float64")
        elif col == "followup_days_28d":
            data[col] = np.full(n, 28.0, dtype="float64")
        else:
            data[col] = rng.uniform(0.5, 12.0, size=n)
    frame = pd.DataFrame(data)
    frame.to_parquet(path, index=False)
    return path


def test_single_owner_landmark_required_columns_matches_all_four_families_and_compiles(
    tmp_path: Path,
) -> None:
    """Every landmark family derives its roster and projection required_columns from one owner."""

    # 1a. Landmark categorical (ungrouped ordinal + alternate exposure + dependence)
    cat_landmark = _landmark_spec()
    alt_spec = PrespecifiedSensitivitySpec.model_validate(
        {
            "spec_id": "creat_only",
            "axis": "exposure_definition",
            "strategy": "alternate_exposure",
            "execution_variables": ["aki_stage_creat_strict"],
        }
    )
    cat_spec = scientific_runtime_projection.landmark_runtime_column_spec(
        study={
            "covariate_selection": "exact",
            "analysis_design": {
                "analysis_family": "association_study",
                "analysis_unit": "icu_stay",
                "variance_estimator": "cluster_robust",
                "cluster_unit": "patient",
            },
        },
        sensitivity_specs=(cat_landmark, alt_spec),
        primary_exposure="aki_stage_strict",
        primary_exposure_source="aki_stage_strict",
        target_outcome="death",
        declared_covariates=("age", "sex"),
        covariate_operationalizations={"age": "age", "sex": "sex"},
        dependence=_DEPENDENCE,
    )
    assert cat_spec is not None
    assert cat_spec.family == "landmark_categorical"
    assert set(cat_spec.required_columns) == set(
        scientific_runtime_projection.landmark_categorical_required_columns(
            source_columns=("aki_stage_strict",),
            target_outcome="death",
            landmark=cat_landmark,
            covariates=("age", "sex"),
            dependence=_DEPENDENCE,
            alternate_exposure_columns=("aki_stage_creat_strict",),
        )
    )
    cat_universe = _write_universe_from_required(
        tmp_path / "cat.parquet", cat_spec.required_columns
    )
    cat_proj = compile_web_scientific_runtime_projection(
        study={"covariate_selection": "exact"},
        sensitivity_specs=(cat_landmark, alt_spec),
        primary_exposure="aki_stage_strict",
        primary_exposure_source="aki_stage_strict",
        target_outcome="death",
        declared_covariates=("age", "sex"),
        covariate_operationalizations={"age": "age", "sex": "sex"},
        target_is_event_status=True,
        dependence=_DEPENDENCE,
        universe_path=cat_universe,
        scientific_configuration_sha256=_SHA,
    )
    assert isinstance(
        load_current_case_scientific_runtime_authority(cat_proj.authority),
        LandmarkCategoricalAssociationRuntimeAuthority,
    )

    # 1b. Landmark categorical (grouped timeseries exposure)
    lact_groupings = _synthetic_grouping(
        concept="lact", variable="lact_group_x1", read_column="lact_max"
    )
    grp_spec = scientific_runtime_projection.landmark_runtime_column_spec(
        study={"covariate_selection": "exact"},
        sensitivity_specs=(cat_landmark,),
        primary_exposure="lact",
        primary_exposure_source="lact",
        target_outcome="death",
        declared_covariates=("age",),
        covariate_operationalizations={"age": "age"},
        exposure_groupings=lact_groupings,
    )
    assert grp_spec is not None
    assert grp_spec.family == "landmark_categorical"
    assert "lact_max" in grp_spec.required_columns
    assert "lact_max" in grp_spec.operationalized_columns
    assert "lact" in grp_spec.source_concepts
    grp_universe = _write_universe_from_required(
        tmp_path / "grp.parquet", grp_spec.required_columns
    )
    grp_proj = compile_web_scientific_runtime_projection(
        study={"covariate_selection": "exact"},
        sensitivity_specs=(cat_landmark,),
        primary_exposure="lact",
        primary_exposure_source="lact",
        target_outcome="death",
        declared_covariates=("age",),
        covariate_operationalizations={"age": "age"},
        target_is_event_status=True,
        exposure_groupings=lact_groupings,
        universe_path=grp_universe,
        scientific_configuration_sha256=_SHA,
    )
    assert grp_proj.authority["exposure_column"] == "lact_group_x1"

    # 2. Landmark spline (continuous exposure + RCS + dependence)
    spline_spec_obj = PrespecifiedSensitivitySpec.model_validate(
        {
            "spec_id": "lact_rcs",
            "axis": "functional_form",
            "strategy": "restricted_cubic_spline",
            "execution_variables": ["lact"],
        }
    )
    spline_cols = scientific_runtime_projection.landmark_runtime_column_spec(
        study={"covariate_selection": "exact"},
        sensitivity_specs=(cat_landmark, spline_spec_obj),
        primary_exposure="lact_max",
        primary_exposure_source="lact",
        target_outcome="death",
        declared_covariates=("age", "sex"),
        covariate_operationalizations={"age": "age", "sex": "sex"},
        dependence=_DEPENDENCE,
    )
    assert spline_cols is not None
    assert spline_cols.family == "landmark_spline"
    assert set(spline_cols.required_columns) == set(
        scientific_runtime_projection.landmark_spline_required_columns(
            primary_exposure="lact_max",
            target_outcome="death",
            landmark=cat_landmark,
            covariates=("age", "sex"),
            dependence=_DEPENDENCE,
        )
    )
    spline_universe = _write_universe_from_required(
        tmp_path / "spline.parquet", spline_cols.required_columns
    )
    spline_proj = compile_web_scientific_runtime_projection(
        study={"covariate_selection": "exact"},
        sensitivity_specs=(cat_landmark, spline_spec_obj),
        primary_exposure="lact_max",
        primary_exposure_source="lact",
        target_outcome="death",
        declared_covariates=("age", "sex"),
        covariate_operationalizations={"age": "age", "sex": "sex"},
        target_is_event_status=True,
        dependence=_DEPENDENCE,
        universe_path=spline_universe,
        scientific_configuration_sha256=_SHA,
    )
    assert isinstance(
        load_current_case_scientific_runtime_authority(spline_proj.authority),
        LandmarkSplineRuntimeAuthority,
    )

    # 3. Landmark survival (binary incident exposure + onset + fixed-horizon mortality)
    surv_landmark = _landmark_spec(
        event_time=None, duration="followup_days_28d", duration_unit="days"
    )
    surv_study = {
        "covariate_selection": "exact",
        "analysis_design": {
            "analysis_family": "survival",
            "analysis_unit": "icu_stay",
            "variance_estimator": "cluster_robust",
            "cluster_unit": "patient",
        },
    }
    surv_cols = scientific_runtime_projection.landmark_runtime_column_spec(
        study=surv_study,
        sensitivity_specs=(surv_landmark,),
        primary_exposure="mech_vent_max",
        primary_exposure_source="mech_vent",
        target_outcome="mort_28d",
        declared_covariates=("age", "sex"),
        covariate_operationalizations={"age": "age", "sex": "sex"},
        dependence=_DEPENDENCE,
    )
    assert surv_cols is not None
    assert surv_cols.family == "landmark_survival"
    assert set(surv_cols.required_columns) == set(
        landmark_survival_runtime_projection.landmark_survival_required_columns(
            primary_exposure="mech_vent_max",
            onset_column="mech_vent_onset_time",
            event_column="mort_28d",
            followup_column="followup_days_28d",
            covariates=("age", "sex"),
            dependence=_DEPENDENCE,
        )
    )
    surv_universe = _write_universe_from_required(
        tmp_path / "surv.parquet", surv_cols.required_columns
    )
    surv_proj = compile_web_scientific_runtime_projection(
        study=surv_study,
        sensitivity_specs=(surv_landmark,),
        primary_exposure="mech_vent_max",
        primary_exposure_source="mech_vent",
        target_outcome="mort_28d",
        declared_covariates=("age", "sex"),
        covariate_operationalizations={"age": "age", "sex": "sex"},
        target_is_event_status=True,
        dependence=_DEPENDENCE,
        universe_path=surv_universe,
        scientific_configuration_sha256=_SHA,
    )
    assert isinstance(
        load_current_case_scientific_runtime_authority(surv_proj.authority),
        LandmarkSurvivalRuntimeAuthority,
    )

    # 4. Landmark continuous survival (continuous exposure + fixed-horizon mortality)
    cont_study = {
        "covariate_selection": "exact",
        "analysis_design": {
            "analysis_family": "survival",
            "analysis_unit": "icu_stay",
            "variance_estimator": "model_based",
        },
    }
    cont_cols = scientific_runtime_projection.landmark_runtime_column_spec(
        study=cont_study,
        sensitivity_specs=(surv_landmark,),
        primary_exposure="lact_max",
        primary_exposure_source="lact",
        target_outcome="mort_28d",
        declared_covariates=("age", "sex"),
        covariate_operationalizations={"age": "age", "sex": "sex"},
    )
    assert cont_cols is not None
    assert cont_cols.family == "landmark_continuous_survival"
    assert set(cont_cols.required_columns) == set(
        landmark_continuous_survival_runtime_projection.landmark_continuous_survival_required_columns(
            primary_exposure="lact_max",
            event_column="mort_28d",
            followup_column="followup_days_28d",
            covariates=("age", "sex"),
        )
    )
    cont_universe = _write_universe_from_required(
        tmp_path / "cont_surv.parquet",
        cont_cols.required_columns,
    )
    cont_proj = compile_web_scientific_runtime_projection(
        study=cont_study,
        sensitivity_specs=(surv_landmark,),
        primary_exposure="lact_max",
        primary_exposure_source="lact",
        target_outcome="mort_28d",
        declared_covariates=("age", "sex"),
        covariate_operationalizations={"age": "age", "sex": "sex"},
        target_is_event_status=True,
        universe_path=cont_universe,
        scientific_configuration_sha256=_SHA,
    )
    assert isinstance(
        load_current_case_scientific_runtime_authority(cont_proj.authority),
        LandmarkContinuousSurvivalRuntimeAuthority,
    )

    # Dropping any required column still fails closed with exact missing_columns.
    pd.read_parquet(cat_universe).drop(
        columns="hospital_followup_time_hours"
    ).to_parquet(cat_universe, index=False)
    with pytest.raises(WebScientificRuntimeProjectionError) as missing_exc:
        compile_web_scientific_runtime_projection(
            study={"covariate_selection": "exact"},
            sensitivity_specs=(cat_landmark, alt_spec),
            primary_exposure="aki_stage_strict",
            primary_exposure_source="aki_stage_strict",
            target_outcome="death",
            declared_covariates=("age", "sex"),
            covariate_operationalizations={"age": "age", "sex": "sex"},
            target_is_event_status=True,
            dependence=_DEPENDENCE,
            universe_path=cat_universe,
            scientific_configuration_sha256=_SHA,
        )
    assert missing_exc.value.code == "web_scientific_runtime_columns_missing"
    assert missing_exc.value.details["missing_columns"] == [
        "hospital_followup_time_hours"
    ]


def test_derived_categorical_exposure_with_stale_window_grouping_compiles_without_missing_columns(
    tmp_path: Path,
) -> None:
    """Synthetic E3 shape: derived categorical exposure + dual outcomes + stale _max grouping."""

    landmark = _landmark_spec()
    stale_groupings = _synthetic_grouping(
        concept="aki_stage_strict",
        variable="aki_stage_strict_group_x1",
        read_column="aki_stage_strict_max",
    )
    # Build the universe with the real derived column + dual outcomes (no invented _max).
    universe = _write_universe_from_required(
        tmp_path / "derived_e3_shape.parquet",
        (
            "aki_stage_strict",
            "death",
            "los_icu",
            "death_time_hours",
            "hospital_followup_time_hours",
            "age",
            "sex",
            "patient_stay_id",
        ),
    )
    # Even when stale_groupings is passed directly into compile_web_scientific_runtime_projection,
    # it must not bind aki_stage_strict onto nonexistent aki_stage_strict_max.
    projection = compile_web_scientific_runtime_projection(
        study={
            "covariate_selection": "exact",
            "analysis_design": {
                "analysis_family": "association_study",
                "analysis_unit": "icu_stay",
                "variance_estimator": "cluster_robust",
                "cluster_unit": "patient",
            },
        },
        sensitivity_specs=(landmark,),
        primary_exposure="aki_stage_strict",
        primary_exposure_source="aki_stage_strict",
        target_outcome="death",
        declared_covariates=("age", "sex"),
        covariate_operationalizations={"age": "age", "sex": "sex"},
        target_is_event_status=True,
        dependence=_DEPENDENCE,
        exposure_groupings=stale_groupings,
        universe_path=universe,
        scientific_configuration_sha256=_SHA,
    )
    assert projection is not None
    assert projection.authority["exposure_column"] == "aki_stage_strict"
    assert projection.authority["exposure_levels"] == ["0", "1", "2", "3"]

    # Host derivation never materializes <derived>_max; filtering drops the unmaterializable
    # fallback grouping when primary_exposure is the real derived column.
    assert (
        scientific_runtime_projection.filter_executable_exposure_groupings(
            stale_groupings, primary_exposure="aki_stage_strict"
        )
        is None
    )
    # Explicitly requesting the grouped column keeps it so projection fails closed.
    assert (
        scientific_runtime_projection.filter_executable_exposure_groupings(
            stale_groupings, primary_exposure="aki_stage_strict_group_x1"
        )
        is stale_groupings
    )

    spec = scientific_runtime_projection.landmark_runtime_column_spec(
        study={
            "covariate_selection": "exact",
            "analysis_design": {
                "analysis_family": "association_study",
                "analysis_unit": "icu_stay",
                "variance_estimator": "cluster_robust",
                "cluster_unit": "patient",
            },
        },
        sensitivity_specs=(landmark,),
        primary_exposure="aki_stage_strict",
        primary_exposure_source="aki_stage_strict",
        target_outcome="death",
        declared_covariates=("age", "sex"),
        covariate_operationalizations={"age": "age", "sex": "sex"},
        dependence=_DEPENDENCE,
        exposure_groupings=stale_groupings,
    )
    assert spec is not None
    assert "aki_stage_strict" in spec.required_columns
    assert "aki_stage_strict_max" not in spec.required_columns
    assert "aki_stage_strict" in spec.host_derivation_columns

    # Explicit request for the grouped variable still fails closed with missing_columns.
    with pytest.raises(WebScientificRuntimeProjectionError) as explicit_missing:
        compile_web_scientific_runtime_projection(
            study={"covariate_selection": "exact"},
            sensitivity_specs=(landmark,),
            primary_exposure="aki_stage_strict_group_x1",
            primary_exposure_source="aki_stage_strict",
            target_outcome="death",
            declared_covariates=("age", "sex"),
            covariate_operationalizations={"age": "age", "sex": "sex"},
            target_is_event_status=True,
            dependence=_DEPENDENCE,
            exposure_groupings=stale_groupings,
            universe_path=universe,
            scientific_configuration_sha256=_SHA,
        )
    assert explicit_missing.value.code == "web_scientific_runtime_columns_missing"
    assert explicit_missing.value.details["missing_columns"] == ["aki_stage_strict_max"]


def test_materialization_roster_derives_and_protects_single_owner_landmark_columns() -> None:
    """_materialization_concept_roster carries and protects single-owner runtime concepts."""

    landmark = _landmark_spec(duration="los_icu", duration_unit="days")
    lact_groupings = _synthetic_grouping(
        concept="lact", variable="lact_group_x1", read_column="lact_max"
    )
    spec = scientific_runtime_projection.landmark_runtime_column_spec(
        study={"covariate_selection": "exact"},
        sensitivity_specs=(landmark,),
        primary_exposure="lact",
        primary_exposure_source="lact",
        target_outcome="death",
        declared_covariates=("age", "sex"),
        covariate_operationalizations={"age": "age", "sex": "sex"},
        exposure_groupings=lact_groupings,
    )
    assert spec is not None

    foundation_profile = {
        "available_concepts": (
            "age",
            "sex",
            "death",
            "los_icu",
            "lact",
            "crea",
            *_STRICT_SOURCES,
        ),
        "outcome_concepts": ("death",),
        "static_concepts": ("age", "sex"),
        "required_feature_concepts": ("crea",),
    }
    roster = agent_pipeline_runs._materialization_concept_roster(
        foundation_profile=foundation_profile,
        development_resume_acquisition=None,
        exposure_decisions=[
            {"option": "only_primary", "primary": "crea", "additional": ["lact", "los_icu"]}
        ],
        runtime_required_concepts=(
            *spec.source_concepts,
            "aki_stage_strict",
            "not_in_export_concept",
        ),
    )
    # Single-owner required concepts (including derived exposure) are carried and protected against only_primary drops.
    assert "lact" in roster["required_feature_concepts"]
    assert "los_icu" in roster["required_feature_concepts"]
    assert "aki_stage_strict" in roster["required_feature_concepts"]
    # Never invent concepts absent from available_concepts.
    assert "not_in_export_concept" not in roster["required_feature_concepts"]


def test_metadata_planning_runner_carries_valid_grouped_exposure_source_column(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Metadata-only launch feeds valid bound grouping read_columns from the single owner."""

    export = typed_export(tmp_path / "export", database="miiv")
    lact_groupings = _synthetic_grouping(
        concept="lact", variable="lact_group_x1", read_column="lact_max"
    )
    monkeypatch.setattr(
        provider_adapter,
        "build_research_agent_provider_client",
        lambda *_args, **_kwargs: (
            ScriptedMockLLMClient([]),
            {"provider": "mock", "model": "u38-meta-test"},
        ),
    )
    monkeypatch.setattr(
        research_plan_revision,
        "load_configured_plan_groupings",
        lambda **_kwargs: lact_groupings,
    )
    captured: dict[str, Any] = {}

    def capture_planning(**kwargs: Any) -> Any:
        captured.update(kwargs)
        raise ResearchPipelineRunError("u38_captured", "stop after capturing roster")

    monkeypatch.setattr(
        agent_pipeline_runs, "_metadata_only_planning_acquisition", capture_planning
    )
    study = {
        "id": "study-u38-grouped-meta",
        "revision": 2,
        "question": "In synthetic ICU stays, is 24h lactate associated with in-hospital death?",
        "data_source": {"path": str(export), "database": "miiv"},
        "execution_concepts": {
            "outcome": "death",
            "primary_exposure": "lact",
            "covariates": ["age", "sex"],
        },
        "covariate_selection": "exact",
        "covariates": ["age", "sex"],
        "covariate_operationalizations": {"age": "age", "sex": "sex"},
        "analysis_design": {
            "analysis_family": "association_study",
            "analysis_unit": "icu_stay",
            "variance_estimator": "model_based",
        },
        "sensitivity_specs": [_landmark_spec().model_dump(mode="json")],
        "time_window": {
            "anchor": "icu_admission",
            "hours": 24,
        },
    }
    runner = agent_pipeline_runs.make_research_pipeline_run_runner(
        export_path=str(export),
        study_context=study,
        project_root=str(tmp_path / "projects"),
        provider={"provider": "openai", "external": True},
        provider_environment={"OPENAI_API_KEY": "test-key"},
        credential_source="pi_verified",
        budget_mode="planner_canary",
    )

    class _Job:
        id = "job-u38-grouped-meta"
        cancel_requested = False

        def emit(self, _event: dict[str, Any]) -> None:
            return None

    with pytest.raises(ResearchPipelineRunError) as raised:
        runner(_Job())

    assert raised.value.code == "u38_captured"
    assert "lact" in captured["required_concepts"]
    assert "lact_max" in captured["operationalized_columns"]
    assert "death_time_hours" in captured["operationalized_columns"]
    assert "hospital_followup_time_hours" in captured["operationalized_columns"]


def test_absent_runtime_columns_recorded_in_typed_failure_receipt_and_projected_to_card(
    tmp_path: Path,
) -> None:
    """Missing runtime columns are persisted safely in receipt + gate detail + card projection."""

    wrapper_dir = tmp_path / "run_u38_missing"
    wrapper_dir.mkdir(parents=True)
    secret_prose = "PRIVATE_EXCEPTION_TEXT_DO_NOT_RECORD /home/secret/patient.parquet"
    inner = WebScientificRuntimeProjectionError(
        "web_scientific_runtime_columns_missing",
        secret_prose,
        details={
            "missing_columns": [
                "synth_exposure_col",
                "synth_duration_col",
                "/unsafe/path/col",
                "stay_id=99999",
            ]
        },
    )
    try:
        try:
            raise inner
        except WebScientificRuntimeProjectionError as exc:
            raise ResearchPipelineRunError(
                exc.code,
                str(exc),
                details=exc.details,
            ) from exc
    except ResearchPipelineRunError as wrapped:
        exc = wrapped

    study = {
        "id": "study-u38-missing",
        "revision": 1,
        "question": "Synthetic landmark association check.",
        "data_source": {"database": "miiv", "path": "/synthetic"},
    }
    diagnostic_rel = agent_pipeline_runs._record_pipeline_failure(
        wrapper_dir=wrapper_dir,
        study=study,
        provider={"provider": "openai", "model": "synthetic-model"},
        exc=exc,
        code="web_scientific_runtime_columns_missing",
        execution_retry_id=None,
    )
    assert diagnostic_rel == "diagnostics/research_pipeline_failure.json"

    receipt = json.loads((wrapper_dir / diagnostic_rel).read_text(encoding="utf-8"))
    assert receipt["code"] == "web_scientific_runtime_columns_missing"
    assert receipt["patient_rows_recorded"] is False
    assert receipt["raw_model_output_recorded"] is False
    assert secret_prose not in json.dumps(receipt)
    assert receipt["details"] == {
        "missing_columns": ["synth_exposure_col", "synth_duration_col"]
    }
    assert receipt["typed_failure"]["owner"] == (
        "easyicu.webserver.scientific_runtime_projection_v1"
    )
    assert receipt["typed_failure"]["reason_code"] == (
        "web_scientific_runtime_columns_missing"
    )
    assert receipt["typed_failure"]["missing_columns"] == [
        "synth_exposure_col",
        "synth_duration_col",
    ]
    assert receipt["typed_failure"]["details"] == {
        "missing_columns": ["synth_exposure_col", "synth_duration_col"]
    }

    gate_doc = json.loads((wrapper_dir / "quality_gate.json").read_text(encoding="utf-8"))
    gate = gate_doc["gate"]
    assert gate["reason"] == "web_scientific_runtime_columns_missing"
    assert gate["detail"]["reason_code"] == "web_scientific_runtime_columns_missing"
    assert gate["detail"]["missing_columns"] == [
        "synth_exposure_col",
        "synth_duration_col",
    ]
    assert gate["detail"]["missing_concepts"] == [
        "synth_exposure_col",
        "synth_duration_col",
    ]
    assert gate["next_actions"]
    assert gate["next_actions"][0]["params"]["concept"] == "synth_exposure_col"

    projected = projections.gate_detail_projection(gate["detail"])
    assert projected == {
        "gate_detail_code": "web_scientific_runtime_columns_missing",
        "gate_missing_concepts": ["synth_exposure_col", "synth_duration_col"],
    }
    scan = run_artifact_disclosure.scan_browser_projection(
        {"quality_gate.json": gate_doc, "failure_typed": receipt["typed_failure"]}
    )
    assert scan["passed"] is True
