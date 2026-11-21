"""Unset-family and inferential launches carry optional ``los_icu`` when available.

At launch the study's ``analysis_design.analysis_family`` is often unset
because the Planner selects the analysis family after the variable roster is
fixed.  Host-owned optional robustness concepts (``los_icu``) must therefore be
carried whenever the bound export provides them and the family is either unset
or an inferential family (canonicalised via ``canonical_analysis_family``) that
can reach the robustness menu, while remaining excluded for descriptive,
prediction (already cohort-required), and data-quality/audit families.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from easyicu.concept.metadata_projection import ConceptColumnRole
from easyicu.concept.metadata_sidecar import (
    EXPORT_PHYSICAL_SCOPE,
    ColumnMetadataFileBinding,
    ColumnMetadataSidecar,
    TimeCoordinate,
    write_content_addressed_sidecar,
)
from easyicu.research_agent.acquisition import catalog as catalog_owner
from easyicu.research_agent.acquisition.catalog import AvailableCatalog, CatalogConcept
from easyicu.research_agent.acquisition.foundation import acquire_universe_for_question
from easyicu.research_agent.intake import export_package as intake
from easyicu.research_agent.planning.adjustment_authority import (
    adjusted_model_term_planning_authority,
)
from easyicu.research_agent.planning.family_spec.baseline_association_template import (
    build_baseline_association_skeleton,
)
from easyicu.research_agent.planning.family_spec.contract import (
    FamilyPlanSpec,
    SpecCovariateDecision,
)
from easyicu.research_agent.planning.family_spec.request import build_family_spec_request
from easyicu.research_agent.planning.robustness_variant_menu import (
    EARLY_STAY_SPEC_ID,
    build_variant_menu,
)
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.research_context.builder import build_research_context
from easyicu.webserver import primary_cohort, research_launch_scientific
from tests.support.published_export import record_member_digests
from tests.support.typed_export import metadata_binding


def _mock_catalog(monkeypatch: pytest.MonkeyPatch, *, with_los: bool) -> None:
    concepts = [
        ("age", "demographics.parquet", "value"),
        ("sex", "demographics.parquet", "value"),
        ("hr", "vitals.parquet", "value"),
        ("death", "outcome.parquet", "event_status"),
        *([("los_icu", "outcome.parquet", "value")] if with_los else []),
    ]
    monkeypatch.setattr(
        catalog_owner,
        "build_available_catalog",
        lambda _path: AvailableCatalog(
            source="synthetic-unset-family-export",
            concepts=[
                CatalogConcept(
                    concept_id=cid,
                    file_name=file_name,
                    typed_metadata=True,
                    column_role=role,
                )
                for cid, file_name, role in concepts
            ],
        ),
    )


def _write_synthetic_export(
    root: Path,
    *,
    with_los: bool,
    n_stays: int = 140,
    database: str = "miiv",
) -> Path:
    root.mkdir(parents=True)
    rng = np.random.default_rng(1901)
    stay_ids = np.arange(1, n_stays + 1, dtype=np.int64)
    ages = np.round(rng.uniform(22.0, 84.0, size=n_stays), 1)
    sexes = np.where(rng.random(n_stays) < 0.5, "M", "F")
    hr_values = np.round(rng.normal(86.0, 12.0, size=n_stays), 1)
    los_days = np.concatenate(
        [
            np.round(rng.uniform(0.2, 0.9, size=30), 3),
            np.round(rng.uniform(1.3, 9.5, size=n_stays - 30), 3),
        ]
    )
    logits = -1.5 + 0.02 * (ages - 60.0) + 0.02 * (hr_values - 85.0)
    deaths = (rng.random(n_stays) < (1.0 / (1.0 + np.exp(-logits)))).astype(bool)

    demo_df = pd.DataFrame({"stay_id": stay_ids, "age": ages, "sex": sexes})
    vitals_df = pd.DataFrame(
        {
            "stay_id": stay_ids,
            "charttime": np.full(n_stays, 2.0, dtype=np.float64),
            "hr": hr_values,
        }
    )
    outcome_data: dict[str, Any] = {"stay_id": stay_ids, "death": deaths}
    if with_los:
        outcome_data["los_icu"] = los_days
    outcome_df = pd.DataFrame(outcome_data)

    demo_df.to_parquet(root / "demographics.parquet", index=False)
    vitals_df.to_parquet(root / "vitals.parquet", index=False)
    outcome_df.to_parquet(root / "outcome.parquet", index=False)

    demo_binding = ColumnMetadataFileBinding(
        relative_path="demographics.parquet",
        module="demographics",
        identity_column="stay_id",
        time_coordinates=(),
        columns={
            "age": metadata_binding("age", "age", ConceptColumnRole.VALUE, database=database),
            "sex": metadata_binding("sex", "sex", ConceptColumnRole.VALUE, database=database),
        },
    )
    vitals_binding = ColumnMetadataFileBinding(
        relative_path="vitals.parquet",
        module="vitals",
        identity_column="stay_id",
        time_coordinates=(TimeCoordinate(column="charttime", origin="icu_admission", unit="h"),),
        columns={
            "hr": metadata_binding("hr", "hr", ConceptColumnRole.VALUE, database=database),
        },
    )
    outcome_columns: dict[str, Any] = {
        "death": metadata_binding("death", "death", ConceptColumnRole.EVENT_STATUS, database=database),
    }
    if with_los:
        outcome_columns["los_icu"] = metadata_binding(
            "los_icu", "los_icu", ConceptColumnRole.VALUE, database=database
        )
    outcome_binding = ColumnMetadataFileBinding(
        relative_path="outcome.parquet",
        module="outcome",
        identity_column="stay_id",
        time_coordinates=(),
        columns=outcome_columns,
    )
    sidecar = ColumnMetadataSidecar(
        source_database=database,
        source_database_class_prefixes=(),
        scope=EXPORT_PHYSICAL_SCOPE,
        files=(demo_binding, vitals_binding, outcome_binding),
    )
    sidecar_ref = write_content_addressed_sidecar(root, sidecar)
    outcome_ids = ["death", *(["los_icu"] if with_los else [])]
    (root / intake.NATIVE_MANIFEST).write_text(
        json.dumps(
            {
                "schema_version": intake.NATIVE_MANIFEST_SCHEMA_V2,
                "time_window_authority": {
                    "required": True,
                    "source": "outcome.los_icu",
                    "bounded_stays": n_stays,
                },
                "database": database,
                "format": "parquet",
                "concept_selection": {
                    "mode": "explicit",
                    "modules": {
                        "demographics": ["age", "sex"],
                        "vitals": ["hr"],
                        "outcome": outcome_ids,
                    },
                },
                "files": [
                    {
                        "file": "demographics.parquet",
                        "module": "demographics",
                        "concepts": 2,
                        "concept_ids": ["age", "sex"],
                        "rows": len(demo_df),
                        "column_metadata_columns": list(demo_binding.columns),
                    },
                    {
                        "file": "vitals.parquet",
                        "module": "vitals",
                        "concepts": 1,
                        "concept_ids": ["hr"],
                        "rows": len(vitals_df),
                        "column_metadata_columns": list(vitals_binding.columns),
                    },
                    {
                        "file": "outcome.parquet",
                        "module": "outcome",
                        "concepts": len(outcome_ids),
                        "concept_ids": outcome_ids,
                        "rows": len(outcome_df),
                        "column_metadata_columns": list(outcome_binding.columns),
                    },
                ],
                "feature_definitions": {"included": False},
                "column_metadata": sidecar_ref.to_dict(),
            }
        ),
        encoding="utf-8",
    )
    record_member_digests(root)
    return root


def test_unset_family_and_alias_normalised_inferential_families_carry_optional_los_icu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Unset family at launch (no sensitivity specs required) carries optional los_icu.
    for unset_design in (
        None,
        {},
        {"analysis_unit": "icu_stay", "variance_estimator": "model_based"},
        {"analysis_family": "   ", "analysis_unit": "icu_stay"},
    ):
        assert primary_cohort.cohort_optional_robustness_concepts(unset_design) == ("los_icu",)

    # Canonical and alias-normalised inferential families carry optional los_icu.
    for carried_family in (
        "association",
        "Association-Study",
        "association_study",
        "ordinal_dose_response",
        "association_ordinal",
        "ordered_association",
        "repeated_measures",
        "survival",
        "causal",
        "causal_inference",
        "treatment_response",
    ):
        assert primary_cohort.cohort_optional_robustness_concepts(
            {"analysis_family": carried_family}
        ) == ("los_icu",), carried_family

    # Descriptive, prediction, data-quality/audit, clustering, counts-only, and unknown
    # families do NOT carry optional los_icu.
    for excluded_design in (
        {"analysis_family": "descriptive_epidemiology"},
        {"analysis_family": "descriptive"},
        {"analysis_family": "descriptive_study"},
        {"analysis_family": "prediction_model"},
        {"analysis_family": "prediction"},
        {"analysis_family": "dynamic_prediction"},
        {"analysis_family": "validation"},
        {"analysis_family": "data_quality_audit"},
        {"analysis_family": "data_quality"},
        {"analysis_family": "measurement_bias_audit"},
        {"analysis_family": "measurement_bias"},
        {"analysis_family": "trajectory_clustering"},
        {"analysis_family": "cohort_definition_sensitivity"},
        {"analysis_family": "score_policy_sensitivity"},
        {"analysis_family": "unrecognised_synthetic_family"},
        {"analysis_unit": "icu_stay", "variance_estimator": "none_counts_only"},
    ):
        assert (
            primary_cohort.cohort_optional_robustness_concepts(excluded_design) == ()
        ), excluded_design

    # Launch-time _data_foundation_profile with export providing los_icu.
    _mock_catalog(monkeypatch, with_los=True)

    unset_profile = research_launch_scientific._data_foundation_profile(
        export_path="/synthetic/with-los",
        study={
            "modules": ["demographics", "vitals", "outcome"],
            "cohort": {},
            "analysis_design": {
                "analysis_unit": "icu_stay",
                "variance_estimator": "model_based",
            },
        },
        target="death",
        primary_exposure="hr",
        covariates=("age", "sex"),
    )
    assert unset_profile["static_concepts"] == ("age", "sex", "los_icu")
    assert unset_profile["outcome_concepts"] == ("death",)

    alias_assoc_profile = research_launch_scientific._data_foundation_profile(
        export_path="/synthetic/with-los",
        study={
            "modules": ["demographics", "vitals", "outcome"],
            "cohort": {},
            "analysis_design": {
                "analysis_family": "Association-Study",
                "analysis_unit": "icu_stay",
                "variance_estimator": "model_based",
            },
        },
        target="death",
        primary_exposure="hr",
        covariates=("age", "sex"),
    )
    assert alias_assoc_profile["static_concepts"] == ("age", "sex", "los_icu")

    for excluded_family in ("descriptive_epidemiology", "descriptive", "data_quality_audit"):
        excluded_profile = research_launch_scientific._data_foundation_profile(
            export_path="/synthetic/with-los",
            study={
                "modules": ["demographics", "outcome"],
                "cohort": {},
                "analysis_design": {
                    "analysis_family": excluded_family,
                    "analysis_unit": "icu_stay",
                    "variance_estimator": "model_based",
                },
            },
            target="death",
        )
        assert excluded_profile["static_concepts"] == ("age", "sex"), excluded_family

    # Export without los_icu keeps unchanged roster for unset family.
    _mock_catalog(monkeypatch, with_los=False)
    no_los_profile = research_launch_scientific._data_foundation_profile(
        export_path="/synthetic/without-los",
        study={
            "modules": ["demographics", "vitals", "outcome"],
            "cohort": {},
            "analysis_design": {
                "analysis_unit": "icu_stay",
                "variance_estimator": "model_based",
            },
        },
        target="death",
        primary_exposure="hr",
        covariates=("age", "sex"),
    )
    assert no_los_profile["static_concepts"] == ("age", "sex")


def test_unset_family_materialized_launch_enables_early_stay_menu_and_preserves_isolation(
    tmp_path: Path,
) -> None:
    export_with = _write_synthetic_export(tmp_path / "export_with", with_los=True)
    export_without = _write_synthetic_export(tmp_path / "export_without", with_los=False)
    question = "Is admission age associated with in-hospital mortality after adjusting for sex?"
    unset_design = {
        "analysis_unit": "icu_stay",
        "variance_estimator": "model_based",
    }

    def _materialize(export_dir: Path, out_dir: Path, *, planner_chosen_family: str):
        study = {
            "id": "synthetic-unset-family-study",
            "question": question,
            "data_source": {"path": str(export_dir), "database": "miiv"},
            "modules": ["demographics", "vitals", "outcome"],
            "cohort": {},
            "analysis_design": unset_design,
            "covariate_selection": "exact",
            "covariates": ["sex"],
            "covariate_rationales": {
                "sex": "Baseline demographic confounder selected prior to analysis.",
            },
            "covariate_temporal_roles": {"sex": "baseline_static"},
            "execution_concepts": {
                "primary_exposure": "age",
                "outcome": "death",
                "covariates": ["sex"],
            },
        }
        profile = research_launch_scientific._data_foundation_profile(
            export_path=str(export_dir),
            study=study,
            target="death",
            primary_exposure="age",
            covariates=("sex",),
        )
        acquisition = acquire_universe_for_question(
            export_dir=export_dir,
            question=question,
            llm=ScriptedMockLLMClient([]),
            output_dir=out_dir,
            stem="web_research_universe",
            target_outcome="death",
            primary_exposure_concept="age",
            outcome_concepts=profile["outcome_concepts"],
            required_feature_concepts=profile["required_feature_concepts"],
            static_concepts=profile["static_concepts"],
            allowed_modules=profile["allowed_modules"],
            concept_selection_authority="host_exact",
            cohort_window=(0.0, 24.0),
            database="miiv",
            require_outcome=profile["require_outcome"],
            emit_trajectory=False,
        )
        assert not acquisition.blocked and acquisition.universe_path is not None
        context = build_research_context(
            research_question=question,
            cohort=acquisition.universe_path,
            cohort_name="synthetic_unset_cohort",
            database="miiv",
            target_outcome="death",
            outcome_columns=("death",),
            primary_exposure="age",
            user_preferences={
                "inferred_analysis_family": planner_chosen_family,
                "covariate_selection": "exact",
                "covariates": ["sex"],
                "covariate_rationales": study["covariate_rationales"],
                "covariate_temporal_roles": study["covariate_temporal_roles"],
                "data_constraints": json.dumps(
                    {
                        "analysis_design": unset_design,
                        "materialization_window": {"anchor": "icu_admission", "hours": 24.0},
                    }
                ),
            },
        )
        return profile, context

    profile_with, ctx_assoc = _materialize(
        export_with, tmp_path / "out_assoc", planner_chosen_family="association_study"
    )
    assert "los_icu" in profile_with["static_concepts"]
    los_var = ctx_assoc.variable("los_icu")
    assert los_var is not None
    assert los_var.unit == "days"
    assert los_var.source_concept == "los_icu"

    # Isolation: los_icu stays out of outcomes, exposure, eligible covariates, Table 1,
    # model terms, raw inputs, and reader display labels.
    assert ctx_assoc.cohort.outcome_columns == ["death"]
    assert ctx_assoc.primary_exposure == "age"
    term_authority = adjusted_model_term_planning_authority(
        ctx_assoc, [v.name for v in ctx_assoc.variables]
    )
    assert "los_icu" not in {row["name"] for row in term_authority["eligible_covariates"]}

    request = build_family_spec_request(
        ctx_assoc,
        analysis_types=("association_study",),
        variable_roster=[v.name for v in ctx_assoc.variables],
        allowed_literature_citation_keys=("strobe_2007", "record_2015"),
    )
    assert "los_icu" not in request.required_reader_label_keys
    assert "los_icu" not in [c.name for c in request.adjustment_candidates if c.selectable]

    spec = FamilyPlanSpec(
        family_id=request.family_id,
        request_sha256=request.request_sha256,
        adjustment_set=[
            SpecCovariateDecision(
                name="sex",
                coding="binary",
                reference_level_index=0,
                clinical_rationale="Baseline demographic confounder selected prior to analysis.",
            )
        ],
        reader_display_labels=[
            {"key": "age", "value": "Age at ICU admission (years)"},
            {"key": "death", "value": "In-hospital mortality"},
            {"key": "sex", "value": "Patient sex"},
        ],
        roster_decision_note="Synthetic unset-family launch isolation check.",
    )
    draft = build_baseline_association_skeleton(request, spec)
    selected = next(
        c for c in draft.outline.design_selection.candidates if c.disposition == "selected"
    )
    assert "los_icu" not in selected.required_variables
    table_one = next(m.step for m in draft.materializations if m.step.step_id == "table_one")
    assert "los_icu" not in [v.name for v in (table_one.table_one_variables or ())]
    primary = next(
        m.step for m in draft.materializations if m.step.step_id == "adjusted_association"
    )
    assert "los_icu" not in [t.name for t in (primary.model_terms or ())]
    assert "los_icu" not in primary.raw_inputs

    menu_with = {
        entry.spec_id: entry
        for entry in build_variant_menu(ctx_assoc, model_variables=["age", "death", "sex"])
    }
    assert menu_with[EARLY_STAY_SPEC_ID].available is True

    # If the Planner later picks a non-menu family (e.g. descriptive_epidemiology),
    # the extra host-carried non-analysis column remains isolated and harmless.
    _, ctx_desc_later = _materialize(
        export_with, tmp_path / "out_desc_later", planner_chosen_family="descriptive_epidemiology"
    )
    assert ctx_desc_later.variable("los_icu") is not None
    assert ctx_desc_later.cohort.outcome_columns == ["death"]
    assert ctx_desc_later.primary_exposure == "age"
    desc_term_authority = adjusted_model_term_planning_authority(
        ctx_desc_later, [v.name for v in ctx_desc_later.variables]
    )
    assert "los_icu" not in {row["name"] for row in desc_term_authority["eligible_covariates"]}

    # Source without los_icu keeps unchanged roster and unavailable early-stay menu entry.
    profile_without, ctx_without = _materialize(
        export_without, tmp_path / "out_without", planner_chosen_family="association_study"
    )
    assert "los_icu" not in profile_without["static_concepts"]
    assert ctx_without.variable("los_icu") is None
    menu_without = {
        entry.spec_id: entry
        for entry in build_variant_menu(ctx_without, model_variables=["age", "death", "sex"])
    }
    assert menu_without[EARLY_STAY_SPEC_ID].available is False
