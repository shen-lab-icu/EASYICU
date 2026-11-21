"""Association-style studies carry optional ``los_icu`` when the source provides it.

The host's early-stay robustness variant (exclude ICU stays shorter than 24 h)
reads ``los_icu`` from the sealed variable roster.  Association-style studies
(adjusted association, ordinal dose-response, and landmark association) therefore
materialise ``los_icu`` as a host-owned, non-analysis static column whenever the
selected export and configured modules provide it.  Sources or modules that do
not provide ``los_icu`` keep the previous roster unchanged and retain the honest
empty-menu stop.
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
from easyicu.research_agent.canonical_json import canonical_sha256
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
from easyicu.research_agent.planning.ordinal_multi_outcome import (
    resolve_ordinal_multi_outcome_contract,
)
from easyicu.research_agent.planning.robustness_variant_menu import (
    EARLY_STAY_SPEC_ID,
    build_variant_menu,
)
from easyicu.research_agent.planning.sensitivity_authority import (
    normalize_prespecified_sensitivities,
)
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.research_context.builder import build_research_context
from easyicu.webserver import (
    agent_pipeline_runs,
    primary_cohort,
    research_launch_scientific,
    study_contexts,
)
from tests.support.published_export import record_member_digests
from tests.support.typed_export import metadata_binding

_ASSOCIATION_DESIGN = {
    "analysis_family": "association_study",
    "analysis_unit": "icu_stay",
    "variance_estimator": "model_based",
}


def _mock_catalog(
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_los: bool,
    extra: tuple[tuple[str, str, str], ...] = (),
) -> None:
    concepts = [
        ("age", "demographics.parquet", "value"),
        ("sex", "demographics.parquet", "value"),
        ("hr", "vitals.parquet", "value"),
        ("death", "outcome.parquet", "event_status"),
        *([("los_icu", "outcome.parquet", "value")] if with_los else []),
        *extra,
    ]
    monkeypatch.setattr(
        catalog_owner,
        "build_available_catalog",
        lambda _path: AvailableCatalog(
            source="synthetic-typed-export",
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


def _write_synthetic_association_export(
    root: Path,
    *,
    with_los: bool,
    n_stays: int = 160,
    database: str = "miiv",
) -> Path:
    """Create a synthetic typed native export on disk with/without ``los_icu``."""

    root.mkdir(parents=True)
    rng = np.random.default_rng(1301)
    stay_ids = np.arange(1, n_stays + 1, dtype=np.int64)
    ages = np.round(rng.uniform(25.0, 85.0, size=n_stays), 1)
    sexes = np.where(rng.random(n_stays) < 0.5, "M", "F")
    hr_values = np.round(rng.normal(88.0, 14.0, size=n_stays), 1)
    # 36 stays <= 1.0 day (<= 24 h), remainder > 1.0 day.
    los_days = np.concatenate(
        [
            np.round(rng.uniform(0.15, 0.95, size=36), 3),
            np.round(rng.uniform(1.25, 10.0, size=n_stays - 36), 3),
        ]
    )
    logits = -1.6 + 0.025 * (hr_values - 85.0) + 0.015 * (ages - 60.0)
    death_probs = 1.0 / (1.0 + np.exp(-logits))
    deaths = (rng.random(n_stays) < death_probs).astype(bool)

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


def test_association_and_landmark_studies_carry_los_icu_only_when_source_provides_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    landmark_specs = normalize_prespecified_sensitivities(
        [
            {
                "spec_id": "landmark_24h",
                "axis": "timing",
                "strategy": "landmark",
                "landmark_hours": 24,
                "require_alive_at_landmark": True,
                "exclude_negative_event_times": True,
            }
        ]
    )

    # primary_cohort separates optional robustness concepts from cohort-required ones.
    assert primary_cohort.cohort_required_concepts({}, _ASSOCIATION_DESIGN) == ()
    assert primary_cohort.cohort_optional_robustness_concepts(_ASSOCIATION_DESIGN) == (
        "los_icu",
    )
    assert primary_cohort.cohort_optional_robustness_concepts(
        {"analysis_family": "ordinal_dose_response"}
    ) == ("los_icu",)
    assert primary_cohort.cohort_optional_robustness_concepts(
        {"analysis_unit": "icu_stay", "variance_estimator": "model_based"},
        sensitivity_specs=landmark_specs,
    ) == ("los_icu",)
    assert (
        primary_cohort.cohort_optional_robustness_concepts(
            {"analysis_family": "descriptive_epidemiology"}
        )
        == ()
    )
    assert (
        primary_cohort.cohort_optional_robustness_concepts(
            {"analysis_family": "survival"}, sensitivity_specs=landmark_specs
        )
        == ("los_icu",)
    )
    assert (
        primary_cohort.cohort_optional_robustness_concepts(
            {"analysis_family": "causal_inference"}
        )
        == ("los_icu",)
    )

    # 1. Source provides los_icu -> carried in static_concepts for association & landmark.
    _mock_catalog(monkeypatch, with_los=True)
    assoc_study = {
        "modules": ["demographics", "vitals", "outcome"],
        "cohort": {},
        "analysis_design": _ASSOCIATION_DESIGN,
    }
    assoc_profile = research_launch_scientific._data_foundation_profile(
        export_path="/synthetic/with-los",
        study=assoc_study,
        target="death",
        primary_exposure="hr",
        covariates=("age", "sex"),
    )
    assert assoc_profile["static_concepts"] == ("age", "sex", "los_icu")
    assert assoc_profile["outcome_concepts"] == ("death",)
    assert assoc_profile["required_feature_concepts"] == ("hr",)

    landmark_profile = research_launch_scientific._data_foundation_profile(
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
        sensitivity_specs=landmark_specs,
    )
    assert landmark_profile["static_concepts"] == ("age", "sex", "los_icu")

    # Non-association families remain unchanged even when los_icu is present.
    descriptive_profile = research_launch_scientific._data_foundation_profile(
        export_path="/synthetic/with-los",
        study={
            "modules": ["demographics", "outcome"],
            "cohort": {},
            "analysis_design": {
                "analysis_family": "descriptive_epidemiology",
                "analysis_unit": "icu_stay",
                "variance_estimator": "model_based",
            },
        },
        target="death",
    )
    assert descriptive_profile["static_concepts"] == ("age", "sex")

    legacy_desc_profile = research_launch_scientific._data_foundation_profile(
        export_path="/synthetic/with-los",
        study={
            "modules": ["demographics", "outcome"],
            "cohort": {},
            "confirmations": {"plan_timing_descriptive_only": True},
        },
        target="death",
    )
    assert legacy_desc_profile["static_concepts"] == ("age", "sex")

    survival_landmark_profile = research_launch_scientific._data_foundation_profile(
        export_path="/synthetic/with-los",
        study={
            "modules": ["demographics", "vitals", "outcome"],
            "cohort": {},
            "analysis_design": {
                "analysis_family": "survival",
                "analysis_unit": "icu_stay",
                "variance_estimator": "model_based",
            },
        },
        target="death",
        primary_exposure="hr",
        sensitivity_specs=landmark_specs,
    )
    assert survival_landmark_profile["static_concepts"] == ("age", "sex", "los_icu")

    # Outcome module not configured -> no unrequested module pull.
    no_outcome_module_profile = research_launch_scientific._data_foundation_profile(
        export_path="/synthetic/with-los",
        study={
            "modules": ["demographics", "vitals"],
            "cohort": {},
            "analysis_design": _ASSOCIATION_DESIGN,
        },
        target=None,
        require_target=False,
        primary_exposure="hr",
    )
    assert no_outcome_module_profile["static_concepts"] == ("age", "sex")

    # 2. Source does NOT provide los_icu -> succeeds with unchanged roster.
    _mock_catalog(monkeypatch, with_los=False)
    no_los_profile = research_launch_scientific._data_foundation_profile(
        export_path="/synthetic/without-los",
        study=assoc_study,
        target="death",
        primary_exposure="hr",
        covariates=("age", "sex"),
    )
    assert no_los_profile["static_concepts"] == ("age", "sex")
    assert no_los_profile["outcome_concepts"] == ("death",)
    assert no_los_profile["required_feature_concepts"] == ("hr",)


def test_materialized_association_universe_carries_los_icu_with_dictionary_unit_as_non_analysis_column(
    tmp_path: Path,
) -> None:
    export_with = _write_synthetic_association_export(tmp_path / "export_with", with_los=True)
    export_without = _write_synthetic_association_export(
        tmp_path / "export_without", with_los=False
    )
    question = "Is admission age associated with in-hospital mortality after adjusting for sex?"

    def _materialize(export_dir: Path, out_dir: Path):
        study = {
            "id": "synthetic-assoc-study",
            "question": question,
            "data_source": {"path": str(export_dir), "database": "miiv"},
            "modules": ["demographics", "vitals", "outcome"],
            "cohort": {},
            "analysis_design": _ASSOCIATION_DESIGN,
            "covariate_selection": "exact",
            "covariates": ["sex"],
            "covariate_rationales": {
                "sex": "Baseline demographic attribute selected before analysis.",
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
            cohort_name="synthetic_assoc_cohort",
            database="miiv",
            target_outcome="death",
            outcome_columns=("death",),
            primary_exposure="age",
            user_preferences={
                "inferred_analysis_family": "association_study",
                "covariate_selection": "exact",
                "covariates": ["sex"],
                "covariate_rationales": study["covariate_rationales"],
                "covariate_temporal_roles": study["covariate_temporal_roles"],
                "data_constraints": json.dumps(
                    {
                        "analysis_design": _ASSOCIATION_DESIGN,
                        "materialization_window": {"anchor": "icu_admission", "hours": 24.0},
                    }
                ),
            },
        )
        return study, profile, context

    study_with, profile_with, ctx_with = _materialize(export_with, tmp_path / "out_with")
    study_without, profile_without, ctx_without = _materialize(
        export_without, tmp_path / "out_without"
    )

    # (a) Export with los_icu carries it in the roster with its dictionary unit ("days").
    assert "los_icu" in profile_with["static_concepts"]
    los_var = ctx_with.variable("los_icu")
    assert los_var is not None
    assert los_var.unit == "days"
    assert los_var.source_concept == "los_icu"

    # Never an analysis variable: ineligible as covariate, absent from outcomes, Table 1, and labels.
    assert "los_icu" not in ctx_with.cohort.outcome_columns
    assert ctx_with.primary_exposure == "age"
    term_authority = adjusted_model_term_planning_authority(
        ctx_with, [v.name for v in ctx_with.variables]
    )
    eligible_names = {row["name"] for row in term_authority["eligible_covariates"]}
    assert "los_icu" not in eligible_names
    assert resolve_ordinal_multi_outcome_contract(ctx_with) is None

    request = build_family_spec_request(
        ctx_with,
        analysis_types=("association_study",),
        variable_roster=[v.name for v in ctx_with.variables],
        allowed_literature_citation_keys=("strobe_2007", "record_2015"),
    )
    assert request.primary_exposure == "age"
    assert request.outcome == "death"
    assert request.exact_roster == ["sex"]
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
                clinical_rationale="Baseline demographic attribute selected before analysis.",
            )
        ],
        reader_display_labels=[
            {"key": "age", "value": "Age at ICU admission (years)"},
            {"key": "death", "value": "In-hospital mortality"},
            {"key": "sex", "value": "Patient sex"},
        ],
        roster_decision_note="Exact baseline covariate roster confirmed for synthetic association test.",
    )
    draft = build_baseline_association_skeleton(request, spec)
    selected_design = next(
        c for c in draft.outline.design_selection.candidates if c.disposition == "selected"
    )
    assert "los_icu" not in selected_design.required_variables
    table_one_step = next(m.step for m in draft.materializations if m.step.step_id == "table_one")
    assert "los_icu" not in [v.name for v in (table_one_step.table_one_variables or ())]
    primary_step = next(
        m.step for m in draft.materializations if m.step.step_id == "adjusted_association"
    )
    assert "los_icu" not in [t.name for t in (primary_step.model_terms or ())]
    assert "los_icu" not in primary_step.raw_inputs

    # Menu offers early-stay exclusion when los_icu is present.
    menu_with = {
        entry.spec_id: entry
        for entry in build_variant_menu(ctx_with, model_variables=["age", "death", "sex"])
    }
    assert menu_with[EARLY_STAY_SPEC_ID].available is True

    # (b) Export without los_icu is unchanged and keeps empty menu.
    assert "los_icu" not in profile_without["static_concepts"]
    assert ctx_without.variable("los_icu") is None
    menu_without = {
        entry.spec_id: entry
        for entry in build_variant_menu(ctx_without, model_variables=["age", "death", "sex"])
    }
    assert menu_without[EARLY_STAY_SPEC_ID].available is False

    # Study-config digest depends only on StudyContext fields (unchanged for identical configs),
    # while context_sha256 reflects the new roster column under existing approval-invalidation rules.
    assert study_contexts.scientific_configuration_sha256(
        {**study_with, "data_source": {"path": "/same", "database": "miiv"}}
    ) == study_contexts.scientific_configuration_sha256(
        {**study_without, "data_source": {"path": "/same", "database": "miiv"}}
    )
    assert canonical_sha256(ctx_with.model_dump(mode="json")) != canonical_sha256(
        ctx_without.model_dump(mode="json")
    )


def test_web_materialized_launch_with_implicit_outcome_does_not_promote_host_los_icu_to_analysis_outcome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the question does not match an explicit outcome phrase, the materialized
    Web launch still passes the configured target outcome so ``build_research_context``
    never guesses host-carried ``los_icu`` into ``cohort.outcome_columns``.
    """

    from easyicu import research_agent
    from easyicu.webserver import (
        provider_adapter,
        research_pipeline_run_preparation,
    )

    export_dir = _write_synthetic_association_export(tmp_path / "export", with_los=True)
    # Synthetic wording that does NOT match explicit_outcome_concepts().
    question = "Does admission age relate to the primary study endpoint?"
    assert research_launch_scientific.explicit_outcome_concepts(question) == ()

    actual_run = tmp_path / "actual_run"
    (actual_run / "evidence").mkdir(parents=True)
    (actual_run / "manifest.json").write_text(json.dumps({"readiness": {}}), encoding="utf-8")

    captured_run: dict[str, Any] = {}

    class FakePipeline:
        def run(self, **kwargs: Any) -> Any:
            captured_run.update(kwargs)
            return type("Result", (), {"manifest_path": actual_run / "manifest.json"})()

    monkeypatch.setattr(
        provider_adapter,
        "build_research_agent_provider_client",
        lambda *_a, **_kw: (
            ScriptedMockLLMClient([]),
            {"provider": "openai", "model": "synthetic-test"},
        ),
    )
    monkeypatch.setattr(
        research_pipeline_run_preparation,
        "_require_execution_runtime",
        lambda **_kw: "docker",
    )
    monkeypatch.setattr(
        research_pipeline_run_preparation,
        "_require_profile_dictionaries",
        lambda **_kw: None,
    )
    monkeypatch.setattr(
        research_agent.ResearchAgentPipeline,
        "from_config",
        lambda _config, *, services: FakePipeline(),
    )

    study = {
        "id": "synthetic-implicit-outcome",
        "revision": 1,
        "question": question,
        "data_source": {"path": str(export_dir), "database": "miiv"},
        "modules": ["demographics", "vitals", "outcome"],
        "cohort": {"preset": "all_icu"},
        "analysis_design": _ASSOCIATION_DESIGN,
        "covariate_selection": "exact",
        "covariates": ["sex"],
        "covariate_rationales": {
            "sex": "Baseline demographic confounder selected before analysis.",
        },
        "covariate_temporal_roles": {"sex": "baseline_static"},
        "execution_concepts": {
            "primary_exposure": "age",
            "outcome": "death",
            "covariates": ["sex"],
        },
    }

    runner = agent_pipeline_runs.make_research_pipeline_run_runner(
        export_path=str(export_dir),
        study_context=study,
        project_root=str(tmp_path / "projects"),
        provider={"provider": "openai", "external": True},
        provider_environment={"OPENAI_API_KEY": "test-key"},
        credential_source="pi_verified",
        budget_mode="full_reviewed",
        runner_image="easyicu-research-agent:test",
    )

    class Job:
        id = "job-implicit-outcome"
        cancel_requested = False

        def emit(self, _event: dict[str, Any]) -> None:
            return None

    runner(Job())

    assert captured_run["target_outcome"] == "death"
    assert captured_run["outcome_columns"] == ("death",)
    ctx = build_research_context(
        research_question=question,
        cohort=captured_run["cohort"],
        cohort_name="synthetic_implicit",
        database="miiv",
        target_outcome=captured_run["target_outcome"],
        outcome_columns=captured_run["outcome_columns"],
        primary_exposure=captured_run["primary_exposure"],
    )
    assert ctx.variable("los_icu") is not None
    assert ctx.variable("los_icu").unit == "days"
    assert ctx.cohort.outcome_columns == ["death"]
    assert "los_icu" not in ctx.cohort.outcome_columns
