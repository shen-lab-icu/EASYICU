"""Failing-first tests for host-side covariate operationalization & typed stop cards (U23).

Uses synthetic variable/column names only (no benchmark names or private data):
- (a) Unambiguous covariates (case/separator normalized concept id, dictionary alias,
      concept alias, verified single-stay sidecar binding) resolve host-side and record
      user-reviewable host-derived bindings on the projection and plan card.
- (b) Absent, ambiguous, or unreviewed repeated-summary covariates never invent a column
      and stop with a typed decision card carrying executable forward options (bind a
      verified candidate column, drop the covariate with limitation recorded, or
      regenerate/revise).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from easyicu.research_agent.planning.sensitivity_authority import (
    PrespecifiedSensitivitySpec,
)
from easyicu.webserver import study_contexts
from easyicu.webserver.pi_copilot import plan_decisions
from easyicu.webserver.scientific_runtime_projection import (
    WebScientificRuntimeProjectionError,
    compile_landmark_categorical_runtime_projection,
    compile_landmark_spline_runtime_projection,
    operational_covariates,
    resolve_operational_covariates,
)
from tests.support.covariate_decisions import assert_covariate_omission_option


def _landmark_specs(*, include_spline: bool = False):
    landmark = PrespecifiedSensitivitySpec.model_validate(
        {
            "spec_id": "landmark_24h_syn",
            "axis": "timing",
            "strategy": "landmark",
            "landmark_hours": 24,
            "require_alive_at_landmark": True,
            "exclude_negative_event_times": True,
            "event_time_variable": "death_time_hours",
            "observation_duration_variable": "hospital_followup_time_hours",
            "observation_duration_unit": "hours",
        }
    )
    if not include_spline:
        return (landmark,)
    spline = PrespecifiedSensitivitySpec.model_validate(
        {
            "spec_id": "syn_exposure_rcs",
            "axis": "functional_form",
            "strategy": "restricted_cubic_spline",
            "execution_variables": ["syn_exposure"],
        }
    )
    return (landmark, spline)


def _write_universe(tmp_path: Path, columns: dict[str, list], name: str = "universe.parquet") -> Path:
    path = tmp_path / name
    pd.DataFrame(columns).to_parquet(path, index=False)
    return path


def _base_landmark_columns(*, categorical_exposure: bool = True) -> dict[str, list]:
    exposure_vals = [False, True, False, True] if categorical_exposure else [1.2, 2.5, 3.8, 5.1]
    return {
        "syn_exposure": exposure_vals,
        "death": [0, 1, 0, 1],
        "death_time_hours": [float("nan"), 48.0, float("nan"), 72.0],
        "hospital_followup_time_hours": [96.0, 48.0, 120.0, 72.0],
        "syn_age": [52.0, 68.0, 44.0, 75.0],
        "syn_sex": ["F", "M", "F", "M"],
    }


def test_unambiguous_normalized_concept_id_resolves_host_side_and_lists_for_review(
    tmp_path: Path,
) -> None:
    universe = _write_universe(
        tmp_path,
        {
            **_base_landmark_columns(categorical_exposure=True),
            "syn_comorb_index": [1.0, 3.0, 2.0, 4.0],
        },
    )

    resolution = resolve_operational_covariates(
        universe,
        declared_covariates=("syn_age", "Syn-Comorb-Index"),
        operationalizations={},
    )

    assert resolution.resolved_columns == ("syn_age", "syn_comorb_index")
    assert len(resolution.host_derived_bindings) == 1
    binding = resolution.host_derived_bindings[0]
    assert binding.declared == "Syn-Comorb-Index"
    assert binding.materialized == "syn_comorb_index"
    assert binding.source == "host_derived"
    assert binding.resolution_basis == "normalized_concept_id"
    assert binding.user_reviewed is False

    projection = compile_landmark_categorical_runtime_projection(
        study={"covariate_selection": "exact"},
        sensitivity_specs=_landmark_specs(include_spline=False),
        primary_exposure="syn_exposure",
        primary_exposure_source="syn_exposure",
        target_outcome="death",
        declared_covariates=("syn_age", "Syn-Comorb-Index"),
        covariate_operationalizations={"Syn-Comorb-Index": "Syn-Comorb-Index"},
        target_is_event_status=True,
        universe_path=universe,
        scientific_configuration_sha256="a" * 64,
    )
    assert projection is not None
    assert projection.authority["required_adjustment_columns"] == ["syn_age", "syn_comorb_index"]
    assert len(projection.host_derived_covariate_bindings) == 1
    assert projection.host_derived_covariate_bindings[0]["declared"] == "Syn-Comorb-Index"
    assert projection.host_derived_covariate_bindings[0]["materialized"] == "syn_comorb_index"
    assert projection.host_derived_covariate_bindings[0]["user_reviewed"] is False

    card_rows = plan_decisions.host_derived_covariate_bindings_for_card(
        projection.host_derived_covariate_bindings
    )
    assert len(card_rows) == 1
    assert card_rows[0]["declared"] == "Syn-Comorb-Index"
    assert card_rows[0]["materialized"] == "syn_comorb_index"
    assert card_rows[0]["source"] == "host_derived"
    assert card_rows[0]["user_reviewed"] is False
    assert "Syn-Comorb-Index" in card_rows[0]["note_en"]
    assert "syn_comorb_index" in card_rows[0]["note_en"]


def test_unambiguous_dictionary_and_concept_aliases_resolve_host_side(
    tmp_path: Path,
) -> None:
    universe = _write_universe(
        tmp_path,
        {
            **_base_landmark_columns(categorical_exposure=False),
            "syn_biomarker": [0.8, 1.4, 2.1, 0.9],
            "syn_organ_score": [1.0, 2.0, 3.0, 1.0],
        },
    )
    synthetic_dict = {
        "syn_biomarker": ("Synthetic Biomarker Panel", "合成生物标志物", "mg/dL"),
        "syn_organ_score": ("Synthetic Organ Score", "合成器官评分", "0-4"),
    }
    synthetic_aliases = {
        "syn_marker_alias": "syn_biomarker",
    }

    resolution = resolve_operational_covariates(
        universe,
        declared_covariates=("syn_age", "syn_marker_alias", "Synthetic Organ Score"),
        operationalizations={},
        concept_dictionary=synthetic_dict,
        concept_aliases=synthetic_aliases,
    )

    assert resolution.resolved_columns == ("syn_age", "syn_biomarker", "syn_organ_score")
    by_declared = {item.declared: item for item in resolution.host_derived_bindings}
    assert set(by_declared) == {"syn_marker_alias", "Synthetic Organ Score"}
    assert by_declared["syn_marker_alias"].materialized == "syn_biomarker"
    assert by_declared["syn_marker_alias"].resolution_basis == "concept_alias"
    assert by_declared["Synthetic Organ Score"].materialized == "syn_organ_score"
    assert by_declared["Synthetic Organ Score"].resolution_basis == "dictionary_alias"
    assert all(item.user_reviewed is False for item in resolution.host_derived_bindings)


def test_ambiguous_covariate_stops_with_typed_card_and_executable_forward_options(
    tmp_path: Path,
) -> None:
    universe = _write_universe(
        tmp_path,
        {
            **_base_landmark_columns(categorical_exposure=False),
            "syn_panel_first": [1.0, 2.0, 3.0, 4.0],
            "syn_panel_max": [1.5, 2.8, 3.4, 4.9],
            "syn_panel_n": [2, 3, 2, 4],
            "syn_panel_measured": [1, 1, 1, 1],
            "syn_panel_first_time": [1.0, 2.0, 1.0, 3.0],
        },
    )

    with pytest.raises(WebScientificRuntimeProjectionError) as caught:
        compile_landmark_spline_runtime_projection(
            study={"covariate_selection": "exact"},
            sensitivity_specs=_landmark_specs(include_spline=True),
            primary_exposure="syn_exposure",
            primary_exposure_source="syn_exposure",
            target_outcome="death",
            declared_covariates=("syn_age", "syn_panel"),
            covariate_operationalizations={},
            target_is_event_status=True,
            universe_path=universe,
            scientific_configuration_sha256="b" * 64,
        )

    assert caught.value.code == "web_covariate_operationalization_required"
    details = caught.value.details
    assert details["missing_operationalizations"] == ["syn_panel"]
    assert details["field"] == "covariate_operationalizations"
    assert details["candidate_columns"]["syn_panel"] == ["syn_panel_first", "syn_panel_max"]
    assert details["resolution_status"]["syn_panel"] == "ambiguous"
    assert details["decision_code"] == plan_decisions.COVARIATE_OPERATIONALIZATION_DECISION

    card = details["decision_card"]
    assert card["decision_code"] == plan_decisions.COVARIATE_OPERATIONALIZATION_DECISION
    assert card["target_covariate"] == "syn_panel"
    assert len(card["card_sha256"]) == 64
    options = {row["option_id"]: row for row in card["options"]}
    assert "bind_column__syn_panel__syn_panel_first" in options
    assert "bind_column__syn_panel__syn_panel_max" in options
    assert_covariate_omission_option(card["options"], ["syn_panel"])
    assert "regenerate_plan_revise_covariates" in options
    assert options["bind_column__syn_panel__syn_panel_first"]["kind"] == "decision"
    assert options["bind_column__syn_panel__syn_panel_max"]["kind"] == "decision"
    assert options["regenerate_plan_revise_covariates"]["kind"] == "decision"
    assert options["regenerate_plan_revise_covariates"]["action"] == "revise_study"
    # Non-value metadata columns must never be offered as covariate bindings.
    assert not any("syn_panel_n" in oid or "syn_panel_measured" in oid or "first_time" in oid for oid in options)

    study = {
        "id": "study-u23-ambig",
        "covariates": ["syn_age", "syn_panel"],
        "covariate_selection": "exact",
        "covariate_authority": "user",
        "covariate_rationales": {
            "syn_age": "Baseline demographic confounder fixed at admission.",
            "syn_panel": "Baseline organ function confounder measured before landmark.",
        },
        "covariate_temporal_roles": {
            "syn_age": "baseline_static",
            "syn_panel": "at_or_before_time_zero",
        },
        "covariate_operationalizations": {},
        "execution_concepts": {"covariates": ["syn_age", "syn_panel"]},
        "confirmations": {},
    }

    # Choosing a candidate column compiles a valid binding and lets projection succeed.
    compiled_bind = plan_decisions.compile_plan_decision(
        decision_code=card["decision_code"],
        option_id="bind_column__syn_panel__syn_panel_first",
        study=study,
        agent_plan={},
        decision_card=card,
        card_sha256=card["card_sha256"],
    )
    assert compiled_bind.patch["covariate_operationalizations"]["syn_panel"] == "syn_panel_first"
    assert compiled_bind.next_action == "replan"

    bound_study = {**study, **compiled_bind.patch}
    assert plan_decisions.decision_is_resolved(bound_study, card["decision_code"]) is True
    resolved_after_bind = operational_covariates(
        universe,
        declared_covariates=tuple(bound_study["covariates"]),
        operationalizations=bound_study["covariate_operationalizations"],
    )
    assert resolved_after_bind == ("syn_age", "syn_panel_first")

    # Never allow binding an invented column that is not in candidate_columns.
    with pytest.raises(plan_decisions.PlanDecisionError) as invented_err:
        plan_decisions.compile_plan_decision(
            decision_code=card["decision_code"],
            option_id="bind_column__syn_panel__invented_column",
            study=study,
            agent_plan={},
            decision_card=card,
            card_sha256=card["card_sha256"],
        )
    assert invented_err.value.code == "plan_decision_option_unknown"


def test_absent_covariate_stops_with_drop_and_regenerate_options_and_never_invents_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(study_contexts, "_CONFIG_PATH", tmp_path / "contexts.json")
    universe = _write_universe(
        tmp_path,
        _base_landmark_columns(categorical_exposure=True),
    )

    with pytest.raises(WebScientificRuntimeProjectionError) as caught:
        compile_landmark_categorical_runtime_projection(
            study={"covariate_selection": "exact"},
            sensitivity_specs=_landmark_specs(include_spline=False),
            primary_exposure="syn_exposure",
            primary_exposure_source="syn_exposure",
            target_outcome="death",
            declared_covariates=("syn_age", "syn_absent_cov"),
            covariate_operationalizations={},
            target_is_event_status=True,
            universe_path=universe,
            scientific_configuration_sha256="c" * 64,
        )

    assert caught.value.code == "web_covariate_operationalization_required"
    details = caught.value.details
    assert details["missing_operationalizations"] == ["syn_absent_cov"]
    assert details["candidate_columns"]["syn_absent_cov"] == []
    assert details["resolution_status"]["syn_absent_cov"] == "absent"
    card = details["decision_card"]
    option_ids = [row["option_id"] for row in card["options"]]
    assert not any(oid.startswith("bind_column__") for oid in option_ids)
    omission = assert_covariate_omission_option(card["options"], ["syn_absent_cov"])
    assert "regenerate_plan_revise_covariates" in option_ids

    saved = study_contexts.upsert_context(
        {
            "id": "study-u23-absent",
            "question": "Assess syn_exposure and death adjusted for syn_age and syn_absent_cov.",
            "covariates": ["syn_age", "syn_absent_cov"],
            "covariate_selection": "exact",
            "covariate_authority": "user",
            "covariate_rationales": {
                "syn_age": "Baseline demographic confounder measured at admission.",
                "syn_absent_cov": "Requested clinical comorbidity baseline confounder.",
            },
            "covariate_temporal_roles": {
                "syn_age": "baseline_static",
                "syn_absent_cov": "baseline_static",
            },
            "covariate_operationalizations": {},
            "execution_concepts": {
                "primary_exposure": "syn_exposure",
                "outcome": "death",
                "covariates": ["syn_age", "syn_absent_cov"],
            },
        },
        active=True,
    )

    compiled_drop = plan_decisions.compile_plan_decision(
        decision_code=card["decision_code"],
        option_id=omission,
        study=saved,
        agent_plan={},
        decision_card=card,
        card_sha256=card["card_sha256"],
    )
    patch = {"id": saved["id"], **compiled_drop.patch}
    with pytest.raises(study_contexts.StudyContextError) as blocked:
        study_contexts.upsert_context(patch, expected_revision=int(saved["revision"]))
    assert blocked.value.detail["error"] == "study_covariate_omissions_server_owned"
    updated = study_contexts.upsert_context(
        patch,
        expected_revision=int(saved["revision"]),
        require_revision=True,
        lifecycle_write=False,
        _server_covariate_omissions_write=True,
    )
    assert updated["covariates"] == ["syn_age"]
    assert updated["execution_concepts"]["covariates"] == ["syn_age"]
    assert "syn_absent_cov" not in updated["covariate_rationales"]
    assert "syn_absent_cov" not in updated["covariate_temporal_roles"]
    assert updated["confirmations"][plan_decisions.COVARIATE_DROPPED_LIMITATION_KEY] is True
    assert updated["covariate_operationalization_omissions"] == {"syn_absent_cov": "absent"}
    assert plan_decisions.decision_is_resolved(updated, card["decision_code"]) is True

    projection = compile_landmark_categorical_runtime_projection(
        study=updated,
        sensitivity_specs=_landmark_specs(include_spline=False),
        primary_exposure="syn_exposure",
        primary_exposure_source="syn_exposure",
        target_outcome="death",
        declared_covariates=tuple(updated["covariates"]),
        covariate_operationalizations=updated["covariate_operationalizations"],
        target_is_event_status=True,
        universe_path=universe,
        scientific_configuration_sha256="c" * 64,
    )
    assert projection is not None
    assert projection.authority["required_adjustment_columns"] == ["syn_age"]
