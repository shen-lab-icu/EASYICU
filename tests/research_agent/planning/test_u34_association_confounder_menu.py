"""Failing-first synthetic tests for U34 association candidate-confounder menu.

Uses synthetic concept identifiers and a synthetic concept dictionary only; zero
benchmark variable names and zero patient rows.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from easyicu.research_agent.agents.family_spec_planner import (
    family_spec_response_shape,
    family_spec_structured_output_request,
    family_spec_user_prompt,
)
from easyicu.research_agent.agents.progressive_planner import (
    FAMILY_SPEC_STRATEGY,
    ProgressivePlannerAgent,
)
from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementMode,
    EvidenceStore,
)
from easyicu.research_agent.cohort.schema import (
    validate_plan_typed_bindings_against_context,
)
from easyicu.research_agent.contracts.endpoint import EndpointSpec
from easyicu.research_agent.orchestration.scientific_plan_review_gate import (
    SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID,
)
from easyicu.research_agent.planning.adjustment_authority import (
    AdjustmentSetAuthority,
    validate_plan_against_adjustment_authority,
)
from easyicu.research_agent.planning.family_spec import (
    FamilySpecError,
    build_family_spec_request,
    validate_family_plan_spec,
)
from easyicu.research_agent.planning.family_spec.contract import spec_from_mapping
from easyicu.research_agent.planning.scientific_review import (
    PUBLICATION_AUTHORITY_ONLY_FINDINGS,
    build_plan_scientific_review,
)
from easyicu.research_agent.planning.sensitivity_authority import (
    PrespecifiedSensitivitySpec,
)
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.reporting.manuscript_method_facts import (
    place_manuscript_method_facts,
)
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.plan_review_limitations import (
    PUBLICATION_AUTHORITY_LIMITATION_SENTENCES,
    audit_bound_plan_review_limitations,
    writer_plan_review_limitations,
)
from easyicu.research_agent.schema import (
    CohortDescriptor,
    ConceptDescriptor,
    MissingnessProfile,
    ResearchContext,
    TimeWindow,
    UserPreferences,
    VariableRole,
)
from easyicu.webserver.pi_copilot.plan_clinical_summary import project_clinical_summary
from easyicu.webserver.pi_copilot.plan_decisions import (
    compile_plan_decision,
    proposed_adjustment_set,
)


def _dict_entry(
    name: str,
    *,
    category: str,
    target: str | None = "id_tbl",
    units: list[str] | None = None,
    minimum: float | None = None,
    maximum: float | None = None,
    depends_on: list[str] | None = None,
    pre_admission_lookback_hours: float | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        category=category,
        target=target,
        units=units or [],
        minimum=minimum,
        maximum=maximum,
        depends_on=list(depends_on or ()),
        family=None,
        pre_admission_lookback_hours=pre_admission_lookback_hours,
        requires_explicit_opt_in=False,
    )


def _synthetic_dictionary() -> dict[str, SimpleNamespace]:
    return {
        "synth_demo_alpha": _dict_entry(
            "synth_demo_alpha", category="demographics", units=["years"], minimum=0.0, maximum=110.0
        ),
        "synth_demo_beta": _dict_entry("synth_demo_beta", category="demographics"),
        "synth_demo_gamma": _dict_entry("synth_demo_gamma", category="demographics"),
        "synth_demo_delta": _dict_entry("synth_demo_delta", category="demographics"),
        "synth_adm_sev_primary": _dict_entry(
            "synth_adm_sev_primary", category="severity", units=["points"], minimum=0.0, maximum=120.0
        ),
        "synth_adm_sev_secondary": _dict_entry(
            "synth_adm_sev_secondary", category="severity", units=["points"], minimum=0.0, maximum=60.0
        ),
        "synth_adm_sev_tertiary": _dict_entry(
            "synth_adm_sev_tertiary", category="severity", units=["points"], minimum=0.0, maximum=40.0
        ),
        "synth_pred_prob": _dict_entry(
            "synth_pred_prob", category="severity", units=["fraction"], minimum=0.0, maximum=1.0
        ),
        "synth_comorb_primary": _dict_entry(
            "synth_comorb_primary",
            category="comorbidity",
            units=["points"],
            minimum=0.0,
            maximum=30.0,
            pre_admission_lookback_hours=8760.0,
        ),
        "synth_comorb_secondary": _dict_entry(
            "synth_comorb_secondary",
            category="comorbidity",
            units=["points"],
            minimum=0.0,
            maximum=20.0,
            pre_admission_lookback_hours=8760.0,
        ),
        "synth_comorb_tertiary": _dict_entry(
            "synth_comorb_tertiary",
            category="comorbidity",
            units=["points"],
            minimum=0.0,
            maximum=15.0,
            pre_admission_lookback_hours=8760.0,
        ),
        "synth_post_exp_sev": _dict_entry(
            "synth_post_exp_sev", category="severity", units=["points"], minimum=0.0, maximum=100.0
        ),
        "synth_outcome_driver": _dict_entry(
            "synth_outcome_driver", category="severity", units=["points"], minimum=0.0, maximum=50.0
        ),
        "synth_exposure_driver": _dict_entry(
            "synth_exposure_driver", category="severity", units=["points"], minimum=0.0, maximum=50.0
        ),
        "synth_sparse_sev": _dict_entry(
            "synth_sparse_sev", category="severity", units=["points"], minimum=0.0, maximum=50.0
        ),
        "synth_binary_event": _dict_entry(
            "synth_binary_event",
            category="outcome",
            target=None,
            depends_on=["synth_outcome_driver"],
        ),
    }


def _baseline_association_context(
    *,
    include_severity: bool = True,
    include_comorbidity: bool = True,
    include_disqualifiers: bool = True,
    include_overflow: bool = False,
    explicit_covariates: list[str] | None = None,
) -> ResearchContext:
    complete = MissingnessProfile(n_total=240, n_missing=0, fraction_missing=0.0)
    usable = MissingnessProfile(n_total=240, n_missing=24, fraction_missing=0.10)
    sparse = MissingnessProfile(n_total=240, n_missing=156, fraction_missing=0.65)

    variables: list[ConceptDescriptor] = [
        ConceptDescriptor(name="stay_id", role=VariableRole.ID, dtype="int64"),
        ConceptDescriptor(
            name="synth_exposure_group",
            description="Synthetic baseline binary exposure status at ICU admission.",
            role=VariableRole.OTHER,
            dtype="int64",
            derived_from_concepts=["synth_exposure_driver"] if include_disqualifiers else [],
            observed_domain={"levels": [0, 1], "n_unique": 2, "is_binary": True},
            missingness=complete,
        ),
        ConceptDescriptor(
            name="synth_demo_alpha",
            description="Synthetic continuous baseline demographic attribute.",
            role=VariableRole.DEMOGRAPHIC,
            dtype="float64",
            unit="years",
            source_concept="synth_demo_alpha",
            missingness=complete,
        ),
        ConceptDescriptor(
            name="synth_demo_beta",
            description="Synthetic binary baseline demographic attribute.",
            role=VariableRole.DEMOGRAPHIC,
            dtype="int64",
            source_concept="synth_demo_beta",
            observed_domain={"levels": [0, 1], "n_unique": 2, "is_binary": True},
            missingness=complete,
        ),
        ConceptDescriptor(
            name="synth_binary_event",
            description="Synthetic binary hospital event outcome.",
            role=VariableRole.OUTCOME,
            dtype="int64",
            source_concept="synth_binary_event",
            derived_from_concepts=["synth_outcome_driver"] if include_disqualifiers else [],
            observed_domain={"levels": [0, 1], "n_unique": 2, "is_binary": True},
            missingness=complete,
        ),
    ]
    if include_severity:
        variables.append(
            ConceptDescriptor(
                name="synth_adm_sev_primary",
                description="Synthetic pre-exposure admission severity score.",
                role=VariableRole.COMPOSITE_SCORE,
                dtype="float64",
                source_concept="synth_adm_sev_primary",
                analysis_window="icu_admission[0,0]h",
                missingness=usable,
            )
        )
    if include_comorbidity:
        variables.append(
            ConceptDescriptor(
                name="synth_comorb_primary",
                description="Synthetic pre-admission chronic comorbidity burden index.",
                role=VariableRole.OTHER,
                dtype="float64",
                source_concept="synth_comorb_primary",
                temporal_resolution="pre_admission",
                missingness=complete,
            )
        )
    if include_disqualifiers:
        variables.extend(
            [
                ConceptDescriptor(
                    name="synth_post_exp_sev",
                    description="Synthetic severity score measured after time zero.",
                    role=VariableRole.COMPOSITE_SCORE,
                    dtype="float64",
                    source_concept="synth_post_exp_sev",
                    analysis_window="icu_admission[24,48]h",
                    missingness=complete,
                ),
                ConceptDescriptor(
                    name="synth_outcome_driver",
                    description="Synthetic severity score that defines the binary outcome.",
                    role=VariableRole.COMPOSITE_SCORE,
                    dtype="float64",
                    source_concept="synth_outcome_driver",
                    analysis_window="icu_admission[0,0]h",
                    missingness=complete,
                ),
                ConceptDescriptor(
                    name="synth_exposure_driver",
                    description="Synthetic severity score that defines the exposure.",
                    role=VariableRole.COMPOSITE_SCORE,
                    dtype="float64",
                    source_concept="synth_exposure_driver",
                    analysis_window="icu_admission[0,0]h",
                    missingness=complete,
                ),
                ConceptDescriptor(
                    name="synth_pred_prob",
                    description="Synthetic predicted event probability fraction.",
                    role=VariableRole.OTHER,
                    dtype="float64",
                    source_concept="synth_pred_prob",
                    analysis_window="icu_admission[0,0]h",
                    missingness=complete,
                ),
                ConceptDescriptor(
                    name="synth_sparse_sev",
                    description="Synthetic admission severity score with excessive missingness.",
                    role=VariableRole.COMPOSITE_SCORE,
                    dtype="float64",
                    source_concept="synth_sparse_sev",
                    analysis_window="icu_admission[0,0]h",
                    missingness=sparse,
                ),
                ConceptDescriptor(
                    name="synth_mediator_tx",
                    description="Synthetic clinical intervention acting as mediator.",
                    role=VariableRole.INTERVENTION,
                    dtype="int64",
                    analysis_window="icu_admission[0,0]h",
                    observed_domain={"levels": [0, 1], "n_unique": 2, "is_binary": True},
                    missingness=complete,
                ),
            ]
        )
    if include_overflow:
        variables.extend(
            [
                ConceptDescriptor(
                    name="synth_demo_gamma",
                    description="Synthetic categorical demographic attribute gamma.",
                    role=VariableRole.DEMOGRAPHIC,
                    dtype="string",
                    source_concept="synth_demo_gamma",
                    observed_domain={"levels": ["a", "b", "c"], "n_unique": 3},
                    missingness=complete,
                ),
                ConceptDescriptor(
                    name="synth_demo_delta",
                    description="Synthetic continuous demographic attribute delta.",
                    role=VariableRole.DEMOGRAPHIC,
                    dtype="float64",
                    source_concept="synth_demo_delta",
                    missingness=complete,
                ),
                ConceptDescriptor(
                    name="synth_adm_sev_secondary",
                    description="Synthetic second admission severity score.",
                    role=VariableRole.COMPOSITE_SCORE,
                    dtype="float64",
                    source_concept="synth_adm_sev_secondary",
                    analysis_window="icu_admission[0,0]h",
                    missingness=complete,
                ),
                ConceptDescriptor(
                    name="synth_adm_sev_tertiary",
                    description="Synthetic third admission severity score.",
                    role=VariableRole.COMPOSITE_SCORE,
                    dtype="float64",
                    source_concept="synth_adm_sev_tertiary",
                    analysis_window="icu_admission[0,0]h",
                    missingness=complete,
                ),
                ConceptDescriptor(
                    name="synth_comorb_secondary",
                    description="Synthetic second pre-admission comorbidity index.",
                    role=VariableRole.OTHER,
                    dtype="float64",
                    source_concept="synth_comorb_secondary",
                    temporal_resolution="pre_admission",
                    missingness=complete,
                ),
                ConceptDescriptor(
                    name="synth_comorb_tertiary",
                    description="Synthetic third pre-admission comorbidity index.",
                    role=VariableRole.OTHER,
                    dtype="float64",
                    source_concept="synth_comorb_tertiary",
                    temporal_resolution="pre_admission",
                    missingness=complete,
                ),
            ]
        )

    if explicit_covariates is not None:
        prefs = UserPreferences(
            inferred_analysis_family="association_study",
            covariate_selection="exact",
            covariate_authority="user",
            covariates=list(explicit_covariates),
            covariate_rationales={
                name: f"Explicit researcher-selected baseline covariate {name}."
                for name in explicit_covariates
            },
            covariate_temporal_roles={name: "baseline_static" for name in explicit_covariates},
            covariate_operationalizations={name: name for name in explicit_covariates},
            data_constraints=json.dumps({"confirmations": {"extraction_completed": True}}),
        )
    else:
        prefs = UserPreferences(
            inferred_analysis_family="association_study",
            covariate_selection="planner_selectable",
            data_constraints=json.dumps({"confirmations": {"extraction_completed": True}}),
        )

    return ResearchContext(
        research_question="Estimate the association between synth_exposure_group and synth_binary_event.",
        cohort=CohortDescriptor(
            cohort_name="synthetic_u34_cohort",
            database="synthetic",
            n_stays=240,
            id_columns=["stay_id"],
            outcome_columns=["synth_binary_event"],
            requested_outcome_columns=["synth_binary_event"],
            provenance={
                "database": "synthetic",
                "analysis_unit": "icu_stay",
                "stay_id_columns": ["stay_id"],
                "patient_id_columns": [],
                "patient_identity_available": False,
                "evidence_stage": "metadata_only_planning",
                "patient_rows_read": False,
            },
        ),
        variables=variables,
        primary_exposure="synth_exposure_group",
        target_outcome="synth_binary_event",
        endpoint=EndpointSpec(
            name="synth_binary_event",
            kind="binary",
            absence_semantics="no_absent_rows",
            levels=[0, 1],
        ),
        user_preferences=prefs,
    )


def _landmark_association_context() -> ResearchContext:
    complete = MissingnessProfile(n_total=300, n_missing=0, fraction_missing=0.0)
    constraints = {
        "analysis_design": {
            "analysis_family": "association_study",
            "analysis_unit": "icu_stay",
            "variance_estimator": "model_based",
        },
        "stated_adjustments": [],
        "confirmations": {"extraction_completed": True},
    }
    return ResearchContext(
        research_question=(
            "Estimate the association of synth_window_stage in the first 24 h with "
            "synth_binary_event after a 24 h landmark."
        ),
        cohort=CohortDescriptor(
            cohort_name="synthetic_u34_landmark",
            database="synthetic",
            n_stays=300,
            id_columns=["stay_id"],
            outcome_columns=["synth_binary_event"],
            requested_outcome_columns=["synth_binary_event"],
            provenance={
                "database": "synthetic",
                "analysis_unit": "icu_stay",
                "stay_id_columns": ["stay_id"],
                "patient_id_columns": [],
                "patient_identity_available": False,
                "evidence_stage": "metadata_only_planning",
                "patient_rows_read": False,
            },
        ),
        variables=[
            ConceptDescriptor(name="stay_id", role=VariableRole.ID, dtype="int64"),
            ConceptDescriptor(
                name="synth_window_stage",
                description="Synthetic categorical exposure ascertained in the first 24 h.",
                role=VariableRole.ORDINAL_SCORE,
                dtype="int64",
                is_ordinal=True,
                ordinal_levels=[0, 1, 2],
                observed_domain={"levels": [0, 1, 2], "n_unique": 3},
                analysis_window="icu_admission[0,24]h",
                missingness=complete,
            ),
            ConceptDescriptor(
                name="synth_demo_alpha",
                description="Synthetic baseline demographic alpha.",
                role=VariableRole.DEMOGRAPHIC,
                dtype="float64",
                source_concept="synth_demo_alpha",
                missingness=complete,
            ),
            ConceptDescriptor(
                name="synth_demo_beta",
                description="Synthetic baseline demographic beta.",
                role=VariableRole.DEMOGRAPHIC,
                dtype="int64",
                source_concept="synth_demo_beta",
                observed_domain={"levels": [0, 1], "n_unique": 2, "is_binary": True},
                missingness=complete,
            ),
            ConceptDescriptor(
                name="synth_adm_sev_primary",
                description="Synthetic pre-landmark illness severity score.",
                role=VariableRole.COMPOSITE_SCORE,
                dtype="float64",
                source_concept="synth_adm_sev_primary",
                analysis_window="icu_admission[0,24]h",
                missingness=complete,
            ),
            ConceptDescriptor(
                name="synth_comorb_primary",
                description="Synthetic pre-admission comorbidity burden score.",
                role=VariableRole.OTHER,
                dtype="float64",
                source_concept="synth_comorb_primary",
                temporal_resolution="pre_admission",
                missingness=complete,
            ),
            ConceptDescriptor(
                name="synth_post_exp_sev",
                description="Synthetic post-landmark severity score (must be excluded).",
                role=VariableRole.COMPOSITE_SCORE,
                dtype="float64",
                source_concept="synth_post_exp_sev",
                analysis_window="icu_admission[24,72]h",
                missingness=complete,
            ),
            ConceptDescriptor(
                name="synth_outcome_driver",
                description="Synthetic severity component defining the outcome.",
                role=VariableRole.COMPOSITE_SCORE,
                dtype="float64",
                source_concept="synth_outcome_driver",
                analysis_window="icu_admission[0,24]h",
                missingness=complete,
            ),
            ConceptDescriptor(
                name="synth_event_time_h",
                role=VariableRole.TIME,
                dtype="float64",
            ),
            ConceptDescriptor(
                name="synth_followup_h",
                role=VariableRole.OTHER,
                dtype="float64",
            ),
            ConceptDescriptor(
                name="synth_binary_event",
                description="Synthetic binary post-landmark outcome.",
                role=VariableRole.OUTCOME,
                dtype="int64",
                source_concept="synth_binary_event",
                derived_from_concepts=["synth_outcome_driver"],
                observed_domain={"levels": [0, 1], "n_unique": 2, "is_binary": True},
                missingness=complete,
            ),
        ],
        time_windows=[
            TimeWindow(
                name="first_24h",
                anchor="icu_admission",
                start_hours=0.0,
                end_hours=24.0,
            )
        ],
        primary_exposure="synth_window_stage",
        target_outcome="synth_binary_event",
        endpoint=EndpointSpec(
            name="synth_binary_event",
            kind="binary",
            absence_semantics="no_absent_rows",
            levels=[0, 1],
        ),
        user_preferences=UserPreferences(
            inferred_analysis_family="association_study",
            covariate_selection="planner_selectable",
            landmark_hours=24.0,
            data_constraints=json.dumps(constraints),
            sensitivity_specs=[
                PrespecifiedSensitivitySpec(
                    spec_id="landmark_24h_primary",
                    axis="timing",
                    strategy="landmark",
                    execution_variables=("synth_event_time_h", "synth_followup_h"),
                    landmark_hours=24.0,
                    require_alive_at_landmark=True,
                    exclude_negative_event_times=True,
                    event_time_variable="synth_event_time_h",
                    observation_duration_variable="synth_followup_h",
                    observation_duration_unit="hours",
                )
            ],
        ),
    )


def _patch_dictionary(monkeypatch: pytest.MonkeyPatch) -> None:
    from easyicu.research_agent.planning import confounder_menu

    monkeypatch.setattr(confounder_menu, "load_confounder_dictionary", _synthetic_dictionary)


def _spec_payload_for_request(
    request,
    *,
    menu_decisions: list[dict] | None = None,
    adjustment_set: list[dict] | None = None,
) -> dict:
    payload = {
        "schema_version": "easyicu.family_plan_spec/1",
        "family_id": request.family_id,
        "request_sha256": request.request_sha256,
        "adjustment_set": adjustment_set or [],
        "reader_display_labels": [
            {"key": key, "value": "Synthetic " + key.replace("_", " ")}
            for key in request.required_reader_label_keys
        ],
        "comparator_applications": [],
        "roster_decision_note": "Follow the host candidate-confounder menu and qualification rules.",
    }
    if menu_decisions is not None:
        payload["confounder_menu_decisions"] = menu_decisions
    return payload


def _include_all_decisions(request) -> list[dict]:
    return [
        {
            "name": item.name,
            "decision": "include",
            "exclusion_reason_code": None,
            "rationale": f"Include pre-exposure {item.category} confounder {item.name} in the primary model.",
        }
        for item in request.confounder_menu
    ]


def test_menu_includes_baseline_severity_and_comorbidity_and_excludes_disqualified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from easyicu.research_agent.planning.confounder_menu import (
        DEFAULT_MAX_MENU_COVARIATES,
        build_association_confounder_menu,
    )

    _patch_dictionary(monkeypatch)
    context = _baseline_association_context(
        include_severity=True,
        include_comorbidity=True,
        include_disqualifiers=True,
    )

    menu = build_association_confounder_menu(context)
    names = [item.name for item in menu.candidates]

    assert "synth_demo_alpha" in names
    assert "synth_demo_beta" in names
    assert "synth_adm_sev_primary" in names
    assert "synth_comorb_primary" in names
    assert len(names) <= DEFAULT_MAX_MENU_COVARIATES
    assert menu.unavailable_categories == ()

    # Every disqualifying candidate must be excluded with a typed reason.
    disqualified = {item.name: item.reason_code for item in menu.disqualified}
    assert "synth_post_exp_sev" not in names
    assert disqualified["synth_post_exp_sev"] == "post_exposure_or_after_time_zero"
    assert "synth_outcome_driver" not in names
    assert disqualified["synth_outcome_driver"] == "outcome_or_outcome_component"
    assert "synth_exposure_driver" not in names
    assert disqualified["synth_exposure_driver"] == "exposure_or_exposure_component"
    assert "synth_pred_prob" not in names
    assert disqualified["synth_pred_prob"] == "predicted_outcome_probability"
    assert "synth_sparse_sev" not in names
    assert disqualified["synth_sparse_sev"] == "unusable_missingness"
    assert "synth_mediator_tx" not in names
    assert disqualified["synth_mediator_tx"] == "mediator_or_intervention"


def test_menu_enforces_overadjustment_bound_with_category_balance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from easyicu.research_agent.planning.confounder_menu import (
        DEFAULT_MAX_MENU_COVARIATES,
        build_association_confounder_menu,
    )

    _patch_dictionary(monkeypatch)
    context = _baseline_association_context(
        include_severity=True,
        include_comorbidity=True,
        include_disqualifiers=False,
        include_overflow=True,
    )

    menu = build_association_confounder_menu(context)
    categories = [item.category for item in menu.candidates]

    assert len(menu.candidates) == DEFAULT_MAX_MENU_COVARIATES
    assert "demographic" in categories
    assert "baseline_severity" in categories
    assert "comorbidity" in categories
    assert len(menu.overflow_candidates) >= 1


def test_planner_prompt_and_contract_require_include_or_typed_exclusion_and_compile_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dictionary(monkeypatch)
    context = _baseline_association_context(
        include_severity=True,
        include_comorbidity=True,
        include_disqualifiers=True,
    )

    request = build_family_spec_request(
        context,
        analysis_types=("association_study",),
        variable_roster=[v.name for v in context.variables],
        allowed_literature_citation_keys=(),
        required_primary_cohort_selection_mode="all_input_rows",
    )
    menu_names = [item.name for item in request.confounder_menu]
    assert set(menu_names) == {
        "synth_demo_alpha",
        "synth_demo_beta",
        "synth_adm_sev_primary",
        "synth_comorb_primary",
    }

    # Prompt, written response shape, and strict schema all present the menu & rules.
    prompt = family_spec_user_prompt(
        request,
        context=context,
        variable_descriptions={v.name: v.description or v.name for v in context.variables},
    )
    assert "Candidate confounder menu" in prompt
    assert "synth_adm_sev_primary" in prompt
    assert "synth_comorb_primary" in prompt
    assert "post-exposure" in prompt.casefold()
    shape = family_spec_response_shape(request)
    assert "confounder_menu_decisions" in shape
    strict_schema = json.loads(family_spec_structured_output_request(request).schema_json)
    assert "confounder_menu_decisions" in strict_schema["required"]

    # Partial menu decisions omitting a candidate are rejected.
    incomplete_decisions = _include_all_decisions(request)[:-1]
    with pytest.raises(FamilySpecError, match="confounder_menu_incomplete"):
        validate_family_plan_spec(
            spec_from_mapping(_spec_payload_for_request(request, menu_decisions=incomplete_decisions)),
            request,
        )

    # Excluding a candidate without a typed reason code is rejected.
    untyped_exclusion = _include_all_decisions(request)
    untyped_exclusion[-1] = {
        "name": untyped_exclusion[-1]["name"],
        "decision": "exclude",
        "exclusion_reason_code": None,
        "rationale": "Excluding this candidate without providing a typed reason code.",
    }
    with pytest.raises(FamilySpecError, match="confounder_menu_exclusion_reason_missing"):
        validate_family_plan_spec(
            spec_from_mapping(_spec_payload_for_request(request, menu_decisions=untyped_exclusion)),
            request,
        )

    # Full include compiles end-to-end, passes unchanged typed-binding & authority checks,
    # and projects cleanly onto the plan card & accept_proposed_adjustment patch.
    payload = _spec_payload_for_request(request, menu_decisions=_include_all_decisions(request))
    llm = ScriptedMockLLMClient([json.dumps(payload)])
    attempt = ProgressivePlannerAgent(llm).run_attempt(
        context,
        planner_strategy=FAMILY_SPEC_STRATEGY,
        allowed_literature_citation_keys=(),
        required_primary_cohort_selection_mode="all_input_rows",
        planning_contract_context="",
    )
    plan = attempt.output
    primary = next(s for s in plan.steps if s.planned_analysis_role == "primary")
    covariates = primary.model_requirements[0].covariates
    assert set(covariates) == set(menu_names)
    assert "synth_post_exp_sev" not in covariates
    assert "synth_outcome_driver" not in covariates

    # Unchanged typed-binding validator and adjustment authority validator must both pass.
    validate_plan_typed_bindings_against_context(plan=plan, context=context)
    validate_plan_against_adjustment_authority(plan=plan, context=context)

    # Plan card projection reuses existing adjustment-set display cleanly.
    plan_dict = plan.model_dump(mode="json")
    assert proposed_adjustment_set(plan_dict) == covariates
    summary = project_clinical_summary(plan_dict)
    adjustment_row = next(row for row in summary["lines"] if row["key"] == "adjustment")
    assert [item["concept"] for item in adjustment_row["variables"]] == covariates
    compiled_decision = compile_plan_decision(
        decision_code="ADJUSTMENT_SET_NOT_USER_CONFIRMED",
        option_id="accept_proposed_adjustment",
        study={"execution_concepts": {"primary_exposure": "synth_exposure_group", "outcome": "synth_binary_event"}},
        agent_plan=plan_dict,
    )
    assert compiled_decision.patch["covariates"] == covariates
    assert compiled_decision.patch["covariate_temporal_roles"]["synth_adm_sev_primary"] == (
        primary.model_requirements[0].covariate_temporal_roles["synth_adm_sev_primary"]
    )


def test_planner_typed_exclusion_is_honored_and_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dictionary(monkeypatch)
    context = _baseline_association_context(
        include_severity=True,
        include_comorbidity=True,
        include_disqualifiers=False,
    )
    request = build_family_spec_request(
        context,
        analysis_types=("association_study",),
        variable_roster=[v.name for v in context.variables],
        allowed_literature_citation_keys=(),
        required_primary_cohort_selection_mode="all_input_rows",
    )
    decisions = _include_all_decisions(request)
    for item in decisions:
        if item["name"] == "synth_comorb_primary":
            item["decision"] = "exclude"
            item["exclusion_reason_code"] = "redundant_severity_or_comorbidity_measure"
            item["rationale"] = (
                "Baseline admission severity already captures the acute and chronic physiological reserve."
            )
    payload = _spec_payload_for_request(request, menu_decisions=decisions)
    llm = ScriptedMockLLMClient([json.dumps(payload)])
    plan = ProgressivePlannerAgent(llm).run_attempt(
        context,
        planner_strategy=FAMILY_SPEC_STRATEGY,
        allowed_literature_citation_keys=(),
        required_primary_cohort_selection_mode="all_input_rows",
        planning_contract_context="",
    ).output

    primary = next(s for s in plan.steps if s.planned_analysis_role == "primary")
    assert "synth_adm_sev_primary" in primary.model_requirements[0].covariates
    assert "synth_comorb_primary" not in primary.model_requirements[0].covariates
    assert "redundant_severity_or_comorbidity_measure" in (plan.rationale or "")
    validate_plan_typed_bindings_against_context(plan=plan, context=context)
    validate_plan_against_adjustment_authority(plan=plan, context=context)


def test_landmark_association_menu_includes_pre_landmark_severity_and_comorbidity_and_compiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_dictionary(monkeypatch)
    context = _landmark_association_context()
    request = build_family_spec_request(
        context,
        analysis_types=("association_study",),
        variable_roster=[v.name for v in context.variables],
        allowed_literature_citation_keys=(),
        required_primary_cohort_selection_mode="all_input_rows",
    )
    menu_names = [item.name for item in request.confounder_menu]
    assert "synth_adm_sev_primary" in menu_names
    assert "synth_comorb_primary" in menu_names
    assert "synth_post_exp_sev" not in menu_names
    assert "synth_outcome_driver" not in menu_names

    payload = _spec_payload_for_request(request, menu_decisions=_include_all_decisions(request))
    llm = ScriptedMockLLMClient([json.dumps(payload)])
    plan = ProgressivePlannerAgent(llm).run_attempt(
        context,
        planner_strategy=FAMILY_SPEC_STRATEGY,
        allowed_literature_citation_keys=(),
        required_primary_cohort_selection_mode="all_input_rows",
        planning_contract_context="",
    ).output
    primary = next(s for s in plan.steps if s.planned_analysis_role == "primary")
    assert set(primary.model_requirements[0].covariates) == set(menu_names)
    validate_plan_typed_bindings_against_context(plan=plan, context=context)
    validate_plan_against_adjustment_authority(plan=plan, context=context)


def test_unavailable_categories_adjust_for_demographics_and_emit_nonblocking_limitations(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_dictionary(monkeypatch)
    context = _baseline_association_context(
        include_severity=False,
        include_comorbidity=False,
        include_disqualifiers=False,
    )
    request = build_family_spec_request(
        context,
        analysis_types=("association_study",),
        variable_roster=[v.name for v in context.variables],
        allowed_literature_citation_keys=(),
        required_primary_cohort_selection_mode="all_input_rows",
    )
    assert request.exact_roster == ["synth_demo_alpha", "synth_demo_beta"]
    assert set(request.confounder_menu_unavailable_categories) == {
        "baseline_severity",
        "comorbidity",
    }

    payload = _spec_payload_for_request(request, menu_decisions=_include_all_decisions(request))
    llm = ScriptedMockLLMClient([json.dumps(payload)])
    plan = ProgressivePlannerAgent(llm).run_attempt(
        context,
        planner_strategy=FAMILY_SPEC_STRATEGY,
        allowed_literature_citation_keys=(),
        required_primary_cohort_selection_mode="all_input_rows",
        planning_contract_context="",
    ).output
    validate_plan_typed_bindings_against_context(plan=plan, context=context)

    review = build_plan_scientific_review(context=context, plan=plan)
    finding_codes = {item.code for item in review.findings}
    assert "BASELINE_SEVERITY_CONFOUNDER_UNAVAILABLE" in finding_codes
    assert "COMORBIDITY_CONFOUNDER_UNAVAILABLE" in finding_codes
    for code in ("BASELINE_SEVERITY_CONFOUNDER_UNAVAILABLE", "COMORBIDITY_CONFOUNDER_UNAVAILABLE"):
        finding = next(item for item in review.findings if item.code == code)
        assert finding.severity == "major"
        assert finding.requires_user_authorization is False
        assert code in PUBLICATION_AUTHORITY_ONLY_FINDINGS
        assert code in PUBLICATION_AUTHORITY_LIMITATION_SENTENCES

    # Verify automatic Class-B Limitations emission and strict provenance survival.
    review_path = tmp_path / "scientific_plan_review.json"
    review_path.write_text(review.model_dump_json(indent=2), encoding="utf-8")
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    store.register_file(
        kind="log",
        source_path=review_path,
        description="Synthetic scientific plan review for unavailable confounder categories.",
        evidence_id=SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID,
        producer="plan_scientific_review",
        generation_mode="deterministic_skill",
    )
    limitations, failure = writer_plan_review_limitations(store)
    assert failure is None
    limitation_by_code = {item.code: item.text for item in limitations}
    assert "BASELINE_SEVERITY_CONFOUNDER_UNAVAILABLE" in limitation_by_code
    assert "COMORBIDITY_CONFOUNDER_UNAVAILABLE" in limitation_by_code
    assert "severity" in limitation_by_code["BASELINE_SEVERITY_CONFOUNDER_UNAVAILABLE"].casefold()
    assert "comorbidity" in limitation_by_code["COMORBIDITY_CONFOUNDER_UNAVAILABLE"].casefold()

    placed, _ = place_manuscript_method_facts(
        "## Limitations\n\nThis study is observational.\n\n## Conclusion\n",
        limitations,
    )
    safe, removed = store.enforce_evidence_bound_scaffold(placed, per_step_records=[])
    assert not removed
    bound = store.bind_manuscript(safe, per_step_records=[])
    _, _, untraced = bind_numeric_values(bound, evidence=store, per_step_records=[])
    assert not untraced
    assert audit_bound_plan_review_limitations(bound, evidence=store, per_step_records=[]) is None


@pytest.mark.parametrize("explicit_roster", [["synth_demo_beta"], []])
def test_explicit_user_covariate_list_is_kept_verbatim_with_limitations_note_only(
    monkeypatch: pytest.MonkeyPatch,
    explicit_roster: list[str],
) -> None:
    _patch_dictionary(monkeypatch)
    context = _baseline_association_context(
        include_severity=True,
        include_comorbidity=True,
        include_disqualifiers=False,
        explicit_covariates=explicit_roster,
    )
    authority = AdjustmentSetAuthority.from_context(context)
    assert authority.selection == "exact"
    assert authority.authority == "user"
    assert authority.operational_covariates == tuple(explicit_roster)

    request = build_family_spec_request(
        context,
        analysis_types=("association_study",),
        variable_roster=[v.name for v in context.variables],
        allowed_literature_citation_keys=(),
        required_primary_cohort_selection_mode="all_input_rows",
    )
    assert request.exact_roster == explicit_roster
    assert request.confounder_menu == []

    payload = _spec_payload_for_request(request)
    llm = ScriptedMockLLMClient([json.dumps(payload)])
    plan = ProgressivePlannerAgent(llm).run_attempt(
        context,
        planner_strategy=FAMILY_SPEC_STRATEGY,
        allowed_literature_citation_keys=(),
        required_primary_cohort_selection_mode="all_input_rows",
        planning_contract_context="",
    ).output
    primary = next(s for s in plan.steps if s.planned_analysis_role == "primary")
    assert primary.model_requirements[0].covariates == explicit_roster
    validate_plan_typed_bindings_against_context(plan=plan, context=context)
    validate_plan_against_adjustment_authority(plan=plan, context=context)

    review = build_plan_scientific_review(context=context, plan=plan)
    codes = {item.code for item in review.findings}
    assert "EXPLICIT_ADJUSTMENT_OMITS_MENU_CONFOUNDER_CATEGORIES" in codes
    finding = next(
        item for item in review.findings if item.code == "EXPLICIT_ADJUSTMENT_OMITS_MENU_CONFOUNDER_CATEGORIES"
    )
    assert finding.severity == "major"
    assert finding.requires_user_authorization is False
    assert "EXPLICIT_ADJUSTMENT_OMITS_MENU_CONFOUNDER_CATEGORIES" in PUBLICATION_AUTHORITY_ONLY_FINDINGS
