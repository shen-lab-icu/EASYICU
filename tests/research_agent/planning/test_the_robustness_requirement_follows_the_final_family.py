"""require_robustness_intent follows the study's final family over the outline (0.1.5 U3).

When the study already states a host-authorised family
(``context.user_preferences.inferred_analysis_family``) that disagrees with the
outline's ``analysis_type`` (for example, a descriptive study whose outline
looks like an association study), ``require_robustness_intent`` must follow the
stated final family.  When no family is stated, it keeps the outline's value,
leaving the association family unchanged.
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from easyicu.research_agent.agents import family_spec_planner
from easyicu.research_agent.agents.progressive_attempt import (
    ProgressivePlannerAttemptState,
)
from easyicu.research_agent.agents.progressive_foundation_repair import OutlineReplan
from easyicu.research_agent.agents.progressive_planner import ProgressivePlannerAgent
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.contracts.endpoint import EndpointSpec
from easyicu.research_agent.planning.family_spec import (
    FamilySkeletonDraft,
    build_descriptive_skeleton,
    build_family_spec_request,
)
from easyicu.research_agent.planning.progressive_artifacts import (
    ProgressivePlannerCheckpointEmitter,
)
from easyicu.research_agent.planning.progressive_contract import (
    ProgressivePlanCompileError,
    ProgressivePlanOutline,
    ProgressivePlannerCheckpoint,
)
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.schema import (
    AnalysisPlan,
    CohortDescriptor,
    ConceptDescriptor,
    ResearchContext,
    UserPreferences,
    VariableRole,
)

MODEL_VARIABLES = ["marker_flag", "event_flag", "cov_a"]


def _context(
    *,
    inferred_analysis_family: str | None = None,
    question: str = (
        "Estimate the association between marker_flag and event_flag adjusted for cov_a."
    ),
) -> ResearchContext:
    return ResearchContext(
        research_question=question,
        cohort=CohortDescriptor(
            cohort_name="synthetic_cohort",
            database="miiv",
            n_stays=200,
            id_columns=["stay_id", "patient_id"],
            outcome_columns=["event_flag"],
        ),
        variables=[
            ConceptDescriptor(
                name="marker_flag",
                role=VariableRole.INTERVENTION,
                dtype="int64",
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
                observed_domain={"n_unique": 50, "min": 20.0, "max": 80.0},
            ),
        ],
        primary_exposure="marker_flag",
        target_outcome="event_flag",
        endpoint=EndpointSpec(
            name="event_flag",
            kind="binary",
            absence_semantics="no_absent_rows",
            levels=[0, 1],
        ),
        user_preferences=UserPreferences(
            inferred_analysis_family=inferred_analysis_family,
            data_constraints=json.dumps(
                {
                    "stated_adjustments": [
                        {
                            "variable": "cov_a",
                            "concept": "cov_a",
                            "words": "adjusted for cov_a",
                            "source_status": "available",
                        }
                    ]
                }
            ),
        ),
    )


def _association_outline_payload() -> dict:
    return {
        "schema_version": "easyicu.progressive_plan_outline/1",
        "analysis_type": "association_study",
        "cohort_objective": "Use the synthetic cohort.",
        "design_selection": {
            "schema_version": "easyicu.research_design_selection/1",
            "claim_ceiling": "analysis_only",
            "candidates": [
                {
                    "design_id": "selected_primary",
                    "analysis_type": "association_study",
                    "estimand": "Adjusted marker_flag contrast for event_flag.",
                    "time_zero": "ICU admission",
                    "observation_window": "Synthetic episode window.",
                    "primary_method": "Adjusted regression model",
                    "required_variables": ["marker_flag", "event_flag"],
                    "assumptions": ["cov_a precedes marker_flag."],
                    "literature_citation_keys": [],
                    "novelty_positioning": "Synthetic test design.",
                    "figure_role": "Show primary estimate.",
                    "supports": "Adjusted association.",
                    "cannot_prove": "Causal effect.",
                    "reviewable_plan": [
                        "Use the synthetic cohort.",
                        "Use marker_flag as baseline exposure.",
                        "Use event_flag as binary outcome.",
                        "Adjust for cov_a.",
                        "Audit missingness.",
                        "Report denominators and sensitivity.",
                    ],
                    "disposition": "selected",
                    "decision_reason": "Matches the question.",
                },
                {
                    "design_id": "rejected_crude",
                    "analysis_type": "association_study",
                    "estimand": "Crude marker_flag contrast.",
                    "time_zero": "ICU admission",
                    "observation_window": "Synthetic episode window.",
                    "primary_method": "Unadjusted comparison",
                    "required_variables": ["marker_flag", "event_flag"],
                    "assumptions": ["No confounding."],
                    "literature_citation_keys": [],
                    "novelty_positioning": "Comparator.",
                    "figure_role": "Crude contrast.",
                    "supports": "Crude difference.",
                    "cannot_prove": "Adjusted association.",
                    "disposition": "rejected",
                    "decision_reason": "Omits cov_a.",
                },
            ],
        },
        "steps": [
            {
                "step_id": "01_cohort",
                "planned_analysis_role": "auxiliary",
                "module_id": "cohort_definition",
                "objective": "Bind the cohort.",
                "depends_on": [],
                "variable_names": list(MODEL_VARIABLES),
                "literature_citation_keys": [],
                "scientific_action_id": None,
            },
            {
                "step_id": "02_table_one",
                "planned_analysis_role": "auxiliary",
                "module_id": "table_one",
                "objective": "Describe baseline covariates by marker_flag.",
                "depends_on": ["01_cohort"],
                "variable_names": list(MODEL_VARIABLES),
                "literature_citation_keys": [],
                "scientific_action_id": None,
            },
            {
                "step_id": "03_distribution",
                "planned_analysis_role": "secondary",
                "module_id": "exposure_outcome_distribution",
                "objective": "Report prevalence and absolute outcome risks by marker_flag.",
                "depends_on": ["01_cohort"],
                "variable_names": list(MODEL_VARIABLES),
                "literature_citation_keys": [],
                "scientific_action_id": None,
            },
            {
                "step_id": "04_measurement",
                "planned_analysis_role": "auxiliary",
                "module_id": "measurement_audit",
                "objective": "Audit missingness and measurement coverage.",
                "depends_on": ["01_cohort"],
                "variable_names": list(MODEL_VARIABLES),
                "literature_citation_keys": [],
                "scientific_action_id": None,
            },
            {
                "step_id": "05_primary",
                "planned_analysis_role": "primary",
                "module_id": "adjusted_association",
                "objective": "Estimate adjusted association.",
                "depends_on": ["01_cohort"],
                "variable_names": list(MODEL_VARIABLES),
                "literature_citation_keys": [],
                "scientific_action_id": "association.adjusted_association",
            },
            {
                "step_id": "06_sensitivity",
                "planned_analysis_role": "sensitivity",
                "module_id": "custom_analysis",
                "objective": "Run sensitivity analysis.",
                "depends_on": ["05_primary"],
                "variable_names": list(MODEL_VARIABLES),
                "literature_citation_keys": [],
                "scientific_action_id": None,
            },
            {
                "step_id": "07_figure",
                "planned_analysis_role": "auxiliary",
                "module_id": "visualization",
                "objective": "Render primary figure.",
                "depends_on": ["03_distribution", "05_primary"],
                "variable_names": list(MODEL_VARIABLES),
                "literature_citation_keys": [],
                "scientific_action_id": None,
            },
        ],
        "rationale": "Association-looking outline for family-precedence testing.",
    }


def _empty_robustness_foundation_payload(outline_payload: dict) -> dict:
    outline = ProgressivePlanOutline.model_validate(outline_payload)
    return {
        "schema_version": "easyicu.progressive_plan_foundation/1",
        "outline_sha256": canonical_sha256(outline.model_dump(mode="json")),
        "foundation": {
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
                {"key": "marker_flag=0", "value": "Marker absent"},
                {"key": "marker_flag=1", "value": "Marker present"},
            ],
            "robustness_intents": [],
            "know_how_decisions": [],
        },
    }


def test_robustness_intent_requirement_prefers_stated_final_family_over_outline() -> None:
    from easyicu.research_agent.agents.progressive_variant_fill import (
        robustness_intent_required,
    )

    descriptive_ctx = _context(inferred_analysis_family="descriptive_epidemiology")
    descriptive_alias_ctx = _context(inferred_analysis_family="descriptive")
    unstated_ctx = _context(inferred_analysis_family=None)
    association_ctx = _context(inferred_analysis_family="association_study")

    # Descriptive final family with an association-looking outline -> not required.
    assert (
        robustness_intent_required(
            descriptive_ctx,
            outline_analysis_type="association_study",
            enforce_article_contract=True,
        )
        is False
    )
    assert (
        robustness_intent_required(
            descriptive_alias_ctx,
            outline_analysis_type="association_study",
            enforce_article_contract=True,
        )
        is False
    )
    # Stated family on article_context also overrides an association-looking outline.
    assert (
        robustness_intent_required(
            unstated_ctx,
            article_context=descriptive_ctx,
            outline_analysis_type="association_study",
            enforce_article_contract=True,
        )
        is False
    )

    # No family stated -> keeps outline's value (association unchanged).
    assert (
        robustness_intent_required(
            unstated_ctx,
            outline_analysis_type="association_study",
            enforce_article_contract=True,
        )
        is True
    )
    # Association family stated -> unchanged.
    assert (
        robustness_intent_required(
            association_ctx,
            outline_analysis_type="association_study",
            enforce_article_contract=True,
        )
        is True
    )
    # Association stated family wins over a descriptive-looking outline.
    assert (
        robustness_intent_required(
            association_ctx,
            outline_analysis_type="descriptive_epidemiology",
            enforce_article_contract=True,
        )
        is True
    )
    # Non-article tier never requires robustness intents.
    assert (
        robustness_intent_required(
            association_ctx,
            outline_analysis_type="association_study",
            enforce_article_contract=False,
        )
        is False
    )


def test_progressive_planner_uses_final_family_for_require_robustness_intent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outline_payload = _association_outline_payload()
    foundation_payload = _empty_robustness_foundation_payload(outline_payload)

    # Case 1: Descriptive final family stated on article_context with an
    # association-looking outline -> foundation accepts empty robustness_intents
    # and fill_foundation_variants is not called.
    variant_fill_calls: list[str] = []
    monkeypatch.setattr(
        "easyicu.research_agent.agents.progressive_planner.fill_foundation_variants",
        lambda mat, **_kw: (variant_fill_calls.append("called") or mat),
    )

    checkpoints: list[ProgressivePlannerCheckpoint] = []
    llm_desc = ScriptedMockLLMClient(
        [
            json.dumps(outline_payload),
            json.dumps(foundation_payload),
        ]
    )
    agent_desc = ProgressivePlannerAgent(llm_desc)
    with pytest.raises(Exception) as caught_desc:
        agent_desc.run(
            _context(inferred_analysis_family=None),
            enforce_article_contract=True,
            article_contract_context=_context(
                inferred_analysis_family="descriptive_epidemiology"
            ),
            checkpoint_callback=checkpoints.append,
        )

    # Foundation stage must have succeeded (not stopped on missing robustness
    # intent); failure occurs only later when scripted step responses run out.
    assert not (
        isinstance(caught_desc.value, ProgressivePlanCompileError)
        and caught_desc.value.reason_code == "progressive_required_robustness_intent_missing"
    )
    foundation_stages = [cp for cp in checkpoints if cp.stage == "foundation"]
    assert len(foundation_stages) == 1
    assert foundation_stages[0].foundation.foundation.robustness_intents == []
    assert variant_fill_calls == []
    assert "requires an executable robustness specification" not in llm_desc.calls[1][0][1].content

    # Case 2: Association family unchanged -> empty robustness_intents is still
    # refused at foundation validation when no descriptive family is stated.
    llm_assoc = ScriptedMockLLMClient(
        [
            json.dumps(outline_payload),
            json.dumps(foundation_payload),
            json.dumps(foundation_payload),
        ]
    )
    agent_assoc = ProgressivePlannerAgent(llm_assoc)
    with pytest.raises(Exception) as caught_assoc:
        agent_assoc.run(
            _context(inferred_analysis_family="association_study"),
            enforce_article_contract=True,
        )
    assert "progressive_required_robustness_intent_missing" in str(caught_assoc.value)


def test_family_spec_planner_validate_foundation_uses_final_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    desc_context = ResearchContext(
        research_question="Describe event_flag prevalence by marker_flag.",
        cohort=CohortDescriptor(
            cohort_name="synthetic_cohort",
            database="miiv",
            n_stays=200,
            id_columns=["stay_id"],
            outcome_columns=["event_flag"],
            requested_outcome_columns=["event_flag"],
        ),
        variables=[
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
        ],
        primary_exposure="marker_flag",
        target_outcome="event_flag",
        endpoint=EndpointSpec(
            name="event_flag",
            kind="binary",
            absence_semantics="no_absent_rows",
            levels=[0, 1],
        ),
        user_preferences=UserPreferences(
            inferred_analysis_family="descriptive_epidemiology",
        ),
    )

    def _association_looking_draft(request, spec, *, bind_outline):
        draft = build_descriptive_skeleton(request, spec, bind_outline=bind_outline)
        # Simulate an outline whose analysis_type looks like association while
        # the study states descriptive_epidemiology and locks no robustness intent.
        assoc_outline = draft.outline.model_copy(
            update={"analysis_type": "association_study"}
        )
        existing_labels = list(draft.foundation.foundation.display_labels)
        existing_keys = {item.key for item in existing_labels}
        for key, value in (
            ("marker_flag=0", "Marker absent"),
            ("marker_flag=1", "Marker present"),
        ):
            if key not in existing_keys:
                existing_labels.append(
                    type(existing_labels[0])(key=key, value=value)
                    if existing_labels
                    else {"key": key, "value": value}
                )
        rebound_foundation = draft.foundation.model_copy(
            update={
                "outline_sha256": canonical_sha256(
                    assoc_outline.model_dump(mode="json")
                ),
                "foundation": draft.foundation.foundation.model_copy(
                    update={
                        "display_labels": existing_labels,
                        "robustness_intents": [],
                    }
                ),
            }
        )
        return replace(draft, outline=assoc_outline, foundation=rebound_foundation)

    monkeypatch.setattr(
        family_spec_planner,
        "build_descriptive_skeleton",
        _association_looking_draft,
    )

    request = build_family_spec_request(
        desc_context,
        analysis_types=["descriptive_epidemiology"],
        variable_roster=["marker_flag", "event_flag"],
        allowed_literature_citation_keys=(),
        direct_comparator_literature_keys=(),
        comparison_literature_keys=(),
        required_primary_cohort_selection_mode="all_input_rows",
        planning_contract_context="",
        cohort_concept_ids=("marker_flag", "event_flag"),
    )
    spec_payload = {
        "schema_version": "easyicu.family_plan_spec/1",
        "family_id": request.family_id,
        "request_sha256": request.request_sha256,
        "adjustment_set": [],
        "baseline_variables": [],
        "distribution_missing_policies": {
            "denominator_policy": "all_declared_rows",
            "missing_exposure_policy": "fail_closed",
            "missing_outcome_policy": "fail_closed",
        },
        "reader_display_labels": [
            {"key": key, "value": f"Clinical label for {key}"}
            for key in request.required_reader_label_keys
        ],
        "comparator_applications": [],
        "roster_decision_note": "Descriptive family: report observed event_flag risk by marker_flag.",
    }

    def _run_with(article_ctx: ResearchContext) -> AnalysisPlan:
        attempt = ProgressivePlannerAttemptState()
        llm = ScriptedMockLLMClient([json.dumps(spec_payload)])
        sentinel_plan = AnalysisPlan(
            research_question=desc_context.research_question,
            analysis_type="descriptive_epidemiology",
            steps=[],
        )
        sentinel_receipt = SimpleNamespace(
            skeleton_sha256="b" * 64, analysis_plan_sha256="c" * 64
        )
        return family_spec_planner.run_family_spec_attempt(
            llm=llm,
            foundation_repair_llm=llm,
            attempt=attempt,
            context=desc_context,
            article_context=article_ctx,
            analysis_types=["descriptive_epidemiology"],
            variables=["marker_flag", "event_flag"],
            action_ids=[],
            allowed_citations=[],
            direct_keys=[],
            comparison_keys=[],
            allowed_know_how_decisions=None,
            know_how_context="",
            planning_contract_context="",
            enforce_article_contract=True,
            required_primary_cohort_selection_mode="all_input_rows",
            required_visualization_step=False,
            reporting_source_keys=(),
            resume_dependency_authority_sha256=None,
            checkpoint_emitter=ProgressivePlannerCheckpointEmitter(
                request_authority_sha256="a" * 64,
                callback=None,
            ),
            progress_callback=None,
            max_parse_retries=0,
            max_compile_revisions=0,
            prompt_byte_limit=120_000,
            bind_outline=lambda o: o,
            validate_outline=lambda _outline, _anchors, _variables: None,
            materialize_and_accept=lambda _d: (sentinel_plan, sentinel_receipt, None),
            capture_efficiency_metrics=lambda: None,
            outline_replan=OutlineReplan(enabled=False, checkpoint_callback=None),
        )

    # Descriptive final family stated on context -> validate_foundation does NOT
    # require a robustness intent even when outline.analysis_type looks like association.
    plan = _run_with(desc_context)
    assert plan.analysis_type == "descriptive_epidemiology"
