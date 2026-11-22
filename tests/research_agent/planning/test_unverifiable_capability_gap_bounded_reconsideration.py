"""Bounded reconsideration before confirmation stops for unverifiable capability gaps.

Proves U29 contracts on purely synthetic studies:
1. On the outline route, an unverifiable capability gap receives located feedback
   with host confirmation facts and can revise to a valid outline within the
   bounded retry budget.
2. When the final allowed outline attempt still declares an unverifiable gap,
   planning ends with the U26 confirmation stop and signed confirmation card
   (0 extra attempts, never generic exhaustion), honours
   `plan_capability_gap_confirmed`, and never relaxes a verified-gap stop.
3. On the family-spec route, an unverifiable question-requirement gap receives
   bounded reconsideration feedback so the Planner can revise it into a valid
   plan, hands off cleanly on the final allowed attempt without generic
   exhaustion, and skips reconsideration once `plan_capability_gap_confirmed`
   is set.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from easyicu.research_agent.agents.family_spec_planner import FAMILY_SPEC_STRATEGY
from easyicu.research_agent.agents.progressive_planner import (
    ProgressivePlannerAgent,
    candidate_analysis_types,
    select_progressive_variables,
)
from easyicu.research_agent.contracts.endpoint import EndpointSpec
from easyicu.research_agent.orchestration.progressive_planning import (
    question_requirement_outcome,
)
from easyicu.research_agent.planning.family_spec import build_family_spec_request
from easyicu.research_agent.planning.progressive_compiler import (
    progressive_cohort_concept_ids,
)
from easyicu.research_agent.planning.progressive_contract import (
    ProgressivePlanCompileError,
)
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.schema import (
    CohortDescriptor,
    ConceptDescriptor,
    ResearchContext,
    TimeWindow,
    UserPreferences,
    VariableRole,
)
from easyicu.webserver import agent_pipeline_runs

_CITATIONS = (
    "strobe_2007",
    "record_2015",
    "suissa_immortal_time_2008",
    "anderson_landmark_1983",
    "sterne_missing_data_2009",
    "comparator_synth_u29_1",
)
_DIRECT = ("comparator_synth_u29_1",)


def _outline_context(*, confirmations: dict[str, Any] | None = None) -> ResearchContext:
    constraints: dict[str, Any] = {
        "stated_adjustments": [
            {
                "variable": name,
                "concept": name,
                "words": f"adjusted for {name}",
                "source_status": "available",
            }
            for name in ("age_yrs", "sex_bin")
        ],
    }
    if confirmations:
        constraints["confirmations"] = confirmations
    return ResearchContext(
        research_question=(
            "Estimate the association between marker_flag and ward_event "
            "adjusted for age_yrs and sex_bin."
        ),
        cohort=CohortDescriptor(
            cohort_name="synthetic_u29_outline",
            database="miiv",
            n_stays=120,
            id_columns=["stay_id"],
            outcome_columns=["ward_event"],
        ),
        variables=[
            ConceptDescriptor(
                name="marker_flag",
                role=VariableRole.INTERVENTION,
                dtype="int64",
                observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
            ),
            ConceptDescriptor(
                name="ward_event",
                role=VariableRole.OUTCOME,
                dtype="int64",
                observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
            ),
            ConceptDescriptor(
                name="age_yrs",
                role=VariableRole.DEMOGRAPHIC,
                dtype="float64",
                observed_domain={"n_unique": 70, "min": 18.0, "max": 95.0},
            ),
            ConceptDescriptor(
                name="sex_bin",
                role=VariableRole.DEMOGRAPHIC,
                dtype="object",
                observed_domain={"n_unique": 2, "is_binary": False, "levels": ["A", "B"]},
            ),
        ],
        primary_exposure="marker_flag",
        target_outcome="ward_event",
        user_preferences=UserPreferences(data_constraints=json.dumps(constraints)),
    )


def _valid_outline() -> dict[str, Any]:
    vars_all = ["marker_flag", "ward_event", "age_yrs", "sex_bin"]
    return {
        "schema_version": "easyicu.progressive_plan_outline/1",
        "analysis_type": "association_study",
        "cohort_objective": "Use the sealed synthetic cohort and preserve its denominator.",
        "design_selection": {
            "schema_version": "easyicu.research_design_selection/1",
            "claim_ceiling": "analysis_only",
            "candidates": [
                {
                    "design_id": "selected_primary_design",
                    "analysis_type": "association_study",
                    "estimand": "Adjusted marker_flag contrast for ward_event.",
                    "time_zero": "Start of the sealed synthetic cohort episode.",
                    "observation_window": "The prespecified episode observation window.",
                    "primary_method": "Host-owned adjusted association model",
                    "required_variables": ["marker_flag", "ward_event"],
                    "assumptions": ["The declared adjustment set is adequate."],
                    "literature_citation_keys": [],
                    "novelty_positioning": "Evaluates the association in the synthetic cohort.",
                    "figure_role": "Display the primary adjusted estimate and interval.",
                    "supports": "The prespecified primary association estimate.",
                    "cannot_prove": "Causal identification without stronger assumptions.",
                    "reviewable_plan": [
                        "Use the sealed cohort with one row per stay.",
                        "Use marker_flag with baseline timing.",
                        "Use ward_event through follow-up.",
                        "Fit the adjusted association model with age_yrs and sex_bin.",
                        "Audit missingness and apply complete-case robustness.",
                        "Check denominator, events, coverage, and sensitivity.",
                    ],
                    "disposition": "selected",
                    "decision_reason": (
                        "Binds marker_flag and ward_event with age_yrs and sex_bin adjustment."
                    ),
                },
                {
                    "design_id": "rejected_unadjusted_design",
                    "analysis_type": "association_study",
                    "estimand": "Unadjusted marker_flag contrast for ward_event.",
                    "time_zero": "Start of the sealed synthetic cohort episode.",
                    "observation_window": "The prespecified episode observation window.",
                    "primary_method": "Unadjusted descriptive contrast",
                    "required_variables": ["marker_flag", "ward_event"],
                    "assumptions": ["Crude differences are interpretable."],
                    "literature_citation_keys": [],
                    "novelty_positioning": "Unadjusted comparator.",
                    "figure_role": "Show crude group risk difference.",
                    "supports": "Crude difference between marker groups.",
                    "cannot_prove": "Adjusted association.",
                    "disposition": "rejected",
                    "decision_reason": "Reject because stated covariates are not adjusted.",
                },
            ],
        },
        "steps": [
            {
                "step_id": "01_cohort",
                "planned_analysis_role": "auxiliary",
                "module_id": "cohort_definition",
                "objective": "Bind the prespecified cohort.",
                "depends_on": [],
                "variable_names": vars_all,
                "literature_citation_keys": [],
            },
            {
                "step_id": "02_table_one",
                "planned_analysis_role": "auxiliary",
                "module_id": "table_one",
                "objective": "Describe baseline variables by marker_flag.",
                "depends_on": ["01_cohort"],
                "variable_names": vars_all,
                "literature_citation_keys": [],
            },
            {
                "step_id": "03_distribution",
                "planned_analysis_role": "secondary",
                "module_id": "exposure_outcome_distribution",
                "objective": "Estimate prevalence and ward_event risk by marker_flag.",
                "depends_on": ["01_cohort"],
                "variable_names": vars_all,
                "literature_citation_keys": [],
            },
            {
                "step_id": "04_measurement",
                "planned_analysis_role": "auxiliary",
                "module_id": "measurement_audit",
                "objective": "Audit missingness and observation coverage.",
                "depends_on": ["01_cohort"],
                "variable_names": vars_all,
                "literature_citation_keys": [],
            },
            {
                "step_id": "05_primary",
                "planned_analysis_role": "primary",
                "module_id": "adjusted_association",
                "objective": "Estimate the prespecified adjusted association.",
                "depends_on": ["01_cohort"],
                "variable_names": vars_all,
                "literature_citation_keys": [],
            },
            {
                "step_id": "06_sensitivity",
                "planned_analysis_role": "sensitivity",
                "module_id": "custom_analysis",
                "objective": "Run prespecified sensitivity analyses.",
                "depends_on": ["05_primary"],
                "variable_names": vars_all,
                "literature_citation_keys": [],
            },
            {
                "step_id": "07_figure",
                "planned_analysis_role": "auxiliary",
                "module_id": "visualization",
                "objective": "Render descriptive and adjusted result products.",
                "depends_on": ["03_distribution", "05_primary"],
                "variable_names": vars_all,
                "literature_citation_keys": [],
            },
        ],
        "rationale": "Separate descriptive denominators from the adjusted association.",
        "capability_gap": None,
        "capability_gap_concept": None,
    }


def _gap_outline(requirement: str, concept: str | None = None) -> dict[str, Any]:
    return {
        **_valid_outline(),
        "steps": [],
        "capability_gap": requirement,
        "capability_gap_concept": concept,
        "rationale": "The synthetic question requests a design element outside offered families.",
    }


def _family_context(*, confirmations: dict[str, Any] | None = None) -> ResearchContext:
    constraints: dict[str, Any] = {
        "materialization_window": {
            "anchor": "icu_admission",
            "hours": 24.0,
            "role": "outer_observation_window",
        },
    }
    if confirmations:
        constraints["confirmations"] = confirmations
    return ResearchContext(
        research_question=(
            "Among adult ward stays, describe 0-24h grade_flag and event_flag, "
            "adjusted for baseline age_yrs and sex_bin. "
            "Also estimate a multi-site mediation effect."
        ),
        cohort=CohortDescriptor(
            cohort_name="synthetic_u29_family",
            database="synthetic",
            n_stays=0,
            id_columns=["stay_id"],
            outcome_columns=["event_flag"],
            requested_outcome_columns=["event_flag"],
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
                name="age_yrs",
                description="patient age in years",
                role=VariableRole.DEMOGRAPHIC,
                dtype="float64",
                unit="years",
                source_concept="age_yrs",
            ),
            ConceptDescriptor(
                name="sex_bin",
                description="patient sex indicator",
                role=VariableRole.DEMOGRAPHIC,
                dtype="float64",
                source_concept="sex_bin",
                observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
            ),
            ConceptDescriptor(
                name="grade_flag",
                description="derived clinical grade present in first 24h",
                role=VariableRole.OTHER,
                dtype="int64",
                source_concept="grade_flag",
                analysis_window="icu_admission[0,24]h",
                observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
            ),
            ConceptDescriptor(
                name="event_flag",
                description="in-hospital event indicator",
                role=VariableRole.OUTCOME,
                dtype="bool",
                source_concept="event_flag",
                observed_domain={"n_unique": 2, "is_binary": True, "levels": [False, True]},
            ),
        ],
        time_windows=[
            TimeWindow(
                name="first_24h",
                anchor="icu_admission",
                start_hours=0.0,
                end_hours=24.0,
                rationale="Outer observation window.",
            ),
        ],
        target_outcome="event_flag",
        endpoint=EndpointSpec(
            name="event_flag",
            kind="binary",
            absence_semantics="no_absent_rows",
            levels=[False, True],
        ),
        primary_exposure="grade_flag",
        user_preferences=UserPreferences(
            data_constraints=json.dumps(constraints),
            covariate_selection="planner_selectable",
            inferred_analysis_family="descriptive_epidemiology",
        ),
    )


def _family_payload(context: ResearchContext, question_requirements: list[dict[str, Any]]) -> str:
    analysis_types = candidate_analysis_types(context)
    variables = select_progressive_variables(context)
    request = build_family_spec_request(
        context,
        analysis_types=analysis_types,
        variable_roster=variables,
        allowed_literature_citation_keys=_CITATIONS,
        direct_comparator_literature_keys=_DIRECT,
        comparison_literature_keys=_DIRECT,
        required_primary_cohort_selection_mode=None,
        planning_contract_context="",
        cohort_concept_ids=progressive_cohort_concept_ids(context, variables),
    )
    labels = {
        "grade_flag": "Derived severity grade (first 24 h)",
        "event_flag": "In-hospital clinical event",
        "age_yrs": "Patient age at admission (years)",
        "sex_bin": "Recorded sex indicator",
        "grade_flag=0": "Grade absent",
        "grade_flag=1": "Grade present",
        "event_flag=False": "No in-hospital event",
        "event_flag=True": "In-hospital event occurred",
    }
    required_keys = list(
        dict.fromkeys([*request.required_reader_label_keys, *request.level_label_keys, "age_yrs", "sex_bin"])
    )
    return json.dumps(
        {
            "schema_version": "easyicu.family_plan_spec/1",
            "family_id": request.family_id,
            "request_sha256": request.request_sha256,
            "adjustment_set": [],
            "baseline_variables": ["age_yrs", "sex_bin"],
            "distribution_missing_policies": {
                "denominator_policy": "all_declared_rows",
                "missing_exposure_policy": "fail_closed",
                "missing_outcome_policy": "fail_closed",
            },
            "reader_display_labels": [
                {"key": key, "value": labels.get(key, f"Clinical label for {key}")}
                for key in required_keys
            ],
            "comparator_applications": [
                {
                    "citation_key": key,
                    "application": f"Compare cohort eligibility, grading, and event risk with {key}.",
                }
                for key in request.direct_comparator_literature_keys
            ],
            "roster_decision_note": "Descriptive grade distribution with baseline age and sex summaries.",
            "question_requirements": question_requirements,
        }
    )


def _unverifiable_family_row() -> dict[str, Any]:
    return {
        "id": "r1",
        "kind": "analysis",
        "quote": "Also estimate a multi-site mediation effect.",
        "concepts": [],
        "coverage": "capability_gap",
        "gap": {
            "requirement": "design_element_unsupported",
            "concept": None,
            "element": "analysis",
            "detail": "No offered family implements multi-site mediation decomposition.",
        },
        "note": None,
        "deliverable_kinds": [],
        "clauses": [],
        "analysis_exposures": [],
    }


def test_unverifiable_outline_gap_receives_feedback_and_revises_to_valid_outline() -> None:
    context = _outline_context()
    gap = {
        **_gap_outline("design_element_unsupported"),
        "capability_gap_quote": "adjusted for age_yrs and sex_bin",
    }
    llm = ScriptedMockLLMClient(
        [json.dumps(gap), json.dumps(_valid_outline())]
    )
    llm.supports_strict_json_schema = True
    checkpoints: list[Any] = []

    corrected = ProgressivePlannerAgent(llm).run(
        context, stop_after_outline=True, checkpoint_callback=checkpoints.append
    )

    assert len(llm.calls) == 2
    assert corrected.capability_gap is None
    assert corrected.steps
    feedback = llm.calls[1][0][-1].content
    for token in (
        "progressive_capability_gap_confirmation_required",
        "design_element_unsupported",
        "offered_families",
        "Host facts for capability-gap confirmation:",
    ):
        assert token in feedback
    assert checkpoints[-1].prompt_metrics["capability_gap_confirmation_count"] == 1
    assert [
        row["status"] for row in checkpoints[-1].prompt_metrics["capability_gap_repair"]["attempts"]
    ] == ["resolved"]


def test_unverifiable_outline_gap_exhaustion_yields_confirmation_stop_and_signed_card_while_verified_stops_immediately(
    tmp_path: Path,
) -> None:
    clause = "Estimate an indirect effect through ward transfer"
    question = f"{clause}."
    context = _outline_context().model_copy(update={"research_question": question})
    unverifiable = json.dumps({**_gap_outline("estimand_unsupported"), "capability_gap_quote": clause})
    llm = ScriptedMockLLMClient([unverifiable] * 4)
    llm.supports_strict_json_schema = True
    checkpoints: list[Any] = []
    progress: list[Any] = []

    with pytest.raises(ProgressivePlanCompileError) as caught:
        ProgressivePlannerAgent(llm).run(
            context,
            stop_after_outline=True,
            checkpoint_callback=checkpoints.append,
            progress_callback=progress.append,
        )

    assert len(llm.calls) == 4
    assert caught.value.reason_code == "progressive_capability_gap_confirmation_required"
    assert getattr(caught.value, "easyicu_capability_gap_confirmation_required", False) is True
    assert caught.value.easyicu_planning_capability_gap.verification == "unverifiable"
    assert caught.value.easyicu_planning_capability_gap.requirement == "estimand_unsupported"
    confirmations = [
        event
        for event in progress
        if event.reason_code == "progressive_capability_gap_confirmation_required"
    ]
    assert len(confirmations) == 3
    assert checkpoints[0].prompt_metrics["capability_gap_confirmation_count"] == 3
    assert checkpoints[0].prompt_metrics["capability_gap"]["verification"] == "unverifiable"

    code = agent_pipeline_runs._pipeline_failure_code(caught.value)
    assert code == "research_pipeline_progressive_compile_failed"
    assert code != "research_pipeline_plan_contract_exhausted"
    agent_pipeline_runs._record_pipeline_failure(
        wrapper_dir=tmp_path,
        study={"id": "study_synth_u29"},
        provider={},
        exc=caught.value,
        code=code,
        execution_retry_id=None,
    )
    manifest = json.loads((tmp_path / "source_run_manifest.json").read_text(encoding="utf-8"))
    gate = json.loads((tmp_path / "quality_gate.json").read_text(encoding="utf-8"))["gate"]
    assert manifest["status"] == "plan_decision_pending"
    assert manifest["plan_decision"]["decision_code"] == "CAPABILITY_GAP_CONFIRMATION_REQUIRED"
    assert len(manifest["plan_decision"]["card_sha256"]) == 64
    assert gate["detail"]["reason_code"] == "progressive_capability_gap_confirmation_required"

    # Once user confirms, 0 confirmation retries are spent and the stop is not re-carded.
    confirmed_llm = ScriptedMockLLMClient([unverifiable])
    confirmed_llm.supports_strict_json_schema = True
    with pytest.raises(ProgressivePlanCompileError) as confirmed_stop:
        ProgressivePlannerAgent(confirmed_llm).run(
            _outline_context(confirmations={"plan_capability_gap_confirmed": True}).model_copy(
                update={"research_question": question},
            ),
            stop_after_outline=True,
        )
    assert len(confirmed_llm.calls) == 1
    assert confirmed_stop.value.reason_code == "progressive_capability_gap"

    # Verified capability gap still stops immediately in 1 call (never relaxed).
    threshold_clause = "Group age_yrs by prespecified thresholds"
    threshold_context = context.model_copy(update={"research_question": f"{threshold_clause}."})
    verified_llm = ScriptedMockLLMClient(
        [json.dumps({
            **_gap_outline("levels_from_thresholds_unavailable", "age_yrs"),
            "capability_gap_quote": threshold_clause,
        })]
    )
    verified_llm.supports_strict_json_schema = True
    with pytest.raises(ProgressivePlanCompileError) as verified_stop:
        ProgressivePlannerAgent(verified_llm).run(threshold_context, stop_after_outline=True)
    assert len(verified_llm.calls) == 1
    assert verified_stop.value.reason_code == "progressive_capability_gap"
    assert verified_stop.value.easyicu_planning_capability_gap.verification == "verified"


def test_unverifiable_family_spec_gap_gets_bounded_reconsideration_then_revises_or_hands_off_without_exhaustion(
    tmp_path: Path,
) -> None:
    context = _family_context()
    gap_row = _unverifiable_family_row()
    revised_row = {**gap_row, "coverage": "plan", "gap": None}
    gap_payload = _family_payload(context, [gap_row])
    revised_payload = _family_payload(context, [revised_row])

    # (i) Planner gets located feedback and revises the unverifiable gap into a valid plan.
    revise_llm = ScriptedMockLLMClient([gap_payload, revised_payload])
    revised = ProgressivePlannerAgent(revise_llm).run_attempt(
        context,
        planner_strategy=FAMILY_SPEC_STRATEGY,
        allowed_literature_citation_keys=_CITATIONS,
        direct_comparator_literature_keys=_DIRECT,
        comparison_literature_keys=_DIRECT,
        required_primary_cohort_selection_mode=None,
        enforce_article_contract=True,
        article_contract_context=context,
        planning_contract_context="",
    )
    assert len(revise_llm.calls) == 2
    assert "progressive_capability_gap_confirmation_required" in revise_llm.calls[1][0][-1].content
    assert "question_requirements[0].gap" in revise_llm.calls[1][0][-1].content
    assert revised.output.steps

    # (ii) When the final allowed attempt still keeps the unverifiable gap, planning hands
    # off without generic StructuredResponseFailure and records the unverified gap stop.
    exhaust_llm = ScriptedMockLLMClient([gap_payload] * 3)
    handed_off = ProgressivePlannerAgent(exhaust_llm).run_attempt(
        context,
        planner_strategy=FAMILY_SPEC_STRATEGY,
        allowed_literature_citation_keys=_CITATIONS,
        direct_comparator_literature_keys=_DIRECT,
        comparison_literature_keys=_DIRECT,
        required_primary_cohort_selection_mode=None,
        enforce_article_contract=True,
        article_contract_context=context,
        planning_contract_context="",
    )
    assert len(exhaust_llm.calls) == 3
    for messages, _options in exhaust_llm.calls[1:]:
        assert "progressive_capability_gap_confirmation_required" in messages[-1].content
    findings = question_requirement_outcome(
        context=context, plan=handed_off.output, facts=handed_off.facts, run_dir=tmp_path
    )
    stops = [item for item in findings if item.severity == "error"]
    assert [item.detail["reason"] for item in stops] == ["question_requirement_not_covered"]
    assert stops[0].detail["requirements"][0]["gap_verification"] == "unverifiable"

    # (iii) Confirmed context skips reconsideration and succeeds in 1 call.
    confirmed_context = _family_context(confirmations={"plan_capability_gap_confirmed": True})
    confirmed_llm = ScriptedMockLLMClient([_family_payload(confirmed_context, [gap_row])])
    confirmed = ProgressivePlannerAgent(confirmed_llm).run_attempt(
        confirmed_context,
        planner_strategy=FAMILY_SPEC_STRATEGY,
        allowed_literature_citation_keys=_CITATIONS,
        direct_comparator_literature_keys=_DIRECT,
        comparison_literature_keys=_DIRECT,
        required_primary_cohort_selection_mode=None,
        enforce_article_contract=True,
        article_contract_context=confirmed_context,
        planning_contract_context="",
    )
    assert len(confirmed_llm.calls) == 1
    assert confirmed.output.steps
