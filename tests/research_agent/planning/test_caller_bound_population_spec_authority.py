"""Compiled typed population specs must not trip caller-bound mode conflicts.

When a caller binds ``required_primary_cohort_selection_mode='predicate_filtered'``
and the Planner states the study's population in ``population_spec``, Step 2b
(``_plan_applying_population_spec``) replaces ``plan.cohort`` with
``compile_population(...).cohort_definition()``.  If every stated criterion is
either already enforced by a verified source (``applied_by_source``) or cannot
yet be applied as a row predicate (``requires_extraction``, ``not_applied``,
``pending_materialization``, which refuse approval rather than planning), the
compiled cohort keeps ``selection_mode='all_input_rows'``.  That honors the
caller's stated population and must not fail planning with
``caller_bound_population_mode_conflict``.

Genuine disagreements (missing/empty spec, dropped or weakened caller typed
bounds, post-compile cohort tampering, caller ``all_input_rows`` vs non-risk-set
``predicate_filtered``, or non-explicit selection) must still fail with
``CohortAuthorityError(..., reason_code="caller_bound_population_mode_conflict")``.
All fixtures are synthetic; no patient data are read.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from easyicu.research_agent.agents.progressive_planner import (
    FAMILY_SPEC_STRATEGY,
    select_progressive_variables,
)
from easyicu.research_agent.cohort.schema import CohortAuthorityError, CohortDefinition
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.orchestration.config import PipelineConfig
from easyicu.research_agent.orchestration.services import PipelineServices
from easyicu.research_agent.orchestration.progressive_planning import (
    population_approval_findings,
)
from easyicu.research_agent.pipeline import ResearchAgentPipeline, _PlanGenerationResult
from easyicu.research_agent.planning.cohort_contract import ConceptPredicate, TimeWindow
from easyicu.research_agent.planning.family_spec import (
    build_descriptive_skeleton,
    build_family_spec_request,
    caller_bound_population_conflict,
)
from easyicu.research_agent.planning.family_spec.contract import spec_from_mapping
from easyicu.research_agent.planning.preplan_know_how import PlannerKnowHowBinding
from easyicu.research_agent.planning.progressive_compiler import (
    compile_progressive_plan,
    progressive_cohort_concept_ids,
    stated_population,
)
from easyicu.research_agent.planning.progressive_contract import (
    ProgressiveCohortIntent,
    ProgressivePlanSkeleton,
)
from easyicu.research_agent.planning.progressive_resume import (
    assemble_progressive_skeleton,
)
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.schema import (
    CohortDescriptor,
    ConceptDescriptor,
    ResearchContext,
    UserPreferences,
    VariableRole,
)
from easyicu.webserver.agent_pipeline_runs import (
    _pipeline_failure_code,
    _safe_pipeline_typed_failure,
)


def _synthetic_context(
    *,
    question: str,
    cohort_constraints: dict[str, Any],
    with_source_age_proof: bool = False,
    with_age_column: bool = True,
    with_los_column: bool = False,
    window_hours: float = 24.0,
    inclusion_wording: tuple[str, ...] = ("Adult ICU stays aged 18 years or older",),
    counts_only: bool = True,
) -> ResearchContext:
    constraints: dict[str, Any] = {
        "cohort": dict(cohort_constraints),
        "materialization_window": {
            "role": "outer_observation_window",
            "anchor": "ICU admission",
            "hours": window_hours,
        },
        **(
            {
                "analysis_design": {
                    "analysis_family": "descriptive_epidemiology",
                    "analysis_unit": "icu_stay",
                    "variance_estimator": "none_counts_only",
                }
            }
            if counts_only
            else {}
        ),
    }
    if with_source_age_proof:
        constraints["source_selection"] = {
            "basis": "export_contract",
            "export_report": {
                "source_total": 100,
                "selected": 80,
                "mode": "all_icu",
                "applied_filters": ["demographics"],
                "count_unit": "icu_stay",
                "demographic_steps": [
                    {
                        "criterion": "age",
                        "n_before": 100,
                        "n_excluded": 20,
                        "n_remaining": 80,
                        "n_excluded_missing": 0,
                        "parameters": {"age_min": 18},
                    }
                ],
            },
        }
    variables = [
        ConceptDescriptor(name="stay_id", role=VariableRole.ID, dtype="int64"),
        ConceptDescriptor(
            name="group_flag",
            role=VariableRole.OTHER,
            dtype="int64",
            analysis_window=f"icu_admission[0,{int(window_hours)}]h",
            observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
        ),
        ConceptDescriptor(
            name="death",
            role=VariableRole.OUTCOME,
            dtype="int64",
            observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
        ),
        ConceptDescriptor(
            name="sex",
            role=VariableRole.DEMOGRAPHIC,
            dtype="object",
            observed_domain={"n_unique": 2, "levels": ["F", "M"]},
        ),
    ]
    if with_age_column:
        variables.append(
            ConceptDescriptor(
                name="age", role=VariableRole.DEMOGRAPHIC, dtype="float64", unit="years"
            )
        )
    if with_los_column:
        variables.append(
            ConceptDescriptor(
                name="los_icu", role=VariableRole.OUTCOME, dtype="float64", unit="days"
            )
        )
    return ResearchContext(
        research_question=question,
        primary_exposure="group_flag",
        target_outcome="death",
        cohort=CohortDescriptor(
            cohort_name="synthetic_cohort",
            database="synthetic_db",
            n_stays=80 if with_source_age_proof else 0,
            id_columns=["stay_id"],
            outcome_columns=["death"],
            inclusion_criteria=list(inclusion_wording),
        ),
        variables=variables,
        user_preferences=UserPreferences(data_constraints=json.dumps(constraints)),
    )


def _descriptive_family_plan(
    context: ResearchContext,
    population_spec: dict[str, Any],
) -> tuple[ProgressivePlanSkeleton, Any]:
    variables = select_progressive_variables(context)
    request = build_family_spec_request(
        context,
        analysis_types=["descriptive_epidemiology"],
        variable_roster=variables,
        allowed_literature_citation_keys=[],
        direct_comparator_literature_keys=[],
        comparison_literature_keys=[],
        required_primary_cohort_selection_mode="predicate_filtered",
        cohort_concept_ids=progressive_cohort_concept_ids(context, variables),
    )
    spec = spec_from_mapping(
        {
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
                {
                    "key": key,
                    "value": "Clinical " + key.replace("_", " ").replace("=", " state "),
                }
                for key in dict.fromkeys(
                    [*request.required_reader_label_keys, *request.level_label_keys]
                )
            ],
            "comparator_applications": [],
            "roster_decision_note": "Synthetic baseline roster.",
            "question_requirements": [
                {
                    "id": "r1",
                    "kind": "estimand",
                    "quote": context.research_question,
                    "concepts": ["group_flag", "death"],
                    "coverage": "plan",
                }
            ],
            "population": {
                "criteria": [],
                "inclusion": [],
                "exclusion": [],
                "population_spec": population_spec,
            },
        }
    )
    draft = build_descriptive_skeleton(request, spec)
    skeleton = assemble_progressive_skeleton(
        outline=draft.outline,
        foundation=draft.foundation.foundation,
        steps=[item.step for item in draft.materializations],
    )
    plan, _receipt = compile_progressive_plan(skeleton=skeleton, context=context)
    return skeleton, plan


def _progressive_v2_plan(
    context: ResearchContext,
    population_spec: dict[str, Any] | None,
) -> tuple[ProgressivePlanSkeleton, Any]:
    cohort_payload: dict[str, Any] = {
        "name": "synthetic_cohort",
        "selection_mode": "predicate_filtered",
        "inclusion": [
            {
                "concept_id": "group_flag",
                "anchor": "icu_admission",
                "start_offset_hours": 0.0,
                "end_offset_hours": 24.0,
                "aggregation": "max",
                "op": "==",
                "value": {"mode": "number", "number_value": 1.0},
            }
        ],
        "exclusion": [],
    }
    if population_spec is not None:
        cohort_payload["population_spec"] = population_spec
    skeleton = ProgressivePlanSkeleton.model_validate(
        {
            "analysis_type": "descriptive_epidemiology",
            "rationale": "Synthetic progressive_v2 skeleton exercising typed population compilation.",
            "cohort": cohort_payload,
            "display_labels": [{"key": "death", "value": "In-hospital mortality"}],
            "steps": [
                {
                    "step_id": "cohort_accounting",
                    "planned_analysis_role": "auxiliary",
                    "module_id": "cohort_definition",
                    "objective": "Account for every eligible ICU stay.",
                    "raw_inputs": ["group_flag"],
                },
                {
                    "step_id": "primary_summary",
                    "planned_analysis_role": "primary",
                    "module_id": "custom_analysis",
                    "scientific_action_id": "descriptive.descriptive_summary",
                    "objective": "Summarize the primary outcome in the eligible cohort.",
                    "depends_on": ["cohort_accounting"],
                    "raw_inputs": ["death"],
                    "custom_method": "univariate_descriptive_summary",
                    "product_inputs": [
                        {
                            "producer_step_id": "cohort_accounting",
                            "product_id": "artifact:analysis_cohort",
                        }
                    ],
                    "outputs": [
                        {"product_id": "table:cohort_summary", "semantic_role": "custom"},
                        {"product_id": "table:distribution_summary", "semantic_role": "custom"},
                    ],
                },
            ],
        }
    )
    plan, _receipt = compile_progressive_plan(skeleton=skeleton, context=context)
    return skeleton, plan


def _write_synthetic_parquet(path: Path, *, include_age: bool = True) -> Path:
    data: dict[str, Any] = {
        "stay_id": [1, 2, 3, 4, 5, 6],
        "group_flag": [0, 0, 0, 1, 1, 1],
        "death": [0, 1, 0, 1, 1, 0],
        "sex": ["F", "M", "F", "M", "F", "M"],
    }
    if include_age:
        data["age"] = [45.0, 52.0, 61.0, 39.0, 70.0, 58.0]
    pd.DataFrame(data).to_parquet(path)
    return path


def _validate_in_pipeline(
    tmp_path: Path,
    *,
    context: ResearchContext,
    plan: Any,
    cohort_intent: Any,
    required_mode: str = "predicate_filtered",
    reused_prior_plan: bool = False,
    reused_plan_path: Path | None = None,
    include_age: bool = True,
):
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    cohort_path = _write_synthetic_parquet(tmp_path / "cohort.parquet", include_age=include_age)
    context_path = run_dir / "research_context.json"
    context_path.write_text(context.model_dump_json(indent=2), encoding="utf-8")
    evidence = EvidenceStore(run_dir)
    pipeline = ResearchAgentPipeline.from_config(
        PipelineConfig(
            workdir=tmp_path / "workdir",
            required_primary_cohort_selection_mode=required_mode,
            require_human_plan_review=False,
            enable_publication_figure_skill=False,
            enable_nature_writing_skill=False,
            planner_strategy=FAMILY_SPEC_STRATEGY,
        )
    )
    pipeline._required_primary_cohort_selection_mode = required_mode
    generation = _PlanGenerationResult(
        plan=plan,
        reused_prior_plan=reused_prior_plan,
        reused_plan_path=reused_plan_path,
        migrated_plan_path=None,
        plan_generation_mode="llm",
        used_mock_llm=True,
        planner_prompt_metrics={},
        proposed_plan=plan.model_copy(deep=True),
        cohort_intent=cohort_intent,
    )
    return pipeline._validate_and_persist_plan(
        generation=generation,
        agent_context=context,
        allowed_literature_citation_keys=[],
        analysis_blueprint=None,
        article_contract=None,
        article_figure_strategy=None,
        cohort_path=cohort_path,
        context=context,
        context_path=context_path,
        cost_meter=None,
        direct_comparator_literature_keys=[],
        emit_progress=lambda *_a, **_k: None,
        evidence=evidence,
        findings=[],
        know_how_binding=PlannerKnowHowBinding(),
        llm_signature="mock",
        long_trajectory_bound=False,
        preplan_literature=None,
        prompt_files=(),
        prompt_version="test",
        repro_envelope=None,
        resume_state=None,
        role_resolver=lambda _role: ScriptedMockLLMClient([]),
        run_dir=run_dir,
        run_id="synthetic_run",
        skill_obj=None,
        study_design_brief=None,
    )


def test_family_spec_population_spec_applied_by_source_does_not_conflict(tmp_path: Path) -> None:
    context = _synthetic_context(
        question="Among adult ICU patients aged 18 years or older, describe death by group_flag.",
        cohort_constraints={"preset": "adult_all", "age_min": 18},
        with_source_age_proof=True,
    )
    skeleton, plan = _descriptive_family_plan(
        context,
        {
            "criteria": [
                {
                    "id": "c1",
                    "kind": "age_years",
                    "role": "include",
                    "source": "question",
                    "quote": "adult ICU patients aged 18 years or older",
                    "min_years": 18,
                    "max_years": None,
                }
            ]
        },
    )
    compiled = stated_population(skeleton.cohort, context=context, plan=plan)
    assert compiled is not None
    assert [item.disposition for item in compiled.criteria] == ["applied_by_source"]
    assert plan.cohort.selection_mode == "all_input_rows"
    assert caller_bound_population_conflict(
        plan,
        context=context,
        required_selection_mode="predicate_filtered",
        cohort_intent=skeleton.cohort,
    ) is None

    result = _validate_in_pipeline(
        tmp_path,
        context=context,
        plan=plan,
        cohort_intent=skeleton.cohort,
        required_mode="predicate_filtered",
    )
    assert result.plan_path.is_file()
    assert result.plan.cohort.selection_mode == "all_input_rows"


def test_progressive_v2_population_spec_requires_extraction_persists_plan_and_blocks_approval(
    tmp_path: Path,
) -> None:
    context = _synthetic_context(
        question=(
            "Among adult ICU stays in their first ICU stay, compare outcomes "
            "between treatment strategies for group_flag."
        ),
        cohort_constraints={"preset": "adult_all", "age_min": 18},
        with_source_age_proof=False,
        with_age_column=False,
        counts_only=False,
    )
    skeleton, plan = _progressive_v2_plan(
        context,
        {
            "criteria": [
                {
                    "id": "c1",
                    "kind": "age_years",
                    "role": "include",
                    "source": "study_wording",
                    "quote": "Adult ICU stays aged 18 years or older",
                    "min_years": 18,
                    "max_years": None,
                },
                {
                    "id": "c2",
                    "kind": "first_icu_stay",
                    "role": "include",
                    "source": "question",
                    "quote": "in their first ICU stay",
                },
            ]
        },
    )
    compiled = stated_population(skeleton.cohort, context=context, plan=plan)
    assert compiled is not None
    assert [item.disposition for item in compiled.criteria] == [
        "requires_extraction",
        "requires_extraction",
    ]
    assert plan.cohort.selection_mode == "all_input_rows"
    assert plan.cohort.unapplied_population_criteria == (
        "Adult ICU stays aged 18 years or older",
        "in their first ICU stay",
    )
    assert caller_bound_population_conflict(
        plan,
        context=context,
        required_selection_mode="predicate_filtered",
        cohort_intent=skeleton.cohort,
    ) is None

    # Approval still stops with the typed extraction remedy; planning does not.
    stops = population_approval_findings(compiled)
    assert len(stops) == 1
    assert stops[0].detail["reason"] == "population_inclusion_requires_extraction"
    assert stops[0].detail["approval_allowed"] is False

    result = _validate_in_pipeline(
        tmp_path,
        context=context,
        plan=plan,
        cohort_intent=skeleton.cohort,
        required_mode="predicate_filtered",
        include_age=False,
    )
    assert result.plan_path.is_file()
    assert result.plan.cohort.unapplied_population_criteria == (
        "Adult ICU stays aged 18 years or older",
        "in their first ICU stay",
    )


def test_population_spec_not_applied_after_time_zero_does_not_conflict() -> None:
    context = _synthetic_context(
        question="Among ICU stays lasting at least 48 hours, describe death by group_flag.",
        cohort_constraints={"min_icu_los_hours": 48},
        with_los_column=True,
        window_hours=24.0,
        inclusion_wording=(),
        counts_only=False,
    )
    skeleton, plan = _progressive_v2_plan(
        context,
        {
            "criteria": [
                {
                    "id": "c1",
                    "kind": "icu_stay_hours",
                    "role": "include",
                    "source": "question",
                    "quote": "lasting at least 48 hours",
                    "min_hours": 48,
                    "max_hours": None,
                }
            ]
        },
    )
    compiled = stated_population(skeleton.cohort, context=context, plan=plan)
    assert compiled is not None
    assert [item.disposition for item in compiled.criteria] == ["not_applied"]
    assert plan.cohort.selection_mode == "all_input_rows"
    assert caller_bound_population_conflict(
        plan,
        context=context,
        required_selection_mode="predicate_filtered",
        cohort_intent=skeleton.cohort,
    ) is None


def test_resumed_plan_recovers_compiled_population_spec_from_saved_skeleton(
    tmp_path: Path,
) -> None:
    context = _synthetic_context(
        question="Among adult ICU patients aged 18 years or older, describe death by group_flag.",
        cohort_constraints={"preset": "adult_all", "age_min": 18},
        with_source_age_proof=True,
    )
    skeleton, plan = _descriptive_family_plan(
        context,
        {
            "criteria": [
                {
                    "id": "c1",
                    "kind": "age_years",
                    "role": "include",
                    "source": "question",
                    "quote": "adult ICU patients aged 18 years or older",
                    "min_years": 18,
                    "max_years": None,
                }
            ]
        },
    )
    saved_dir = tmp_path / "prior_run"
    saved_dir.mkdir()
    (saved_dir / "progressive_plan_skeleton.json").write_text(
        skeleton.model_dump_json(indent=2), encoding="utf-8"
    )
    reused_plan_path = saved_dir / "analysis_plan.json"
    reused_plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")

    # Without cohort_intent or resumed_plan_dir, a bare all_input_rows plan conflicts.
    assert (
        caller_bound_population_conflict(
            plan, context=context, required_selection_mode="predicate_filtered"
        )
        is not None
    )
    assert (
        caller_bound_population_conflict(
            plan,
            context=context,
            required_selection_mode="predicate_filtered",
            cohort_intent=None,
            resumed_plan_dir=saved_dir,
        )
        is None
    )
    result = _validate_in_pipeline(
        tmp_path,
        context=context,
        plan=plan,
        cohort_intent=None,
        required_mode="predicate_filtered",
        reused_prior_plan=True,
        reused_plan_path=reused_plan_path,
    )
    assert result.plan_path == reused_plan_path


@pytest.mark.parametrize(
    "case",
    [
        "no_population_spec",
        "empty_population_spec",
        "dropped_age_min",
        "weakened_age_min",
        "weakened_age_max",
        "dropped_los_min",
        "tampered_plan_cohort",
        "tampered_unapplied_criteria",
        "caller_all_rows_planner_filtered",
    ],
)
def test_genuine_conflicts_still_stop_with_typed_reason(tmp_path: Path, case: str) -> None:
    required_mode = "predicate_filtered"
    if case == "no_population_spec":
        context = _synthetic_context(
            question="Among ICU stays, describe death by group_flag.",
            cohort_constraints={"preset": "adult_all", "age_min": 18},
            counts_only=False,
        )
        _skel, base_plan = _progressive_v2_plan(context, None)
        plan = base_plan.model_copy(
            update={"cohort": CohortDefinition(name="synthetic_cohort", selection_mode="all_input_rows")}
        )
        cohort_intent = ProgressiveCohortIntent(
            name="synthetic_cohort", selection_mode="all_input_rows"
        )
    elif case == "empty_population_spec":
        context = _synthetic_context(
            question="Among ICU patients, describe death by group_flag.",
            cohort_constraints={"preset": "adult_all", "age_min": 18},
            counts_only=False,
        )
        skeleton, plan = _progressive_v2_plan(context, {"criteria": []})
        cohort_intent = skeleton.cohort
    elif case == "dropped_age_min":
        context = _synthetic_context(
            question="Among patients in their first ICU stay, describe death by group_flag.",
            cohort_constraints={"preset": "adult_all", "age_min": 18},
            with_age_column=False,
            counts_only=False,
        )
        skeleton, plan = _progressive_v2_plan(
            context,
            {
                "criteria": [
                    {
                        "id": "c1",
                        "kind": "first_icu_stay",
                        "role": "include",
                        "source": "question",
                        "quote": "in their first ICU stay",
                    }
                ]
            },
        )
        cohort_intent = skeleton.cohort
    elif case == "weakened_age_min":
        context = _synthetic_context(
            question="Among patients aged 16 years or older, describe death by group_flag.",
            cohort_constraints={"preset": "adult_all", "age_min": 18},
            with_age_column=False,
            counts_only=False,
        )
        skeleton, plan = _progressive_v2_plan(
            context,
            {
                "criteria": [
                    {
                        "id": "c1",
                        "kind": "age_years",
                        "role": "include",
                        "source": "question",
                        "quote": "aged 16 years or older",
                        "min_years": 16,
                        "max_years": None,
                    }
                ]
            },
        )
        cohort_intent = skeleton.cohort
    elif case == "weakened_age_max":
        context = _synthetic_context(
            question="Among patients aged 18 to 85 years, describe death by group_flag.",
            cohort_constraints={"age_min": 18, "age_max": 75},
            with_age_column=False,
            counts_only=False,
        )
        skeleton, plan = _progressive_v2_plan(
            context,
            {
                "criteria": [
                    {
                        "id": "c1",
                        "kind": "age_years",
                        "role": "include",
                        "source": "question",
                        "quote": "aged 18 to 85 years",
                        "min_years": 18,
                        "max_years": 85,
                    }
                ]
            },
        )
        cohort_intent = skeleton.cohort
    elif case == "dropped_los_min":
        context = _synthetic_context(
            question="Among adult ICU patients aged 18 years or older, describe death by group_flag.",
            cohort_constraints={"age_min": 18, "min_icu_los_hours": 24},
            with_source_age_proof=True,
            counts_only=False,
        )
        skeleton, plan = _progressive_v2_plan(
            context,
            {
                "criteria": [
                    {
                        "id": "c1",
                        "kind": "age_years",
                        "role": "include",
                        "source": "question",
                        "quote": "adult ICU patients aged 18 years or older",
                        "min_years": 18,
                        "max_years": None,
                    }
                ]
            },
        )
        cohort_intent = skeleton.cohort
    elif case == "tampered_plan_cohort":
        context = _synthetic_context(
            question="Among adult ICU patients aged 18 years or older, describe death by group_flag.",
            cohort_constraints={"preset": "adult_all", "age_min": 18},
            with_source_age_proof=False,
            with_age_column=True,
            counts_only=False,
        )
        skeleton, compiled_plan = _progressive_v2_plan(
            context,
            {
                "criteria": [
                    {
                        "id": "c1",
                        "kind": "age_years",
                        "role": "include",
                        "source": "question",
                        "quote": "adult ICU patients aged 18 years or older",
                        "min_years": 18,
                        "max_years": None,
                    }
                ]
            },
        )
        # Age compiled to applied_by_plan; stripping it to all_input_rows must conflict.
        assert compiled_plan.cohort.selection_mode == "predicate_filtered"
        plan = compiled_plan.model_copy(
            update={"cohort": CohortDefinition(name="synthetic_cohort", selection_mode="all_input_rows")}
        )
        cohort_intent = skeleton.cohort
    elif case == "tampered_unapplied_criteria":
        context = _synthetic_context(
            question="Among adult ICU patients aged 18 years or older, describe death by group_flag.",
            cohort_constraints={"preset": "adult_all", "age_min": 18},
            with_age_column=False,
            counts_only=False,
        )
        skeleton, compiled_plan = _progressive_v2_plan(
            context,
            {
                "criteria": [
                    {
                        "id": "c1",
                        "kind": "age_years",
                        "role": "include",
                        "source": "question",
                        "quote": "adult ICU patients aged 18 years or older",
                        "min_years": 18,
                        "max_years": None,
                    }
                ]
            },
        )
        assert compiled_plan.cohort.unapplied_population_criteria
        plan = compiled_plan.model_copy(
            update={"cohort": CohortDefinition(name="synthetic_cohort", selection_mode="all_input_rows")}
        )
        cohort_intent = skeleton.cohort
    else:
        required_mode = "all_input_rows"
        context = _synthetic_context(
            question="Among all ICU stays, describe death by group_flag.",
            cohort_constraints={"preset": "all_icu"},
            counts_only=False,
        )
        skeleton, plan = _progressive_v2_plan(context, None)
        plan = plan.model_copy(
            update={
                "cohort": CohortDefinition(
                    name="synthetic_cohort",
                    selection_mode="predicate_filtered",
                    inclusion=(
                        ConceptPredicate(
                            concept_id="age",
                            time_window=TimeWindow(
                                anchor="icu_admission",
                                start_offset_hours=0.0,
                                end_offset_hours=24.0,
                            ),
                            aggregation="first",
                            op=">=",
                            value=18.0,
                        ),
                    ),
                )
            }
        )
        cohort_intent = skeleton.cohort

    conflict = caller_bound_population_conflict(
        plan,
        context=context,
        required_selection_mode=required_mode,
        cohort_intent=cohort_intent,
    )
    assert conflict is not None

    with pytest.raises(CohortAuthorityError) as caught:
        _validate_in_pipeline(
            tmp_path,
            context=context,
            plan=plan,
            cohort_intent=cohort_intent,
            required_mode=required_mode,
            include_age=context.variable("age") is not None,
        )
    assert caught.value.reason_code == "caller_bound_population_mode_conflict"
    assert not (tmp_path / "run" / "analysis_plan.json").exists()
    assert _pipeline_failure_code(caught.value) == "caller_bound_population_mode_conflict"
    assert _safe_pipeline_typed_failure(caught.value) == {
        "owner": "easyicu.planning.cohort_authority_v1",
        "reason_code": "caller_bound_population_mode_conflict",
    }


def test_pipeline_run_persists_plan_when_population_spec_compiles_to_all_input_rows(
    tmp_path: Path,
) -> None:
    """End-to-end ResearchAgentPipeline.run without touching any internal helper."""
    from easyicu.research_agent.cohort import materializer as cohort_materializer
    from tests.support.typed_export import typed_export

    source = typed_export(tmp_path / "export")
    materialized = cohort_materializer.materialize_to_parquet(
        tmp_path / "materialized",
        data_path=source,
        database="miiv",
        static_concepts=("age",),
        feature_concepts=("mech_vent",),
        outcome_concepts=("death",),
    )
    question = "Among adult ICU patients aged 18 years or older, describe death by mech_vent_max."
    data_constraints = json.dumps(
        {
            "cohort": {"preset": "adult_all", "age_min": 18},
            "materialization_window": {
                "role": "outer_observation_window",
                "anchor": "ICU admission",
                "hours": 24,
            },
            "analysis_design": {
                "analysis_family": "descriptive_epidemiology",
                "analysis_unit": "icu_stay",
                "variance_estimator": "none_counts_only",
            },
            "source_selection": {
                "basis": "export_contract",
                "export_report": {
                    "source_total": 4,
                    "selected": 2,
                    "mode": "all_icu",
                    "applied_filters": ["demographics"],
                    "count_unit": "icu_stay",
                    "demographic_steps": [
                        {
                            "criterion": "age",
                            "n_before": 4,
                            "n_excluded": 2,
                            "n_remaining": 2,
                            "n_excluded_missing": 0,
                            "parameters": {"age_min": 18},
                        }
                    ],
                },
            },
        }
    )

    family_response = json.dumps(
        {
            "schema_version": "easyicu.family_plan_spec/1",
            "family_id": "descriptive_exposure_outcome",
            "adjustment_set": [],
            "baseline_variables": [],
            "distribution_missing_policies": {
                "denominator_policy": "all_declared_rows",
                "missing_exposure_policy": "fail_closed",
                "missing_outcome_policy": "fail_closed",
            },
            "reader_display_labels": [
                {"key": "mech_vent_max", "value": "Mechanical ventilation status"},
                {"key": "mech_vent_max=0", "value": "No mechanical ventilation"},
                {"key": "mech_vent_max=1", "value": "Mechanical ventilation present"},
                {"key": "death", "value": "In-hospital mortality"},
                {"key": "age", "value": "Patient age at admission"},
            ],
            "comparator_applications": [],
            "roster_decision_note": "Synthetic baseline roster.",
            "question_requirements": [
                {
                    "id": "r1",
                    "kind": "estimand",
                    "quote": question,
                    "concepts": ["mech_vent_max", "death"],
                    "coverage": "plan",
                }
            ],
            "population": {
                "criteria": [],
                "inclusion": [],
                "exclusion": [],
                "population_spec": {
                    "criteria": [
                        {
                            "id": "c1",
                            "kind": "age_years",
                            "role": "include",
                            "source": "question",
                            "quote": "adult ICU patients aged 18 years or older",
                            "min_years": 18,
                            "max_years": None,
                        }
                    ]
                },
            },
        }
    )

    pipeline = ResearchAgentPipeline.from_config(
        PipelineConfig(
            workdir=tmp_path / "workdir",
            planner_only=True,
            required_primary_cohort_selection_mode="predicate_filtered",
            require_human_plan_review=False,
            enable_publication_figure_skill=False,
            enable_nature_writing_skill=False,
            enable_know_how=False,
            enable_literature=False,
            enable_memory=False,
            enable_replanning=False,
            enable_exposure_grouping=False,
            enable_deterministic_planner_fallback=False,
            planner_strategy=FAMILY_SPEC_STRATEGY,
            execution_tier="first_result",
        ),
        services=PipelineServices(llm=ScriptedMockLLMClient([family_response])),
    )
    result = pipeline.run(
        question=question,
        cohort=materialized["parquet"],
        cohort_name="synthetic_cohort",
        database="miiv",
        primary_exposure="mech_vent_max",
        target_outcome="death",
        id_columns=["stay_id"],
        outcome_columns=["death"],
        inclusion_criteria=["Adult ICU stays aged 18 years or older"],
        user_preferences={"data_constraints": data_constraints},
    )
    plan_path = Path(result.plan_path)
    assert plan_path.is_file()
    saved_plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert saved_plan["cohort"]["selection_mode"] == "all_input_rows"

