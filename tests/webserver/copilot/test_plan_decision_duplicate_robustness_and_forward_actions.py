"""End-to-end typed decisions for duplicate-primary robustness specs and all Class-A blocker patterns.

Synthetic plans and variables only.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementMode,
    EvidenceStore,
)
from easyicu.research_agent.contracts.endpoint import EndpointSpec
from easyicu.research_agent.contracts.model_terms import ModelTermSpec
from easyicu.research_agent.orchestration.scientific_plan_review_gate import (
    SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID,
)
from easyicu.research_agent.planning.cohort_contract import CohortDefinition
from easyicu.research_agent.planning.design_selection import (
    ResearchDesignCandidate,
    ResearchDesignSelection,
)
from easyicu.research_agent.planning.robustness_contract import RobustnessSpec
from easyicu.research_agent.planning.scientific_review import build_plan_scientific_review
from easyicu.research_agent.reporting.plan_review_limitations import (
    PLAN_REVIEW_LIMITATION_SENTENCES,
    writer_plan_review_limitations,
)
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ConceptDescriptor,
    MissingnessProfile,
    PlannedModelRequirement,
    ResearchContext,
    UserPreferences,
    VariableRole,
)
from easyicu.webserver.pi_copilot import plan_decisions
from easyicu.webserver.routes import agent as agent_routes
from tests.support.node import run_node

STATIC = Path(agent_routes.__file__).resolve().parents[1] / "static"
SYNTH_VARS = ("synth_exp", "synth_out", "synth_c1", "synth_c2")

CLASS_A_BLOCKER_CODES = (
    # Pattern 1: sealed_cohort_retention
    "PRIMARY_MODEL_NOT_EVALUABLE_ON_SEALED_COHORT",
    "PRIMARY_MODEL_RETENTION_INSUFFICIENT",
    # Pattern 2: cohort_time_zero_ordering
    "CONCEPT_POPULATION_RECORD_UNREADABLE",
    "COHORT_ELIGIBILITY_AFTER_TIME_ZERO",
    "COHORT_PREDICATE_DECIDED_AFTER_TIME_ZERO",
    "COHORT_PREDICATE_COLUMN_WINDOW_UNRECORDED",
    # Pattern 3: source_data_or_variable_gap
    "HOST_ICD_SOURCE_UNVERIFIED",
    "REQUESTED_CONCEPT_NO_DATA",
    "ACCEPTED_BASELINE_MATERIALIZATION_MISSING",
    "PLAN_INPUT_STRUCTURALLY_UNAVAILABLE",
    "STATED_SUBGROUP_UNAVAILABLE",
    "STATED_ADJUSTMENT_UNAVAILABLE",
    # Pattern 4: unsupported_design_or_runtime
    "TRAJECTORY_DESIGN_UNSUPPORTED",
    "TRAJECTORY_REPRESENTATION_NOT_LONGITUDINAL",
    "PREDICTION_PATIENT_GROUPING_UNAVAILABLE",
    "PREDICTION_PATIENT_GROUPING_NOT_CARRIED_BY_TRAJECTORY",
    "TIME_VARYING_RUNTIME_UNAVAILABLE",
    "STATED_SUBGROUP_UNSUPPORTED",
    "DATA_PREPARATION_UNSUPPORTED",
    # Pattern 5: descriptive_uncertainty_mismatch
    "QUESTION_DESCRIPTIVE_UNCERTAINTY_NOT_MET",
)


def _synthetic_context(
    *, confirmations: dict[str, bool] | None = None
) -> ResearchContext:
    variables = [
        ConceptDescriptor(
            name="synth_exp",
            role=VariableRole.INTERVENTION,
            dtype="int64",
            description="Synthetic binary baseline exposure.",
            observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
            missingness=MissingnessProfile(n_total=120, n_missing=0, fraction_missing=0.0),
        ),
        ConceptDescriptor(
            name="synth_out",
            role=VariableRole.OUTCOME,
            dtype="int64",
            description="Synthetic binary outcome during hospital stay.",
            analysis_window="whole_hospital_stay",
            observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
            missingness=MissingnessProfile(n_total=120, n_missing=0, fraction_missing=0.0),
        ),
        ConceptDescriptor(
            name="synth_c1",
            role=VariableRole.DEMOGRAPHIC,
            dtype="float64",
            description="Synthetic continuous covariate.",
            observed_domain={"n_unique": 30, "min": 20.0, "max": 85.0},
            missingness=MissingnessProfile(n_total=120, n_missing=0, fraction_missing=0.0),
        ),
        ConceptDescriptor(
            name="synth_c2",
            role=VariableRole.DEMOGRAPHIC,
            dtype="object",
            description="Synthetic binary covariate.",
            observed_domain={"n_unique": 2, "is_binary": False, "levels": ["A", "B"]},
            missingness=MissingnessProfile(n_total=120, n_missing=0, fraction_missing=0.0),
        ),
    ]
    return ResearchContext(
        research_question=(
            "Estimate the association between synth_exp and synth_out "
            "adjusted for synth_c1 and synth_c2."
        ),
        cohort=CohortDescriptor(
            cohort_name="synthetic_dup_rob_cohort",
            database="miiv",
            n_stays=120,
            n_patients=120,
            id_columns=["stay_id", "patient_id"],
            outcome_columns=["synth_out"],
        ),
        variables=variables,
        primary_exposure="synth_exp",
        target_outcome="synth_out",
        endpoint=EndpointSpec(
            name="synth_out",
            kind="binary",
            absence_semantics="no_absent_rows",
            levels=[0, 1],
        ),
        user_preferences=UserPreferences(
            inferred_analysis_family="association_study",
            covariate_selection="exact",
            covariates=["synth_c1", "synth_c2"],
            covariate_rationales={
                "synth_c1": "Baseline severity covariate.",
                "synth_c2": "Baseline demographic covariate.",
            },
            covariate_temporal_roles={
                "synth_c1": "baseline_static",
                "synth_c2": "baseline_static",
            },
            data_constraints=json.dumps(
                {
                    "cohort": {"exclude_readmissions": True},
                    "confirmations": dict(confirmations or {"extraction_completed": True}),
                }
            ),
        ),
    )


def _synthetic_dup_plan() -> AnalysisPlan:
    dup_spec = RobustnessSpec(
        spec_id="complete_case_dup",
        axis="missing",
        description="Refit the primary model on complete observations.",
        missing_override={"strategy": "complete_case", "variables": list(SYNTH_VARS)},
    )
    return AnalysisPlan(
        research_question=(
            "Estimate the association between synth_exp and synth_out "
            "adjusted for synth_c1 and synth_c2."
        ),
        analysis_type="association_study",
        cohort=CohortDefinition(name="primary", selection_mode="all_input_rows"),
        design_selection=ResearchDesignSelection(
            execution_tier="article",
            claim_ceiling="analysis_only",
            candidates=[
                ResearchDesignCandidate(
                    design_id="synth_primary",
                    analysis_type="association_study",
                    estimand="Adjusted synth_exp contrast for synth_out.",
                    time_zero="ICU admission",
                    observation_window="ICU stay",
                    primary_method="Adjusted logistic regression",
                    required_variables=["synth_exp", "synth_out"],
                    assumptions=["Baseline covariates precede exposure."],
                    novelty_positioning="Synthetic test.",
                    figure_role="Primary effect figure.",
                    supports="Adjusted association.",
                    cannot_prove="Causal effect.",
                    reviewable_plan=[
                        "One row per synthetic ICU stay.",
                        "Baseline synth_exp.",
                        "Binary synth_out.",
                        "Logistic regression adjusted for synth_c1 and synth_c2.",
                        "Source-aware missingness.",
                        "Complete-case check.",
                    ],
                    disposition="selected",
                    decision_reason="Matches the stated association question.",
                ),
                ResearchDesignCandidate(
                    design_id="synth_rejected",
                    analysis_type="association_study",
                    estimand="Unadjusted contrast.",
                    time_zero="ICU admission",
                    observation_window="ICU stay",
                    primary_method="Crude comparison",
                    required_variables=["synth_exp", "synth_out"],
                    assumptions=["No confounding."],
                    novelty_positioning="Comparator.",
                    figure_role="Crude figure.",
                    supports="Crude difference.",
                    cannot_prove="Adjusted association.",
                    disposition="rejected",
                    decision_reason="Omits the stated baseline covariates.",
                ),
            ],
        ),
        robustness_specs=[dup_spec],
        steps=[
            AnalysisStep(
                step_id="05_primary",
                planned_analysis_role="primary",
                intent="Estimate the prespecified adjusted association.",
                inputs=list(SYNTH_VARS),
                expected_outputs=["table:adjusted_association_estimates"],
                method="adjusted_association_models",
                model_requirements=[
                    PlannedModelRequirement(
                        requirement_id="primary",
                        outcome="synth_out",
                        outcome_type="binary",
                        method_family="statsmodels_glm_binomial",
                        exposure_source="synth_exp",
                        analysis_role="primary",
                        analysis_set="source_aware",
                        covariates=["synth_c1", "synth_c2"],
                        model_terms=[
                            ModelTermSpec(
                                name="synth_exp",
                                role="exposure",
                                coding="binary",
                                levels=["0", "1"],
                                reference_level="0",
                                transform="treatment_contrast",
                            ),
                            ModelTermSpec(
                                name="synth_c1",
                                role="covariate",
                                coding="continuous",
                                transform="identity",
                            ),
                            ModelTermSpec(
                                name="synth_c2",
                                role="covariate",
                                coding="binary",
                                levels=["A", "B"],
                                reference_level="A",
                                transform="treatment_contrast",
                            ),
                        ],
                    )
                ],
            ),
            AnalysisStep(
                step_id="06_replay",
                planned_analysis_role="sensitivity",
                intent="Replay complete-case spec.",
                inputs=["table:adjusted_association_estimates"],
                expected_outputs=["table:robustness_matrix"],
                method="robustness_sensitivity",
                sensitivity_spec_ids=["complete_case_dup"],
                robustness_replay_spec={
                    "products": [
                        {"product_id": "robustness_matrix", "output": "robustness_matrix"}
                    ]
                },
            ),
        ],
    )


@pytest.mark.parametrize(
    "decision_code",
    [
        "ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE",
        "ROBUSTNESS_AXES_TOO_NARROW",
        "COMPLETE_CASE_SENSITIVITY_REPEATS_PRIMARY",
    ],
)
def test_duplicate_primary_robustness_spec_removed_through_typed_decision_and_limitation_recorded(
    tmp_path: Path, decision_code: str
) -> None:
    """Done-when (3): duplicate-primary spec is removed via typed decision and plan becomes approvable with limitation recorded."""
    plan = _synthetic_dup_plan()
    plan_dict = plan.model_dump(mode="json")
    study = {
        "id": f"study-dup-{decision_code.lower()}",
        "revision": 1,
        "question": plan.research_question,
        "confirmations": {"extraction_completed": True},
        "sensitivity_specs": [
            {
                "spec_id": "complete_case_dup",
                "axis": "missing_data",
                "strategy": "complete_case",
                "required": True,
                "execution_variables": list(SYNTH_VARS),
            }
        ],
    }

    ctx = plan_decisions.plan_decision_context(plan_dict, decision_code, study)
    options = ctx.get("options") or []
    assert any(
        opt["option_id"] == "analysis_results_only" and opt["kind"] == "decision"
        for opt in options
    )

    compiled = plan_decisions.compile_plan_decision(
        decision_code=decision_code,
        option_id="analysis_results_only",
        study=study,
        agent_plan=plan_dict,
    )
    assert compiled.patch["confirmations"]["plan_robustness_analysis_only"] is True
    assert compiled.patch.get("sensitivity_specs") == []

    updated_study = {**study, **compiled.patch}
    assert plan_decisions.decision_is_resolved(updated_study, decision_code) is True

    remover = getattr(plan_decisions, "remove_duplicate_primary_robustness_specs", None)
    assert remover is not None
    cleaned_plan, removed_ids = remover(plan)
    assert removed_ids == ("complete_case_dup",)
    assert cleaned_plan.robustness_specs == []

    approved_review = build_plan_scientific_review(
        context=_synthetic_context(confirmations=updated_study["confirmations"]),
        plan=cleaned_plan,
    )
    assert approved_review.approval_allowed is True
    assert approved_review.status == "analysis_only"
    assert approved_review.top_journal_candidate is False
    codes = {f.code for f in approved_review.findings}
    assert "COMPLETE_CASE_SENSITIVITY_REPEATS_PRIMARY" not in codes
    assert {"ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE", "ROBUSTNESS_AXES_TOO_NARROW"} <= codes

    rev_file = tmp_path / "scientific_plan_review.json"
    rev_file.write_text(approved_review.model_dump_json(indent=2), encoding="utf-8")
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    store.register_file(
        kind="log",
        source_path=rev_file,
        description="Synthetic approved review.",
        evidence_id=SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID,
        producer="plan_scientific_review",
        generation_mode="deterministic_skill",
    )
    limitations, failure = writer_plan_review_limitations(store)
    assert failure is None
    lim_by_code = {item.code: item.text for item in limitations}
    assert (
        lim_by_code["ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"]
        == PLAN_REVIEW_LIMITATION_SENTENCES["ROBUSTNESS_NO_INDEPENDENT_VARIANT_AVAILABLE"]
    )
    assert (
        lim_by_code["ROBUSTNESS_AXES_TOO_NARROW"]
        == PLAN_REVIEW_LIMITATION_SENTENCES["ROBUSTNESS_AXES_TOO_NARROW"]
    )


@pytest.mark.parametrize("code", CLASS_A_BLOCKER_CODES)
def test_every_class_a_dead_end_blocker_has_non_waivable_typed_forward_options(
    code: str,
) -> None:
    """Every Class-A non-Planner blocker exposes typed bilingual prefill forward options and refuses waiving."""
    plan_dict = _synthetic_dup_plan().model_dump(mode="json")
    study = {
        "id": "study-u20-patterns",
        "revision": 1,
        "question": "Synthetic question.",
        "confirmations": {},
    }
    ctx = plan_decisions.plan_decision_context(plan_dict, code, study)
    options = ctx.get("options") or []
    assert len(options) >= 2, f"{code} must expose at least two typed forward options"
    assert ctx.get("action_pattern"), f"{code} must declare its grouped action_pattern"
    assert all(opt.get("kind") == "prefill" for opt in options), code
    assert all(
        opt.get("label_en")
        and opt.get("label_zh")
        and opt.get("draft_en")
        and opt.get("draft_zh")
        for opt in options
    ), code

    with pytest.raises(plan_decisions.PlanDecisionError) as exc_info:
        plan_decisions.compile_plan_decision(
            decision_code=code,
            option_id=options[0]["option_id"],
            study=study,
            agent_plan=plan_dict,
        )
    assert exc_info.value.code == "plan_decision_requires_study_revision"

    builder = getattr(plan_decisions, "blocker_forward_action_item", None)
    assert builder is not None
    item = builder(
        {
            "code": code,
            "severity": "blocker",
            "message": f"Synthetic blocker message for {code}.",
            "remediation": f"Synthetic remediation for {code}.",
            "evidence_refs": ["analysis_plan.json"],
        },
        plan=plan_dict,
        study=study,
    )
    assert item is not None
    assert item["code"] == code
    assert item["question"]
    assert item["decision_context"]["options"] == options
    assert item["forward_action_pattern"] == ctx["action_pattern"]


def test_plan_decisions_js_renders_forward_pattern_attribute_and_forward_actions_html() -> None:
    """screens-guided-pi-plan-decisions.js renders pattern metadata and forwardActionsHtml cleanly."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable")
    plan_dict = _synthetic_dup_plan().model_dump(mode="json")
    builder = getattr(plan_decisions, "blocker_forward_action_item", None)
    assert builder is not None
    item = builder(
        {
            "code": "COHORT_ELIGIBILITY_AFTER_TIME_ZERO",
            "severity": "blocker",
            "message": "Synthetic eligibility after time zero.",
            "remediation": "Align eligibility window with time zero.",
            "evidence_refs": ["analysis_plan.json"],
        },
        plan=plan_dict,
        study={"id": "study-js", "revision": 1, "confirmations": {}},
    )
    assert item is not None
    script = f"""
      const path = require('node:path');
      const jsDir = {json.dumps(str(STATIC / "js"))};
      global.window = {{ EU_LANG: 'en' }};
      require(path.join(jsDir, 'screens-guided-pi-modules.js'));
      require(path.join(jsDir, 'screens-guided-pi-plan-decisions.js'));
      const pd = window.EasyICU.guidedPi.require('planDecisions');
      const item = {json.dumps(item)};
      const helpers = {{
        tr: (en, zh) => en,
        esc: v => String(v ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;'),
        disabled: false,
      }};
      process.stdout.write(JSON.stringify({{
        single: pd.optionsHtml(item, helpers),
        list: pd.forwardActionsHtml({{ authorization_questions: [item] }}, helpers),
      }}));
    """
    out = json.loads(run_node(node, script, check=True).stdout)
    assert 'data-gpi-plan-decision-code="COHORT_ELIGIBILITY_AFTER_TIME_ZERO"' in out["single"]
    assert 'data-gpi-forward-pattern="cohort_time_zero_ordering"' in out["single"]
    assert "data-gpi-composer-prefill=" in out["single"]
    assert out["list"] == out["single"]
