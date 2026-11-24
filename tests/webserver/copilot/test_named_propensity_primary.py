"""Baseline propensity effects use the reviewed method through host execution."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from easyicu.research_agent.execution.runners import typed_input_binding
from easyicu.research_agent.execution.runners.selection import select_standard_executor
from easyicu.research_agent.gates.family_primary_result import family_primary_result_reconciliation_findings
from easyicu.research_agent.orchestration.config import PipelineConfig
from easyicu.research_agent.pipeline import ResearchAgentPipeline, _shape_fresh_plan
from easyicu.research_agent.planning.final_plan_shape import validate_final_plan_shape
from easyicu.research_agent.planning import primary_result_contract, target_trial_configuration
from easyicu.research_agent.schema import ResearchContext
from easyicu.webserver import target_trial_card, target_trial_proposal, target_trial_runtime_projection


def _question(method):
    return f"Estimate the risk difference for treatment assigned at time zero. Use {method}."


def _context(method):
    return ResearchContext.model_validate({
        "research_question": _question(method),
        "cohort": {"cohort_name": "Synthetic cohort", "id_columns": ["unit"],
                   "database": "synthetic", "n_stays": 800},
        "primary_exposure": "therapy",
        "target_outcome": "endpoint",
        "endpoint": {"kind": "binary", "name": "endpoint", "levels": [0, 1],
                     "absence_semantics": "no_absent_rows"},
        "variables": [
            {"name": "unit", "dtype": "int64"},
            {"name": "therapy", "dtype": "bool"},
            {"name": "endpoint", "dtype": "bool"},
            {"name": "baseline_measure", "dtype": "float64"},
        ],
        "user_preferences": {
            "inferred_analysis_family": "causal_inference",
            "covariate_selection": "exact", "covariate_authority": "user",
            "covariates": ["baseline_measure"],
            "covariate_rationales": {"baseline_measure": "Predicts treatment and outcome"},
            "covariate_temporal_roles": {"baseline_measure": "baseline_static"},
        },
    })


@pytest.mark.parametrize("method", ["IPTW", "PSM"])
def test_stated_propensity_primary_executes(method, monkeypatch, tmp_path):
    build = getattr(primary_result_contract, "named_propensity_plan", None)
    assert callable(build), "the planner needs a baseline propensity outcome owner"
    context = _context(method)
    monkeypatch.setattr("easyicu.webserver.catalog._registered_source_concepts",
                        lambda _: {"therapy", "endpoint", "baseline_measure"})
    monkeypatch.setattr(
        "easyicu.research_agent.acquisition.catalog.build_database_capability_catalog",
        lambda _: SimpleNamespace(concepts=[
            SimpleNamespace(concept_id=name, column_role="event_status") for name in ("therapy", "endpoint")
        ]),
    )
    study = {
        "question": context.research_question, "data_source": {"database": "miiv", "path": str(tmp_path)},
        "analysis_design": {"analysis_family": "causal_inference"},
        "execution_concepts": {"primary_exposure": "therapy", "outcome": "endpoint"},
        **context.user_preferences.model_dump(include={"covariates", "covariate_selection",
                                                      "covariate_temporal_roles"}),
    }
    assert target_trial_card.target_trial_next_action(study, None) == "target_trial_plan_ready"
    assert target_trial_card.target_trial_plans_on_data(study, None)
    assert target_trial_card.target_trial_card(study, None)["propensity_plan"]["estimator"] == method.lower()
    pipeline = ResearchAgentPipeline(config=PipelineConfig(workdir=tmp_path))
    generation = pipeline._generate_or_resume_plan(
        agent_context=context, context=context, run_dir=tmp_path, cohort_path=tmp_path,
        allowed_literature_citation_keys=(), direct_comparator_literature_keys=(),
        emit_progress=None, evidence=None, findings=[], know_how_binding=None,
        llm_signature="", planning_contract_context="", preplan_literature=None,
        planner_prompt_metrics=None, prompt_version="", resume_from_step_id=None,
        resume_state=None, role_resolver=None, run_id="", skill_obj=None, used_mock_llm=False,
    )
    assert generation.plan_generation_mode == "host_baseline_propensity"
    plan = _shape_fresh_plan(
        pipeline=pipeline, plan=generation.plan, context=context, agent_context=context,
        long_trajectory_bound=False, findings=[],
    )
    validate_final_plan_shape(plan)
    primary = next(step for step in plan.steps if step.planned_analysis_role == "primary")
    requirement = primary.family_primary_result_requirement
    primary_result_contract.validate_required_primary_result(plan=plan, context=context)
    assert requirement.estimator == method.lower()
    assert requirement.effect_scale == "risk_difference"
    assert {"table:causal_effect", "table:covariate_balance"} <= set(primary.expected_outputs)
    selection = select_standard_executor(primary, plan=plan)
    assert selection is not None, "the primary must have a deterministic outcome executor"

    rng = np.random.default_rng(42)
    measure = rng.normal(size=800)
    treatment = rng.binomial(1, 1 / (1 + np.exp(-measure)))
    outcome = rng.binomial(1, 1 / (1 + np.exp(-0.8 * treatment - 0.4 * measure)))
    frame = pd.DataFrame(dict(unit=np.arange(len(measure)), therapy=treatment,
                              endpoint=outcome, baseline_measure=measure))
    monkeypatch.setattr(typed_input_binding, "load_step_cohort_frame", lambda **_: (frame, None))
    monkeypatch.setenv("STEP_OUT_DIR", str(tmp_path))
    exec(selection.code, {})
    summary = json.loads((tmp_path / "step_summary.json").read_text())
    outputs = summary["output_files"]
    effect = pd.read_csv(tmp_path / outputs["table:causal_effect"]).iloc[0]
    balance = pd.read_csv(tmp_path / outputs["table:covariate_balance"]).iloc[0]
    assert math.isfinite(effect.effect_estimate)
    assert effect.ci_low < effect.effect_estimate < effect.ci_high
    assert abs(balance.smd_after) < abs(balance.smd_before)
    expected = "sandwich_robust" if method == "IPTW" else "cluster_robust"
    assert effect.uncertainty_method == expected
    assert not family_primary_result_reconciliation_findings(
        step=primary, plan=plan, context=context, step_summary=summary, out_dir=tmp_path,
    )


def test_approved_ccw_receipt_is_bound_to_the_plan(monkeypatch):
    digest = "a" * 64
    confirmation = {
        "proposal_sha256": "b" * 64,
        "method_switch": {"actor": "user", "requested_methods": ["iptw"],
                          "selected_method": "clone_censor_weight", "basis": "Grace period"},
    }
    words = {"quote": "synthetic choice", "source": "question"}
    trial = target_trial_configuration.ConfirmedTargetTrial.model_validate({
        "schema_version": "easyicu.confirmed_target_trial/1",
        "compile_sha256": digest, "confirmation_lines": 1,
        "population_spec": {"criteria": []},
        "spec": {
            "treatment": {**words, "concepts": ["therapy"], "treatment_class": "synthetic_class"},
            "strategies": {**words, "initiate_label": "Start therapy", "defer_label": "Defer therapy"},
            "time_zero": {**words, "hours_after_icu_admission": 1},
            "grace_period": {**words, "hours": 6},
            "outcome": {**words, "endpoint": "synthetic_outcome"},
        },
        "approval": {"confirmed_compile_sha256": digest, "n_lines_confirmed": 1,
                     "approval_event_id": "approval:target-trial:aaaaaaaaaaaaaaaa",
                     "confirmed_at": "2026-01-01T00:00:00Z"},
    })
    approved = SimpleNamespace(confirmed=lambda: trial, compile_sha256=digest)
    monkeypatch.setattr(target_trial_runtime_projection, "_design",
                        lambda _: SimpleNamespace(approval=True))
    monkeypatch.setattr(target_trial_runtime_projection, "_kept", lambda *_: approved)
    latest = {"compile_sha256": digest, "status": "compiled", "proposal_confirmation": confirmation}
    monkeypatch.setattr(
        "easyicu.webserver.target_trial_setup.latest_target_trial_compile",
        lambda _: latest,
    )
    study = {"id": "synthetic", "analysis_design": {"analysis_family": "causal_inference"}}
    bound = target_trial_runtime_projection.approved_target_trial(study)
    receipt = getattr(bound, "method_switch", None)
    assert receipt is not None, "the approved runtime input dropped the switch receipt"
    plan = primary_result_contract.AnalysisPlan(
        research_question=_question("IPTW"), analysis_type="causal_inference",
        steps=[primary_result_contract.AnalysisStep(
            step_id="trial", planned_analysis_role="primary", intent="Emulate the trial",
            method="signed_target_trial_suite", expected_outputs=["table:trial_effect"],
        )],
    )
    bound_plan = target_trial_configuration.bind_target_trial_method_switch(plan, bound)
    artifact = json.loads(bound_plan.model_dump_json())
    assert artifact.get("target_trial_method_switch", {}).get("basis") == "Grace period"
    assert artifact["target_trial_method_switch"]["selected_method"] == "clone_censor_weight"
    assert artifact["target_trial_method_switch"]["proposal_sha256"] == confirmation["proposal_sha256"]
    latest["compile_sha256"] = "c" * 64
    assert target_trial_runtime_projection.approved_target_trial(study).method_switch is None


def test_unsupported_propensity_coordinates_offer_ccw_with_reason():
    choice = target_trial_proposal._method_confirmation(
        {"iptw": "IPTW"}, has_alternative=True, grace_period=True,
    )
    assert choice.get("propensity_unavailable_reason") == "post_baseline_strategy"
    assert choice["confirm_action"] == "clone_censor_weight"
    assert "grace period" in choice["recommendation_reason"]["en"]
