"""End-to-end tests for locked cohort-axis robustness replay and limitation disclosure.

Covers:
1. Routing an emittable ``robustness_replay`` step to the deterministic standard
   owner (``ROBUSTNESS_REPLAY_ANALYSIS_KIND``) with the typed pre-selection
   universe capability (while preserving zero universe access for ordinary
   generated or repaired code, and avoiding ambiguity with
   ``LandmarkSplineRuntimeAuthority``).
2. Executing an E1-shaped landmark-categorical plan with both a missing-axis
   spec (``complete_case_primary_covariates``) and the host cohort-axis spec
   (``host_exclude_stays_under_24h``) end-to-end on synthetic data, producing a
   verifiable smaller-N variant estimate and clean robustness panel.
3. Disclosing a host-declared non-executable variant as a listed limitation
   (``not_estimated``, never dropped) so the run delivers, while keeping:
   - fail-closed blocking for researcher-explicit robustness requirements,
   - fail-closed blocking for executable locked variants that fail to emit a
     verifiable estimate, and
   - host-owner-only authority over ``not_estimable_reason``.
4. Plan-time prevention of unexecutable or redundant early-stay cohort locks
   for projection-only landmark-spline plans and ``los_icu``-landmark plans.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from easyicu.research_agent.agents.progressive_planner import (
    FAMILY_SPEC_STRATEGY,
    ProgressivePlannerAgent,
    candidate_analysis_types,
    select_progressive_variables,
)
from easyicu.research_agent.authority.current_case_scientific_runtime import (
    LandmarkCategoricalAssociationRuntimeAuthority,
    build_current_case_scientific_runtime_authority,
)
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.execution.cohort_routing import (
    PreselectionUniverseOwnerCapability,
    preselection_universe_capability,
)
from easyicu.research_agent.execution.runners.deterministic_robustness import (
    ROBUSTNESS_REPLAY_ANALYSIS_KIND,
    _run_robustness_preflight,
    robustness_replay_spec_is_emittable,
)
from easyicu.research_agent.execution.runners.landmark_categorical_association_executor import (
    landmark_categorical_cohort_executor_code,
    landmark_categorical_primary_executor_code,
)
from easyicu.research_agent.execution.runners.selection import (
    resolve_standard_executor,
)
from easyicu.research_agent.planning.advanced_plan_contract import (
    _enforce_advanced_plan_contract,
)
from easyicu.research_agent.planning.family_spec import build_family_spec_request
from easyicu.research_agent.planning.figure_plan_mutation import (
    split_table_and_figure_outputs_in_plan,
)
from easyicu.research_agent.planning.progressive_compiler import (
    progressive_cohort_concept_ids,
)
from easyicu.research_agent.planning.robustness_variant_menu import (
    EARLY_STAY_SPEC_ID,
    build_variant_menu,
)
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.reporting.robustness_consistency import (
    robustness_consistency,
)
from easyicu.research_agent.research_context.builder import build_research_context
from easyicu.research_agent.robustness.panel import (
    build_robustness_panel_from_records,
    load_robustness_panel,
    not_estimable_locked_specs,
    robustness_specs_sha,
    unexecuted_locked_spec_ids,
    write_locked_robustness_specs,
)
from easyicu.research_agent.robustness.runtime_panel import (
    finalize_run_robustness_panel,
)
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    PrespecifiedSensitivitySpec,
    ResearchContext,
)


def _synthetic_landmark_frame(*, n: int = 240, continuous: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(20261122)
    stay_ids = np.arange(1, n + 1, dtype=np.int64)
    los_icu = np.concatenate(
        [rng.uniform(0.2, 0.88, 52), rng.uniform(1.25, 9.5, n - 52)]
    )
    cov_num = rng.normal(60.0, 12.0, n)
    cov_cat = rng.choice(["grp_a", "grp_b"], size=n)
    cov_num_missing = cov_num.copy()
    cov_num_missing[rng.random(n) < 0.14] = np.nan

    if continuous:
        exposure_signal = rng.normal(50.0, 14.0, n)
        logits = (
            -1.9
            + 0.045 * (exposure_signal - 50.0)
            + 0.02 * (cov_num - 60.0)
            + np.where(los_icu <= 1.0, 1.1, 0.0)
        )
    else:
        exposure_signal = rng.choice(
            ["tier_0", "tier_1", "tier_2"], size=n, p=[0.48, 0.30, 0.22]
        )
        tier_effect = (
            pd.Series(exposure_signal)
            .map({"tier_0": 0.0, "tier_1": 0.75, "tier_2": 1.45})
            .to_numpy()
        )
        logits = (
            -2.1
            + tier_effect
            + 0.02 * (cov_num - 60.0)
            + np.where(los_icu <= 1.0, 1.15, 0.0)
        )

    probs = 1.0 / (1.0 + np.exp(-logits))
    outcome_flag = (rng.random(n) < probs).astype(int)
    # Include early deaths (< 24h) and short follow-up (< 24h) across both short
    # and longer ICU stays so landmark eligibility differs from los_icu <= 1.0.
    early_death = (outcome_flag == 1) & (rng.random(n) < 0.16)
    event_time_h = np.where(
        outcome_flag == 1,
        np.where(early_death, 9.0, rng.uniform(30.0, 190.0, n)),
        np.nan,
    )
    followup_h = np.where(los_icu <= 1.0, los_icu * 24.0 + 30.0, los_icu * 24.0 + 48.0)
    followup_h[rng.random(n) < 0.06] = 11.0

    data: dict[str, Any] = {
        "stay_id": stay_ids,
        "outcome_flag": outcome_flag,
        "cov_num": cov_num_missing,
        "cov_cat": cov_cat,
        "los_icu": los_icu,
        "event_time_h": event_time_h,
        "followup_h": followup_h,
    }
    if continuous:
        data["marker_value"] = exposure_signal
    else:
        data["grade_tier"] = exposure_signal
    return pd.DataFrame(data)


def _landmark_context(
    cohort_pq: Path,
    *,
    continuous: bool = False,
    obs_var: str = "followup_h",
    obs_unit: str = "hours",
    extra_sensitivity_specs: list[PrespecifiedSensitivitySpec] | None = None,
    cohort_constraints: dict[str, Any] | None = None,
) -> ResearchContext:
    timing_spec = PrespecifiedSensitivitySpec(
        spec_id="landmark_24h",
        axis="timing",
        strategy="landmark",
        landmark_hours=24.0,
        require_alive_at_landmark=True,
        exclude_negative_event_times=True,
        event_time_variable="event_time_h",
        observation_duration_variable=obs_var,
        observation_duration_unit=obs_unit,
    )
    constraints: dict[str, Any] = {
        "analysis_design": {
            "analysis_family": "association_study",
            "analysis_unit": "icu_stay",
            "variance_estimator": "model_based",
        },
        "materialization_window": {"anchor": "icu_admission", "hours": 24.0},
        "concept_levels": (
            {"cov_cat": ["grp_a", "grp_b"]}
            if continuous
            else {"grade_tier": ["tier_0", "tier_1", "tier_2"], "cov_cat": ["grp_a", "grp_b"]}
        ),
    }
    if cohort_constraints:
        constraints["cohort"] = dict(cohort_constraints)
    exposure = "marker_value" if continuous else "grade_tier"
    return build_research_context(
        research_question=f"Is {exposure} in the first 24h associated with outcome_flag?",
        cohort=cohort_pq,
        cohort_name="synth_landmark_cohort",
        database="miiv",
        target_outcome="outcome_flag",
        outcome_columns=("outcome_flag",),
        primary_exposure=exposure,
        user_preferences={
            "inferred_analysis_family": "association_study",
            "landmark_hours": 24.0,
            "covariate_selection": "exact",
            "covariates": ["cov_num", "cov_cat"],
            "covariate_rationales": {
                "cov_num": "Baseline continuous confounder.",
                "cov_cat": "Baseline categorical confounder.",
            },
            "covariate_temporal_roles": {
                "cov_num": "baseline_static",
                "cov_cat": "baseline_static",
            },
            "sensitivity_specs": [timing_spec, *(extra_sensitivity_specs or [])],
            "data_constraints": json.dumps(constraints),
        },
    )


def _plan_family_study(
    ctx: ResearchContext, *, continuous: bool = False
) -> AnalysisPlan:
    citations = ["strobe_2007", "record_2015"]
    vars_sel = select_progressive_variables(ctx)
    req = build_family_spec_request(
        ctx,
        analysis_types=candidate_analysis_types(ctx),
        variable_roster=vars_sel,
        allowed_literature_citation_keys=citations,
        cohort_concept_ids=progressive_cohort_concept_ids(ctx, vars_sel),
    )
    label_map = {
        "grade_tier": "Early biomarker severity tier (first 24 h)",
        "marker_value": "Early biomarker measurement (first 24 h)",
        "outcome_flag": "In-hospital adverse event",
        "cov_num": "Baseline physiological index",
        "cov_cat": "Baseline binary clinical group",
        "los_icu": "ICU length of stay (days)",
        "event_time_h": "Hours from admission to event",
        "followup_h": "Observed follow-up duration (hours)",
    }
    spec_json = json.dumps(
        {
            "schema_version": "easyicu.family_plan_spec/1",
            "family_id": req.family_id,
            "request_sha256": req.request_sha256,
            "adjustment_set": [
                {
                    "name": "cov_num",
                    "coding": "continuous",
                    "clinical_rationale": "Baseline continuous confounder.",
                },
                {
                    "name": "cov_cat",
                    "coding": "binary",
                    "reference_level_index": 0,
                    "clinical_rationale": "Baseline binary confounder.",
                },
            ],
            "reader_display_labels": [
                {"key": key, "value": label_map.get(key, f"Clinical factor {key}")}
                for key in req.required_reader_label_keys
            ],
            "roster_decision_note": "Exact prespecified synthetic roster.",
            "question_requirements": [],
        }
    )
    planner = ProgressivePlannerAgent(llm=ScriptedMockLLMClient([spec_json]))
    plan = planner.run(
        ctx,
        enforce_article_contract=True,
        planner_strategy=FAMILY_SPEC_STRATEGY,
        allowed_literature_citation_keys=citations,
    )
    plan, _ = _enforce_advanced_plan_contract(plan=plan, context=ctx)
    plan, _ = split_table_and_figure_outputs_in_plan(plan)
    return plan


def _landmark_categorical_authority() -> LandmarkCategoricalAssociationRuntimeAuthority:
    authority = build_current_case_scientific_runtime_authority(
        {
            "schema_version": "easyicu.landmark_categorical_association_runtime_authority/1",
            "authority_kind": "landmark_categorical_association",
            "protocol_content_sha256": "b" * 64,
            "cohort_method": "signed_landmark_analysis_cohort",
            "primary_method": "signed_landmark_categorical_association",
            "plan_intent": "Synthetic landmark categorical association.",
            "landmark_spec_id": "landmark_24h",
            "cohort_product": "artifact:analysis_cohort",
            "cohort_flow_product": "table:cohort_flow",
            "primary_product": "table:adjusted_association_estimates",
            "exposure_column": "grade_tier",
            "exposure_kind": "ordinal",
            "exposure_levels": ["tier_0", "tier_1", "tier_2"],
            "exposure_reference_level": "tier_0",
            "primary_contrast_level": "tier_2",
            "outcome_column": "outcome_flag",
            "event_time_column": "event_time_h",
            "observation_duration_column": "followup_h",
            "observation_duration_unit": "hours",
            "landmark_hours": 24,
            "exclude_negative_event_times": True,
            "require_alive_at_landmark": True,
            "required_adjustment_columns": ["cov_num", "cov_cat"],
            "categorical_adjustment_columns": ["cov_cat"],
            "dependence": None,
            "interpretation": "descriptive_prognostic_association_not_causal",
            "association_model_grid": None,
        }
    )
    assert isinstance(authority, LandmarkCategoricalAssociationRuntimeAuthority)
    return authority


def _build_executed_landmark_run(
    tmp_path: Path,
    *,
    ctx: ResearchContext,
    plan: AnalysisPlan,
    universe_pq: Path,
    authority: LandmarkCategoricalAssociationRuntimeAuthority,
) -> tuple[Path, Path, dict[str, Any], EvidenceStore]:
    """Execute cohort_definition and adjusted_association and seal run files."""
    run_dir = tmp_path / "run_e1"
    (run_dir / "steps" / "cohort_definition" / "outputs").mkdir(parents=True)
    (run_dir / "steps" / "adjusted_association" / "outputs").mkdir(parents=True)
    ev_dir = run_dir / "evidence"
    ev_dir.mkdir(parents=True)

    (run_dir / "research_context.json").write_text(
        ctx.model_dump_json(indent=2), encoding="utf-8"
    )
    (run_dir / "plan.json").write_text(
        plan.model_dump_json(indent=2), encoding="utf-8"
    )
    (run_dir / "cohort_locked.json").write_text(
        json.dumps(
            {
                "schema_version": "easyicu.cohort_locked/1",
                "cohort": plan.cohort.to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    evidence = EvidenceStore(run_dir)
    write_locked_robustness_specs(
        run_dir=run_dir,
        plan=plan,
        evidence=evidence,
        prompt_pack_version="test",
        llm_signature="mock",
    )

    proj_sha = "c" * 64
    coh_step = next(s for s in plan.steps if s.step_id == "cohort_definition")
    adj_step = next(s for s in plan.steps if s.step_id == "adjusted_association")

    coh_script = run_dir / "steps" / "cohort_definition" / "analysis.py"
    coh_script.write_text(
        landmark_categorical_cohort_executor_code(
            coh_step,
            plan=plan,
            authority=authority,
            runtime_projection_sha256=proj_sha,
        ),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env.update(
        {
            "COHORT_PARQUET": str(universe_pq),
            "STEP_OUT_DIR": str(run_dir / "steps" / "cohort_definition" / "outputs"),
            "EASYICU_RUN_DIR": str(run_dir),
        }
    )
    proc_coh = subprocess.run(
        [sys.executable, str(coh_script)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_coh.returncode == 0, proc_coh.stderr

    lm_coh_pq = (
        run_dir / "steps" / "cohort_definition" / "outputs" / "analysis_cohort.parquet"
    )
    lm_df = pd.read_parquet(lm_coh_pq)
    lm_coh_sha = hashlib.sha256(lm_coh_pq.read_bytes()).hexdigest()

    res_in = run_dir / "resolved_inputs_adj.json"
    res_in.write_text(
        json.dumps(
            {
                "step_id": "adjusted_association",
                "inputs": {
                    "artifact:analysis_cohort": {
                        "absolute_path": str(lm_coh_pq),
                        "relative_path": "steps/cohort_definition/outputs/analysis_cohort.parquet",
                        "sha256": lm_coh_sha,
                        "declared_kind": "artifact",
                        "evidence_kind": "table",
                        "product": "analysis_cohort",
                        "evidence_id": "ev_lm_coh",
                        "produced_by_step": "cohort_definition",
                        "product_contract": {
                            "schema_version": "easyicu.host_typed_product.v4",
                            "tabular_format": "parquet",
                            "columns": list(lm_df.columns),
                            "row_count": len(lm_df),
                        },
                        "consumption_contract": {
                            "schema_version": "easyicu.verified_artifact_consumption/1",
                            "input_key": "artifact:analysis_cohort",
                            "mode": "all_rows",
                            "artifact_sha256": lm_coh_sha,
                            "verified_row_count": len(lm_df),
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    adj_script = run_dir / "steps" / "adjusted_association" / "analysis.py"
    adj_script.write_text(
        landmark_categorical_primary_executor_code(
            adj_step,
            plan=plan,
            authority=authority,
            runtime_projection_sha256=proj_sha,
        ),
        encoding="utf-8",
    )
    env.update(
        {
            "COHORT_PARQUET": str(lm_coh_pq),
            "STEP_OUT_DIR": str(run_dir / "steps" / "adjusted_association" / "outputs"),
            "EASYICU_RESOLVED_INPUTS_JSON": str(res_in),
        }
    )
    proc_adj = subprocess.run(
        [sys.executable, str(adj_script)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_adj.returncode == 0, proc_adj.stderr

    sum_path = (
        run_dir / "steps" / "adjusted_association" / "outputs" / "step_summary.json"
    )
    adj_sum = json.loads(sum_path.read_text(encoding="utf-8"))
    adj_sum["input_bindings"] = [
        {
            "input_key": "artifact:analysis_cohort",
            "loaded": True,
            "evidence_id": "ev_lm_coh",
            "sha256": lm_coh_sha,
            "row_count": len(lm_df),
        }
    ]
    sum_path.write_text(
        json.dumps(adj_sum, indent=2, sort_keys=True), encoding="utf-8"
    )

    coef_path = sum_path.parent / adj_sum["coefficient_table"]
    code_ev = evidence.register_file(
        kind="code",
        description="Primary landmark association script.",
        source_path=adj_script,
        evidence_id="code_adj",
        producer="runner",
        generation_mode="deterministic_standard",
        produced_by_step="adjusted_association",
    )
    coef_ev = evidence.register_file(
        kind="table",
        description="Primary landmark association coefficients.",
        source_path=coef_path,
        evidence_id="coef_adj",
        producer="runner",
        generation_mode="deterministic_standard",
        produced_by_step="adjusted_association",
        script_evidence_id=code_ev.evidence_id,
    )
    sum_ev = evidence.register_file(
        kind="statistic",
        description="Primary landmark association summary.",
        source_path=sum_path,
        evidence_id="sum_adj",
        producer="runner",
        generation_mode="deterministic_standard",
        produced_by_step="adjusted_association",
        script_evidence_id=code_ev.evidence_id,
    )
    authority_payload = {
        "evidence": [rec.model_dump(mode="json") for rec in evidence.records()],
        "per_step_records": [
            {
                "step_id": "adjusted_association",
                "status": "ok",
                "planned_analysis_role": "primary",
                "analysis_request": {
                    "step": {
                        "step_id": "adjusted_association",
                        "planned_analysis_role": "primary",
                    }
                },
                "executed_code_sha256": code_ev.sha256,
                "evidence_ids": [
                    code_ev.evidence_id,
                    coef_ev.evidence_id,
                    sum_ev.evidence_id,
                ],
                "step_summary_evidence_id": sum_ev.evidence_id,
                "step_summary": adj_sum,
            }
        ],
    }
    return run_dir, lm_coh_pq, authority_payload, evidence


def test_emittable_robustness_replay_step_routes_to_standard_owner_with_universe_capability(
    tmp_path: Path,
) -> None:
    universe_pq = tmp_path / "cohort.parquet"
    _synthetic_landmark_frame().to_parquet(universe_pq, index=False)
    ctx = _landmark_context(universe_pq)
    plan = _plan_family_study(ctx)
    authority = _landmark_categorical_authority()
    plan = authority.bind_plan(plan)

    rob_step = next(s for s in plan.steps if s.step_id == "robustness_replay")
    assert robustness_replay_spec_is_emittable(rob_step) is True

    decision = resolve_standard_executor(
        rob_step,
        plan=plan,
        current_case_scientific_runtime_authority=authority,
        scientific_runtime_projection_sha256="c" * 64,
    )
    assert decision.claimed_by == ROBUSTNESS_REPLAY_ANALYSIS_KIND
    selection = decision.render_selection()
    assert selection is not None
    assert selection.analysis_kind == ROBUSTNESS_REPLAY_ANALYSIS_KIND
    assert "_run_robustness_preflight_from_env()" in selection.code

    # Typed universe capability stays strictly gated on the explicit deterministic owner.
    assert (
        preselection_universe_capability(
            step=rob_step,
            plan=plan,
            owner_capability=PreselectionUniverseOwnerCapability.DETERMINISTIC_ROBUSTNESS_REPLAY,
        )
        is PreselectionUniverseOwnerCapability.DETERMINISTIC_ROBUSTNESS_REPLAY
    )
    assert (
        preselection_universe_capability(
            step=rob_step,
            plan=plan,
            owner_capability=None,
        )
        is None
    )


def test_e1_landmark_categorical_early_stay_cohort_robustness_replay_succeeds_end_to_end(
    tmp_path: Path,
) -> None:
    universe_pq = tmp_path / "cohort.parquet"
    universe_df = _synthetic_landmark_frame()
    universe_df.to_parquet(universe_pq, index=False)
    ctx = _landmark_context(universe_pq)
    plan = _plan_family_study(ctx)
    assert [spec.spec_id for spec in plan.robustness_specs] == [
        "complete_case_primary_covariates",
        EARLY_STAY_SPEC_ID,
    ]
    authority = _landmark_categorical_authority()
    plan = authority.bind_plan(plan)

    run_dir, lm_coh_pq, authority_payload, evidence = _build_executed_landmark_run(
        tmp_path,
        ctx=ctx,
        plan=plan,
        universe_pq=universe_pq,
        authority=authority,
    )
    lm_df = pd.read_parquet(lm_coh_pq)
    expected_restricted_n = int((lm_df["los_icu"] > 1.0).sum())
    assert 0 < expected_restricted_n < len(lm_df)

    rob_out = run_dir / "steps" / "robustness_replay" / "outputs"
    _run_robustness_preflight(
        out_dir=rob_out,
        run_dir=run_dir,
        authority_payload=authority_payload,
        authority_error="",
        context_path=run_dir / "research_context.json",
        lock_path=run_dir / "robustness_specs_locked.json",
        cohort_path=lm_coh_pq,
        universe_path=universe_pq,
    )

    rob_sum_path = rob_out / "step_summary.json"
    rob_sum = json.loads(rob_sum_path.read_text(encoding="utf-8"))
    assert rob_sum["status"] == "ok", rob_sum
    assert rob_sum["blocking_reason"] is None

    matrix = pd.read_csv(rob_out / "robustness_matrix.csv").set_index("spec_id")
    primary_row = matrix.loc["primary"]
    cohort_row = matrix.loc[EARLY_STAY_SPEC_ID]
    assert bool(cohort_row["converged"]) is True
    assert cohort_row["estimability_status"] == "estimated"
    assert int(cohort_row["modeled_analytic_n"]) == expected_restricted_n
    assert int(cohort_row["modeled_analytic_n"]) < int(primary_row["modeled_analytic_n"])
    assert float(cohort_row["ci_low"]) <= float(cohort_row["point_estimate"]) <= float(cohort_row["ci_high"])
    assert float(cohort_row["point_estimate"]) != float(primary_row["point_estimate"])

    membership = pd.read_csv(rob_out / "membership_change_summary.csv").set_index("spec_id")
    mem_row = membership.loc[EARLY_STAY_SPEC_ID]
    assert bool(mem_row["membership_executable"]) is True
    assert int(mem_row["universe_n"]) == len(universe_df)
    assert int(mem_row["inflow_n"]) == 0
    assert int(mem_row["outflow_n"]) == len(lm_df) - expected_restricted_n
    assert int(mem_row["variant_membership_n"]) == expected_restricted_n

    # Finalize the run-level robustness panel cleanly with zero unexecuted holes.
    rob_sum_ev = evidence.register_file(
        kind="statistic",
        description="Robustness replay step summary.",
        source_path=rob_sum_path,
        evidence_id="sum_rob",
        producer="runner",
        generation_mode="deterministic_standard",
        produced_by_step="robustness_replay",
    )
    records = [
        *authority_payload["per_step_records"],
        {
            "step_id": "robustness_replay",
            "status": "ok",
            "deterministic_standard_analysis": ROBUSTNESS_REPLAY_ANALYSIS_KIND,
            "step_summary_evidence_id": rob_sum_ev.evidence_id,
            "step_summary": rob_sum,
        },
    ]
    panel_result = finalize_run_robustness_panel(
        run_dir=run_dir,
        plan=plan,
        per_step_records=records,
        cohort_path=lm_coh_pq,
        context=ctx,
        evidence=evidence,
        prompt_pack_version="test",
    )
    assert [f for f in panel_result.findings if f.severity == "error"] == []
    panel = load_robustness_panel(run_dir / "robustness_panel.json")
    assert panel is not None
    assert unexecuted_locked_spec_ids(panel) == []
    assert not_estimable_locked_specs(panel) == []


def test_host_declared_non_executable_variant_becomes_listed_limitation_and_run_delivers(
    tmp_path: Path,
) -> None:
    universe_pq = tmp_path / "cohort.parquet"
    _synthetic_landmark_frame().to_parquet(universe_pq, index=False)
    ctx = _landmark_context(universe_pq)
    plan = _plan_family_study(ctx)
    authority = _landmark_categorical_authority()
    plan = authority.bind_plan(plan)

    run_dir, lm_coh_pq, authority_payload, evidence = _build_executed_landmark_run(
        tmp_path,
        ctx=ctx,
        plan=plan,
        universe_pq=universe_pq,
        authority=authority,
    )

    # 1. Host-declared cohort variant without pre-selection universe -> limitation, not blocked!
    rob_out = run_dir / "steps" / "robustness_replay" / "outputs"
    _run_robustness_preflight(
        out_dir=rob_out,
        run_dir=run_dir,
        authority_payload=authority_payload,
        authority_error="",
        context_path=run_dir / "research_context.json",
        lock_path=run_dir / "robustness_specs_locked.json",
        cohort_path=lm_coh_pq,
        universe_path=None,
    )
    rob_sum_path = rob_out / "step_summary.json"
    rob_sum = json.loads(rob_sum_path.read_text(encoding="utf-8"))
    assert rob_sum["status"] == "ok", rob_sum
    assert rob_sum["blocking_reason"] is None

    matrix = pd.read_csv(rob_out / "robustness_matrix.csv").set_index("spec_id")
    assert EARLY_STAY_SPEC_ID in matrix.index
    lim_row = matrix.loc[EARLY_STAY_SPEC_ID]
    assert bool(lim_row["converged"]) is False
    assert pd.isna(lim_row["point_estimate"])
    assert lim_row["estimability_status"] == "not_estimated"

    not_est = rob_sum.get("not_estimated_variants") or []
    assert any(
        item.get("spec_id") == EARLY_STAY_SPEC_ID
        and item.get("status") == "not_estimated"
        and item.get("not_estimable_reason")
        == "host_variant_preselection_universe_unavailable"
        for item in not_est
    ), rob_sum
    assert any(EARLY_STAY_SPEC_ID in str(line) for line in rob_sum.get("limitations") or [])

    # Run-level panel records a warning (not an error) and consistency lists it under not_estimated.
    rob_sum_ev = evidence.register_file(
        kind="statistic",
        description="Robustness replay step summary with host limitation.",
        source_path=rob_sum_path,
        evidence_id="sum_rob_lim",
        producer="runner",
        generation_mode="deterministic_standard",
        produced_by_step="robustness_replay",
    )
    owner_record = {
        "step_id": "robustness_replay",
        "status": "ok",
        "deterministic_standard_analysis": ROBUSTNESS_REPLAY_ANALYSIS_KIND,
        "step_summary_evidence_id": rob_sum_ev.evidence_id,
        "step_summary": rob_sum,
    }
    panel_result = finalize_run_robustness_panel(
        run_dir=run_dir,
        plan=plan,
        per_step_records=[*authority_payload["per_step_records"], owner_record],
        cohort_path=lm_coh_pq,
        context=ctx,
        evidence=evidence,
        prompt_pack_version="test",
    )
    assert [f for f in panel_result.findings if f.severity == "error"] == []
    panel = load_robustness_panel(run_dir / "robustness_panel.json")
    assert panel is not None
    assert unexecuted_locked_spec_ids(panel) == []
    assert not_estimable_locked_specs(panel) == [
        (EARLY_STAY_SPEC_ID, "host_variant_preselection_universe_unavailable")
    ]
    consistency = robustness_consistency(panel)
    assert EARLY_STAY_SPEC_ID in consistency.not_estimated

    # Negative invariant C: unowned/generated step record cannot self-declare not_estimable_reason.
    generated_record = {
        k: v for k, v in owner_record.items() if k != "deterministic_standard_analysis"
    }
    unowned_panel = build_robustness_panel_from_records(
        specs=plan.robustness_specs,
        per_step_records=[*authority_payload["per_step_records"], generated_record],
    )
    assert unexecuted_locked_spec_ids(unowned_panel) == [EARLY_STAY_SPEC_ID]
    assert not_estimable_locked_specs(unowned_panel) == []

    # Negative invariant A: researcher-explicit cohort robustness requirement STILL stops closed.
    explicit_ctx = _landmark_context(
        universe_pq,
        extra_sensitivity_specs=[
            PrespecifiedSensitivitySpec(
                spec_id=EARLY_STAY_SPEC_ID,
                axis="cohort",
                strategy="alternate_eligibility",
            )
        ],
    )
    explicit_ctx_path = run_dir / "research_context_explicit.json"
    explicit_ctx_path.write_text(explicit_ctx.model_dump_json(indent=2), encoding="utf-8")
    rob_out_explicit = run_dir / "steps" / "robustness_replay_explicit" / "outputs"
    _run_robustness_preflight(
        out_dir=rob_out_explicit,
        run_dir=run_dir,
        authority_payload=authority_payload,
        authority_error="",
        context_path=explicit_ctx_path,
        lock_path=run_dir / "robustness_specs_locked.json",
        cohort_path=lm_coh_pq,
        universe_path=None,
    )
    explicit_sum = json.loads((rob_out_explicit / "step_summary.json").read_text(encoding="utf-8"))
    assert explicit_sum["status"] == "blocked"
    assert EARLY_STAY_SPEC_ID in str(explicit_sum["blocking_reason"])
    assert "not executable under the registered analysis contract" in str(
        explicit_sum["blocking_reason"]
    )

    # Negative invariant B: executable locked variant that fails to emit a verifiable estimate STILL fails closed.
    broken_run = tmp_path / "run_broken_exec"
    shutil.copytree(run_dir, broken_run)
    broken_script = broken_run / "steps" / "adjusted_association" / "analysis.py"
    broken_script.write_text("import sys; sys.exit(2)\n", encoding="utf-8")
    broken_sha = hashlib.sha256(broken_script.read_bytes()).hexdigest()
    # Update sealed code copy + authority payload so the script starts and exits non-zero.
    broken_code_copy = broken_run / "evidence" / "code_adj__analysis.py"
    broken_code_copy.write_bytes(broken_script.read_bytes())
    broken_authority = json.loads(json.dumps(authority_payload))
    for ev in broken_authority["evidence"]:
        if ev["evidence_id"] == "code_adj":
            ev["sha256"] = broken_sha
            ev["relative_path"] = "evidence/code_adj__analysis.py"
    broken_authority["per_step_records"][0]["executed_code_sha256"] = broken_sha

    rob_out_broken = broken_run / "steps" / "robustness_replay_broken" / "outputs"
    _run_robustness_preflight(
        out_dir=rob_out_broken,
        run_dir=broken_run,
        authority_payload=broken_authority,
        authority_error="",
        context_path=broken_run / "research_context.json",
        lock_path=broken_run / "robustness_specs_locked.json",
        cohort_path=broken_run
        / "steps"
        / "cohort_definition"
        / "outputs"
        / "analysis_cohort.parquet",
        universe_path=universe_pq,
    )
    broken_sum = json.loads((rob_out_broken / "step_summary.json").read_text(encoding="utf-8"))
    assert broken_sum["status"] == "blocked"
    assert "Executable locked robustness specifications did not emit verifiable estimates" in str(
        broken_sum["blocking_reason"]
    )
    assert EARLY_STAY_SPEC_ID in str(broken_sum["blocking_reason"])


def test_landmark_spline_family_does_not_lock_unexecutable_early_stay_variant(
    tmp_path: Path,
) -> None:
    universe_pq = tmp_path / "cohort_spline.parquet"
    _synthetic_landmark_frame(continuous=True).to_parquet(universe_pq, index=False)
    ctx = _landmark_context(universe_pq, continuous=True)
    plan = _plan_family_study(ctx, continuous=True)

    spec_ids = [spec.spec_id for spec in plan.robustness_specs]
    assert EARLY_STAY_SPEC_ID not in spec_ids
    assert "complete_case_primary_covariates" in spec_ids


def test_landmark_on_los_icu_does_not_offer_redundant_early_stay_variant(
    tmp_path: Path,
) -> None:
    universe_pq = tmp_path / "cohort_los_landmark.parquet"
    _synthetic_landmark_frame().to_parquet(universe_pq, index=False)
    ctx_landmark_los = _landmark_context(
        universe_pq, obs_var="los_icu", obs_unit="days"
    )
    menu_landmark = {
        entry.spec_id: entry
        for entry in build_variant_menu(
            ctx_landmark_los,
            model_variables=["grade_tier", "outcome_flag", "cov_num", "cov_cat"],
        )
    }
    assert menu_landmark[EARLY_STAY_SPEC_ID].available is False
    assert menu_landmark[EARLY_STAY_SPEC_ID].unavailable_en
    assert menu_landmark[EARLY_STAY_SPEC_ID].unavailable_zh

    ctx_min_stay = _landmark_context(
        universe_pq, cohort_constraints={"min_icu_los_hours": 24.0}
    )
    menu_min_stay = {
        entry.spec_id: entry
        for entry in build_variant_menu(
            ctx_min_stay,
            model_variables=["grade_tier", "outcome_flag", "cov_num", "cov_cat"],
        )
    }
    assert menu_min_stay[EARLY_STAY_SPEC_ID].available is False
