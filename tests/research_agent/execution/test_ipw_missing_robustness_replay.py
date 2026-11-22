"""Failing-first E2E tests for host-owned IPW missing-data robustness replay (U35).

Uses purely synthetic data (no benchmark concepts or private tables):
1. Binary-outcome dataset with ~40% MAR exposure missingness: host menu locks
   ``host_ipw_complete_case``; deterministic replay produces an independent OR
   estimate differing from the unweighted complete-case primary with documented
   ESS and weight diagnostics; run-level robustness panel delivers cleanly.
2. Modified-Poisson (RR) primary with cluster-robust variance: IPW preserves RR
   scale and cluster-robust covariance.
3. Unsupportable missingness (too few incomplete rows, perfect separation of the
   selection model, unsupported HR effect scale): host IPW row is disclosed as
   ``not_estimated`` with a closed ``ROBUSTNESS_NOT_ESTIMABLE_REASONS`` code and
   never blocks delivery of a valid primary.
4. Negative invariants: researcher-explicit IPW still fails closed; unowned steps
   cannot self-declare not-estimable reasons; exact replay still refuses
   unsupported imputation strategies (``median_imputation``, ``multiple_imputation``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.contracts.dependence import PlannedDependenceRequirement
from easyicu.research_agent.contracts.model_terms import ModelTermSpec
from easyicu.research_agent.execution.runners.adjusted_association_executor import (
    adjusted_association_executor_code,
)
from easyicu.research_agent.execution.runners.deterministic_robustness import (
    ROBUSTNESS_REPLAY_ANALYSIS_KIND,
    _missing_strategy_audit,
    _run_robustness_preflight,
)
from easyicu.research_agent.planning.robustness_contract import RobustnessSpec
from easyicu.research_agent.planning.robustness_variant_menu import (
    IPW_COMPLETE_CASE_SPEC_ID,
    select_host_robustness_specs,
)
from easyicu.research_agent.planning.sensitivity_authority import (
    PrespecifiedSensitivitySpec,
)
from easyicu.research_agent.robustness.panel import (
    ROBUSTNESS_NOT_ESTIMABLE_REASONS,
    build_robustness_panel_from_records,
    load_robustness_panel,
    not_estimable_locked_specs,
    unexecuted_locked_spec_ids,
    write_locked_robustness_specs,
)
from easyicu.research_agent.robustness.runtime_panel import (
    finalize_run_robustness_panel,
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

MODEL_VARS = ["marker_score", "event_flag", "cov_num", "cov_bin"]


def _synthetic_mar_frame(
    *,
    n: int = 800,
    seed: int = 20261122,
    missing_mode: str = "mar_40pct",
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cov_num = rng.normal(0.0, 1.0, size=n)
    cov_bin = rng.binomial(1, 0.5, size=n)
    marker_true = rng.normal(0.5 * cov_num + 0.4 * cov_bin, 1.0, size=n)

    # Strong interaction between marker_score and cov_num ensures the covariate-
    # weighted target-population slope genuinely differs from unweighted CC under MAR.
    linpred_y = (
        -0.7
        + 0.45 * marker_true
        + 0.5 * cov_num
        + 0.35 * cov_bin
        + 0.85 * marker_true * cov_num
    )
    prob_y = 1.0 / (1.0 + np.exp(-linpred_y))
    event_flag = rng.binomial(1, prob_y, size=n)

    marker_obs = marker_true.astype(float).copy()
    if missing_mode == "mar_40pct":
        miss_logit = -0.45 + 1.35 * cov_num + 0.65 * cov_bin
        miss_prob = 1.0 / (1.0 + np.exp(-miss_logit))
        miss_mask = rng.random(n) < miss_prob
        marker_obs[miss_mask] = np.nan
    elif missing_mode == "too_few":
        marker_obs[:3] = np.nan
    elif missing_mode == "perfect_separation":
        # Missingness perfectly separated by cov_num > 0.6 while both cov_num and
        # cov_bin remain non-degenerate on the complete-case primary rows.
        marker_obs[cov_num > 0.6] = np.nan
    else:
        raise ValueError(f"unknown missing_mode: {missing_mode}")

    return pd.DataFrame(
        {
            "stay_id": np.arange(1, n + 1, dtype=int),
            "patient_group": [f"p{i // 2}:s{i % 2}" for i in range(n)],
            "marker_score": marker_obs,
            "event_flag": event_flag.astype(int),
            "cov_num": cov_num.astype(float),
            "cov_bin": cov_bin.astype(int),
        }
    )


def _context_from_frame(
    frame: pd.DataFrame,
    *,
    extra_sensitivity_specs: Sequence[PrespecifiedSensitivitySpec] = (),
) -> ResearchContext:
    n_total = int(len(frame))

    def _profile(col: str) -> MissingnessProfile:
        n_miss = int(frame[col].isna().sum())
        return MissingnessProfile(
            fraction_missing=n_miss / max(n_total, 1),
            n_missing=n_miss,
            n_total=n_total,
        )

    return ResearchContext(
        research_question=(
            "Estimate the association between marker_score and event_flag "
            "adjusted for cov_num and cov_bin."
        ),
        cohort=CohortDescriptor(
            cohort_name="synthetic_primary",
            database="synthetic",
            n_stays=n_total,
            id_columns=["stay_id"],
            outcome_columns=["event_flag"],
        ),
        variables=[
            ConceptDescriptor(name="stay_id", role=VariableRole.ID, dtype="int64"),
            ConceptDescriptor(
                name="marker_score",
                role=VariableRole.LAB,
                dtype="float64",
                missingness=_profile("marker_score"),
            ),
            ConceptDescriptor(
                name="event_flag",
                role=VariableRole.OUTCOME,
                dtype="int64",
                observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
                missingness=_profile("event_flag"),
            ),
            ConceptDescriptor(
                name="cov_num",
                role=VariableRole.DEMOGRAPHIC,
                dtype="float64",
                missingness=_profile("cov_num"),
            ),
            ConceptDescriptor(
                name="cov_bin",
                role=VariableRole.DEMOGRAPHIC,
                dtype="int64",
                observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
                missingness=_profile("cov_bin"),
            ),
        ],
        primary_exposure="marker_score",
        target_outcome="event_flag",
        user_preferences=UserPreferences(
            inferred_analysis_family="association_study",
            sensitivity_specs=list(extra_sensitivity_specs),
        ),
    )


def _model_step(
    *,
    method_family: str = "statsmodels_logit_mle",
    clustered: bool = False,
) -> AnalysisStep:
    dependence = (
        PlannedDependenceRequirement(
            cluster_unit="patient",
            variance_estimator="cluster_robust",
            group_source="patient_group",
            group_derivation="prefix_before_delimiter",
            delimiter=":s",
        )
        if clustered
        else None
    )
    req = PlannedModelRequirement(
        requirement_id="primary_assoc",
        outcome="event_flag",
        outcome_type="binary",
        method_family=method_family,
        exposure_source="marker_score",
        analysis_role="primary",
        analysis_set="complete_case",
        covariates=["cov_num", "cov_bin"],
        model_terms=[
            ModelTermSpec(
                name="marker_score",
                role="exposure",
                coding="continuous",
                transform="identity",
            ),
            ModelTermSpec(
                name="cov_num",
                role="covariate",
                coding="continuous",
                transform="identity",
            ),
            ModelTermSpec(
                name="cov_bin",
                role="covariate",
                coding="binary",
                levels=["0", "1"],
                reference_level="0",
                transform="treatment_contrast",
            ),
        ],
        dependence=dependence,
    )
    return AnalysisStep(
        step_id="05_primary_model",
        planned_analysis_role="primary",
        intent="Fit the declared primary adjusted association model.",
        inputs=["artifact:analysis_cohort", *MODEL_VARS],
        expected_outputs=["table:adjusted_association_estimates"],
        method="adjusted_association_models",
        model_requirements=[req],
    )


def _build_executed_run(
    tmp_path: Path,
    *,
    frame: pd.DataFrame,
    specs: Sequence[RobustnessSpec],
    context: ResearchContext,
    method_family: str = "statsmodels_logit_mle",
    clustered: bool = False,
) -> tuple[Path, Path, Dict[str, Any], EvidenceStore, AnalysisPlan]:
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    cohort_pq = run_dir / "analysis_cohort.parquet"
    frame.to_parquet(cohort_pq, index=False)
    cohort_sha = hashlib.sha256(cohort_pq.read_bytes()).hexdigest()

    (run_dir / "research_context.json").write_text(
        context.model_dump_json(indent=2), encoding="utf-8"
    )

    step = _model_step(method_family=method_family, clustered=clustered)
    plan = AnalysisPlan(
        research_question=context.research_question,
        analysis_type="association_study",
        steps=[step],
        robustness_specs=list(specs),
    )

    evidence = EvidenceStore(run_dir)
    write_locked_robustness_specs(
        run_dir=run_dir,
        plan=plan,
        evidence=evidence,
        prompt_pack_version="test",
        llm_signature="test",
    )

    step_dir = run_dir / "steps" / step.step_id
    out_dir = step_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    script_path = step_dir / "analysis.py"
    script_path.write_text(adjusted_association_executor_code(step), encoding="utf-8")

    # Provide a replay-compatible typed input manifest for artifact:analysis_cohort.
    manifest_path = step_dir / "resolved_inputs.json"
    identity_row = {
        "input_key": "artifact:analysis_cohort",
        "declared_kind": "artifact",
        "product": "analysis_cohort",
        "evidence_id": "ev_cohort",
        "sha256": cohort_sha,
        "produced_by_step": "01_cohort",
    }
    manifest_path.write_text(
        json.dumps(
            {
                "step_id": step.step_id,
                "inputs": {
                    "artifact:analysis_cohort": {
                        "absolute_path": str(cohort_pq),
                        "relative_path": cohort_pq.name,
                        "sha256": cohort_sha,
                        "declared_kind": "artifact",
                        "evidence_kind": "table",
                        "product": "analysis_cohort",
                        "evidence_id": "ev_cohort",
                        "produced_by_step": "01_cohort",
                        "identity_row": identity_row,
                        "product_contract": {
                            "schema_version": "easyicu.host_typed_product.v4",
                            "tabular_format": "parquet",
                            "columns": list(frame.columns),
                            "row_count": int(len(frame)),
                            "identity_row": identity_row,
                        },
                        "consumption_contract": {
                            "schema_version": "easyicu.verified_artifact_consumption/1",
                            "input_key": "artifact:analysis_cohort",
                            "mode": "all_rows",
                            "artifact_sha256": cohort_sha,
                            "verified_row_count": int(len(frame)),
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    env = os.environ.copy()
    env.update(
        {
            "COHORT_PARQUET": str(cohort_pq),
            "STEP_OUT_DIR": str(out_dir),
            "EASYICU_RUN_DIR": str(run_dir),
            "EASYICU_RESOLVED_INPUTS_JSON": str(manifest_path),
        }
    )
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"primary failed:\n{proc.stdout}\n{proc.stderr}"

    sum_path = out_dir / "step_summary.json"
    adj_sum = json.loads(sum_path.read_text(encoding="utf-8"))
    adj_sum["input_bindings"] = [
        {
            "input_key": "artifact:analysis_cohort",
            "loaded": True,
            "evidence_id": "ev_cohort",
            "sha256": cohort_sha,
            "row_count": int(len(frame)),
        }
    ]
    sum_path.write_text(
        json.dumps(adj_sum, indent=2, sort_keys=True), encoding="utf-8"
    )
    coef_path = out_dir / adj_sum["coefficient_table"]

    code_ev = evidence.register_file(
        kind="code",
        description="Primary adjusted association script.",
        source_path=script_path,
        evidence_id="code_primary",
        producer="runner",
        generation_mode="deterministic_standard",
        produced_by_step=step.step_id,
    )
    coef_ev = evidence.register_file(
        kind="table",
        description="Primary adjusted association coefficients.",
        source_path=coef_path,
        evidence_id="coef_primary",
        producer="runner",
        generation_mode="deterministic_standard",
        produced_by_step=step.step_id,
        script_evidence_id=code_ev.evidence_id,
    )
    sum_ev = evidence.register_file(
        kind="statistic",
        description="Primary adjusted association summary.",
        source_path=sum_path,
        evidence_id="sum_primary",
        producer="runner",
        generation_mode="deterministic_standard",
        produced_by_step=step.step_id,
        script_evidence_id=code_ev.evidence_id,
    )
    authority_payload = {
        "evidence": [rec.model_dump(mode="json") for rec in evidence.records()],
        "per_step_records": [
            {
                "step_id": step.step_id,
                "status": "ok",
                "planned_analysis_role": "primary",
                "analysis_request": {
                    "step": {
                        "step_id": step.step_id,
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
    return run_dir, cohort_pq, authority_payload, evidence, plan


def test_ipw_missing_robustness_replay_produces_independent_estimate_with_diagnostics_on_mar_exposure(
    tmp_path: Path,
) -> None:
    frame = _synthetic_mar_frame(n=800, missing_mode="mar_40pct")
    miss_frac = float(frame["marker_score"].isna().mean())
    assert 0.30 <= miss_frac <= 0.50

    ctx = _context_from_frame(frame)
    fill = select_host_robustness_specs(
        ctx,
        model_variables=MODEL_VARS,
        primary_is_complete_case=True,
    )
    assert IPW_COMPLETE_CASE_SPEC_ID in fill.added

    run_dir, cohort_pq, authority_payload, evidence, plan = _build_executed_run(
        tmp_path,
        frame=frame,
        specs=fill.specs,
        context=ctx,
    )

    rob_out = run_dir / "steps" / "robustness_replay" / "outputs"
    _run_robustness_preflight(
        out_dir=rob_out,
        run_dir=run_dir,
        authority_payload=authority_payload,
        authority_error="",
        context_path=run_dir / "research_context.json",
        lock_path=run_dir / "robustness_specs_locked.json",
        cohort_path=cohort_pq,
        universe_path=None,
    )

    rob_sum_path = rob_out / "step_summary.json"
    rob_sum = json.loads(rob_sum_path.read_text(encoding="utf-8"))
    assert rob_sum["status"] == "ok", rob_sum
    assert rob_sum["blocking_reason"] is None

    matrix = pd.read_csv(rob_out / "robustness_matrix.csv").set_index("spec_id")
    primary_row = matrix.loc["primary"]
    ipw_row = matrix.loc[IPW_COMPLETE_CASE_SPEC_ID]

    expected_complete_n = int(frame[MODEL_VARS].dropna().shape[0])
    assert bool(ipw_row["converged"]) is True
    assert ipw_row["estimability_status"] == "estimated"
    assert bool(ipw_row["independent_variant"]) is True
    assert int(ipw_row["modeled_analytic_n"]) == expected_complete_n
    assert int(ipw_row["modeled_analytic_n"]) < len(frame)
    assert (
        float(ipw_row["ci_low"])
        < float(ipw_row["point_estimate"])
        < float(ipw_row["ci_high"])
    )
    assert not math.isclose(
        float(ipw_row["point_estimate"]),
        float(primary_row["point_estimate"]),
        rel_tol=1e-3,
    )
    assert ipw_row["coefficient_source_table"] == "robustness_variant_coefficients.csv"
    assert ipw_row["coefficient_term"] == "marker_score"

    # Weight and ESS diagnostics are documented in both notes and replay contracts.
    notes_json = json.loads(
        (rob_out / "missingness_strategy_notes.json").read_text(encoding="utf-8")
    )
    strat_row = next(
        item
        for item in notes_json["strategies"]
        if item["spec_id"] == IPW_COMPLETE_CASE_SPEC_ID
    )
    diag = strat_row["ipw_diagnostics"]
    assert diag["selection_covariates"] == ["cov_num", "cov_bin"]
    assert diag["stabilized"] is True
    assert diag["truncate_quantiles"] == [0.01, 0.99]
    assert diag["n_complete"] == expected_complete_n
    assert diag["n_incomplete"] == len(frame) - expected_complete_n
    assert 0.0 < diag["effective_sample_size"] < expected_complete_n
    assert 0.0 < diag["ess_fraction"] < 1.0
    assert 0.0 < diag["weight_min"] <= diag["weight_p50"] <= diag["weight_max"]
    assert 0.5 <= diag["weight_mean"] <= 1.5

    # Run-level panel records the IPW row as an independent estimated variant.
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
        cohort_path=cohort_pq,
        context=ctx,
        evidence=evidence,
        prompt_pack_version="test",
    )
    assert [f for f in panel_result.findings if f.severity == "error"] == []
    panel = load_robustness_panel(run_dir / "robustness_panel.json")
    assert panel is not None
    assert panel.n_variants == 1
    assert unexecuted_locked_spec_ids(panel) == []
    assert not_estimable_locked_specs(panel) == []
    ipw_panel_row = next(r for r in panel.rows if r.spec_id == IPW_COMPLETE_CASE_SPEC_ID)
    assert ipw_panel_row.independent_variant is True
    assert ipw_panel_row.converged is True


def test_ipw_supports_modified_poisson_rr_and_cluster_robust_variance(
    tmp_path: Path,
) -> None:
    frame = _synthetic_mar_frame(n=800, missing_mode="mar_40pct")
    ctx = _context_from_frame(frame)
    fill = select_host_robustness_specs(
        ctx, model_variables=MODEL_VARS, primary_is_complete_case=True
    )
    run_dir, cohort_pq, authority_payload, _evidence, _plan = _build_executed_run(
        tmp_path,
        frame=frame,
        specs=fill.specs,
        context=ctx,
        method_family="statsmodels_glm_poisson_log_robust",
        clustered=True,
    )

    rob_out = run_dir / "steps" / "robustness_replay" / "outputs"
    _run_robustness_preflight(
        out_dir=rob_out,
        run_dir=run_dir,
        authority_payload=authority_payload,
        authority_error="",
        context_path=run_dir / "research_context.json",
        lock_path=run_dir / "robustness_specs_locked.json",
        cohort_path=cohort_pq,
        universe_path=None,
    )
    rob_sum = json.loads((rob_out / "step_summary.json").read_text(encoding="utf-8"))
    assert rob_sum["status"] == "ok", rob_sum
    assert rob_sum["primary_effect_scale"] == "RR"

    matrix = pd.read_csv(rob_out / "robustness_matrix.csv").set_index("spec_id")
    ipw_row = matrix.loc[IPW_COMPLETE_CASE_SPEC_ID]
    assert bool(ipw_row["converged"]) is True
    assert ipw_row["effect_scale"] == "RR"
    assert ipw_row["variance_estimator"] == "cluster_robust"
    assert not math.isclose(
        float(ipw_row["point_estimate"]),
        float(matrix.loc["primary"]["point_estimate"]),
        rel_tol=1e-3,
    )


def test_ipw_not_estimable_cases_disclose_typed_reasons_without_blocking_delivery(
    tmp_path: Path,
) -> None:
    ipw_spec = RobustnessSpec(
        spec_id=IPW_COMPLETE_CASE_SPEC_ID,
        axis="missing",
        description="Stabilized IPW refit of the declared primary model.",
        missing_override={
            "strategy": "inverse_probability_weighting",
            "variables": list(MODEL_VARS),
            "selection_covariates": ["cov_num", "cov_bin"],
            "stabilized": True,
            "truncate_quantiles": [0.01, 0.99],
            "min_incomplete_rows": 10,
            "seed": 20260101,
        },
    )

    # Case 1: too few incomplete rows (3 < 10) -> ipw_insufficient_incomplete_rows
    # Case 2: perfect separation of selection model -> ipw_selection_model_separation
    for case_name, mode, expected_reason in (
        ("too_few", "too_few", "ipw_insufficient_incomplete_rows"),
        ("separation", "perfect_separation", "ipw_selection_model_separation"),
    ):
        case_dir = tmp_path / case_name
        frame = _synthetic_mar_frame(n=400, missing_mode=mode)
        ctx = _context_from_frame(frame)
        run_dir, cohort_pq, authority_payload, evidence, plan = _build_executed_run(
            case_dir,
            frame=frame,
            specs=[ipw_spec],
            context=ctx,
        )
        rob_out = run_dir / "steps" / "robustness_replay" / "outputs"
        _run_robustness_preflight(
            out_dir=rob_out,
            run_dir=run_dir,
            authority_payload=authority_payload,
            authority_error="",
            context_path=run_dir / "research_context.json",
            lock_path=run_dir / "robustness_specs_locked.json",
            cohort_path=cohort_pq,
            universe_path=None,
        )
        rob_sum_path = rob_out / "step_summary.json"
        rob_sum = json.loads(rob_sum_path.read_text(encoding="utf-8"))
        assert rob_sum["status"] == "ok", rob_sum
        assert rob_sum["blocking_reason"] is None

        matrix = pd.read_csv(rob_out / "robustness_matrix.csv").set_index("spec_id")
        row = matrix.loc[IPW_COMPLETE_CASE_SPEC_ID]
        assert bool(row["converged"]) is False
        assert pd.isna(row["point_estimate"])
        assert row["estimability_status"] == "not_estimated"

        assert expected_reason in ROBUSTNESS_NOT_ESTIMABLE_REASONS
        not_est = rob_sum.get("not_estimated_variants") or []
        assert any(
            item.get("spec_id") == IPW_COMPLETE_CASE_SPEC_ID
            and item.get("not_estimable_reason") == expected_reason
            for item in not_est
        ), rob_sum

        rob_sum_ev = evidence.register_file(
            kind="statistic",
            description="Robustness replay summary with typed not-estimable IPW.",
            source_path=rob_sum_path,
            evidence_id=f"sum_rob_{case_name}",
            producer="runner",
            generation_mode="deterministic_standard",
            produced_by_step="robustness_replay",
        )
        panel_result = finalize_run_robustness_panel(
            run_dir=run_dir,
            plan=plan,
            per_step_records=[
                *authority_payload["per_step_records"],
                {
                    "step_id": "robustness_replay",
                    "status": "ok",
                    "deterministic_standard_analysis": ROBUSTNESS_REPLAY_ANALYSIS_KIND,
                    "step_summary_evidence_id": rob_sum_ev.evidence_id,
                    "step_summary": rob_sum,
                },
            ],
            cohort_path=cohort_pq,
            context=ctx,
            evidence=evidence,
            prompt_pack_version="test",
        )
        assert [f for f in panel_result.findings if f.severity == "error"] == []
        panel = load_robustness_panel(run_dir / "robustness_panel.json")
        assert panel is not None
        assert unexecuted_locked_spec_ids(panel) == []
        assert not_estimable_locked_specs(panel) == [
            (IPW_COMPLETE_CASE_SPEC_ID, expected_reason)
        ]

    # Case 3: unsupported primary effect scale (HR / Cox) -> ipw_effect_scale_not_supported,
    # non-blocking for host-declared IPW.
    hr_dir = tmp_path / "hr_scale"
    frame = _synthetic_mar_frame(n=400, missing_mode="mar_40pct")
    ctx = _context_from_frame(frame)
    run_dir = hr_dir / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    cohort_pq = run_dir / "analysis_cohort.parquet"
    frame.to_parquet(cohort_pq, index=False)
    (run_dir / "research_context.json").write_text(
        ctx.model_dump_json(indent=2), encoding="utf-8"
    )
    plan = AnalysisPlan(
        research_question=ctx.research_question,
        analysis_type="survival_analysis",
        steps=[],
        robustness_specs=[ipw_spec],
    )
    evidence = EvidenceStore(run_dir)
    write_locked_robustness_specs(
        run_dir=run_dir,
        plan=plan,
        evidence=evidence,
        prompt_pack_version="test",
        llm_signature="test",
    )
    hr_sum_path = run_dir / "steps" / "05_cox" / "outputs" / "step_summary.json"
    hr_sum_path.parent.mkdir(parents=True, exist_ok=True)
    n_cc = int(frame[MODEL_VARS].dropna().shape[0])
    hr_sum = {
        "status": "ok",
        "primary_predictor": "marker_score",
        "hazard_ratio": 1.45,
        "hazard_ratio_ci_low": 1.15,
        "hazard_ratio_ci_high": 1.82,
        "n_total": n_cc,
        "n_analysis": n_cc,
    }
    hr_sum_path.write_text(json.dumps(hr_sum), encoding="utf-8")
    hr_ev = evidence.register_file(
        kind="statistic",
        description="Primary Cox summary.",
        source_path=hr_sum_path,
        evidence_id="sum_cox",
        producer="runner",
        generation_mode="deterministic_standard",
        produced_by_step="05_cox",
    )
    hr_authority = {
        "evidence": [rec.model_dump(mode="json") for rec in evidence.records()],
        "per_step_records": [
            {
                "step_id": "05_cox",
                "status": "ok",
                "planned_analysis_role": "primary",
                "analysis_request": {
                    "step": {
                        "step_id": "05_cox",
                        "planned_analysis_role": "primary",
                    }
                },
                "step_summary_evidence_id": hr_ev.evidence_id,
                "step_summary": hr_sum,
            }
        ],
    }
    rob_out = run_dir / "steps" / "robustness_replay" / "outputs"
    _run_robustness_preflight(
        out_dir=rob_out,
        run_dir=run_dir,
        authority_payload=hr_authority,
        authority_error="",
        context_path=run_dir / "research_context.json",
        lock_path=run_dir / "robustness_specs_locked.json",
        cohort_path=cohort_pq,
        universe_path=None,
    )
    rob_sum_path = rob_out / "step_summary.json"
    rob_sum = json.loads(rob_sum_path.read_text(encoding="utf-8"))
    assert rob_sum["status"] == "ok", rob_sum
    assert rob_sum["blocking_reason"] is None
    assert any(
        item.get("spec_id") == IPW_COMPLETE_CASE_SPEC_ID
        and item.get("not_estimable_reason") == "ipw_effect_scale_not_supported"
        for item in (rob_sum.get("not_estimated_variants") or [])
    ), rob_sum
    rob_sum_ev = evidence.register_file(
        kind="statistic",
        description="Robustness replay summary for unsupported HR effect scale.",
        source_path=rob_sum_path,
        evidence_id="sum_rob_hr",
        producer="runner",
        generation_mode="deterministic_standard",
        produced_by_step="robustness_replay",
    )
    hr_panel_result = finalize_run_robustness_panel(
        run_dir=run_dir,
        plan=plan,
        per_step_records=[
            *hr_authority["per_step_records"],
            {
                "step_id": "robustness_replay",
                "status": "ok",
                "deterministic_standard_analysis": ROBUSTNESS_REPLAY_ANALYSIS_KIND,
                "step_summary_evidence_id": rob_sum_ev.evidence_id,
                "step_summary": rob_sum,
            },
        ],
        cohort_path=cohort_pq,
        context=ctx,
        evidence=evidence,
        prompt_pack_version="test",
    )
    assert [f for f in hr_panel_result.findings if f.severity == "error"] == []
    hr_panel = load_robustness_panel(run_dir / "robustness_panel.json")
    assert hr_panel is not None
    assert unexecuted_locked_spec_ids(hr_panel) == []
    assert not_estimable_locked_specs(hr_panel) == [
        (IPW_COMPLETE_CASE_SPEC_ID, "ipw_effect_scale_not_supported")
    ]


def test_ipw_negative_invariants_preserve_fail_closed_contracts(
    tmp_path: Path,
) -> None:
    ipw_spec = RobustnessSpec(
        spec_id=IPW_COMPLETE_CASE_SPEC_ID,
        axis="missing",
        description="Stabilized IPW refit.",
        missing_override={
            "strategy": "inverse_probability_weighting",
            "variables": list(MODEL_VARS),
            "selection_covariates": ["cov_num", "cov_bin"],
            "stabilized": True,
            "truncate_quantiles": [0.01, 0.99],
            "min_incomplete_rows": 10,
            "seed": 20260101,
        },
    )
    frame = _synthetic_mar_frame(n=400, missing_mode="perfect_separation")

    # 1. Researcher-explicit missing sensitivity STILL blocks closed on separation.
    explicit_ctx = _context_from_frame(
        frame,
        extra_sensitivity_specs=[
            PrespecifiedSensitivitySpec(
                spec_id=IPW_COMPLETE_CASE_SPEC_ID,
                axis="missing_data",
                strategy="inverse_probability_weighting",
                execution_variables=tuple(MODEL_VARS),
            )
        ],
    )
    run_dir, cohort_pq, authority_payload, _evidence, plan = _build_executed_run(
        tmp_path / "explicit",
        frame=frame,
        specs=[ipw_spec],
        context=explicit_ctx,
    )
    rob_out = run_dir / "steps" / "robustness_replay" / "outputs"
    _run_robustness_preflight(
        out_dir=rob_out,
        run_dir=run_dir,
        authority_payload=authority_payload,
        authority_error="",
        context_path=run_dir / "research_context.json",
        lock_path=run_dir / "robustness_specs_locked.json",
        cohort_path=cohort_pq,
        universe_path=None,
    )
    explicit_sum = json.loads((rob_out / "step_summary.json").read_text(encoding="utf-8"))
    assert explicit_sum["status"] == "blocked"
    assert IPW_COMPLETE_CASE_SPEC_ID in str(explicit_sum["blocking_reason"])

    # 2. Unowned step record cannot self-declare IPW not-estimable reasons.
    unowned_panel = build_robustness_panel_from_records(
        specs=[ipw_spec],
        per_step_records=[
            *authority_payload["per_step_records"],
            {
                "step_id": "generated_rob",
                "status": "ok",
                "step_summary_evidence_id": "ev_gen",
                "step_summary": {
                    "robustness_rows": [
                        {
                            "spec_id": IPW_COMPLETE_CASE_SPEC_ID,
                            "axis": "missing",
                            "n": 0,
                            "point_estimate": None,
                            "ci_low": None,
                            "ci_high": None,
                            "se": None,
                            "converged": False,
                            "not_estimable_reason": "ipw_selection_model_separation",
                        }
                    ]
                },
            },
        ],
    )
    assert unexecuted_locked_spec_ids(unowned_panel) == [IPW_COMPLETE_CASE_SPEC_ID]
    assert not_estimable_locked_specs(unowned_panel) == []

    # 3. Exact structured replay STILL refuses unsupported imputation strategies.
    unsupported = [
        RobustnessSpec(
            spec_id="mi_unsupported",
            axis="missing",
            description="Unsupported MI.",
            missing_override={"strategy": "multiple_imputation"},
        ),
        RobustnessSpec(
            spec_id="median_unsupported",
            axis="missing",
            description="Unsupported median imputation.",
            missing_override={"strategy": "median_imputation"},
        ),
    ]
    audits = _missing_strategy_audit(
        unsupported, structured_source_aware_available=True
    )
    assert all(row["strategy_executable"] is False for row in audits)
    assert all(
        "exact replay refuses to invent an imputation fit" in row["notes"]
        for row in audits
    )
