"""Host-owned standalone balance diagnostic on a verified cohort artifact."""

from __future__ import annotations

import json
import math
from pathlib import Path
import textwrap
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ...authority.plausibility import FlagOnlyPlausibilityScope
from ...canonical_json import canonical_sha256
from ...contracts.diagnostic_specs import (
    BALANCE_ACTION,
    BALANCE_KIND,
    BALANCE_OUTPUTS,
    CovariateBalanceSpec,
)
from ...contracts.dependence import resolve_patient_groups
from ...contracts.family_primary import (
    PROPENSITY_EFFECT_PRODUCT,
    PROPENSITY_OUTCOME_MODELS,
    PROPENSITY_PRIMARY_METHOD,
    FamilyPrimaryResultRequirement,
    propensity_execution_verdict,
)
from ...contracts.host_scaffold import HostScaffoldedScript
from ...methods.propensity_weighting import (
    compute_covariate_balance,
    compute_iptw_weights,
    estimate_propensity_scores,
    match_nearest_neighbor,
    _check_unit_contract as _check_unit_contract,
    covariate_balance_executor_owns_step as covariate_balance_executor_owns_step,
    covariate_balance_executor_verdict as covariate_balance_executor_verdict,
    covariate_balance_output_findings as covariate_balance_output_findings,
)
from ...robustness.estimators import fit_estimator
from ...schema import AnalysisStep
from .plausibility_receipt import render_standard_plausibility_receipt_code
from .typed_input_binding import load_typed_input, sha256_file, sole_typed_cohort_input

COVARIATE_BALANCE_ANALYSIS_KIND = BALANCE_KIND






def covariate_balance_executor_scaffold(
    step: AnalysisStep,
    *,
    plausibility_scope: FlagOnlyPlausibilityScope | None = None,
) -> HostScaffoldedScript:
    if not covariate_balance_executor_owns_step(step):
        raise ValueError("covariate_balance_step_contract_invalid")
    if plausibility_scope is not None:
        plausibility_scope.require_step(step.step_id)
    code = textwrap.dedent(f"""
        import json, os
        from pathlib import Path
        from easyicu.research_agent.execution.runners.typed_input_binding import load_step_cohort_frame
        from easyicu.research_agent.execution.runners.covariate_balance_executor import run_covariate_balance_from_bound

        frame, cohort_path = load_step_cohort_frame(
            typed_cohort_input={sole_typed_cohort_input(step)!r}, require_consumption_contract=True,
        )
    """).strip()
    if plausibility_scope is not None and plausibility_scope.expected_columns:
        code += (
            "\n\n"
            + render_standard_plausibility_receipt_code(
                plausibility_scope, frame_name="frame"
            ).strip()
        )
    epilogue = textwrap.dedent(f"""
        summary = run_covariate_balance_from_bound(
            frame=frame, source_cohort=cohort_path,
            spec=json.loads({step.covariate_balance_spec.model_dump_json()!r}),
            step_id={step.step_id!r}, typed_cohort_input={sole_typed_cohort_input(step)!r},
            run_dir=Path(os.environ["EASYICU_RUN_DIR"]),
            resolved_inputs=Path(os.environ["EASYICU_RESOLVED_INPUTS_JSON"]),
            out_dir=Path(os.environ["STEP_OUT_DIR"]),
        )
        print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    """).strip()
    return HostScaffoldedScript(prologue=code, epilogue=epilogue)


def covariate_balance_executor_code(step: AnalysisStep, **kwargs: Any) -> str:
    return covariate_balance_executor_scaffold(step, **kwargs).assembled()




def run_covariate_balance(
    *,
    frame: pd.DataFrame,
    spec: CovariateBalanceSpec | Mapping[str, Any],
    out_dir: Path,
    source_cohort: Path | None = None,
    step_id: str = "covariate_balance",
    write_summary: bool = True,
) -> dict[str, Any]:
    spec = CovariateBalanceSpec.model_validate(spec)
    result = compute_covariate_balance(frame, spec)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table_path = out_dir / "covariate_balance.csv"
    pd.DataFrame([row.model_dump(mode="json") for row in result.rows]).to_csv(
        table_path, index=False
    )
    receipt = {
        "schema_version": "easyicu.covariate_balance_receipt/1",
        "specification": spec.model_dump(mode="json"),
        "result": result.model_dump(mode="json"),
        "result_sha256": canonical_sha256(result.model_dump(mode="json")),
        "source_cohort_sha256": sha256_file(source_cohort) if source_cohort else None,
        "output_sha256": sha256_file(table_path),
        "variance_convention": "equal_weight_pooled_unweighted_sample_variance_ddof1_fixed_before_after",
        "ess_formula": "(sum(w))^2/sum(w^2)",
        "authority_scope": "analysis_only",
        "refit_performed": False,
    }
    receipt_path = out_dir / "covariate_balance_receipt.json"
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = {
        "step_id": step_id,
        "status": "ok",
        "analysis_status": "ok",
        "analysis_family": "causal_emulation",
        "deterministic_standard_analysis": BALANCE_KIND,
        "scientific_action_id": BALANCE_ACTION,
        "authority_scope": "analysis_only",
        "claim_ceiling": "analysis_only",
        "paper_authorization_allowed": False,
        "refit_performed": False,
        "analysis_unit": spec.analysis_unit,
        "n_total": result.input_n,
        "specification_sha256": result.specification_sha256,
        "result_sha256": receipt["result_sha256"],
        "source_cohort_sha256": receipt["source_cohort_sha256"],
        "output_files": dict(
            zip(BALANCE_OUTPUTS, (table_path.name, receipt_path.name))
        ),
        "interpretation": "measured_covariate_balance_descriptive_no_causal_effect",
    }
    if write_summary:
        (out_dir / "step_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return summary


def run_covariate_balance_from_bound(
    *,
    frame: pd.DataFrame,
    source_cohort: Path,
    spec: CovariateBalanceSpec | Mapping[str, Any],
    step_id: str,
    typed_cohort_input: str,
    run_dir: Path,
    resolved_inputs: Path | Mapping[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    spec = CovariateBalanceSpec.model_validate(spec)
    bound = load_typed_input(
        input_key=typed_cohort_input,
        run_dir=Path(run_dir).resolve(),
        resolved_inputs=resolved_inputs,
        step_id=step_id,
        require_consumption_contract=True,
        minimum_row_count=1,
    )
    _check_unit_contract(bound.binding, spec)
    if Path(source_cohort).resolve() != bound.path.resolve() or not frame.equals(
        bound.frame
    ):
        raise ValueError("covariate_balance_loaded_cohort_mismatch")
    return run_covariate_balance(
        frame=bound.frame,
        spec=spec,
        out_dir=out_dir,
        source_cohort=bound.path,
        step_id=step_id,
    )


def propensity_primary_executor_code(step: AnalysisStep, *, plausibility_scope=None) -> str:
    """Bind the one reviewed cohort and run the declared propensity analysis."""
    if not propensity_execution_verdict(step).claimed:
        raise ValueError("propensity_primary_step_contract_invalid")
    if plausibility_scope is not None:
        plausibility_scope.require_step(step.step_id)
    code = textwrap.dedent(f"""
        import json, os
        from pathlib import Path
        from easyicu.research_agent.execution.runners.typed_input_binding import load_step_cohort_frame
        from easyicu.research_agent.execution.runners.covariate_balance_executor import run_propensity_primary

        frame, cohort_path = load_step_cohort_frame(
            typed_cohort_input={sole_typed_cohort_input(step)!r}, require_consumption_contract=True,
        )
    """).strip()
    if plausibility_scope is not None and plausibility_scope.expected_columns:
        code += "\n" + render_standard_plausibility_receipt_code(plausibility_scope, frame_name="frame").strip()
    return code + "\n" + textwrap.dedent(f"""
        summary = run_propensity_primary(
            frame=frame, source_cohort=cohort_path, step_id={step.step_id!r},
            requirement=json.loads({step.family_primary_result_requirement.model_dump_json()!r}),
            out_dir=Path(os.environ["STEP_OUT_DIR"]),
        )
        (Path(os.environ["STEP_OUT_DIR"]) / "step_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, allow_nan=False) + "\\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    """)


def _propensity_preparation(treatment, covariates, *, method, patient_groups):
    """Run the existing preparation kernels against the exact outcome cohort."""
    propensity = estimate_propensity_scores(treatment, covariates)
    scores = np.asarray(propensity.propensity_scores)
    treated, control = scores[treatment == 1], scores[treatment == 0]
    lower = max(treated.min(), control.min())
    upper = min(treated.max(), control.max())
    if lower > upper:
        raise ValueError("propensity_primary_no_common_support")
    overlap = {"propensity_overlap_lower": float(lower), "propensity_overlap_upper": float(upper)}
    if method == "iptw":
        weighting = compute_iptw_weights(treatment, propensity)
        return np.asarray(weighting.weights), patient_groups, overlap
    if patient_groups is not None and len(set(patient_groups)) != len(patient_groups):
        raise ValueError("propensity_primary_matching_requires_independent_units")
    matching = match_nearest_neighbor(treatment, covariates, propensity)
    if matching.n_pairs < 2:
        raise ValueError("propensity_primary_insufficient_matched_pairs")
    pairs = np.asarray(matching.pairs)
    groups = np.full(len(treatment), -1, dtype=int)
    groups[pairs.ravel()] = np.repeat(np.arange(matching.n_pairs), 2)
    return (groups >= 0).astype(float), groups, {**overlap, "matched_pairs": matching.n_pairs}


def _fit_propensity_outcome(requirement, rows, weights, groups):
    """Fit the marginal contrast through the shared robust outcome-model owner."""
    keep = weights > 0
    treatment = rows.loc[keep, [requirement.exposure_source]]
    outcome = rows.loc[keep, requirement.outcome]
    if requirement.effect_scale != "mean_difference" and any(
        set(outcome[treatment.iloc[:, 0] == group]) != {0.0, 1.0} for group in (0, 1)
    ):
        raise ValueError("propensity_primary_outcome_not_estimable_in_both_arms")
    fit = fit_estimator(
        cohort=None, X=treatment, y=outcome, kind=PROPENSITY_OUTCOME_MODELS[requirement.effect_scale],
        term=requirement.exposure_source, sample_weights=weights[keep],
        variance_estimator=requirement.uncertainty_method,
        cluster_groups=np.asarray(groups)[keep] if groups is not None else None,
    )
    values = (fit.point_estimate, fit.ci_low, fit.ci_high, fit.se)
    if (not fit.converged or fit.separation_detected or fit.n != int(keep.sum())
            or not all(value is not None and math.isfinite(value) for value in values)
            or not fit.ci_low < fit.point_estimate < fit.ci_high or fit.se <= 0):
        raise ValueError("propensity_primary_outcome_not_estimable")
    return {
        "exposure_source": requirement.exposure_source,
        "outcome": requirement.outcome,
        "effect_scale": requirement.effect_scale,
        "estimator": requirement.estimator,
        "outcome_model": PROPENSITY_OUTCOME_MODELS[requirement.effect_scale],
        "estimand": requirement.estimand,
        "analysis_population": requirement.population,
        "uncertainty_method": fit.variance_estimator,
        "interval_level": 0.95,
        "effect_estimate": fit.point_estimate,
        "ci_low": fit.ci_low,
        "ci_high": fit.ci_high,
        "standard_error": fit.se,
        "n_analyzed": fit.n,
    }


def run_propensity_primary(*, frame, source_cohort, step_id, requirement, out_dir):
    """Publish the marginal effect and balance of its exact adjustment cohort."""
    requirement = FamilyPrimaryResultRequirement.model_validate(requirement)
    spec = requirement.propensity_spec
    identity, treatment, outcome = spec.unit_id_column, requirement.exposure_source, requirement.outcome
    covariates = list(requirement.covariates)
    model_columns = [treatment, outcome, *covariates]
    grouping = spec.dependence
    columns = list(dict.fromkeys([identity, *model_columns, *([grouping.group_source] if grouping else [])]))
    if not frame.columns.is_unique or not set(columns) <= set(frame.columns):
        raise ValueError("propensity_primary_missing_columns")
    ids = frame[identity]
    if ids.isna().any() or ids.astype(str).str.strip().eq("").any() or ids.astype(str).duplicated().any():
        raise ValueError("propensity_primary_invalid_analysis_unit")
    rows = frame.loc[:, columns].dropna(subset=model_columns).reset_index(drop=True).copy()
    groups = None
    if grouping:
        group_values = rows[grouping.group_source]
        if group_values.isna().any():
            raise ValueError("propensity_primary_missing_patient_group")
        groups = resolve_patient_groups(group_values, requirement=grouping).groups
    rows[model_columns] = rows[model_columns].astype(float)
    if not np.isfinite(rows[model_columns].to_numpy()).all():
        raise ValueError("propensity_primary_nonfinite_input")
    if requirement.effect_scale != "mean_difference" and not set(rows[outcome]) <= {0.0, 1.0}:
        raise ValueError("propensity_primary_outcome_requires_binary_coding")
    weights, fit_groups, overlap = _propensity_preparation(
        rows[treatment], rows[covariates], method=requirement.estimator, patient_groups=groups,
    )
    effect = _fit_propensity_outcome(requirement, rows, weights, fit_groups)

    # Matching assigns zero weight outside the selected pairs. The existing
    # balance owner then uses the same pre-adjustment denominator for both SMDs.
    balance_frame = rows[[identity, treatment, *covariates]].copy()
    weight_column = "__propensity_weight__"
    while weight_column in balance_frame:
        weight_column += "_"
    balance_frame[weight_column] = weights
    balance = run_covariate_balance(
        frame=balance_frame, source_cohort=source_cohort, step_id=step_id, out_dir=out_dir,
        spec=CovariateBalanceSpec(
            unit_id_column=identity, analysis_unit="encounter", treatment_column=treatment,
            covariates=tuple({"column": name, "kind": "continuous"} for name in covariates),
            weight_column=weight_column,
        ),
        write_summary=False,
    )
    effect_path = out_dir / "causal_effect.csv"
    pd.DataFrame([effect]).to_csv(effect_path, index=False)
    return {
        **balance, "deterministic_standard_analysis": PROPENSITY_PRIMARY_METHOD,
        "scientific_action_id": None,
        "interpretation": "marginal_effect_under_causal_identification_assumptions",
        "n_total": len(frame), "n_complete_case": len(rows), "n_analyzed": effect["n_analyzed"],
        **overlap, "output_files": {**balance["output_files"], PROPENSITY_EFFECT_PRODUCT: effect_path.name},
    }
