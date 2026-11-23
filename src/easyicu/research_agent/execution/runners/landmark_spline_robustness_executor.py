"""Deterministic robustness projection for a signed landmark-spline result.

This owner does not fit another model. It projects the digest-bound contrast
and linear-sensitivity tables produced by ``LandmarkSplineRuntimeAuthority``
and explicitly planned covariate-form effect products into the generic
robustness products required by downstream renderers.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any, Mapping

from ...authority.current_case_scientific_runtime import (
    LandmarkSplineRuntimeAuthority,
    load_current_case_scientific_runtime_authority,
)
from ...schema import AnalysisPlan, AnalysisStep
from ...numeric_scalars import coerce_finite_float
from ...planning.robustness_contract import RobustnessSpec, complete_case_variables
from .deterministic_robustness import (
    declared_robustness_product_registrations,
    robustness_replay_spec_is_emittable,
)
from .bound_variable_display import BoundVariableDisplay, load_bound_variable_display

LANDMARK_SPLINE_ROBUSTNESS_ANALYSIS_KIND = "signed_landmark_spline_robustness"

_REQUIRED_REPLAY_OUTPUTS = frozenset(
    {
        "robustness_matrix",
        "robustness_summary",
        "primary_effect",
        "complete_case_n",
        "missingness_strategy_notes",
    }
)


def _declared_replay_outputs(step: AnalysisStep) -> frozenset[str]:
    spec = step.robustness_replay_spec
    if spec is None:
        return frozenset()
    return frozenset(item.output for item in spec.products)


def landmark_spline_robustness_executor_owns_step(
    step: AnalysisStep,
    *,
    plan: AnalysisPlan,
    authority: LandmarkSplineRuntimeAuthority | Mapping[str, Any] | None,
) -> bool:
    if authority is None:
        return False
    sealed = load_current_case_scientific_runtime_authority(authority)
    if not isinstance(sealed, LandmarkSplineRuntimeAuthority):
        return False
    sealed.governed_step(plan)
    if step.robustness_replay_spec is None:
        return False
    parents = sealed.functional_form_effect_parents(plan.steps, consumer=step)
    expected = (
        sealed.downstream_parent_product, sealed.linear_sensitivity_product,
        *(key for parent in parents for key in parent.expected_outputs[1:]),
    )
    return bool(
        step.planned_analysis_role == "sensitivity"
        and tuple(step.inputs) == expected
        and all(any(c.input_key == key and c.mode == "all_rows" for c in step.input_consumption_contracts) for key in expected)
        and robustness_replay_spec_is_emittable(step)
        and _declared_replay_outputs(step) == _REQUIRED_REPLAY_OUTPUTS
    )


def landmark_spline_robustness_executor_code(
    step: AnalysisStep,
    *,
    authority: LandmarkSplineRuntimeAuthority | Mapping[str, Any],
    runtime_projection_sha256: str,
    plan: AnalysisPlan | None = None,
) -> str:
    sealed = load_current_case_scientific_runtime_authority(authority)
    if not isinstance(sealed, LandmarkSplineRuntimeAuthority):
        raise TypeError("landmark robustness executor requires landmark authority")
    authority_json = json.dumps(sealed.model_dump(mode="json"), sort_keys=True)
    step_json = json.dumps(step.model_dump(mode="json"), sort_keys=True)
    parents = sealed.functional_form_effect_parents(plan.steps, consumer=step) if plan is not None else ()
    expected = (sealed.downstream_parent_product, sealed.linear_sensitivity_product, *(
        key for parent in parents for key in parent.expected_outputs[1:]
    ))
    if tuple(step.inputs) != expected:
        raise ValueError("landmark robustness scaffold lacks the exact reviewed effect parents")
    parents_json = json.dumps([parent.model_dump(mode="json") for parent in parents], sort_keys=True)
    return textwrap.dedent(
        f"""
        import json
        import os
        from pathlib import Path

        from easyicu.research_agent.schema import AnalysisStep
        from easyicu.research_agent.execution.runners.landmark_spline_robustness_executor import (
            run_bound_landmark_spline_robustness,
        )

        run_bound_landmark_spline_robustness(
            step=AnalysisStep.model_validate(json.loads({json.dumps(step_json)})),
            authority=json.loads({json.dumps(authority_json)}),
            runtime_projection_sha256={runtime_projection_sha256!r},
            functional_form_parents=tuple(AnalysisStep.model_validate(item) for item in json.loads({json.dumps(parents_json)})),
            run_dir=Path(os.environ["EASYICU_RUN_DIR"]),
            resolved_inputs=Path(os.environ["EASYICU_RESOLVED_INPUTS_JSON"]),
            out_dir=Path(os.environ["STEP_OUT_DIR"]),
        )
        """
    ).strip()


def _contrast_coordinate_column(frame: Any) -> str:
    # The current producer names the coordinate explicitly. Its exposure label
    # and density metadata are not additional candidate coordinates.
    if "exposure_value" in frame.columns:
        return "exposure_value"
    reserved = {
        "adjusted_odds_ratio",
        "ci_low",
        "ci_high",
    }
    candidates = [
        str(column)
        for column in frame.columns
        if str(column) not in reserved and "reference" not in str(column).casefold()
    ]
    if len(candidates) != 1:
        raise ValueError(
            "signed landmark contrasts must expose one non-reference coordinate"
        )
    return candidates[0]


def _summary_rows(matrix: Any) -> Any:
    import pandas as pd

    rows = []
    for (axis, contrast_id), group in matrix.groupby(["axis", "contrast_id"], sort=False, dropna=False):
        converged = group[group["converged"].astype(bool)]
        rows.append(
            {
                "axis": axis,
                "contrast_id": contrast_id,
                "total_specs": int(group["spec_id"].nunique()),
                "converged_specs": int(converged["spec_id"].nunique()),
                "non_independent_specs": int(
                    group.loc[~group["independent_variant"].astype(bool), "spec_id"].nunique()
                ),
                "range_low": (
                    float(converged["ci_low"].min()) if not converged.empty else None
                ),
                "range_high": (
                    float(converged["ci_high"].max()) if not converged.empty else None
                ),
            }
        )
    return pd.DataFrame(rows)


def _matching_complete_case_spec_id(
    *,
    specs: list[RobustnessSpec],
    authority: LandmarkSplineRuntimeAuthority,
) -> str:
    """Bind the documentation row to one scientifically equivalent lock entry."""

    model_variables = set(authority.model_complete_case_columns)
    matches = [
        spec.spec_id
        for spec in specs
        if spec.axis == "missing"
        and (variables := complete_case_variables(spec)) is not None
        and set(variables) == model_variables
    ]
    if len(matches) != 1:
        raise ValueError(
            "signed landmark robustness requires exactly one locked complete-case "
            "spec over the primary model variables; matched "
            f"{len(matches)}"
        )
    return matches[0]


def run_landmark_spline_robustness(
    *,
    step: AnalysisStep,
    authority: LandmarkSplineRuntimeAuthority | Mapping[str, Any],
    runtime_projection_sha256: str,
    contrasts: Any,
    linear_sensitivity: Any,
    contrast_evidence_id: str,
    linear_evidence_id: str,
    out_dir: Path,
    complete_case_spec_id: str,
    input_bindings: list[dict[str, Any]] | None = None,
    variable_display: BoundVariableDisplay | None = None,
    functional_form_effects: tuple = (),
    functional_form_labels: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Project already-fitted signed outputs into the robustness contract."""

    import pandas as pd

    sealed = load_current_case_scientific_runtime_authority(authority)
    if not isinstance(sealed, LandmarkSplineRuntimeAuthority):
        raise TypeError("landmark robustness executor received wrong authority kind")
    if variable_display is not None and variable_display.column != sealed.exposure_column:
        raise ValueError("variable display differs from the authorized exposure")
    if len(str(runtime_projection_sha256)) != 64:
        raise ValueError("runtime projection digest is required")
    if not robustness_replay_spec_is_emittable(step):
        raise ValueError("landmark robustness step has no emittable replay contract")
    required_effect_columns = {
        "adjusted_odds_ratio",
        "ci_low",
        "ci_high",
    }
    if not required_effect_columns <= set(contrasts.columns):
        raise ValueError("signed landmark contrasts have an incompatible schema")
    if not required_effect_columns | {"n", "events"} <= set(linear_sensitivity.columns):
        raise ValueError("signed linear sensitivity has an incompatible schema")
    if len(contrasts) < 2 or len(linear_sensitivity) != 1:
        raise ValueError("signed landmark robustness inputs have unexpected rows")

    if "exposure" in contrasts.columns and not contrasts["exposure"].eq(
        sealed.exposure_column
    ).all():
        raise ValueError("signed landmark contrast exposure disagrees with authority")
    coordinate = _contrast_coordinate_column(contrasts)
    coordinates = contrasts[coordinate].map(
        lambda value: coerce_finite_float(value, label="contrast coordinate")
    )
    if coordinates.duplicated().any():
        raise ValueError("signed landmark contrast coordinates must be unique")
    ordered = contrasts.assign(**{coordinate: coordinates}).sort_values(coordinate)
    upper = ordered.iloc[-1]
    linear = linear_sensitivity.iloc[0]
    primary_or = coerce_finite_float(
        upper["adjusted_odds_ratio"], label="upper contrast OR"
    )
    primary_low = coerce_finite_float(upper["ci_low"], label="upper contrast CI low")
    primary_high = coerce_finite_float(upper["ci_high"], label="upper contrast CI high")
    complete_case_count = coerce_finite_float(linear["n"], label="complete-case n")
    event_count = coerce_finite_float(linear["events"], label="event count")
    if not complete_case_count.is_integer() or not event_count.is_integer():
        raise ValueError("signed landmark model counts must be integers")
    complete_case_n, events = int(complete_case_count), int(event_count)
    coordinate_value = coerce_finite_float(
        upper[coordinate], label="upper contrast coordinate"
    )
    reference_columns = [
        column for column in contrasts.columns if "reference" in str(column).casefold()
    ]
    if len(reference_columns) != 1:
        raise ValueError("signed landmark contrasts require one reference coordinate")
    reference_column = reference_columns[0]
    references = contrasts[reference_column].map(
        lambda value: coerce_finite_float(value, label="reference contrast coordinate")
    )
    if references.nunique() != 1:
        raise ValueError("signed landmark contrasts must share one reference coordinate")
    reference_value = coerce_finite_float(
        upper[reference_column], label="reference contrast coordinate"
    )
    increment_columns = [key for key in ("exposure_increment", "per_unit") if key in linear]
    if not increment_columns or any(coerce_finite_float(
        linear[key], label="linear exposure increment"
    ) != sealed.linear_sensitivity_per_unit for key in increment_columns):
        raise ValueError("signed linear sensitivity increment disagrees with authority")
    # Reporting projection only: the signed parent fit remains untouched.
    # Keep every point contrast, including the lower boundary, separate from
    # the linear sensitivity and from any secondary risk-set analysis.
    from ...authority.model_contrast_scientific_claims import ModelContrastReporting

    reportable_contrasts = ModelContrastReporting.model_validate({
        "schema_version": "easyicu.model_contrast_reporting/1",
        "execution_owner": "landmark_spline_robustness_executor_v1",
        "interpretation": sealed.interpretation,
        "runtime_projection_sha256": runtime_projection_sha256,
        "exposure": sealed.exposure_column,
        "outcome": sealed.outcome_column,
        "exposure_unit": (variable_display.unit if variable_display else None) or "recorded exposure units",
        "landmark_hours": sealed.landmark_hours,
        "population_rule": "alive_and_under_observation_at_landmark_with_valid_exposure",
        "n": complete_case_n,
        "events": events,
        "adjustment_columns": list(sealed.required_adjustment_columns),
        "confidence_level": 0.95,
        "interval_method": "wald_log_odds",
        "variance_estimator": "patient_cluster_robust" if sealed.dependence else "model_based",
        "contrasts": [
            {
                "kind": "spline_point", "source_evidence_id": contrast_evidence_id,
                "value": row[coordinate], "reference": row[reference_column],
                "estimate": row["adjusted_odds_ratio"],
                "lower": row["ci_low"], "upper": row["ci_high"],
            } for row in ordered.to_dict(orient="records")
        ] + [{
            "kind": "linear_increment", "source_evidence_id": linear_evidence_id,
            "value": sealed.linear_sensitivity_per_unit,
            "estimate": linear["adjusted_odds_ratio"],
            "lower": linear["ci_low"], "upper": linear["ci_high"],
        }] + [
            {
                "kind": "covariate_form_point",
                "source_evidence_id": effect.contrast_evidence_id,
                "target_column": effect.contract.form.target_column,
                "sensitivity_spec_id": effect.contract.spec_id,
                "value": row["exposure_value"], "reference": row["reference_exposure_value"],
                "estimate": row["adjusted_odds_ratio"], "lower": row["ci_low"], "upper": row["ci_high"],
            }
            for effect in functional_form_effects for row in effect.points.to_dict(orient="records")
        ],
    }).model_dump(mode="json")
    primary_effect_label = (
        f"upper signed curve-boundary contrast at {coordinate}={coordinate_value:g} "
        f"vs {reference_column}={reference_value:g}"
    )
    exposure_label = variable_display.label if variable_display else sealed.exposure_column
    exposure_unit = (variable_display.unit if variable_display else None) or "recorded exposure units"
    contrast_label = f"{coordinate_value:g} vs {reference_value:g}"
    linear_label = f"Per {sealed.linear_sensitivity_per_unit:g} unit increase"
    if variable_display is not None:
        contrast_label = f"{exposure_label}: {contrast_label}"
        linear_label = f"{exposure_label}: {linear_label}"
        primary_effect_label = f"Upper nonlinear contrast, {contrast_label} {exposure_unit}"

    matrix_columns = [
        "spec_id",
        "spec_label",
        "contrast_id",
        "contrast_label",
        "effect_unit",
        "effect_scale",
        "point_estimate",
        "ci_low",
        "ci_high",
        "modeled_analytic_n",
        "n",
        "axis",
        "converged",
        "model_contract_n",
        "event_n",
        "model_id",
        "source_model_id",
        "exposure_source",
        "complete_case",
        "mean_imputation",
        "median_imputation",
        "independent_variant",
        "notes",
        "evidence_id",
    ]
    base = {
        "effect_scale": "OR",
        "effect_unit": exposure_unit,
        "modeled_analytic_n": complete_case_n,
        "n": complete_case_n,
        "converged": True,
        "model_contract_n": complete_case_n,
        "event_n": events,
        "source_model_id": "signed_landmark_spline_primary",
        "exposure_source": sealed.exposure_column,
        "complete_case": True,
        "mean_imputation": False,
        "median_imputation": False,
    }
    rows = [
        {
            **base,
            "spec_id": "signed_upper_boundary_contrast",
            "spec_label": "Nonlinear model, upper contrast",
            "contrast_id": f"{sealed.exposure_column}:{coordinate_value:.17g}_vs_{reference_value:.17g}",
            "contrast_label": contrast_label,
            "point_estimate": primary_or,
            "ci_low": primary_low,
            "ci_high": primary_high,
            "axis": "primary",
            "model_id": "signed_landmark_spline_upper_boundary_contrast",
            "independent_variant": True,
            "notes": (
                f"Predeclared upper curve-boundary contrast at {coordinate}="
                f"{coordinate_value:g}; a display anchor, not a scalar summary "
                "of the nonlinear curve."
            ),
            "evidence_id": contrast_evidence_id,
        },
        {
            **base,
            "spec_id": "signed_linear_functional_form_sensitivity",
            "spec_label": "Linear sensitivity model",
            "contrast_id": f"{sealed.exposure_column}:per_{sealed.linear_sensitivity_per_unit:g}_unit_increase",
            "contrast_label": linear_label,
            "point_estimate": coerce_finite_float(
                linear["adjusted_odds_ratio"], label="linear sensitivity OR"
            ),
            "ci_low": coerce_finite_float(
                linear["ci_low"], label="linear sensitivity CI low"
            ),
            "ci_high": coerce_finite_float(
                linear["ci_high"], label="linear sensitivity CI high"
            ),
            "axis": "functional_form",
            "model_id": "signed_landmark_linear_sensitivity",
            "independent_variant": True,
            "notes": "Prespecified linear per-unit functional-form sensitivity.",
            "evidence_id": linear_evidence_id,
        },
        {
            **base,
            "spec_id": complete_case_spec_id,
            "spec_label": "Primary complete-case set",
            "contrast_id": f"{sealed.exposure_column}:{coordinate_value:.17g}_vs_{reference_value:.17g}",
            "contrast_label": contrast_label,
            "point_estimate": primary_or,
            "ci_low": primary_low,
            "ci_high": primary_high,
            "axis": "missing",
            "model_id": "signed_landmark_complete_case_documentation",
            "independent_variant": False,
            "notes": (
                "Documents the signed primary model's complete-case analysis set; "
                "this is not an independent refit and no imputation was performed."
            ),
            "evidence_id": contrast_evidence_id,
        },
    ]
    if functional_form_effects:
        lower = ordered.iloc[0]
        rows.append({
            **base,
            "spec_id": "signed_lower_boundary_contrast",
            "spec_label": "Primary exposure curve, lower contrast",
            "contrast_id": f"{sealed.exposure_column}:{float(lower[coordinate]):.17g}_vs_{reference_value:.17g}",
            "contrast_label": f"{float(lower[coordinate]):g} vs {reference_value:g}",
            "point_estimate": float(lower["adjusted_odds_ratio"]),
            "ci_low": float(lower["ci_low"]), "ci_high": float(lower["ci_high"]),
            "axis": "primary", "model_id": "signed_landmark_spline_lower_boundary_contrast",
            "independent_variant": True,
            "notes": "Original lower exposure contrast, for comparison at the same coordinate.",
            "evidence_id": contrast_evidence_id,
        })
    for effect in functional_form_effects:
        contract = effect.contract
        if contract.n != complete_case_n or contract.events != events:
            raise ValueError("functional-form effect population differs from the robustness primary")
        target = contract.form.target_column
        target_label = (functional_form_labels or {}).get(target, "").strip()
        if target_label.casefold() == target.casefold():
            target_label = ""
        for point in effect.points.to_dict(orient="records"):
            value, reference = point["exposure_value"], point["reference_exposure_value"]
            rows.append({
                **base, "spec_id": contract.spec_id,
                "spec_label": f"{target_label or 'Covariate functional form'}: RCS instead of linear adjustment",
                "contrast_id": f"{sealed.exposure_column}:{value:.17g}_vs_{reference:.17g}",
                "contrast_label": f"{value:g} vs {reference:g}",
                "point_estimate": point["adjusted_odds_ratio"],
                "ci_low": point["ci_low"], "ci_high": point["ci_high"],
                "axis": "model", "model_id": contract.step_id,
                "independent_variant": True,
                "notes": (
                    f"Refitted {target_label or 'the covariate'} with its reviewed RCS; primary exposure basis, "
                    "reference, population and covariance policy retained. The full exposure curve was consumed."
                ),
                "evidence_id": effect.contrast_evidence_id,
            })
    matrix = pd.DataFrame(rows, columns=matrix_columns)
    summary_table = _summary_rows(matrix)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = declared_robustness_product_registrations(step)
    expected = set(step.expected_outputs)
    if set(files) != expected:
        raise ValueError("landmark robustness output registrations are incomplete")

    matrix_identity = next(
        key
        for key in expected
        if step.robustness_replay_spec.output_for(key.partition(":")[2])
        == "robustness_matrix"
    )
    summary_identity = next(
        key
        for key in expected
        if step.robustness_replay_spec.output_for(key.partition(":")[2])
        == "robustness_summary"
    )
    primary_identity = next(
        key
        for key in expected
        if step.robustness_replay_spec.output_for(key.partition(":")[2])
        == "primary_effect"
    )
    complete_identity = next(
        key
        for key in expected
        if step.robustness_replay_spec.output_for(key.partition(":")[2])
        == "complete_case_n"
    )
    notes_identity = next(
        key
        for key in expected
        if step.robustness_replay_spec.output_for(key.partition(":")[2])
        == "missingness_strategy_notes"
    )
    matrix.to_csv(out_dir / files[matrix_identity], index=False)
    summary_table.to_csv(out_dir / files[summary_identity], index=False)
    (out_dir / files[primary_identity]).write_text(
        json.dumps(
            {
                "statistic": primary_identity.partition(":")[2],
                "value": primary_or,
                "ci_low": primary_low,
                "ci_high": primary_high,
                "effect_scale": "OR",
                "estimand_label": primary_effect_label,
                "not_a_scalar_summary_of_nonlinearity": True,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    (out_dir / files[complete_identity]).write_text(
        json.dumps(
            {
                "statistic": complete_identity.partition(":")[2],
                "value": complete_case_n,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    notes = (
        "The signed landmark primary and linear sensitivity use the same "
        f"complete-case analysis set (n={complete_case_n}; events={events}). "
        "No imputation was performed. The repeated missing-data row documents "
        "that analysis set and is explicitly non-independent."
    )
    (out_dir / files[notes_identity]).write_text(notes + "\n", encoding="utf-8")
    summary = {
        "status": "ok",
        "analysis_family": "robustness_sensitivity",
        "authority_kind": LANDMARK_SPLINE_ROBUSTNESS_ANALYSIS_KIND,
        "runtime_projection_sha256": runtime_projection_sha256,
        "reportable_model_contrasts": reportable_contrasts,
        "primary_effect": primary_or,
        "primary_estimate": primary_or,
        "primary_or": primary_or,
        "primary_ci_low": primary_low,
        "primary_ci_high": primary_high,
        "primary_effect_scale": "OR",
        "primary_effect_label": primary_effect_label,
        "primary_effect_is_nonlinear_curve_summary": False,
        "complete_case_n": complete_case_n,
        "n_converged_results": int(matrix["converged"].sum()),
        "n_converged_variants": int(
            matrix.loc[
                matrix["converged"] & matrix["independent_variant"] & matrix["axis"].ne("primary"),
                "spec_id",
            ].nunique()
        ),
        "functional_form_effect_sources": [
            {
                "step_id": effect.contract.step_id, "spec_id": effect.contract.spec_id,
                "target_column": effect.contract.form.target_column,
                "curve_evidence_id": effect.curve_evidence_id,
                "contrast_evidence_id": effect.contrast_evidence_id,
                "model_rows_sha256": effect.contract.model_rows_sha256,
                "primary_exposure_nonlinearity_p_value": effect.contract.primary_exposure_nonlinearity_p_value,
            } for effect in functional_form_effects
        ],
        "robustness_rows": rows,
        "robustness_panel": {"rows": rows},
        "limitations": [
            "The scalar display anchor does not summarize the whole nonlinear curve.",
            "The missing-data row documents the primary analysis set and is not an independent refit.",
        ],
        "input_bindings": list(input_bindings or []),
        "output_files": files,
    }
    if variable_display is not None:
        from dataclasses import asdict
        summary["variable_display_binding"] = asdict(variable_display)
    (out_dir / "step_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    return summary


def run_bound_landmark_spline_robustness(
    *,
    step: AnalysisStep,
    authority: LandmarkSplineRuntimeAuthority | Mapping[str, Any],
    runtime_projection_sha256: str,
    run_dir: Path,
    resolved_inputs: Path,
    out_dir: Path,
    functional_form_parents: tuple[AnalysisStep, ...] = (),
) -> dict[str, Any]:
    from .typed_input_binding import load_typed_input
    from .functional_form_effect_products import (
        ConsumedFunctionalFormEffects, consume_functional_form_effects,
    )
    from ...robustness.panel import load_locked_robustness_specs

    sealed = load_current_case_scientific_runtime_authority(authority)
    if not isinstance(sealed, LandmarkSplineRuntimeAuthority):
        raise TypeError("landmark robustness executor received wrong authority kind")
    complete_case_spec_id = _matching_complete_case_spec_id(
        specs=load_locked_robustness_specs(run_dir),
        authority=sealed,
    )
    manifest = json.loads(resolved_inputs.read_text(encoding="utf-8"))
    resolved = manifest.get("inputs") if isinstance(manifest, dict) else None
    if not isinstance(resolved, dict) or not resolved:
        raise ValueError("landmark robustness resolved-input manifest is empty")
    expected = (sealed.downstream_parent_product, sealed.linear_sensitivity_product, *(
        key for parent in functional_form_parents for key in sealed.functional_form_outputs(parent)[1:]
    ))
    if len(set(expected)) != len(expected) or tuple(step.inputs) != expected or set(resolved) != set(expected):
        raise ValueError("landmark robustness manifest differs from the reviewed primary/effect inputs")
    loaded = {}
    receipts = []
    for input_key in expected:
        bound = load_typed_input(
            input_key=input_key,
            run_dir=run_dir,
            resolved_inputs=manifest,
            step_id=step.step_id,
            expected_declared_kind=(
                "table" if input_key.startswith("table:") else None
            ),
            expected_evidence_kind="table",
            minimum_row_count=(
                2 if input_key == sealed.downstream_parent_product else 1
            ),
            require_consumption_contract=True,
        )
        loaded[input_key] = bound
        receipts.append(
            {
                "input_key": input_key,
                "evidence_id": bound.evidence_id,
                "sha256": bound.sha256,
                "loaded": True,
                "row_count": bound.row_count,
            }
        )
    try:
        contrast = loaded[sealed.downstream_parent_product]
        linear = loaded[sealed.linear_sensitivity_product]
    except KeyError as exc:
        raise ValueError(
            "landmark robustness manifest lacks one signed parent product"
        ) from exc
    effects = []
    functional_form_labels = {}
    for parent in functional_form_parents:
        _, curve_key, point_key = sealed.functional_form_outputs(parent)
        curve, points = loaded[curve_key], loaded[point_key]
        contract = consume_functional_form_effects(
            step=parent, authority=sealed, runtime_projection_sha256=runtime_projection_sha256,
            curve=curve.frame, points=points.frame,
            contrasts=contrast.frame, linear_sensitivity=linear.frame,
            primary_input_bindings=loaded,
        )
        effects.append(ConsumedFunctionalFormEffects(
            contract=contract, points=points.frame,
            curve_evidence_id=curve.evidence_id, contrast_evidence_id=points.evidence_id,
        ))
        target = contract.form.target_column
        if target not in functional_form_labels:
            functional_form_labels[target] = load_bound_variable_display(
                run_dir=run_dir, manifest=manifest, step_id=step.step_id, column=target,
            ).label
    return run_landmark_spline_robustness(
        step=step,
        authority=sealed,
        runtime_projection_sha256=runtime_projection_sha256,
        contrasts=contrast.frame,
        linear_sensitivity=linear.frame,
        contrast_evidence_id=contrast.evidence_id,
        linear_evidence_id=linear.evidence_id,
        out_dir=out_dir,
        input_bindings=receipts,
        complete_case_spec_id=complete_case_spec_id,
        functional_form_effects=tuple(effects),
        functional_form_labels=functional_form_labels,
        variable_display=load_bound_variable_display(
            run_dir=run_dir, manifest=manifest, step_id=step.step_id,
            column=sealed.exposure_column,
        ),
    )


__all__ = [
    "LANDMARK_SPLINE_ROBUSTNESS_ANALYSIS_KIND",
    "landmark_spline_robustness_executor_code",
    "landmark_spline_robustness_executor_owns_step",
    "run_bound_landmark_spline_robustness",
    "run_landmark_spline_robustness",
]
