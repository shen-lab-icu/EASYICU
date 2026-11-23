import hashlib
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu.research_agent.authority.current_case_scientific_runtime import (
    build_current_case_scientific_runtime_authority,
)
from easyicu.research_agent.execution.runners import functional_form_effect_products, typed_input_binding
from easyicu.research_agent.execution.runners.landmark_spline_robustness_executor import (
    run_bound_landmark_spline_robustness,
)
from easyicu.research_agent.planning.robustness_contract import RobustnessSpec
from easyicu.research_agent.robustness import panel
from easyicu.research_agent.schema import AnalysisStep, ResearchContext


@pytest.mark.parametrize(("registered_label", "expected_name", "expected_note_target"), [
    ("Age at admission", "Age at admission", "Age at admission"),
    ("age", "Covariate functional form", "the covariate"),
])
def test_functional_form_rows_use_bound_display_names(
    monkeypatch, tmp_path, registered_label, expected_name, expected_note_target,
):
    authority = build_current_case_scientific_runtime_authority({
        "schema_version": "easyicu.landmark_spline_runtime_authority/1",
        "authority_kind": "landmark_spline_association",
        "protocol_content_sha256": "a" * 64,
        "plan_method": "signed_landmark_restricted_cubic_spline",
        "plan_intent": "Fit a synthetic landmark association.",
        "plan_outputs": ["table:contrast", "table:curve", "table:linear_sensitivity", "log:receipt"],
        "exposure_column": "test_exposure",
        "outcome_column": "test_endpoint",
        "outcome_time_column": "test_endpoint_time",
        "observation_duration_column": "test_followup",
        "observation_duration_unit": "hours",
        "landmark_hours": 24,
        "required_adjustment_columns": ["age"],
        "categorical_adjustment_columns": [],
        "alternative_exposure_columns": [],
        "spline_knot_quantiles": [0.1, 0.5, 0.9],
        "spline_reference": "median_in_primary_population",
        "curve_quantile_range": [0.1, 0.9],
        "curve_points": 10,
        "linear_sensitivity_per_unit": 1.0,
        "interpretation": "descriptive_prognostic_association_not_causal",
    })
    parent = AnalysisStep.model_validate({
        "step_id": "form_refit", "planned_analysis_role": "sensitivity",
        "intent": "Refit one adjustment term.", "expected_outputs": ["table:form_check"],
        "method": "restricted_cubic_spline_sensitivity", "sensitivity_spec_ids": ["refit_internal_id"],
        "functional_form_spec": {"target_column": "age", "knot_quantiles": [0.1, 0.5, 0.9]},
    })
    _, curve_key, points_key = authority.functional_form_outputs(parent)
    expected = [authority.downstream_parent_product, authority.linear_sensitivity_product, curve_key, points_key]
    products = {
        "table:robustness_matrix": "robustness_matrix", "table:robustness_summary": "robustness_summary",
        "statistic:primary_effect": "primary_effect", "statistic:complete_case_n": "complete_case_n",
        "log:missingness_strategy_notes": "missingness_strategy_notes",
    }
    step = AnalysisStep.model_validate({
        "step_id": "robustness", "intent": "Project the signed model contrasts.",
        "method": "robustness_sensitivity", "planned_analysis_role": "sensitivity",
        "inputs": expected, "expected_outputs": list(products),
        "robustness_replay_spec": {"products": [
            {"product_id": key.partition(":")[2], "output": output} for key, output in products.items()
        ]},
    })
    context = ResearchContext.model_validate({
        "research_question": "Test a synthetic association",
        "cohort": {"cohort_name": "Synthetic", "database": "synthetic", "n_stays": 100},
        "variables": [
            {"name": "test_exposure", "description": "Test marker", "dtype": "float64"},
            {"name": "age", "description": "age", "dtype": "float64"},
        ],
    })
    manifest = {"step_id": step.step_id, "inputs": dict.fromkeys(expected)}
    for name, payload in (
        ("context", context.model_dump_json()),
        ("plan", json.dumps({"display_labels": {"age": registered_label}})),
    ):
        path = tmp_path / f"{name}.json"
        path.write_text(payload, encoding="utf-8")
        manifest[name] = {"relative_path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    resolved = tmp_path / "resolved.json"
    resolved.write_text(json.dumps(manifest), encoding="utf-8")

    contrasts = pd.DataFrame({
        "exposure_value": [1.0, 3.0], "reference_exposure_value": [2.0, 2.0],
        "adjusted_odds_ratio": [0.8, 1.3], "ci_low": [0.7, 1.1], "ci_high": [0.9, 1.5],
    })
    frames = {
        authority.downstream_parent_product: contrasts,
        authority.linear_sensitivity_product: pd.DataFrame({
            "n": [100], "events": [20], "exposure_increment": [1.0],
            "adjusted_odds_ratio": [1.1], "ci_low": [1.0], "ci_high": [1.2],
        }),
        curve_key: contrasts,
        points_key: contrasts,
    }

    def load_result(*, input_key, **_kwargs):
        return SimpleNamespace(frame=frames[input_key], evidence_id=input_key, sha256="b" * 64,
                               row_count=len(frames[input_key]))

    monkeypatch.setattr(typed_input_binding, "load_typed_input", load_result)
    # This test starts after the scientific effect contract has been verified.
    effect = SimpleNamespace(
        form=parent.functional_form_spec, n=100, events=20, spec_id=parent.sensitivity_spec_ids[0],
        step_id=parent.step_id, model_rows_sha256="c" * 64, primary_exposure_nonlinearity_p_value=0.1,
    )
    monkeypatch.setattr(functional_form_effect_products, "consume_functional_form_effects", lambda **_: effect)
    spec = RobustnessSpec(
        spec_id="complete_case", axis="missing", description="Primary complete cases",
        missing_override={"strategy": "complete_case", "variables": list(authority.model_complete_case_columns)},
    )
    monkeypatch.setattr(panel, "load_locked_robustness_specs", lambda _: [spec])
    summary = run_bound_landmark_spline_robustness(
        step=step, authority=authority, runtime_projection_sha256="d" * 64,
        run_dir=tmp_path, resolved_inputs=resolved, out_dir=tmp_path / "out",
        functional_form_parents=(parent,),
    )
    rows = [row for row in summary["robustness_rows"] if row["axis"] == "model"]
    assert {row["spec_id"] for row in rows} == {effect.spec_id}
    assert {row["contrast_id"] for row in rows} == {"test_exposure:1_vs_2", "test_exposure:3_vs_2"}
    assert {row["evidence_id"] for row in rows} == {points_key}
    assert {row["spec_label"] for row in rows} == {f"{expected_name}: RCS instead of linear adjustment"}
    assert all(row["notes"].startswith(f"Refitted {expected_note_target} with") for row in rows)
