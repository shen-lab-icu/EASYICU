"""Visual QA layout tests for descriptive & association host figure executors with long labels."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from easyicu.research_agent.contracts.figure_plan import (
    BALANCE_ASSOCIATION_COMPOSITE_INPUTS,
    COHORT_BALANCE_ASSOCIATION_COMPOSITE_INPUTS,
)
from easyicu.research_agent.execution.runners.adjusted_association_executor import (
    ADJUSTED_ASSOCIATION_ESTIMATES_COLUMNS,
)
from easyicu.research_agent.execution.runners.adjusted_association_figure_executor import (
    run_adjusted_association_figure,
    run_association_overview_figure,
)
from easyicu.research_agent.execution.runners.composite_descriptive_figure_executor import (
    COMPOSITE_ASSOCIATION_PUBLICATION_FIGURE_INPUTS,
    run_composite_descriptive_figure,
)
from easyicu.research_agent.execution.runners.deterministic_robustness import (
    _MATRIX_COLUMNS,
)
from easyicu.research_agent.execution.runners.exposure_outcome_distribution_executor import (
    EXPOSURE_OUTCOME_DISTRIBUTION_COLUMNS,
    STRUCTURAL_TOTAL_COVARIANCE,
    wilson_interval,
)
from easyicu.research_agent.execution.runners.missingness_measurement_figure_executor import (
    run_measurement_missingness_figure,
)
from easyicu.research_agent.execution.runners.prevalence_mortality_figure_executor import (
    run_prevalence_mortality_figure,
)
from easyicu.research_agent.execution.runners.robustness_figure_executor import (
    run_robustness_figure,
)
from easyicu.research_agent.figures.publication import audit_publication_exports


def _binding(key: str, frame: pd.DataFrame, path: Path) -> dict[str, object]:
    frame.to_csv(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    product = key.partition(":")[2]
    return {
        "declared_kind": "table",
        "evidence_kind": "table",
        "product": product,
        "relative_path": path.name,
        "sha256": digest,
        "evidence_id": f"ev_{product}",
        "produced_by_step": "01_upstream",
        "product_contract": {"columns": list(frame.columns), "row_count": len(frame)},
        "consumption_contract": {
            "input_key": key,
            "mode": "all_rows",
            "artifact_sha256": digest,
            "verified_row_count": len(frame),
        },
        "identity_row": {
            "input_key": key,
            "declared_kind": "table",
            "product": product,
            "evidence_id": f"ev_{product}",
            "sha256": digest,
        },
    }


def _assert_clean_and_overlap_sensitive(svg_path: Path, tmp_path: Path) -> None:
    findings = audit_publication_exports([svg_path])
    assert [f for f in findings if f.severity in {"error", "warning"}] == [], findings
    text = svg_path.read_text(encoding="utf-8")
    overlap_svg = tmp_path / f"{svg_path.stem}_forced_overlap.svg"
    overlap_svg.write_text(
        text.replace(
            "</svg>",
            '<g id="forced_a"><text x="120" y="70" style="font-size: 12px; text-anchor: middle">Forced overlap A</text></g>'
            '<g id="forced_b"><text x="122" y="71" style="font-size: 12px; text-anchor: middle">Forced overlap B</text></g>'
            "</svg>",
            1,
        ),
        encoding="utf-8",
    )
    bad = audit_publication_exports([overlap_svg])
    assert any(
        f.severity == "error" and f.detail.get("reason") == "svg_text_overlap_spacing"
        for f in bad
    )


def _long_flow() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "step_order": [0, 1, 2, 3, 4, 5],
            "predicate_kind": ["universe", "inclusion", "inclusion", "exclusion", "exclusion", "exclusion"],
            "concept_id": [
                "All recorded adult intensive care admissions in study window",
                "First qualifying ICU stay per unique hospitalized individual",
                "Adult admission age >= 18 years with verified admission time",
                "Exclude stays shorter than 24 hours without baseline labs",
                "Exclude transfers from external intensive care facilities",
                "Exclude missing primary exposure classification or vital status",
            ],
            "n_before": [48971, 48971, 36214, 34890, 29412, 28100],
            "n_excluded": [0, 12757, 1324, 5478, 1312, 672],
            "n_remaining": [48971, 36214, 34890, 29412, 28100, 27428],
        }
    )


def _long_distribution() -> tuple[pd.DataFrame, dict[str, str], int, int]:
    specs = [
        ("0", "Stratum 1: baseline age <50 years", 6200, 434),
        ("1", "Stratum 2: adult age 50-64 years", 9010, 1391),
        ("2", "Stratum 3: older adult 65-79 years", 7318, 1464),
        ("3", "Stratum 4: advanced age >=80 years", 4900, 1102),
    ]
    total_n = sum(x[2] for x in specs)
    total_ev = sum(x[3] for x in specs)
    dl = {
        "age_stratum": "Age stratum at ICU admission (years)",
        "in_hospital_mortality": "In-hospital mortality",
    }
    rows = []
    for idx, (code, label, n_r, ev) in enumerate(specs):
        dl[f"age_stratum={code}"] = label
        exp_pct = round(100.0 * n_r / total_n, 6)
        exp_lo, exp_hi = wilson_interval(n_r, total_n, confidence_level=0.95)
        exp_se = round(100.0 * ((n_r / total_n) * (1 - n_r / total_n) / total_n) ** 0.5, 6)
        out_pct = round(100.0 * ev / n_r, 6)
        out_lo, out_hi = wilson_interval(ev, n_r, confidence_level=0.95)
        out_se = round(100.0 * ((ev / n_r) * (1 - ev / n_r) / n_r) ** 0.5, 6)
        rows.append(
            {
                "row_role": "exposure_level",
                "exposure_column": "age_stratum",
                "outcome_column": "in_hospital_mortality",
                "exposure_level": code,
                "exposure_level_index": idx,
                "n_rows": n_r,
                "exposure_denominator": total_n,
                "exposure_pct": exp_pct,
                "exposure_ci_low_pct": exp_lo,
                "exposure_ci_high_pct": exp_hi,
                "exposure_standard_error_pct": exp_se,
                "exposure_interval_covariance": "binomial_independent",
                "exposure_interval_cluster_count": np.nan,
                "exposure_interval_cluster_size_square_sum": np.nan,
                "outcome_events": ev,
                "outcome_denominator": n_r,
                "outcome_observed_n": n_r,
                "outcome_missing_n": 0,
                "outcome_rate_pct": out_pct,
                "ci_low_pct": out_lo,
                "ci_high_pct": out_hi,
                "outcome_standard_error_pct": out_se,
                "outcome_interval_covariance": "binomial_independent",
                "outcome_interval_cluster_count": np.nan,
                "outcome_interval_cluster_size_square_sum": np.nan,
                "missing_exposure_excluded_n": 0,
                "interval_method": "wilson",
                "independent_interval_method": "wilson",
                "repeated_unit_interval_method": "patient_cluster_robust_wald",
                "confidence_level": 0.95,
                "denominator_policy": "all_declared_rows",
                "missing_outcome_policy": "fail_closed",
                "missing_exposure_policy": "exclude",
                "level_match_policy": "exact",
                "exposure_levels_declared": json.dumps([x[0] for x in specs]),
                "outcome_levels_declared": json.dumps([0, 1]),
                "outcome_positive_index": 1,
                "outcome_positive_value": 1,
                "dependence_variance_estimator": np.nan,
                "dependence_cluster_unit": np.nan,
                "dependence_group_source": np.nan,
                "dependence_group_derivation": np.nan,
                "dependence_delimiter": np.nan,
                "patient_weighted_interval_assumptions": np.nan,
                "risk_difference_reference_index": np.nan,
                "risk_difference_comparison_index": np.nan,
                "risk_difference_effect_measure": np.nan,
                "risk_difference_interval_method": np.nan,
                "risk_difference_n": np.nan,
                "risk_difference_pct": np.nan,
                "risk_difference_standard_error_pct": np.nan,
                "risk_difference_ci_low_pct": np.nan,
                "risk_difference_ci_high_pct": np.nan,
                "risk_difference_covariance": np.nan,
                "risk_difference_cluster_count": np.nan,
            }
        )
    tot_out_pct = round(100.0 * total_ev / total_n, 6)
    tot_lo, tot_hi = wilson_interval(total_ev, total_n, confidence_level=0.95)
    tot_se = round(100.0 * ((total_ev / total_n) * (1 - total_ev / total_n) / total_n) ** 0.5, 6)
    overall = dict(rows[0])
    overall.update(
        {
            "row_role": "overall",
            "exposure_level": "overall",
            "exposure_level_index": np.nan,
            "n_rows": total_n,
            "exposure_pct": 100.0,
            "exposure_ci_low_pct": np.nan,
            "exposure_ci_high_pct": np.nan,
            "exposure_standard_error_pct": np.nan,
            "exposure_interval_covariance": STRUCTURAL_TOTAL_COVARIANCE,
            "outcome_events": total_ev,
            "outcome_denominator": total_n,
            "outcome_observed_n": total_n,
            "outcome_missing_n": 0,
            "outcome_rate_pct": tot_out_pct,
            "ci_low_pct": tot_lo,
            "ci_high_pct": tot_hi,
            "outcome_standard_error_pct": tot_se,
        }
    )
    rows.append(overall)
    return pd.DataFrame(rows)[list(EXPOSURE_OUTCOME_DISTRIBUTION_COLUMNS)], dl, total_n, total_ev


def _long_adjusted_estimates(total_n: int, total_ev: int) -> pd.DataFrame:
    rows = []
    for idx, (contrast, est, lo, hi, primary) in enumerate(
        [
            ("Stratum 2: adult age 50-64 years vs Stratum 1: baseline age <50 years", 1.48, 1.31, 1.67, False),
            ("Stratum 3: older adult 65-79 years vs Stratum 1: baseline age <50 years", 2.15, 1.90, 2.43, False),
            ("Stratum 4: advanced age >=80 years vs Stratum 1: baseline age <50 years", 3.12, 2.74, 3.55, True),
        ]
    ):
        row = {col: np.nan for col in ADJUSTED_ASSOCIATION_ESTIMATES_COLUMNS}
        row.update(
            {
                "model_id": "primary_adjusted",
                "fit_status": "fitted",
                "estimate": est,
                "ci_low": lo,
                "ci_high": hi,
                "effect_scale": "odds_ratio",
                "exposure": "age_stratum",
                "outcome": "in_hospital_mortality",
                "covariates": "sex;baseline_severity_score;charlson_comorbidity_index",
                "estimator_kind": "logistic_regression",
                "analysis_set": "complete_case",
                "n": total_n,
                "n_events": total_ev,
                "exposure_level": str(idx + 1),
                "reference_level": "0",
                "contrast": contrast,
                "is_primary_contrast": primary,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _long_robustness_matrix(total_n: int, total_ev: int) -> pd.DataFrame:
    rows = []
    for sid, slbl, est, lo, hi in [
        ("primary_adjusted_complete_case_model", "Primary adjusted complete-case logistic model", 2.15, 1.90, 2.43),
        ("exclude_short_stays_under_24_hours_sensitivity", "Exclude ICU stays shorter than 24 hours", 2.08, 1.82, 2.38),
        ("multiple_imputation_chained_equations_m20", "Multiple imputation by chained equations (m=20)", 2.19, 1.95, 2.46),
        ("restrict_first_hospital_admission_per_patient", "Restrict to first hospital admission per patient", 2.02, 1.78, 2.29),
        ("alternative_organ_dysfunction_adjustment_set", "Alternative baseline organ-dysfunction adjustment", 2.24, 1.97, 2.55),
    ]:
        row = {col: np.nan for col in _MATRIX_COLUMNS}
        row.update(
            {
                "spec_id": sid,
                "axis": "primary" if "primary" in sid else "cohort",
                "effect_scale": "odds_ratio",
                "point_estimate": est,
                "ci_low": lo,
                "ci_high": hi,
                "converged": True,
                "independent_variant": True,
                "n": total_n,
                "n_events": total_ev,
                "estimand_id": "mortality_or",
                "contrast_id": "age_ge80_vs_lt50",
                "contrast_label": "Age >=80 vs <50 years",
                "effect_unit": "odds_ratio",
                "spec_label": slbl,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def test_adjusted_association_forest_and_overview_pass_visual_qa(tmp_path: Path) -> None:
    dist, dl, total_n, total_ev = _long_distribution()
    adj = _long_adjusted_estimates(total_n, total_ev)

    # 1. Single-panel adjusted association forest
    d1 = tmp_path / "forest"
    d1.mkdir()
    b1 = {"table:adjusted_association_estimates": _binding("table:adjusted_association_estimates", adj, d1 / "adjusted_association_estimates.csv")}
    run_adjusted_association_figure(
        out_dir=d1 / "out",
        run_dir=d1,
        resolved_inputs={"step_id": "s1", "inputs": b1},
        step_id="s1",
        figure_product="adjusted_forest",
    )
    _assert_clean_and_overlap_sensitive(d1 / "out" / "adjusted_forest.svg", d1)

    # 2. Two-panel association overview (bars + forest)
    d2 = tmp_path / "overview"
    d2.mkdir()
    b2 = {
        "table:exposure_outcome_distribution": _binding("table:exposure_outcome_distribution", dist, d2 / "exposure_outcome_distribution.csv"),
        "table:adjusted_association_estimates": _binding("table:adjusted_association_estimates", adj, d2 / "adjusted_association_estimates.csv"),
    }
    run_association_overview_figure(
        out_dir=d2 / "out",
        run_dir=d2,
        resolved_inputs={"step_id": "s2", "inputs": b2},
        step_id="s2",
        figure_product="association_overview",
        display_labels=dl,
    )
    _assert_clean_and_overlap_sensitive(d2 / "out" / "association_overview.svg", d2)


def test_robustness_sensitivity_forest_passes_visual_qa(tmp_path: Path) -> None:
    _, _, total_n, total_ev = _long_distribution()
    rob = _long_robustness_matrix(total_n, total_ev)
    b = {"table:robustness_matrix": _binding("table:robustness_matrix", rob, tmp_path / "robustness_matrix.csv")}
    run_robustness_figure(
        out_dir=tmp_path / "out",
        run_dir=tmp_path,
        resolved_inputs={"step_id": "s1", "inputs": b},
        step_id="s1",
        figure_product="robustness_forest",
        chart_type="sensitivity_forest",
    )
    _assert_clean_and_overlap_sensitive(tmp_path / "out" / "robustness_forest.svg", tmp_path)


def test_table_one_balance_and_association_composites_pass_visual_qa(tmp_path: Path) -> None:
    flow = _long_flow()
    dist, dl, total_n, total_ev = _long_distribution()
    adj = _long_adjusted_estimates(total_n, total_ev)
    rob = _long_robustness_matrix(total_n, total_ev)
    t1 = pd.DataFrame(
        {
            "variable": [
                "Baseline admission age in completed years",
                "Peak arterial blood lactate first 24 hours (mmol/L)",
                "Baseline sequential organ failure severity score",
                "Charlson weighted chronic comorbidity burden index",
                "Lowest systolic arterial blood pressure first 24h",
                "Initial serum creatinine concentration at admission",
            ] * 2,
            "group": ["0"] * 6 + ["1"] * 6,
            "absolute_standardized_mean_difference": [0.42, 0.31, 0.28, 0.19, 0.14, 0.07] * 2,
            "standardized_difference_status": ["computed"] * 12,
        }
    )
    rs = pd.DataFrame(
        {
            "axis": ["primary", "missingness_imputation", "cohort_eligibility_restriction"],
            "total_specs": [1, 2, 3],
            "converged_specs": [1, 2, 3],
            "non_independent_specs": [0, 0, 0],
            "range_low": [1.9, 1.82, 1.78],
            "range_high": [2.43, 2.46, 2.55],
        }
    )
    miss = pd.DataFrame(
        {
            "variable": ["baseline_lactate_peak_24h", "baseline_creatinine_peak_24h", "mean_arterial_pressure_min_24h"],
            "label": [
                "Peak arterial lactate in first 24h (mmol/L)",
                "Peak serum creatinine in first 24h (mg/dL)",
                "Minimum mean arterial pressure 24h (mmHg)",
            ],
            "n_total": [total_n] * 3,
            "missing_n": [4100, 1200, 210],
            "missing_pct": [100.0 * x / total_n for x in [4100, 1200, 210]],
        }
    )

    # 1. Cohort + Table-1 Balance + Adjusted Forest + Robustness Status
    d1 = tmp_path / "cohort_bal"
    d1.mkdir()
    b1 = {
        "table:cohort_flow": _binding("table:cohort_flow", flow, d1 / "cohort_flow.csv"),
        "table:table_one": _binding("table:table_one", t1, d1 / "table_one.csv"),
        "table:adjusted_association_estimates": _binding("table:adjusted_association_estimates", adj, d1 / "adjusted_association_estimates.csv"),
        "table:robustness_matrix": _binding("table:robustness_matrix", rob, d1 / "robustness_matrix.csv"),
    }
    run_composite_descriptive_figure(
        out_dir=d1 / "out",
        run_dir=d1,
        resolved_inputs={"step_id": "s1", "inputs": b1},
        step_id="s1",
        figure_product="cohort_balance_suite",
        input_keys=COHORT_BALANCE_ASSOCIATION_COMPOSITE_INPUTS,
        display_labels=dl,
    )
    _assert_clean_and_overlap_sensitive(d1 / "out" / "cohort_balance_suite.svg", d1)

    # 2. Balance + Adjusted Forest + Robustness Status + Coverage
    d2 = tmp_path / "bal_assoc"
    d2.mkdir()
    bal = t1.iloc[:6][["variable", "absolute_standardized_mean_difference", "standardized_difference_status"]].copy()
    b2 = {
        "table:balance_positivity_context": _binding("table:balance_positivity_context", bal, d2 / "balance_positivity_context.csv"),
        "table:adjusted_association_estimates": _binding("table:adjusted_association_estimates", adj, d2 / "adjusted_association_estimates.csv"),
        "table:robustness_matrix": _binding("table:robustness_matrix", rob, d2 / "robustness_matrix.csv"),
        "table:robustness_summary": _binding("table:robustness_summary", rs, d2 / "robustness_summary.csv"),
    }
    run_composite_descriptive_figure(
        out_dir=d2 / "out",
        run_dir=d2,
        resolved_inputs={"step_id": "s2", "inputs": b2},
        step_id="s2",
        figure_product="balance_suite",
        input_keys=BALANCE_ASSOCIATION_COMPOSITE_INPUTS,
        display_labels=dl,
    )
    _assert_clean_and_overlap_sensitive(d2 / "out" / "balance_suite.svg", d2)

    # 3. Four-table association publication composite (main + supplementary audit)
    d3 = tmp_path / "assoc_pub"
    d3.mkdir()
    b3 = {
        "table:exposure_outcome_distribution": _binding("table:exposure_outcome_distribution", dist, d3 / "exposure_outcome_distribution.csv"),
        "table:adjusted_association_estimates": _binding("table:adjusted_association_estimates", adj, d3 / "adjusted_association_estimates.csv"),
        "table:robustness_matrix": _binding("table:robustness_matrix", rob, d3 / "robustness_matrix.csv"),
        "table:measurement_missingness": _binding("table:measurement_missingness", miss, d3 / "measurement_missingness.csv"),
    }
    run_composite_descriptive_figure(
        out_dir=d3 / "out",
        run_dir=d3,
        resolved_inputs={"step_id": "s3", "inputs": b3},
        step_id="s3",
        figure_product="association_suite",
        input_keys=COMPOSITE_ASSOCIATION_PUBLICATION_FIGURE_INPUTS,
        display_labels=dl,
    )
    _assert_clean_and_overlap_sensitive(d3 / "out" / "association_suite.svg", d3)
    _assert_clean_and_overlap_sensitive(d3 / "out" / "association_suite_audit.svg", d3)


def test_prevalence_mortality_and_measurement_missingness_pass_visual_qa(tmp_path: Path) -> None:
    # 1. Prevalence & mortality figure with long labels and 80% prevalence
    d1 = tmp_path / "pm"
    d1.mkdir()
    cs = pd.DataFrame(
        {
            "summary": ["Total cohort", "Exposed"],
            "exposure_level": [np.nan, 1.0],
            "numerator": [27428, 21942],
            "denominator": [27428, 27428],
            "percentage": [100.0, 100.0 * 21942 / 27428],
            "ci_low": [np.nan, 79.5],
            "ci_high": [np.nan, 80.5],
        }
    )
    oi = pd.DataFrame(
        {
            "exposure_level": ["0.0", "1.0", "overall"],
            "exposure_count": [5486, 21942, 27428],
            "outcome_observed_n": [5486, 21942, 27428],
            "deaths": [549, 4388, 4937],
            "mortality_pct": [100.0 * 549 / 5486, 100.0 * 4388 / 21942, 100.0 * 4937 / 27428],
            "ci_low_pct": [9.2, 19.4, 17.5],
            "ci_high_pct": [10.8, 20.6, 18.5],
        }
    )
    b1 = {
        "table:cohort_summary": _binding("table:cohort_summary", cs, d1 / "cohort_summary.csv"),
        "table:outcome_incidence": _binding("table:outcome_incidence", oi, d1 / "outcome_incidence.csv"),
    }
    run_prevalence_mortality_figure(
        out_dir=d1 / "out",
        run_dir=d1,
        resolved_inputs={"step_id": "s1", "inputs": b1},
        step_id="s1",
        category_labels=(
            "Unexposed reference clinical stratum (age <65 years)",
            "Exposed high-risk clinical stratum (age >=65 years)",
        ),
    )
    _assert_clean_and_overlap_sensitive(d1 / "out" / "prevalence_mortality.svg", d1)

    # 2. Single-panel measurement missingness figure with long variable labels & conditional event time
    d2 = tmp_path / "mm"
    d2.mkdir()
    audit = pd.DataFrame(
        {
            "variable": [
                "baseline_lactate_peak_24h",
                "baseline_creatinine_peak_24h",
                "time_to_vasopressor_initiation_h",
            ],
            "label": [
                "Peak arterial lactate in first 24h (mmol/L)",
                "Peak serum creatinine in first 24h (mg/dL)",
                "Time to vasopressor initiation (hours)",
            ],
            "n_total": [27428] * 3,
            "eligible_n": [27428, 27428, 20000],
            "not_applicable_n": [0, 0, 7428],
            "measured_one_n": [23328, 26228, 15000],
            "value_missing_n": [4100, 1200, 5000],
            "value_missing_pct": [100.0 * x / 27428 for x in [4100, 1200, 5000]],
            "indicator_semantics": ["measurement_availability", "measurement_availability", "conditional_event_time"],
        }
    )
    b2 = {"table:missingness_measurement_audit": _binding("table:missingness_measurement_audit", audit, d2 / "missingness_measurement_audit.csv")}
    run_measurement_missingness_figure(
        out_dir=d2 / "out",
        run_dir=d2,
        resolved_inputs={"step_id": "s2", "inputs": b2},
        step_id="s2",
        figure_product="measurement_missingness",
        display_labels=dict(zip(audit["variable"], audit["label"])),
    )
    _assert_clean_and_overlap_sensitive(d2 / "out" / "measurement_missingness.svg", d2)
