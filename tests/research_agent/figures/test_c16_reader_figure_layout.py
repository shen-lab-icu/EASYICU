"""Agg text geometry at the shared publication boundary of real renderers."""

import json
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.execution.runners import (
    adjusted_association_figure_executor as adjusted,
    association_publication_figure_renderer as association_composite,
    cohort_flow_figure_executor as flow,
    composite_descriptive_figure_executor as descriptive,
    cross_sectional_phenotyping_figure_executor as cross_sectional,
    descriptive_result_figure_executor as empirical,
    exposure_outcome_distribution_executor as grouped_distribution_source,
    exposure_outcome_distribution_render as grouped_distribution,
    landmark_association_figure_executor as landmark,
    landmark_continuous_survival_figure as landmark_survival,
    missingness_measurement_figure_executor as missingness,
    prediction_figure_executor as prediction_runner,
    prevalence_mortality_figure_executor as prevalence,
    prevalence_outcome_figure_executor as risk,
    robustness_figure_executor as robustness,
    target_trial_figure as target_trial,
    trajectory_selection_figure_executor as trajectory,
)
from easyicu.research_agent.execution.runners.adjusted_association_executor import ADJUSTED_ASSOCIATION_ESTIMATES_COLUMNS
from easyicu.research_agent.execution.runners.deterministic_robustness import _MATRIX_COLUMNS
from easyicu.research_agent.execution.runners.typed_input_binding import load_typed_input
from easyicu.research_agent.figures import (
    absolute_risk, association, association_prior_outputs, causal,
    continuous_measurement_audit as measurement,
    distribution_availability as availability, missingness_publication, missingness_source, ordered_distribution,
    phenotype, prediction, publication,
    robustness as coverage, sensitivity_prior_outputs, skill, survival,
)
from easyicu.research_agent.robustness.panel import RobustnessPanel, RobustnessPanelRow
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, CohortDescriptor, ResearchContext
from tests.support import host_runner_figure_cases as cases
from tests.support.host_runner_parity import table_binding


LONG_LABEL = "HemodynamicResponseClassification over the observed follow-up interval"
SHORT_LABEL = "Study time"


def _table(**columns):
    return pd.DataFrame(columns)


FAMILY_INPUTS = {
    "forest": (survival.render_survival_figure, {
        "cox_summary": _table(term=["marker", "covariate"], hr=[1.5, 1.1],
                              lower=[1.2, 1.0], upper=[1.8, 1.2]),
    }),
    "kaplan_meier": (survival.render_survival_figure, {
        "cox_summary": _table(term=["marker", "covariate"], hr=[1.5, 1.1],
                              lower=[1.2, 1.0], upper=[1.8, 1.2]),
        "km_curve": _table(group=["Reference"] * 3 + ["Comparison"] * 3,
                           time=[0, 10, 20] * 2, survival=[1.0, 0.9, 0.8, 1.0, 0.85, 0.7],
                           at_risk=[100, 90, 80, 100, 80, 70]),
    }),
    "roc_calibration": (prediction.render_prediction_figure, {
        "roc_curve": _table(fpr=[0.0, 0.2, 0.5, 1.0], tpr=[0.0, 0.6, 0.8, 1.0]),
        "calibration_curve": _table(predicted=[0.1, 0.3, 0.6], observed=[0.15, 0.25, 0.55]),
        "model_performance": _table(metric=["auroc", "brier_score"], value=[0.8, 0.1]),
    }),
    "association": (association.render_continuous_association_figure, {
        "continuous_association_curve": _table(
            exposure_value=list(range(7)), reference_exposure_value=[3] * 7,
            adjusted_risk_ratio=[0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3],
            ci_low=[0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
            ci_high=[0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4],
        ),
    }),
    "cluster_profiles": (phenotype.render_phenotype_figure, {
        "cluster_characteristics": _table(cluster=[0, 1, 2], marker=[2, 4, 3],
                                          covariate=[4, 3, 9], n=[40, 50, 30]),
    }),
    "causal_balance": (causal.render_causal_figure, {
        "covariate_balance": _table(covariate=["marker", "covariate"], smd_unweighted=[0.2, 0.3],
                                    smd_weighted=[0.05, 0.06]),
        "causal_effect": _table(estimate=[1.2], lower=[1.04], upper=[1.4], scale=["OR"]),
    }),
}


def _trajectory_frames():
    return dict(zip(trajectory.TRAJECTORY_SELECTION_FIGURE_INPUTS, (
        cases.trajectory_selected(), cases.trajectory_availability(),
        cases.trajectory_profiles(), cases.trajectory_cluster_sizes(),
        cases.trajectory_cluster_stability(),
    )))


def _adjusted_frames():
    row = dict(fit_status="fitted", estimate=1.5, ci_low=1.2, ci_high=1.9, effect_scale="odds_ratio",
               exposure="marker", requirement_id="primary", outcome="response", covariates="covariate",
               estimator_kind="logistic", analysis_set="complete_case", n=100, n_events=30,
               standard_error=0.12, notes="Synthetic fit")
    return {"table:adjusted_association_estimates": pd.DataFrame(
        [row], columns=ADJUSTED_ASSOCIATION_ESTIMATES_COLUMNS,
    )}


def _robustness_frames():
    row = dict(spec_id="primary", effect_scale="OR", point_estimate=1.5, ci_low=1.2, ci_high=1.9,
               modeled_analytic_n=100, axis="primary", converged=True, estimability_status="estimated",
               membership_n=100, membership_executable=True, notes="Synthetic fit",
               independent_variant=True, estimand_id="association", contrast_id="marker_change", effect_unit="unitless")
    return {"table:robustness_matrix": pd.DataFrame(
        [row, {**row, "spec_id": "omission", "axis": "covariate", "point_estimate": 1.6}],
        columns=tuple(dict.fromkeys((*_MATRIX_COLUMNS, "independent_variant", "estimand_id",
                                     "contrast_id", "effect_unit"))),
    )}


def _measurement_frames(process=False):
    row = dict(concept="measurement", variable="measurement", label="Measurement",
               value_column="measurement", n_total=100, measured_one_n=80, measured_one_pct=80.0,
               value_missing_n=20, value_missing_pct=20.0, eligible_n=100, not_applicable_n=0,
               indicator_semantics="measurement_availability", missingness_kind="ordinary")
    frames = {"table:missingness_measurement_audit": pd.DataFrame([row])}
    if process:
        frames["table:measurement_process_audit"] = pd.DataFrame([
            {**row, "measurement_total_n": 160, "measurement_count_max": 2, "repeat_measured_n": 80},
        ])
    return frames


def _phenotyping_frames():
    rng = np.random.default_rng(42)
    names = ("marker_a", "marker_b", "marker_c")
    clusters = np.repeat(np.arange(3), 20)
    data = rng.normal(size=(len(clusters), len(names))) + clusters[:, None]
    data = (data - data.mean(axis=0)) / data.std(axis=0)
    assignments = pd.DataFrame({"unit_id": np.arange(len(clusters)), "cluster": clusters})
    for index, name in enumerate(names):
        assignments[f"feature__{name}"] = data[:, index]
    profiles = pd.DataFrame([
        {"cluster": cluster, "variable": name, "standardised_centroid": data[clusters == cluster, index].mean(), "n": 20}
        for cluster in range(3) for index, name in enumerate(names)
    ])
    stability = _table(replicate=[1, 2, 3], adjusted_rand_index=[0.2, 0.4, 0.6],
                       mean_adjusted_rand_index=[0.4] * 3, algorithm_agreement_ari=[0.5] * 3)
    return {"table:phenotype_profiles": profiles, "table:phenotype_assignments": assignments,
            "table:cluster_stability": stability}


def _prediction_frames():
    mod = prediction_runner
    rows = {
        mod.PREDICTION_SCORES_PRODUCT: {
            "unit_id": list(range(4)), "subject_id": list(range(4)),
            "split": ["validation"] * 4, "outcome": [0, 1, 0, 1],
            "probability": [0.1, 0.9, 0.2, 0.8],
        },
        mod.PREDICTION_PERFORMANCE_PRODUCT: {
            "patient_overlap_n": [0], "repeated_split_n": [20],
            "repeated_split_auroc_mean": [0.8], "repeated_split_auroc_sd": [0.05],
            "repeated_split_average_precision_mean": [0.7], "repeated_split_average_precision_sd": [0.04],
            "repeated_split_brier_mean": [0.1], "repeated_split_brier_sd": [0.02],
            "development_n": [120], "validation_n": [40],
            "auroc": [0.8], "average_precision": [0.7], "brier_score": [0.1],
            "authority_scope": ["internal_validation"],
        },
        mod.PREDICTION_INTERNAL_VALIDATION_PRODUCT: {
            "patient_overlap_n": [0], "evaluation_n": [40], "event_n": [20],
            "evaluation_subject_n": [40], "repeated_subject_n": [0], "auroc": [0.8], "brier_score": [0.1],
        },
        mod.PREDICTION_CALIBRATION_PRODUCT: {
            "row_role": ["calibration_bin"] * 2 + ["summary"], "n": [20, 20, 40],
            "mean_predicted_probability": [0.1, 0.6, 0.35], "observed_event_rate": [0.1, 0.6, 0.35],
            "brier_score": [0.1] * 3, "calibration_status": ["estimated"] * 3,
            "calibration_intercept": [0.0] * 3, "calibration_slope": [1.0] * 3,
        },
        mod.PREDICTION_CLINICAL_UTILITY_PRODUCT: {
            "threshold": [0.1, 0.3, 0.6], "n": [40, 40, 40],
            "net_benefit_model": [0.4, 0.3, 0.2],
            "net_benefit_all": [0.3, 0.2, -0.1], "net_benefit_none": [0.0] * 3,
        },
    }
    return {name: pd.DataFrame(values) for name, values in rows.items()}


def _grouped_frames():
    design = grouped_distribution_source.ExposureOutcomeDistributionSpec(
        exposure="marker", exposure_levels=["alpha", "beta"], outcome="response",
        outcome_levels=[0, 1], outcome_positive_value=1, level_match_policy="exact_typed",
        denominator_policy="all_declared_rows", missing_outcome_policy="fail_closed", confidence_level=0.95,
    )
    source = _table(marker=["alpha"] * 60 + ["beta"] * 40, response=[0] * 40 + [1] * 20 + [0] * 20 + [1] * 20)
    rows = grouped_distribution_source._distribution_rows(source, spec=design)
    return {grouped_distribution.EXPOSURE_OUTCOME_DISTRIBUTION_FIGURE_INPUT: pd.DataFrame(
        rows, columns=grouped_distribution_source.EXPOSURE_OUTCOME_DISTRIBUTION_COLUMNS,
    )}


RUNNER_INPUTS = {
    "typed_exposure_outcome_distribution": (
        grouped_distribution.run_exposure_outcome_distribution_figure, _grouped_frames(),
        {"display_labels": {"marker=alpha": LONG_LABEL, "marker=beta": SHORT_LABEL}},
    ),
    "adjusted_association_overview": (
        adjusted.run_association_overview_figure, {**_grouped_frames(), **_adjusted_frames()},
        {"display_labels": {"marker=alpha": LONG_LABEL, "marker=beta": SHORT_LABEL}},
    ),
    "adjusted_forest": (adjusted.run_adjusted_association_figure, _adjusted_frames(), {}),
    "measurement_audit": (missingness.run_measurement_missingness_figure, _measurement_frames(), {}),
    "missingness_and_measurement": (missingness.run_missingness_measurement_figure, _measurement_frames(True), {}),
    "specification_grid": (robustness.run_robustness_figure, _robustness_frames(), {}),
    "sensitivity_forest": (robustness.run_robustness_figure, _robustness_frames(),
                           {"chart_type": "sensitivity_forest"}),
    "phenotyping_pca_and_stability": (
        cross_sectional.run_cross_sectional_phenotyping_figure, _phenotyping_frames(), {},
    ),
    "empirical_distribution": (empirical.run_descriptive_result_figure, {
        "table:distribution_summary": _table(
            variable=["marker", "marker"], value=[1.0, 2.0], count=[20, 40],
            denominator=[60, 60], cohort_n=[60, 60], proportion=[1 / 3, 2 / 3],
            cumulative_proportion=[1 / 3, 1.0],
        ),
    }, {"input_key": "table:distribution_summary"}),
    "prediction_with_supplements": (prediction_runner.run_prediction_figure, _prediction_frames(),
                                    {"validation_on_composite": False}),
    "cohort_flow": (flow.run_cohort_flow_figure, {"table:cohort_flow": cases.cohort_flow_frames()}, {}),
    "cohort_distribution": (descriptive.run_composite_descriptive_figure, {
        "table:cohort_flow": cases.cohort_flow_frames(), **_grouped_frames(),
    }, {"input_keys": descriptive.COMPOSITE_DESCRIPTIVE_COHORT_DISTRIBUTION_FIGURE_INPUTS,
        "display_labels": {"marker=alpha": LONG_LABEL, "marker=beta": SHORT_LABEL}}),
    "distribution_availability": (
        descriptive.run_composite_descriptive_figure, cases.composite_frames(), {},
    ),
    "binary_prevalence": (risk.run_prevalence_outcome_figure,
        {"table:absolute_risk_context": cases.prevalence_outcome_frames()},
        {"figure_product": "prevalence_mortality"}),
    "prevalence_mortality": (prevalence.run_prevalence_mortality_figure, {
        "table:cohort_summary": cases.prevalence_cohort_frames(),
        "table:outcome_incidence": cases.prevalence_incidence_frames(),
    }, None),
    "landmark_composite": (
        landmark.run_landmark_association_figure, cases.landmark_frames(),
        {"input_keys": tuple(cases.landmark_frames())},
    ),
    "trajectory_selection_and_profiles": (trajectory.run_trajectory_selection_figure,
                                          _trajectory_frames(), None),
}


def _availability_kwargs(out_dir, monkeypatch, module):
    base = dict(
        distribution_path=Path("distribution.csv"), measurement_path=Path("measurement.csv"),
        exposure_column="marker", exposure_label=LONG_LABEL, unit="",
        metric_values={"min": 0.0, "q25": 1.0, "median": 2.0, "q75": 3.0, "max": 4.0},
        distribution_row=_table(variable=["marker"], n=[80]),
        observed_n=80, denominator_n=100, status_schema=("Recorded measure", "Missing measure"),
    )
    snapshot = {"step_summary.json": b"{}", "distribution.csv": b"", "measurement.csv": b""}
    if module is availability:
        prepared = module.DistributionAvailabilityInputs(
            **base, metric_columns={}, status_rows=_table(variable=["marker"] * 2, n=[80, 20]),
        )
        monkeypatch.setattr(module, "prepare_distribution_availability_inputs", lambda **_: prepared)
    else:
        prepared = module.ContinuousMeasurementAuditInputs(
            **base, missingness_path=Path("missingness.csv"),
            missingness_rows=_table(count=[20]), measurement_rows=_table(count=[80, 20]),
        )
        monkeypatch.setattr(module, "_resolve_upstream_manifest_step", lambda *_: {
            "expected_outputs": ["table:distribution", "table:missingness", "table:measurement_process"],
        })
        monkeypatch.setattr(module, "prepare_continuous_measurement_audit_inputs", lambda **_: prepared)
    return {"run_dir": out_dir.parent, "out_dir": out_dir, "current_step_id": "parent_figure",
            "preverified_parent_artifacts": snapshot}


def _absolute_risk_kwargs(out_dir, monkeypatch):
    prepared = absolute_risk.AbsoluteRiskInputs(
        risk_rows=_table(__source_row_index=[0, 1], outcome_risk=[0.25, 0.4],
                        ci_low=[0.18, 0.31], ci_high=[0.32, 0.49], n=[40, 60]),
        prevalence_rows=_table(__source_row_index=[0, 1], variable=["marker"] * 2,
                              group_label=["Measured", "Not measured"], n=[80, 20]),
        risk_group_type="exposure_level", risk_group_values=("first", "second"),
        risk_group_labels=("First group", "Second group"), status_schema=("Measured", "Not measured"),
        locked_denominator=100, valid_observed_n=80, outcome_label="Observed event",
    )
    monkeypatch.setattr(absolute_risk, "prepare_absolute_risk_inputs", lambda *_: prepared)
    return {"run_dir": out_dir.parent, "out_dir": out_dir, "current_step_id": "parent_figure",
            "preverified_parent_artifacts": {"step_summary.json": b"{}", "outcome_incidence.csv": b"",
                                             "exposure_prevalence.csv": b""}}


def _coverage_kwargs(out_dir, monkeypatch):
    out_dir.mkdir()
    return {
        "out_path": out_dir / "coverage",
        "panels": [("coverage", "Sensitivity coverage", "robustness", "specification_grid", "table:coverage")],
        "frames": {"table:coverage": _table(
            axis=["Primary analysis", "Covariate omission"], total_specs=[10, 20], converged_specs=[10, 20],
        )},
        "evidence": {"table:coverage": "invented_coverage"}, "color": "#225588",
    }


def _target_trial_kwargs(out_dir, monkeypatch):
    out_dir.mkdir()
    panels = ("a", "b", "c", "d")
    products = ("protocol", "eligibility", "risk_curve", "effect", "balance", "weight")
    sealed = SimpleNamespace(
        initiate_label="Early strategy", defer_label="Deferred strategy",
        time_zero_hours=3, grace_period_hours=6, endpoint_horizon_days=7, horizon_hours=168,
        **{f"{name}_product": f"table:{name}" for name in products},
        figure_panel_templates=lambda: [SimpleNamespace(panel_id=panel, source_products=(f"table:{name}",))
                                        for panel, name in zip(panels, products)],
    )
    return {
        "out_dir": out_dir, "sealed": sealed, "protocol": _table(item=["eligibility"]),
        "eligibility": _table(stage_order=[0, 1], count=[140, 100]),
        "risk_curves": _table(arm=["initiate"] * 3 + ["defer"] * 3,
                             hours_from_time_zero=[0, 24, 72] * 2,
                             cumulative_risk=[0, 0.12, 0.2, 0, 0.17, 0.25]),
        "effects": _table(estimand=["risk_difference"] * 3, weighting=[key for key, _ in target_trial._WEIGHTINGS],
                          estimate=[-0.05, -0.04, -0.06], ci_low=[-0.08, -0.07, None], ci_high=[-0.02, -0.01, None]),
        "balance": _table(arm=["initiate", "defer"] * 2, label=[LONG_LABEL] * 2 + [SHORT_LABEL] * 2,
                          smd_unweighted=[0.3, 0.2, 0.15, 0.1], smd_weighted=[0.08, 0.07, 0.05, 0.04]),
        "weights": _table(arm=["initiate", "defer"], maximum=[2.1, 2.3], truncated=[False, False]),
    }


def _continuous_survival_kwargs(out_dir, monkeypatch):
    out_dir.mkdir()
    products = ("km", "cox", "spline", "time_varying_cox", "risk_set", "ph")
    sealed = SimpleNamespace(
        adjustment_columns=("covariate",), endpoint_horizon_days=7, landmark_hours=24,
        exposure_label=LONG_LABEL, exposure_unit=None, exposure_column="marker", analysis_unit_label="stays",
        **{f"{name}_product": f"table:{name}" for name in products},
        figure_panel_templates=lambda: [SimpleNamespace(panel_id=panel, source_products=(f"table:{name}",))
                                        for panel, name in zip("abcd", products)],
    )
    return {
        "out_dir": out_dir, "sealed": sealed,
        "km_table": _table(
            exposure_group=[group for group in (1, 2, 3) for _ in range(3)],
            exposure_group_label=["Lower tertile"] * 3 + ["Middle tertile"] * 3 + ["Upper tertile"] * 3,
            time_from_landmark_days=[0.0, 2.0, 6.0] * 3, survival_probability=[1.0, 0.9, 0.8] * 3,
            at_risk=[100, 90, 80] * 3, descriptive_grouping=["value_tertiles"] * 9,
        ),
        "spline_table": _table(
            exposure_value=[1.0, 2.0, 3.0], spline_status=["estimated"] * 3,
            functional_form_disposition=["linearity_not_rejected"] * 3,
            linear_ci_low=[0.6, 0.87, 1.12], linear_ci_high=[0.94, 1.15, 1.34],
            linear_hazard_ratio=[0.8, 1.0, 1.23],
            spline_ci_low=[0.65, 0.91, 1.17], spline_ci_high=[0.96, 1.09, 1.41],
            spline_hazard_ratio=[0.81, 1.0, 1.27],
        ),
        "time_varying_table": _table(),
        "risk_flow": _table(stage_order=[0, 1, 2], count=[400, 360, 300],
                            stage=["source_rows", "valid_fixed_horizon_endpoint", "landmark_analysis_population"]),
        "ph_table": _table(covariate=["global", "marker", "covariate"], p_value=[0.5, 0.4, 0.6],
                           declared_alpha=[0.05] * 3, ph_status=["not_rejected"] * 3),
    }


def _missingness_source_kwargs(out_dir, monkeypatch):
    fields = dict(concept=["marker", "covariate"], variable=["marker", "covariate"],
                  value_column=["marker", "covariate"], n_total=[100, 100])
    missing = _table(**fields, n_nonmissing=[80, 90], missing_n=[20, 10], missing_pct=[20.0, 10.0])
    sources = _table(**fields, measured_one_n=[80, 90], value_missing_n=[20, 10],
                     indicator_semantics=["measurement_availability"] * 2, missingness_kind=["measurement_missing"] * 2)
    snapshot = {
        "step_summary.json": json.dumps({"output_files": missingness_source._PRODUCT_FILES}).encode(),
        "missingness_audit.csv": missing.to_csv(index=False).encode(),
        "measurement_source_audit.csv": sources.to_csv(index=False).encode(),
    }
    return {"run_dir": out_dir.parent, "out_dir": out_dir, "current_step_id": "parent_figure",
            "preverified_parent_artifacts": snapshot}


def _ordered_kwargs(out_dir, monkeypatch):
    rows = [
        {"row_type": "ordered_level", "source_status": "valid observed", "level": level,
         "level_label": label, "n": count, "percentage_of_locked_cohort": 100 * count / 120,
         "percentage_of_valid_observed": count}
        for level, (label, count) in enumerate([(SHORT_LABEL, 60), (LONG_LABEL, 30), ("Other", 10)])
    ]
    rows.extend(
        {"row_type": "availability_status", "source_status": status, "n": count,
         "percentage_of_locked_cohort": 100 * count / 120}
        for status, count in (
            ("valid observed", 100), ("no source", 20), ("source present but summary missing", 0),
            ("contradictory or invalid", 0),
        )
    )
    summary = {"method": "ordinal_exposure_derivation_and_quality_control",
               "figure_data_family": "ordered_category_distribution", "primary_exposure": "ordinal_marker",
               "n_analysis_cohort": 120, "valid_observed_n": 100}
    return {
        "run_dir": out_dir.parent, "out_dir": out_dir, "current_step_id": "parent_figure",
        "preverified_parent_artifacts": {"step_summary.json": json.dumps(summary).encode(),
                                         "marker_distribution.csv": pd.DataFrame(rows).to_csv(index=False).encode()},
    }


def _prior_output_kwargs(out_dir, monkeypatch, stem, frame):
    run_dir = out_dir.parent
    parent = run_dir / "steps" / "parent" / "outputs"
    parent.mkdir(parents=True)
    frame.to_csv(parent / f"{stem}.csv", index=False)
    return {"run_dir": run_dir, "out_dir": out_dir, "current_step_id": "parent_figure"}


def _prior_missingness_kwargs(out_dir, monkeypatch):
    return _prior_output_kwargs(out_dir, monkeypatch, "measurement_missingness", _table(
        variable=["marker", "covariate"], display_label=[LONG_LABEL, SHORT_LABEL],
        n_total=[100, 100], missing_n=[20, 10], measured_n=[80, 90],
    ))


def _prior_association_kwargs(out_dir, monkeypatch):
    return _prior_output_kwargs(out_dir, monkeypatch, "association_estimates", _table(
        term=[LONG_LABEL, SHORT_LABEL], odds_ratio=[1.15, 1.24], ci_low=[0.96, 1.02],
        ci_high=[1.38, 1.46], n=[100, 100],
    ))


def _prior_sensitivity_kwargs(out_dir, monkeypatch):
    return _prior_output_kwargs(out_dir, monkeypatch, "robustness_summary", _table(
        spec_id=["first", "second"], display_label=[LONG_LABEL, SHORT_LABEL],
        effect_scale=["OR", "OR"], point_estimate=[1.15, 1.24], ci_low=[0.96, 1.02],
        ci_high=[1.38, 1.46], modeled_analytic_n=[100, 100],
    ))


def _association_composite_kwargs(out_dir, monkeypatch, keys):
    out_dir.mkdir()
    balance = _table(variable=[LONG_LABEL, SHORT_LABEL], standardized_difference_status=["computed"] * 2,
                     absolute_standardized_mean_difference=[0.2, 0.15])
    frames = {
        **cases.composite_frames(), **_grouped_frames(), **_adjusted_frames(), **_robustness_frames(),
        "table:cohort_flow": cases.cohort_flow_frames(),
        "table:measurement_missingness": cases.composite_frames()["table:missingness_measurement_audit"],
        "table:table_one": balance,
        "table:balance_positivity_context": balance,
        "table:robustness_summary": _table(axis=["primary", "omission"], total_specs=[20, 20],
                                           converged_specs=[20, 20]),
    }
    root = out_dir.parent
    bindings = {key: table_binding(root, key, frames[key]) for key in keys}
    bound = {
        key: load_typed_input(
            input_key=key, run_dir=root, resolved_inputs={"step_id": "render", "inputs": bindings},
            step_id="render", expected_declared_kind="table", expected_evidence_kind="table",
        )
        for key in keys
    }
    return {"out_dir": out_dir, "bound": bound, "step_id": "render",
            "figure_product": "synthetic_results", "input_keys": keys}


def _skill_context(run_dir):
    context = ResearchContext(
        research_question="How does the synthetic marker behave?",
        cohort=CohortDescriptor(cohort_name="invented", database="synthetic", n_patients=200, n_stays=200),
        variables=[], primary_exposure="marker", target_outcome="response",
    )
    plan = AnalysisPlan(
        research_question=context.research_question,
        steps=[AnalysisStep(step_id="synthetic_source", intent="Estimate a marker association",
                            planned_analysis_role="primary", expected_outputs=["table:association"])],
        display_labels={"marker": LONG_LABEL, "covariate": SHORT_LABEL},
    )
    return dict(context=context, plan=plan, evidence=EvidenceStore(run_dir), run_dir=run_dir,
                prompt_pack_version="synthetic")


def _register_aggregate(evidence, filename, frame):
    path = evidence.root / filename
    frame.to_csv(path, index=False)
    return evidence.register_file(
        kind="table", description="Synthetic aggregate", source_path=path,
        producer="coder", generation_mode="agent", produced_by_step="synthetic_source",
    )


def _skill_association_kwargs(out_dir, monkeypatch, with_context):
    kwargs = _skill_context(out_dir.parent)
    frame = _table(term=["marker", "covariate"], odds_ratio=[1.3, 1.1], ci_low=[0.95, 0.91],
                   ci_high=[1.7, 1.3], n=[100, 100])
    evidence = kwargs["evidence"]
    source = _register_aggregate(evidence, "association.csv", frame)
    strata = missing = None
    if with_context:
        strata = _register_aggregate(evidence, "strata.csv", _table(
            score=[0, 1], n=[60, 40], events=[20, 20], event_rate=[1 / 3, 0.5],
        ))
        missing = _register_aggregate(evidence, "missing.csv", _table(
            variable=["marker", "covariate"], n_total=[100, 100], missing_n=[30, 20],
            missing_pct=[30.0, 20.0],
        ))
    return {**kwargs, "source_record": source, "frame": frame, "strata_record": strata,
            "missingness_record": missing}


def _skill_robustness_kwargs(out_dir, monkeypatch):
    kwargs = _skill_context(out_dir.parent)
    source = _register_aggregate(kwargs["evidence"], "robustness.csv", _table(point_estimate=[1.3, 1.12]))
    rows = [
        RobustnessPanelRow(name, axis, 100, point, 0.91, 1.6, None, source.evidence_id, True)
        for name, axis, point in [("primary", "primary", 1.3), ("covariate", "missing", 1.12)]
    ]
    panel = RobustnessPanel.from_rows(rows, locked_at="2026-01-01T00:00:00Z")
    return {**kwargs, "source_record": source, "panel": panel}


DIRECT_INPUTS = {
    "skill_primary_forest": (
        skill.PublicationFigureSkill()._render_primary_association,
        lambda p, m: _skill_association_kwargs(p, m, False), skill,
    ),
    "skill_primary_with_context": (
        skill.PublicationFigureSkill()._render_primary_association,
        lambda p, m: _skill_association_kwargs(p, m, True), skill,
    ),
    "skill_robustness_panel": (
        skill.PublicationFigureSkill()._render_robustness_panel, _skill_robustness_kwargs, skill,
    ),
    "association_publication_composite": (
        association_composite.render_association_publication_figure,
        lambda p, m: _association_composite_kwargs(p, m, descriptive.COMPOSITE_ASSOCIATION_PUBLICATION_FIGURE_INPUTS),
        association_composite,
    ),
    "cohort_balance_association_composite": (
        association_composite.render_association_publication_figure,
        lambda p, m: _association_composite_kwargs(p, m, descriptive.COHORT_BALANCE_ASSOCIATION_COMPOSITE_INPUTS),
        association_composite,
    ),
    "balance_association_composite": (
        association_composite.render_association_publication_figure,
        lambda p, m: _association_composite_kwargs(p, m, descriptive.BALANCE_ASSOCIATION_COMPOSITE_INPUTS),
        association_composite,
    ),
    "legacy_association_rescue": (
        association_prior_outputs._render_association_publication_bundle_from_prior_outputs,
        _prior_association_kwargs, publication,
    ),
    "legacy_sensitivity_rescue": (
        sensitivity_prior_outputs._render_sensitivity_publication_bundle_from_prior_outputs,
        _prior_sensitivity_kwargs, publication,
    ),
    "legacy_missingness_rescue": (
        missingness_publication.render_missingness_publication_bundle_from_prior_outputs,
        _prior_missingness_kwargs, publication,
    ),
    "continuous_survival_diagnostics": (landmark_survival._render, _continuous_survival_kwargs, publication),
    "ordered_categories": (ordered_distribution.render_ordered_distribution_bundle_from_prior_outputs,
                           _ordered_kwargs, ordered_distribution),
    "missingness_source_snapshot": (missingness_source.render_missingness_source_bundle,
                                     _missingness_source_kwargs, missingness_source),
    "availability_prior_output": (
        availability.render_distribution_availability_bundle_from_prior_outputs,
        lambda p, m: _availability_kwargs(p, m, availability), availability,
    ),
    "continuous_measurement_prior_output": (
        measurement.render_continuous_measurement_audit_bundle,
        lambda p, m: _availability_kwargs(p, m, measurement), measurement,
    ),
    "absolute_risk_prior_output": (
        absolute_risk.render_absolute_risk_bundle_from_prior_outputs, _absolute_risk_kwargs, absolute_risk,
    ),
    "supplementary_coverage": (coverage.save_association_coverage_audit, _coverage_kwargs, publication),
    "target_trial_protocol_and_balance": (target_trial._render, _target_trial_kwargs, publication),
}


def _assert_geometry(fig):
    renderer = fig.canvas.get_renderer()
    artists = []
    for axis in fig.axes:
        if axis.axison:
            tick_text = (
                label for dimension in (axis.xaxis, axis.yaxis) if dimension.get_visible()
                for tick in dimension._update_ticks() for label in (tick.label1, tick.label2)
            )
            visible = [axis.xaxis.label, axis.yaxis.label, *tick_text]
        else:
            visible = [text for text in axis.texts if text.get_gid() != "publication-panel-label"]
        for artist in (*visible, axis.title, axis._left_title, axis._right_title):
            if artist.get_visible() and artist.get_text():
                artists.append((artist, artist.get_window_extent(renderer)))
    for artist, box in artists:
        assert box.x0 >= fig.bbox.x0 - 1 and box.x1 <= fig.bbox.x1 + 1, artist.get_text()
        assert box.y0 >= fig.bbox.y0 - 1 and box.y1 <= fig.bbox.y1 + 1, artist.get_text()
    for (first, box), (second, other) in combinations(artists, 2):
        assert not box.padded(-0.5).overlaps(other.padded(-0.5)), (first.get_text(), second.get_text())


def _exercise_layout(fig):
    axis = next((ax for ax in fig.axes if ax.axison), None)
    if axis is None:
        main_label = next(text for ax in fig.axes for text in ax.texts if text.get_text())
        assert main_label.get_text()

    if axis is not None:
        # Exercise the same label slots at each renderer's own dimensions.
        axis.set_xlabel(LONG_LABEL)
        axis.set_ylabel(SHORT_LABEL)
        title = axis._left_title if axis._left_title.get_text() else axis.title
        title.set_text(LONG_LABEL)
    publication.finish_publication_layout(fig)
    if axis is not None:
        assert " ".join(axis.xaxis.label.get_text().split()) == LONG_LABEL
        assert " ".join(title.get_text().split()) == LONG_LABEL
        assert axis.yaxis.label.get_text() == SHORT_LABEL
    _assert_geometry(fig)


@pytest.mark.parametrize("builder", [*FAMILY_INPUTS, *RUNNER_INPUTS, *DIRECT_INPUTS])
def test_reader_figure_text_fits_at_agg_draw(tmp_path, monkeypatch, builder):
    if builder in FAMILY_INPUTS:
        render, frames = FAMILY_INPUTS[builder]
        evidence = EvidenceStore(tmp_path)
        for name, frame in frames.items():
            path = tmp_path / f"{name}.csv"
            frame.to_csv(path, index=False)
            evidence.register_file(kind="table", description="Synthetic aggregate", source_path=path,
                                   evidence_id=name, aliases=[name], producer="coder", generation_mode="agent")
        context = ResearchContext(
            research_question="How does the synthetic marker behave?",
            cohort=CohortDescriptor(cohort_name="invented", database="synthetic", n_patients=200, n_stays=200),
            variables=[], primary_exposure="marker", target_outcome="response",
        )
        result = render(context=context, evidence=evidence, run_dir=tmp_path, plan=AnalysisPlan(
            research_question=context.research_question,
            steps=[AnalysisStep(step_id="render", intent="Render synthetic aggregates", expected_outputs=["figure:output"])],
        ))
        assert result is not None
        try:
            _exercise_layout(result.fig)
        finally:
            plt.close(result.fig)
        return

    original_save = publication.save_publication_figure
    tested = []

    def inspect(fig, *args, **options):
        _exercise_layout(fig)
        tested.append(fig)
        return original_save(fig, *args, **options)

    import sys

    try:
        if builder in DIRECT_INPUTS:
            render, arguments, owner = DIRECT_INPUTS[builder]
            monkeypatch.setattr(owner, "save_publication_figure", inspect)
            render(**arguments(tmp_path / "figures", monkeypatch))
        else:
            render, frames, kwargs = RUNNER_INPUTS[builder]
            bindings = {name: table_binding(tmp_path, name, frame) for name, frame in frames.items()}
            monkeypatch.setattr(sys.modules[render.__module__], "save_publication_figure", inspect)
            render(
                run_dir=tmp_path, out_dir=tmp_path / "figures",
                resolved_inputs={"step_id": "render", "inputs": bindings}, step_id="render",
                **({} if kwargs is None else {"figure_product": "synthetic_results", **kwargs}),
            )
        assert tested
        if builder == "prediction_with_supplements":
            assert len(tested) == 3
        if builder in {"typed_exposure_outcome_distribution", "target_trial_protocol_and_balance"}:
            labels = (
                text.get_text() for figure in tested for axis in figure.axes
                for text in (*axis.get_xticklabels(), *axis.get_yticklabels())
            )
            assert any(LONG_LABEL in " ".join(label.split()) for label in labels)
    finally:
        plt.close("all")
