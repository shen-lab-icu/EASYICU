"""Synthetic reference and execution contracts for the piecewise Cox covariance."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from easyicu.research_agent.authority.current_case_scientific_runtime import (
    build_current_case_scientific_runtime_authority,
)
from easyicu.research_agent.authority.manuscript_method_facts import _design_text
from easyicu.research_agent.contracts.dependence import PlannedDependenceRequirement
from easyicu.research_agent.contracts.executed_method_design import (
    EXECUTED_METHOD_DESIGN_KEY,
    LandmarkSurvivalDesign,
)
from easyicu.research_agent.contracts.executor_stop import ExecutorStop
from easyicu.research_agent.execution.runners import landmark_survival_executor as suite
from easyicu.research_agent.methods import patient_cluster_survival
from easyicu.research_agent.methods.time_varying_cox import fit_piecewise_time_varying_cox
from tests.support.survival_sealed import sealed_survival

_DATA = Path(__file__).resolve().parents[1] / "data" / "piecewise_cox"
_SANDWICH = "cluster_robust_sandwich"
_JACKKNIFE = "delete_patient_jackknife"
_BUDGET = 3600
_FULL_SCALE = 94_458


@pytest.fixture(autouse=True)
def single_numerical_thread():
    with threadpool_limits(limits=1):
        yield


def _reference_fit(name, **variance):
    frame = pd.read_csv(_DATA / f"{name}.csv")
    patient_cluster_survival.bind_groups(
        frame, frame, PlannedDependenceRequirement(
            group_source="patient", group_derivation="identity",
        )
    )
    return fit_piecewise_time_varying_cox(
        frame, duration_col="duration", event_col="event",
        covariates=["marker", "adjustment"], interval_cutpoints=[7, 14],
        exposure_col="marker", **variance,
    )


@pytest.mark.parametrize("name", ["tied_episodes", "crossing_hazards"])
def test_default_standard_errors_match_r_counting_process(name):
    reference = pd.read_csv(_DATA / "reference.csv").query("fixture == @name")
    result = _reference_fit(name)
    assert list(zip(result.term, result.interval_index, strict=True)) == list(
        zip(reference.term, reference.interval_index, strict=True)
    )
    coefficient_error = np.max(np.abs(result.coefficient.to_numpy() - reference.coefficient))
    se_error = np.max(np.abs(result.standard_error.to_numpy() - reference.standard_error))
    assert coefficient_error <= 1e-6
    assert se_error <= 1e-6


def test_sandwich_agrees_with_grouped_patient_jackknife():
    sandwich = _reference_fit("crossing_hazards")
    jackknife = _reference_fit("crossing_hazards", variance_estimator=_JACKKNIFE)
    assert set(jackknife.variance_method) == {_JACKKNIFE}
    assert sandwich.coefficient.equals(jackknife.coefficient)
    relative_difference = np.abs(sandwich.standard_error / jackknife.standard_error - 1)
    # Finite patient deletions also change the information and risk sets.
    # Allow 8% for this moderate cohort while requiring a distinct estimate.
    assert 0 < relative_difference.max() <= 0.08


def synthetic_authority(tmp_path, *, variance_estimator=None):
    _, original = sealed_survival(tmp_path)
    parameters = original.model_dump(mode="json", exclude={"execution_contract_sha256"})
    parameters.update(
        exposure_status_column="marker",
        exposure_onset_column="marker_hour",
        event_column="endpoint",
        followup_time_column="followup",
        derived_exposure_column="marker_at_landmark",
        derived_event_column="endpoint_after_landmark",
        derived_time_column="days_after_landmark",
        exposed_group_label="Marker present",
        comparator_group_label="Marker absent",
        landmark_hours=24.0,
        endpoint_horizon_days=28.0,
        exposure_window_hours=[0.0, 24.0],
        prevalent_exposure_cutoff_hours=0.0,
        adjustment_columns=["age", "category", "entry_type"],
        categorical_adjustment_columns=["category", "entry_type"],
        table_one_columns=["age", "category", "entry_type"],
        time_varying_interval_cutpoints_days=[7.0, 14.0],
        dependence=PlannedDependenceRequirement(
            group_source="synthetic_stay_key",
            group_derivation="prefix_before_delimiter",
            delimiter="-",
        ).model_dump(mode="json"),
    )
    if variance_estimator is not None:
        parameters["time_varying_variance_estimator"] = variance_estimator
    return build_current_case_scientific_runtime_authority(parameters)


def synthetic_cohort(size):
    rng = np.random.default_rng(1472)
    patient_count = round(size * 0.74)
    patient = np.arange(size) % patient_count
    marker = rng.binomial(1, 0.4, size)
    endpoint = rng.binomial(1, 0.14 + 0.03 * marker)
    followup = rng.integers(2, 29, size)
    # Exposed events concentrate early, with later events in both groups.
    followup = np.where(marker == 1, 2 + (followup - 2) // 2, followup)
    followup = np.where((marker == 1) & (rng.random(size) < 0.15), 22, followup)
    return pd.DataFrame(
        {
            "marker": marker,
            "marker_hour": np.where(marker, rng.choice([3, 9, 17], size=size), np.nan),
            "endpoint": endpoint,
            "followup": np.where(endpoint, followup, 28),
            "age": rng.normal(62, 13, size),
            "category": rng.choice(["a", "b"], size=size),
            "entry_type": rng.choice(["c", "d", "e"], size=size),
            "synthetic_stay_key": [f"{group}-{i // patient_count}" for i, group in enumerate(patient)],
        }
    )


def run_synthetic_suite(authority, frame, out_dir, *, budget=_BUDGET):
    return suite.run_landmark_survival_suite(
        frame=frame, authority=authority, out_dir=out_dir,
        runtime_projection_sha256="e" * 64, input_product="table:synthetic",
        input_evidence_id="synthetic", input_sha256="b" * 64,
        runner_budget_seconds=budget,
    )


@pytest.mark.parametrize(
    ("option", "method", "wording"),
    [
        (None, _SANDWICH, "robust (sandwich) standard errors clustered by patient"),
        (_JACKKNIFE, _JACKKNIFE, "delete-patient jackknife standard errors"),
    ],
)
def test_sealed_interval_variance_reaches_receipt_table_and_methods(tmp_path, option, method, wording):
    authority = synthetic_authority(tmp_path, variance_estimator=option)
    out_dir = tmp_path / "suite"
    result = run_synthetic_suite(authority, synthetic_cohort(300), out_dir)
    receipt = json.loads((out_dir / "landmark_survival_runtime_receipt.json").read_text())
    table = pd.read_csv(out_dir / "landmark_time_varying_cox_summary.csv")
    design = LandmarkSurvivalDesign.model_validate(result[EXECUTED_METHOD_DESIGN_KEY])
    assert wording in _design_text(design)
    assert receipt["time_varying_variance_estimator"] == method
    assert set(table.variance_method) == {method}


def test_opt_in_jackknife_checks_the_projection_before_deleting(tmp_path, monkeypatch):
    authority = synthetic_authority(tmp_path, variance_estimator=_JACKKNIFE)

    def unexpected_refits(*_args, **_kwargs):
        pytest.fail("patient deletions started before the budget rejected the projection")

    project = suite._LandmarkProgress.project_patient_refits

    def over_budget(self, name, deadline, patients, _seconds):
        project(self, name, deadline, patients, 100.0)

    monkeypatch.setattr(suite._LandmarkProgress, "project_patient_refits", over_budget)
    monkeypatch.setattr(patient_cluster_survival, "jackknife_covariance", unexpected_refits)
    with pytest.raises(ExecutorStop, match="landmark_survival_runtime_budget_exceeded") as stop:
        run_synthetic_suite(authority, synthetic_cohort(600), tmp_path / "suite")
    assert stop.value.cause_code == "time_varying_cox"


def test_default_completes_required_interval_at_full_scale(tmp_path, monkeypatch):
    def unexpected_refits(*_args, **_kwargs):
        pytest.fail("default interval variance started deleting patients")

    monkeypatch.setattr(patient_cluster_survival, "jackknife_covariance", unexpected_refits)
    result = run_synthetic_suite(
        synthetic_authority(tmp_path), synthetic_cohort(_FULL_SCALE), tmp_path / "suite",
    )
    assert result["proportional_hazards_status"] == "violation_block_paper_authorization"
    assert not result["reportable_survival_results"]["constant_hazard_ratio_authorized"]
    assert result["reportable_survival_results"]["time_varying_adjusted_association"]["intervals"]
    receipt = result["scientific_runtime_receipt"]
    assert receipt["time_varying_status"] == "estimated"
    assert receipt["time_varying_variance_estimator"] == _SANDWICH
