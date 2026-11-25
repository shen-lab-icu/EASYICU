"""Synthetic fixed-landmark workloads with patient clusters and event-day ties."""

from __future__ import annotations

import signal
import time

import numpy as np
import pandas as pd
import pytest

from easyicu.research_agent.authority.current_case_scientific_runtime import (
    build_current_case_scientific_runtime_authority,
)
from easyicu.research_agent.contracts.dependence import PlannedDependenceRequirement
from easyicu.research_agent.execution.runners import landmark_survival_executor as suite
from tests.support.survival_sealed import sealed_survival


def synthetic_authority(tmp_path):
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
        proportional_hazards_policy="block_paper_authorization",
        time_varying_interval_cutpoints_days=[7.0, 14.0],
        dependence=PlannedDependenceRequirement(
            group_source="synthetic_stay_key",
            group_derivation="prefix_before_delimiter",
            delimiter="-",
        ).model_dump(mode="json"),
    )
    return build_current_case_scientific_runtime_authority(parameters)


def synthetic_cohort(size, *, crossing=False):
    rng = np.random.default_rng(1472)
    patient_count = round(size * 0.74)
    patient = np.arange(size) % patient_count
    marker = rng.binomial(1, 0.4, size)
    endpoint = rng.binomial(1, 0.14 + 0.03 * marker)
    followup = rng.integers(2, 29, size)
    if crossing:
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


def _run(authority, frame, out_dir, **kwargs):
    return suite.run_landmark_survival_suite(
        frame=frame, authority=authority, out_dir=out_dir,
        runtime_projection_sha256="e" * 64, input_product="table:synthetic",
        input_evidence_id="synthetic", input_sha256="b" * 64, **kwargs,
    )


def test_single_thread_full_cohort_keeps_the_primary_and_renders(tmp_path, monkeypatch):
    import json
    import time

    from threadpoolctl import threadpool_limits

    from easyicu.research_agent.methods import patient_cluster_survival
    from tests.support.survival_sealed import render_signed_survival_figure

    def refits_outside_budget(*_args, **_kwargs):
        pytest.fail("unbounded patient deletion refits started")

    monkeypatch.setattr(patient_cluster_survival, "jackknife_covariance", refits_outside_budget)
    authority = synthetic_authority(tmp_path)
    started = time.monotonic()
    with threadpool_limits(limits=1):
        result = _run(authority, synthetic_cohort(94_458), tmp_path / "suite", runner_budget_seconds=3600)
        figure = render_signed_survival_figure(authority, tmp_path / "suite", tmp_path / "figure")
    components = result["scientific_runtime_receipt"]["component_status"]
    assert {"cox_fit", "robust_variance", "schoenfeld", "rmst", "km", "prevalence_sensitivity"} <= {
        item["component"] for item in components if item["status"] == "completed"
    }
    assert "hazard_ratio" in result
    assert figure["status"] == "ok"
    figure_receipt = json.loads(
        (tmp_path / "figure" / "landmark_survival_figure_runtime_receipt.json").read_text()
    )
    assert figure_receipt["component_status"][0]["component"] == "figure"
    assert time.monotonic() - started < 3600


def test_runtime_overrun_defers_only_the_optional_interval(tmp_path, monkeypatch, capsys):
    authority = synthetic_authority(tmp_path)
    frame = synthetic_cohort(300)
    original = _run(authority, frame, tmp_path / "original")
    assert original["proportional_hazards_status"] == "not_rejected"

    from easyicu.research_agent.methods import time_varying_cox

    def overrun(*args, before_patient_refits=None, **kwargs):
        if before_patient_refits is not None:
            before_patient_refits(200, 100.0)
        pytest.fail("the projected overrun did not stop the refits")

    monkeypatch.setattr(time_varying_cox, "fit_piecewise_time_varying_cox", overrun)
    result = _run(authority, frame, tmp_path / "bounded", runner_budget_seconds=30)
    assert result["scientific_runtime_receipt"]["deferred_components"] == [{
        "component": "time_varying_cox", "reason_code": "runner_budget_exceeded",
        "forward_action": "edit_plan",
    }]
    assert result["reportable_survival_results"]["time_varying_adjusted_association"]["reason"] == "runner_budget_exceeded"
    from easyicu.research_agent.authority.survival_scientific_claims import SurvivalReporting

    SurvivalReporting.model_validate(result["reportable_survival_results"])
    assert (tmp_path / "bounded" / "landmark_cox_summary.csv").read_bytes() == (
        tmp_path / "original" / "landmark_cox_summary.csv"
    ).read_bytes()
    assert "time_varying_cox deferred" in capsys.readouterr().out


@pytest.mark.parametrize("size", [240, 600])
def test_tied_clustered_cox_matches_the_legacy_sandwich(tmp_path, monkeypatch, size):
    from lifelines import CoxPHFitter
    from lifelines.fitters.coxph_fitter import SemiParametricPHFitter

    from easyicu.research_agent.methods.patient_cluster_survival import bind_groups, cox_fit_arguments

    authority = synthetic_authority(tmp_path)
    frame = synthetic_cohort(size).sample(frac=1, random_state=39)
    duration = authority.derived_time_column
    event = authority.derived_event_column
    model = frame[["marker", "age"]].assign(**{duration: frame.followup, event: frame.endpoint})
    bind_groups(model, frame, authority.dependence)
    fit_frame, options = cox_fit_arguments(model)
    expected = CoxPHFitter().fit(fit_frame, duration_col=duration, event_col=event, **options)

    def quadratic_scores(*_args):
        pytest.fail("the quadratic score path ran")

    monkeypatch.setattr(SemiParametricPHFitter, "_compute_score_within_strata", quadratic_scores)
    actual, warning = suite._adjusted_cox_fit(model, sealed=authority)
    assert warning is None
    pd.testing.assert_frame_equal(actual.summary, expected.summary, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("size", [240, 600])
def test_administrative_rmst_matches_every_legacy_patient_deletion(tmp_path, size):
    from easyicu.research_agent.execution.runners import survival_patient_intervals
    from easyicu.research_agent.methods.patient_cluster_survival import bind_groups, groups_for
    from easyicu.research_agent.methods.rmst import rmst

    authority = synthetic_authority(tmp_path)
    frame = synthetic_cohort(size)
    group, duration, event = (
        authority.derived_exposure_column, authority.derived_time_column, authority.derived_event_column,
    )
    model = frame.assign(**{group: frame.marker, duration: frame.followup - 1, event: frame.endpoint})
    bind_groups(model, frame, authority.dependence)
    groups = groups_for(model)
    horizon = authority.endpoint_horizon_days - authority.landmark_hours / 24
    expected = []
    for patient in pd.unique(groups):
        exposed, comparator = (
            model.loc[(groups != patient) & model[group].eq(level)] for level in (1, 0)
        )
        exposed_area = rmst(exposed[duration], exposed[event], horizon).rmst
        comparator_area = rmst(comparator[duration], comparator[event], horizon).rmst
        expected.append([exposed_area, comparator_area, exposed_area - comparator_area])

    actual = survival_patient_intervals._administrative_rmst_deletions(
        model, sealed=authority, tau=horizon
    )
    assert actual is not None
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)


def test_required_interval_overrun_keeps_cox_as_a_diagnostic(tmp_path, monkeypatch):
    from easyicu.research_agent.contracts.executor_stop import ExecutorStop, parse_executor_stop_record
    from easyicu.research_agent.methods import time_varying_cox
    from easyicu.webserver.stop_next_actions import project_stop_next_actions

    authority = synthetic_authority(tmp_path)
    frame = synthetic_cohort(600, crossing=True)

    def overrun(*args, before_patient_refits=None, **kwargs):
        if before_patient_refits is not None:
            before_patient_refits(500, 100.0)
        pytest.fail("required interval overrun reached the refits")

    monkeypatch.setattr(time_varying_cox, "fit_piecewise_time_varying_cox", overrun)
    out = tmp_path / "required"
    with pytest.raises(ExecutorStop, match="landmark_survival_runtime_budget_exceeded"):
        _run(authority, frame, out, runner_budget_seconds=30)
    record = parse_executor_stop_record(
        (out / "_executor_stop.json").read_bytes(), expected_owner="signed_landmark_survival_suite"
    )
    assert record.cause_code == "time_varying_cox"
    actions = project_stop_next_actions({
        "status": "blocked",
        "reason": "research_agent_pipeline_failed_closed",
        "detail": {"reason_code": record.reason_code, "cause_code": record.cause_code},
    })
    assert [action["kind"] for action in actions] == ["edit_plan"]
    assert (out / "landmark_cox_summary.csv").is_file()
    assert not (out / "landmark_survival_runtime_receipt.json").exists()


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="requires a Unix runner timer")
def test_runner_deadline_interrupts_running_work(monkeypatch, capsys):
    monkeypatch.setenv("EASYICU_RUNNER_DEADLINE_EPOCH", str(time.time() + 0.5))
    progress = suite._LandmarkProgress()
    with pytest.raises(suite._LandmarkBudgetExceeded, match="runner_budget_exceeded: robust_variance"):
        with progress.component("cox_fit"), progress.component("robust_variance", nested=True):
            time.sleep(2)
    assert "robust_variance deferred" in capsys.readouterr().out
