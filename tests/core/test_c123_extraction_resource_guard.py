"""Synthetic coverage for caller-tree RSS enforcement and full-cohort planning."""

import json
import multiprocessing
import os
import time

import pandas as pd
import pytest

from easyicu.api import extraction as api
from easyicu.runtime import parallel_config


class _Worker:
    pid = 100
    exitcode = None

    def __init__(self):
        self.poll = 0

    def join(self, timeout=None):
        self.poll += 1
        if self.poll == 2:
            self.exitcode = 0


@pytest.mark.parametrize(
    ("samples", "threshold", "expected_peak"),
    [((760, 760), 750, 760), ((650, 710), 750, 710)],
    ids=["caller_contribution", "growth_projection"],
)
def test_guard_stops_on_caller_tree_or_projected_rss(
    monkeypatch, samples, threshold, expected_peak,
):
    worker = _Worker()
    stopped = []

    def read_snapshot(root_pid):
        if root_pid == os.getpid():
            return api._ProcessTreeSnapshot(
                {root_pid: samples[worker.poll] - 500, worker.pid: 500},
                {root_pid: [worker.pid]},
            )
        return api._ProcessTreeSnapshot({worker.pid: 500}, {})

    monkeypatch.setattr(api, "_process_tree_snapshot", read_snapshot)
    monkeypatch.setattr(api, "_caller_cgroup_memory_sample", lambda: {})
    monkeypatch.setattr(api, "_stop_extraction_worker_tree", stopped.append)

    result = api._join_extraction_worker(worker, threshold)

    assert stopped == [worker], "the caller-tree sample must stop the worker"
    tripped, receipt = result
    assert tripped
    assert receipt["measured_tree"] == "caller_process_tree"
    assert receipt["process_tree_peak_rss_mb"] == expected_peak
    assert receipt["process_tree_rss_mb"] == expected_peak
    assert receipt["worker_tree_rss_mb"] == 500 < threshold
    assert receipt["parent_rss_mb"] == expected_peak - 500
    assert receipt["projected_rss_mb"] >= threshold


def test_guard_records_a_slow_rss_read(monkeypatch):
    worker = _Worker()
    now = 0.0

    def read_snapshot(root_pid):
        nonlocal now
        if root_pid == os.getpid():
            now += 0.125
            return api._ProcessTreeSnapshot(
                {root_pid: 300, worker.pid: 500}, {root_pid: [worker.pid]},
            )
        return api._ProcessTreeSnapshot({worker.pid: 500}, {})

    monkeypatch.setattr(time, "monotonic", lambda: now)
    monkeypatch.setattr(api, "_process_tree_snapshot", read_snapshot)
    monkeypatch.setattr(api, "_caller_cgroup_memory_sample", lambda: {})
    monkeypatch.setattr(api, "_stop_extraction_worker_tree", lambda proc: None)

    result = api._join_extraction_worker(worker, 750)

    assert result is not None
    tripped, receipt = result
    assert tripped
    assert receipt["rss_sample_ms"] == 125
    assert receipt["effective_poll_ms"] == 125


@pytest.mark.parametrize("completed_peak", [5300, None])
def test_stop_only_evidence_cannot_admit_one_shot(monkeypatch, completed_peak):
    cohort = 200_850
    completed = {"synthetic_completed": {"cohort_stays": cohort, "peak_rss_mb": 9390}}
    if completed_peak is not None:
        completed["synthetic_stopped"] = {"cohort_stays": cohort, "peak_rss_mb": completed_peak}
    monkeypatch.setitem(api._MEASURED_ONESHOT_PROFILES, "eicu", completed)
    monkeypatch.setattr(api, "_EICU_ONESHOT_RSS_STOP_GIB", {
        "synthetic_stopped": 7.36, "synthetic_completed": 7.29,
    })
    selected = ["synthetic_stopped", "synthetic_completed"]

    assert api._measured_oneshot_requirement("eicu", selected, cohort) is None
    plans = api.plan_module_extraction_resources(
        "eicu", selected, cohort, available_memory_mb=12288,
    )
    assert plans["synthetic_stopped"].mode == "patient_batches"
    assert plans["synthetic_stopped"].reason_code == "measured_profile_insufficient_memory"
    assert plans["synthetic_completed"].reason_code == "measured_profile_fast_path"
    assert api.plan_extraction_resources(
        "eicu", selected, cohort, available_memory_mb=32768,
    ).mode == "patient_batches"


def test_registered_eicu_stop_and_completed_evidence():
    plans = api.plan_module_extraction_resources(
        "eicu", ["ventilator", "vitals", "chemistry"], 200_850,
        available_memory_mb=12288,
    )
    assert all(plans[module].mode == "patient_batches" for module in ("ventilator", "vitals"))
    assert 0 < plans["ventilator"].batch_size < plans["vitals"].batch_size < 12_550
    assert plans["ventilator"].one_shot_stop_lower_bound_mb == pytest.approx(11.14 * 1024)
    assert plans["chemistry"].reason_code == "measured_profile_fast_path"
    assert plans["chemistry"].measured_peak_rss_mb == pytest.approx(9.17 * 1024)


def test_stop_bound_execution_limits_bound_batch_independent_engine_memory(monkeypatch):
    monkeypatch.setattr(parallel_config, "get_cpu_count", lambda: 4)
    monkeypatch.setenv("EASYICU_DUCKDB_THREADS", "4")
    monkeypatch.setenv("EASYICU_ARROW_THREADS", "4")
    monkeypatch.setenv("EASYICU_WIDE_COLUMN_BATCH_SIZE", "6")
    limits = api._resource_budget_execution_limits(12288, max_workers=4, stop_bound=True)
    assert limits["parallel_max_workers"] == 1
    assert limits["arrow_threads"] == limits["duckdb_threads"] == 4
    assert limits["duckdb_memory_limit_mb"] == 2048
    assert limits["wide_column_batch_size"] == 2
    assert api._RSS_GUARD_STOP_BOUND_BUDGET_FRACTION * 8192 + 453.3 < 7440
    assert api._RSS_GUARD_STOP_BOUND_BUDGET_FRACTION * 12288 + 453.3 < 11160
    assert api._requires_isolated_stream_batch("eicu", "ventilator")
    assert {("eicu", "ventilator"), ("eicu", "vitals")} <= api._DEFERRED_STREAM_MERGE_TARGETS

    limits = api._resource_budget_execution_limits(8192, max_workers=4, stop_bound=True)
    assert limits["parallel_max_workers"] == limits["arrow_threads"] == limits["duckdb_threads"] == 1


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="fork fixture")
def test_standalone_hematology_names_outcome_dependency(tmp_path, monkeypatch):
    from contextlib import nullcontext

    source = tmp_path / "source"
    source.mkdir()
    output = tmp_path / "output"
    monkeypatch.setenv("EASYICU_MP_START_METHOD", "fork")
    monkeypatch.setattr("easyicu.api.keep_cache", lambda **kwargs: nullcontext())
    monkeypatch.setattr("easyicu.load_concepts", lambda **kwargs: pd.DataFrame({
        "patientunitstayid": [1], "charttime": [0.0], "hgb": [10.0],
    }))

    def extract_hematology():
        return api.extract_database(
            "eicu", data_path=source, output_dir=output, modules=["hematology"],
            patient_ids={"patientunitstayid": [1]}, verbose=False,
        )

    with pytest.raises(ValueError) as captured:
        extract_hematology()
    assert captured.value.reason_code == "native_export_time_bounds_dependency_missing"
    assert captured.value.dependency_module == "outcome"
    assert not (output / "_manifest.json").exists()

    pd.DataFrame({"stay_id": [1], "los_icu": [1.0]}).to_parquet(output / "outcome.parquet")
    extract_hematology()
    manifest = json.loads((output / "_manifest.json").read_text())
    assert manifest["time_window_authority"]["source"] == "outcome.los_icu"
