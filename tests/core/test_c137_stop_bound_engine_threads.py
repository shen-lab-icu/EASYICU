"""Stop-bound batches keep process isolation and size their engine pools separately."""

import json
import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from easyicu.api import extraction as api
from easyicu.runtime import parallel_config


@pytest.fixture(autouse=True)
def uncapped_cpu_environment(monkeypatch):
    for name in (
        "EASYICU_ARROW_THREADS",
        "EASYICU_DUCKDB_THREADS",
        "EASYICU_PARALLEL_MAX_WORKERS",
        "EASYICU_WIDE_COLUMN_BATCH_SIZE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(parallel_config, "get_cpu_count", lambda: 4)


def test_stop_bound_receipt_matches_worker_environment(monkeypatch, tmp_path):
    module = "synthetic_measure"
    monkeypatch.setitem(api.EXTRACT_MODULES, module, ["synthetic_signal"])
    monkeypatch.setitem(api._EICU_ONESHOT_RSS_STOP_GIB, module, 8.0)
    monkeypatch.setattr(api, "_EICU_RSS_STOP_COHORT_MIN", 20)
    monkeypatch.setattr(api, "_frozen_resolver_pool_config", lambda: None)
    monkeypatch.setattr(api, "_join_extraction_worker", lambda *_: (False, {}))
    monkeypatch.setattr(parallel_config, "reset_global_config", lambda: None)
    monkeypatch.setattr("easyicu.api.keep_cache", lambda **_: nullcontext(None))
    monkeypatch.setenv("EASYICU_DUCKDB_TEMP_DIR", str(tmp_path))
    applied = {}

    def finish_module(name, _concepts, _database, _source, _ids, _size, output, **_):
        applied.update({
            field: int(os.environ[env_name])
            for field, env_name in (
                ("parallel_max_workers", "EASYICU_PARALLEL_MAX_WORKERS"),
                ("arrow_threads", "EASYICU_ARROW_THREADS"),
                ("duckdb_threads", "EASYICU_DUCKDB_THREADS"),
            )
        })
        assert os.environ["EASYICU_DUCKDB_MEMORY_LIMIT"] == "2048MB"
        (Path(output) / "_manifest.json").write_text('{"saved": {}, "errors": []}')

    class Process:
        exitcode = 0

        def __init__(self, *, target, args, daemon):
            self.target = target
            self.args = args

        def start(self):
            with monkeypatch.context() as patch:
                patch.setattr(os, "environ", os.environ.copy())
                self.target(*self.args)

    monkeypatch.setattr(api, "_run_module_extraction", finish_module)
    monkeypatch.setattr(api, "_get_extraction_mp_context", lambda _: SimpleNamespace(Process=Process))
    result = api.extract_database(
        "eicu", data_path=tmp_path, output_dir=tmp_path / "output", modules=[module],
        patient_ids={"patientunitstayid": range(20)}, resource_budget_mb=12_288,
        native_export_v2=False, group_modules=False, verbose=False,
    )
    limits = result["rss_guard"][module]["resource_execution_limits"]
    assert applied == {"parallel_max_workers": 1, "arrow_threads": 4, "duckdb_threads": 4}
    assert {field: limits[field] for field in applied} == applied
    assert limits["duckdb_memory_limit_mb"] == 2048
    assert limits["reason"] == "stop_bound_single_worker_engine_threads=4"


def test_stop_bound_honors_engine_environment_caps(monkeypatch):
    monkeypatch.setenv("EASYICU_DUCKDB_THREADS", "1")
    monkeypatch.setenv("EASYICU_ARROW_THREADS", "3")
    limits = api._resource_budget_execution_limits(12_288, stop_bound=True)
    assert limits["duckdb_threads"] == 1
    assert limits["arrow_threads"] == 3
    assert limits["reason"] == "stop_bound_single_worker_engine_threads=3"


def test_stop_bound_honors_explicit_worker_ceiling():
    limits = api._resource_budget_execution_limits(12_288, stop_bound=True, max_workers=2)
    assert (limits["parallel_max_workers"], limits["arrow_threads"], limits["duckdb_threads"]) == (1, 2, 2)


def test_non_stop_bound_tiers_keep_base_receipt_bytes():
    # Ordered JSON snapshots of the base tier limits, with no user caps.
    for budget, modeled_total, workers, memory in (
        (8192, 11.428571, 1, 2048),
        (12288, 17.142857, 8, 3072),
        (14336, 20.0, 8, 3584),
        (16384, 22.857143, 8, 4096),
    ):
        expected = {
            "resource_budget_mb": float(budget),
            "modeled_total_memory_gb": modeled_total,
            "parallel_max_workers": workers,
            "arrow_threads": workers,
            "duckdb_threads": workers,
            "duckdb_memory_limit_mb": memory,
            "resolver_cache_budget_mb": 512,
        }
        limits = api._resource_budget_execution_limits(budget)
        assert json.dumps(limits).encode() == json.dumps(expected).encode()
        assert "reason" in api._resource_budget_execution_limits(budget, stop_bound=True)


def test_stop_bound_engines_respect_memory_tier_and_available_cores(monkeypatch):
    limits = api._resource_budget_execution_limits(8192, stop_bound=True)
    assert limits == {
        "resource_budget_mb": 8192.0,
        "modeled_total_memory_gb": 11.428571,
        "parallel_max_workers": 1,
        "arrow_threads": 1,
        "duckdb_threads": 1,
        "duckdb_memory_limit_mb": 2048,
        "resolver_cache_budget_mb": 512,
        "wide_column_batch_size": 2,
        "reason": "stop_bound_single_worker_engine_threads=1",
    }

    monkeypatch.setattr(parallel_config, "get_cpu_count", lambda: 2)
    limits = api._resource_budget_execution_limits(12_288, stop_bound=True)
    assert limits["parallel_max_workers"] == 1
    assert limits["arrow_threads"] == limits["duckdb_threads"] == 2
    assert limits["reason"] == "stop_bound_single_worker_engine_threads=2"
