"""The extraction receipt and native manifest report the worker limits by module."""

import json
import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from easyicu.api import extraction as api
from easyicu.runtime import parallel_config


DEFAULT_MODULE = "synthetic_regular"
STOP_BOUND_MODULE = "synthetic_bounded"
RUN_LIMITS = {
    "resource_budget_mb": 12_288.0,
    "modeled_total_memory_gb": 17.142857,
    "parallel_max_workers": 4,
    "arrow_threads": 4,
    "duckdb_threads": 4,
    "duckdb_memory_limit_mb": 3072,
    "resolver_cache_budget_mb": 512,
}


@pytest.fixture
def extract(monkeypatch, tmp_path):
    modules = (DEFAULT_MODULE, STOP_BOUND_MODULE)
    for module in modules:
        monkeypatch.setitem(api.EXTRACT_MODULES, module, ["synthetic_signal"])
    for variable in (
        "EASYICU_ARROW_THREADS", "EASYICU_DUCKDB_THREADS", "EASYICU_WIDE_COLUMN_BATCH_SIZE",
    ):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(parallel_config, "get_cpu_count", lambda: 4)
    monkeypatch.setattr(parallel_config, "reset_global_config", lambda: None)
    monkeypatch.setattr(api, "_EICU_RSS_STOP_COHORT_MIN", 20)
    monkeypatch.setattr(api, "_frozen_resolver_pool_config", lambda: None)
    monkeypatch.setattr(api, "_join_extraction_worker", lambda *_: (False, {}))
    monkeypatch.setattr("easyicu.api.keep_cache", lambda **_: nullcontext(None))
    monkeypatch.setenv("EASYICU_DUCKDB_TEMP_DIR", str(tmp_path))

    applied = {}

    def finish_module(module, _concepts, _database, _source, _ids, _size, output, **_):
        applied[module] = {
            "parallel_max_workers": int(os.environ["EASYICU_PARALLEL_MAX_WORKERS"]),
            "arrow_threads": int(os.environ["EASYICU_ARROW_THREADS"]),
            "duckdb_threads": int(os.environ["EASYICU_DUCKDB_THREADS"]),
            "duckdb_memory_limit_mb": int(os.environ["EASYICU_DUCKDB_MEMORY_LIMIT"].removesuffix("MB")),
        }
        if "EASYICU_WIDE_COLUMN_BATCH_SIZE" in os.environ:
            applied[module]["wide_column_batch_size"] = int(os.environ["EASYICU_WIDE_COLUMN_BATCH_SIZE"])
        (Path(output) / "_manifest.json").write_text('{"saved": {}, "errors": []}', encoding="utf-8")

    class Process:
        exitcode = 0

        def __init__(self, *, target, args, daemon):
            self.target = target
            self.args = args

        def start(self):
            with monkeypatch.context() as patch:
                patch.setattr(os, "environ", os.environ.copy())
                self.target(*self.args)

    # The synthetic workers produce no observations that require time bounds.
    time_window_authority = api._native_export_time_window_authority
    monkeypatch.setattr(api, "_native_export_time_window_authority", lambda **kwargs: (
        time_window_authority(**{**kwargs, "required": False})
    ))
    monkeypatch.setattr(api, "_run_module_extraction", finish_module)
    monkeypatch.setattr(api, "_get_extraction_mp_context", lambda _: SimpleNamespace(Process=Process))

    def run():
        source = tmp_path / "source"
        source.mkdir()
        output = tmp_path / "output"
        result = api.extract_database(
            "eicu", data_path=source, output_dir=output, modules=list(modules),
            patient_ids={"patientunitstayid": range(20)}, resource_budget_mb=12_288,
            max_workers=4, native_export_v2=True, group_modules=False, verbose=False,
        )
        manifest = json.loads((output / "_manifest.json").read_text(encoding="utf-8"))
        for module, used in applied.items():
            limits = result["rss_guard"][module]["resource_execution_limits"]
            receipt = json.loads((output / f"{module}.manifest.json").read_text(encoding="utf-8"))
            assert receipt["resource_execution_limits"] == limits
            assert {key: limits[key] for key in used} == used
        assert set(applied) == set(modules)
        return result, manifest

    return run


def test_mixed_module_limits_preserve_run_default(extract, monkeypatch):
    monkeypatch.setitem(api._EICU_ONESHOT_RSS_STOP_GIB, STOP_BOUND_MODULE, 8.0)
    result, manifest = extract()
    bounded = result["rss_guard"][STOP_BOUND_MODULE]["resource_execution_limits"]
    assert bounded["reason"] == "stop_bound_single_worker_engine_threads=4"
    assert bounded["parallel_max_workers"] == 1
    assert bounded["duckdb_memory_limit_mb"] == 2048

    for receipt in (result, manifest):
        assert receipt["resource_execution_limits"] == RUN_LIMITS
        assert receipt["module_execution_limits"] == {
            STOP_BOUND_MODULE: bounded, DEFAULT_MODULE: RUN_LIMITS,
        }
        assert list(receipt["module_execution_limits"]) == sorted((STOP_BOUND_MODULE, DEFAULT_MODULE))
        assert receipt["resource_execution_limits_scope"] == "run_default"
        assert receipt["overridden_modules"] == [STOP_BOUND_MODULE]


def test_default_module_limits_are_explicit_in_receipt_and_manifest(extract):
    result, manifest = extract()
    for receipt in (result, manifest):
        assert receipt["resource_execution_limits"] == RUN_LIMITS
        assert receipt["module_execution_limits"] == dict.fromkeys(
            (STOP_BOUND_MODULE, DEFAULT_MODULE), RUN_LIMITS,
        )
        assert receipt["resource_execution_limits_scope"] == "run_default"
        assert receipt["overridden_modules"] == []
