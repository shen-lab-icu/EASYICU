from __future__ import annotations

import json
import os
from contextlib import nullcontext
from pathlib import Path

import pytest

from easyicu.api import extraction
from easyicu.runtime import memory_manager, parallel_config
from tests.support.inprocess_extraction import inprocess_mp_context


def test_default_budget_uses_effective_total_and_reports_provenance(tmp_path, monkeypatch):
    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    (cgroup / "memory.max").write_text(str(12 * 1024**3))
    (cgroup / "memory.current").write_text(str(8 * 1024**3))
    monkeypatch.setattr(memory_manager.sys, "platform", "linux")
    detect = memory_manager.get_effective_memory_info

    def effective():
        return detect(cgroup_root=cgroup, host_total_mb=16 * 1024, host_available_mb=10 * 1024)

    monkeypatch.setattr(memory_manager, "get_effective_memory_info", effective)
    resolve = memory_manager.resolve_extraction_memory_budget
    default = resolve()
    assert default.budget_mb == 9 * 1024
    assert default.budget_mb <= default.effective_memory.effective_total_mb
    assert default.source == "detected_default"
    assert default.planning_available_mb == 4 * 1024
    assert default.to_manifest_dict()["effective_memory"]["source"] == "cgroup_v2"
    for source in ("user_setting", "cli_flag", "explicit_argument"):
        assert resolve(4096, source=source).to_manifest_dict() == {
            "budget_mb": 4096, "source": source,
            "effective_memory": default.effective_memory.to_manifest_dict(),
        }
    (cgroup / "memory.max").write_text("max")
    default = resolve()
    assert default.budget_mb == 12 * 1024
    assert default.budget_mb <= default.effective_memory.effective_total_mb
    assert default.to_manifest_dict()["effective_memory"]["source"] == "host"


@pytest.mark.parametrize(("budget_mb", "planned", "threads"), [(8192, 839, 1), (12288, 1250, 4)])
def test_explicit_base_plan_and_receipt_match_default_at_same_budget(
    tmp_path, monkeypatch, budget_mb, planned, threads,
):
    module = "invented_metrics"
    monkeypatch.setitem(extraction.EXTRACT_MODULES, module, ["invented_signal"])
    monkeypatch.setitem(extraction._EICU_ONESHOT_RSS_STOP_GIB, module, 10.0)
    monkeypatch.setattr(extraction, "_EICU_RSS_STOP_COHORT_MIN", 20)
    monkeypatch.setattr(extraction, "_STOP_BOUND_PILOT_MAX_STAYS", 1250)
    monkeypatch.setattr(parallel_config, "get_cpu_count", lambda: 4)
    monkeypatch.setattr(parallel_config, "reset_global_config", lambda: None)
    monkeypatch.setattr(extraction, "_get_extraction_mp_context", inprocess_mp_context)
    monkeypatch.setattr(extraction, "_frozen_resolver_pool_config", lambda: None)
    monkeypatch.setattr("easyicu.api.keep_cache", lambda **_: nullcontext())
    monkeypatch.setenv("EASYICU_DUCKDB_TEMP_DIR", str(tmp_path))
    for key in ("EASYICU_PARALLEL_MAX_WORKERS", "EASYICU_ARROW_THREADS", "EASYICU_DUCKDB_THREADS",
                "EASYICU_WIDE_COLUMN_BATCH_SIZE", "EASYICU_OVERRIDE_MEMORY_GB",
                "EASYICU_RESOURCE_BUDGET_MB", "EASYICU_CACHE_BUDGET_MB",
                "EASYICU_DUCKDB_MEMORY_LIMIT", "EASYICU_DATA_PATH", "EASYICU_FORCE_INPROCESS_BATCH"):
        monkeypatch.delenv(key, raising=False)

    def finish_module(_name, _concepts, _db, _source, _ids, _size, output, **_):
        (Path(output) / "_manifest.json").write_text('{"saved": {}, "errors": []}')

    monkeypatch.setattr(extraction, "_run_module_extraction", finish_module)
    monkeypatch.setattr(extraction, "_join_extraction_worker", lambda *_: (False, {}))
    memory = memory_manager.EffectiveMemoryInfo(
        32768, 16384, budget_mb / 0.75, budget_mb, "cgroup_v2",
    )
    monkeypatch.setattr(memory_manager, "get_effective_memory_info", lambda: memory)
    kwargs = dict(
        database="eicu", data_path=tmp_path, native_export_v2=False,
        modules=[module], patient_ids={"patientunitstayid": range(2000)}, verbose=False,
    )

    def execute(output, **options):
        with monkeypatch.context() as patch:
            patch.setattr(os, "environ", os.environ.copy())
            return extraction.extract_database(**kwargs, output_dir=tmp_path / output, **options)

    explicit = execute("explicit", resource_budget_mb=budget_mb)
    # The first pilot scales with the stop bound and is capped at the pilot size.
    assert explicit["module_resource_plans"][module]["batch_size"] == planned
    guard = explicit["rss_guard"][module]
    assert guard["threshold_mb"] == budget_mb * 0.84
    assert guard["resource_execution_limits"]["duckdb_threads"] == threads
    assert guard["resource_execution_limits"]["parallel_max_workers"] == 1
    assert guard["resource_execution_limits"]["duckdb_memory_limit_mb"] == 2048
    default = execute("default")
    assert default["resource_budget"]["source"] == "detected_default"
    for field in ("resource_plan", "module_resource_plans", "rss_guard", "resource_execution_limits"):
        assert json.dumps(default[field]) == json.dumps(explicit[field])
