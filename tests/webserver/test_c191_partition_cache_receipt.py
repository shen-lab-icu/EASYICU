from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu import api
from easyicu.api import concepts as concept_api, extraction
from easyicu.concept.catalog import CONCEPT_GROUPS_INTERNAL
from easyicu.runtime import memory_manager
from easyicu.webserver import dataio


@pytest.fixture
def append_partitions(tmp_path, monkeypatch):
    module = "invented_partition_metrics"
    source = tmp_path / "source"
    source.mkdir()
    cohort = list(range(30))
    plan = api.plan_extraction_resources
    cache_workers = []
    worker = None

    @contextmanager
    def keep_cache(**kwargs):
        cache_workers.append(worker)
        yield

    def load(concepts, *, patient_ids, **kwargs):
        ids = patient_ids["stay_id"]
        if concepts == ["los_icu"]:
            return pd.DataFrame({"stay_id": ids, "los_icu": 1.0})
        stats = getattr(memory_manager, "extraction_cache_stats", None)
        cache = stats.get() if stats is not None else None
        if cache is not None:
            cache.batches = 8  # Nested loader counters are independent of published partitions.
            cache.lookup("invented_source_table", hit=False)
        return pd.DataFrame({"stay_id": ids, "charttime": 0.0, "hr": 72.0})

    def guarded(operation, *, batch_size, publish, **kwargs):
        nonlocal worker
        with TemporaryDirectory(dir=tmp_path) as directory:
            # The first partition triggers an RSS downgrade. Remaining work
            # must use the smaller committed size for every partition.
            worker = True
            try:
                result = operation(5, Path(directory))
            finally:
                worker = None
            publish(Path(directory), result)
        return result, {"final_batch_size": 5, "downgrades": [{"reason": "rss"}] if batch_size > 5 else []}

    def planned(database, modules, total, **kwargs):
        return plan(database, modules, total, requested_batch_size=10, **kwargs)

    monkeypatch.setitem(CONCEPT_GROUPS_INTERNAL, module, ["hr"])
    monkeypatch.setattr(api, "get_all_patient_ids", lambda *a, **kw: (cohort, "stay_id"))
    monkeypatch.setattr(api, "load_concepts", load)
    monkeypatch.setattr(concept_api, "load_concepts", load)
    monkeypatch.setattr(api, "keep_cache", keep_cache)
    monkeypatch.setattr(extraction, "run_guarded_extraction", guarded)
    monkeypatch.setattr(api, "plan_extraction_resources", planned)
    monkeypatch.delenv("EASYICU_EXTRACTION_KEEP_CACHE", raising=False)

    def run():
        result = dataio.make_export_runner(
            str(source), "miiv", modules=[module], out_dir=str(tmp_path / "export"),
            include_feature_definitions=False,
        )(SimpleNamespace(emit=lambda event: None))
        return result, result["module_execution"][module], result["rss_guard"][module]

    return run, cache_workers


def test_execution_receipt_counts_committed_partitions(append_partitions):
    run, _ = append_partitions
    _, execution, guard = run()
    assert execution["planned_batches"] == guard["planned_partition_count"] == 3
    assert execution["executed_batches"] == guard["executed_partition_count"] == 6
    assert execution["keep_cache_by_source_table"] == {"invented_source_table": {"hits": 0, "misses": 6}}


@pytest.mark.parametrize("enabled", [False, True], ids=["default", "opt_in"])
def test_app_keep_cache_opt_in_is_scoped_to_guarded_workers(append_partitions, monkeypatch, enabled):
    run, cache_workers = append_partitions
    if enabled:
        monkeypatch.setenv("EASYICU_EXTRACTION_KEEP_CACHE", "1")
    result, _, guard = run()
    assert cache_workers == ([True] * guard["executed_partition_count"] if enabled else [])
    assert result["keep_cache"] is enabled


def test_embedded_app_loader_context_disables_retention_by_default(append_partitions, monkeypatch):
    run, _ = append_partitions
    retain_flags = []

    @contextmanager
    def keep_cache(**kwargs):
        retain_flags.append(kwargs.get("_retain_source_cache", True))
        yield

    monkeypatch.setattr(api, "keep_cache", keep_cache)
    monkeypatch.setattr(concept_api, "load_concepts", lambda *a, **kw: None)
    result, _, _ = run()
    assert retain_flags == [False]
    assert result["keep_cache"] is False
