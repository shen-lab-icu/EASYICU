from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from easyicu import api
from easyicu.api import concepts as concept_api
from easyicu.api import extraction
from easyicu.concept.catalog import CONCEPT_GROUPS_INTERNAL
from easyicu.runtime import memory_manager
from easyicu.webserver import dataio, settings
from easyicu.webserver.routes import jobs


@pytest.fixture
def app_request(tmp_path, monkeypatch):
    module = "synthetic_partition_metrics"
    cohort = list(range(20))
    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.setitem(CONCEPT_GROUPS_INTERNAL, module, ["hr"])
    monkeypatch.setitem(extraction.EXTRACT_MODULES, module, ["hr"])
    monkeypatch.setattr(api, "get_all_patient_ids", lambda *a, **kw: (cohort, "stay_id"))
    monkeypatch.setattr(settings, "load_settings", lambda: {})
    memory = memory_manager.EffectiveMemoryInfo(32768, 10240, 16384, 10240, "cgroup_v2")
    monkeypatch.setattr(memory_manager, "get_effective_memory_info", lambda: memory)
    return module, cohort, source


def test_app_resolved_plan_matches_explicit_api_budget(app_request, tmp_path, monkeypatch):
    module, cohort, source = app_request
    budget = memory_manager.resolve_extraction_memory_budget().budget_mb
    planner = extraction.plan_extraction_resources
    plans = []

    class PlanResolved(Exception):
        pass

    def capture_api(*args, **kwargs):
        plans.append(planner(*args, **kwargs).to_dict())
        raise PlanResolved

    monkeypatch.setattr(extraction, "plan_extraction_resources", capture_api)
    with pytest.raises(PlanResolved):
        extraction.extract_database(
            "miiv", source, tmp_path / "api", modules=[module], patient_ids=cohort,
            resource_budget_mb=budget, verbose=False,
        )
    monkeypatch.setattr(extraction, "plan_extraction_resources", planner)

    runners = []

    def submit(kind, runner):
        runners.append(runner)
        return SimpleNamespace(id="synthetic-job", kind=kind, status="queued")

    def capture_app(event):
        if event["type"] == "start":
            plans.append(event["resource_plan"])
            raise PlanResolved

    jobs.submit_extraction({"path": str(source), "database": "miiv", "modules": [module],
                            "out_dir": str(tmp_path / "web")}, submit=submit)
    with pytest.raises(PlanResolved):
        runners[0](SimpleNamespace(emit=capture_app))
    assert plans[1] == plans[0], "app and explicit API used different planner inputs"


@pytest.fixture
def partition_export(app_request, tmp_path, monkeypatch):
    module, cohort, source = app_request
    calls = []
    active_worker = False
    shrink = False
    attempts = 0
    plan = extraction.plan_extraction_resources

    def load(concepts, *, patient_ids, **kwargs):
        ids = list(patient_ids["stay_id"])
        calls.append((concepts[0], len(ids), active_worker))
        if concepts == ["los_icu"]:
            return pd.DataFrame({"stay_id": ids, "los_icu": 1.0})
        return pd.DataFrame({"stay_id": ids, "charttime": 0.0, "hr": 72.0})

    def keep_cache(**kwargs):
        from contextlib import nullcontext

        calls.append(("keep_cache", None, active_worker))
        return nullcontext()

    def guarded(operation, *, batch_size, publish, **kwargs):
        nonlocal active_worker, attempts
        from tempfile import TemporaryDirectory

        attempts += 1
        downgrade = shrink and attempts == 2
        size = batch_size // 2 if downgrade else batch_size
        with TemporaryDirectory(dir=tmp_path) as directory:
            active_worker = True
            try:
                result = operation(size, Path(directory))
            finally:
                active_worker = False
            publish(Path(directory), result)
        return result, {"final_batch_size": size, "downgrades": [{"reason": "rss"}] if downgrade else []}

    def planned(database, modules, total, requested_batch_size=None, **kwargs):
        return plan(database, modules, total, requested_batch_size or 10, **kwargs)

    monkeypatch.setattr(api, "load_concepts", load)
    monkeypatch.setattr(concept_api, "load_concepts", load)
    monkeypatch.setattr(api, "keep_cache", keep_cache)
    monkeypatch.setattr(extraction, "run_guarded_extraction", guarded)
    monkeypatch.setattr(api, "plan_extraction_resources", planned)
    monkeypatch.setattr(extraction, "plan_extraction_resources", planned)

    def run(export_format="parquet", *, retry=False):
        nonlocal shrink
        shrink = retry
        out = tmp_path / "export"
        messages = []
        result = dataio.make_export_runner(
            str(source), "miiv", modules=[module], out_dir=str(out),
            include_feature_definitions=False, export_format=export_format,
        )(SimpleNamespace(emit=messages.append))
        return out, result, messages

    return cohort, calls, run


def test_web_concepts_only_load_a_guarded_partition(partition_export):
    cohort, calls, run = partition_export
    out, result, messages = run()
    assert [(size, in_worker) for concept, size, in_worker in calls if concept == "hr"] == [
        (10, True), (10, True),
    ], "concept extraction escaped the planned partition"
    assert sum(event.get("phase") == "batch" for event in messages) == 2
    (entry,) = result["files"]
    assert pd.read_parquet(out / entry["file"])["stay_id"].tolist() == cohort


def test_web_downgrade_keeps_committed_partitions(partition_export):
    cohort, calls, run = partition_export
    out, result, _ = run("excel", retry=True)
    assert [(size, in_worker) for concept, size, in_worker in calls if concept == "hr"] == [
        (10, True), (5, True), (5, True),
    ], "an RSS downgrade must only resize the uncommitted partition"
    (entry,) = result["files"]
    assert pd.read_excel(out / entry["file"])["stay_id"].tolist() == cohort


def test_web_los_is_bounded_and_parent_does_not_open_loader(partition_export):
    cohort, calls, run = partition_export
    out, _, _ = run("csv")
    assert [(size, in_worker) for concept, size, in_worker in calls if concept == "los_icu"] == [
        (10, True), (10, True),
    ], "LOS must be resolved inside each guarded partition"
    assert not any(concept == "keep_cache" and not worker for concept, _, worker in calls)
    manifest = json.loads((out / "_manifest.json").read_text())
    assert manifest["time_window_authority"]["bounded_stays"] == len(cohort)
    (entry,) = manifest["files"]
    assert len(pd.read_csv(out / entry["file"])) == len(cohort)
