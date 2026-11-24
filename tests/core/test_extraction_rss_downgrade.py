"""Fixed-budget extraction retries whole attempts without changing their output keys."""

import builtins
from contextlib import nullcontext
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import pandas as pd
import pytest

import easyicu
from easyicu.api import extraction as api


STAY_KEY = "patientunitstayid"
STAYS = list(range(20))
MODULES = ["vitals", "sepsis_shared", "sofa2_score", "sepsis3_sofa2"]
BUDGET_MIB = 8192
_MODULE_GROUP_WORKER = api._extract_module_group_worker
_STREAM_BATCH_WORKER = api._write_isolated_stream_batch


def _load_synthetic_concepts(*, patient_ids, concepts, **kwargs):
    stay_hours = [(stay, float(hour)) for stay in patient_ids[STAY_KEY] for hour in range(8)]
    # A duplicate stay/hour must survive the parity check.
    if "hr" in concepts:
        stay_hours += [(stay, 2.0) for stay in patient_ids[STAY_KEY]]
    frame = pd.DataFrame(stay_hours, columns=[STAY_KEY, "charttime"])
    if "hr" in concepts:
        frame["hr"] = 80.0
    for concept in api._VITAL_STREAM_DERIVED_CONCEPTS:
        if concept in concepts:
            frame[concept] = 1.0
    if "susp_inf" in concepts:
        frame["susp_inf"] = frame.charttime == 5.0
    if "sofa2" in concepts:
        for component in api.SOFA2_COMPONENT_NAMES:
            frame[component] = 0.0
            frame[f"{component}_available"] = True
        frame["sofa2_resp"] = (frame.charttime >= 3.0) * 2.0
        frame["sofa2"] = frame["sofa2_resp"]
    return frame


def _synthetic_stream_worker(*args):
    # The stream batch starts its own interpreter inside the module group.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(easyicu, "load_concepts", _load_synthetic_concepts)
        _STREAM_BATCH_WORKER(*args)


def _synthetic_module_group_worker(*args, configure_worker):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(easyicu.api, "keep_cache", lambda **kwargs: nullcontext(None))
        patch.setattr(easyicu, "load_concepts", _load_synthetic_concepts)
        patch.setattr(api, "_write_isolated_stream_batch", _synthetic_stream_worker)
        if configure_worker is not None:
            configure_worker(patch)
        _MODULE_GROUP_WORKER(*args)


def _key_signature(path):
    keys = pd.read_parquet(path, columns=[STAY_KEY, "charttime"])
    encoded = sorted(json.dumps(key) for key in keys.itertuples(index=False, name=None))
    return len(keys), hashlib.sha256("\n".join(encoded).encode()).digest()


@pytest.fixture
def extraction(tmp_path, monkeypatch):
    attempts = tmp_path / "attempts"
    attempts.mkdir()
    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(attempts))
    monkeypatch.setenv("TMPDIR", str(attempts))
    monkeypatch.setenv("EASYICU_DUCKDB_TEMP_DIR", str(attempts))
    monkeypatch.setenv("EASYICU_MP_START_METHOD", "spawn")
    caller = os.getpid()
    read_snapshot = api._process_tree_snapshot

    def synthetic_snapshot(root_pid):
        if os.getpid() != caller or root_pid != caller:
            return read_snapshot(root_pid)
        tripped = any(attempts.glob("easyicu_grp_*/**/.trip"))
        return api._ProcessTreeSnapshot({caller: BUDGET_MIB if tripped else 100.0}, {})

    monkeypatch.setattr(api, "_process_tree_snapshot", synthetic_snapshot)
    monkeypatch.setattr(api, "_caller_cgroup_memory_sample", lambda: {})

    def run(name, modules=MODULES, *, configure_worker=None, **kwargs):
        monkeypatch.setattr(
            api, "_extract_module_group_worker",
            partial(_synthetic_module_group_worker, configure_worker=configure_worker),
        )
        output = tmp_path / name
        result = api.extract_database(
            "eicu", data_path=source, output_dir=output, modules=modules,
            patient_ids={STAY_KEY: STAYS}, resource_budget_mb=BUDGET_MIB,
            native_export_v2=False, group_modules=False, verbose=False, **kwargs,
        )
        return output, result

    return run, attempts


def _trip(output_dir):
    # Complete enough I/O to leave a misleading output if the parent collects it.
    output = Path(output_dir)
    (output / ".partial.parquet").write_bytes(b"incomplete")
    (output / ".trip").touch()
    time.sleep(0.4)


def _trip_large_batches(monkeypatch, descendant_completed):
    original_module = api._run_module_extraction
    original_special = api._run_special_extraction

    def guarded_module(module_name, concepts, database, data_path, ids, size, output, **kwargs):
        if module_name in {"vitals", "sofa2_score"} and size >= len(STAYS) // 2:
            if module_name == "vitals" and size == len(STAYS):
                with subprocess.Popen([
                    sys.executable, "-c",
                    "from pathlib import Path; import sys, time; time.sleep(0.25); Path(sys.argv[1]).touch()",
                    str(descendant_completed),
                ]) as descendant:
                    _trip(output)
                    descendant.wait()
            else:
                _trip(output)
        elif module_name == "sofa2_score" and Path(output).parent.name == "_produced":
            pytest.fail("Sepsis-3 must read the score output from the current run")
        return original_module(module_name, concepts, database, data_path, ids, size, output, **kwargs)

    def guarded_special(modules, database, data_path, ids, size, output, **kwargs):
        if size == len(STAYS):
            _trip(output)
        return original_special(modules, database, data_path, ids, size, output, **kwargs)

    monkeypatch.setattr(api, "_run_module_extraction", guarded_module)
    monkeypatch.setattr(api, "_run_special_extraction", guarded_special)


def test_guard_retries_wide_score_and_dependent_outputs(extraction):
    run, attempts = extraction
    baseline, _ = run("baseline")
    descendant_completed = attempts / "descendant-completed"
    output, result = run(
        "downgraded",
        configure_worker=partial(_trip_large_batches, descendant_completed=descendant_completed),
    )
    for module in ("vitals", "sofa2_score", "sepsis3_sofa2"):
        actual = _key_signature(output / f"{module}.parquet")
        assert actual[0] > 0 and actual == _key_signature(baseline / f"{module}.parquet")
        assert "rss_guard" in result["modules"][module]
        receipt = result["modules"][module]["rss_guard"]
        manifest = json.loads((output / f"{module}.manifest.json").read_text())
        assert manifest["rss_guard"] == receipt
        assert receipt["threshold_mb"] < 7440
        assert receipt["downgrades"][0]["reason_code"] == "resource_budget_rss_downgrade"
        assert receipt["downgrades"][0]["process_tree_peak_rss_mb"] == BUDGET_MIB
        sizes = [event["retry_batch_size"] for event in receipt["downgrades"]]
        assert sizes == ([10] if module == "sepsis3_sofa2" else [10, 5])
        assert receipt["planned_batch_count"] == receipt["executed_batch_count"] == len(STAYS) // sizes[-1]
    assert not list(attempts.glob("easyicu_grp_*"))
    assert not list(output.rglob("*.partial.parquet"))
    assert not descendant_completed.exists()


def _trip_every_batch(monkeypatch):
    def always_trips(module, concepts, database, data_path, ids, size, output, **kwargs):
        _trip(output)

    monkeypatch.setattr(api, "_run_module_extraction", always_trips)


@pytest.mark.parametrize("requested_size", [None, 4])
def test_guard_failure_is_typed_and_never_collects_partial(extraction, requested_size):
    run, attempts = extraction

    with pytest.raises(RuntimeError) as caught:
        run("failed", ["vitals"], batch_size=requested_size, configure_worker=_trip_every_batch)
    assert caught.value.reason_code == (
        "resource_budget_rss_floor_exhausted" if requested_size is None
        else "resource_budget_rss_explicit_batch"
    )
    receipt = caught.value.rss_guard
    assert receipt["executed_batch_count"] == 0
    assert caught.value.batch_size == (1 if requested_size is None else requested_size)
    assert not list(attempts.glob("easyicu_grp_*"))
    assert not list((attempts.parent / "failed").iterdir())


def _omit_selected_score(monkeypatch, recomputed):
    original = api._run_module_extraction

    def omit_score(module, *args, **kwargs):
        if module != "sofa2_score":
            return original(module, *args, **kwargs)
        if Path(args[-1]).parent.name == "_produced":
            recomputed.touch()

    monkeypatch.setattr(api, "_run_module_extraction", omit_score)


def test_sepsis_reports_missing_selected_score_as_a_typed_dependency(extraction):
    run, attempts = extraction
    recomputed = attempts / "recomputed"
    with pytest.raises(api.SpecialDependencyError) as caught:
        run(
            "missing", ["sepsis_shared", "sofa2_score", "sepsis3_sofa2"],
            configure_worker=partial(_omit_selected_score, recomputed=recomputed),
        )
    assert caught.value.reason_code == "sepsis_dependency_manifest_missing"
    assert caught.value.dependency_module == "sofa2_score"
    assert not recomputed.exists()


def test_sepsis_reports_missing_published_score_without_recomputing(extraction):
    run, attempts = extraction
    output = attempts.parent / "published"
    output.mkdir()
    (output / "sofa2_score.manifest.json").write_text(json.dumps({
        "module": "sofa2_score",
        "saved": {"sofa2_score": {"path": "missing.parquet"}},
        "errors": [],
    }))
    with pytest.raises(api.SpecialDependencyError) as caught:
        run("published", ["sepsis3_sofa2"])
    assert caught.value.reason_code == "sepsis_dependency_output_missing"
    assert caught.value.dependency_module == "sofa2_score"
    assert not (output / "sepsis3_sofa2.parquet").exists()


def test_eicu_over_budget_measurement_splits_even_a_small_cohort(monkeypatch):
    monkeypatch.setitem(api._MEASURED_ONESHOT_PROFILES, "eicu", {
        "synthetic_wide": {"cohort_stays": len(STAYS), "peak_rss_mb": 9000},
    })
    plan = api.plan_extraction_resources(
        "eicu", ["synthetic_wide"], len(STAYS), available_memory_mb=BUDGET_MIB,
    )
    assert plan.mode == "patient_batches" and plan.batch_size < len(STAYS)
    assert plan.reason_code == "measured_profile_insufficient_memory"


def test_eicu_full_cohort_rss_stop_supersedes_older_oneshot_profile(monkeypatch):
    module = "synthetic_wide"
    cohort = 200_850
    monkeypatch.setitem(api._MEASURED_ONESHOT_PROFILES, "eicu", {
        module: {"cohort_stays": cohort, "peak_rss_mb": 5300},
    })
    monkeypatch.setattr(api, "_EICU_ONESHOT_RSS_STOP_GIB", {module: 7.30}, raising=False)
    plan = api.plan_extraction_resources("eicu", [module], cohort, available_memory_mb=BUDGET_MIB)
    assert plan.mode == "patient_batches" and plan.batch_size < cohort
    assert plan.reason_code == "measured_profile_insufficient_memory"


@pytest.mark.skipif(os.name != "posix", reason="POSIX process snapshot fixture")
def test_rss_fallback_still_counts_descendants_without_psutil(monkeypatch, tmp_path):
    import_module = builtins.__import__

    def without_psutil(name, *args, **kwargs):
        if name == "psutil":
            raise ImportError(name)
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_psutil)
    monkeypatch.setattr(api, "_PROCFS_ROOT", tmp_path / "unavailable-procfs")
    monkeypatch.setattr(api.os, "getpid", lambda: 10)
    monkeypatch.setattr(
        subprocess, "check_output",
        lambda *args, **kwargs: "10 1 1024\n11 10 2048\n12 11 4096\n13 1 8192\n",
    )
    assert api._process_tree_rss_mb() == 7.0
