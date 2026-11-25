from __future__ import annotations

import csv
import hashlib
import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from easyicu.api import extraction
from easyicu.concept.catalog import CONCEPT_GROUPS_INTERNAL
from easyicu.runtime import memory_manager
from easyicu.webserver import dataio, settings
from easyicu.webserver.routes import jobs, system


class _Job:
    def emit(self, _event):
        pass


@pytest.fixture
def synthetic_demo(tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    (root / "patient.csv").write_text(
        "patientunitstayid,patienthealthsystemstayid,unitvisitnumber,unittype,age,gender,"
        "hospitaldischargestatus,unitdischargeoffset\n"
        "11,1,1,MICU,65,Female,Alive,1440\n"
        "12,2,1,MICU,70,Male,Alive,1440\n"
        "13,3,1,MICU,61,Female,Expired,1920\n"
    )
    return root


def test_app_default_runs_the_stop_bound_worker(synthetic_demo, tmp_path, monkeypatch):
    module = "invented_metrics"
    monkeypatch.setitem(CONCEPT_GROUPS_INTERNAL, module, ["age"])
    monkeypatch.setitem(extraction._EICU_ONESHOT_RSS_STOP_GIB, module, 8.0)
    monkeypatch.setattr(extraction, "_EICU_RSS_STOP_COHORT_MIN", 1)
    memory = memory_manager.EffectiveMemoryInfo(16384, 8192, 8192, 4096, "cgroup_v2")
    monkeypatch.setattr(memory_manager, "get_effective_memory_info", lambda: memory)
    out = tmp_path / "out"
    result = dataio.make_export_runner(
        str(synthetic_demo), "eicu", modules=[module], out_dir=str(out),
        include_feature_definitions=False,
    )(_Job())
    manifest = json.loads((out / "_manifest.json").read_text())
    assert manifest["resource_budget"]["source"] == "detected_default"
    assert manifest["resource_budget"]["budget_mb"] == 6144
    guard = manifest["rss_guard"][module]
    assert guard["threshold_mb"] == 6144 * 0.84
    assert guard["process_tree_peak_rss_mb"] > 0
    assert guard["resource_execution_limits"]["reason"].startswith("stop_bound_single_worker")
    assert result["rss_guard"][module] == guard


def test_app_demo_keeps_base_file_set_count_keys_and_table_bytes(synthetic_demo, tmp_path, monkeypatch):
    memory = memory_manager.EffectiveMemoryInfo(32768, 16384, 32768, 16384, "host")
    monkeypatch.setattr(memory_manager, "get_effective_memory_info", lambda: memory)
    out = tmp_path / "out"
    dataio.make_export_runner(
        str(synthetic_demo), "eicu_demo", modules=["demographics"],
        concepts={"demographics": ["age"]}, out_dir=str(out), include_feature_definitions=False,
    )(_Job())
    manifest = json.loads((out / "_manifest.json").read_text())
    assert manifest["rss_guard"]["demographics"]["guard_code"] == "resource_budget_rss_monitored"
    assert sorted(member.name for member in out.iterdir()) == [
        "README.md", "_manifest.json",
        "column_metadata.sha256-2c04eb8be6a502edf6f641952a9ae3e0a35105db4f9ac2b9cfe5ca1c33b320cb.json",
        "demographics.csv",
    ]
    rows = manifest["files"][0]
    assert rows["rows"] == 3
    assert rows["sha256"] == "8c68c07ce8c45f89c98d20ddb90af7423c4238862f14f632d590f03b581587e7"
    keys = hashlib.sha256()
    with (out / "demographics.csv").open() as handle:
        for row in csv.DictReader(handle):
            keys.update((row["patientunitstayid"] + "\n").encode())
    assert keys.hexdigest() == "842bd935f5e328b60654832a51ec7ce68f533b1a70adb65fb15015d50a36278e"


def test_settings_round_trip_confirms_over_limit_and_reaches_extraction(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "_CONFIG_PATH", tmp_path / "settings.json")
    memory = memory_manager.EffectiveMemoryInfo(16384, 8192, 12288, 8192, "cgroup_v2")
    monkeypatch.setattr(memory_manager, "get_effective_memory_info", lambda: memory)
    budget_key = "extraction_memory_budget_mb"
    assert system.get_settings()[budget_key] is None
    detected = system.get_settings()["extraction_memory_budget_default"]
    assert (detected["budget_mb"], detected["source"]) == (9216, "detected_default")
    for invalid in (True, 0, -1, "inf", "nan", "abc"):
        with pytest.raises(HTTPException) as error:
            system.post_settings({budget_key: invalid})
        assert error.value.detail["rejected"][0]["code"] == "invalid_value"
    with pytest.raises(HTTPException) as error:
        system.post_settings({budget_key: 13000})
    assert error.value.detail["rejected"][0]["code"] == "memory_budget_confirmation_required"
    assert system.get_settings()[budget_key] is None

    assert system.post_settings({
        budget_key: 13000, "extraction_memory_budget_confirmed_mb": 13000,
    })[budget_key] == 13000
    assert system.get_settings()[budget_key] == 13000
    used = []
    monkeypatch.setattr(dataio, "make_export_runner", lambda **kw: used.append(kw["memory_budget"]))
    jobs.submit_extraction({"path": str(tmp_path), "database": "eicu"},
                           submit=lambda *_: SimpleNamespace(id="synthetic-job", kind="extract", status="queued"))
    assert used[0].to_manifest_dict()["source"] == "user_setting"
    assert used[0].budget_mb == 13000
    assert system.post_settings({budget_key: ""})[budget_key] is None
