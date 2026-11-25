"""Resource planning and retry receipts without database fixtures."""

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest

from easyicu.api import extraction as api
from easyicu.storage_layout import SCAN_FALLBACK_LOG_ENV


COHORT = 200_850
MODULE = "sofa2_score"


@pytest.mark.parametrize("budget", [8192, 9216, 12288])
def test_full_eicu_score_starts_inside_rss_target(budget):
    plan = api.plan_extraction_resources("eicu", [MODULE], COHORT, available_memory_mb=budget)
    assert plan.mode == "patient_batches"
    assert 1 <= plan.batch_size < 12_500
    assert plan.to_dict()["planned_peak_rss_mb"] <= 0.80 * budget
    assert api._stop_bound_execution("eicu", (MODULE,), COHORT, budget)


def test_full_eicu_score_refuses_budget_below_modelled_floor(tmp_path, monkeypatch):
    with pytest.raises(api.ExtractionResourceBudgetExceeded) as caught:
        api.plan_extraction_resources("eicu", [MODULE], COHORT, available_memory_mb=2048)
    assert caught.value.reason_code == "resource_budget_rss_plan_below_floor"
    assert caught.value.rss_guard["planned_peak_rss_mb"] > caught.value.rss_guard["target_mb"]
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv(SCAN_FALLBACK_LOG_ENV, str(tmp_path / "outer.jsonl"))
    with pytest.raises(api.ExtractionResourceBudgetExceeded):
        api.extract_database(
            "eicu", data_path=tmp_path, output_dir=tmp_path / "out", modules=[MODULE],
            patient_ids={"patientunitstayid": range(COHORT)}, resource_budget_mb=2048,
            native_export_v2=False, verbose=False,
        )
    assert os.environ[SCAN_FALLBACK_LOG_ENV] == str(tmp_path / "outer.jsonl")
    assert not list(tmp_path.glob("easyicu_scan_fallbacks_*"))


def test_rss_envelope_does_not_change_other_module_plan_bytes(monkeypatch):
    other = "synthetic_ordinal_score"
    measured = dict(api._MEASURED_BATCH_PROFILES["eicu"][MODULE])
    monkeypatch.setitem(api._MEASURED_BATCH_PROFILES["eicu"], other, measured)
    for budget in (8192, 12288):
        for requested_batch in (None, 18_000):
            explicit = requested_batch is not None
            baseline = {
                "mode": "patient_batches",
                "reason_code": "explicit_batch_size" if explicit else "measured_profile_fastest_safe_batch",
                "batch_size": requested_batch if explicit else 25_000,
                "available_memory_mb": float(budget),
                "required_available_memory_mb": None if explicit else 3871.7,
                "measured_peak_rss_mb": None if explicit else 3519.7,
                "modules": [other],
                "advisory": None,
                "advisory_zh": None,
            }
            plans = api.plan_module_extraction_resources(
                "eicu", [MODULE, other], COHORT, requested_batch, available_memory_mb=budget,
            )
            assert json.dumps(plans[other].to_dict()).encode() == json.dumps(baseline).encode()
            if not explicit:
                assert plans[MODULE].batch_size < plans[other].batch_size


OBSERVATION = {
    "process_tree_rss_mb": 7200.0,
    "process_tree_peak_rss_mb": 7200.0,
    "projected_rss_mb": 7300.0,
    "parent_rss_mb": 200.0,
    "worker_tree_rss_mb": 7000.0,
}


@pytest.mark.parametrize("entry_point", ["database", "publication"])
def test_downgrade_receipt_preserves_attempt_evidence(entry_point, tmp_path, monkeypatch):
    module = "synthetic_signal"
    monkeypatch.setitem(api.EXTRACT_MODULES, module, ["synthetic_measure"])
    monkeypatch.setenv("EASYICU_DUCKDB_TEMP_DIR", str(tmp_path))
    decisions = iter([(True, OBSERVATION), (False, {"process_tree_peak_rss_mb": 4000.0})])
    monkeypatch.setattr(api, "_join_extraction_worker", lambda *args, **kw: next(decisions))

    class Process:
        exitcode = 0

        def __init__(self, *, target, args, daemon):
            self.target = target
            self.args = args

        def start(self):
            if entry_point == "database":
                directory = Path(self.args[6]) / module
                directory.mkdir()
                (directory / "_manifest.json").write_text('{"saved": {}, "errors": []}')
            else:
                import pickle

                with (self.args[2] / "result.pickle").open("wb") as handle:
                    pickle.dump((True, None), handle)

        def close(self):
            pass

    monkeypatch.setattr(api, "_get_extraction_mp_context", lambda _: SimpleNamespace(Process=Process))
    if entry_point == "database":
        result = api.extract_database(
            "eicu", data_path=tmp_path, output_dir=tmp_path / "out", modules=[module],
            patient_ids={"patientunitstayid": range(40)}, resource_budget_mb=8192,
            native_export_v2=False, group_modules=False, verbose=False,
        )
        receipt = result["rss_guard"][module]
    else:
        _, receipt = api.run_guarded_extraction(
            None, database="eicu", module=module, cohort_size=40, batch_size=40,
            budget=SimpleNamespace(budget_mb=8192), data_path=tmp_path, publish=lambda *_: None,
        )

    event, = receipt["downgrades"]
    assert (event["previous_batch_size"], event["retry_batch_size"]) == (40, 20)
    assert event["reason_code"] == "resource_budget_rss_downgrade"
    assert event["threshold_mb"] == receipt["threshold_mb"]
    assert {field: event[field] for field in OBSERVATION} == OBSERVATION
    assert event["observation"] == OBSERVATION
