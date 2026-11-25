"""Exercise module and patient workers with invented eICU inputs."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import multiprocessing
from collections import Counter
from dataclasses import replace

import pytest

import easyicu.api as api
import easyicu.concept as concept
from easyicu.concept.catalog import CONCEPT_GROUPS_INTERNAL
from easyicu.runtime.memory_manager import resolve_extraction_memory_budget
from easyicu.webserver import dataio
from easyicu.webserver.demo_source_contracts import SOURCES
from tests.support.windows_laptop_demo import isolated_demo_paths, synthetic_demo_download


_BATCH_SIZE = 10
_BATCHES = 10
_FIRST_STAY = 100
_SHARED = {"rass", "gcs", "avpu", "ett_gcs", "egcs", "mgcs", "vgcs", "hr"}
_BASE_DIGESTS = {
    "ventilator.csv": "51f19d5825f77523b0f9437826f0e0876724f71f2d18643a4bb64901c5c638af",
    "other_scores.csv": "4038cbcf7a4d08de5713ce7da01b91b7e9b5ecc5b8a6a15dc8d397ebf3b2f670",
}


class _Job:
    def emit(self, _event):
        pass


def _source(root):
    demo = next(item for item in SOURCES if item.database == "eicu_demo")
    paths = isolated_demo_paths(root, demo)
    synthetic_demo_download(demo, paths, _Job())
    for name in (
        "patient", "vitalperiodic", "apachepatientresult", "nursecharting",
        "respiratorycharting", "diagnosis",
    ):
        path = paths.raw / f"{name}.csv"
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            columns = reader.fieldnames
            template = next(reader, None)
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for stay in range(_FIRST_STAY, _FIRST_STAY + _BATCH_SIZE * _BATCHES):
                if template is not None:
                    row = template.copy()
                    for key in (
                        "patientunitstayid", "patienthealthsystemstayid", "uniquepid",
                        "vitalperiodicid", "apachepatientresultsid",
                    ):
                        if key in row:
                            row[key] = stay
                    writer.writerow(row)
                elif name == "nursecharting":
                    for offset, (label, value) in enumerate((
                        ("Sedation Scale", "RASS"), ("Sedation Score", "-4"),
                        ("GCS Total", "12"), ("Eyes", "3"), ("Motor", "5"), ("Verbal", "4"),
                    )):
                        writer.writerow({
                            "nursingchartid": stay * 10 + offset, "patientunitstayid": stay,
                            "nursingchartoffset": 60, "nursingchartentryoffset": 60,
                            "nursingchartcelltypecat": "Scores",
                            "nursingchartcelltypevallabel": label, "nursingchartcelltypevalname": label,
                            "nursingchartvalue": value,
                        })
                elif name == "respiratorycharting":
                    writer.writerow({
                        "respchartid": stay, "patientunitstayid": stay, "respchartoffset": 60,
                        "respchartentryoffset": 60, "respcharttypecat": "respiratory",
                        "respchartvaluelabel": "PEEP", "respchartvalue": "7",
                    })
                elif name == "diagnosis":
                    writer.writerow({
                        "diagnosisid": stay, "patientunitstayid": stay, "diagnosisoffset": 30,
                        "diagnosisstring": "invented condition", "icd9code": "I10",
                    })
    return paths.raw


@pytest.fixture(scope="module")
def guarded_export(tmp_path_factory):
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("the test's cross-process instrumentation uses fork")
    root = tmp_path_factory.mktemp("export_cache")
    source = _source(root)
    out = root / "export"
    trace = root / "loads.csv"
    notes = root / "unmapped.log"
    load_one = concept.ConceptResolver._load_single_concept
    resource_plan = api.plan_extraction_resources

    def count_load(resolver, name, source, **kwargs):
        if name in _SHARED:
            ids = kwargs["patient_ids"]["patientunitstayid"]
            batch = (min(ids) - _FIRST_STAY) // _BATCH_SIZE
            with trace.open("a") as handle:
                handle.write(f"{name},{batch}\n")
        return load_one(resolver, name, source, **kwargs)

    def plan(*args, **kwargs):
        return replace(resource_plan(*args, **kwargs), mode="patient_batches", batch_size=_BATCH_SIZE)

    class UnmappedNotes(logging.Handler):
        def emit(self, record):
            if "Concept 'minute_vol_raw' has no data source configured" in record.getMessage():
                with notes.open("a") as handle:
                    handle.write("unmapped\n")

    handler = UnmappedNotes()
    with pytest.MonkeyPatch.context() as patch:
        # Keep the app's real module and nested patient workers. The small
        # cache models the contention from much larger production batches.
        patch.setenv("EASYICU_MP_START_METHOD", "fork")
        patch.setenv("EASYICU_FORCE_INPROCESS_BATCH", "1")
        patch.setattr(concept, "_resolve_cache_budget_bytes", lambda: 4500)
        patch.setattr(concept.ConceptResolver, "_load_single_concept", count_load)
        patch.setattr(api, "plan_extraction_resources", plan)
        patch.setitem(CONCEPT_GROUPS_INTERNAL, "synthetic_absence", ["minute_vol_raw", "peep"])
        logger = logging.getLogger(concept.__name__)
        patch.setattr(logger, "level", logging.INFO)
        logger.addHandler(handler)
        try:
            result = dataio.make_export_runner(
                str(source), "eicu", modules=["ventilator", "other_scores", "synthetic_absence"],
                out_dir=str(out), include_feature_definitions=False,
                memory_budget=resolve_extraction_memory_budget(9216),
            )(_Job())
        finally:
            logger.removeHandler(handler)
    return out, result, trace, notes


def test_guarded_batches_reuse_shared_inputs_and_unmapped_schema(guarded_export):
    _, _, trace, notes = guarded_export
    with trace.open() as handle:
        loads = Counter(tuple(row) for row in csv.reader(handle))
    assert set(loads) == {(name, str(batch)) for name in _SHARED for batch in range(_BATCHES)}
    assert max(loads.values()) == 1
    assert notes.read_text().splitlines() == ["unmapped"]


def test_shared_inputs_preserve_release_base_rows_and_bytes(guarded_export):
    out, result, _, _ = guarded_export
    entries = {entry["file"]: entry for entry in result["files"]}
    for name, digest in _BASE_DIGESTS.items():
        assert entries[name]["rows"] == _BATCH_SIZE * _BATCHES
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == entries[name]["sha256"] == digest
    # Confirm byte parity under actual cache hits in the guarded run.
    assert result.get("module_execution", {}).get("ventilator", {}).get(
        "keep_cache_by_source_table", {}
    ).get("respiratorycharting", {}).get("hits", 0) > 0


def test_module_execution_aggregates_live_outside_export_manifest(guarded_export):
    out, result, _, _ = guarded_export
    assert "module_execution" in result
    for module in ("ventilator", "other_scores", "synthetic_absence"):
        receipt = result["module_execution"][module]
        assert receipt["wall_seconds"] > 0
        assert receipt["planned_batches"] == receipt["executed_batches"] == _BATCHES
        assert receipt["keep_cache_by_source_table"]
        assert all(
            set(counts) == {"hits", "misses"}
            and all(isinstance(value, int) and value >= 0 for value in counts.values())
            for counts in receipt["keep_cache_by_source_table"].values()
        )
    assert "module_execution" not in json.loads((out / result["manifest"]).read_text())
