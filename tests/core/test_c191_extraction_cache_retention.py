from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from easyicu import api
from easyicu.api import extraction
from tests.support.inprocess_extraction import inprocess_mp_context
from tests.support.windows_laptop_demo import synthetic_demo_download


@pytest.mark.parametrize("enabled", [False, True], ids=["default", "opt_in"])
def test_module_worker_retains_source_cache_only_on_opt_in(tmp_path, monkeypatch, enabled):
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setenv("EASYICU_CACHE_BUDGET_MB", "32")
    if enabled:
        monkeypatch.setenv("EASYICU_EXTRACTION_KEEP_CACHE", "1")
    else:
        monkeypatch.delenv("EASYICU_EXTRACTION_KEEP_CACHE", raising=False)

    source = tmp_path / "source"
    synthetic_demo_download(SimpleNamespace(database="eicu_demo"), SimpleNamespace(raw=source), None)
    module = "invented_cache_probe"
    monkeypatch.setitem(extraction.EXTRACT_MODULES, module, ["hr"])
    monkeypatch.setattr(extraction, "_get_extraction_mp_context", inprocess_mp_context)
    monkeypatch.setattr(extraction, "_join_extraction_worker", lambda *a, **kw: (False, {}))
    monkeypatch.setattr(extraction, "_extract_worker_env_setup", lambda *a, **kw: None)
    cohort, retained = {"patientunitstayid": [101, 102]}, []

    def load_twice(_name, concepts, _database, _data_path, patient_ids, _size, output, *, loader, **kwargs):
        resolver = loader.concept_resolver
        for _ in range(2):
            resolver.load_concepts(
                concepts, loader.datasource, patient_ids=patient_ids,
                verbose=False, merge=False, r_compatible=False,
            )
            retained.append(bool(resolver._raw_concept_cache))
        (Path(output) / "_manifest.json").write_text('{"saved": {}, "errors": []}')

    monkeypatch.setattr(extraction, "_run_module_extraction", load_twice)
    api.clear_global_loader()
    try:
        result = extraction.extract_database(
            "eicu", source, tmp_path / "output", modules=[module], patient_ids=cohort,
            resource_budget_mb=4096, native_export_v2=False, verbose=False,
        )
    finally:
        api.clear_global_loader()

    assert retained == [enabled, enabled], "same-resolver source cache retained between calls"
    assert result["keep_cache"] is enabled
