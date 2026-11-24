"""The registered eICU score stop bounds the pilot and the caller-tree guard."""

import tempfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from easyicu.api import extraction as api
from easyicu.storage_layout import SCAN_FALLBACK_LOG_ENV


COHORT = 200_850


@pytest.mark.parametrize("budget_mb", [12_288, 8_192])
def test_eicu_other_scores_and_ventilator_plan_small_pilots(budget_mb):
    modules = ("ventilator", "other_scores")
    plans = api.plan_module_extraction_resources(
        "eicu", modules, COHORT, available_memory_mb=budget_mb,
    )
    for module in modules:
        assert plans[module].mode == "patient_batches"
        assert 0 < plans[module].batch_size < 12_550

    assert plans["other_scores"].one_shot_stop_lower_bound_mb == pytest.approx(10.98 * 1024)
    for database, cohort in (
        ("eicu", api._EICU_RSS_STOP_COHORT_MIN - 1),
        ("miiv", COHORT),
    ):
        plan = api.plan_extraction_resources(
            database, ["other_scores"], cohort, available_memory_mb=budget_mb,
        )
        assert plan.one_shot_stop_lower_bound_mb is None


class GuardReached(Exception):
    """End the synthetic run when the caller supplies its actual threshold."""


@pytest.mark.parametrize("budget_mb", [12_288, 8_192])
def test_eicu_other_scores_applies_the_stop_bound_guard(budget_mb, monkeypatch, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    join_worker = Mock(side_effect=GuardReached)
    process_context = SimpleNamespace(Process=lambda **_: SimpleNamespace(start=lambda: None))
    monkeypatch.setattr(api, "_get_extraction_mp_context", lambda _mp: process_context)
    monkeypatch.setattr(api, "_join_extraction_worker", join_worker)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("EASYICU_DUCKDB_TEMP_DIR", str(tmp_path))
    monkeypatch.delenv(SCAN_FALLBACK_LOG_ENV, raising=False)

    with pytest.raises(GuardReached):
        api.extract_database(
            "eicu", data_path=source, output_dir=tmp_path / "output",
            modules=["other_scores"], patient_ids={"patientunitstayid": range(COHORT)},
            resource_budget_mb=budget_mb, max_workers=4, native_export_v2=False,
            verbose=False,
        )

    _, threshold_mb = join_worker.call_args.args
    assert threshold_mb == pytest.approx(0.84 * budget_mb)
    if budget_mb == 12_288:
        assert threshold_mb + 453.3 < 11_160
