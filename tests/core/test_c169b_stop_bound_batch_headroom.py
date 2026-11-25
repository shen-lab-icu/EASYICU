"""Plan and dispatch stop-bound batches using aggregate memory evidence."""

from inspect import signature
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from easyicu.api import extraction as api


def test_unprofiled_stop_bound_pilot_uses_conservative_default(monkeypatch):
    module = "synthetic_signal"
    cohort = 20_000
    budget = 8_192
    monkeypatch.setattr(api, "_EICU_RSS_STOP_COHORT_MIN", cohort)
    monkeypatch.setitem(api._EICU_ONESHOT_RSS_STOP_GIB, module, 8.0)

    plan = api.plan_extraction_resources("eicu", [module], cohort, available_memory_mb=budget)

    target = budget * 0.80
    reserve = 2_048
    rss_per_stay = 10 * 0.15
    assert plan.batch_size == int((target - reserve) / rss_per_stay)
    assert plan.planned_peak_rss_mb == pytest.approx(reserve + rss_per_stay * plan.batch_size)
    assert plan.planned_peak_rss_mb <= target < plan.planned_peak_rss_mb + rss_per_stay


class DispatchCaptured(Exception):
    """End extraction before any worker starts."""


def test_stop_bound_dispatch_uses_mimic_iv_module_measurement(monkeypatch, tmp_path):
    module = "synthetic_signal"
    budget = 8_192
    cohort = 30_000
    peak = 7_000.0
    monkeypatch.setitem(api.EXTRACT_MODULES, module, ["synthetic_measure"])
    monkeypatch.setitem(api._MEASURED_ONESHOT_PROFILES["miiv"], module, {
        "cohort_stays": cohort, "peak_rss_mb": peak,
    })
    ordinary = api.plan_extraction_resources("miiv", [module], cohort, available_memory_mb=budget)
    assert ordinary.batch_size == cohort

    plan = api.plan_extraction_resources(
        "MIMIC-IV", [module], cohort, available_memory_mb=budget, stop_bound=True,
    )
    rss_per_stay = peak / cohort
    target = 0.80 * budget
    assert plan.batch_size == int((target - 2_048) / rss_per_stay)
    assert plan.planned_peak_rss_mb == pytest.approx(2_048 + plan.batch_size * rss_per_stay)
    assert plan.planned_peak_rss_mb <= target

    process = Mock(side_effect=DispatchCaptured)
    monkeypatch.setattr(api, "_get_extraction_mp_context", lambda _: SimpleNamespace(Process=process))
    monkeypatch.setenv("EASYICU_DUCKDB_TEMP_DIR", str(tmp_path))
    with pytest.raises(DispatchCaptured):
        api.extract_database(
            "miiv", data_path=tmp_path, output_dir=tmp_path / "output",
            modules=[module], patient_ids=list(range(cohort)), resource_budget_mb=budget,
            stop_bound=True, native_export_v2=False, verbose=False,
        )
    worker = process.call_args.kwargs
    dispatched = signature(worker["target"]).bind(*worker["args"], **worker["kwargs"]).arguments
    assert dispatched["batch_size"] == plan.batch_size
    assert dispatched["stop_bound"] is True


@pytest.mark.parametrize(("budget", "expected_batch"), [
    (8_192, 5_244), (12_288, 9_059), (16_384, 12_500),
])
def test_eicu_sofa2_keeps_c169_batch_sizes_at_stop_bound_budgets(budget, expected_batch):
    cohort = 200_850
    module = "sofa2_score"
    automatic = api.plan_extraction_resources("eicu", [module], cohort, available_memory_mb=budget)
    capped = api.plan_extraction_resources(
        "eicu", [module], cohort, requested_batch_size=cohort, available_memory_mb=budget,
    )

    assert automatic.batch_size == capped.batch_size == expected_batch
    assert automatic.planned_peak_rss_mb == capped.planned_peak_rss_mb
    assert capped.planned_peak_rss_mb <= 0.80 * budget
