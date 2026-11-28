"""Regression fixtures for urine coverage, retained gaps and timed weights."""

import numpy as np
import pandas as pd
import pytest

from easyicu.callbacks import _urine_window_avg
from easyicu.scores.urine_windows import assess_urine_windows
from tests.support.urine_raw_source import _load, _source, _stays, _urine_source

WINDOWS = (6, 12, 24)
RATES = [f"uo_{hours}h" for hours in WINDOWS]
COVERAGE = [f"{rate}_covered_h" for rate in RATES]
DAILY = ["urine24", "urine24_est", "urine24_covered_h", "urine24_observed_ml"]


def test_collection_coverage_is_independent_of_other_stays(tmp_path):
    origin = pd.Timestamp("2180-02-01")
    ids = [1, 2, 3, 4]
    stays = pd.concat([_stays("miiv", origin).replace(1, stay) for stay in ids])
    urine = pd.DataFrame(
        {
            "stay_id": np.repeat(ids, 14),
            "subject_id": np.repeat(ids, 14),
            "hadm_id": np.repeat(ids, 14),
            "charttime": origin
            + pd.to_timedelta(np.tile(range(14), len(ids)), unit="h"),
            "itemid": 226559,
            "value": 120.0,
            "valueuom": "mL",
        }
    )
    weight = stays.loc[stays.stay_id.isin([1, 4]), ["stay_id", "subject_id", "hadm_id"]]
    weight = weight.assign(
        charttime=origin, itemid=226512, valuenum=60.0, value="60", valueuom="kg"
    )
    source = _source(
        tmp_path, "miiv", icustays=stays, outputevents=urine, chartevents=weight
    )
    names = [*COVERAGE, *RATES, *DAILY]
    mixed = _load(source, names)
    for stay in ids:
        single = _load(source, names, patient_ids=[stay])
        for name in names:
            expected = mixed[name].data.loc[lambda df: df.stay_id.eq(stay)]
            pd.testing.assert_frame_equal(
                single[name].data.reset_index(drop=True),
                expected.reset_index(drop=True),
                obj=name,
            )
        for name in COVERAGE:
            assert single[name].data[name].gt(0).any()
        for name in RATES:
            assert single[name].data[name].notna().any() == (stay in (1, 4))


def test_discarded_bucket_cannot_bridge_retained_raw_gap(tmp_path):
    stamps = np.r_[0.125, np.arange(12, 25) + 0.25]
    amounts = np.full(len(stamps), 120.0)
    clean = _urine_source(tmp_path / "clean", "miiv", stamps, amounts)
    dirty = _urine_source(
        tmp_path / "dirty",
        "miiv",
        np.insert(stamps, 1, 6.125),
        np.insert(amounts, 1, 6000),
    )
    names = [*COVERAGE, *RATES, *DAILY, "urine"]
    left, right = (_load(source, names) for source in (clean, dirty))
    for name in names:
        pd.testing.assert_frame_equal(
            right[name].data.reset_index(drop=True),
            left[name].data.reset_index(drop=True),
            obj=name,
        )
    for name in [*COVERAGE, "urine24_covered_h"]:
        assert right[name].data.loc[lambda df: df.charttime.eq(12), name].item() == 0
    for name in [*RATES, "urine24_observed_ml"]:
        assert right[name].data.loc[lambda df: df.charttime.eq(12), name].isna().item()
    assert (
        right["urine24"]
        .data.loc[lambda df: df.charttime.eq(24), "urine24"]
        .isna()
        .item()
    )
    assert (
        right["urine24_est"]
        .data.loc[lambda df: df.charttime.eq(18), "urine24_est"]
        .isna()
        .item()
    )


def test_timed_weight_rejoined_at_each_output_anchor():
    urine = pd.DataFrame({"stay_id": 1, "charttime": range(7), "urine": 120.0})
    weights = pd.DataFrame(
        {"stay_id": 1, "starttime": [1, 4], "endtime": [4, 6], "weight": [60.0, 120.0]}
    )
    hour = pd.Timedelta(hours=1)
    result = _urine_window_avg(urine, weights, 6, 3, hour).set_index("charttime")
    assert result.loc[[2, 3, 4, 5], "uo_6h"].tolist() == pytest.approx([2, 2, 1, 1])
    assert result.loc[[0, 1, 6], "uo_6h"].isna().all()
    assert result.loc[6, "uo_6h_covered_h"] == 6
    evidence = assess_urine_windows(
        urine, weights, id_columns=["stay_id"], time_column="charttime", interval=hour
    ).set_index("charttime")
    assert evidence.loc[5, "uo_6h_assessment_rate"] == pytest.approx(1)
    assert pd.isna(evidence.loc[6, "uo_6h_assessment_rate"])
