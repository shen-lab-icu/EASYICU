"""Independent timed weight regression for equivalent identifier values."""

import numpy as np
import pandas as pd
import pytest

from easyicu.callbacks import _urine_window_avg
from easyicu.scores.urine_windows import assess_urine_windows
from easyicu.urine_weight_linkage import attach_urine_weights


@pytest.fixture
def timed_input():
    urine = pd.DataFrame(
        {
            "stay_id": np.ones(7, dtype=np.int64),
            "charttime": np.arange(7),
            "urine": 120.0,
        }
    )
    weights = pd.DataFrame(
        {
            "stay_id": np.ones(1, dtype=np.int32),
            "starttime": [0],
            "endtime": [7],
            "weight": [60.0],
        }
    )
    return urine, weights, pd.Timedelta(hours=1)


def test_descriptive_accepts_timed_weight_with_different_key_dtype(timed_input):
    urine, weights, hour = timed_input
    out = _urine_window_avg(urine, weights, 6, 3, hour)
    assert out.loc[out.charttime.eq(6), "uo_6h"].item() == pytest.approx(2)


def test_assessment_accepts_timed_weight_with_different_key_dtype(timed_input):
    urine, weights, hour = timed_input
    out = assess_urine_windows(
        urine, weights, id_columns=["stay_id"], time_column="charttime", interval=hour
    )
    assert out.loc[
        out.charttime.eq(6), "uo_6h_assessment_rate"
    ].item() == pytest.approx(2)


def test_single_entity_unkeyed_timed_weight_obeys_its_window(timed_input):
    urine, _, hour = timed_input
    weights = pd.DataFrame({"starttime": [2], "endtime": [6], "weight": [60.0]})
    descriptive = _urine_window_avg(urine, weights, 6, 3, hour).set_index("charttime")
    assessment = assess_urine_windows(
        urine, weights, id_columns=["stay_id"], time_column="charttime", interval=hour
    ).set_index("charttime")
    assert descriptive.loc[5, "uo_6h"] == pytest.approx(2)
    assert assessment.loc[5, "uo_6h_assessment_rate"] == pytest.approx(2)
    assert descriptive.loc[6, "uo_6h_covered_h"] == 6
    assert pd.isna(descriptive.loc[6, "uo_6h"])
    assert pd.isna(assessment.loc[6, "uo_6h_assessment_rate"])


def test_timed_weight_keys_preserve_adjacent_large_integers(timed_input):
    urine, weights, hour = timed_input
    stay = 2**53
    urine["stay_id"] = stay + 1
    weights = pd.concat([weights, weights], ignore_index=True)
    weights["stay_id"] = np.array([stay + 1, stay], dtype=np.uint64)
    weights["weight"] = [60.0, 120.0]
    out = _urine_window_avg(urine, weights, 6, 3, hour)
    assert out.loc[out.charttime.eq(6), "uo_6h"].item() == pytest.approx(2)


def test_singleton_timing_applies_only_to_the_proved_entity(timed_input):
    urine, _, _ = timed_input
    weights = pd.DataFrame(
        {"starttime": [2, 2], "endtime": [6, 7], "weight": [60.0, 0.0]}
    )
    attached = attach_urine_weights(urine, weights, ["stay_id"], "charttime")
    assert attached.weight.notna().tolist() == [
        False,
        False,
        True,
        True,
        True,
        True,
        False,
    ]

    urine.loc[0, "stay_id"] = 2
    attached = attach_urine_weights(urine, weights, ["stay_id"], "charttime")
    assert attached.weight.isna().all()
