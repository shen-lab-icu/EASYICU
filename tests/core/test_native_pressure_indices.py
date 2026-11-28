"""The public unbinned pressure indices pair observations on their source clock."""

import pandas as pd
import pytest

from easyicu.api import load_concepts


@pytest.fixture
def pressure_events(tmp_path):
    admission = pd.Timestamp("2180-01-01 00:08:00")
    events = pd.DataFrame(
        [
            (5, 220045, 80),
            (5, 220045, 90),
            (5, 220045, 301),
            (5, 220052, 75),
            (5, 225312, 80),
            (5, 225312, 0),
            (5, 220181, 60),
            (5, 220051, 60),
            (5, 225310, 70),
            (5, 225310, 0),
            (5, 220180, 50),
            (5, 220050, 100),
            (5, 225309, 120),
            (5, 225309, 0),
            (5, 220179, 130),
            (40, 220045, 100),
            (40, 220181, 80),
            (40, 220180, 70),
            (40, 220179, 130),
            (50, 220051, 50),
            (50, 220052, 55),
        ],
        columns=["minute", "itemid", "valuenum"],
    )
    events["charttime"] = admission + pd.to_timedelta(events.pop("minute"), unit="m")
    events["storetime"] = events.charttime
    events["value"] = events.valuenum.astype(str)
    events["valueuom"] = events.itemid.map({220045: "bpm"}).fillna("mmHg")
    events = events.assign(stay_id=1, subject_id=101, hadm_id=201)
    (tmp_path / "chartevents").mkdir()
    events.to_parquet(tmp_path / "chartevents" / "part.parquet", index=False)
    stays = events[["stay_id", "subject_id", "hadm_id"]].drop_duplicates()
    stays.assign(
        intime=admission, outtime=admission + pd.Timedelta(hours=48)
    ).to_parquet(tmp_path / "icustays.parquet", index=False)
    return tmp_path, admission


@pytest.mark.parametrize("aligned", [True, False])
@pytest.mark.parametrize(
    ("concept", "minutes", "expected"),
    [
        ("diastolic_shock_index", [5, 40], [90 / 60, 100 / 70]),
        ("modified_shock_index", [5, 40], [90 / 75, 100 / 80]),
        ("pulse_pressure", [5, 40], [45, 60]),
        ("shock_index", [5, 40], [90 / 100, 100 / 130]),
    ],
)
def test_unbinned_pressure_indices(
    pressure_events, aligned, concept, minutes, expected
):
    path, admission = pressure_events
    result = load_concepts(
        concept,
        database="miiv",
        data_path=path,
        interval=None,
        aggregate=False,
        align_to_admission=aligned,
        merge=False,
        r_compatible=False,
        concept_workers=1,
        parallel_workers=1,
    )[concept].data
    result = result.sort_values("charttime")
    if aligned:
        assert result.charttime.tolist() == pytest.approx(
            [minute / 60 for minute in minutes]
        )
    else:
        assert (
            result.charttime.tolist()
            == (admission + pd.to_timedelta(minutes, unit="m")).tolist()
        )
    assert result[concept].tolist() == pytest.approx(expected)
