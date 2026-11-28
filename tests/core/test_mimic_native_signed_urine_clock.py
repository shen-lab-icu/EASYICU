"""Protect MIMIC-III signed netting on the projected PostgreSQL source schema."""

import pandas as pd
import pytest

from easyicu.api import load_concepts


def write_stay(tmp_path, origin):
    pd.DataFrame(
        {
            "icustay_id": [1],
            "hadm_id": [1],
            "subject_id": [1],
            "dbsource": ["metavision"],
            "intime": [origin],
            "outtime": [origin + pd.Timedelta(days=2)],
            "los": [2.0],
        }
    ).to_parquet(tmp_path / "icustays.parquet", index=False)


@pytest.mark.parametrize("hourly", [False, True], ids=["native", "default-hourly"])
@pytest.mark.parametrize("epoch_clock", [False, True], ids=["datetime", "epoch-us"])
def test_mimic_native_signed_urine_clock(tmp_path, hourly, epoch_clock):
    origin = pd.Timestamp("2180-01-01 00:15:30")
    write_stay(tmp_path, origin)
    events = pd.DataFrame(
        {
            "itemid": [227489, 227488, 226559, 226559],
            "value": [100.0, 30.0, 40.0, 80.0],
            "charttime": origin + pd.to_timedelta([310, 310, 330, 1880], unit="s"),
        }
    ).assign(icustay_id=1, hadm_id=1, subject_id=1, iserror=0.0, valueuom="mL")
    events["row_id"] = range(len(events))
    events["storetime"] = events.charttime + pd.Timedelta(minutes=1)
    for column in ("charttime", "storetime"):
        events[column] = events[column].astype("datetime64[us]")
    if epoch_clock:
        events["charttime"] = events.charttime.astype("int64").astype(float)
        events = events.drop(columns="storetime")
    frame = load_projected_urine(tmp_path, events, hourly=hourly)
    assert frame.urine.tolist() == ([190.0] if hourly else [70.0, 40.0, 80.0])
    assert frame.charttime.tolist() == pytest.approx(
        [0.0] if hourly else [5 / 60, 5 / 60, 31 / 60]
    )


def load_projected_urine(tmp_path, events, *, hourly=False, availability_sink=None):
    events.to_parquet(tmp_path / "outputevents.parquet", index=False)
    result = load_concepts(
        ["urine"],
        database="mimic",
        data_path=tmp_path,
        merge=False,
        r_compatible=False,
        parallel_workers=1,
        concept_workers=1,
        availability_sink=availability_sink,
        **({} if hourly else {"interval": None}),
    )["urine"]
    return result if isinstance(result, pd.DataFrame) else result.data


def test_mixed_strings_net_only_equal_instants(tmp_path):
    origin = pd.Timestamp("2178-06-02 02:31:21.123457")
    write_stay(tmp_path, origin)
    elapsed_us = [137_125_000, 137_125_000, 141_375_000, 148_375_000]
    hour_us = 3_600_000_000
    stamps = origin + pd.to_timedelta(elapsed_us, unit="us")
    events = pd.DataFrame(
        {
            "itemid": [227489, 227488, 226559, 226559, 226559, 227488],
            "value": [170.0, 20.0, 60.0, 70.0, 400.0, 300.0],
            "charttime": [
                stamps[0].isoformat(),
                str(stamps[1].value // 1_000),
                stamps[2].isoformat(),
                str(elapsed_us[3] / hour_us),
                "inf",
                None,
            ],
            "storetime": [pd.NaT] * 4 + [stamps[0]] * 2,
        }
    )
    events = events.assign(
        icustay_id=1, hadm_id=1, subject_id=1, iserror=0.0, valueuom="mL"
    )
    availability = {}
    frame = load_projected_urine(tmp_path, events, availability_sink=availability)
    assert frame.urine.tolist() == [150.0, 60.0, 70.0]
    assert frame.charttime.tolist() == pytest.approx([2 / 60] * 3)
    assert frame._urine_available_at.tolist() == pytest.approx(
        [elapsed_us[index] / hour_us for index in (0, 2, 3)]
    )
    assert (
        availability["urine"].note == "Excluded 2 urine rows with unparseable clocks."
    )
