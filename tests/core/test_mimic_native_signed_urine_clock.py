"""Protect MIMIC-III signed netting on the projected PostgreSQL source schema."""

import pandas as pd
import pytest

from easyicu.api import load_concepts


@pytest.mark.parametrize("hourly", [False, True], ids=["native", "default-hourly"])
@pytest.mark.parametrize("epoch_clock", [False, True], ids=["datetime", "epoch-us"])
def test_mimic_native_signed_urine_clock(tmp_path, hourly, epoch_clock):
    origin = pd.Timestamp("2180-01-01 00:15:30")
    stays = pd.DataFrame(
        {
            "icustay_id": [1],
            "hadm_id": [1],
            "subject_id": [1],
            "dbsource": ["metavision"],
            "intime": [origin],
            "outtime": [origin + pd.Timedelta(days=2)],
            "los": [2.0],
        }
    )
    stays.to_parquet(tmp_path / "icustays.parquet", index=False)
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
    events.to_parquet(tmp_path / "outputevents.parquet", index=False)
    result = load_concepts(
        ["urine"],
        database="mimic",
        data_path=tmp_path,
        merge=False,
        r_compatible=False,
        parallel_workers=1,
        concept_workers=1,
        **({} if hourly else {"interval": None}),
    )["urine"]
    frame = result if isinstance(result, pd.DataFrame) else result.data
    assert frame.urine.tolist() == ([190.0] if hourly else [70.0, 40.0, 80.0])
    assert frame.charttime.tolist() == pytest.approx(
        [0.0] if hourly else [5 / 60, 5 / 60, 31 / 60]
    )
