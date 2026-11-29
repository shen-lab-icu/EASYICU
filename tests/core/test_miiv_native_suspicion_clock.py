"""Public suspected-infection requests on synthetic MIMIC-IV events."""

import pandas as pd
import pytest

from easyicu.api import load_concepts


@pytest.mark.parametrize(
    ("request_options", "minutes"),
    [
        pytest.param({"interval": None, "aggregate": False}, [80, 95], id="native"),
        pytest.param({}, [60, 60], id="default-hourly"),
        pytest.param(
            {"interval": "2h", "aggregate": False}, [0, 0], id="supplied-grid"
        ),
    ],
)
def test_suspicion_uses_requested_clock(
    tmp_path, monkeypatch, request_options, minutes
):
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path / "state"))
    start = pd.Timestamp("2140-01-01")
    admissions = pd.DataFrame({"subject_id": [1, 2], "hadm_id": [10, 20]})
    admissions.assign(
        stay_id=[100, 200], intime=start, outtime=start + pd.Timedelta(days=1)
    ).to_parquet(tmp_path / "icustays.parquet", index=False)
    admissions.assign(
        admittime=start, dischtime=start + pd.Timedelta(days=1)
    ).to_parquet(tmp_path / "admissions.parquet", index=False)
    antibiotics = admissions.assign(
        stay_id=[100, 200],
        itemid=225798,
        starttime=start + pd.to_timedelta([80, 110], unit="min"),
        endtime=start + pd.Timedelta(hours=2),
        amount=100.0,
        rate=100.0,
        amountuom="mg",
        rateuom="mg/hour",
        statusdescription="FinishedRunning",
        linkorderid=[1, 2],
    )
    antibiotics.to_parquet(tmp_path / "inputevents.parquet", index=False)
    pd.DataFrame({"itemid": [225798], "label": ["Ceftriaxone"]}).to_parquet(
        tmp_path / "d_items.parquet", index=False
    )
    cultures = admissions.assign(
        chartdate=start,
        charttime=start + pd.to_timedelta([100, 95], unit="min"),
        org_itemid=[80002, 80002],
    )
    cultures.to_parquet(tmp_path / "microbiologyevents.parquet", index=False)

    frame = load_concepts(
        "susp_inf",
        database="miiv",
        data_path=tmp_path,
        merge=False,
        r_compatible=False,
        parallel_workers=1,
        concept_workers=1,
        **request_options,
    )["susp_inf"].data.sort_values("stay_id")

    assert frame.stay_id.tolist() == [100, 200]
    assert frame.susp_inf.tolist() == [True, True]
    assert frame.charttime.tolist() == pytest.approx([t / 60 for t in minutes])
