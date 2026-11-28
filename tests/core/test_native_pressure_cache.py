"""Public unbinned pressure requests are independent of batch order."""

from itertools import permutations

import pandas as pd
import pytest

from easyicu.api import load_concepts

ADMISSION = pd.Timestamp("2181-01-01 00:08:03")
DSI = "diastolic_shock_index"
PP = "pulse_pressure"


def write_fixture(path, rows):
    events = pd.DataFrame(rows, columns=["seconds", "itemid", "valuenum"])
    events["charttime"] = ADMISSION + pd.to_timedelta(events.pop("seconds"), unit="s")
    events["storetime"] = events.charttime
    events["value"] = events.valuenum.astype(str)
    events["valueuom"] = events.itemid.map({220045: "bpm"}).fillna("mmHg")
    events = events.assign(stay_id=1, subject_id=101, hadm_id=201)
    (path / "chartevents").mkdir()
    events.to_parquet(path / "chartevents" / "part.parquet", index=False)
    events[["stay_id", "subject_id", "hadm_id"]].drop_duplicates().assign(
        intime=ADMISSION, outtime=ADMISSION + pd.Timedelta(hours=24)
    ).to_parquet(path / "icustays.parquet", index=False)


def load(path, concepts, aligned):
    return load_concepts(
        concepts,
        database="miiv",
        data_path=path,
        interval=None,
        aggregate=False,
        align_to_admission=aligned,
        merge=False,
        r_compatible=False,
        concept_workers=1,
        parallel_workers=1,
    )


def assert_batch_matches(path, order, aligned, isolated):
    batch = load(path, list(order), aligned)
    for name in order:
        pd.testing.assert_frame_equal(batch[name].data, isolated[name].data)
        assert batch[name].unit_column == isolated[name].unit_column


@pytest.mark.parametrize("aligned", [True, False], ids=["aligned", "absolute"])
@pytest.mark.parametrize(
    "order", [*permutations((DSI, PP)), *permutations((DSI, PP, "dbp"))]
)
def test_batch_matches_single_request(tmp_path, aligned, order):
    write_fixture(
        tmp_path,
        [
            (305, 220045, 110),
            (305, 220050, 120),
            (305, 225309, 140),
            (305, 220051, 55),
            (305, 225310, 75),
            (305, 220180, 95),
        ],
    )
    isolated = {name: load(tmp_path, name, aligned)[name] for name in order}
    assert isolated[DSI].data[DSI].tolist() == pytest.approx([2])
    assert isolated[PP].data[PP].tolist() == pytest.approx([65])
    assert_batch_matches(tmp_path, order, aligned, isolated)


@pytest.mark.parametrize("aligned", [True, False], ids=["aligned", "absolute"])
@pytest.mark.parametrize(
    "order", [("dbp", DSI), (DSI, "dbp")], ids=["raw-first", "ratio-first"]
)
def test_native_and_hourly_priority_do_not_share_cache(tmp_path, aligned, order):
    write_fixture(
        tmp_path,
        [
            (305, 220045, 90),
            (305, 220051, 60),
            (326, 220045, 100),
            (326, 220180, 80),
        ],
    )
    isolated = {name: load(tmp_path, name, aligned)[name] for name in order}
    assert isolated[DSI].data[DSI].tolist() == pytest.approx([1.5, 1.25])
    assert_batch_matches(tmp_path, order, aligned, isolated)
