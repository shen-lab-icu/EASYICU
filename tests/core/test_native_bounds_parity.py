import pandas as pd
import pytest

from easyicu.concept import ConceptResolver
from easyicu.concept.loader import load_dictionary
from easyicu.concept.schema import ConceptDictionary
from easyicu.config import load_src_cfg
from easyicu.datasource import ICUDataSource


@pytest.fixture
def bounded_source(tmp_path):
    origin = pd.Timestamp("2000-01-01 00:45")
    pd.DataFrame(
        [(1, 2, 3, origin, origin + pd.Timedelta(hours=8))],
        columns=["stay_id", "hadm_id", "subject_id", "intime", "outtime"],
    ).to_parquet(tmp_path / "icustays.parquet", index=False)

    def write(table, series):
        rows = []
        for item, observations in series.items():
            for hour, value in observations:
                time = origin + pd.Timedelta(hours=hour)
                rows.append((item, time, value))
        frame = pd.DataFrame(rows, columns=["itemid", "charttime", "valuenum"])
        frame = frame.assign(
            subject_id=3,
            hadm_id=2,
            storetime=frame.charttime,
            value=frame.valuenum.astype(str),
        )
        units = {51222: "g/dL", 50816: "%", 223835: "%", 220051: "mmHg", 220180: "mmHg"}
        frame["valueuom"] = frame.itemid.map(units)
        if table == "labevents":
            frame["specimen_id"] = range(len(frame))
        else:
            frame["stay_id"] = 1
        (tmp_path / table).mkdir()
        frame.to_parquet(tmp_path / table / "part.parquet", index=False)

    write(
        "labevents",
        {
            51222: [(0.5, 3), (1.5, 4), (2.5, 18), (3.5, 19)],
            50816: [(0.5, 20), (1.5, 0.4), (2.5, 101)],
        },
    )
    write(
        "chartevents",
        {
            223835: [(0.5, 0), (1.5, -1), (2.5, 0.21), (3.5, 100), (4.5, 101)],
            220051: [(0.5, 0), (1.5, 70), (2.5, 201)],
            220180: [(0.75, 65), (1.75, 80), (2.75, 205)],
            1: [(0.5, 1), (1.5, 2), (2.5, 3), (3.5, 4)],
        },
    )
    return ICUDataSource(load_src_cfg("miiv"), base_path=tmp_path, enable_cache=False)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("hgb", [(1.5, 4), (2.5, 18)]),
        ("fio2_chart", [(2.5, 21), (3.5, 100)]),
        ("fio2_lab", [(1.5, 40)]),
        ("dbp", [(0.75, 65), (1.5, 70)]),
        ("synthetic_metric", [(1.5, 2), (2.5, 3)]),
    ],
)
def test_native_and_hourly_use_the_same_row_bounds(bounded_source, name, expected):
    if name == "synthetic_metric":
        sources = {"miiv": [{"table": "chartevents", "ids": 1, "sub_var": "itemid"}]}
        dictionary = ConceptDictionary.from_payload(
            {name: {"min": 2, "max": 3, "sources": sources}}
        )
    else:
        dictionary = load_dictionary()
    resolver = ConceptResolver(dictionary)

    def load(interval, aggregate):
        table = resolver.load_concepts(
            [name],
            bounded_source,
            merge=False,
            aggregate=aggregate,
            interval=interval,
            r_compatible=False,
        )[name]
        frame = table.data
        assert frame.stay_id.eq(1).all()
        times = frame[table.index_column]
        if pd.api.types.is_timedelta64_dtype(times):
            times = times.dt.total_seconds() / 3600
        return sorted(zip(times, frame[name]))

    assert load(None, False) == expected
    assert load("1h", "mean") == [(int(hour), value) for hour, value in expected]
