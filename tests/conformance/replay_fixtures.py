from contextlib import contextmanager

import duckdb
import pandas as pd

from tools.conformance.core import Context, ConceptSpec, ID

from .test_d4cov_witnesses import SCHEMA


@contextmanager
def synthetic_context(root):
    with duckdb.connect(config={"threads": 1, "temp_directory": str(root)}) as db:
        db.execute(SCHEMA)
        db.execute("""
            CREATE SCHEMA mimiciv_derived;
            INSERT INTO mimiciv_icu.icustays VALUES
                (2, 2, 2, '2000-01-02', '2000-01-02 06:00'),
                (3, 2, 2, '2000-01-02 08:00', '2000-01-03'),
                (4, 4, 4, '2000-01-02', '2000-01-03');
            INSERT INTO mimiciv_hosp.admissions VALUES
                (2, 2, '2000-01-02', '2000-01-03'), (4, 4, '2000-01-02', '2000-01-03');
            INSERT INTO mimiciv_hosp.labevents VALUES
                (1, 1, 1, 50868, '2000-01-03 00:01', 7, NULL),
                (1, 1, 2, 50868, '2000-01-03 00:02', 8, NULL),
                (2, 2, 3, 50868, '2000-01-02 05:00', 20, NULL),
                (2, 2, 3, 50868, '2000-01-02 09:00', 8, NULL),
                (4, 4, 4, 50868, '2000-01-02 03:00', 0, NULL);

            CREATE TABLE mimiciv_derived.kdigo_creatinine
                (stay_id INT, charttime TIMESTAMP, creat_low_past_48hr DOUBLE, creat_low_past_7day DOUBLE);
            CREATE TABLE mimiciv_derived.kdigo_uo
                (stay_id INT, charttime TIMESTAMP, weight DOUBLE, uo_rt_6hr DOUBLE, uo_rt_12hr DOUBLE,
                 uo_rt_24hr DOUBLE, uo_tm_6hr DOUBLE, uo_tm_12hr DOUBLE, uo_tm_24hr DOUBLE,
                 urineoutput_6hr DOUBLE, urineoutput_12hr DOUBLE, urineoutput_24hr DOUBLE);
        """)
        stays = db.table("mimiciv_icu.icustays").df()
        labs = db.table("mimiciv_hosp.labevents").df().assign(valueuom="mEq/L")
        (root / "labevents").mkdir()
        labs.assign(storetime=labs.charttime, labevent_id=range(len(labs))).to_parquet(
            root / "labevents/1.parquet", index=False
        )
        stays.to_parquet(root / "icustays.parquet", index=False)
        db.table("mimiciv_hosp.admissions").df().to_parquet(
            root / "admissions.parquet", index=False
        )
        db.sql(
            "SELECT *, NULL::VARCHAR AS value, NULL::VARCHAR AS valueuom FROM mimiciv_icu.chartevents"
        ).df().to_parquet(root / "chartevents.parquet", index=False)
        yield Context(db, root, pd.Index(stays[ID]))


def cases():
    idx = pd.Index([1, 2, 3, 4], dtype="int32", name=ID)
    for name, key, window, l1, values in [
        ("two_draws_and_cross_stay", "anion_gap", (-6, 24), False, [7, None, 20, 0]),
        ("missing_observation", "anion_gap", (0, 23), True, [None, None, 20, 0]),
    ]:
        spec = ConceptSpec(
            name, key, window, "min", None, "", "", l1=l1, closed_end=True
        )
        expected = pd.DataFrame({"value": values}, index=idx, dtype=float)
        yield spec, expected
