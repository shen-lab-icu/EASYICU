import duckdb
import pandas as pd
import pytest

from tools.conformance import concepts_ldcov as cov
from tools.conformance.core import Context

CASES = [
    ("hgb_max", 10, 12, [(50811, 1, 12), (220228, 2, 16)]),
    (
        "ph_max",
        7.2,
        7.4,
        [(50820, 1, 7.2), (223830, 2, 7.8), (223830, 10, 7.4), (50820, 11, 7.9)],
    ),
    (
        "pafi_max",
        500,
        2000 / 3,
        [(50821, 4, 300), (223835, 4, 0.3), (223835, 4.5, 60), (223835, 5, 0.21)],
    ),
    ("fio2_lab_min", 50, 21, [(50816, 1, 19), (50816, 2, 0.21), (50816, 3, 50)]),
    ("fio2_chart_min", 50, 21, [(223835, 1, 19), (223835, 2, 0.21), (223835, 3, 50)]),
    ("dbp_max", 100, 95, [(225310, 1, 95), (220180, 1.5, 100)]),
    ("peep_max", 18, 12, [(220339, 1, 12), (220339, 1, 41), (224700, 1, 18)]),
    ("fio2_set_max", 80, 60, [(223835, 1, 0.4), (223835, 1.5, 80)]),
]
PRIORITY = ("abs(l.h - c.h) <= 6", "FALSE")
OXYGEN = ("value BETWEEN 21 AND 100", "value BETWEEN 19 AND 100")
PERCENT = ("if(value > 0 AND value <= 1, value * 100, value)", "value")
MUTANTS = {
    "hgb_max": (("51222, 50811", "51222, 51222"), PRIORITY),
    "ph_max": (("bool_and(upper(trim(e.value)) = 'ART.')", "TRUE"), PRIORITY),
    "pafi_max": (
        ("median(value) AS fio2", "max(value) AS fio2"),
        ("value BETWEEN 0 AND 800", "value >= 0"),
    ),
    "fio2_lab_min": (OXYGEN, PERCENT),
    "fio2_chart_min": (OXYGEN, PERCENT),
    "dbp_max": (
        ("ORDER BY itemid = 220180", "ORDER BY 1"),
        ("225310, 220180", "220051, 220180"),
    ),
    "peep_max": (
        ("value BETWEEN 0 AND 40", "value >= 0"),
        ("220180, 220339)", "220180)"),
    ),
    "fio2_set_max": (
        ("median(setting)", "max(setting)"),
        ("if(value <= 1, value * 100, value)", "value"),
    ),
}
SCHEMA = """
CREATE SCHEMA mimiciv_icu; CREATE SCHEMA mimiciv_hosp;
CREATE TABLE mimiciv_icu.icustays AS SELECT 1 stay_id, 1 subject_id, 1 hadm_id,
    TIMESTAMP '2000-01-02' intime, TIMESTAMP '2000-01-04' outtime;
CREATE TABLE mimiciv_hosp.admissions AS SELECT subject_id, hadm_id,
    intime admittime, outtime dischtime FROM mimiciv_icu.icustays;
CREATE TABLE mimiciv_hosp.labevents (subject_id INT, hadm_id INT, specimen_id INT,
    itemid INT, charttime TIMESTAMP, valuenum DOUBLE, value VARCHAR);
CREATE TABLE mimiciv_icu.chartevents (stay_id INT, itemid INT, charttime TIMESTAMP, valuenum DOUBLE);
"""


@pytest.mark.parametrize(
    "name,stock,expected,events", CASES, ids=[row[0] for row in CASES]
)
def test_replay(monkeypatch, name, stock, expected, events):
    spec = next(s for s in cov.CONCEPTS if s.name == name)
    with duckdb.connect() as db:
        db.execute(SCHEMA)
        db.execute("CREATE TEMP TABLE samples (itemid INT, h DOUBLE, value DOUBLE)")
        db.executemany("INSERT INTO samples VALUES (?, ?, ?)", events)
        db.execute("""
            CREATE TEMP VIEW event_times AS
            SELECT *, TIMESTAMP '2000-01-02' + INTERVAL (60 * h) MINUTE t, row_number() OVER () seq FROM samples;
            INSERT INTO mimiciv_hosp.labevents SELECT 1, 1, seq, itemid, t, value, NULL
                FROM event_times WHERE itemid < 100000;
            INSERT INTO mimiciv_hosp.labevents SELECT 1, 1, seq, 52033, t, NULL, if(h = 11, 'VEN.', 'ART.')
                FROM event_times WHERE itemid < 100000;
            INSERT INTO mimiciv_icu.chartevents SELECT 1, itemid, t, value FROM event_times WHERE itemid >= 100000;
        """)
        ctx = Context(db, None, pd.Index([1], name="stay_id"), layer="L2")
        ref, easy = (pd.Series([v], index=ctx.stays) for v in (stock, expected))

        def witnessed(result):
            owner, mask = next(iter(spec.diagnose(ctx, spec, ref, result).values()))
            assert owner == f"definition:{cov.OWNERS[spec.key]}"
            return bool(mask.iloc[0])

        assert witnessed(easy)
        assert not witnessed(easy * 2)
        assert not witnessed(ref)
        if name == "peep_max":
            db.execute(
                "INSERT INTO mimiciv_icu.chartevents VALUES (1, 220339, TIMESTAMP '2000-01-03', 20)"
            )
            ctx.scratch.pop("d4cov_replays")
            assert witnessed(easy)
            closed = next(s for s in cov.CONCEPTS if s.name == "peep_max_stock")
            _, mask = next(
                iter(closed.diagnose(ctx, closed, ref, easy * (20 / 12)).values())
            )
            assert bool(mask.iloc[0])
            db.execute("DELETE FROM mimiciv_icu.chartevents WHERE valuenum = 20")
        ctx.layer = "L1"
        assert spec.diagnose(ctx, spec, ref, easy) == {}
        ctx.layer = "L2"
        for before, after in MUTANTS[name]:
            with monkeypatch.context() as patch:
                for attr in ("_LABS", "_REPLAY"):
                    patch.setattr(cov, attr, getattr(cov, attr).replace(before, after))
                ctx.scratch.pop("d4cov_replays")
                assert not witnessed(easy)


def test_registration_excludes_other_specs():
    registered = {s.name for s in cov.CONCEPTS if s.diagnose is cov.diagnose}
    assert len(registered) == 29
    assert {"ph_min", "ph_min_stock", "fio2_set_min"}.isdisjoint(registered)
    assert not any(name.startswith("anion_gap") for name in registered)
