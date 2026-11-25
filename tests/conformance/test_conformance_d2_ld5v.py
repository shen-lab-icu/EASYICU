"""Synthetic mutation witnesses for the pinned raw-chart replay."""
import os
from pathlib import Path
import re
from string import ascii_letters

import duckdb
import pandas as pd
import pytest

from tools.conformance import concepts_d2_ld5v as replay

INV = "InvasiveVent"
NIV = "NonInvasiveVent"


@pytest.fixture(scope="module")
def queries():
    vendor = os.environ.get("LD5V_VENDOR")
    if vendor is None:
        pytest.skip("Set LD5V_VENDOR to the pinned MIMIC-IV DuckDB concepts directory")
    return replay.chart_queries(Path(vendor))


@pytest.fixture
def db():
    with duckdb.connect() as connection:
        connection.execute("""
            CREATE TABLE chart (
                subject_id VARCHAR, stay_id VARCHAR, charttime TIMESTAMP, storetime TIMESTAMP,
                itemid INTEGER, value VARCHAR, valuenum DOUBLE, valueuom VARCHAR, batch INTEGER
            )
        """)
        yield connection


def add(db, clocks, *, mode=None, hamilton=None, device=None):
    flow = "2" if device is not None else None
    for item, label in [(223849, mode), (229314, hamilton), (226732, device), (223834, flow)]:
        if label is not None:
            db.executemany("""
                INSERT INTO chart SELECT 'subject', 'stay', clock, clock, ?, ?, NULL, NULL, 0
                FROM (SELECT TIMESTAMP '2000-01-01' + ? * INTERVAL '1 minute' AS clock)
            """, [(item, label, minute) for minute in clocks])


def windows(db, name="chart_stock"):
    return db.sql(f"""
        SELECT ventilation_status, epoch(starttime - TIMESTAMP '2000-01-01') / 60,
               epoch(endtime - TIMESTAMP '2000-01-01') / 60
        FROM {name} ORDER BY starttime
    """).fetchall()


def run_mutation(db, queries, index, change):
    mutated = list(queries)
    mutated[index] = change(mutated[index])
    assert mutated[index] != queries[index]
    replay.replay(db, mutated, 1)
    return windows(db)


def test_gap_splits_at_exactly_fourteen_hours(db, queries):
    add(db, [0, 60, 900, 960, 1799, 1859], mode="CMV")
    replay.replay(db, queries, 1)
    assert windows(db) == [(INV, 0, 60), (INV, 900, 1859)]
    assert windows(db, "gap") == [(INV, 0, 1859)]


def test_class_priority(db, queries):
    add(db, [0, 60], mode="CMV", device="CPAP mask ")
    replay.replay(db, queries, 1)
    assert windows(db) == [(INV, 0, 60)]
    db.execute("DROP TABLE chart_stock; DROP TABLE gap; DROP TABLE endpoint")

    def move_niv_first(sql):
        branch = r"WHEN\s+(?:(?!\bWHEN\b).)*?\bTHEN\s+'{}'"
        invasive = re.search(branch.format(INV), sql, re.S | re.I).group()
        noninvasive = re.search(branch.format(NIV), sql, re.S | re.I).group()
        return sql.replace(invasive, "MOVED").replace(noninvasive, invasive).replace("MOVED", noninvasive)

    assert run_mutation(db, queries, 2, move_niv_first) == [(NIV, 0, 60)]


def test_endpoint_carries_to_a_nearby_class_transition(db, queries):
    add(db, [0, 60], mode="CMV")
    add(db, [120, 180], device="Nasal cannula")
    replay.replay(db, queries, 1)
    assert windows(db) == [(INV, 0, 120), ("SupplementalOxygen", 120, 180)]
    assert windows(db, "endpoint") == [(INV, 0, 60), ("SupplementalOxygen", 120, 180)]


def test_singleton_is_discarded_even_with_a_later_class(db, queries):
    add(db, [0], mode="CMV")
    add(db, [60, 120], device="Nasal cannula")
    replay.replay(db, queries, 1)
    assert windows(db) == [("SupplementalOxygen", 60, 120)]
    db.execute("DROP TABLE chart_stock; DROP TABLE gap; DROP TABLE endpoint")
    mutated = run_mutation(db, queries, 3, lambda sql: re.sub(
        r"HAVING\s+MIN\(charttime\)\s*<>\s*MAX\(charttime\)", "", sql, flags=re.I))
    assert mutated == [(INV, 0, 60), ("SupplementalOxygen", 60, 120)]


def test_tracheostomy_overrides_invasive_mode(db, queries):
    add(db, [0, 60], mode="CMV", device="Tracheostomy tube")
    replay.replay(db, queries, 1)
    assert windows(db) == [("Tracheostomy", 0, 60)]
    db.execute("DROP TABLE chart_stock; DROP TABLE gap; DROP TABLE endpoint")
    mutated = run_mutation(db, queries, 2, lambda sql: sql.replace("'Tracheostomy tube'", "'unmapped'"))
    assert mutated == [(INV, 0, 60)]


def test_item_decoding_distinguishes_mode_from_type_and_hamilton_mode(db, queries):
    add(db, [0, 60], mode="CMV")
    add(db, [120, 180], hamilton="NIV")
    replay.replay(db, queries, 1)
    assert windows(db) == [(INV, 0, 120), (NIV, 120, 180)]
    db.execute("DROP TABLE chart_stock; DROP TABLE gap; DROP TABLE endpoint")
    mutated = run_mutation(db, queries, 0, lambda sql: sql.replace("223849", "223848"))
    assert mutated == [(NIV, 120, 180)]


def test_d1_duration_tolerance_and_wilson():
    spec = next(s for s in replay.SPECS if s.name == "vent_hours")
    index = pd.Index(["stay A", "stay B", "stay C"], name=replay.core.ID)
    ref = pd.Series([1.0, 2.0, 0.0], index=index)
    other = pd.Series([1.9, 3.1, 0.1], index=index)
    assert replay.errors(ref, other, spec) == 1
    assert replay.estimate(1000, 100) == "90.0% [87.9, 91.8]"


def test_chart_only_additions_do_not_expand_fixed_union():
    index = pd.Index(list(ascii_letters[:30]), name=replay.core.ID)
    observed = pd.Series([0.0] * 20 + [float("nan")] * 10, index=index)
    candidate = observed.fillna(1.0)
    ref = dict.fromkeys((spec.name for spec in replay.SPECS), observed)
    chart = dict.fromkeys(ref, candidate)
    rows = [row for row in replay.compare(ref, ref, chart, {}) if row["swap"] == "chart"]
    assert all(row["n"] == "20" and row["changed"] == "<10" for row in rows)


def test_discharge_clipping_uses_native_d1_reducer(db):
    db.execute("""
        CREATE SCHEMA mimiciv_icu;
        CREATE TABLE bounds AS
        SELECT 'stay' AS stay_id, TIMESTAMP '2000-01-01' AS intime,
               TIMESTAMP '2000-01-01 02:00:00' AS outtime;
        CREATE VIEW mimiciv_icu.icustays AS FROM bounds;
        CREATE TABLE episodes AS
        SELECT stay_id, intime + INTERVAL '3 hours' AS starttime,
               intime + INTERVAL '4 hours' AS endtime, 'InvasiveVent' AS ventilation_status
        FROM bounds
    """)
    ctx = replay.core.Context(db, Path("."), pd.Index(["stay"], name=replay.core.ID))
    clipped = replay.chart_reduce(ctx, "episodes")
    unclipped = replay.chart_reduce(ctx, "episodes", clip=False)
    assert all(value.iat[0] == 0 for value in clipped.values())
    assert all(value.iat[0] == 1 for value in unclipped.values())


def test_missing_icu_outtime_excludes_intervals(monkeypatch):
    from types import SimpleNamespace
    from tools.conformance import concepts_sepsis_sofa_vent_vaso as d1
    frame = pd.DataFrame({
        "stay_id": ["a", "b"], "starttime": pd.to_timedelta([1, 1], unit="h"),
        "endtime": pd.to_timedelta([5, 5], unit="h"), "vent_ind": [True, True]})
    monkeypatch.setattr(d1, "load_frame", lambda ctx, key, stays: frame)
    monkeypatch.setattr(d1, "icu_hours", lambda ctx: pd.Series({"a": 48.0, "b": float("nan")}))
    spec = SimpleNamespace(key="vent_ind", name="vent_24h")
    result = d1.ventilation_kernel(None, spec, ["a", "b"])
    assert result.tolist() == [1.0, 0.0]
