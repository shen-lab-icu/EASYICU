"""Synthetic conformance tests for medication coverage rows (ldcvm)."""

from __future__ import annotations

import duckdb
import pandas as pd
import pytest

from tools.conformance import concepts_cov_ldcvm as unit
from tools.conformance.core import Context, ID

SPECS = {spec.name: spec for spec in unit.CONCEPTS}
REQ = set(
    "dobu_rate dobu_rate_max dobu_dur dopa_rate dopa_rate_max dopa_dur "
    "epi_rate epi_rate_max epi_dur phn_rate phn_rate_max adh_rate adh_rate_max "
    "milrinone_rate milrinone_rate_max norepi_dur cisatracurium rocuronium "
    "vecuronium abx nsaid".split()
)
VASO = "dobutamine dopamine epinephrine phenylephrine vasopressin milrinone norepinephrine".split()
T0, H = pd.Timestamp("2020-01-01"), pd.Timedelta(hours=1)
_ref = lambda c, n: SPECS[n].reference(c, SPECS[n])  # noqa: E731
_bk = lambda c, n: unit.binary_kernel(c, SPECS[n], [1, 2, 3]).tolist()  # noqa: E731
_ts = lambda h: T0 + h * H  # noqa: E731


def _vput(ctx, tbl, rows):
    data = [(s, o, r, 1.0, _ts(a), _ts(b)) for s, o, r, a, b in rows]
    ctx.db.executemany(f"INSERT INTO mimiciv_derived.{tbl} VALUES (?,?,?,?,?,?)", data)


@pytest.fixture
def ctx():
    db = duckdb.connect(":memory:")
    db.execute(
        "CREATE SCHEMA mimiciv_icu; CREATE SCHEMA mimiciv_derived;"
        "CREATE TABLE mimiciv_icu.icustays (stay_id BIGINT,hadm_id BIGINT,intime TIMESTAMP,outtime TIMESTAMP);"
        "CREATE TABLE mimiciv_icu.inputevents (stay_id BIGINT,orderid BIGINT,itemid BIGINT);"
        "CREATE TABLE mimiciv_derived.neuroblock (stay_id BIGINT,orderid BIGINT,drug_rate DOUBLE,drug_amount DOUBLE,starttime TIMESTAMP,endtime TIMESTAMP);"
        "CREATE TABLE mimiciv_derived.antibiotic (stay_id BIGINT,hadm_id BIGINT,starttime TIMESTAMP,stoptime TIMESTAMP);"
        "CREATE TABLE mimiciv_derived.nsaid (hadm_id BIGINT,starttime TIMESTAMP,stoptime TIMESTAMP);"
    )
    cols = "(stay_id BIGINT,linkorderid BIGINT,vaso_rate DOUBLE,vaso_amount DOUBLE,starttime TIMESTAMP,endtime TIMESTAMP)"
    for tbl in VASO:
        db.execute(f"CREATE TABLE mimiciv_derived.{tbl} {cols}")
    stays = [(i, i * 10, _ts(0), _ts(24 if i == 2 else 48)) for i in (1, 2, 3)]
    db.executemany("INSERT INTO mimiciv_icu.icustays VALUES (?,?,?,?)", stays)
    return Context(db, None, pd.Index([1, 2, 3], name=ID))


def test_registry_covers_all_21_and_rocuronium_no_reference():
    covered = {spec.key for spec in unit.CONCEPTS}
    assert covered | set(unit.NO_REFERENCE) == REQ and len(SPECS) == 21
    assert "rocuronium" in unit.NO_REFERENCE and "rocuronium" not in covered


def test_vaso_rates_overlap_and_vasopressin_unit_conversion(ctx):
    vals = dict(zip(VASO[:6], (5.0, 4.0, 0.2, 1.5, 2.4, 0.5)))
    exp = dict(zip(VASO[:6], (5.0, 4.0, 0.2, 1.5, 0.04, 0.5)))
    for tbl, v in vals.items():
        r = [(1, 100, v, -1, 2), (1, 101, 99.0, 24, 27), (2, 102, 88.0, -4, 0)]
        _vput(ctx, tbl, r)
    for k, (tbl, _) in unit.RATES.items():
        out = _ref(ctx, f"{k}_24h")
        assert out.loc[1] == pytest.approx(exp[tbl]) and out.loc[[2, 3]].isna().all()


def test_vaso_durations_sum_by_linkorderid_and_24h_start_window(ctx):
    r = [(1, 11, 1, 2, 5), (1, 11, 1, 6, 8), (1, 12, 1, 10, 11), (2, 21, 1, 24, 28)]
    for k, tbl in unit.DURS.items():
        _vput(ctx, tbl, r)
        out = _ref(ctx, f"{k}_24h")
        assert out.loc[1] == pytest.approx(5.0) and out.loc[[2, 3]].isna().all()


def test_neuroblock_disambiguation_and_binary_kernel(ctx):
    iev = [(1, 501, 221555), (2, 502, 222062), (3, 503, 221555)]
    ctx.db.executemany("INSERT INTO mimiciv_icu.inputevents VALUES (?,?,?)", iev)
    _vput(
        ctx, "neuroblock", [(1, 501, 1, 1, 3), (2, 502, 1, 4, 5), (3, 503, 1, 24, 26)]
    )
    assert _ref(ctx, "cisatracurium_24h").tolist() == [1, 0, 0]
    assert _ref(ctx, "vecuronium_24h").tolist() == [0, 1, 0]
    empty = pd.DataFrame({ID: [], "charttime": pd.to_datetime([]), "cisatracurium": []})
    ctx.load = lambda keys, stays, tables=False: {keys[0]: empty}
    assert _bk(ctx, "cisatracurium_24h") == [0, 0, 0]


def test_abx_first_day_and_stock_stay_and_nsaid(ctx):
    abx = [(i, i * 10, _ts(h), _ts(h + 4)) for i, h in ((1, 4), (2, 24), (3, 30))]
    nsaid = [(10, _ts(5), _ts(12)), (20, _ts(24), _ts(30))]
    ctx.db.executemany("INSERT INTO mimiciv_derived.antibiotic VALUES (?,?,?,?)", abx)
    ctx.db.executemany("INSERT INTO mimiciv_derived.nsaid VALUES (?,?,?)", nsaid)
    assert _ref(ctx, "abx_24h").tolist() == [1, 0, 0]
    assert _ref(ctx, "abx_stay").tolist() == [1, 0, 1]
    assert _ref(ctx, "nsaid_24h").tolist() == [1, 0, 0]
    df = pd.DataFrame(
        {ID: [1, 2, 3], "charttime": [4.0, 24.0, 30.0], "abx": [True] * 3}
    )
    ctx.load = lambda keys, stays, tables=False: {keys[0]: df}
    assert _bk(ctx, "abx_24h") == [1, 0, 0] and _bk(ctx, "abx_stay") == [1, 0, 1]
