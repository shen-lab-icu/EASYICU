"""Synthetic conformance tests for medication coverage rows (ldcvm)."""

import duckdb
import pandas as pd
import pytest

from easyicu.concept.callback_apply import _apply_callback
from tools.conformance import concepts_cov_ldcvm as unit
from tools.conformance.core import Context, ID, run_layers

SPECS = {spec.name: spec for spec in unit.CONCEPTS}
REQ = "dobu_rate dobu_rate_max dobu_dur dopa_rate dopa_rate_max dopa_dur epi_rate epi_rate_max epi_dur phn_rate phn_rate_max adh_rate adh_rate_max milrinone_rate milrinone_rate_max norepi_dur cisatracurium rocuronium vecuronium abx nsaid".split()
VASO = "dobutamine dopamine epinephrine phenylephrine vasopressin milrinone norepinephrine".split()
S, T0, H = [1, 2, 3, 4], pd.Timestamp("2020-01-01"), pd.Timedelta(hours=1)
_ref = lambda c, n: SPECS[n].reference(c, SPECS[n])  # noqa: E731
_bk = lambda c, n: unit.binary_kernel(c, SPECS[n], S).astype("Float64").tolist()  # noqa: E731
_ts = lambda h: T0 + h * H  # noqa: E731
_SRC = type("S", (), dict(callback="mimic_positive_dose", val_var="rate"))
_DDL = "CREATE SCHEMA mimiciv_icu; CREATE SCHEMA mimiciv_derived; CREATE TABLE mimiciv_icu.icustays (stay_id BIGINT,hadm_id BIGINT,intime TIMESTAMP,outtime TIMESTAMP); CREATE TABLE mimiciv_icu.inputevents (stay_id BIGINT,orderid BIGINT,itemid BIGINT); CREATE TABLE mimiciv_derived.neuroblock (stay_id BIGINT,orderid BIGINT,drug_rate DOUBLE,drug_amount DOUBLE,starttime TIMESTAMP,endtime TIMESTAMP); CREATE TABLE mimiciv_derived.antibiotic (stay_id BIGINT,hadm_id BIGINT,starttime TIMESTAMP,stoptime TIMESTAMP); CREATE TABLE mimiciv_derived.nsaid (hadm_id BIGINT,starttime TIMESTAMP,stoptime TIMESTAMP); INSERT INTO mimiciv_icu.icustays VALUES (1,10,'2020-01-01','2020-01-03'),(2,20,'2020-01-01','2020-01-01 12:00:00'),(3,30,'2020-01-01','2020-01-03'),(4,40,'2020-01-01','2020-01-03');"
_V = "(stay_id BIGINT,linkorderid BIGINT,vaso_rate DOUBLE,vaso_amount DOUBLE,starttime TIMESTAMP,endtime TIMESTAMP)"


def _load(ctx, k, r):
    ctx.load = lambda *a, **kw: {k: pd.DataFrame(r, None, [ID, "charttime", k])}


def _vput(ctx, tbl, rows):
    data = [(s, o, r, 0.0 if r == 0 else 1.0, _ts(a), _ts(b)) for s, o, r, a, b in rows]
    ctx.db.executemany(f"INSERT INTO mimiciv_derived.{tbl} VALUES (?,?,?,?,?,?)", data)


@pytest.fixture
def ctx():
    sql = _DDL + "".join(f"CREATE TABLE mimiciv_derived.{t}{_V};" for t in VASO)
    return Context(duckdb.connect(":memory:").execute(sql), None, pd.Index(S, name=ID))


def test_registry_covers_all_21_and_rocuronium_no_reference():
    cov = {spec.key for spec in unit.CONCEPTS}
    assert cov | set(unit.NO_REFERENCE) == set(REQ) and len(SPECS) == 27
    assert "rocuronium" in unit.NO_REFERENCE and "rocuronium" not in cov


def test_vaso_rates_24h_overlap_and_stock_closed_edges(ctx):
    exp, st = dict(zip(VASO[:6], (5.0, 4.0, 0.2, 1.5, 0.04, 0.5))), [99.0, 88.0, 77.0]
    pts = [(1, 101, 99.0, 24, 27), (2, 102, 88.0, -4, 0), (3, 103, 77.0, -6, -5)]
    out_pts = [(4, 104, 66.0, -7, -2), (4, 105, 55.0, 25, 26)]
    for tbl, v in zip(VASO[:6], (5.0, 4.0, 0.2, 1.5, 2.4, 0.5)):
        _vput(ctx, tbl, [(1, 100, v, -1, 2), *pts, *out_pts])
    for k, (tbl, _, sf) in unit.RATES.items():
        out = _ref(ctx, f"{k}_24h")
        assert out.loc[1] == pytest.approx(exp[tbl]) and out.loc[[2, 3, 4]].isna().all()
        if sf:
            s = _ref(ctx, f"{k}_stock")
            assert s.loc[[1, 2, 3]].tolist() == pytest.approx(st) and pd.isna(s.loc[4])
    krows = [(s, float(a), r) for s, _, r, a, _ in [(1, 0, 5.0, -1, 2), *pts, *out_pts]]
    _load(ctx, "dobu_rate_max", krows)
    kout = unit.closed_rate_kernel(ctx, SPECS["dobu_rate_max_stock"], S)
    assert kout.loc[[1, 2, 3]].tolist() == pytest.approx(st) and pd.isna(kout.loc[4])


def test_vaso_durations_segment_sum_and_edges(ctx):
    r = [(1, 11, 1, 0, 3), (1, 11, 1, 2, 5), (2, 21, 1, -1, 4), (3, 31, 1, 24, 28)]
    for k, tbl in unit.DURS.items():
        _vput(ctx, tbl, r)
        out = _ref(ctx, f"{k}_24h")
        assert out.loc[1] == pytest.approx(6.0) and out.loc[[2, 3, 4]].isna().all()


def test_neuroblock_dose_filter_policy_and_l1_unavailable(ctx):
    iev = [(s, 50 + s, 222062 if s == 2 else 221555) for s in S] + [(2, 55, 221555)]
    ctx.db.executemany("INSERT INTO mimiciv_icu.inputevents VALUES (?,?,?)", iev)
    nb = [(1, 51, 0.0, 0, 0), (2, 55, None, 2, 3), (2, 52, 1.0, 4, 5)]
    _vput(ctx, "neuroblock", [*nb, (3, 53, 1.0, -1, 3), (4, 54, 1.0, 24, 26)])
    assert _ref(ctx, "cisatracurium_24h").tolist() == [1, 0, 0, 0]
    assert _ref(ctx, "vecuronium_24h").tolist() == [0, 1, 0, 0]
    r = [(1, 0, 0.0, 0.0), (2, 2, None, 1.0), (3, -1, 1.0, 1.0), (4, 24, 1.0, 1.0)]
    k, df = "cisatracurium", pd.DataFrame(r, None, [ID, "charttime", "rate", "amount"])
    ctx.load = lambda *a, **kw: {k: _apply_callback(df, _SRC, k)}
    assert _bk(ctx, f"{k}_24h") == [pd.NA, 1, pd.NA, pd.NA]
    toks = ("DEFINITION_DIFFERENCE", "rate IS NOT NULL", "amount>0")
    for n in ("cisatracurium_24h", "vecuronium_24h"):
        sp, res, err = SPECS[n], {"L1": [], "L2": []}, {}
        assert not sp.l1 and all(t in sp.definition for t in toks)
        _load(ctx, sp.key, [])
        run_layers(ctx, sp, S, res, err)
        assert "l1_unavailable:harness_definition" in err["L1"]
        assert res["L2"][0].isna().tolist() == [True] * len(S)


def test_abx_and_nsaid_edges_and_short_stay(ctx):
    hrs, e = ((1, 0), (2, 18), (3, 24), (4, -1)), [1, 0, 0, 0]
    abx = [(i, i * 10, _ts(h), _ts(h + 4)) for i, h in hrs]
    ns = [x[1:] for x in abx]
    ctx.db.executemany("INSERT INTO mimiciv_derived.antibiotic VALUES (?,?,?,?)", abx)
    ctx.db.executemany("INSERT INTO mimiciv_derived.nsaid VALUES (?,?,?)", ns)
    assert _ref(ctx, "abx_24h").tolist() == e == _ref(ctx, "nsaid_24h").tolist()
    assert _ref(ctx, "abx_stay").tolist() == [1, 0, 1, 0]
    _load(ctx, "abx", [(i, float(h), True) for i, h in hrs])
    assert _bk(ctx, "abx_24h") == [1, pd.NA, pd.NA, pd.NA]
    assert _bk(ctx, "abx_stay") == [1, pd.NA, 1, pd.NA]


def test_binary_kernel_treats_columnless_empty_stream_as_unknown(ctx):
    ctx.load = lambda *args, **kwargs: {"cisatracurium": pd.DataFrame()}
    assert _bk(ctx, "cisatracurium_24h") == [pd.NA] * len(S)
