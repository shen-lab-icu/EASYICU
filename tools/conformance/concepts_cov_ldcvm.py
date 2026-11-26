"""Conformance specs for vasoactive and other medication concepts."""

from __future__ import annotations

import pandas as pd

from .core import ConceptSpec, ID, hours, reduce_window, unwrap

NO_REFERENCE = {"rocuronium": "Absent from mimic-code neuroblock.sql and pinned SQL."}
_DRUGS = (
    ("dobu", "dobutamine", 1.0, True),
    ("dopa", "dopamine", 1.0, True),
    ("epi", "epinephrine", 1.0, True),
    ("phn", "phenylephrine", 1.0, False),
    ("adh", "vasopressin", 60.0, False),
    ("milrinone", "milrinone", 1.0, False),
)
RATES = {f"{p}_{s}": (t, d, sf) for p, t, d, sf in _DRUGS for s in ("rate", "rate_max")}
DURS = {f"{p}_dur": t for p, t, _, _ in _DRUGS[:3]} | {"norepi_dur": "norepinephrine"}
NEUROBLOCK = {"cisatracurium": 221555, "vecuronium": 222062}
_RX = {
    "abx_24h": ("abx", "antibiotic", "stay_id", (0, 24), False),
    "abx_stay": ("abx", "antibiotic", "stay_id", None, True),
    "nsaid_24h": ("nsaid", "nsaid", "hadm_id", (0, 24), False),
}
_FROM = "FROM mimiciv_icu.icustays i LEFT JOIN mimiciv_derived."
_OV24 = "t.endtime > i.intime AND t.starttime < i.intime + INTERVAL '24 hours' AND t.endtime > t.starttime"
_ST_STOCK = "t.starttime >= i.intime - INTERVAL '6 hours' AND t.starttime <= i.intime + INTERVAL '24 hours'"
_ST24 = "t.starttime >= i.intime AND t.starttime < i.intime + INTERVAL '24 hours'"
_LOS_SQL = "SELECT stay_id, EXTRACT(EPOCH FROM (outtime - intime))/3600.0 AS value FROM mimiciv_icu.icustays"


def _series(ctx, query: str) -> pd.Series:
    return ctx.sql(query).set_index(ID)["value"].reindex(ctx.stays)


def rate_ref(ctx, spec: ConceptSpec) -> pd.Series:
    table, div, _ = RATES[spec.key]
    cond = _ST_STOCK if spec.name.endswith("_stock") else _OV24
    q = f"SELECT i.stay_id, MAX(t.vaso_rate)/{div} AS value {_FROM}{table} t ON t.stay_id=i.stay_id AND {cond} GROUP BY i.stay_id"
    return _series(ctx, q)


def closed_rate_kernel(ctx, spec: ConceptSpec, stays) -> pd.Series:
    table = ctx.load([spec.key], stays, tables=True)[spec.key]
    frame = unwrap(table)
    if frame.empty:
        return pd.Series(float("nan"), index=stays, dtype="float64")
    t = hours(frame[getattr(table, "index_column", None) or "charttime"])
    lo, hi = spec.window
    return frame.loc[t.ge(lo) & t.le(hi)].groupby(ID)[spec.key].max().reindex(stays)


def dur_ref(ctx, spec: ConceptSpec) -> pd.Series:
    table = DURS[spec.key]
    q = (
        f"WITH ep AS (SELECT t.stay_id, t.linkorderid, SUM(EXTRACT(EPOCH FROM (t.endtime - t.starttime)))/3600.0 AS dur_h "
        f"FROM mimiciv_derived.{table} t JOIN mimiciv_icu.icustays i USING (stay_id) WHERE t.endtime > t.starttime "
        "GROUP BY t.stay_id, t.linkorderid, i.intime "
        "HAVING MIN(t.starttime) >= i.intime AND MIN(t.starttime) < i.intime + INTERVAL '24 hours') "
        "SELECT i.stay_id, MAX(ep.dur_h) AS value FROM mimiciv_icu.icustays i LEFT JOIN ep USING (stay_id) GROUP BY i.stay_id"
    )
    return _series(ctx, q)


def neuroblock_ref(ctx, spec: ConceptSpec) -> pd.Series:
    iid = NEUROBLOCK[spec.key]
    q = (
        f"SELECT i.stay_id, CASE WHEN COUNT(t.orderid)>0 THEN 1 ELSE 0 END AS value {_FROM}neuroblock t "
        f"ON t.stay_id=i.stay_id AND {_ST24} AND t.drug_rate IS NOT NULL AND EXISTS (SELECT 1 FROM mimiciv_icu.inputevents e "
        f"WHERE e.stay_id=t.stay_id AND e.orderid=t.orderid AND e.itemid={iid}) GROUP BY i.stay_id"
    )
    return _series(ctx, q)


def rx_ref(ctx, spec: ConceptSpec) -> pd.Series:
    _, table, col, _, use_out = _RX[spec.name]
    end = "i.outtime" if use_out else "LEAST(i.outtime, i.intime + INTERVAL '24 hours')"
    q = (
        f"SELECT i.stay_id, CASE WHEN COUNT(t.{col})>0 THEN 1 ELSE 0 END AS value {_FROM}{table} t "
        f"ON t.{col}=i.{col} AND t.starttime >= i.intime AND t.starttime < {end} GROUP BY i.stay_id"
    )
    return _series(ctx, q)


def binary_kernel(ctx, spec: ConceptSpec, stays) -> pd.Series:
    table = ctx.load([spec.key], stays, tables=True)[spec.key]
    frame = unwrap(table)
    if frame.empty:
        return pd.Series(0, index=stays, dtype="int64")
    if spec.name in _RX:
        if "ldcvm_los" not in ctx.scratch:
            ctx.scratch["ldcvm_los"] = _series(ctx, _LOS_SQL)
        t = hours(frame[getattr(table, "index_column", None) or "charttime"])
        hi = (
            frame[ID]
            .map(ctx.scratch["ldcvm_los"])
            .clip(upper=spec.window[1] if spec.window else None)
        )
        pos = frame.loc[t.ge(0) & t.lt(hi)].groupby(ID)[spec.key].max()
    else:
        pos = reduce_window(table, spec.key, spec.window, "max")
    return pos.reindex(stays).fillna(0).gt(0).astype("int64")


def _mk(name, key, ref, defn, owner="utils/callback_utils.py", win=(0, 24), **kw):
    return ConceptSpec(name, key, win, "max", ref, defn, owner, **kw)


def _build_specs() -> list[ConceptSpec]:
    rk = dict(absolute=0.001, relative=0.005)
    sk = dict(win=(-6, 24), kernel=closed_rate_kernel, l1=False, **rk)
    dk = dict(absolute=1 / 60, relative=0.0, grid_hour=1.0)
    bk = dict(categories=(0, 1), kernel=binary_kernel, confusion=True)
    ro, dd = "concept/mimic_support.py", "DEFINITION_DIFFERENCE"
    specs = []
    for k, (t, _, sf) in RATES.items():
        d = f"{dd}: [0,24)h overlap max vs active-time mean/filters; medication/{t}.sql."
        specs.append(_mk(f"{k}_24h", k, rate_ref, d, **rk))
        if sf:
            sd = f"{dd}: closed [-6,24]h starts (first_day_sofa) vs filters; {t}.sql."
            specs.append(_mk(f"{k}_stock", k, rate_ref, sd, **sk))
    for k, t in DURS.items():
        d = f"{dd}: constructed linkorderid sum vs merged episodes; medication/{t}.sql."
        specs.append(_mk(f"{k}_24h", k, dur_ref, d, **dk))
    for k, i in NEUROBLOCK.items():
        d = f"{dd}: stock rate IS NOT NULL vs EasyICU amount>0|rate>0; l1=False (empty-frame TypeError) ({i}); neuroblock.sql."
        specs.append(_mk(f"{k}_24h", k, neuroblock_ref, d, l1=False, **bk))
    for n, (k, t, _, w, o) in _RX.items():
        d = f"{dd}: stock {t} vs EasyICU source; medication/{t}.sql."
        specs.append(_mk(n, k, rx_ref, d, ro, w, l1=not o, **bk))
    return specs


CONCEPTS: list[ConceptSpec] = _build_specs()
