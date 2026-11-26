"""Conformance specs for vasoactive and other medication concepts."""

from __future__ import annotations

import pandas as pd

from .core import ConceptSpec, ID, hours, reduce_window, unwrap

NO_REFERENCE = {"rocuronium": "Absent from mimic-code neuroblock.sql and pinned SQL."}
_DRUGS = (
    ("dobu", "dobutamine", 1.0),
    ("dopa", "dopamine", 1.0),
    ("epi", "epinephrine", 1.0),
    ("phn", "phenylephrine", 1.0),
    ("adh", "vasopressin", 60.0),
    ("milrinone", "milrinone", 1.0),
)
RATES = {f"{p}_{s}": (t, d) for p, t, d in _DRUGS for s in ("rate", "rate_max")}
DURS = {
    "dobu_dur": "dobutamine",
    "dopa_dur": "dopamine",
    "epi_dur": "epinephrine",
    "norepi_dur": "norepinephrine",
}
NEUROBLOCK = {"cisatracurium": 221555, "vecuronium": 222062}
RX_SPECS = (
    ("abx_24h", "abx", "antibiotic", "stay_id", (0, 24), False),
    ("abx_stay", "abx", "antibiotic", "stay_id", (0, 10000), True),
    ("nsaid_24h", "nsaid", "nsaid", "hadm_id", (0, 24), False),
)
_RX = {row[0]: row for row in RX_SPECS}
_OV24 = "t.endtime > i.intime AND t.starttime < i.intime + INTERVAL '24 hours'"
_LOS_SQL = "SELECT stay_id, EXTRACT(EPOCH FROM (outtime - intime))/3600.0 AS value FROM mimiciv_icu.icustays"


def _series(ctx, query: str) -> pd.Series:
    return ctx.sql(query).set_index(ID)["value"].reindex(ctx.stays)


def rate_ref(ctx, spec: ConceptSpec) -> pd.Series:
    table, div = RATES[spec.key]
    q = (
        f"SELECT i.stay_id, MAX(t.vaso_rate) / {div} AS value "
        f"FROM mimiciv_icu.icustays i LEFT JOIN mimiciv_derived.{table} t "
        f"ON t.stay_id = i.stay_id AND {_OV24} AND t.endtime > t.starttime "
        "GROUP BY i.stay_id"
    )
    return _series(ctx, q)


def dur_ref(ctx, spec: ConceptSpec) -> pd.Series:
    table = DURS[spec.key]
    q = (
        "WITH ep AS (SELECT t.stay_id, t.linkorderid, "
        "SUM(EXTRACT(EPOCH FROM (t.endtime - t.starttime))) / 3600.0 AS dur_h "
        f"FROM mimiciv_derived.{table} t JOIN mimiciv_icu.icustays i USING (stay_id) "
        "WHERE t.endtime > t.starttime GROUP BY t.stay_id, t.linkorderid, i.intime "
        "HAVING MIN(t.starttime) >= i.intime "
        "AND MIN(t.starttime) < i.intime + INTERVAL '24 hours') "
        "SELECT i.stay_id, MAX(ep.dur_h) AS value "
        "FROM mimiciv_icu.icustays i LEFT JOIN ep USING (stay_id) GROUP BY i.stay_id"
    )
    return _series(ctx, q)


def neuroblock_ref(ctx, spec: ConceptSpec) -> pd.Series:
    iid = NEUROBLOCK[spec.key]
    q = (
        "SELECT i.stay_id, CASE WHEN COUNT(t.orderid) > 0 THEN 1 ELSE 0 END AS value "
        "FROM mimiciv_icu.icustays i LEFT JOIN mimiciv_derived.neuroblock t "
        f"ON t.stay_id = i.stay_id AND {_OV24} AND t.endtime > t.starttime "
        "AND EXISTS (SELECT 1 FROM mimiciv_icu.inputevents e "
        f"WHERE e.stay_id = t.stay_id AND e.orderid = t.orderid AND e.itemid = {iid}) "
        "GROUP BY i.stay_id"
    )
    return _series(ctx, q)


def rx_ref(ctx, spec: ConceptSpec) -> pd.Series:
    _, _, table, col, _, use_out = _RX[spec.name]
    end = "i.outtime" if use_out else "i.intime + INTERVAL '24 hours'"
    q = (
        f"SELECT i.stay_id, CASE WHEN COUNT(t.{col}) > 0 THEN 1 ELSE 0 END AS value "
        f"FROM mimiciv_icu.icustays i LEFT JOIN mimiciv_derived.{table} t "
        f"ON t.{col} = i.{col} AND t.starttime >= i.intime AND t.starttime < {end} "
        "GROUP BY i.stay_id"
    )
    return _series(ctx, q)


def binary_kernel(ctx, spec: ConceptSpec, stays) -> pd.Series:
    table = ctx.load([spec.key], stays, tables=True)[spec.key]
    frame = unwrap(table)
    if frame.empty:
        return pd.Series(0, index=stays, dtype="int64")
    if spec.name.endswith("_stay"):
        los = ctx.scratch.get("ldcvm_los")
        if los is None:
            los = ctx.scratch.setdefault("ldcvm_los", _series(ctx, _LOS_SQL))
        t = hours(frame["charttime"])
        pos = frame.loc[t.ge(0) & t.lt(frame[ID].map(los))].groupby(ID)[spec.key].max()
    else:
        pos = reduce_window(table, spec.key, spec.window, "max")
    return pos.reindex(stays).fillna(0).gt(0).astype("int64")


def _mk(name, key, ref, defn, owner="utils/callback_utils.py", win=(0, 24), **kw):
    return ConceptSpec(name, key, win, "max", ref, defn, owner, **kw)


def _build_specs() -> list[ConceptSpec]:
    rk = dict(absolute=0.001, relative=0.005)
    dk = dict(absolute=1 / 60, relative=0.0, grid_hour=1.0)
    bk = dict(categories=(0, 1), kernel=binary_kernel, confusion=True)
    ro = "concept/mimic_support.py"
    specs = [
        _mk(f"{k}_24h", k, rate_ref, f"vaso_rate [0,24)h; medication/{t}.sql.", **rk)
        for k, (t, _) in RATES.items()
    ]
    specs += [
        _mk(f"{k}_24h", k, dur_ref, f"linkorderid dur(h); medication/{t}.sql.", **dk)
        for k, t in DURS.items()
    ]
    specs += [
        _mk(f"{k}_24h", k, neuroblock_ref, f"neuroblock {i}; neuroblock.sql.", **bk)
        for k, i in NEUROBLOCK.items()
    ]
    specs += [
        _mk(n, k, rx_ref, f"{t}; medication/{t}.sql.", ro, w, l1=not o, **bk)
        for n, k, t, _, w, o in RX_SPECS
    ]
    return specs


CONCEPTS: list[ConceptSpec] = _build_specs()
