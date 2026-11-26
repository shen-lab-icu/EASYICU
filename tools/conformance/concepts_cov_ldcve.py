"""Conformance specs for enzyme and cardiac marker labs (ldcve)."""

from dataclasses import replace

import numpy as np
import pandas as pd

from .core import ID, ConceptSpec, equal, hours, unwrap

KERNEL = "kernel:concept/stay_link"
CHOICE = "design:reference_choice"
INF = float("inf")
STOCK_DEF = "firstday/first_day_lab.sql inclusive [-6,24] vs EasyICU L2 [-6,24]."

# key: (table, column, itemid_for_ref_plaus_or_None, upper_bound)
SPECS = {
    "bili_dir": ("enzyme", "bilirubin_direct", 50883, 50.0),
    "ggt": ("enzyme", "ggt", 50927, 5000.0),
    "ldh": ("enzyme", "ld_ldh", 50954, 20000.0),
    "amylase": ("enzyme", "amylase", 50867, 3000.0),
    "ntprobnp": ("cardiac_marker", "ntprobnp", None, 100000.0),
    "tnt": ("cardiac_marker", "troponin_t", None, INF),
}
OWNERS = {
    "easyicu_plausibility": "kernel:concept/builder",
    "reference_plausibility": CHOICE,
    "admission_stay_assignment": KERNEL,
    "missing_admission_assignment": KERNEL,
    "icu_discharge_clip": KERNEL,
    "pre_icu_window": CHOICE,
    "stock_end_boundary": CHOICE,
}


def _query(ctx, sql):
    if hasattr(ctx.db, "register"):
        ctx.db.register("ldcve_ids", pd.DataFrame({"stay_id": ctx.stays}))
    cte = "WITH icu AS (SELECT stay_id, subject_id, hadm_id, intime, outtime FROM mimiciv_icu.icustays), stays AS (SELECT i.* FROM icu i JOIN ldcve_ids USING (stay_id)) "
    return ctx.sql(cte + sql).set_index("stay_id")


def _events(key, start, closed_end=False):
    table, col = SPECS[key][:2]
    op = "<=" if closed_end else "<"
    return (
        f"SELECT s.stay_id, s.hadm_id AS stay_hadm_id, e.hadm_id, s.outtime, e.charttime, e.{col} AS value"
        f" FROM stays s JOIN mimiciv_derived.{table} e ON e.subject_id = s.subject_id"
        f" AND e.charttime >= s.intime + INTERVAL ({start}) HOUR AND e.charttime {op} s.intime + INTERVAL 24 HOUR WHERE e.{col} IS NOT NULL"
    )


def _reference(ctx, spec):
    col = SPECS[spec.key][1]
    if spec.name.endswith("_stock"):
        sql = f"SELECT r.stay_id, r.{col}_{spec.aggregation} AS value FROM mimiciv_derived.first_day_lab r JOIN ldcve_ids USING (stay_id)"
    else:
        sql = f"SELECT stay_id, {spec.aggregation}(value) AS value FROM ({_events(spec.key, 0)}) GROUP BY stay_id"
    return _query(ctx, sql)["value"]


def _stock_kernel(ctx, spec, batch):
    item = ctx.load([spec.key], batch, tables=True)[spec.key]
    frame = unwrap(item)
    val = spec.key if spec.key in frame else getattr(item, "value_column", None)
    if frame.empty:
        return pd.Series(dtype=float, name=val)
    tcols = ("charttime", "starttime", "time")
    tcol = getattr(item, "index_column", None) or next(c for c in tcols if c in frame)
    t = hours(frame[tcol])
    lo, hi = spec.window
    ok = np.isfinite(t.to_numpy(dtype=float, na_value=np.nan)) & t.ge(lo) & t.le(hi)
    return frame.loc[ok].groupby(ID, sort=False)[val].agg(spec.aggregation)


def _alternates(ctx, spec):
    key, agg = spec.key, spec.aggregation
    _, _, item, hi = SPECS[key]
    if spec.name.endswith("_stock"):
        sql = (
            f", pre AS (SELECT stay_id, {agg}(value) AS pre_icu_window FROM ({_events(key, 0, True)}) GROUP BY stay_id),"
            f" oe AS (SELECT stay_id, {agg}(value) AS stock_end_boundary FROM ({_events(key, -6, False)}) GROUP BY stay_id)"
            " SELECT s.stay_id, pre.pre_icu_window, oe.stock_end_boundary FROM stays s LEFT JOIN pre USING (stay_id) LEFT JOIN oe USING (stay_id)"
        )
        return _query(ctx, sql)
    ea = (
        f", ev AS ({_events(key, 0)}),"
        f" ea AS (SELECT stay_id, {agg}(value) FILTER (WHERE hadm_id = stay_hadm_id) AS admission_stay_assignment,"
        f" {agg}(value) FILTER (WHERE hadm_id IS NOT NULL) AS missing_admission_assignment,"
        f" {agg}(value) FILTER (WHERE charttime <= outtime) AS icu_discharge_clip,"
        f" {agg}(value) FILTER (WHERE value BETWEEN 0 AND '{hi}'::DOUBLE) AS easyicu_plausibility FROM ev GROUP BY stay_id)"
    )
    if item is None:
        sql = f"{ea} SELECT s.stay_id, ea.* EXCLUDE (stay_id), NULL::DOUBLE AS reference_plausibility FROM stays s LEFT JOIN ea USING (stay_id)"
        return _query(ctx, sql)
    rp = f"{agg}(valuenum) FILTER (WHERE valuenum BETWEEN 0 AND '{hi}'::DOUBLE)"
    sql = (
        f"{ea}, raw AS (SELECT s.stay_id, le.valuenum FROM stays s JOIN mimiciv_hosp.labevents le ON le.subject_id = s.subject_id AND le.itemid = {item} AND le.valuenum IS NOT NULL AND le.charttime >= s.intime AND le.charttime < s.intime + INTERVAL 24 HOUR),"
        f" ra AS (SELECT stay_id, {rp} AS reference_plausibility FROM raw GROUP BY stay_id)"
        " SELECT s.stay_id, ea.* EXCLUDE (stay_id), ra.reference_plausibility FROM stays s LEFT JOIN ea USING (stay_id) LEFT JOIN ra USING (stay_id)"
    )
    return _query(ctx, sql)


def _diagnose(ctx, spec, ref, easy):
    if ctx.layer not in ("L1", "L2"):
        return {}
    cache = ctx.scratch.setdefault("ldcve_alternates", {})
    ckey = (spec.name, spec.key, spec.aggregation)
    if ckey not in cache:
        cache[ckey] = _alternates(ctx, spec)
    ref, easy = ref.reindex(ctx.stays), easy.reindex(ctx.stays)
    alt = cache[ckey].reindex(ctx.stays)
    bad = ~equal(ref, easy, spec)
    out = {}
    for col in alt.columns:
        cand = alt[col]
        mask = bad & (~equal(ref, cand, spec)) & equal(cand, easy, spec)
        out[col] = (OWNERS[col], mask.fillna(False).astype(bool))
    return out


CONCEPTS = []
for _k, (_t, _c, _, _) in SPECS.items():
    _d = f"EasyICU {_k} vs measurement/{_t}.sql {_c} on [0,24)."
    _args = (f"{_k}_max", _k, (0.0, 24.0), "max", _reference, _d, "concept/builder")
    _p = ConceptSpec(*_args, diagnose=_diagnose)
    CONCEPTS.append(_p)
    if _t == "enzyme":
        _kw = {"name": f"{_k}_max_stock", "window": (-6.0, 24.0)}
        CONCEPTS.append(
            replace(_p, **_kw, kernel=_stock_kernel, l1=False, definition=STOCK_DEF)
        )
