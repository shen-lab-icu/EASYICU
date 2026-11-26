"""Conformance specs for enzyme, cardiac marker, and inflammation labs."""

from dataclasses import replace

import pandas as pd

from .core import ConceptSpec, equal

KERNEL, CHOICE, INF = (
    "kernel:concept/stay_link",
    "design:reference_choice",
    float("inf"),
)
STOCK_DEF = "firstday/first_day_lab.sql inclusive [-6,24] vs EasyICU [-6,24)."

# key: (table, column, itemid, upper_bound, unit_conv)
SPECS = {
    "bili_dir": ("enzyme", "bilirubin_direct", 50883, 50.0, None),
    "ggt": ("enzyme", "ggt", 50927, 5000.0, None),
    "ldh": ("enzyme", "ld_ldh", 50954, 20000.0, None),
    "amylase": ("enzyme", "amylase", 50867, 3000.0, None),
    "ntprobnp": ("cardiac_marker", "ntprobnp", 50963, 100000.0, None),
    "tnt": ("cardiac_marker", "troponin_t", 51003, INF, None),
    "crp": ("inflammation", "crp", 50889, INF, ("mg/dl", 10.0)),
}

OWNERS = {
    "easyicu_plausibility": "kernel:concept/builder",
    "reference_plausibility": CHOICE,
    "alternate_unit_label": "kernel:concept/builder",
    "admission_stay_assignment": KERNEL,
    "missing_admission_assignment": KERNEL,
    "icu_discharge_clip": KERNEL,
    "pre_icu_window": CHOICE,
    "stock_end_boundary": CHOICE,
}


def _query(ctx, sql):
    if hasattr(ctx.db, "register"):
        ctx.db.register("ldcve_ids", pd.DataFrame({"stay_id": ctx.stays}))
    cte = (
        "WITH icu AS (SELECT stay_id, subject_id, hadm_id, intime, outtime"
        " FROM mimiciv_icu.icustays),"
        " stays AS (SELECT i.* FROM icu i JOIN ldcve_ids USING (stay_id)) "
    )
    return ctx.sql(cte + sql).set_index("stay_id")


def _events(key, start, closed_end=False):
    table, col = SPECS[key][:2]
    op = "<=" if closed_end else "<"
    return (
        f"SELECT s.stay_id, s.hadm_id AS stay_hadm_id, e.hadm_id, s.outtime, e.charttime,"
        f" e.{col} AS value FROM stays s JOIN mimiciv_derived.{table} e"
        f" ON e.subject_id = s.subject_id AND e.charttime >= s.intime + INTERVAL ({start}) HOUR"
        f" AND e.charttime {op} s.intime + INTERVAL 24 HOUR WHERE e.{col} IS NOT NULL"
    )


def _reference(ctx, spec):
    col = SPECS[spec.key][1]
    if spec.name.endswith("_stock"):
        sql = f"SELECT r.stay_id, r.{col}_{spec.aggregation} AS value FROM mimiciv_derived.first_day_lab r JOIN ldcve_ids USING (stay_id)"
    else:
        sql = f"SELECT stay_id, {spec.aggregation}(value) AS value FROM ({_events(spec.key, 0)}) GROUP BY stay_id"
    return _query(ctx, sql)["value"]


def _alternates(ctx, spec):
    key, agg = spec.key, spec.aggregation
    table, _, item, hi, unit_conv = SPECS[key]
    if spec.name.endswith("_stock"):
        sql = (
            f", pre AS (SELECT stay_id, {agg}(value) AS pre_icu_window FROM ({_events(key, 0, True)}) GROUP BY stay_id),"
            f" oe AS (SELECT stay_id, {agg}(value) AS stock_end_boundary FROM ({_events(key, -6, False)}) GROUP BY stay_id)"
            " SELECT s.stay_id, pre.pre_icu_window, oe.stock_end_boundary"
            " FROM stays s LEFT JOIN pre USING (stay_id) LEFT JOIN oe USING (stay_id)"
        )
        return _query(ctx, sql)
    rp = f"{agg}(valuenum) FILTER (WHERE valuenum BETWEEN 0 AND '{hi}'::DOUBLE)"
    ref_plaus = rp if table != "cardiac_marker" else "NULL::DOUBLE"
    unit_sql = "NULL::DOUBLE AS alternate_unit_label, 0 AS unit_labels"
    if unit_conv is not None:
        unit, factor = unit_conv
        lbl = f"lower(trim(translate(coalesce(valueuom, ''), 'µμ', 'uu'))) = '{unit}'"
        conv = f"(CASE WHEN {lbl} THEN valuenum * {factor} ELSE valuenum END)"
        unit_sql = f"{agg}({conv}) FILTER (WHERE valuenum > 0) AS alternate_unit_label, count_if({lbl}) AS unit_labels"
    sql = (
        f", ev AS ({_events(key, 0)}),"
        " raw AS (SELECT s.stay_id, le.valuenum, le.valueuom FROM stays s JOIN mimiciv_hosp.labevents le"
        f" ON le.subject_id = s.subject_id AND le.itemid = {item} AND le.valuenum IS NOT NULL"
        " AND le.charttime >= s.intime AND le.charttime < s.intime + INTERVAL 24 HOUR),"
        f" ea AS (SELECT stay_id, {agg}(value) FILTER (WHERE hadm_id = stay_hadm_id) AS admission_stay_assignment,"
        f" {agg}(value) FILTER (WHERE hadm_id IS NOT NULL) AS missing_admission_assignment,"
        f" {agg}(value) FILTER (WHERE charttime <= outtime) AS icu_discharge_clip,"
        f" {agg}(value) FILTER (WHERE value BETWEEN 0 AND '{hi}'::DOUBLE) AS easyicu_plausibility FROM ev GROUP BY stay_id),"
        f" ra AS (SELECT stay_id, {ref_plaus} AS reference_plausibility, {unit_sql} FROM raw GROUP BY stay_id)"
        " SELECT s.stay_id, ea.admission_stay_assignment, ea.missing_admission_assignment, ea.icu_discharge_clip,"
        " ea.easyicu_plausibility, ra.reference_plausibility, ra.alternate_unit_label, ra.unit_labels"
        " FROM stays s LEFT JOIN ea USING (stay_id) LEFT JOIN ra USING (stay_id)"
    )
    return _query(ctx, sql)


def _diagnose(ctx, spec, ref, easy):
    if ctx.layer not in ("L1", "L2"):
        return {}
    cache = ctx.scratch.setdefault("ldcve_alternates", {})
    ckey = (spec.name, spec.key, spec.aggregation)
    if ckey not in cache:
        cache[ckey] = _alternates(ctx, spec)
    ref, easy, alt = (
        ref.reindex(ctx.stays),
        easy.reindex(ctx.stays),
        cache[ckey].reindex(ctx.stays),
    )
    out = {}
    for col in alt.columns:
        if col == "unit_labels":
            continue
        cand = alt[col]
        mask = (
            (~equal(ref, easy, spec))
            & (~equal(ref, cand, spec))
            & equal(cand, easy, spec)
        )
        if col == "alternate_unit_label" and "unit_labels" in alt:
            mask = mask & (alt["unit_labels"].fillna(0) > 0)
        out[col] = (OWNERS[col], mask.fillna(False).astype(bool))
    return out


CONCEPTS = []
for _k, (_t, _c, _, _, _u) in SPECS.items():
    _o = "concept/callbacks" if _u else "concept/builder"
    _d = f"EasyICU {_k} vs measurement/{_t}.sql {_c} on [0,24)."
    _p = ConceptSpec(
        f"{_k}_max", _k, (0.0, 24.0), "max", _reference, _d, _o, diagnose=_diagnose
    )
    CONCEPTS.append(_p)
    if _t == "enzyme":
        CONCEPTS.append(
            replace(
                _p, name=f"{_k}_max_stock", window=(-6.0, 24.0), definition=STOCK_DEF
            )
        )
