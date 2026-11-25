from dataclasses import replace

import pandas as pd

from .core import ConceptSpec, equal

# Stock measurement, field, reductions, stock first-day table, stock lab item and upper bound,
# EasyICU dictionary bounds and additional lab/chart items (public terminology codes).
LABS = {
    "crea": ("chemistry", "creatinine", ("max", "min"), "lab", 50912, 150, (0, 25), (52546, 52024), (220615, 229761)),
    "lact": ("bg", "lactate", ("max",), "bg", 50813, 10000, (0, 50), (), ()),
    "bili": ("enzyme", "bilirubin_total", ("max",), "lab", 50885, "inf", (0, 100), (), (225690,)),
    "plt": ("complete_blood_count", "platelet", ("min",), "lab", 51265, "inf", (1, 1200), (53189,), (227457,)),
    "wbc": ("complete_blood_count", "wbc", ("max",), "lab", 51301, "inf", (0, 1000), (51300, 51755, 51756), (220546,)),
    "glu": ("chemistry", "glucose", ("max",), "lab", 50931, 10000, (0, 1000), (50809,), ()),
    "na": ("chemistry", "sodium", ("max", "min"), "lab", 50983, 200, (110, 165), (), ()),
    "k": ("chemistry", "potassium", ("max", "min"), "lab", 50971, 30, (0, 10), (), ()),
}
VITALS = {
    "hr": ("heart_rate", ("max", "min"), (220045,), (0, 300)),
    "map": ("mbp", ("min",), (220052, 225312, 220181), (1, 250)),
    "sbp": ("sbp", ("min",), (220050, 225309, 220179), (1, 300)),
    "resp": ("resp_rate", ("max",), (220210, 224690), (0, 120)),
    "temp": ("temperature", ("max",), (223762, 223761), (32, 42)),
    "spo2": ("spo2", ("min",), (220277,), (50, 100)),
    "gcs": ("gcs", ("min",), (), (3, 15)),
}
# Each factor converts the alternative to the expected scale by division.
UNITS = {"crea": ("umol/l", 88.4), "lact": ("mg/dl", 9.01),
         "bili": ("umol/l", 17.1), "glu": ("mmol/l", 1 / 18.0182)}
KERNEL, CHOICE = "kernel:datasource", "reference-choice"
OWNERS = {
    "easyicu_plausibility": "kernel:concept/builder", "reference_plausibility": CHOICE,
    "additional_easyicu_items": CHOICE, "alternate_unit_label": "kernel:concept/builder",
    "known_factor": "unclear", "admission_stay_assignment": KERNEL,
    "missing_admission_assignment": KERNEL, "icu_discharge_clip": KERNEL,
    "pre_icu_window": CHOICE, "stock_end_boundary": CHOICE,
    "chart_item_filter_or_pivot": CHOICE, "preferred_bp_channel": "kernel:concept/source_channel",
}

def _query(ctx, sql):
    if not hasattr(ctx, "_ld3_stays"):
        ctx.db.register("ld3_ids", pd.DataFrame({"stay_id": ctx.stays}))
        ctx._ld3_stays = True
    return ctx.sql(f"""WITH icu AS (SELECT stay_id, subject_id, hadm_id, intime, outtime
        FROM mimiciv_icu.icustays), stays AS (SELECT i.* FROM icu i JOIN ld3_ids USING (stay_id))
        {sql}""").set_index("stay_id")

def _events(key, start, closed_end=False):
    lab = key in LABS
    table, column = LABS[key][:2] if lab else ("gcs" if key == "gcs" else "vitalsign", VITALS[key][0])
    link = "subject_id" if lab else "stay_id"
    hadm = "e.hadm_id, s.subject_id," if lab else ""
    return f"""SELECT s.stay_id, {hadm} s.outtime, e.charttime, e.{column} AS value
        FROM stays s JOIN mimiciv_derived.{table} e ON e.{link}=s.{link}
        AND e.charttime >= s.intime + INTERVAL ({start}) HOUR
        AND e.charttime {'<=' if closed_end else '<'} s.intime + INTERVAL 24 HOUR
        WHERE e.{column} IS NOT NULL"""

def _reference(ctx, spec):
    key, agg = spec.key, spec.aggregation
    if spec.name.endswith("_stock"):
        column, table = (LABS[key][1], LABS[key][3]) if key in LABS else (VITALS[key][0], "gcs" if key == "gcs" else "vitalsign")
        column = "platelets" if key == "plt" else column
        return _query(ctx, f"""SELECT r.stay_id, r.{column}_{agg} AS value
            FROM mimiciv_derived.first_day_{table} r JOIN ld3_ids USING (stay_id)""")["value"]
    return _query(ctx, f"SELECT stay_id, {agg}(value) AS value FROM ({_events(key, 0)}) GROUP BY stay_id")["value"]

def _linked(events):
    order = """ORDER BY CASE WHEN x.outtime >= p.charttime THEN x.outtime END ASC NULLS LAST,
        x.outtime DESC, x.stay_id"""
    regular = "p.charttime BETWEEN x.intime - INTERVAL 24 HOUR AND x.outtime + INTERVAL 24 HOUR"
    compatible = """(NOT EXISTS (SELECT 1 FROM mimiciv_hosp.admissions a WHERE a.subject_id=p.subject_id
            AND p.charttime BETWEEN a.admittime AND a.dischtime)
        OR EXISTS (SELECT 1 FROM mimiciv_hosp.admissions a WHERE a.subject_id=p.subject_id AND a.hadm_id=x.hadm_id
            AND p.charttime BETWEEN a.admittime AND a.dischtime))"""
    return f"""SELECT p.*, hadm.picked AS hadm_stay, coalesce(regular.picked, lookback.picked) AS null_stay
        FROM ({events}) p LEFT JOIN LATERAL (SELECT x.stay_id AS picked FROM icu x
            WHERE x.subject_id=p.subject_id AND x.hadm_id=p.hadm_id {order} LIMIT 1) hadm ON true
        LEFT JOIN LATERAL (SELECT x.stay_id AS picked FROM icu x
            WHERE x.subject_id=p.subject_id AND p.hadm_id IS NULL AND {regular} AND {compatible}
            {order} LIMIT 1) regular ON true
        LEFT JOIN LATERAL (SELECT x.stay_id AS picked FROM icu x
            WHERE x.subject_id=p.subject_id AND p.hadm_id IS NULL AND {compatible}
            AND p.charttime >= x.intime - INTERVAL 168 HOUR AND p.charttime < x.intime - INTERVAL 24 HOUR
            AND NOT EXISTS (SELECT 1 FROM icu x WHERE x.subject_id=p.subject_id AND {regular})
            ORDER BY x.intime, x.stay_id LIMIT 1) lookback ON true"""

def _raw(table, items, value="e.valuenum"):
    codes = ", ".join(map(str, items))
    lab = table == "labevents"
    schema = "mimiciv_hosp" if lab else "mimiciv_icu"
    link = "subject_id" if lab else "stay_id"
    return f"""SELECT s.stay_id, e.itemid, e.charttime, {value} AS value, e.valueuom AS unit
        FROM stays s JOIN {schema}.{table} e ON s.{link}=e.{link}
        AND e.charttime >= s.intime AND e.charttime < s.intime + INTERVAL 24 HOUR
        WHERE e.itemid IN ({codes}) AND e.valuenum IS NOT NULL"""

def _lab_alternates(ctx, key, agg):
    _, _, _, _, item, upper, (lo, hi), labs, charts = LABS[key]
    raw = _raw("labevents", (item, *labs))
    extras = f"SELECT stay_id, value FROM raw WHERE itemid <> {item}"
    if charts:
        extras += f" UNION ALL SELECT stay_id, value FROM ({_raw('chartevents', charts)})"
    factor = ""
    nonpositive = "" if key == "lact" else "value <= 0 OR "
    if key in UNITS:
        unit, scale = UNITS[key]
        label = f"lower(trim(translate(unit,'µμ','uu')))='{unit}'"
        converted = f"(CASE WHEN {label} THEN value / {scale} ELSE value END)"
        lower = "" if key == "lact" else f"AND {converted} > 0"
        factor = f""", {agg}({converted}) FILTER (WHERE itemid={item} {lower}
            AND {converted} <= '{upper}'::DOUBLE) AS alternate_unit_label,
            count_if(itemid={item} AND {label}) AS unit_labels"""
    return _query(ctx, f""", events AS ({_events(key, 0)}), raw AS ({raw}),
        additions AS ({extras}), raw_rollup AS (SELECT stay_id,
            {agg}(value) FILTER (WHERE itemid={item} AND value BETWEEN {lo} AND {hi}
                AND ({nonpositive}value > '{upper}'::DOUBLE)) AS excluded {factor}
            FROM raw GROUP BY stay_id), pool AS (
            SELECT stay_id, value, 0 AS extra FROM events UNION ALL
            SELECT stay_id, value, 1 AS extra FROM additions WHERE value BETWEEN {lo} AND {hi})
        SELECT stay_id, {agg}(value) FILTER (WHERE extra=0 AND value BETWEEN {lo} AND {hi}) AS easyicu_plausibility,
            {agg}(value) AS additional_easyicu_items,
            {agg}(CASE WHEN extra=0 THEN value ELSE NULL END) AS original,
            {('greatest' if agg == 'max' else 'least')}(original, excluded) AS reference_plausibility
            {', any_value(alternate_unit_label) AS alternate_unit_label, any_value(unit_labels) AS unit_labels' if factor else ''}
        FROM pool FULL JOIN raw_rollup USING (stay_id) GROUP BY stay_id, excluded""")

def _alternates(ctx, spec):
    key, agg = spec.key, spec.aggregation
    if spec.name.endswith("_stock"):
        return _query(ctx, f"""SELECT x.stay_id, {agg}(value) FILTER (WHERE charttime >= intime) AS pre_icu_window,
            {agg}(value) FILTER (WHERE charttime < intime + INTERVAL 24 HOUR) AS stock_end_boundary,
            {agg}(value) AS stock_closed_window FROM ({_events(key, -6, True)}) x JOIN stays USING (stay_id)
            GROUP BY x.stay_id""")
    events = _events(key, 0)
    if key in ("crea", "lact"):
        linkage = f""", {agg}(value) FILTER (WHERE hadm_id IS NULL OR hadm_stay=stay_id) AS admission_stay_assignment,
            {agg}(value) FILTER (WHERE hadm_id IS NOT NULL OR null_stay=stay_id) AS missing_admission_assignment,
            count_if(hadm_id IS NOT NULL AND hadm_stay <> stay_id) AS different_stay,
            count_if(hadm_id IS NULL AND null_stay <> stay_id) AS different_fallback_stay,
            count_if(hadm_id IS NULL AND null_stay IS NULL) AS unassigned_fallback,
            count_if(hadm_id IS NULL) AS no_admission, count_if(charttime > outtime) AS after_discharge"""
        events = _linked(events)
    else:
        linkage = ""
    result = _query(ctx, f"""SELECT stay_id, {agg}(value) FILTER (WHERE charttime < outtime)
        AS icu_discharge_clip {linkage} FROM ({events}) GROUP BY stay_id""")
    if key in LABS:
        return result.join(_lab_alternates(ctx, key, agg), how="outer")
    _, _, items, (lo, hi) = VITALS[key]
    if not items:
        return result
    value = "CASE WHEN itemid=223761 THEN (e.valuenum-32)*5/9 ELSE e.valuenum END" if key == "temp" else "e.valuenum"
    priority = f""", {agg}(value) FILTER (WHERE channel=best) AS preferred_bp_channel""" if key in ("map", "sbp") else ""
    return result.join(_query(ctx, f""", chart AS ({_raw('chartevents', items, value)}),
        ranked AS (SELECT c.*, (itemid={items[-1]})::INT AS channel, min(channel)
        OVER (PARTITION BY c.stay_id, floor(epoch(c.charttime-s.intime)/3600)) AS best
        FROM chart c JOIN stays s USING (stay_id) WHERE value BETWEEN {lo} AND {hi})
        SELECT stay_id, {agg}(value) AS chart_item_filter_or_pivot {priority} FROM ranked GROUP BY stay_id"""), how="outer")

def _explained(ref, easy, alternate, spec):
    return ~equal(ref, easy, spec) & ~equal(ref, alternate, spec) & equal(alternate, easy, spec)

def _diagnose(ctx, spec, ref, easy):
    if ctx.layer not in (None, "", "L1", "L2"):
        return {}
    ref, easy = ref.reindex(ctx.stays), easy.reindex(ctx.stays)
    cache = ctx.scratch.setdefault("ld3_alternates", {})
    if spec.name not in cache:
        cache[spec.name] = _alternates(ctx, spec).reindex(ctx.stays)
    alt = cache[spec.name].copy()
    if spec.key in UNITS and not spec.name.endswith("_stock"):
        factor = UNITS[spec.key][1]
        factors = (_explained(ref, easy, ref * factor, spec) | _explained(ref, easy, ref / factor, spec))
        alt["alternate_unit_label"] = alt["alternate_unit_label"].where(alt.unit_labels.gt(0), ref)
    else:
        factors = ref.notna() & False
    return {**{k: (OWNERS[k], _explained(ref, easy, alt[k], spec)) for k in alt if k in OWNERS},
            "known_factor": (OWNERS["known_factor"], factors)}

def _specs():
    for key, fields in {**LABS, **VITALS}.items():
        table, column, reductions, stock = fields[:4] if key in LABS else (
            "gcs" if key == "gcs" else "vitalsign", fields[0], fields[1], "gcs" if key == "gcs" else "vitalsign")
        for agg in reductions:
            primary = ConceptSpec(f"{key}_{agg}", key, (0, 24), agg, _reference,
                f"EasyICU {key} vs measurement/{table}.sql {column} on [0,24).",
                "concept/callbacks" if key == "gcs" else "concept/builder", diagnose=_diagnose)
            yield primary
            yield replace(primary, name=f"{key}_{agg}_stock", window=(-6, 24),
                definition=f"firstday/first_day_{stock}.sql inclusive [-6,24] vs EasyICU [-6,24).")


CONCEPTS = list(_specs())
