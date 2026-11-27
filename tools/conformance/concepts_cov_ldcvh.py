"""Conformance rows for haematology, differential, and coagulation extras."""

from dataclasses import replace

import pandas as pd

from easyicu.datasource import _lab_query

from .core import ConceptSpec, equal

CBC, DIF, COG = "complete_blood_count", "blood_differential", "coagulation"
LA, RI = "abs_lymphocytes", "reference_imputation"
PANELS = {
    CBC: "51221,51222,51248,51249,51250,51265,51279,51277,52159,51301",
    DIF: "51146,52069,51199,51200,52073,51244,51245,51133,52769,51253,51254,52074,51256,52075,51143,51144,51218,52135,51251,51257,51300,51301,51755",
}
RAW = {"lymph": "reference_only_items", "lymph_abs": RI, "neut_abs": RI}
ITEMS = {
    "rbc": (CBC, "rbc", "min", "51279", 0, 20, None),
    "mch": (CBC, "mch", "max", "51248", 0, None, None),
    "mchc": (CBC, "mchc", "max", "51249", 20, 50, None),
    "mcv": (CBC, "mcv", "max", "51250", 50, 150, None),
    "rdw": (CBC, "rdw", "max", "51277", 0, 100, None),
    "lymph": (DIF, "lymphocytes", "min", "51244", 0, 100, None),
    "neut": (DIF, "neutrophils", "max", "51256", 0, 100, None),
    "eos": (DIF, "eosinophils", "max", "51200", 0, 50, None),
    "basos": (DIF, "basophils", "max", "51146", 0, 50, None),
    "monos": (DIF, "monocytes", "max", "51254", 0, 100, None),
    "lymph_abs": (DIF, "lymphocytes_abs", "min", "51133,52769", 0, 1000, LA),
    "neut_abs": (DIF, "neutrophils_abs", "max", "52075", 0, 1000, "abs_neutrophils"),
    "d_dimer": (COG, "d_dimer", "max", "51196", 0, 50000, "d_dimer"),
    "fgn": (COG, "fibrinogen", "min", "51214", 0, 1500, "fibrinogen"),
}
U_KUL = r" AND REGEXP_MATCHES(COALESCE(e.valueuom, ''), '(?i)^\s*K/uL\s*$')"
EXTRA = {
    "d_dimer": ("mimiciv_hosp.labevents", "subject_id", "50915", ""),
    "lymph_abs": ("mimiciv_icu.chartevents", "stay_id", "229358", U_KUL),
    "neut_abs": ("mimiciv_icu.chartevents", "stay_id", "229355,229357", U_KUL),
}
OWNERS = {
    "admission_stay_assignment": "choice:concept/builder",
    "icu_discharge_clip": "choice:concept/builder",
    "easyicu_plausibility": "kernel:concept/builder",
    "reference_plausibility": "choice:concept/builder",
    "reference_only_items": "concept-dict",
    RI: "choice:mimic-code",
    "additional_easyicu_items": "concept-dict",
    "stock_end_boundary": "choice:window",
}
HEMATOLOGY_OWNER = "definition:lane-d-hematology"
DIFFERENTIAL_OWNERS = OWNERS | dict.fromkeys(
    (RI, "additional_easyicu_items", "stock_end_boundary"), HEMATOLOGY_OWNER
)
L_VAL = "CASE WHEN itemid=52769 THEN valuenum/1000.0 ELSE valuenum END"


def _query(ctx, sql):
    if ctx.scratch.get("_ldcvh_stays") is not ctx.stays:
        ctx.db.register("ldcvh_ids", pd.DataFrame({"stay_id": ctx.stays}))
        ctx.scratch["_ldcvh_stays"] = ctx.stays
    cte = "WITH stays AS (SELECT i.stay_id, i.subject_id, i.hadm_id, i.intime, i.outtime FROM mimiciv_icu.icustays i JOIN ldcvh_ids USING (stay_id)) "
    return ctx.sql(cte + sql)


def _events(key, start, closed=False):
    tbl, col = ITEMS[key][:2]
    op = "<=" if closed else "<"
    win = f"e.charttime >= s.intime + INTERVAL ({start}) HOUR AND e.charttime {op} s.intime + INTERVAL 24 HOUR"
    ev = f"SELECT s.stay_id, s.hadm_id, e.hadm_id AS e_hadm, s.outtime, e.charttime, CAST(e.{col} AS DOUBLE) AS value FROM stays s JOIN mimiciv_derived.{tbl} e ON e.subject_id=s.subject_id AND {win} WHERE e.{col} IS NOT NULL"
    return ev, win


def _reduce(ctx, sub, agg):
    q = f"SELECT stay_id, {agg}(value) AS v FROM ({sub}) GROUP BY stay_id"
    return _query(ctx, q).set_index("stay_id")["v"].reindex(ctx.stays)


def _ref(ctx, spec):
    if spec.name.endswith("_stock"):
        scol = ITEMS[spec.key][6]
        q = f"SELECT r.stay_id, CAST(r.{scol}_{spec.aggregation} AS DOUBLE) AS value FROM mimiciv_derived.first_day_lab r JOIN ldcvh_ids USING (stay_id)"
    else:
        ev, _ = _events(spec.key, spec.window[0])
        q = f"SELECT stay_id, {spec.aggregation}(value) AS value FROM ({ev}) GROUP BY stay_id"
    return _query(ctx, q).set_index("stay_id")["value"]


def _alternates(ctx, spec):
    agg, stock = spec.aggregation, spec.name.endswith("_stock")
    tbl, _, _, ids, lo, hi, _ = ITEMS[spec.key]
    ev, win = _events(spec.key, -6 if stock else spec.window[0], stock)
    hi_sql = f"value <= {hi}" if hi is not None else "TRUE"
    q = f"SELECT stay_id, {agg}(value) AS reference_window, {agg}(value) FILTER (WHERE e_hadm=hadm_id) AS admission_stay_assignment, {agg}(value) FILTER (WHERE charttime <= outtime) AS icu_discharge_clip, {agg}(value) FILTER (WHERE value >= {lo} AND {hi_sql}) AS easyicu_plausibility FROM ({ev}) GROUP BY stay_id"
    df = _query(ctx, q).set_index("stay_id").reindex(ctx.stays)
    if stock:
        df["stock_end_boundary"] = _reduce(ctx, _events(spec.key, -6, False)[0], agg)
    tag = "reference_plausibility" if tbl == CBC else RAW.get(spec.key)
    if tag:
        val = L_VAL if spec.key == "lymph_abs" else "valuenum"
        nf = "valuenum >= 0" if tbl == DIF else f"(valuenum > 0 OR itemid IN ({ids}))"
        sp = f"SELECT MAX(subject_id) AS subject_id, MAX(charttime) AS charttime, MAX(CASE WHEN itemid IN ({ids}) THEN CAST({val} AS DOUBLE) END) AS v FROM mimiciv_hosp.labevents WHERE itemid IN ({PANELS[tbl]}) AND valuenum IS NOT NULL AND {nf} GROUP BY specimen_id"
        raw = f"SELECT s.stay_id, e.v AS value FROM stays s JOIN ({sp}) e ON e.subject_id=s.subject_id AND {win} WHERE e.v IS NOT NULL"
        df[tag] = _reduce(ctx, raw, agg)
    if spec.key in EXTRA:
        xtbl, jk, xids, ufilt = EXTRA[spec.key]
        xsql = f"SELECT s.stay_id, CAST(e.valuenum AS DOUBLE) AS value FROM stays s JOIN {xtbl} e ON e.{jk}=s.{jk} AND {win} WHERE e.valuenum IS NOT NULL AND e.itemid IN ({xids}){ufilt}"
        u = f"SELECT stay_id, value FROM ({ev}) UNION ALL {xsql}"
        df["additional_easyicu_items"] = _reduce(ctx, u, agg)
        if spec.key == "d_dimer":
            df["d_dimer_extra_only"] = _reduce(ctx, xsql, agg)
    return df


def _scoped_sources(ctx, spec, eligible):
    _, _, _, ids, lo, hi, _ = ITEMS[spec.key]
    table, _, extra, units = EXTRA[spec.key]
    dimer = spec.key == "d_dimer"
    labs = f"{ids},{extra}" if dimer else ids
    _, window = _events(spec.key, spec.window[0], spec.closed_end)
    number = "CASE WHEN e.itemid = 52769 THEN e.valuenum * 0.001 ELSE e.valuenum END"
    if spec.key == "lymph_abs":
        units = f" AND ((e.itemid <> 52769{U_KUL}) OR (e.itemid = 52769{U_KUL.replace('K/uL', '#/uL')}))"
    source = f"""SELECT e.subject_id, e.hadm_id, e.charttime, e.itemid, e.valuenum,
                       e.valueuom, e.specimen_id, e.labevent_id, e.value
                FROM mimiciv_hosp.labevents e
                JOIN subjects USING (subject_id) WHERE e.itemid IN ({labs})"""
    readings = f"SELECT e.stay_id, {number} AS v FROM assigned e JOIN targets s USING (stay_id) WHERE {window} {units}"
    lab = _lab_query(source, "SELECT * FROM episode_stays", readings)
    chart = ""
    if not dimer:
        chart = f" UNION ALL SELECT e.stay_id, e.valuenum FROM {table} e JOIN targets s USING (stay_id) WHERE e.itemid IN ({extra}) AND {window} {U_KUL}"
    bound = "" if dimer else f"WHERE v BETWEEN {lo} AND {hi}"
    ctx.db.register("ldcvh_scope_ids", pd.DataFrame({"stay_id": eligible}))
    try:
        q = f"""SELECT * FROM (
                WITH targets AS (SELECT s.* FROM stays s JOIN ldcvh_scope_ids USING (stay_id)),
                subjects AS (SELECT DISTINCT subject_id FROM targets),
                episode_stays AS (
                    SELECT stay_id, subject_id, hadm_id, intime, outtime
                    FROM mimiciv_icu.icustays JOIN subjects USING (subject_id)),
                __miiv_lab_admissions AS (
                    SELECT subject_id, hadm_id, admittime, dischtime
                    FROM mimiciv_hosp.admissions JOIN subjects USING (subject_id))
                SELECT stay_id, {spec.aggregation}(v) AS value FROM (SELECT stay_id, v FROM ({lab}) {chart}) {bound} GROUP BY stay_id)"""
        return _query(ctx, q).set_index("stay_id")["value"]
    finally:
        ctx.db.unregister("ldcvh_scope_ids")


def _diagnose(ctx, spec, ref, easy):
    if ctx.layer not in {"L1", "L2"}:
        return {}
    alt = ctx.scratch.setdefault("ldcvh_alt", {}).get(spec.name)
    if alt is None:
        alt = ctx.scratch["ldcvh_alt"][spec.name] = _alternates(ctx, spec)
    r, e = ref.reindex(ctx.stays), easy.reindex(ctx.stays)
    neq = ~equal(r, e, spec)
    owners = DIFFERENTIAL_OWNERS if spec.key in {"lymph_abs", "neut_abs"} else OWNERS
    masks = {
        c: (owners[c], neq & ~equal(r, alt[c], spec) & equal(alt[c], e, spec))
        for c in alt.columns
        if c in owners
    }
    if spec.key == "d_dimer" and "d_dimer_extra_only" in alt:
        _, added = masks["additional_easyicu_items"]
        masks["d_dimer_additional_items"] = (
            HEMATOLOGY_OWNER,
            added & r.isna() & e.notna() & equal(alt["d_dimer_extra_only"], e, spec),
        )
    if spec.key in ("lymph_abs", "neut_abs", "d_dimer") and "reference_window" in alt:
        pending = neq & equal(r, alt["reference_window"], spec)
        if spec.key == "d_dimer":
            pending &= r.notna() & e.isna()
        for owner, mask in masks.values():
            if owner == HEMATOLOGY_OWNER:
                pending &= ~mask
        if pending.any():
            value = _scoped_sources(ctx, spec, pending.index[pending]).reindex(
                ctx.stays
            )
            masks["scoped_source_assignment"] = (
                HEMATOLOGY_OWNER,
                pending & equal(value, e, spec),
            )
    return masks


def _specs():
    out, own = [], "concept/builder"
    for k, (tbl, col, ag, _, _, _, scol) in ITEMS.items():
        d = f"EasyICU {k} vs measurement/{tbl}.sql {col} on [0,24)."
        b = ConceptSpec(f"{k}_{ag}", k, (0, 24), ag, _ref, d, own, diagnose=_diagnose)
        out.append(b)
        if scol:
            sd = f"firstday/first_day_lab.sql {scol}_{ag} [-6,24] vs EasyICU [-6,24)."
            out += [
                replace(
                    b,
                    name=f"{k}_{ag}_stock",
                    window=(-6, 24),
                    closed_end=True,
                    definition=sd,
                )
            ]
    return out


CONCEPTS = _specs()
