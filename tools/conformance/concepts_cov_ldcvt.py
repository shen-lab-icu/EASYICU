"""Conformance specs: treatment, neuro, oxygen, anthropometrics, demographics, SIRS."""

from __future__ import annotations

import pandas as pd

from .core import ID, ConceptSpec, hours, unwrap

NO_REFERENCE = {"vent_mode": "mimic-code lacks control-axis ventilator mode columns."}
MAPS = {
    "rrt_modality": {"cvvh": 1, "cvvhd": 2, "cvvhdf": 3, "scuf": 4},
    "sex": {"f": 0, "female": 0, "m": 1, "male": 1},
}
MEAS = {
    "egcs": ("gcs", "gcs_eyes", "min", True),
    "mgcs": ("gcs", "gcs_motor", "min", True),
    "vgcs": ("gcs", "gcs_verbal", "min", True),
    "icp": ("icp", "icp", "max", False),
    "o2_flow": ("oxygen_delivery", "o2_flow", "max", False),
}
_W24 = "x.charttime>=b.intime AND x.charttime<b.intime+INTERVAL '24 hours'"
SQL = {
    "rrt_stock": "SELECT s.stay_id,COALESCE(f.dialysis_active,0) AS v FROM _stays s LEFT JOIN mimiciv_derived.first_day_rrt f USING (stay_id)",
    "rrt_24h": "SELECT s.stay_id,COALESCE(MAX(CASE WHEN r.dialysis_active=1 THEN 1 ELSE 0 END),0) AS v FROM _stays s JOIN mimiciv_icu.icustays i USING (stay_id) LEFT JOIN mimiciv_derived.rrt r ON r.stay_id=s.stay_id AND r.charttime>=i.intime AND r.charttime<i.intime+INTERVAL '24 hours' GROUP BY s.stay_id",
    "supp_o2_24h": "SELECT s.stay_id,COALESCE(MAX(CASE WHEN v.ventilation_status<>'None' THEN 1 ELSE 0 END),0) AS v FROM _stays s JOIN mimiciv_icu.icustays i USING (stay_id) LEFT JOIN mimiciv_derived.ventilation v ON v.stay_id=s.stay_id AND v.endtime>i.intime AND v.starttime<i.intime+INTERVAL '24 hours' GROUP BY s.stay_id",
    "height": "SELECT s.stay_id,AVG(t.height) AS v FROM _stays s JOIN mimiciv_derived.height t USING (stay_id) GROUP BY s.stay_id",
    "height_stock": "SELECT s.stay_id,t.height AS v FROM _stays s JOIN mimiciv_derived.first_day_height t USING (stay_id)",
    "los_hosp": "SELECT s.stay_id,t.los_hospital AS v FROM _stays s JOIN mimiciv_derived.icustay_detail t USING (stay_id)",
    "weight_admit_strict": "SELECT s.stay_id,AVG(t.weight) AS v FROM _stays s JOIN mimiciv_derived.weight_durations t USING (stay_id) WHERE t.weight_type='admit' GROUP BY s.stay_id",
    "weight_admit_strict_stock": "SELECT s.stay_id,t.weight_admit AS v FROM _stays s JOIN mimiciv_derived.first_day_weight t USING (stay_id)",
    "sirs_stock": "SELECT s.stay_id,r.sirs AS v FROM _stays s JOIN mimiciv_derived.sirs r USING (stay_id)",
    "sirs_24h": (
        "WITH b AS (SELECT i.stay_id,i.subject_id,i.intime FROM _stays s JOIN mimiciv_icu.icustays i USING (stay_id)),"
        f" v AS (SELECT b.stay_id,MIN(x.temperature) tmin,MAX(x.temperature) tmax,MAX(x.heart_rate) hmax,MAX(x.resp_rate) rmax FROM b JOIN mimiciv_derived.vitalsign x ON x.stay_id=b.stay_id AND {_W24} GROUP BY b.stay_id),"
        f" bg AS (SELECT b.stay_id,MIN(x.pco2) pmin FROM b JOIN mimiciv_derived.bg x ON x.subject_id=b.subject_id AND x.specimen='ART.' AND {_W24} GROUP BY b.stay_id),"
        f" c AS (SELECT b.stay_id,MIN(x.wbc) wmin,MAX(x.wbc) wmax FROM b JOIN mimiciv_derived.complete_blood_count x ON x.subject_id=b.subject_id AND {_W24} GROUP BY b.stay_id),"
        f" d AS (SELECT b.stay_id,MAX(x.bands) bmax FROM b JOIN mimiciv_derived.blood_differential x ON x.subject_id=b.subject_id AND {_W24} GROUP BY b.stay_id)"
        " SELECT b.stay_id,(CASE WHEN v.tmin<36.0 OR v.tmax>38.0 THEN 1 ELSE 0 END+CASE WHEN v.hmax>90.0 THEN 1 ELSE 0 END+CASE WHEN v.rmax>20.0 OR bg.pmin<32.0 THEN 1 ELSE 0 END+CASE WHEN c.wmin<4.0 OR c.wmax>12.0 OR d.bmax>10.0 THEN 1 ELSE 0 END) AS v FROM b LEFT JOIN v USING (stay_id) LEFT JOIN bg USING (stay_id) LEFT JOIN c USING (stay_id) LEFT JOIN d USING (stay_id)"
    ),
    "sex": "SELECT s.stay_id,LOWER(TRIM(d.gender)) AS v FROM _stays s JOIN mimiciv_derived.icustay_detail d USING (stay_id)",
    "rrt_modality_24h": "SELECT stay_id,LOWER(TRIM(crrt_mode)) AS v FROM (SELECT s.stay_id,c.crrt_mode,ROW_NUMBER() OVER (PARTITION BY s.stay_id ORDER BY c.charttime) rn FROM _stays s JOIN mimiciv_icu.icustays i USING (stay_id) JOIN mimiciv_derived.crrt c USING (stay_id) WHERE c.crrt_mode IS NOT NULL AND c.charttime>=i.intime AND c.charttime<i.intime+INTERVAL '24 hours') WHERE rn=1",
}


def _q(ctx, sql: str, num: bool = True) -> pd.Series:
    if hasattr(ctx.db, "register"):
        ctx.db.register("_stays", pd.DataFrame({ID: ctx.stays.tolist()}))
    df = ctx.sql(sql)
    if df.empty:
        return pd.Series(dtype=float)
    s = df.set_index(ID)["v"]
    return s.astype(float) if num else s


def _ref(ctx, spec: ConceptSpec) -> pd.Series:
    if spec.key in MAPS:
        return _q(ctx, SQL[spec.name], False).map(MAPS[spec.key]).dropna().astype(float)
    if spec.name in SQL:
        return _q(ctx, SQL[spec.name])
    if spec.key in MEAS:
        tbl, col, agg, _ = MEAS[spec.key]
        st = spec.name.endswith("_stock")
        lo, op = ("i.intime - INTERVAL '6 hours'", "<=") if st else ("i.intime", "<")
        sql = f"SELECT s.stay_id,{agg.upper()}(t.{col}) AS v FROM _stays s JOIN mimiciv_icu.icustays i USING (stay_id) JOIN mimiciv_derived.{tbl} t USING (stay_id) WHERE t.{col} IS NOT NULL AND t.charttime>={lo} AND t.charttime{op}i.intime+INTERVAL '24 hours' GROUP BY s.stay_id"
        return _q(ctx, sql)
    col, agg = ("starttime", "MIN") if spec.key == "vent_start" else ("endtime", "MAX")
    lo, hi = spec.window
    h = f"EXTRACT(EPOCH FROM (v.{col}-i.intime))/3600.0"
    sql = f"SELECT s.stay_id,{agg}({h}) AS v FROM _stays s JOIN mimiciv_icu.icustays i USING (stay_id) JOIN mimiciv_derived.ventilation v USING (stay_id) WHERE v.ventilation_status IN ('InvasiveVent','Tracheostomy') AND {h}>={lo} AND {h}<{hi} GROUP BY s.stay_id"
    return _q(ctx, sql)


def _kernel(ctx, spec: ConceptSpec, stays) -> pd.Series:
    item = ctx.load([spec.key], stays, tables=True).get(spec.key)
    df = unwrap(item)
    is_bin = spec.key in ("rrt", "supp_o2")
    if df is None or df.empty:
        return pd.Series(0.0, index=stays) if is_bin else pd.Series(dtype=float)
    tc = getattr(item, "index_column", None)
    if not (tc and tc in df.columns):
        tc = next(
            (c for c in ("charttime", "starttime", "time") if c in df.columns), None
        )
    if spec.key in MAPS:
        if spec.window is not None and tc is not None:
            lo, hi = spec.window
            t = hours(df[tc])
            df = df.loc[t.ge(lo) & t.lt(hi)].assign(_t=t).sort_values([ID, "_t"])
        c = df[spec.key].astype("string").str.strip().str.lower().map(MAPS[spec.key])
        return c.dropna().groupby(df.loc[c.notna(), ID]).first().astype(float)
    lo, hi = spec.window
    t = hours(df[tc])
    ok = t.ge(lo) & (t.le(hi) if spec.name.endswith("_stock") else t.lt(hi))
    if is_bin:
        if "endtime" in df.columns:
            end = hours(df["endtime"])
            ok = ok | (end.notna() & end.gt(lo) & t.lt(hi))
        pos = df[spec.key].fillna(False).astype(bool) & ok
        return pos.groupby(df[ID]).any().reindex(stays, fill_value=False).astype(float)
    ok = ok & df[spec.key].fillna(False).astype(bool)
    if not ok.any():
        return pd.Series(dtype=float)
    fn = "min" if spec.key == "vent_start" else "max"
    return t.loc[ok].groupby(df.loc[ok, ID]).agg(fn).astype(float)


def _specs() -> list[ConceptSpec]:
    out: list[ConceptSpec] = []
    bk = dict(categories=(0, 1), kernel=_kernel, l1=False, confusion=True)
    ck = {**bk, "categories": (1, 2, 3, 4)}
    vk = dict(absolute=1 / 60, relative=0.0, kernel=_kernel, l1=False, grid_hour=1.0)
    lk = dict(absolute=1 / 1440, relative=0.0, grid_hour=1 / 24)
    sk = dict(categories=(0, 1, 2, 3, 4), confusion=True)
    rows = [
        ("rrt_24h", "rrt", (0, 24), "max", "rrt.sql", "dict", bk),
        ("rrt_stock", "rrt", (-6, 24), "max", "first_day_rrt.sql", "dict", bk),
        ("supp_o2_24h", "supp_o2", (0, 24), "max", "ventilation.sql", "cb", bk),
        ("rrt_modality_24h", "rrt_modality", (0, 24), "max", "crrt.sql", "dict", ck),
        ("sex", "sex", None, "max", "icustay_detail.sql", "dict", bk),
        ("sirs_24h", "sirs", (0, 24), "max", "score/sirs.sql [0,24)h", "cb", sk),
        ("sirs_stock", "sirs", (-6, 24), "max", "score/sirs.sql stock", "cb", sk),
    ]
    for k, (t, c, a, st) in MEAS.items():
        rows.append((f"{k}_{a}", k, (0, 24), a, f"{t}.{c} [0,24)h", "builder", {}))
        if st:
            rows.append((f"{k}_{a}_stock", k, (-6, 24), a, f"{t}.{c}", "builder", {}))
    for k, a in (("vent_start", "min"), ("vent_end", "max")):
        for s, w in (("24h", (0, 24)), ("stay", (0, 10000))):
            rows.append((f"{k}_{s}", k, w, a, f"ventilation.sql {s}", "dict", vk))
    stay = "height height_stock los_hosp weight_admit_strict weight_admit_strict_stock"
    for n in stay.split():
        k = n.removesuffix("_stock")
        kw = lk if k == "los_hosp" else {}
        rows.append((n, k, None, "max", f"mimic-code {n}", "dict", kw))
    for n, k, w, a, d, o, kw in rows:
        out.append(ConceptSpec(n, k, w, a, _ref, d, o, **kw))
    return out


CONCEPTS: list[ConceptSpec] = _specs()
