"""Conformance specs: treatment, neuro, oxygen, anthropometrics, demographics, SIRS."""

from __future__ import annotations

import pandas as pd

from .core import ID, ConceptSpec, hours, unwrap

NO_REFERENCE = {"vent_mode": "mimic-code lacks control-axis ventilator mode columns."}
_P = "DEFINITION_DIFFERENCE: "
_DD = "rrt_24h=point [0,24)h observed-only; EasyICU positive chartevents+procedureevents callback (drops negative rows) vs rrt.sql dialysis_active (retains explicit 0);;rrt_stock=executed [-6,24]h closed, no coalesce-to-zero; EasyICU positive rrt evidence vs first_day_rrt.sql dialysis_active (retains explicit 0);;supp_o2_24h=proxy ventilation_status<>'None' overlap [0,24)h (retains None as 0) vs EasyICU positive vent_ind|fio2>21|o2_flow>0 evidence;;rrt_modality_24h=crrt.sql pre-aggregates same-timestamp modes via MAX(crrt_mode) before domain filter/sort vs EasyICU raw chartevents item 227290;;sirs_24h=sirs.sql [0,24)h sums independent per-window criteria vs EasyICU max of per-time carry-forward scores (empty windows/carry-in differ);;sirs_stock=sirs [-6,24]h closed sums independent per-window criteria vs EasyICU max of per-time carry-forward scores (empty windows/carry-in differ);;egcs_min=gcs.sql [0,24)h prior-row carry-forward and timestamp dedup vs EasyICU raw bounded egcs (1..4);;egcs_min_stock=first_day_gcs lowest-total [-6,24]h closed + gcs.sql carry-forward/dedup vs EasyICU component min [-6,24]h closed;;mgcs_min=gcs.sql [0,24)h prior-row carry-forward and timestamp dedup vs EasyICU raw bounded mgcs (1..6);;mgcs_min_stock=first_day_gcs lowest-total [-6,24]h closed + gcs.sql carry-forward/dedup vs EasyICU component min [-6,24]h closed;;vgcs_min=gcs.sql [0,24)h carry-forward/dedup and No Response-ETT->0 vs EasyICU raw bounded vgcs (1..5);;vgcs_min_stock=first_day_gcs lowest-total [-6,24]h closed + gcs.sql carry-forward/dedup/ETT->0 vs EasyICU component min [-6,24]h closed;;icp_max=icp.sql 0<icp<100 vs EasyICU bounds -10..100;;o2_flow_max=oxygen_delivery 223834+227582 with per-timestamp dedup vs EasyICU 223834 only (0..80);;vent_start_24h=[0,24)h reducer aligned; ventilation.sql chart-derived episodes (gap-split/singleton-drop) vs EasyICU procedureevents flags;;vent_start_stay=[intime,outtime] bounds aligned; ventilation.sql chart-derived episodes (gap-split/singleton-drop) vs EasyICU procedureevents flags;;vent_end_24h=[0,24)h reducer aligned; ventilation.sql chart-derived episodes (gap-split/singleton-drop) vs EasyICU procedureevents flags;;vent_end_stay=[intime,outtime] bounds aligned; ventilation.sql chart-derived episodes (gap-split/singleton-drop) vs EasyICU procedureevents flags;;height=height.sql cm+in(226730,226707) 120<h<230 vs EasyICU in(226707) 10..230;;height_stock=first_day_height rounded mean [-6,24]h closed cm+in vs EasyICU stay id_tbl in(226707);;los_hosp=icustay_detail.los_hospital has no nonnegative filter vs EasyICU rejecting reversed timestamps (dischtime<admittime);;weight_admit_strict=weight_durations AVG(admit) stay vs EasyICU weight_strict.py priority;;weight_admit_strict_stock=first_day_weight AVG(admit,<=24h) vs EasyICU weight_strict.py priority"
DEFINITION_DIFFERENCE = {
    k: _P + v for k, v in (x.split("=", 1) for x in _DD.split(";;"))
}
MAPS = {
    "rrt_modality": {"cvvh": 1, "cvvhd": 2, "cvvhdf": 3, "scuf": 4},
    "sex": {"f": 0, "female": 0, "m": 1, "male": 1},
}
_MS = "egcs gcs gcs_eyes min 1;mgcs gcs gcs_motor min 1;vgcs gcs gcs_verbal min 1;icp icp icp max 0;o2_flow oxygen_delivery o2_flow max 0"
MEAS = {a: (b, c, d, e == "1") for a, b, c, d, e in map(str.split, _MS.split(";"))}
_W24 = "x.charttime>=b.intime AND x.charttime<b.intime+INTERVAL '24 hours'"
_LOS = "SELECT s.stay_id,EXTRACT(EPOCH FROM (i.outtime-i.intime))/3600.0 AS v FROM _stays s JOIN mimiciv_icu.icustays i USING (stay_id)"
_ST = "rrt_stock|t.dialysis_active|first_day_rrt| WHERE t.dialysis_active IS NOT NULL;height|AVG(t.height)|height| GROUP BY s.stay_id;height_stock|t.height|first_day_height| WHERE t.height IS NOT NULL;los_hosp|t.los_hospital|icustay_detail|;weight_admit_strict|AVG(t.weight)|weight_durations| WHERE t.weight_type='admit' GROUP BY s.stay_id;weight_admit_strict_stock|t.weight_admit|first_day_weight| WHERE t.weight_admit IS NOT NULL;sirs_stock|t.sirs|sirs|;sex|LOWER(TRIM(t.gender))|icustay_detail|"
_B = (
    "SELECT s.stay_id,{} AS v FROM _stays s JOIN mimiciv_derived.{} t USING (stay_id){}"
)
SQL = {
    **{r[0]: _B.format(*r[1:]) for r in (x.split("|") for x in _ST.split(";"))},
    "rrt_24h": "SELECT s.stay_id,MAX(r.dialysis_active) AS v FROM _stays s JOIN mimiciv_icu.icustays i USING (stay_id) JOIN mimiciv_derived.rrt r ON r.stay_id=s.stay_id AND r.charttime>=i.intime AND r.charttime<i.intime+INTERVAL '24 hours' WHERE r.dialysis_active IS NOT NULL GROUP BY s.stay_id",
    "supp_o2_24h": "SELECT s.stay_id,MAX(CASE WHEN v.ventilation_status<>'None' THEN 1 ELSE 0 END) AS v FROM _stays s JOIN mimiciv_icu.icustays i USING (stay_id) JOIN mimiciv_derived.ventilation v ON v.stay_id=s.stay_id AND v.endtime>i.intime AND v.starttime<i.intime+INTERVAL '24 hours' GROUP BY s.stay_id",
    "sirs_24h": f"WITH b AS (SELECT i.stay_id,i.subject_id,i.intime FROM _stays s JOIN mimiciv_icu.icustays i USING (stay_id)), v AS (SELECT b.stay_id,MIN(x.temperature) tmin,MAX(x.temperature) tmax,MAX(x.heart_rate) hmax,MAX(x.resp_rate) rmax FROM b JOIN mimiciv_derived.vitalsign x ON x.stay_id=b.stay_id AND {_W24} GROUP BY b.stay_id), bg AS (SELECT b.stay_id,MIN(x.pco2) pmin FROM b JOIN mimiciv_derived.bg x ON x.subject_id=b.subject_id AND x.specimen='ART.' AND {_W24} GROUP BY b.stay_id), c AS (SELECT b.stay_id,MIN(x.wbc) wmin,MAX(x.wbc) wmax FROM b JOIN mimiciv_derived.complete_blood_count x ON x.subject_id=b.subject_id AND {_W24} GROUP BY b.stay_id), d AS (SELECT b.stay_id,MAX(x.bands) bmax FROM b JOIN mimiciv_derived.blood_differential x ON x.subject_id=b.subject_id AND {_W24} GROUP BY b.stay_id) SELECT b.stay_id,(CASE WHEN v.tmin<36.0 OR v.tmax>38.0 THEN 1 ELSE 0 END+CASE WHEN v.hmax>90.0 THEN 1 ELSE 0 END+CASE WHEN v.rmax>20.0 OR bg.pmin<32.0 THEN 1 ELSE 0 END+CASE WHEN c.wmin<4.0 OR c.wmax>12.0 OR d.bmax>10.0 THEN 1 ELSE 0 END) AS v FROM b LEFT JOIN v USING (stay_id) LEFT JOIN bg USING (stay_id) LEFT JOIN c USING (stay_id) LEFT JOIN d USING (stay_id)",
    "rrt_modality_24h": "SELECT stay_id,m AS v FROM (SELECT s.stay_id,LOWER(TRIM(c.crrt_mode)) m,ROW_NUMBER() OVER (PARTITION BY s.stay_id ORDER BY c.charttime,LOWER(TRIM(c.crrt_mode))) rn FROM _stays s JOIN mimiciv_icu.icustays i USING (stay_id) JOIN mimiciv_derived.crrt c USING (stay_id) WHERE LOWER(TRIM(c.crrt_mode)) IN ('cvvh','cvvhd','cvvhdf','scuf') AND c.charttime>=i.intime AND c.charttime<i.intime+INTERVAL '24 hours') WHERE rn=1",
}


def _q(ctx, sql: str, num: bool = True) -> pd.Series:
    if hasattr(ctx.db, "register"):
        ctx.db.register("_stays", pd.DataFrame({ID: ctx.stays.tolist()}))
    df = ctx.sql(sql)
    s = pd.Series(dtype=float) if df.empty else df.set_index(ID)["v"]
    return s.astype(float) if num else s


def _assess(ctx, spec: ConceptSpec) -> pd.Series:
    return pd.Series(True, index=_q(ctx, SQL[spec.name]).index)


def _ref(ctx, spec: ConceptSpec) -> pd.Series:
    if spec.key in MAPS:
        return _q(ctx, SQL[spec.name], False).map(MAPS[spec.key]).dropna().astype(float)
    if spec.name in SQL:
        return _q(ctx, SQL[spec.name])
    if spec.key in MEAS:
        tbl, col, agg, _ = MEAS[spec.key]
        q = _B.format(f"t.{col}", "first_day_gcs", f" WHERE t.{col} IS NOT NULL")
        if not spec.name.endswith("_stock"):
            q = f"SELECT s.stay_id,{agg.upper()}(t.{col}) AS v FROM _stays s JOIN mimiciv_icu.icustays i USING (stay_id) JOIN mimiciv_derived.{tbl} t USING (stay_id) WHERE t.{col} IS NOT NULL AND t.charttime>=i.intime AND t.charttime<i.intime+INTERVAL '24 hours' GROUP BY s.stay_id"
        return _q(ctx, q)
    col, agg = ("starttime", "MIN") if spec.key == "vent_start" else ("endtime", "MAX")
    h = f"EXTRACT(EPOCH FROM (v.{col}-i.intime))/3600.0"
    w = f"v.{col}>=i.intime AND v.{col}<=i.outtime"
    if spec.window is not None:
        w = f"{h}>={spec.window[0]} AND {h}<{spec.window[1]}"
    q = f"SELECT s.stay_id,{agg}({h}) AS v FROM _stays s JOIN mimiciv_icu.icustays i USING (stay_id) JOIN mimiciv_derived.ventilation v USING (stay_id) WHERE v.ventilation_status IN ('InvasiveVent','Tracheostomy') AND {w} GROUP BY s.stay_id"
    return _q(ctx, q)


def _kernel(ctx, spec: ConceptSpec, stays) -> pd.Series:
    empty = pd.Series(dtype=float)
    item = ctx.load([spec.key], stays, tables=True).get(spec.key)
    df = unwrap(item)
    if df is None or df.empty:
        return empty
    cols = (getattr(item, "index_column", None), "charttime", "starttime", "time")
    tc = next((c for c in cols if c and c in df.columns), None)
    if spec.key in MAPS:
        v = df[spec.key].astype("string").str.strip().str.lower().map(MAPS[spec.key])
        m = v.notna()
        if spec.window is None or tc is None:
            return v[m].groupby(df.loc[m, ID]).first().astype(float)
        t = hours(df[tc])
        m &= t.ge(spec.window[0]) & t.lt(spec.window[1])
        s = df.loc[m, [ID]].assign(_t=t[m], _v=v[m]).sort_values([ID, "_t", "_v"])
        return s.groupby(ID)["_v"].first().astype(float)
    t = hours(df[tc])
    lo, hi = (0, df[ID].map(_q(ctx, _LOS))) if spec.window is None else spec.window
    closed = spec.window is None or spec.name.endswith("_stock")
    sub = df.loc[t.ge(lo) & (t.le(hi) if closed else t.lt(hi))]
    if sub.empty:
        return empty
    if spec.key in ("vent_start", "vent_end"):
        m = sub[spec.key].fillna(False).astype(bool)
        fn = "min" if spec.key == "vent_start" else "max"
        return t[sub.index[m]].groupby(sub.loc[m, ID]).agg(fn).astype(float)
    if spec.key in ("rrt", "supp_o2"):
        b = sub[spec.key].fillna(False).astype(bool)
        return b.groupby(sub[ID]).any().astype(float)
    sub = sub.dropna(subset=[spec.key])
    return sub.groupby(ID)[spec.key].agg(spec.aggregation).astype(float)


def _specs() -> list[ConceptSpec]:
    bk = dict(categories=(0, 1), kernel=_kernel, l1=False, confusion=True)
    rk, ck = {**bk, "assessable": _assess}, {**bk, "categories": (1, 2, 3, 4)}
    vk = dict(absolute=1 / 60, relative=0.0, kernel=_kernel, l1=False, grid_hour=1.0)
    lk = dict(absolute=1 / 1440, relative=0.0, grid_hour=1 / 24)
    sk = dict(categories=(0, 1, 2, 3, 4), confusion=True)
    nk = dict(kernel=_kernel, l1=False)
    rows = [
        ("rrt_24h", "rrt", (0, 24), "max", "rrt.sql", "dict", rk),
        ("rrt_stock", "rrt", (-6, 24), "max", "first_day_rrt.sql", "dict", rk),
        ("supp_o2_24h", "supp_o2", (0, 24), "max", "ventilation.sql", "cb", bk),
        ("rrt_modality_24h", "rrt_modality", (0, 24), "max", "crrt.sql", "dict", ck),
        ("sex", "sex", None, "max", "icustay_detail.sql gender", "dict", bk),
        ("sirs_24h", "sirs", (0, 24), "max", "score/sirs.sql [0,24)h", "cb", sk),
        ("sirs_stock", "sirs", (-6, 24), "max", "sirs [-6,24]h", "cb", {**sk, **nk}),
    ]
    for k, (t, c, a, st) in MEAS.items():
        rows.append((f"{k}_{a}", k, (0, 24), a, f"{t}.{c} [0,24)h", "builder", {}))
        if st:
            rows.append((f"{k}_{a}_stock", k, (-6, 24), a, f"{t}.{c}", "builder", nk))
    for k, a in (("vent_start", "min"), ("vent_end", "max")):
        rows.append((f"{k}_24h", k, (0, 24), a, "ventilation.sql [0,24)h", "dict", vk))
        rows.append((f"{k}_stay", k, None, a, "ventilation [in,out]", "dict", vk))
    stay = "height height_stock los_hosp weight_admit_strict weight_admit_strict_stock"
    for n in stay.split():
        k = n.removesuffix("_stock")
        a, kw = ("max", lk) if k == "los_hosp" else ("mean", {})
        rows.append((n, k, None, a, f"mimic-code {n}", "dict", kw))
    dd = DEFINITION_DIFFERENCE
    return [ConceptSpec(*r[:4], _ref, dd.get(r[0], r[4]), r[5], **r[6]) for r in rows]


CONCEPTS: list[ConceptSpec] = _specs()
