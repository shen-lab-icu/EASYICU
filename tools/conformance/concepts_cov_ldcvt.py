"""Conformance specs: treatment, neuro, oxygen, anthropometrics, demographics, SIRS."""

from __future__ import annotations

import pandas as pd

from .core import ID, ConceptSpec, equal, hours, unwrap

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
        pinned = _q(ctx, q)
        return (
            _stock_gcs_reference(ctx, spec, pinned)
            if spec.key in _GCS and spec.name.endswith("_stock")
            else pinned
        )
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


# The alternate arm uses native points or independently assembled dependencies.
_OWNERS = {
    "rrt": "lane-d-renal-support",
    "supp_o2": "lane-d-respiratory-support",
    "sirs": "lane-d-clinical-scores",
    "egcs": "lane-d-neurologic-scores",
    "mgcs": "lane-d-neurologic-scores",
    "vgcs": "lane-d-neurologic-scores",
    "icp": "lane-d-neuro-monitoring",
    "vent_start": "lane-d-ventilation-episodes",
    "vent_end": "lane-d-ventilation-episodes",
    "height": "lane-d-anthropometry",
    "weight_admit_strict": "lane-d-admission-weight",
}
_GCS = {
    "egcs": (220739, 4, "gcs_eyes"),
    "mgcs": (223901, 6, "gcs_motor"),
    "vgcs": (223900, 5, "gcs_verbal"),
}
_COMPONENTS = {
    "sirs": ("temp", "hr", "resp", "pco2", "wbc", "bnd"),
    "supp_o2": ("vent_ind", "fio2", "o2_flow"),
}


def _cached(ctx, key, compute):
    if key not in ctx.scratch:
        ctx.scratch[key] = compute()
    return ctx.scratch[key]


def _source_rows(ctx, table, codes, fields, clock):
    ctx.db.register("_stays", pd.DataFrame({ID: ctx.stays}))
    return ctx.sql(f"""
        SELECT s.stay_id, epoch(e.{clock}-i.intime)/3600 AS t,
               epoch(i.outtime-i.intime)/3600 AS los, {fields}
        FROM _stays s JOIN mimiciv_icu.icustays i USING (stay_id)
        JOIN mimiciv_icu.{table} e USING (stay_id)
        WHERE e.itemid IN {tuple(codes)}
    """)


def _points(ctx, key, window, closed=False, *, include_unbounded=False):
    code, hi, _ = _GCS.get(key, (220765, 100, "icp"))
    codes = (code, 227989) if key == "icp" else (code, code)
    rows = _source_rows(ctx, "chartevents", codes, "e.valuenum AS v", "charttime")
    rows = rows.loc[rows.t.between(*window, inclusive="both" if closed else "left")]
    if key == "icp":
        native, stock = (
            rows.loc[mask].groupby(ID).v.max()
            for mask in (
                rows.v.between(-10, hi),
                rows.v.between(0, hi, inclusive="neither"),
            )
        )
        if include_unbounded:
            native = (native, rows.groupby(ID).v.max())
        return native, stock
    return rows.loc[rows.v.between(1, hi)].groupby(ID).v.min()


def _batches(stays):
    for offset in range(0, len(stays), 5000):
        yield stays[offset : offset + 5000].tolist()


def _stock_minima(ctx, stays):
    specs = [s for s in CONCEPTS if s.key in _GCS and s.name.endswith("_stock")]
    parts = [
        {s.key: _kernel(ctx, s, batch) for s in specs} for batch in _batches(stays)
    ]
    return (
        pd.concat([pd.DataFrame(part) for part in parts])
        if parts
        else pd.DataFrame(columns=list(_GCS))
    )


def _stock_gcs(ctx):
    # Rank by total alone, as in the pinned reference, and retain complete assessments.
    derived = ", ".join(col for _, _, col in _GCS.values())
    candidates = ctx.sql(f"""
        SELECT g.stay_id, {derived}
        FROM _stays s JOIN mimiciv_icu.icustays i USING (stay_id)
        JOIN mimiciv_derived.gcs g USING (stay_id)
        WHERE g.charttime BETWEEN i.intime - INTERVAL '6 hours' AND i.intime + INTERVAL '24 hours'
        QUALIFY dense_rank() OVER (PARTITION BY g.stay_id ORDER BY g.gcs NULLS FIRST) = 1
    """).drop_duplicates()
    stored = ctx.sql(
        f"SELECT stay_id, {derived} FROM _stays JOIN mimiciv_derived.first_day_gcs USING (stay_id)"
    )
    candidates.columns = [ID, *_GCS]
    stored.columns = [ID, *_GCS]
    tied = candidates.loc[candidates[ID].duplicated(keep=False)]
    columns = [ID, *_GCS]
    eligible = tied.dropna().merge(stored, on=columns)[ID].unique()
    minima = _stock_minima(ctx, eligible).dropna().rename_axis(ID).reset_index()
    selected = tied.dropna().merge(minima, on=columns)
    return selected.set_index(ID), pd.Index(tied[ID].unique())


def _stock_gcs_reference(ctx, spec, pinned):
    capable = ctx.sql("""
        SELECT EXISTS (SELECT 1 FROM information_schema.columns
                       WHERE table_schema = 'mimiciv_derived' AND table_name = 'gcs'
                         AND column_name = 'gcs') AS available
    """).at[0, "available"]
    if not capable:
        return pinned
    selected, _ = _cached(ctx, "ldcvt_gcs_ties", lambda: _stock_gcs(ctx))
    return selected[spec.key].combine_first(pinned)


def _procedure_rows(ctx, key):
    from easyicu.concept.callback_apply import _drop_excluded_statuses
    from easyicu.resources import registered_definition

    sources = registered_definition(key).sources["miiv"]
    source = next(s for s in sources if s.table == "procedureevents")
    rows = _source_rows(
        ctx, "procedureevents", source.ids, "e.statusdescription", "starttime"
    )
    return _drop_excluded_statuses(rows, source)


_STOCK_DAY = "t.charttime BETWEEN i.intime - INTERVAL '6 hours' AND i.intime + INTERVAL '24 hours'"


def _stock_replay(ctx, field, table, condition):
    scope = f"JOIN mimiciv_icu.icustays i USING (stay_id) WHERE {condition} GROUP BY s.stay_id"
    return _q(ctx, _B.format(field, table, scope))


def _rrt_alternate(ctx, spec):
    from easyicu.concept.mimic_support import support_evidence
    from easyicu.resources import registered_definition

    chart = registered_definition("rrt").sources["miiv"][0]
    rows = _source_rows(
        ctx, "chartevents", chart.ids, "e.itemid, e.value, e.valuenum", "charttime"
    )
    rows = support_evidence(rows, chart, "rrt")
    points = pd.concat(
        [rows[[ID, "t"]], _procedure_rows(ctx, "rrt")[[ID, "t"]]], ignore_index=True
    )
    closed = spec.name == "rrt_stock"
    positive = points.loc[
        points.t.between(*spec.window, inclusive="both" if closed else "left"), ID
    ]
    stock = (
        _stock_replay(ctx, "MAX(t.dialysis_active)", "rrt", _STOCK_DAY)
        if closed
        else _q(ctx, SQL["rrt_24h"])
    )
    return pd.Series(1.0, index=pd.Index(positive.unique())), stock


def _components(ctx, key):
    from easyicu.concept.callbacks import _callback_sirs, _callback_supp_o2

    callback = _callback_sirs if key == "sirs" else _callback_supp_o2
    parts = []
    for ids in _batches(ctx.stays):
        tables = ctx.load(
            list(_COMPONENTS[key]),
            ids,
            tables=True,
            interval="1h",
            aggregate=None if key == "sirs" else False,
        )
        item = callback(tables, None)
        df = unwrap(item)
        if not df.empty:
            t = hours(df[item.index_column])
            in_window = t.between(-6, 24)
            parts.append(df.loc[in_window, [ID, key]].assign(t=t[in_window]))
    return (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(columns=[ID, key, "t"])
    )


def _alternate(ctx, spec):
    key = spec.key
    if key in _GCS or key == "icp":
        replay = _points(
            ctx,
            key,
            spec.window,
            spec.name.endswith("_stock"),
            include_unbounded=key == "icp",
        )
        return replay if key == "icp" else (replay, None)
    if key == "rrt":
        return _rrt_alternate(ctx, spec)
    if key in _COMPONENTS:
        rows = _cached(ctx, ("ldcvt_components", key), lambda: _components(ctx, key))
        closed = spec.name == "sirs_stock"
        rows = rows.loc[
            rows.t.between(*spec.window, inclusive="both" if closed else "left")
        ]
        return rows.groupby(ID)[key].max().astype(float), None
    if key in ("vent_start", "vent_end"):
        rows = _procedure_rows(ctx, key)
        scope = (
            rows.t.between(*spec.window, inclusive="left")
            if spec.window
            else rows.t.ge(0) & rows.t.le(rows.los)
        )
        return rows.loc[scope].groupby(ID).t.agg(spec.aggregation), _ref(ctx, spec)
    if key == "height":
        rows = _source_rows(
            ctx, "chartevents", (226707, 226707), "e.valuenum * 2.54 AS cm", "charttime"
        )
        if spec.name == "height_stock":
            rows = rows.sort_values("t", kind="stable")
            native = rows.loc[rows.cm.between(10, 230)].groupby(ID).cm.first()
            stock = _stock_replay(ctx, "ROUND(AVG(t.height), 2)", "height", _STOCK_DAY)
            return (native, rows.groupby(ID).cm.first()), stock
        rows = rows.loc[rows.cm.between(10, 230)]
        stock = _stock_replay(ctx, "ROUND(AVG(t.height), 2)", "height", _STOCK_DAY)
        return rows.sort_values("t", kind="stable").groupby(ID).cm.first(), stock
    from easyicu.concept.weight_strict import LB_TO_KG, select_strict_weight

    rows = _source_rows(
        ctx,
        "chartevents",
        (226512, 226531, 224639),
        "e.itemid, e.valuenum",
        "charttime",
    )
    channels = {226512: "admission", 226531: "admission_lbs"}
    obs = rows.assign(
        sid=rows[ID],
        channel=rows.itemid.map(channels).fillna("fallback"),
        rank=0,
        time_h=rows.t,
        kg=rows.valuenum.where(rows.itemid.ne(226531), rows.valuenum * LB_TO_KG),
    )
    replay = (
        select_strict_weight(obs, pd.Series(ctx.stays))
        .set_index("sid")
        .weight_admit_strict
    )
    condition = (
        "t.weight_type = 'admit' AND t.starttime <= i.intime + INTERVAL '24 hours'"
    )
    stock = (
        _stock_replay(ctx, "AVG(t.weight)", "weight_durations", condition)
        if spec.name.endswith("_stock")
        else _q(ctx, SQL["weight_admit_strict"])
    )
    return replay, stock


def _agrees(ref, easy, spec):
    match = equal(ref, easy, spec)
    return match | (ref - easy).abs().le(spec.grid_hour) if spec.grid_hour else match


def _diagnose(ctx, spec, ref, easy):
    if ctx.layer not in ("L1", "L2"):
        return {}
    x, y = ref.reindex(ctx.stays), easy.reindex(ctx.stays)
    alt, check_ref = _cached(
        ctx, ("ldcvt_alternate", spec.name), lambda: _alternate(ctx, spec)
    )
    candidates = alt if isinstance(alt, tuple) else (alt,)
    witness = pd.Series(False, index=ctx.stays)
    for candidate in candidates:
        candidate = candidate.reindex(ctx.stays)
        witness |= _agrees(candidate, y, spec) & ~_agrees(x, candidate, spec)
        if spec.key in ("vent_start", "vent_end"):
            # An exact procedure replay can land on the grid boundary after float conversion.
            edge = (x - candidate).abs().sub(spec.grid_hour).abs().le(1e-9)
            witness |= edge & (candidate - y).abs().le(1e-9)
    witness &= ~_agrees(x, y, spec)
    if check_ref is not None:
        witness &= equal(x, check_ref.reindex(ctx.stays), spec)
    evidence = {spec.key: (f"definition:{_OWNERS[spec.key]}", witness)}
    if (
        spec.key in _GCS
        and spec.name.endswith("_stock")
        and "ldcvt_gcs_ties" in ctx.scratch
    ):
        _, tied = ctx.scratch["ldcvt_gcs_ties"]
        evidence["tied_minimum_gcs"] = (
            "reference:mimic-code-gcs",
            pd.Series(ctx.stays.isin(tied), index=ctx.stays),
        )
    return evidence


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
    excluded = {"height", "egcs_min", "mgcs_min"}
    return [
        ConceptSpec(
            *r[:4],
            _ref,
            dd.get(r[0], r[4]),
            r[5],
            diagnose=_diagnose if r[1] in _OWNERS and r[0] not in excluded else None,
            **r[6],
        )
        for r in rows
    ]


CONCEPTS: list[ConceptSpec] = _specs()
