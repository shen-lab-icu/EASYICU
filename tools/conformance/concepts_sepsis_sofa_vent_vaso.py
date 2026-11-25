"""Stay-level MIMIC-IV conformance for sepsis, SOFA and ICU support."""
from functools import partial
import pandas as pd

from .core import ID, ConceptSpec, equal, hours, reduce_window
DERIVED = "mimiciv_derived."
STAYS = "mimiciv_icu.icustays"
WHOLE_STAY = (0, 10_000)
CALLBACKS = "concept/callbacks.py"
SEPSIS = "scores/sepsis.py"
SOFA = dict(zip(("sofa", "resp", "coag", "liver", "cardio", "cns", "renal"),
                ("sofa", "respiration", "coagulation", "liver", "cardiovascular", "cns", "renal")))

def window_sql(time, window, clip=False):
    start, end = window
    bounds = f"{time} >= i.intime + INTERVAL '{start} hours' AND {time} < i.intime + INTERVAL '{end} hours'"
    return f"{bounds} AND {time} < i.outtime" if clip or window == WHOLE_STAY else bounds


def values(ctx, table, expression, condition="TRUE", *, ctes=""):
    query = f"""{ctes} SELECT i.stay_id, {expression} AS value
        FROM {STAYS} i LEFT JOIN {table} t ON i.stay_id = t.stay_id AND ({condition})
        GROUP BY i.stay_id"""
    return ctx.sql(query).set_index(ID).value.astype(float).reindex(ctx.stays)
def observed(ctx, spec):
    present = " OR ".join(f"t.{c} IS NOT NULL" for c in tuple(SOFA.values())[1:])
    available = ctx.sql("""SELECT
        EXISTS (SELECT 1 FROM mimiciv_derived.antibiotic WHERE stay_id IS NOT NULL)
        AND EXISTS (SELECT 1 FROM mimiciv_hosp.microbiologyevents) AS captured""").captured.item()
    return values(ctx, DERIVED + "sofa", f"count_if({present})", window_sql("t.endtime", spec.window, True)).gt(0) & available

def sepsis_reference(ctx, spec):
    si = spec.key == "susp_inf"
    time = "t.suspected_infection_time" if si else "t.sofa_time"
    positive = "t.suspected_infection = 1" if si else "t.sepsis3"
    table = DERIVED + ("suspicion_of_infection" if si else "sepsis3")
    onset = f"min(epoch({time} - i.intime) / 3600)"
    return values(ctx, table, onset if spec.name.endswith("_onset") else f"count({time}) > 0",
                  f"{positive} AND {window_sql(time, spec.window)}")
def first_positive(frame, key, window, stays, onset=False, los=None):
    time = frame.attrs.get("conformance_time") or next(c for c in ("charttime", "starttime", "time", "index_time") if c in frame)
    positive = frame.loc[frame[key].eq(True), [ID, time]].copy()
    positive[time] = hours(positive[time])
    start, end = window or (0, float("inf"))
    positive = positive.loc[positive[time].ge(start) & positive[time].lt(end)]
    if los is not None:
        positive = positive.loc[positive[time].lt(positive[ID].map(los))]
    result = positive.groupby(ID)[time].min().reindex(stays)
    return result if onset else result.notna().astype(float)
def load_frame(ctx, key, stays, grid=None):
    signature = (key, grid, tuple(stays))
    if signature not in ctx.scratch:
        ctx.scratch[signature] = ctx.load([key], stays, interval=grid, tables=True)[key]
    item = ctx.scratch[signature]
    if not isinstance(item, pd.DataFrame):
        item.data.attrs["conformance_time"] = item.index_column
        return item.data
    return item
def icu_hours(ctx):
    return ctx.sql(f"SELECT stay_id, epoch(outtime - intime) / 3600 AS los FROM {STAYS}").set_index(ID).los
def sepsis_kernel(ctx, spec, stays):
    frame = load_frame(ctx, spec.key, stays, "1h")
    los = icu_hours(ctx) if spec.window == WHOLE_STAY else None
    result = first_positive(frame, spec.key, spec.window, stays, spec.name.endswith("_onset"), los)
    if spec.name == "sep3_24h":
        vars(ctx).setdefault("sep3_positive_24h", {}).update(result.items())
    return result
def reference_only(diagnostic, ctx, *args):
    return {} if ctx.layer == "L1–L2" else diagnostic(ctx, *args)
def rescued(ref, easy, alternate, spec):
    return ~equal(ref, alternate, spec) & equal(alternate, easy.reindex(ref.index), spec)
def sepsis_alt(ctx, spec, rule):
    linked = "AND m.hadm_id = a.hadm_id" if rule == "admission linkage" else ""
    paired = f"""SELECT a.stay_id, least(a.starttime, coalesce(m.charttime, m.chartdate)) AS si
        FROM mimiciv_derived.antibiotic a JOIN mimiciv_hosp.microbiologyevents m
        ON m.subject_id = a.subject_id {linked} AND coalesce(m.charttime, m.chartdate)
        BETWEEN a.starttime - INTERVAL '72 hours' AND a.starttime + INTERVAL '24 hours' WHERE a.stay_id IS NOT NULL"""
    stock = """SELECT stay_id, suspected_infection_time AS si FROM mimiciv_derived.suspicion_of_infection
        WHERE suspected_infection = 1"""
    all_pairs = rule in ("72/24 h pairing", "admission linkage")
    ctes = f"WITH events AS (SELECT DISTINCT * FROM ({paired if all_pairs else stock}))"
    if spec.key == "susp_inf":
        return values(ctx, "events", "count(t.si) > 0", window_sql("t.si", spec.window), ctes=ctes)
    candidate = "SELECT stay_id, min(si) AS si FROM events GROUP BY stay_id" if rule == "first SI" else "SELECT * FROM events"
    baseline = ("min(s.sofa_24hours) OVER (PARTITION BY s.stay_id, c.si ORDER BY s.endtime)"
                if rule == "SOFA baseline" else "0")
    anchor = "i.intime + floor(epoch(c.si - i.intime) / 3600) * INTERVAL '1 hour'" if rule == "SOFA window" else "c.si"
    ctes += f""", candidates AS ({candidate}), scored AS (
        SELECT s.stay_id, s.endtime, c.si, s.sofa_24hours - {baseline} AS delta
        FROM candidates c JOIN {STAYS} i USING (stay_id) JOIN mimiciv_derived.sofa s ON c.stay_id = s.stay_id
        AND s.endtime >= {anchor} - INTERVAL '48 hours' AND s.endtime <= {anchor} + INTERVAL '24 hours'
    ), earliest AS (SELECT *, row_number() OVER (PARTITION BY stay_id ORDER BY si, endtime) AS rn
        FROM scored WHERE delta >= 2)"""
    return values(ctx, "earliest", "count(t.endtime) > 0",
                  f"t.rn = 1 AND {window_sql('t.endtime', spec.window)}", ctes=ctes)
def sepsis_diagnose(ctx, spec, ref, easy):
    rules = ("72/24 h pairing", "admission linkage")
    if spec.key == "sep3":
        rules += ("first SI", "SOFA baseline", "SOFA window")
    alternates = {rule: sepsis_alt(ctx, spec, rule) for rule in rules}
    easy = easy.reindex(ref.index)
    explicit_zero, result = easy.eq(0), {}
    if ctx.layer == "L1" and spec.name == "sep3_24h":
        evidence = pd.Series(getattr(ctx, "sep3_positive_24h", {}), dtype=float).reindex(ref.index)
        missing = easy.isna() & evidence.eq(0)
        result["builder_positive_only_absence"] = "builder:tools_data", ref.eq(0) & missing
        easy = easy.mask(missing, 0)
    result.update({rule: (f"kernel:{SEPSIS}", rescued(ref, easy, alt, spec)) for rule, alt in alternates.items()})
    owner, linked = result["admission linkage"]
    result["admission linkage"] = owner, linked & ~equal(alternates["admission linkage"], alternates["72/24 h pairing"], spec)
    if spec.key == "sep3":
        result["absence-as-zero"] = "builder:pi_engine/tools_data.py", explicit_zero & ~observed(ctx, spec)
    return result
def sepsis_specs():
    definition = ("Stock sepsis3.sql at SOFA onset against sep3 (first SI, cumulative-minimum delta ≥2); "
                  "stock suspicion_of_infection.sql against susp_inf (72 h culture-first, 24 h antibiotic-first). "
                  "Whole-stay L1 uses [0,10000) h with max; reference and kernel clip to ICU discharge.")
    for name, key, window in (("sep3_stay", "sep3", WHOLE_STAY), ("sep3_24h", "sep3", (0, 24)),
                              ("susp_inf_stay", "susp_inf", WHOLE_STAY), ("sep3_onset", "sep3", WHOLE_STAY)):
        onset = name.endswith("_onset")
        yield ConceptSpec(name, key, window, "max", sepsis_reference, definition, SEPSIS,
                          categories=() if onset else (0, 1), kernel=sepsis_kernel,
                          diagnose=None if onset else partial(reference_only, sepsis_diagnose), confusion=not onset, l1=not onset,
                          relative=0., grid_hour=1. if onset else None,
                          assessable=observed if key == "sep3" and not onset else None)

def sofa_ref(ctx, spec, mode="primary"):
    field = SOFA[spec.key.removeprefix("sofa_")]
    if mode == "stock":
        return values(ctx, DERIVED + "first_day_sofa", f"max(t.{field})")
    point = " + ".join(f"coalesce(t.{c},0)" for c in tuple(SOFA.values())[1:])
    term = (point if field == "sofa" else f"t.{field}") if mode == "point" else f"t.{field}_24hours"
    window = (-6, 24) if mode == "lookback" else spec.window
    return values(ctx, DERIVED + "sofa", f"max({term})", window_sql("t.endtime", window, mode == "clipped"))
def point_kernel(ctx, spec, stays):
    frame = load_frame(ctx, spec.key, stays, None if spec.key == "norepi_rate" else "1h")
    if spec.key == "vaso_ind":
        return first_positive(frame, spec.key, spec.window, stays)
    time = frame.attrs.get("conformance_time") or "charttime"
    return reduce_window(frame, spec.key, spec.window, spec.aggregation, time)
def sofa_diagnose(ctx, spec, ref, easy):
    variants = {"point vs rolling SOFA": "point", "ICU-discharge clip": "clipped"}
    if spec.name.endswith("_stock"):
        variants.update({"SOFA pre-ICU lookback": "lookback", "stock first-day definition": "primary"})
    easy = easy.reindex(ref.index)
    normal = ((ref.eq(0) & easy.isna()) | (ref.isna() & easy.eq(0))) & (spec.key != "sofa")
    result = {label: ("reference-choice", rescued(ref, easy, sofa_ref(ctx, spec, mode), spec) & ~normal)
              for label, mode in variants.items()}
    if spec.key != "sofa":
        result["convention: missing=normal (disclosed)"] = "reference-choice", normal
    return result
def ventilation_ref(ctx, spec, broaden=False):
    invasive = "('InvasiveVent', 'Tracheostomy')" if broaden else "('InvasiveVent')"
    niv = "('NonInvasiveVent', 'HFNC')" if broaden else "('NonInvasiveVent')"
    if spec.name.endswith("_class"):
        expr = f"coalesce(bit_or(CASE WHEN t.ventilation_status IN {invasive} THEN 1 WHEN t.ventilation_status IN {niv} THEN 2 ELSE 0 END), 0)"
    elif spec.name.endswith("_hours"):
        expr = "coalesce(sum(epoch(least(t.endtime, i.outtime) - greatest(t.starttime, i.intime)) / 3600) FILTER (WHERE t.starttime IS NOT NULL), 0)"
    else:
        expr = "count(t.starttime) > 0"
    high = "i.outtime" if spec.window == WHOLE_STAY else "least(i.outtime, i.intime + INTERVAL '24 hours')"
    cond = f"t.endtime > i.intime AND t.starttime < {high} AND t.endtime > t.starttime"
    if not spec.name.endswith("_class"):
        cond += f" AND t.ventilation_status IN {invasive}"
    return values(ctx, DERIVED + "ventilation", expr, cond)
def interval_hours(frame):
    intervals = frame.sort_values([ID, "lo", "hi"])
    prior = intervals.groupby(ID).hi.cummax().groupby(intervals[ID]).shift()
    overlap_start = intervals.lo.where(prior.isna() | intervals.lo.ge(prior), prior)
    return (intervals.hi - overlap_start).clip(lower=0).groupby(intervals[ID]).sum()
def ventilation_kernel(ctx, spec, stays):
    frame = load_frame(ctx, spec.key, stays)
    time = frame.attrs.get("conformance_time") or ("starttime" if spec.key == "vent_ind" else "charttime")
    start = hours(frame[time])
    end = hours(frame.endtime) if "endtime" in frame else start + hours(frame.dur_var)
    los = frame[ID].map(icu_hours(ctx))
    end = end.clip(upper=los)
    intervals = frame.assign(lo=start.clip(lower=0), hi=end)
    # Missing ICU outtime: SQL `starttime < outtime` is NULL, so no interval qualifies.
    intervals = intervals.loc[intervals.hi.gt(intervals.lo) & los.notna()]
    if spec.key == "vent_ind":
        result = intervals[spec.key].eq(True).where(intervals.lo.lt(24), False).groupby(intervals[ID]).max()
    else:
        classes = intervals[spec.key].map({"invasive": 1, "noninvasive": 2, "invasive|noninvasive": 3}).fillna(0).astype(int)
        invasive = classes.mod(2).eq(1)
        if spec.name.endswith("_hours"):
            result = interval_hours(intervals.loc[invasive])
        else:
            result = invasive.groupby(intervals[ID]).any() + 2 * classes.ge(2).groupby(intervals[ID]).any()
    return result.reindex(stays, fill_value=0).astype(float)

def ventilation_diagnose(ctx, spec, ref, easy):
    return {"tracheostomy/HFNC mapped to support classes":
            ("reference-choice", rescued(ref, easy, ventilation_ref(ctx, spec, broaden=True), spec))}

def vaso_ref(ctx, spec, mode="primary"):
    options = {"norepi_equiv": ("norepinephrine_equivalent_dose", "t.norepinephrine_equivalent_dose"),
               "vaso_ind": ("vasoactive_agent", "greatest(t.norepinephrine,t.epinephrine,t.dopamine,t.phenylephrine,t.vasopressin)"),
               "norepi_rate": ("norepinephrine", "t.vaso_rate")}
    table, field = options[spec.key]
    ctes = ""
    if mode == "factors":
        table = "vasoactive_agent"
        field = "coalesce(t.norepinephrine,0)+coalesce(t.epinephrine,0)+coalesce(t.dopamine,0)/150+coalesce(t.phenylephrine,0)/10+coalesce(t.vasopressin,0)/0.4"
    if mode == "drug set":
        field = f"greatest({field}, t.dobutamine)"
    if mode in ("weight", "units"):
        normalized = ("n.vaso_rate / coalesce(nullif(e.patientweight, 0), w.weight)"
                      if mode == "units" else "n.vaso_rate / w.weight")
        ctes = f"""WITH reweighted AS (
            SELECT n.stay_id, n.starttime, n.endtime, coalesce(
              CASE WHEN e.rateuom IN ('mcg/min', 'ug/min') THEN {normalized}
                   WHEN e.rateuom = 'mg/min' THEN 1000 * {normalized} END, n.vaso_rate) AS vaso_rate
            FROM mimiciv_derived.norepinephrine n LEFT JOIN mimiciv_icu.inputevents e
              USING (stay_id, linkorderid, starttime, endtime)
            LEFT JOIN mimiciv_derived.weight_durations w ON w.stay_id = n.stay_id
              AND n.starttime >= w.starttime AND n.starttime < w.endtime AND w.weight > 0)"""
    overlap = "t.endtime > i.intime AND t.starttime < i.intime + INTERVAL '24 hours' AND t.endtime > t.starttime"
    condition = window_sql("t.starttime", spec.window) if mode == "starts" else overlap
    if mode == "factors":
        condition += " AND greatest(t.norepinephrine,t.epinephrine,t.dopamine,t.vasopressin,t.phenylephrine) IS NOT NULL"
    return values(ctx, "reweighted" if ctes else DERIVED + table,
                  f"coalesce(max({field}) > 0, false)" if spec.key == "vaso_ind" else f"max({field}) FILTER (WHERE t.starttime IS NOT NULL)",
                  condition, ctes=ctes)
def vaso_diagnose(ctx, spec, ref, easy):
    variants = {"norepi_equiv": ("factors",), "vaso_ind": ("drug set",), "norepi_rate": ("units", "weight")}
    alternates = {mode: vaso_ref(ctx, spec, mode) for mode in ("starts", *variants[spec.key])}
    if "weight" in alternates:
        alt = alternates["weight"].where(~equal(alternates["weight"], alternates["units"], spec), ref)
        alternates["weight"] = alt
    return {mode: ("reference-choice" if mode == "weight" else f"kernel:{CALLBACKS}",
                   rescued(ref, easy, alt, spec)) for mode, alt in alternates.items()}
CONCEPTS = list(sepsis_specs())
for suffix in SOFA:
    key = "sofa" if suffix == "sofa" else f"sofa_{suffix}"
    for label, end in (("24h", 24), ("168h", 168), ("stock", 24)):
        CONCEPTS.append(ConceptSpec(f"{key}_{label}", key, (0, end), "max",
            partial(sofa_ref, mode="stock" if label == "stock" else "primary"),
            "Max stock hourly 24-hour SOFA vs registered EasyICU score; stock first_day_sofa secondary.",
            CALLBACKS, relative=0., kernel=point_kernel, diagnose=partial(reference_only, sofa_diagnose)))
for name, key, window, levels in (("vent_24h", "vent_ind", (0, 24), (0, 1)),
                                 ("vent_hours", "mech_vent", WHOLE_STAY, ()),
                                 ("vent_class", "mech_vent", WHOLE_STAY, (0, 1, 2, 3))):
    CONCEPTS.append(ConceptSpec(name, key, window, "max", ventilation_ref,
        "Stock charted ventilation; procedure intervals and vent_start/vent_end paired by vent_ind. Class bits invasive=1, NIV=2.",
        CALLBACKS, categories=levels, absolute=1., relative=0., kernel=ventilation_kernel,
        diagnose=partial(reference_only, ventilation_diagnose), l1=False, confusion=bool(levels)))
for key in ("norepi_equiv", "vaso_ind", "norepi_rate"):
    CONCEPTS.append(ConceptSpec(f"{key}_24h", key, (0, 24), "max", vaso_ref,
        "Stock NEE, five pressor agents, or norepinephrine rate (mcg/kg/min) by interval overlap; registered EasyICU maximum.",
        CALLBACKS, categories=(0, 1) if key == "vaso_ind" else (), absolute=.001,
        kernel=point_kernel, diagnose=partial(reference_only, vaso_diagnose), confusion=key == "vaso_ind"))
