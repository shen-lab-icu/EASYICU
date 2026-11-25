from dataclasses import replace
from pathlib import Path
import pandas as pd
from .core import ID, ConceptSpec, compare_tables, equal, hours, r10, reduce_window

KDIGO = "easyicu/scores/kdigo_aki.py"
STAGES = {
    "kdigo_aki": ("kdigo_aki", "aki_stage"),
    "aki_stage_creat_reference": ("kdigo_creat", "aki_stage_creat"),
    "aki_stage_uo_reference": ("kdigo_uo", "aki_stage_uo"),
    "aki_stage_rrt_reference": ("kdigo_rrt", "aki_stage_crrt"),
}
BASELINES = ["creat_low_past_48hr", "creat_low_past_7day"]
TICK = "DATE_DIFF('second', s.intime, d.charttime)"
PROPOSALS = {
    "aki": "src/easyicu/pi_engine/builder_aki.py:49 Match criterion assessment by mode.",
    "creat": "src/easyicu/scores/kdigo_aki.py:303 Match selectors and baselines on the same chart grid.",
    "uo": "src/easyicu/scores/kdigo_aki.py:719 Match weight provenance, volume and coverage.",
    "rrt": "src/easyicu/scores/kdigo_aki.py:1061 Track positive-only CRRT separately from active dialysis.",
    "clip": "src/easyicu/pi_engine/tools_data.py:369 Apply the WF1 terminal boundary.",
    "urine": "src/easyicu/concept/callbacks.py:5657 Expose a fixed-window urine sum.",
    "weight": "src/easyicu/data/concept-dict.json:30326 Match admission weight and its unit.",
}
def sql_asset(ctx, name, params=None):
    return ctx.sql(Path(__file__).with_name(f"{name}.sql").read_text(), params).set_index(ID)
def stock(ctx, spec, table, select, suffix="", predicate="TRUE"):
    return ctx.sql(f"""SELECT d.stay_id, {select} FROM mimiciv_derived.{table} d
        JOIN mimiciv_icu.icustays s USING (stay_id) WHERE d.charttime >= s.intime + (? * INTERVAL '1 hour')
        AND d.charttime < s.intime + (? * INTERVAL '1 hour') AND ({predicate}) {suffix}""", spec.window).set_index(ID)
def load(ctx, key, batch):
    frames = ctx.scratch["batch_frames"]
    if key not in frames:
        frames[key] = ctx.load([key], batch).get(key)
    return frames[key]
def stage_reference(ctx, spec):
    cache = ("stage_reference", spec.key, spec.window)
    if cache not in ctx.scratch:
        name, _ = STAGES[spec.key]
        if name == "kdigo_rrt":
            data = sql_asset(ctx, "rrt_reference", spec.window)
        else:
            data = sql_asset(ctx, "kdigo_reference", [name, name, *spec.window])
            if name != "kdigo_aki":
                data = data.drop(columns=["urine_only_stage", "crrt_only_stage"])
        ctx.scratch[cache] = data
    return ctx.scratch[cache]["value"]
def stage_kernel(ctx, spec, batch):
    from easyicu.pi_engine.builder_aki import apply_aki_mode
    frame = load(ctx, "kdigo_aki", batch)
    if frame is None or frame.empty:
        return pd.Series(dtype=float)
    frame = frame.rename(columns={"aki_stage_reference": "kdigo_aki"})
    values, _ = apply_aki_mode(frame, spec.key, ID, "charttime", spec.missing_components)
    return reduce_window(frame.assign(**{spec.key: values}), spec.key, spec.window, "max")
def assessable(ctx, spec):
    return ctx.scratch["stage_reference", spec.key, spec.window]["seen"].fillna(False).astype(bool)
def stage_diagnose(ctx, spec, ref, easy):
    if ctx.layer == "L1–L2":
        return {}
    x, y = ref.reindex(ctx.stays), easy.reindex(ctx.stays)
    mode = ("aki_mode", ctx.layer, spec.key, spec.window)
    if spec.missing_components == "available_criteria":
        ctx.scratch[mode] = y
    elif mode in ctx.scratch:
        frames = [v.astype(float).rename("value").reset_index() for v in (ctx.scratch.pop(mode), y)]
        changed = compare_tables(*frames)["per_col"]["value"]["rows_unequal"]
        note = f"{ctx.layer} mode delta · {STAGES[spec.key][0]} {spec.window} h · affected count {r10(changed)}"
        ctx.scratch.setdefault("report_notes", []).append(note)
    calc = ctx.scratch["stage_reference", spec.key, spec.window].reindex(ctx.stays)
    probes = {label: ("reference-choice", equal(calc[label], y, spec))
              for label in calc.columns.difference(["value", "seen"])}
    if spec.key == "aki_stage_rrt_reference":
        probes["rrt_zero_vs_na_positive_only"] = ("reference-choice", (x.eq(0) & y.isna()) | (y.eq(0) & x.isna()))
    return probes
def stage_specs():
    for key, (name, field) in STAGES.items():
        fixes = {"*": PROPOSALS[name.split("_")[-1]], "icu_discharge_clip": PROPOSALS["clip"],
                 "urine_only_stage": PROPOSALS["uo"], "crrt_only_stage": PROPOSALS["rrt"], "L1–L2": PROPOSALS["aki"]}
        for end in (48, 168):
            for mode in ("available_criteria", "coalesced"):
                suffix = "_coalesced" if mode == "coalesced" else ""
                text = f"Stock `organfailure/kdigo_stages.sql` max of {field}. Both EasyICU paths use {mode}."
                if name == "kdigo_rrt":
                    text += " Primary uses recorded mode from `treatment/crrt.sql`. Active `treatment/rrt.sql` is a sensitivity probe."
                yield ConceptSpec(name+suffix, key, (0,end), "max", stage_reference, text, KDIGO, (0,1,2,3),
                                  kernel=stage_kernel, diagnose=stage_diagnose, confusion=True, missing_components=mode,
                                  fixes=fixes, assessable=assessable)
def urine_reference(ctx, spec):
    return stock(ctx, spec, "urine_output", "SUM(urineoutput) AS value", "GROUP BY d.stay_id")["value"]
def urine_events(ctx, spec, batch):
    return reduce_window(load(ctx, "kdigo_urine_input", batch), "kdigo_urine_input", spec.window, "sum")
def urine_volume(ctx, spec, batch):
    ctx.scratch.setdefault("urine_event_sums", []).append(urine_events(ctx, spec, batch))
    return reduce_window(load(ctx, spec.key, batch), spec.key, spec.window, "max")
def urine_diagnose(ctx, spec, ref, easy):
    sums = ctx.scratch.get("urine_event_sums")
    if ctx.layer == "L1–L2" or not sums:
        return {}
    fixed = pd.concat(sums).reindex(ctx.stays)
    return {"trailing_vs_fixed_window": ("reference-choice", fixed.notna() & equal(ref.reindex(ctx.stays), fixed, spec))}
def project(frame, fields, width=3600):
    tick = (3600 * hours(frame["charttime"])).round().floordiv(width)
    return frame[[ID,*fields]].assign(tick=tick).groupby([ID,"tick"], as_index=False)[fields].mean()
def creat_reference(ctx, spec):
    field = spec.name
    timeline = field == "creatinine_baselines_timeline"
    predicate = " OR ".join(f"d.{key} IS NOT NULL" for key in BASELINES) if timeline else f"d.{field} IS NOT NULL"
    fields = BASELINES if timeline else [field]
    raw = stock(ctx, spec, "kdigo_creatinine", f"{TICK} AS second, {', '.join(fields)}", predicate=predicate).reset_index()
    grid = raw.assign(tick=raw["second"].floordiv(3600)).groupby([ID,"tick"], as_index=False)
    grid = grid.agg({**dict.fromkeys(fields,"mean"), "second":"max"})
    grid = grid if timeline else grid.sort_values("tick").groupby(ID, sort=False).tail(1)
    ctx.scratch[field] = (grid, [])
    return pd.Series(1, index=pd.Index(grid[ID].unique(), name=ID)) if timeline else grid.set_index(ID)[field]
def creat_kernel(ctx, spec, batch):
    field = spec.name
    timeline = field == "creatinine_baselines_timeline"
    grid, audits = ctx.scratch[field]
    grid = grid.loc[grid[ID].isin(batch)]
    frame = load(ctx, spec.key, batch)
    if frame is None or frame.empty:
        return pd.Series(dtype=float)
    fields = BASELINES if timeline else [field]
    def values(width, anchor):
        pair = anchor.merge(project(frame, fields, width), on=[ID,"tick"], how="left", suffixes=("_ref","_easy"))
        if not timeline:
            return pair.set_index(ID)[f"{field}_easy"]
        matches = [equal(pair[f"{k}_ref"], pair[f"{k}_easy"], replace(spec,categories=())) for k in fields]
        return (matches[0] & matches[1]).groupby(pair[ID]).all()
    audits.append(values(1, grid.assign(tick=grid["second"])).rename("exact"))
    return values(3600, grid).astype(float)
def creat_diagnose(ctx, spec, ref, easy):
    if ctx.layer != "L2" or not ctx.scratch.get(spec.name, (None,[]))[1]:
        return {}
    grid, parts = ctx.scratch[spec.name]
    x, y, direct = ref.reindex(ctx.stays), easy.reindex(ctx.stays), pd.concat(parts).reindex(ctx.stays)
    n = (x.notna() & equal(x,y,spec) & ~equal(x,direct,spec)).sum()
    ctx.scratch.setdefault("report_notes", []).append(f"{spec.name} · grid reconciliation count {r10(n)} · design: hourly grid")
    if spec.categories:
        return {}
    if "crea_probes" not in ctx.scratch:
        ctx.scratch["crea_probes"] = sql_asset(ctx, "creatinine_probes").reset_index()
    data = ctx.scratch["crea_probes"].rename(columns={"hour":"tick"})
    probes = grid[[ID,"tick"]].merge(data[[ID,"tick","probe",spec.name]], on=[ID,"tick"]).set_index(ID)
    return {f"creatinine_{label}": ("reference-choice", equal(data[spec.name].reindex(ctx.stays), y, spec))
            for label, data in probes.groupby("probe")}
def rate_reference(ctx, spec):
    suffix = spec.name.removeprefix("uo_rt_")
    select = f"{TICK} AS second, {spec.name} AS value, weight, uo_tm_{suffix} AS coverage, urineoutput_{suffix} AS volume"
    last = "QUALIFY ROW_NUMBER() OVER (PARTITION BY d.stay_id ORDER BY d.charttime DESC, value) = 1"
    data = stock(ctx,spec,"kdigo_uo",select,last,f"d.{spec.name} IS NOT NULL")
    ctx.scratch[spec.name] = (data, [])
    return data["value"]
def rate_kernel(ctx, spec, batch):
    anchors, probes = ctx.scratch[spec.name]
    anchor = anchors.loc[anchors.index.isin(batch)].reset_index()
    frame = load(ctx, spec.key, batch)
    if frame is None or frame.empty:
        return pd.Series(dtype=float)
    pair = anchor.assign(tick=anchor["second"].floordiv(3600)).merge(
        project(frame,[spec.name]), on=[ID,"tick"], how="left").set_index(ID)
    weight = load(ctx,"weight",batch).set_index(ID)["weight"].reindex(pair.index)
    duration = int(spec.name.removeprefix("uo_rt_").removesuffix("hr"))
    eligible = pair["coverage"].ge(duration) & ((duration != 6) | pair["coverage"].lt(12))
    probes.append((pair["volume"] / weight / pair["coverage"]).round(4).where(eligible & weight.gt(0)))
    return pair[spec.name]
def rate_diagnose(ctx, spec, ref, easy):
    _, probes = ctx.scratch.get(spec.name, (None,[]))
    if ctx.layer != "L2" or not probes:
        return {}
    observed = easy.reindex(ctx.stays)
    subset = equal(pd.concat(probes).reindex(ctx.stays), observed, spec)
    if "trimmed_urine" not in ctx.scratch:
        ctx.scratch["trimmed_urine"] = sql_asset(ctx,"urine_trimmed_reference")
    duration = int(spec.name.removeprefix("uo_rt_").removesuffix("hr"))
    trimmed = ctx.scratch["trimmed_urine"].query("hours == @duration")["rate"].reindex(ctx.stays)
    return {"weight_source": ("reference-choice", subset), "coverage_hours": ("reference-choice", equal(trimmed,observed,spec))}
def weight_reference(ctx, spec):
    data = sql_asset(ctx, "weight_reference")
    ctx.scratch["weight_comparison"] = data
    return data["value"]
def weight_diagnose(ctx, spec, ref, easy):
    if ctx.layer == "L1–L2":
        return {}
    data = ctx.scratch["weight_comparison"].reindex(ctx.stays)
    return {key: ("reference-choice", data[key].notna() & equal(data[key],easy.reindex(ctx.stays),spec))
            for key in ("daily_weight","converted_pounds")}
def renal_spec(name, key, window, reference, text, proposal, **kwargs):
    return ConceptSpec(name,key,window,"max",reference,text,PROPOSALS[proposal].split(":",1)[0].removeprefix("src/"),fixes={"*":PROPOSALS[proposal]},**kwargs)
CONCEPTS = [
    *[renal_spec(f,"kdigo_creat",(0,168),creat_reference, "Stock kdigo_creatinine.sql, last observed hour (mg/dL).",
                 "creat",l1=False,kernel=creat_kernel,diagnose=creat_diagnose) for f in BASELINES],
    renal_spec("creatinine_baselines_timeline","kdigo_creat",(0,168),creat_reference, "Stock baselines at all observed hours.",
               "creat",l1=False,kernel=creat_kernel,diagnose=creat_diagnose,categories=(0,1)),
    *stage_specs(),
    renal_spec("urine_24h","urine24",(0,24),urine_reference,
               "Stock measurement/urine_output.sql fixed sum vs agent trailing urine24 maximum (mL).",
               "urine",kernel=urine_volume,diagnose=urine_diagnose),
    ConceptSpec("urine_24h_events","kdigo_urine_input",(0,24),"sum",urine_reference,
                "Stock measurement/urine_output.sql vs fixed kernel event sum (mL).",KDIGO,
                kernel=urine_events,l1=False,fixes={"*":PROPOSALS["urine"]}),
    *[renal_spec(f"uo_rt_{d}hr","kdigo_uo",(0,168),rate_reference,
                 "Stock kdigo_uo.sql at last observed charttime vs EasyICU at the matched hour (mL/kg/h).",
                 "uo",kernel=rate_kernel,diagnose=rate_diagnose,l1=False) for d in (6,12,24)],
    renal_spec("weight","weight",None,weight_reference,"Stock weight_durations.sql admission or first weight (kg).",
               "weight",diagnose=weight_diagnose),
]
