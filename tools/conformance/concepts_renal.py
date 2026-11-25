from dataclasses import replace
import numpy as np
import pandas as pd
from .core import ID, ConceptSpec, compare_tables, equal, hours, r10, reduce_window
KDIGO = "easyicu/scores/kdigo_aki.py"
CALLBACKS = "easyicu/concept/callbacks.py"
STAGES = {
    "kdigo_aki": ("aki_stage", "kdigo_aki", "aki_stage_reference", "kdigo_aki"),
    "aki_stage_creat_reference": ("aki_stage_creat", "kdigo_creat", "aki_stage_creat", "kdigo_creat"),
    "aki_stage_uo_reference": ("aki_stage_uo", "kdigo_uo", "aki_stage_uo", "kdigo_uo"),
    "aki_stage_rrt_reference": ("aki_stage_crrt", "aki_stage_rrt", "aki_stage_rrt", "kdigo_rrt"),
}
CREAT_ASSESSED = "COALESCE(creat_low_past_48hr, creat_low_past_7day) IS NOT NULL"
PROPOSALS = {
    "reference": "src/easyicu/pi_engine/builder_aki.py:49 Apply the declared criterion assessment rule.",
    "creat": "src/easyicu/scores/kdigo_aki.py:303 Align baseline lookback and compare on the same chart grid.",
    "uo": "src/easyicu/scores/kdigo_aki.py:719 Match weight provenance and coverage before staging.",
    "rrt": "src/easyicu/scores/kdigo_aki.py:1061 Separate documented negatives from absent RRT evidence.",
    "clip": "src/easyicu/pi_engine/tools_data.py:369 Apply the WF1 terminal boundary.",
    "urine": "src/easyicu/concept/callbacks.py:5657 Expose a fixed-window sum with declared coverage.",
    "weight": "src/easyicu/data/concept-dict.json:30326 Compare weight selection on the same chart grid.",
}
BASELINES = ["creat_low_past_48hr", "creat_low_past_7day"]
TICK = "DATE_DIFF('second', s.intime, d.charttime) AS tick"
def load(ctx, key, batch, interval=None):
    frames = ctx.scratch["batch_frames"]
    cache_key = key, interval
    if cache_key not in frames:
        frames[cache_key] = ctx.load([key], batch, interval=interval).get(key)
    return frames[cache_key]
def stock(ctx, spec, table, select, suffix=""):
    return ctx.sql(f"""
        SELECT d.stay_id, {select}
        FROM mimiciv_derived.{table} d JOIN mimiciv_icu.icustays s USING (stay_id)
        WHERE d.charttime >= s.intime + (? * INTERVAL '1 hour')
          AND d.charttime < s.intime + (? * INTERVAL '1 hour')
        {suffix}""", spec.window or (0, 168)).set_index(ID)
def stage_reference(ctx, spec):
    stage, *_ = STAGES[spec.key]
    rule = {"aki_stage": f"{stage} > 0 OR (aki_stage_creat = 0 AND {CREAT_ASSESSED})",
            "aki_stage_creat": f"{stage} > 0 OR {CREAT_ASSESSED}",
            "aki_stage_uo": f"{stage} > 0 OR COALESCE(uo_rt_6hr, uo_rt_12hr, uo_rt_24hr) IS NOT NULL",
            "aki_stage_crrt": f"{stage} > 0"}[stage]
    cache = ("stage_reference", spec.key, spec.window)
    if cache not in ctx.scratch:
        alternatives = {"icu_discharge_clip": f"MAX({stage}) FILTER (WHERE d.charttime < s.outtime)"}
        if stage == "aki_stage":
            alternatives.update(
                urine_only_stage="MAX(GREATEST(COALESCE(aki_stage_creat, 0), COALESCE(aki_stage_crrt, 0)))",
                crrt_only_stage="MAX(GREATEST(COALESCE(aki_stage_creat, 0), COALESCE(aki_stage_uo, 0)))",
                zero_without_assessed_negative_creatinine=f"MAX(CASE WHEN {rule} THEN aki_stage END)")
        select = ", ".join(f"{expr} AS {label}" for label, expr in alternatives.items())
        query = f"MAX({stage}) AS value, BOOL_OR({rule}) AS seen, {select}"
        ctx.scratch[cache] = stock(ctx, spec, "kdigo_stages", query, "GROUP BY d.stay_id")
    return ctx.scratch[cache]["value"]
def stage_kernel(ctx, spec, batch):
    _, key, column, _ = STAGES[spec.key]
    frame = load(ctx, key, batch, "1h")
    return reduce_window(frame, column, spec.window, "max") if frame is not None else pd.Series(dtype=float)
def stage_assessable(ctx, spec):
    return ctx.scratch["stage_reference", spec.key, spec.window]["seen"].fillna(False).astype(bool)
def stage_diagnose(ctx, spec, ref, easy):
    x, y = ref.reindex(ctx.stays), easy.reindex(ctx.stays)
    labels = {}
    if ctx.layer == "L1":
        mode_key = ("aki_mode", spec.key, spec.window)
        if spec.missing_components == "available_criteria":
            ctx.scratch[mode_key] = y
        elif mode_key in ctx.scratch:
            frames = [v.astype(float).rename("value").reset_index() for v in (ctx.scratch.pop(mode_key), y)]
            changed = compare_tables(*frames)["per_col"]["value"]["rows_unequal"]
            ctx.scratch.setdefault("report_notes", []).append(
                f"L1 mode delta · {spec.name.removesuffix('_coalesced')} [0,{spec.window[1]}) h · affected count {r10(changed)}")
    if spec.key == "aki_stage_rrt_reference":
        reconciled = (x.eq(0) & y.isna()) | (y.eq(0) & x.isna())
        labels["rrt_zero_vs_na_positive_only"] = ("reference-choice", reconciled)
    if ctx.layer == "L1–L2":
        return labels
    calc = ctx.scratch["stage_reference", spec.key, spec.window].reindex(ctx.stays)
    for label in calc.columns.difference(["value", "seen"]):
        labels[label] = ("reference-choice", equal(calc[label], y, spec))
    return labels
def stage_specs():
    for key, (stage, load_key, column, label) in STAGES.items():
        fixes = {"*": PROPOSALS[{"aki_stage": "reference", "aki_stage_creat": "creat",
                                "aki_stage_uo": "uo", "aki_stage_crrt": "rrt"}[stage]],
                 "icu_discharge_clip": PROPOSALS["clip"], "zero_without_assessed_negative_creatinine": PROPOSALS["reference"],
                 "urine_only_stage": PROPOSALS["uo"], "crrt_only_stage": PROPOSALS["rrt"],
                 "L1–L2": PROPOSALS["reference"]}
        for end in (48, 168):
            for mode in ("available_criteria", "coalesced"):
                name = label + ("_coalesced" if mode == "coalesced" else "")
                text = (f"Stock `organfailure/kdigo_stages.sql` max of {stage}. L1 uses {mode}. "
                        f"L2 takes max of hourly {load_key}.{column}. The discharge probe evaluates part of WF1 clipping. "
                        "WF1 stage zero requires assessed-negative creatinine. Stock RRT uses documented CRRT mode.")
                yield ConceptSpec(name, key, (0, end), "max", stage_reference, text, KDIGO, (0, 1, 2, 3),
                                  kernel=stage_kernel, diagnose=stage_diagnose, confusion=True,
                                  missing_components=mode, fixes=fixes, assessable=stage_assessable)
def urine_reference(ctx, spec):
    return stock(ctx, spec, "urine_output", "SUM(urineoutput) AS value", "GROUP BY d.stay_id")["value"]
def urine_events(ctx, spec, batch):
    frame = load(ctx, "kdigo_urine_input", batch)
    return reduce_window(frame, "kdigo_urine_input", spec.window, "sum") if frame is not None else pd.Series(dtype=float)
def urine_volume(ctx, spec, batch):
    ctx.scratch.setdefault("urine_event_sums", []).append(urine_events(ctx, spec, batch))
    frame = load(ctx, spec.key, batch, "1h")
    return reduce_window(frame, spec.key, spec.window, "max") if frame is not None else pd.Series(dtype=float)
def urine_diagnose(ctx, spec, ref, easy):
    if ctx.layer == "L1–L2":
        return {}
    sums = pd.concat(ctx.scratch.get("urine_event_sums", []) or [pd.Series(dtype=float)]).reindex(ctx.stays)
    return {"trailing_vs_fixed_window": ("reference-choice", sums.notna() & equal(ref.reindex(ctx.stays), sums, spec))}
def projection(frame, fields):
    data = frame[[ID, *fields]].copy()
    data["tick"] = (3600 * hours(frame["charttime"])).round()
    return data.groupby([ID, "tick"], as_index=False)[fields].mean()
def anchor_reference(ctx, spec):
    table, fields = ("kdigo_creatinine" if spec.key == "kdigo_creat" else "kdigo_uo"), ""
    if spec.key == "kdigo_uo":
        duration = spec.name.removeprefix("uo_rt_")
        fields = f", weight, uo_tm_{duration} AS coverage, urineoutput_{duration} AS volume"
    data = stock(ctx, spec, table, f"{TICK}, {spec.name} AS value{fields}",
                 "QUALIFY ROW_NUMBER() OVER (PARTITION BY d.stay_id ORDER BY d.charttime DESC, value) = 1")
    if spec.key != "weight":
        ctx.scratch[spec.name] = (data, [])
    return data["value"]
def anchor_kernel(ctx, spec, batch):
    anchors, probes = ctx.scratch[spec.name]
    anchor = anchors.reindex(anchors.index.intersection(batch)).reset_index()
    frame = load(ctx, spec.key, batch)
    if frame is None or frame.empty:
        return pd.Series(dtype=float)
    coverage = f"{spec.name}_covered_h"
    fields = [spec.name, coverage] if spec.key == "kdigo_uo" else [spec.name]
    measurements = projection(frame, fields)
    pair = anchor.merge(measurements, on=[ID, "tick"], how="left").set_index(ID)
    if spec.key == "kdigo_creat":
        hourly = anchor.assign(tick=anchor["tick"].floordiv(3600).mul(3600))
        on_grid = hourly.merge(measurements, on=[ID, "tick"], how="left").set_index(ID)[spec.name]
        probes.append(pd.DataFrame({"creatinine_chart_grid": on_grid, "matched_hour": on_grid.notna()}))
    else:
        weight = load(ctx, "weight", batch)
        wt = weight.set_index(ID)["weight"].reindex(pair.index) if weight is not None else pd.Series(np.nan, index=pair.index)
        minimum = int(spec.name.removeprefix("uo_rt_").removesuffix("hr"))
        stock_eligible = pair["coverage"].ge(minimum) & (pair["coverage"].lt(12) | (minimum != 6))
        rate_by_weight = (pair["volume"] / wt / pair["coverage"]).round(3).where(stock_eligible & wt.gt(0))
        rate_by_coverage = (pair["volume"] / pair["weight"] / pair[coverage]).where(
            pair[coverage].ge(minimum) & pair["weight"].gt(0))
        weight_observed = pair["weight"].notna() & wt.notna()
        probes.append(pd.DataFrame({
            "weight_source": rate_by_weight.where(weight_observed),
            "coverage_hours": rate_by_coverage,
            "weight_comparable": weight_observed & pair["weight"].ne(wt),
            "coverage_comparable": pair["coverage"].notna() & pair[coverage].notna()
                                   & pair["coverage"].ne(pair[coverage]),
        }))
    return pair[spec.name]
def anchor_diagnose(ctx, spec, ref, easy):
    _, probes = ctx.scratch[spec.name]
    if not probes:
        return {}
    calc = pd.concat(probes).reindex(ctx.stays)
    if spec.key == "kdigo_creat":
        return {"creatinine_chart_grid": ("kernel:" + KDIGO, calc["matched_hour"].fillna(False)
                & equal(ref.reindex(ctx.stays), calc["creatinine_chart_grid"], spec))}
    observed = easy.reindex(ctx.stays)
    return {name: ("reference-choice", equal(calc[name], observed, spec) & calc[flag].fillna(False))
            for name, flag in (("weight_source", "weight_comparable"), ("coverage_hours", "coverage_comparable"))}
def timeline_reference(ctx, spec):
    rows = stock(ctx, spec, "kdigo_creatinine", f"{TICK}, {', '.join(BASELINES)}")
    ctx.scratch[spec.name] = rows.loc[rows[BASELINES].notna().any(axis=1)]
    return pd.Series(1, index=ctx.scratch[spec.name].index.unique())
def timeline_kernel(ctx, spec, batch):
    rows = ctx.scratch[spec.name]
    rows = rows.loc[rows.index.isin(batch)].reset_index()
    frame = load(ctx, spec.key, batch)
    if frame is None or frame.empty:
        return pd.Series(dtype=float)
    pair = rows.merge(projection(frame, BASELINES), on=[ID, "tick"], how="left", suffixes=("_ref", "_easy"))
    matches = [equal(pair[f"{key}_ref"], pair[f"{key}_easy"], replace(spec, categories=())) for key in BASELINES]
    return (matches[0] & matches[1]).groupby(pair[ID]).all().astype(int)
CONCEPTS = [
    *stage_specs(),
    ConceptSpec("urine_24h", "urine24", (0, 24), "max", urine_reference,
                "Stock `measurement/urine_output.sql` sums signed volumes in [0,24). EasyICU takes max of the "
                "closest builder output, urine24, a trailing measure with coverage rules and pre-ICU observations.",
                CALLBACKS, kernel=urine_volume, diagnose=urine_diagnose, fixes={"*": PROPOSALS["urine"]}),
    ConceptSpec("urine_24h_events", "kdigo_urine_input", (0, 24), "sum", urine_reference,
                "Stock `measurement/urine_output.sql` versus the registered KDIGO urine input summed over [0,24).",
                KDIGO, kernel=urine_events, l1=False, fixes={"*": PROPOSALS["urine"]}),
    *[ConceptSpec(field, "kdigo_creat", (0, 168), "max", anchor_reference,
                  "Stock `organfailure/kdigo_creatinine.sql` versus EasyICU's lowest-prior baseline "
                  "at the last stock creatinine charttime by relative second in [0,168). Unmatched seconds stay missing.",
                  KDIGO, kernel=anchor_kernel, diagnose=anchor_diagnose, l1=False, fixes={"*": PROPOSALS["creat"]})
      for field in BASELINES],
    ConceptSpec("creatinine_baselines_timeline", "kdigo_creat", (0, 168), "max", timeline_reference,
                "Agreement flag for both baseline fields at each observed chart second from "
                "`organfailure/kdigo_creatinine.sql`, with the default numeric tolerance.",
                KDIGO, kernel=timeline_kernel, categories=(0, 1), l1=False, fixes={"*": PROPOSALS["creat"]}),
    *[ConceptSpec(f"uo_rt_{duration}hr", "kdigo_uo", (0, 168), "max", anchor_reference,
                  "Stock `organfailure/kdigo_uo.sql` and EasyICU compare rate in mL/kg/h at the last "
                  "stock chart second in [0,168). Probes substitute EasyICU weight or coverage into the stock rate.",
                  KDIGO, kernel=anchor_kernel, diagnose=anchor_diagnose, l1=False,
                  fixes={"*": PROPOSALS["uo"], "weight_source": PROPOSALS["weight"]})
      for duration in (6, 12, 24)],
    ConceptSpec("weight", "weight", None, "max", anchor_reference,
                "Stock `organfailure/kdigo_uo.sql` uses `demographics/weight_durations.sql` for time-varying "
                "weight. Compare its last [0,168) value against EasyICU's registered weight.",
                "easyicu/data/concept-dict.json", fixes={"*": PROPOSALS["weight"]}),
]
