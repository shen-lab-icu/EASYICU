"""Stock MIT-LCP renal SQL against registered EasyICU outputs."""
from dataclasses import replace
import numpy as np
import pandas as pd

from .core import ID, ConceptSpec, equal, hours, reduce_window

KDIGO = "easyicu/scores/kdigo_aki.py"
CALLBACKS = "easyicu/concept/callbacks.py"
STAGES = {
    "kdigo_aki": ("aki_stage", "aki_stage_reference"),
    "kdigo_creat": ("aki_stage_creat", "aki_stage_creat"),
    "kdigo_uo": ("aki_stage_uo", "aki_stage_uo"),
    "aki_stage_rrt": ("aki_stage_crrt", "aki_stage_rrt"),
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
        {suffix}
    """, spec.window or (0, 168)).set_index(ID)
def stage_reference(ctx, spec):
    column = STAGES[spec.key][0]
    return stock(ctx, spec, "kdigo_stages", f"MAX({column}) AS value", "GROUP BY d.stay_id")["value"]
def stage_kernel(ctx, spec, batch):
    frame = load(ctx, spec.key, batch, "1h")
    if frame is None or frame.empty:
        return pd.Series(dtype=float)
    return reduce_window(frame, STAGES[spec.key][1], spec.window, "max")

def stage_diagnose(ctx, spec, ref, easy):
    stage = STAGES[spec.key][0]
    alternatives = {
        "icu_discharge_clip": f"MAX({stage}) FILTER (WHERE d.charttime < s.outtime)",
    }
    if spec.key == "kdigo_aki":
        alternatives.update(
            urine_only_stage="MAX(GREATEST(COALESCE(aki_stage_creat, 0), COALESCE(aki_stage_crrt, 0)))",
            crrt_only_stage="MAX(GREATEST(COALESCE(aki_stage_creat, 0), COALESCE(aki_stage_uo, 0)))",
            zero_without_assessed_negative_creatinine="""MAX(CASE WHEN aki_stage > 0 OR
               (aki_stage_creat = 0 AND COALESCE(creat_low_past_48hr, creat_low_past_7day) IS NOT NULL)
               THEN aki_stage END)""",
        )
    select = ", ".join(f"{expr} AS {label}" for label, expr in alternatives.items())
    calc = stock(ctx, spec, "kdigo_stages", select, "GROUP BY d.stay_id").reindex(ctx.stays)
    observed = easy.reindex(ctx.stays)
    labels = {label: ("reference-choice", equal(calc[label], observed, spec)) for label in alternatives}
    if spec.key == "aki_stage_rrt":
        labels["crrt_positive_only"] = ("reference-choice", equal(ref.reindex(ctx.stays), observed.where(observed.gt(0)), spec))
    return labels

def stage_specs():
    for key, (stock_column, kernel_column) in STAGES.items():
        for end in (48, 168):
            name = "kdigo_rrt" if key == "aki_stage_rrt" else key
            text = (f"Stock `organfailure/kdigo_stages.sql` max of {stock_column}. "
                    f"EasyICU max of {kernel_column} on the one-hour extraction. "
                    "Stay-level maxima use half-open windows and retain missing values.")
            if key == "kdigo_aki":
                text += (" L1 applies available_criteria. The WF1 stage-zero recomputation requires "
                         "a prior creatinine and a negative creatinine stage for a zero. "
                         "The clip recomputation uses ICU discharge only.")
            if key == "aki_stage_rrt":
                text += " Stock requires a documented CRRT mode. EasyICU exposes its stage through the kernel API."
            yield ConceptSpec(name, key, (0, end), "max", stage_reference, text, KDIGO,
                              categories=(0, 1, 2, 3), confusion=True,
                              kernel=stage_kernel, diagnose=stage_diagnose)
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
    sums = pd.concat(ctx.scratch.pop("urine_event_sums")).reindex(ctx.stays)
    return {"trailing_vs_fixed_window": ("reference-choice", equal(ref.reindex(ctx.stays), sums, spec))}

def projection(frame, fields):
    data = frame[[ID, *fields]].copy()
    data["tick"] = (3600 * hours(frame["charttime"])).round()
    return data.groupby([ID, "tick"], as_index=False)[fields].mean()

def anchor_reference(ctx, spec):
    baseline = spec.key == "kdigo_creat"
    table = "kdigo_creatinine" if baseline else "kdigo_uo"
    fields = ""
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
        stock_eligible = pair["coverage"].ge(minimum)
        if minimum == 6:
            stock_eligible &= pair["coverage"].lt(12)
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
    _, probes = ctx.scratch.pop(spec.name)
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
                "Stock `measurement/urine_output.sql` sums signed recorded volumes in [0,24). "
                "The closest registered agent output is urine24. L1 and L2 take its maximum "
                "in the window. The trailing calculation applies coverage rules and can use pre-ICU observations.",
                CALLBACKS, kernel=urine_volume, diagnose=urine_diagnose),
    ConceptSpec("urine_24h_events", "kdigo_urine_input", (0, 24), "sum", urine_reference,
                "Stock `measurement/urine_output.sql` versus a fixed [0,24) sum of the registered "
                "KDIGO urine event input. The builder does not expose a windowed sum.",
                KDIGO, kernel=urine_events, l1=False),
    *[ConceptSpec(field, "kdigo_creat", (0, 168), "max", anchor_reference,
                  "Stock `organfailure/kdigo_creatinine.sql` versus EasyICU's lowest-prior baseline "
                  "at the last stock creatinine charttime in [0,168), joined by relative chart second. "
                  "A missing exact-time kernel row stays missing. The builder exposes stages.",
                  KDIGO, kernel=anchor_kernel, diagnose=anchor_diagnose, l1=False)
      for field in BASELINES],
    ConceptSpec("creatinine_baselines_timeline", "kdigo_creat", (0, 168), "max", timeline_reference,
                "Per-stay flag for agreement at all chart seconds with an observed baseline in stock "
                "`organfailure/kdigo_creatinine.sql`. Both baseline fields use the default numeric "
                "tolerance. The anchor rows above report the value distributions.",
                KDIGO, kernel=timeline_kernel, categories=(0, 1), l1=False),
    *[ConceptSpec(f"uo_rt_{duration}hr", "kdigo_uo", (0, 168), "max", anchor_reference,
                  "Stock `organfailure/kdigo_uo.sql` and EasyICU compare rate in mL/kg/h at the last "
                  "stock urine charttime in [0,168), joined by relative chart second. "
                  "For attribution, substitute EasyICU weight or coverage into the stock numerator.",
                  KDIGO, kernel=anchor_kernel, diagnose=anchor_diagnose, l1=False)
      for duration in (6, 12, 24)],
    ConceptSpec("weight", "weight", None, "max", anchor_reference,
                "Stock `organfailure/kdigo_uo.sql` uses `demographics/weight_durations.sql` for time-varying "
                "weight. Compare the weight at the last stock urine charttime in [0,168) against the "
                "EasyICU stay-level registered weight.",
                "easyicu/data/concept-dict.json"),
]
