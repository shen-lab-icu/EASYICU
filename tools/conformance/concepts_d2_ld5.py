"""LD5 counterfactuals on EasyICU inputs with the original D1 observed union."""

import argparse
from collections import Counter
import logging
from math import ceil, floor, sqrt

import duckdb
import pandas as pd

from . import concepts_sepsis_sofa_vent_vaso as d1
from . import core, run

SPEC = {spec.name: spec for spec in d1.CONCEPTS}
GROUPS = {
    "rate": ("norepi_rate_24h",),
    "equiv": ("norepi_equiv_24h",),
    "pairing": ("susp_inf_stay",),
    "sepsis": ("sep3_stay", "sep3_onset"),
    "sofa": ("sofa_24h",),
}
STAYS = "mimiciv_icu.icustays"


def wilson(n, good):
    """Outward-rounded 95% bounds based on disclosed tens bands."""
    if n < 100 or core.agreement(n, n - good)[0] in {"NA", "≥98"}:
        return None

    def bound(p, direction):
        z = 1.959963984540054
        center = p + z * z / (2 * n)
        radius = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return 1000 * (center + direction * radius) / (1 + z * z / n)

    low_good = good // 10 * 10
    high_good = min(n, low_good + 9)
    return max(0, floor(bound(low_good / n, -1))) / 10, min(1000, ceil(bound(high_good / n, 1))) / 10


def row_counts(ref, baseline, after, spec, assessable):
    """Use one fixed denominator for every intervention; retain abstentions."""
    fixed = ref.notna() | baseline.notna()
    observed = ref.notna() | after.notna()
    matched = matching(ref, after, spec)
    actual = matched & observed
    original = matching(ref, baseline, spec) & fixed
    core.compare_tables(ref.rename("value").reset_index(), after.mask(actual, ref).rename("value").reset_index())
    neg = ~matched & ~ref.gt(0) & ~after.gt(0)
    if assessable is not None:
        zero_missing = (ref.eq(0) & after.isna()) | (ref.isna() & after.eq(0))
        neg &= zero_missing | (~assessable & (ref.eq(0) | after.eq(0)))
    changed = changed_mask(baseline, after, spec)
    return Counter({
        "n": int(fixed.sum()),
        "agree": int((actual & fixed).sum()),
        "neg": int((neg & fixed).sum()),
        "new_only": int((observed & ~fixed).sum()),
        "abstained": int((fixed & ~observed).sum()),
        "affected": int((changed & fixed).sum()),
        "rescued": int((fixed & actual & ~original).sum()),
        "regressed": int((fixed & original & ~actual).sum()),
    })


def matching(left, right, spec):
    agree = core.equal(left, right, spec).fillna(False)
    if spec.grid_hour:
        agree |= (left - right).abs().le(spec.grid_hour).fillna(False)
    return agree


def changed_mask(left, right, spec):
    return (left.notna() | right.notna()) & ~matching(left, right, spec)


def summary(counts):
    n, good = counts["n"], counts["agree"]
    rate = core.agreement(n, n - good)[0]
    ci = wilson(n, good)
    interval = "" if ci is None else f" [{ci[0]:.1f},{ci[1]:.1f}]"
    totals = " ".join(f"{k}={core.r10(counts[k])}" for k in (
        "n", "neg", "new_only", "abstained", "affected", "step_affected", "rescued", "regressed"
    ))
    return f"{rate}{interval} {totals}"


def load_result(ctx, key, **kwargs):
    return ctx.load([key], ctx.stays.tolist(), tables=True, **kwargs)[key]


def reduction(table, key, spec):
    return core.reduce_window(table, key, spec.window, spec.aggregation, table.index_column)


def icu_hours(ctx):
    from easyicu.datasource import FilterOp, FilterSpec, ICUDataSource, registered_source_config

    loader = ICUDataSource(registered_source_config(core.DATABASE), base_path=ctx.source)
    scope = FilterSpec("stay_id", FilterOp.IN, ctx.stays.tolist())
    clocks = loader.load_table("icustays", columns=["stay_id", "intime", "outtime"], filters=[scope]).data
    bounds = clocks.set_index(core.ID)
    return (bounds.outtime - bounds.intime).dt.total_seconds() / 3600


def si_results(ctx, spec):
    native = spec.kernel(ctx, spec, ctx.stays.tolist())
    trial = load_result(ctx, "susp_inf", interval="1h", susp_inf_definition="strict_pair_order_v1")
    los = icu_hours(ctx)
    values = d1.first_positive(trial.data, "susp_inf", spec.window, ctx.stays.tolist(), los=los)
    from .concepts_d2_ld5b import si_input_results
    return {"D1": native, "strict_pair_order": values, **si_input_results(ctx, spec, los)}


def recorded_rate_guards(events):
    convert = events.rateuom.eq("mg/kg/min") & events.patientweight.ne(1)
    normalized = events.rate.where(~convert, events.rate * 1000)
    return {
        "exclude_rewritten": events.statusdescription.ne("Rewritten").fillna(True),
        "require_positive": events.rate.gt(0).fillna(False),
        "enforce_bounds": normalized.between(0, 5).fillna(False),
    }


def rate_results(ctx, spec):
    from easyicu.concept.recorded_norepi import recorded_norepi_peak
    from easyicu.datasource import FilterOp, FilterSpec, ICUDataSource, registered_source_config

    native = spec.kernel(ctx, spec, ctx.stays.tolist())
    peak = load_result(ctx, "norepi_rate_max", interval="1h")
    recorded = load_result(ctx, "norepi_rate_recorded_v301")
    results = {
        "D1": native,
        "native_hourly_peak": reduction(peak, "norepi_rate_max", spec),
        "recorded_row_peak": recorded.data.set_index(core.ID)["norepi_rate_recorded_v301"],
    }
    loader = ICUDataSource(registered_source_config(core.DATABASE), base_path=ctx.source)
    scope = FilterSpec("stay_id", FilterOp.IN, ctx.stays.tolist())
    clocks = loader.load_table("icustays", columns=["stay_id", "intime"], filters=[scope]).data
    events = loader.load_table(
        "inputevents",
        columns=["stay_id", "itemid", "starttime", "endtime", "rate", "rateuom", "patientweight", "statusdescription"],
        filters=[scope, FilterSpec("itemid", FilterOp.IN, [221906])],
    ).data
    for label, mask in recorded_rate_guards(events).items():
        results[label] = recorded_norepi_peak(events.loc[mask], clocks)
    return results


def results(ctx, group, names):
    from .concepts_d2_ld5b import equiv_results, sepsis_results, sofa_results

    if group == "sepsis":
        return sepsis_results(ctx, [SPEC[name] for name in names], icu_hours(ctx))
    probe = {"rate": rate_results, "equiv": equiv_results, "pairing": si_results, "sofa": sofa_results}[group]
    return {name: probe(ctx, SPEC[name]) for name in names}


def evaluate(ctx, group, batch_size):
    names = GROUPS[group]
    refs = {name: SPEC[name].reference(ctx, SPEC[name]) for name in names}
    negatives = {name: SPEC[name].assessable(ctx, SPEC[name]) for name in names if SPEC[name].assessable}
    stays = ctx.stays
    totals = {}
    for start in range(0, len(stays), batch_size):
        ctx.stays, ctx.scratch = stays[start:start + batch_size], {}
        batch = results(ctx, group, names)
        for name, variants in batch.items():
            ref = refs[name].reindex(ctx.stays)
            baseline = variants["D1"].reindex(ctx.stays)
            assessable = negatives[name].reindex(ctx.stays).fillna(False) if name in negatives else None
            fixed = ref.notna() | baseline.notna()
            interval_parent = variants.get("concurrent_native_factors", variants.get("recorded_row_peak"))
            for label, series in variants.items():
                after = series.reindex(ctx.stays)
                count = row_counts(ref, baseline, after, SPEC[name], assessable)
                if interval_parent is not None and label not in {"D1", "concurrent_native_factors", "recorded_row_peak", "native_hourly_peak"}:
                    parent = interval_parent.reindex(ctx.stays)
                    count["step_affected"] = int((fixed & changed_mask(parent, after, SPEC[name])).sum())
                totals.setdefault((name, label), Counter()).update(count)
    return totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("demo", "miiv31"))
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--batch-stays", type=int, default=5000)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    stage = "setup"
    try:
        with run.quiet():
            private = run.private_tmp(None)
            reference = "demo22" if args.dataset == "demo" else "miiv31"
            config = {"threads": 4, "memory_limit": "12GB", "temp_directory": str(private)}
            with duckdb.connect(str(core.LANE / "ref" / f"{reference}.duckdb"), read_only=True, config=config) as db:
                keys = db.execute(f"SELECT stay_id FROM {STAYS} ORDER BY stay_id").df()
                stays = pd.Index(keys[core.ID], name=core.ID)
                ctx = core.Context(db, run.source(args.dataset), stays, layer="L2")
                stage = args.group
                totals = evaluate(ctx, args.group, args.batch_stays)
        for (name, label), total in totals.items():
            print(f"{name} {label} {summary(total)}", flush=True)
        return 0
    except BaseException as error:
        print(f"{stage} {type(error).__name__}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
