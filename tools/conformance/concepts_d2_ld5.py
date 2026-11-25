"""D2 probes, using only in-memory stay comparisons and aggregate output."""
import argparse
from itertools import chain
import json
import logging
from pathlib import Path
import re

from . import concepts_sepsis_sofa_vent_vaso as d1
from . import core, run
CONCEPTS = []
SPEC = {s.name: s for s in d1.CONCEPTS}
D = "mimiciv_derived."
I = "mimiciv_icu.icustays"
WINDOW = "t.starttime < i.intime + INTERVAL 24 HOUR AND t.endtime > i.intime AND t.endtime > t.starttime"
SOFA = ("respiration", "coagulation", "liver", "cardiovascular", "cns", "renal")
EASY = ("resp", "coag", "liver", "cardio", "cns", "renal")
def stock_select(name):
    root, = (core.LANE / "vendor").glob("mimic-code-*")
    file, = (root / "mimic-iv/concepts_duckdb").glob(f"*/{name}.sql")
    return re.split(r"\bAS\s*\n", file.read_text(), maxsplit=1)[1].strip().removesuffix(";")
def sql_probe(ctx, source, expression, predicate=WINDOW):
    return d1.values(ctx, source, expression, predicate).reindex(ctx.stays)
def rate_probes(ctx):
    name = "norepi_rate_24h"
    for key, label, grid in (("norepi_rate", "native_unbinned_peak", None),
                             ("norepi_rate_max", "native_hourly_max", "1h")):
        raw = d1.load_frame(ctx, key, ctx.stays.tolist(), grid)
        yield name, label, core.reduce_window(raw, key, SPEC[name].window, "max", raw.attrs.get("conformance_time"))

def rate_sql_probes(ctx):
    name = "norepi_rate_24h"
    native = "mimiciv_icu.inputevents"
    valid = "t.itemid = 221906 AND " + WINDOW
    rate = "CASE WHEN t.rateuom = 'mg/kg/min' AND t.patientweight IS DISTINCT FROM 1 THEN t.rate * 1000 ELSE t.rate END"
    normalized = f"CASE WHEN t.rateuom = 'mcg/min' THEN t.rate / NULLIF(t.patientweight, 0) ELSE {rate} END"
    for label, expression, mask in (
        ("recorded_rate", "t.rate", valid),
        ("row_rate_stock_units", rate, valid),
        ("row_weight_normalization", normalized, valid),
        ("no_zero", rate, valid + " AND t.rate > 0"),
        ("start_in_window", rate, valid + " AND t.starttime >= i.intime"),
        ("amount_duration", "t.amount * 1000 / NULLIF(date_diff('second',t.starttime,t.endtime)/60.0*t.patientweight,0)",
         valid + " AND lower(t.amountuom) = 'mg'"),
    ):
        yield name, label, sql_probe(ctx, native, f"max({expression})", mask)
def equivalent_probes(ctx):
    name = "norepi_equiv_24h"
    agents = ("norepinephrine", "epinephrine", "phenylephrine", "dopamine", "vasopressin")
    formulas = ((1, 1, .1, 1/150, 2.5/60), (1, 1, .1, .01, 2.5), (1, 1, .1, .01, 2.5/60))
    terms = [[f"coalesce(t.{agent}*{factor!r},0)" for agent, factor in zip(agents, factors)]
             for factors in formulas]
    observed = " AND (" + " OR ".join(f"t.{a} IS NOT NULL" for a in agents) + ")"
    for label, parts, aggregate in (
        ("interval_native_factors", terms[0], " + ".join(terms[0])),
        ("vasopressin_hour_unconverted", terms[1], " + ".join(terms[1])),
        ("interval_stock_factors", terms[2], " + ".join(terms[2])),
        ("interval_largest_agent", terms[2], f"greatest({','.join(terms[2])})"),
    ):
        yield name, label, sql_probe(ctx, f"{D}vasoactive_agent",
                                    f"max(round(cast({aggregate} as decimal(18,3)), 4)) FILTER (WHERE t.stay_id IS NOT NULL)",
                                    WINDOW + observed)
    yield name, "sum_of_agent_peaks", sql_probe(
        ctx, f"{D}vasoactive_agent", " + ".join(f"max({p}) FILTER (WHERE t.stay_id IS NOT NULL)" for p in terms[2]), WINDOW + observed)
    yield name, "first_day_starts", d1.vaso_ref(ctx, SPEC[name], "starts")
def ventilation_probes(ctx):
    sql = stock_select("ventilation")
    for label, episodes, broad in (
        ("chart_14h", sql, False),
        ("chart_gap_6h", sql.replace(">= 14", ">= 6"), False),
        ("chart_no_gap", sql.replace(">= 14", ">= 10000"), False),
        ("chart_terminal_at_last_setting", sql.replace("ELSE charttime_lead", "ELSE charttime"), False),
        ("chart_keep_singletons", sql.split("HAVING")[0], False),
        ("chart_trach", sql, "trach"), ("chart_hfnc", sql, "hfnc"),
    ):
        ctx.db.execute(f"CREATE OR REPLACE TEMP VIEW d2_vent AS {episodes}")
        invasive = "('InvasiveVent','Tracheostomy')" if broad == "trach" else "('InvasiveVent')"
        noninvasive = "('NonInvasiveVent','HFNC')" if broad == "hfnc" else "('NonInvasiveVent')"
        pos = f"t.ventilation_status IN {invasive}"
        duration = "epoch(least(t.endtime,i.outtime)-greatest(t.starttime,i.intime))/3600"
        stay = "t.endtime > greatest(t.starttime,i.intime) AND t.starttime < i.outtime"
        for name, expression, predicate in (
            ("vent_24h", f"coalesce(max(({pos})::INT),0)", WINDOW + " AND " + stay),
            ("vent_hours", f"coalesce(sum({duration}) FILTER (WHERE {pos}),0)", stay),
            ("vent_class", f"coalesce(bit_or(CASE WHEN {pos} THEN 1 WHEN t.ventilation_status IN {noninvasive} THEN 2 ELSE 0 END),0)", stay),
        ):
            yield name, label, sql_probe(ctx, "d2_vent", expression, predicate)
def sepsis_join(ctx, si, sofa, *, first=False, cumulative=False, order="sofa"):
    si = f"SELECT stay_id, min(si) si FROM ({si}) GROUP BY stay_id" if first else si
    sofa = "SELECT * FROM d2_sofa" if sofa == "d2_sofa" else sofa
    delta = "s.sofa-min(s.sofa) OVER(PARTITION BY a.stay_id,a.si ORDER BY s.h)" if cumulative else "s.sofa"
    ranking = "si,h" if order == "si" else "h,si"
    return ctx.sql(f"""WITH candidates AS (
        SELECT a.stay_id,a.si,s.h,{delta} AS delta FROM ({si}) a JOIN ({sofa}) s
        ON a.stay_id=s.stay_id AND s.h BETWEEN a.si-48 AND a.si+24)
        SELECT stay_id,h,si FROM candidates WHERE delta>=2
        QUALIFY row_number() OVER (PARTITION BY stay_id ORDER BY {ranking})=1""").set_index(core.ID)
def sepsis_probes(ctx):
    si = d1.load_frame(ctx, "susp_inf", ctx.stays.tolist(), "1h")
    sf = d1.load_frame(ctx, "sofa", ctx.stays.tolist(), "1h")
    for table, frame, key in (("d2_si", si, "susp_inf"), ("d2_sofa", sf, "sofa")):
        time = core.hours(frame[frame.attrs["conformance_time"]])
        ctx.db.register(table, frame[[core.ID, key]].assign(h=time))
    easy_si = "SELECT DISTINCT stay_id,h si FROM d2_si WHERE susp_inf"
    stock_si = f"""SELECT DISTINCT t.stay_id,epoch(t.suspected_infection_time-i.intime)/3600 si
        FROM {D}suspicion_of_infection t JOIN d2_stays i USING(stay_id)
        WHERE t.suspected_infection=1"""
    stock_sofa = f"SELECT t.stay_id,epoch(t.endtime-i.intime)/3600 h,t.sofa_24hours sofa FROM {D}sofa t JOIN d2_stays i USING(stay_id)"
    for label, a, s, first, cumulative, order in (
        ("replay_first_cummin", easy_si, "d2_sofa", True, True, "sofa"),
        ("any_si_cummin", easy_si, "d2_sofa", False, True, "sofa"),
        ("first_si_absolute", easy_si, "d2_sofa", True, False, "sofa"),
        ("any_si_absolute", easy_si, "d2_sofa", False, False, "sofa"),
        ("any_si_absolute_si_order", easy_si, "d2_sofa", False, False, "si"),
        ("stock_si_only", stock_si, "d2_sofa", True, True, "sofa"),
        ("stock_sofa_only", easy_si, stock_sofa, True, True, "sofa"),
        ("stock_si_absolute_any", stock_si, "d2_sofa", False, False, "si"),
        ("stock_si_sofa_absolute_any", stock_si, stock_sofa, False, False, "si"),
    ):
        for clock, values in sepsis_join(ctx, a, s, first=first, cumulative=cumulative, order=order).items():
            onset = values.where(values.between(0, SPEC["sep3_stay"].window[1], inclusive="left"))
            if clock == "h":
                yield "sep3_stay", label, onset.reindex(ctx.stays).notna().astype(float)
            yield "sep3_onset", label + ("_si_clock" if clock == "si" else ""), onset
def pairing_probes(ctx):
    for label, rule in (("same_admission", "admission linkage"), ("inclusive_pairing", "72/24 h pairing")):
        yield "susp_inf_stay", label, d1.sepsis_alt(ctx, SPEC["susp_inf_stay"], rule)
    # The final joins restore unmatched prescriptions. Inner candidate joins expose the subject hash key.
    q = stock_select("suspicion_of_infection").replace(f"{D}antibiotic AS abx", "d2_abx AS abx WHERE abx.stay_id IS NOT NULL")
    q = q.replace("LEFT JOIN me AS me", "JOIN me AS me")
    abx = stock_select("antibiotic")
    config = json.loads(Path("src/easyicu/data/concept-dict.json").read_text())["abx"]["sources"]["miiv"][0]
    pattern = config["regex"].replace("'", "''")
    easy = re.sub(r"(?s)CASE.*?END AS antibiotic",
                  lambda _: f"regexp_matches(drug,'{pattern}','i')::INT AS antibiotic", abx, count=1)
    no_route = re.sub(r"(?i)\s+AND NOT (?:route IN \([^)]*\)|LOWER\(route\) LIKE '[^']+')", "", abx)
    swapped = q.replace("'72' HOUR", "'24' HOUR", 1)
    swapped = swapped.replace("me24.charttime - INTERVAL '24' HOUR", "me24.charttime - INTERVAL '72' HOUR")
    absent = "me2ab.micro_specimen_id IS NULL AND ab2me.micro_specimen_id IS NULL"
    for label, source, pairs in (
        ("stock_pairing_rebuilt", abx, q), ("stock_pairing_no_route_filter", no_route, q),
        ("easy_prescription_names", easy, q), ("swapped_pairing_durations", None, swapped),
        ("non_null_specimen_not_required", None, q.replace("last72_specimen IS NULL AND next24_specimen IS NULL", absent)),
        ("stock_pairing_nonnull_clock_only", None, q.replace("me72.charttime IS NULL", "FALSE").replace("me24.charttime IS NULL", "FALSE")),
    ):
        source = source or f"SELECT subject_id,stay_id,hadm_id,antibiotic,starttime,stoptime FROM {D}antibiotic"
        ctx.db.execute(f"CREATE OR REPLACE TEMP VIEW d2_abx AS {source}")
        ctx.db.execute(f"CREATE OR REPLACE TEMP VIEW d2_susp AS {pairs}")
        yield "susp_inf_stay", label, sql_probe(ctx, "d2_susp", "coalesce(max(t.suspected_infection),0)",
            "t.suspected_infection_time>=i.intime AND t.suspected_infection_time<i.intime+INTERVAL 10000 HOUR")
def sofa_probes(ctx):
    frame = ctx.load(["sofa"], ctx.stays.tolist(), interval="1h", keep_components=True)["sofa"]
    frame = frame.assign(h=core.hours(frame["charttime"]))
    keys = [f"sofa_{k}" for k in EASY]
    frame = frame[[core.ID, "h", "sofa", *keys]]
    ctx.db.register("d2_roll", frame)
    columns = [f"t.{k}_24hours AS stock_{j}" for j, k in enumerate(SOFA)]
    stock = f"""SELECT t.stay_id,floor(epoch(t.endtime-i.intime)/3600) h,{','.join(columns)}
        FROM {D}sofa t JOIN d2_stays i USING(stay_id)
        WHERE t.endtime>=i.intime AND t.endtime<i.intime+INTERVAL 24 HOUR"""
    for label, indexes in [*((k, {j}) for j,k in enumerate(EASY)), ("all_components", set(range(6))), ("native_rebuilt", set())]:
        terms = [f"coalesce({'s.stock_'+str(j) if j in indexes else 'e.'+k},0)" for j,k in enumerate(keys)]
        result = ctx.sql(f"""WITH s AS ({stock}), e AS (SELECT * FROM d2_roll WHERE h>=0 AND h<24)
            SELECT e.stay_id,max({'+'.join(terms)}) v FROM e LEFT JOIN s USING(stay_id,h)
            GROUP BY e.stay_id""")
        yield "sofa_24h", label, result.set_index(core.ID).v
def tally(ref, baseline, alternate, spec, assessable, stays):
    ref, baseline, alternate = (s.reindex(stays).astype(float) for s in (ref, baseline, alternate))
    def masks(other):
        core.compare_tables(ref.rename("value").reset_index(), other.rename("value").reset_index(), core.ID)
        observed = ref.notna() | other.notna()
        agrees = core.equal(ref, other, spec)
        if spec.grid_hour:
            agrees |= (ref-other).abs().le(spec.grid_hour)
        neg = ~agrees & ~ref.gt(0) & ~other.gt(0)
        neg &= (ref.eq(0) & other.isna()) | (other.eq(0) & ref.isna()) | (~assessable & (ref.eq(0) | other.eq(0)))
        return observed, agrees, neg
    old, new = masks(baseline), masks(alternate)
    return tuple(int(x.sum()) for x in (old[0],old[0]&old[1],old[2],new[0],new[0]&new[1],new[2],
        ~old[1]&new[1],old[1]&~new[1],~old[1]&~new[1],ref.isna()&baseline.notna()&new[1],
        ~old[1]&ref.gt(0)&~baseline.gt(0)&new[1],~old[1]&baseline.gt(0)&~ref.gt(0)&new[1]))

GROUPS = {
    "rate": (("norepi_rate_24h",), rate_probes, rate_sql_probes),
    "equiv": (("norepi_equiv_24h",), None, equivalent_probes),
    "vent": (("vent_24h", "vent_hours", "vent_class"), None, ventilation_probes),
    "pairing": (("susp_inf_stay",), None, pairing_probes),
    "sepsis": (("sep3_stay", "sep3_onset", "susp_inf_stay"), sepsis_probes, pairing_probes),
    "sofa": (("sofa_24h",), sofa_probes, None),
}

def main():
    logging.getLogger("easyicu").setLevel(logging.ERROR)
    import duckdb
    import pandas as pd
    from collections import Counter
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=("demo", "miiv31"))
    p.add_argument("group", choices=GROUPS)
    args = p.parse_args()
    try:
        with run.quiet():
            private = run.private_tmp(None)
            progress = private / f"d2_{args.dataset}_{args.group}.progress"
            dbname = "demo22" if args.dataset == "demo" else "miiv31"
            with duckdb.connect(str(core.LANE/"ref"/f"{dbname}.duckdb"), read_only=True,
                config={"threads": 6, "memory_limit": "12GB", "temp_directory": str(private)}) as db:
                stays = pd.Index(db.execute(f"SELECT stay_id FROM {I} ORDER BY stay_id").fetchnumpy()[core.ID], name=core.ID)
                ctx = core.Context(db, run.source(args.dataset), stays, layer="L2")
                if not core.gate(ctx)[0]:
                    raise ValueError
                names, probe, global_probe = GROUPS[args.group]
                refs = {n: SPEC[n].reference(ctx, SPEC[n]) for n in names}
                checks = {n: SPEC[n].assessable(ctx, SPEC[n]) if SPEC[n].assessable else refs[n].notna() for n in names}
                progress.write_text("reference alternatives")
                alternatives = []
                for name,label,values in global_probe(ctx) if global_probe else ():
                    alternatives.append((name,label,values))
                    progress.write_text(label)
                progress.write_text("native kernel batches")
                totals = {}
                for i in range(0, len(stays), 5000):
                    ctx.stays, ctx.scratch = stays[i:i+5000], {}
                    db.register("d2_batch", ctx.stays.to_frame(index=False))
                    db.execute(f"CREATE OR REPLACE TEMP VIEW d2_stays AS SELECT i.stay_id,i.intime,i.outtime FROM {I} i JOIN d2_batch USING(stay_id)")
                    baseline = {n: SPEC[n].kernel(ctx, SPEC[n], ctx.stays.tolist()) for n in names}
                    for n, label, result in chain(alternatives, probe(ctx) if probe else ()):
                        counts = tally(refs[n], baseline[n], result, SPEC[n], checks[n].reindex(ctx.stays), ctx.stays)
                        totals.setdefault((n,label), Counter()).update(dict(enumerate(counts)))
                    progress.write_text(core.r10(i+len(ctx.stays)))
        for (name,label), c in sorted(totals.items()):
            print(name, label, summary(c))
    except Exception as e:
        print(type(e).__name__)
        return 1
    return 0
def summary(c):
    def rate(n, k):
        ci = ""
        if n >= 100:
            low = 10*(k//10)
            high = min(n,low+9)
            z2 = 1.959964**2
            def bound(p, direction):
                return (p+z2/(2*n)+direction*(z2*(p*(1-p)/n+z2/(4*n*n)))**.5)/(1+z2/n)
            ci = f" [{100*bound(low/n,-1):.1f},{100*bound(high/n,1):.1f}]"
        return f"{core.agreement(n,n-k)[0]}{ci} ({core.r10(n)})"
    return rate(c[0],c[1]),rate(c[3],c[4]),*[core.r10(c[i]) for i in (2,5,6,7,8,9,10,11)]
if __name__ == "__main__":
    raise SystemExit(main())
