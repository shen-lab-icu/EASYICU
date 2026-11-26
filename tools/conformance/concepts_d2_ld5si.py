"""Raw-input suspected-infection replay and fixed D1 flag comparisons."""
import argparse
import json
import logging
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import duckdb
import pandas as pd
from easyicu.concept.mimic_prescription_time import prescription_exposure
from tools.conformance import concepts_d2_ld5 as d2, concepts_sepsis_sofa_vent_vaso as d1, core, run

VENDOR = "mimic-code-c7e07560dc847e32cbb0b2890213e8e7cbd8bc7e"
PARTS = ("antibiotic", "culture", "pairing", "attribution", "first", "cutoff")
DEMO = Path.home() / "easyicu_dev9/demo_sources/miiv_demo_v2_2/out/mimic_iv_demo_v2_2/raw"
SPEC = next(s for s in d1.sepsis_specs() if s.name == "susp_inf_stay")

def stock_selector(db, path):
    query = re.split(r"\bAS\b", re.sub(r"--[^\n]*", "", path.read_text()), maxsplit=1, flags=re.I)[1]
    ast = json.loads(db.execute("select json_serialize_sql(?)", [query]).fetchone()[0])
    node = ast["statements"][0]["node"]["cte_map"]["map"][0]["value"]["query"]["node"]
    node["from_table"].update(table_name="raw_rx", schema_name="", catalog_name="")
    ast["statements"][0]["node"] = node
    return db.execute("select json_deserialize_sql(?)", [json.dumps(ast)]).fetchone()[0]
def setup(db, raw, staged):
    staged.mkdir(exist_ok=True)
    os.environ["EASYICU_ALLOW_UNREGISTERED_SCAN"] = "1"
    for name in ("icustays", "prescriptions", "inputevents", "microbiologyevents", "d_items"):
        for file in [*raw.glob(f"{name}.parquet"), *raw.glob(f"{name}/*.parquet")]:
            target = staged / file.relative_to(raw)
            target.parent.mkdir(exist_ok=True)
            if not target.exists():
                os.link(file, target)
    for name, fields in (("admissions", "subject_id, hadm_id, admittime, dischtime"),
                         ("patients", "subject_id, anchor_year")):
        dest = staged / (name + ".parquet")
        if not dest.exists():
            db.read_parquet(str(raw / dest.name)).project(fields).write_parquet(str(dest))
    for view, table in (("icu", "icustays"), ("raw_rx", "prescriptions"), ("raw_me", "microbiologyevents")):
        path = staged / (table + ".parquet")
        db.read_parquet(str(path if path.exists() else staged / table / "*.parquet")).create_view(view)
    selected = stock_selector(db, core.LANE / "vendor" / VENDOR /
                              "mimic-iv/concepts_duckdb/medication/antibiotic.sql").rstrip(";")
    db.execute(f"""create temp table stock_rx as select subject_id, hadm_id,
        try_cast(starttime as timestamp) starttime, try_cast(stoptime as timestamp) stoptime, dose_val_rx
        from raw_rx join ({selected}) abx using (drug, route) where abx.antibiotic=1""")
    db.execute("""create temp table stock_me as select max(subject_id) subject_id, max(hadm_id) hadm_id,
        max(charttime::timestamp) ct, max(chartdate)::date cd, max(spec_type_desc) specimen,
        bool_or(coalesce(org_name <> '' and org_itemid <> 90856, false)) positive from raw_me group by micro_specimen_id""")
    db.execute("""create temp table row_me as select subject_id, hadm_id, chartdate::date cd, 'sample' specimen,
        coalesce(charttime::timestamp, chartdate::timestamp + interval '12 hours') ct from raw_me""")

def pair(db, abx, culture, linkage, stock, positive=False, order_anchor=False):
    linkage, admission_filter = {
        "same_or_null": ("subject_id", " and (c.hadm_id = a.hadm_id or c.hadm_id is null)"),
        "attributed": ("subject_id", " and c.hadm_id is not null"),
    }.get(linkage, (linkage, ""))
    match = f"a.{linkage} = c.{linkage}" + (" and c.positive" if positive else "") + admission_filter
    before = "(a.t > c.ct and a.t <= c.ct + interval '72 hours')"
    after = "(a.t < c.ct and a.t >= c.ct - interval '24 hours')"
    if not stock:
        return db.sql(f"""select a.stay_id, least(a.t,c.ct) anchor from {abx} a join {culture} c on {match}
            where c.ct is not null and a.t between c.ct - interval '24 hours' and c.ct + interval '72 hours'""")
    before += " or (c.ct is null and a.t::date between c.cd and c.cd + 3)"
    after += " or (c.ct is null and a.t::date between c.cd - 1 and c.cd)"
    clock = "coalesce(c.ct,c.cd::timestamp)"
    order = "order by c.cd nulls first, c.ct nulls last"
    anchor = "t" if order_anchor else "coalesce(prior_clock,t)"
    return db.sql(f"""with orders as (select *, row_number() over () occurrence from {abx}), chosen as (
        select a.stay_id, a.t, first({clock} {order}) filter (where {before}) prior_clock,
            first(c.specimen {order}) filter (where {before}) prior_specimen,
            first(c.specimen {order}) filter (where {after}) next_specimen
        from orders a left join {culture} c on {match} and (({before}) or ({after}))
        group by a.stay_id,a.t,a.occurrence)
        select stay_id, {anchor} anchor from chosen where prior_specimen is not null or next_specimen is not null""")
def reduce(db, pairs, cutoff=True, first=False, hours=10000):
    pairs.create_view("candidates", replace=True)
    source = "select stay_id, min(anchor) anchor from candidates group by stay_id" if first else "select * from candidates"
    upper = "and p.anchor < i.outtime" if cutoff else ""
    return db.execute(f"""select i.stay_id, count(p.anchor)::int > 0 flag, min(p.anchor) onset
        from batch i left join ({source}) p on i.stay_id=p.stay_id and p.anchor >= i.intime
        and p.anchor < i.intime + interval '{hours} hours' {upper} group by i.stay_id""").df().set_index("stay_id")
def batch_tables(db, keys):
    db.register("keys", keys)
    db.execute("""create or replace temp table batch as select stay_id, subject_id, hadm_id,
        intime::timestamp intime, outtime::timestamp outtime from icu semi join keys using (stay_id)""")
    db.execute("""create or replace temp table stock_abx as select i.stay_id, p.subject_id, p.hadm_id, p.starttime t
        from stock_rx p join batch i using (hadm_id) where p.starttime >= i.intime and p.starttime < i.outtime""")
    db.execute("""create or replace temp table stock_stay_me as select i.stay_id,c.cd,c.specimen,
        i.intime + floor(epoch(clock - i.intime)/3600) * interval '1 hour' ct from stock_me c join batch i using(subject_id),
        lateral (select coalesce(c.ct,c.cd::timestamp + interval '12 hours') clock)
        where c.specimen is not null and clock between i.intime - interval '24 hours' and i.outtime + interval '24 hours'""")
def stock_exposure(db):
    spans = db.execute("""select i.stay_id, greatest(p.starttime,i.intime-interval '24 hours') starttime,
        least(p.stoptime,i.outtime) stoptime, p.dose_val_rx from stock_rx p join batch i using (hadm_id)
        where p.starttime < i.outtime and p.stoptime > i.intime""").df()
    source = SimpleNamespace(index_var="starttime", value_var="drug", params={})
    points = prescription_exposure(spans, source, "abx", icu_stays=db.table("batch").df())
    db.register("stock_points", points[["stay_id", "starttime"]].drop_duplicates())
    db.execute("""create or replace temp table stock_span as select i.stay_id, i.subject_id, i.hadm_id,
        a.starttime t from stock_points a join batch i using(stay_id)""")

def native(db, staged, keys):
    idx = pd.Index(keys.stay_id, name="stay_id")
    with patch("easyicu.io.parquet_reader._read_parquet_duckdb", side_effect=RuntimeError):
        tables = core.Context(db, staged, idx, layer="L2").load(
            ["abx", "samp", "susp_inf"], idx.tolist(), tables=True, interval="1h")
    for key in ("abx", "samp"):
        table = tables[key]
        frame = table.data.loc[table.data[key].ge(1), ["stay_id", table.index_column]]
        db.register(key + "_native", frame.assign(h=core.hours(frame[table.index_column]))[["stay_id", "h"]].drop_duplicates())
    db.execute("""create or replace temp table native_abx as select stay_id, subject_id, hadm_id,
        intime + h * interval '1 hour' t from abx_native join batch using(stay_id)""")
    db.execute("""create or replace temp table native_me as select stay_id, ct, ct::date cd, 'sample' specimen
        from (select stay_id, intime + h * interval '1 hour' ct from samp_native join batch using(stay_id))""")
    bounds = db.sql("select stay_id, epoch(outtime-intime)/3600 los from batch").df().set_index("stay_id").los
    si = tables["susp_inf"]
    si.data.attrs["conformance_time"] = si.index_column
    return d1.first_positive(si.data, "susp_inf", SPEC.window, idx, los=bounds)

def validate(db, ref, keys, size):
    db.execute("attach '" + str(ref).replace("'", "''") + "' as pinned (read_only)")
    db.execute("""create temp table pinned_si as select stay_id, suspected_infection_time anchor
        from pinned.mimiciv_derived.suspicion_of_infection where suspected_infection=1 and stay_id is not null""")
    cohort = db.sql("select stay_id from pinned.mimiciv_icu.icustays").df()
    db.execute("detach pinned")
    if not core.compare_tables(cohort, keys)["identical"]:
        raise core.ReleaseMismatch
    total = Counter()
    for start in range(0, len(keys), size):
        batch_tables(db, keys.iloc[start:start + size])
        replay = reduce(db, pair(db, "stock_abx", "stock_me", "subject_id", True))
        actual = reduce(db, db.table("pinned_si"))
        check = core.compare_tables(actual.reset_index(), replay.reset_index())
        total.update(n=len(actual), **{col: len(actual) - check["per_col"][col]["rows_unequal"] for col in ("flag", "onset")})
    return total
def trial(db, switches=(), linkage=None, positive=False, hours=10000, exposure=False, order_anchor=False):
    a, c, p, t, f, d = (part in switches for part in PARTS)
    abx = "stock_span" if exposure else ("stock_abx" if a else "native_abx")
    culture = ("stock_me" if c else "row_me") if t else ("stock_stay_me" if c else "native_me")
    if c and t and not p:
        culture = "(select * replace (coalesce(ct, cd + interval '12 hours') as ct) from stock_me)"
    return reduce(db, pair(db, abx, culture, linkage or ("subject_id" if t else "stay_id"), p, positive, order_anchor),
                  cutoff=not d, first=f, hours=hours).flag.astype(float)
def measure(db, staged, keys, size):
    path = ("antibiotic", "attribution", "culture", "pairing")
    variants = {part: (part,) for part in PARTS} | dict(control=(), first_day=(), source_only=())
    variants.update({f"path_{j}": path[:j] for j in range(1, len(path) + 1)})
    variants.update(stock_first=(*path, "first"), stock_positive=path,
                    stock_hadm=path, stock_hadm_exclude_other=path, stock_hadm_exclude_null=path,
                    stock_first_day=path, stock_with_exposure=path, stock_order_anchor=path)
    admission_linkage = {"stock_hadm": "hadm_id", "stock_hadm_exclude_other": "same_or_null",
                         "stock_hadm_exclude_null": "attributed"}
    totals = defaultdict(Counter)
    for start in range(0, len(keys), size):
        batch = keys.iloc[start:start + size]
        batch_tables(db, batch)
        base = native(db, staged, batch)
        stock_exposure(db)
        ref = trial(db, path).reindex(base.index)
        totals["D1"].update(d2.row_counts(ref, base, base, SPEC, None),
                            easy_only=int((base.eq(1) & ref.eq(0)).sum()), stock_only=int((base.eq(0) & ref.eq(1)).sum()))
        prior = base
        for name, switches in variants.items():
            after = trial(db, switches, admission_linkage.get(name),
                          name == "stock_positive", 24 if name.endswith("first_day") else 10000,
                          name in ("source_only", "stock_with_exposure"), name == "stock_order_anchor").reindex(base.index)
            totals[name].update(d2.row_counts(ref, base, after, SPEC, None))
            if name.startswith("stock_"):
                totals[name].update(stock_add=int((ref.eq(0) & after.eq(1)).sum()),
                                    stock_loss=int((ref.eq(1) & after.eq(0)).sum()))
            if name.startswith("path_"):
                totals[name]["step_affected"] += int((d2.changed_mask(prior, after, SPEC) & (ref.notna() | base.notna())).sum())
                prior = after
    if totals["control"]["affected"] or totals["D1"]["n"] != len(keys):
        raise ValueError
    return totals

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["demo", "miiv31"])
    parser.add_argument("--batch-stays", type=int, default=3000)
    args, stage = parser.parse_args(), "setup"
    try:
        logging.getLogger("easyicu").setLevel(logging.ERROR)
        tmp = run.private_tmp(None)
        with run.quiet(), duckdb.connect(config=dict(threads=8, memory_limit="14GB", temp_directory=str(tmp))) as db:
            staged = tmp / (args.dataset + "_projected")
            setup(db, DEMO if args.dataset == "demo" else run.source(args.dataset), staged)
            keys = db.execute("select stay_id from icu order by stay_id").df()
            ref = core.LANE / "ref" / ("demo22.duckdb" if args.dataset == "demo" else "miiv31.duckdb")
            stage = "validation"
            v = validate(db, ref, keys, args.batch_stays)
            agreement = {k: v[k] / v["n"] if v["n"] else 0 for k in ("flag", "onset")}
            passed = min(agreement.values()) >= 0.99
            if passed:
                stage = "measurement"
                totals = measure(db, staged, keys, args.batch_stays)
        observed = " ".join(f"{k}≥{min(99.9, int(rate * 1000) / 10):.1f}%" for k, rate in agreement.items())
        print("validation gate≥99%", observed, core.r10(v["n"]), *(core.r10(v["n"]-v[k]) for k in ("flag", "onset")), flush=True)
        if not passed:
            return 1
        for name, count in totals.items():
            print(name, d2.summary(count), flush=True)
            if name.startswith("stock_"):
                add, loss = count["stock_add"], count["stock_loss"]
                print(name, "vs stock replay", f"changed={core.r10(add + loss)}",
                      f"added={core.r10(add)} lost={core.r10(loss)}", flush=True)
        print("D1 direction", *(core.r10(totals["D1"][k]) for k in ("easy_only", "stock_only")))
        return 0
    except Exception as error:
        print(stage, type(error).__name__, flush=True)
        return 1
if __name__ == "__main__":
    raise SystemExit(main())
