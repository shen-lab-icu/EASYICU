"""Replay pinned MIMIC-IV ventilation SQL over EasyICU raw chart events."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import logging
from math import ceil, floor, sqrt
from pathlib import Path
import re
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd
from . import concepts_sepsis_sofa_vent_vaso as d1, core
ITEMS = (220339, 223834, 223835, 223848, 223849, 224684, 224685, 224686, 224687,
         224688, 224689, 224690, 224691, 224696, 224700, 226732, 227287, 227582, 229314)
SPECS = [spec for spec in d1.CONCEPTS if spec.name in ("vent_24h", "vent_hours", "vent_class")]


def pinned_select(vendor, path):
    sql = re.sub(r"--[^\n]*|/\*[\s\S]*?\*/", "", (vendor / path).read_text())
    return re.split(r"\bAS\s+(?=WITH\b)", sql, maxsplit=1, flags=re.I)[1].strip().removesuffix(";")

def chart_queries(vendor):
    settings, oxygen = (
        pinned_select(vendor, f"measurement/{name}.sql").replace("mimiciv_icu.chartevents", "chart_batch")
        for name in ("ventilator_setting", "oxygen_delivery")
    )
    vent = pinned_select(vendor, "treatment/ventilation.sql").replace("mimiciv_derived.", "")
    stage, tail = re.split(r"\)\s*,\s*vd1\s+AS\s*\(", vent, maxsplit=1, flags=re.I)
    return settings, oxygen, stage + ") SELECT * FROM vd0", "WITH vd0 AS (FROM chart_classes), vd1 AS (" + tail

def replay(db, queries, batches):
    settings, oxygen, classified, episodes = queries
    gapless, n = re.subn(r">=\s*14\b", ">= 'Infinity'::DOUBLE", episodes, count=1)
    last, m = re.subn(r"ELSE\s+charttime_lead\b", "ELSE charttime", episodes, count=1, flags=re.I)
    if (n, m) != (1, 1):
        raise RuntimeError
    db.execute("CREATE OR REPLACE TEMP VIEW chart_batch AS FROM chart WHERE batch = 0")
    db.execute(f"CREATE OR REPLACE TEMP VIEW ventilator_setting AS {settings}")
    db.execute(f"CREATE OR REPLACE TEMP VIEW oxygen_delivery AS {oxygen}")
    for batch in range(batches):
        db.execute(f"CREATE OR REPLACE TEMP VIEW chart_batch AS FROM chart WHERE batch = {batch}")
        db.execute(f"CREATE OR REPLACE TEMP TABLE chart_classes AS {classified}")
        for name, query in (("chart_stock", episodes), ("gap", gapless), ("endpoint", last)):
            action = f"CREATE TEMP TABLE {name} AS" if batch == 0 else f"INSERT INTO {name}"
            db.execute(f"{action} {query}")

def chart_reduce(ctx, table, *, trach=False, clip=True):
    inv = "('InvasiveVent', 'Tracheostomy')" if trach else "('InvasiveVent')"
    frame = ctx.sql(f"""SELECT t.stay_id, epoch(t.starttime - b.intime) / 3600 AS starttime,
        epoch(t.endtime - b.intime) / 3600 AS endtime, ventilation_status IN {inv} AS vent_ind,
        CASE WHEN vent_ind THEN 'invasive' ELSE 'noninvasive' END AS mech_vent
        FROM {table} t JOIN bounds b USING (stay_id)
        WHERE vent_ind OR ventilation_status = 'NonInvasiveVent'""")
    frame.attrs["conformance_time"] = "starttime"
    if not clip:
        ctx.db.execute("CREATE OR REPLACE VIEW mimiciv_icu.icustays AS "
                       "SELECT * REPLACE (TIMESTAMP '9999-01-01' AS outtime) FROM bounds")
    result = kernel_reduce(ctx, dict.fromkeys(("vent_ind", "mech_vent"), frame))
    if not clip:
        ctx.db.execute("CREATE OR REPLACE VIEW mimiciv_icu.icustays AS FROM bounds")
    return result

def kernel_reduce(ctx, frames):
    ctx.scratch.update({(key, None, tuple(ctx.stays)): frame for key, frame in frames.items()})
    return {spec.name: d1.ventilation_kernel(ctx, spec, ctx.stays) for spec in SPECS}

def easy_reduce(ctx, scratch):
    from easyicu.api import load_concepts
    with TemporaryDirectory(dir=scratch) as source:
        for name in ("icustays.parquet", "procedureevents.parquet"):
            copyfile(ctx.source / name, Path(source) / name)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            frames = load_concepts(["vent_ind", "mech_vent"], database="miiv", data_path=source, interval=None,
                                  aggregate=False, merge=False, r_compatible=False, parallel_workers=1,
                                  concept_workers=1, verbose=False, progress=False, align_to_admission=True)
    return kernel_reduce(ctx, frames)

def errors(left, right, spec):
    right = right.mask(core.equal(left, right, spec), left)
    report = core.compare_tables(left.rename("value").reset_index(), right.rename("value").reset_index(), core.ID)
    if "error_type" in report or report["keys_only_a"] or report["keys_only_b"]:
        raise RuntimeError
    return int(report["per_col"]["value"]["rows_unequal"])

def estimate(n, wrong):
    if n < 10 or (n < 10000 and min(wrong, n - wrong) < 10):
        return "suppressed"
    p = (n - wrong) / n
    z = 1.959963984540054
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    lo, hi = max(0, floor((center - half) * 1000)), min(1000, ceil((center + half) * 1000))
    point = "≥99.9%" if wrong < 10 else f"{floor(p * 1000) / 10:.1f}%"
    return f"{point} [{lo / 10:.1f}, {hi / 10:.1f}]"

def compare(stock, easy, chart, swaps):
    for spec in SPECS:
        ref, base, raw = (result[spec.name] for result in (stock, easy, chart))
        fixed = ref.notna() | base.notna()
        for name, value, anchor in [("baseline", base, base), ("chart", raw, base)] + [
            (key, result[spec.name], raw) for key, result in swaps.items()
        ]:
            x, y, previous = ref[fixed], value[fixed], anchor[fixed]
            wrong = errors(x, y, spec)
            yield dict(swap=name, metric=spec.name, changed=core.r10(errors(previous, y, spec)),
                       agreement=estimate(len(x), wrong), n=core.r10(len(x)), mismatched=core.r10(wrong),
                       stock_only=core.r10(int((x.gt(0) & y.eq(0)).sum())),
                       replay_only=core.r10(int((y.gt(0) & x.eq(0)).sum())), thesis="S2 primary, S3")

def measure(source, reference, vendor, scratch, batches):
    def literal(path):
        return "'" + str(path).replace("'", "''") + "'"
    logging.getLogger("easyicu").setLevel(logging.ERROR)
    with duckdb.connect(config={"threads": 8, "memory_limit": "22GB", "temp_directory": str(scratch)}) as db:
        db.execute("CREATE SCHEMA mimiciv_icu; CREATE SCHEMA mimiciv_derived")
        db.execute("CREATE TEMP TABLE bounds AS SELECT stay_id, CAST(intime AS TIMESTAMP) intime, "
                   "CAST(outtime AS TIMESTAMP) outtime "
                   "FROM read_parquet(?)", [str(source / "icustays.parquet")])
        db.execute("CREATE VIEW mimiciv_icu.icustays AS FROM bounds")
        stays = pd.Index(db.sql("SELECT stay_id FROM bounds").df()[core.ID], name=core.ID)
        if stays.has_duplicates or stays.hasnans:
            raise ValueError
        ctx = core.Context(db, source, stays)
        db.execute("CREATE TEMP TABLE chart AS SELECT subject_id, stay_id, CAST(charttime AS TIMESTAMP) charttime, "
                   "CAST(storetime AS TIMESTAMP) storetime, itemid, value, valuenum, valueuom, "
                   f"hash(subject_id) % {batches} AS batch FROM read_parquet(?) WHERE itemid IN {ITEMS}",
                   [str(source / "chartevents" / "*.parquet")])
        replay(db, chart_queries(vendor), batches)
        chart = chart_reduce(ctx, "chart_stock")
        stock = chart
        if reference.name != "-":
            db.execute(f"ATTACH {literal(reference)} AS stock (READ_ONLY)")
            db.execute("CREATE VIEW mimiciv_derived.ventilation AS FROM stock.mimiciv_derived.ventilation")
            stock = {spec.name: d1.ventilation_ref(ctx, spec) for spec in SPECS}
        swaps = {name: chart_reduce(ctx, name) for name in ("gap", "endpoint")}
        swaps.update(invasive=chart_reduce(ctx, "chart_stock", trach=True),
                     clipping=chart_reduce(ctx, "chart_stock", clip=False))
        return list(compare(stock, easy_reduce(ctx, scratch), chart, swaps))


if __name__ == "__main__":
    try:
        source, reference, vendor, scratch = map(Path, sys.argv[1:])
        print(json.dumps(measure(source, reference, vendor, scratch, 16), indent=2))
    except Exception as exc:
        print(type(exc).__name__, 1, file=sys.stderr)
        sys.exit(1)
