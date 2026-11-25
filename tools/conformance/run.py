"""Run with python -m tools.conformance.run."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import logging
import os
from pathlib import Path

import duckdb
import pandas as pd

from .core import Context, LANE, ReleaseMismatch, collect, compare_tables, dialysis_flow, discover, gate, r10, write

def source(dataset):
    if dataset == "miiv31":
        return Path.home() / "workspace/databases/mimiciv"
    os.environ.setdefault("EASYICU_DEMO_CACHE_DIR", str(Path.home() / "easyicu_dev9/demo_sources/miiv_demo_v2_2/out"))
    from easyicu.webserver.demo_source_storage import SOURCES, source_paths, verified_public_demo_raw

    demo = next(s for s in SOURCES if s.id == "mimic_iv_demo_v2_2")
    raw = source_paths(demo).raw
    if demo.version != "2.2" or not verified_public_demo_raw(raw):
        raise ReleaseMismatch
    return raw

def check_lab_dictionary(ctx):
    columns = "itemid, label, fluid, category"
    ref = ctx.sql(f"SELECT {columns} FROM mimiciv_hosp.d_labitems")
    easy = ctx.sql(f"SELECT {columns} FROM read_parquet(?)", [str(ctx.source / "d_labitems.parquet")])
    if not compare_tables(ref, easy, "itemid")["identical"]:
        raise ReleaseMismatch

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("demo", "miiv31"), required=True)
    parser.add_argument("--concepts", nargs="+", default=["all"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-stays", type=int, default=5000)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            specs = discover()
            chosen = {name for arg in args.concepts for name in arg.split(",")}
            if chosen != {"all"} and not chosen <= {s.name for s in specs} or args.batch_stays < 1:
                raise ValueError
            specs = [s for s in specs if chosen == {"all"} or s.name in chosen]
            path = LANE / "ref" / ("demo22.duckdb" if args.dataset == "demo" else "miiv31.duckdb")
            config = {"threads": "8", "memory_limit": "12GB", "temp_directory": str(LANE / "codex_ld1/tmp/duckdb")}
            with duckdb.connect(str(path), read_only=True, config=config) as db:
                ctx = Context(db, source(args.dataset), pd.Index([]))
                counts, matched = gate(ctx)
                notes = [f"Reference mimic-code v3.0.1 · MIMIC-IV {'demo 2.2' if args.dataset == 'demo' else '3.1'}.",
                         f"Stay gate {'matched' if matched else 'mismatch'} · " + ", ".join(f"{k}={r10(n)}" for k, n in counts.items()),
                         "Builder uses available criteria, no terminal clip and the full unscreened cohort."]
                if not matched:
                    write(args.out, notes, [])
                    raise ReleaseMismatch
                if args.dataset == "miiv31":
                    check_lab_dictionary(ctx)
                    notes.append("The converted lab dictionary matches the reference's release-sensitive dictionary.")
                batches = [ctx.stays[i:i + args.batch_stays].tolist() for i in range(0, len(ctx.stays), args.batch_stays)]
                notes.append(dialysis_flow(ctx, batches))
                write(args.out, notes, collect(ctx, specs, batches))
    except Exception as e:
        print(type(e).__name__)
        return 1
    print("CONFORMANCE_COMPLETE")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
