import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import logging
import os
from pathlib import Path
import duckdb
import pandas as pd
from .core import ConformanceError, Context, LANE, ReleaseMismatch, collect, compare_tables, dialysis_flow, discover, gate, r10, write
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
def private_tmp(requested):
    default, lane = Path(os.environ["TMPDIR"]).absolute(), LANE.resolve()
    owner = default.relative_to(lane).parts[0]
    root, path = lane / owner, (requested or default).resolve()
    if owner in {"ref", "results", "vendor"} or not default.resolve().is_relative_to(root) or not path.is_relative_to(root):
        raise ValueError
    path.mkdir(parents=True, exist_ok=True)
    return path
@contextmanager
def quiet():
    with open(os.devnull, "w") as sink:
        saved = [os.dup(fd) for fd in (1, 2)]
        try:
            for fd in (1, 2):
                os.dup2(sink.fileno(), fd)
            with redirect_stdout(sink), redirect_stderr(sink):
                yield
        finally:
            for fd, original in enumerate(saved, start=1):
                os.dup2(original, fd)
                os.close(original)
def main():
    parser = argparse.ArgumentParser(description="Compare EasyICU concepts with stock mimic-code.")
    parser.add_argument("--dataset", choices=("demo", "miiv31"), required=True)
    parser.add_argument("--concepts", nargs="+", default=["all"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-stays", type=int, default=5000)
    parser.add_argument("--tmp-dir", type=Path)
    args = parser.parse_args()
    logging.getLogger("easyicu").setLevel(logging.ERROR)
    try:
        with quiet():
            os.environ["TMPDIR"] = str(private_tmp(args.tmp_dir))
            chosen = {name for arg in args.concepts for name in arg.split(",")}
            specs = discover()
            if (chosen != {"all"} and not chosen <= {s.name for s in specs}) or args.batch_stays < 1:
                raise ValueError
            specs = [s for s in specs if chosen == {"all"} or s.name in chosen]
            path = LANE / "ref" / ("demo22.duckdb" if args.dataset == "demo" else "miiv31.duckdb")
            config = {"threads": "8", "memory_limit": "12GB", "temp_directory": os.environ["TMPDIR"]}
            with duckdb.connect(str(path), read_only=True, config=config) as db:
                ctx = Context(db, source(args.dataset), pd.Index([]))
                counts, matched = gate(ctx)
                notes = [f"Reference mimic-code v3.0.1 · MIMIC-IV {'demo 2.2' if args.dataset == 'demo' else '3.1'}.",
                         f"Stay gate {'matched' if matched else 'mismatch'} · " + ", ".join(f"{k}={r10(n)}" for k, n in counts.items()),
                         "The primary builder comparison uses available criteria. Terminal clipping and cohort dialysis screening are off."]
                if not matched:
                    write(args.out, notes, [])
                    raise ReleaseMismatch
                if args.dataset == "miiv31":
                    columns = "itemid, label, fluid, category"
                    ref = ctx.sql(f"SELECT {columns} FROM mimiciv_hosp.d_labitems")
                    easy = ctx.sql(f"SELECT {columns} FROM read_parquet(?)", [str(ctx.source / "d_labitems.parquet")])
                    if not compare_tables(ref, easy, "itemid")["identical"]:
                        raise ReleaseMismatch
                    notes.append("The release-sensitive lab dictionary matches the reference.")
                batches = [ctx.stays[i:i + args.batch_stays].tolist() for i in range(0, len(ctx.stays), args.batch_stays)]
                notes.append(dialysis_flow(ctx, batches))
                rows = collect(ctx, specs, batches)
                write(args.out, notes + ctx.scratch.get("report_notes", []), rows)
    except Exception as exc:
        print(str(exc) if isinstance(exc, ConformanceError) else type(exc).__name__)
        return 1
    print("CONFORMANCE_COMPLETE")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
