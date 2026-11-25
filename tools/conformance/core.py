"""In-memory, aggregate-only ICU concept comparisons."""
from dataclasses import dataclass, field
import csv
import importlib
from pathlib import Path
import sys
from typing import Callable

import numpy as np
import pandas as pd

ID = "stay_id"
DATABASE = "miiv"
CODEX = Path.home() / "workspace/claude-ws/_codex"
LANE = Path.home() / "workspace/claude-ws/_data/v6_97f508c6/s732h2/laneD"

class ReleaseMismatch(Exception):
    pass

@dataclass(frozen=True)
class ConceptSpec:
    name: str
    key: str
    window: tuple[float, float] | None
    aggregation: str
    reference: Callable
    definition: str
    owner: str
    categories: tuple[int, ...] = ()
    absolute: float = 1e-6
    relative: float = 0.005
    kernel: Callable | None = None
    diagnose: Callable | None = None
    l1: bool = True
    confusion: bool = False

@dataclass
class Context:
    db: object
    source: Path
    stays: pd.Index
    scratch: dict = field(default_factory=dict)

    def sql(self, query, params=None):
        return self.db.execute(query, params).df()

    def load(self, keys, stays, **kwargs):
        from easyicu.api import load_concepts

        options = dict(interval=None, aggregate=False, merge=False, r_compatible=False,
                       parallel_workers=1, concept_workers=1, verbose=False, progress=False,
                       align_to_admission=True)
        result = load_concepts(keys, database=DATABASE, data_path=self.source, patient_ids={ID: stays}, **(options | kwargs))
        return {k: v if isinstance(v, pd.DataFrame) else v.data for k, v in result.items()}

def discover():
    return [spec for file in sorted(Path(__file__).parent.glob("concepts_*.py"))
            for spec in importlib.import_module(f"{__package__}.{file.stem}").CONCEPTS]

def compare_tables(a, b, key=ID):
    sys.path[:0] = [str(CODEX)] if str(CODEX) not in sys.path else []
    from safe_compare import safe_compare

    result = safe_compare(a, b, keys=[key])
    if "error_type" in result:
        raise RuntimeError
    return result

def gate(ctx):
    from easyicu.pi_engine.tools_data import Population, _select_stays

    stays, _ = _select_stays(Population(exclude_chronic_dialysis=False), DATABASE, ctx.source)
    ref, easy = ctx.sql("SELECT stay_id FROM mimiciv_icu.icustays"), pd.DataFrame({ID: stays})
    data = compare_tables(ref, easy)
    counts = dict(reference=len(ref), easy=len(easy), delta=len(easy) - len(ref),
                  reference_only=data["keys_only_a"], easy_only=data["keys_only_b"])
    ctx.stays = pd.Index(stays, name=ID)
    return counts, not any(counts[k] for k in ("delta", "reference_only", "easy_only"))

def dialysis_flow(ctx, batches):
    from easyicu.pi_engine.tools_data import _screen_dialysis, research_capability_profile
    excluded = unavailable = 0
    for batch in batches:
        try:
            keep, screen = _screen_dialysis(batch, {}, research_capability_profile(DATABASE), ctx.source, ID, True)
            if screen.get("status") == "unavailable":
                unavailable += len(batch)
            else:
                excluded += len(batch) - len(keep)
        except Exception:
            unavailable += len(batch)
    return f"dialysis screen excluded {r10(excluded)}, unavailable {r10(unavailable)}."

def hours(series):
    if pd.api.types.is_timedelta64_dtype(series):
        return series.dt.total_seconds() / 3600
    return pd.to_numeric(series, errors="coerce")

def reduce_window(frame, key, window, aggregation, time_col=None):
    if window is not None:
        time_col = time_col or next(c for c in ("charttime", "time", "datetime") if c in frame)
        t = hours(frame[time_col])
        frame = frame.loc[t.ge(window[0]) & t.lt(window[1])]
    grouped = frame.groupby(ID, sort=False)[key]
    return grouped.sum(min_count=1) if aggregation == "sum" else grouped.agg(aggregation)

def run_layers(ctx, spec, batch, results, errors):
    from easyicu.pi_engine.tools_data import ConceptColumn, Window, _ColumnError, _load_column
    for layer in results:
        try:
            if layer == "L1":
                if not spec.l1:
                    raise _ColumnError("No registered builder output for this quantity.")
                w = Window(start_hours=spec.window[0], end_hours=spec.window[1]) if spec.window else None
                mode = "available_criteria" if spec.key == "kdigo_aki" else None
                column = ConceptColumn(key=spec.key, window=w, aggregation=spec.aggregation if w else None, missing_components=mode)
                frame, _ = _load_column(column, DATABASE, ctx.source, ID, batch)
                values = frame.set_index(ID, verify_integrity=True)[spec.key]
            elif spec.kernel:
                values = spec.kernel(ctx, spec, batch)
            else:
                frame = ctx.load([spec.key], batch).get(spec.key)
                values = (pd.Series(dtype=float) if frame is None or frame.empty else
                          reduce_window(frame, spec.key, spec.window, spec.aggregation))
            results[layer].append(values)
        except Exception as e:
            reason = "l1_unavailable:_ColumnError" if isinstance(e, _ColumnError) else type(e).__name__
            reasons = errors.setdefault(layer, {})
            reasons[reason] = reasons.get(reason, 0) + len(batch)

def r10(n):
    return "<10" if abs(n) < 10 else str((abs(n) // 10 * 10) * (-1 if n < 0 else 1))

def distribution(x, categories):
    x = x.dropna()
    if categories:
        return ", ".join(f"{v}={r10(x.eq(v).sum())}" for v in categories)
    summary = [x.mean(), x.std(), *x.quantile([0.1, 0.5, 0.9])]
    stats = ", ".join(f"{k}={v:.1f}" if pd.notna(v) else f"{k}=NA"
                      for k, v in zip(("mean", "sd", "p10", "p50", "p90"), summary)) if len(x) >= 10 else "suppressed"
    return f"n={r10(len(x))}, {stats}"

def tolerance(x, spec):
    return 0 if spec.categories else np.maximum(spec.absolute, spec.relative * x.abs())

def equal(x, y, spec):
    return (x.isna() & y.isna()) | ((x - y).abs() <= tolerance(x, spec))

def metrics(ref, easy, stays, spec, diagnostics=None):
    x = ref.reindex(stays).astype(float)
    y = easy.reindex(stays).astype(float)
    agree = equal(x, y, spec)
    frames = [pd.DataFrame({ID: stays, "value": v.to_numpy()}) for v in (x, y.mask(agree, x))]
    errors = compare_tables(*frames)["per_col"]["value"]["rows_unequal"]
    n, both = len(stays), x.notna() & y.notna()
    na_zero = (x.isna() & y.eq(0)) | (y.isna() & x.eq(0))
    small = both & ~agree & ((x - y).abs() <= np.maximum(2 * tolerance(x, spec), 0.05 * x.abs()))
    masks = dict(missing_easy_only=x.notna() & y.isna(), missing_ref_only=x.isna() & y.notna(),
                 na_vs_zero=na_zero, value_small=small & (not spec.categories),
                 value_large=both & ~agree & ~(small & (not spec.categories)))
    owners = {}
    for name, (owner, mask) in (diagnostics or {}).items():
        masks[name] = mask.reindex(stays, fill_value=False) & ~agree
        owners[name] = owner
    rate = 100 * (n - errors) / n if n else 0
    return dict(n_union=r10(n), n_ref=r10(x.notna().sum()), n_easy=r10(y.notna().sum()),
                n_both=r10(both.sum()), both_missing=r10((x.isna() & y.isna()).sum()),
                rate=f"{rate:.1f}" if n >= 10 else "NA", passes=rate >= 98,
                ref_dist=distribution(x, spec.categories), easy_dist=distribution(y, spec.categories),
                counts={k: v.sum() for k, v in masks.items()}, owners=owners,
                confusion=tuple(tuple(r10((x.eq(a) & y.eq(b)).sum()) for b in spec.categories)
                                for a in spec.categories) if spec.confusion else ())

def collect(ctx, specs, batches):
    prepared = [(s, s.reference(ctx, s), {"L1": [], "L2": []}, {}) for s in specs]
    for batch in batches:
        ctx.scratch["batch_frames"] = {}
        for spec, _, results, errors in prepared:
            run_layers(ctx, spec, batch, results, errors)
    del ctx.scratch["batch_frames"]
    rows = []
    for spec, ref, results, errors in prepared:
        values = {k: pd.concat(v) if v else pd.Series(dtype=float) for k, v in results.items() if k not in errors}
        for layer, left, right in [("L1", "reference", "L1"), ("L2", "reference", "L2"), ("L1–L2", "L2", "L1")]:
            failures = errors.get(right, {}) | errors.get(left, {})
            if failures:
                row = dict(n_union=r10(len(ctx.stays)), rate="NA", counts=failures, owners={})
            else:
                x, y = (ref if left == "reference" else values[left]), values[right]
                diagnostic = spec.diagnose(ctx, spec, x, y) if spec.diagnose and layer == "L2" else None
                row = metrics(x, y, ctx.stays, spec, diagnostic)
            rows.append((spec, layer, row))
    return rows

def write(out, notes, rows):
    out.mkdir(parents=True, exist_ok=True)
    fields = ("n_union", "rate", "n_ref", "n_easy", "n_both", "both_missing", "ref_dist", "easy_dist")
    header = ["concept", "window", "layer", *fields, "discrepancies", "confusion"]
    lines = ["# Concept conformance", "", *notes, "",
             "| Concept | Window | Layer | n_union | Agreement % | Main discrepancy categories (count) |",
             "|---|---|---|---:|---:|---|"]
    details, prior = [], None
    with (out / "conformance.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(header)
        for spec, layer, row in rows:
            window = f"[{spec.window[0]},{spec.window[1]}) h" if spec.window else "stay"
            counts = row["counts"]
            main = sorted((k for k, n in counts.items() if n >= 10), key=counts.get, reverse=True)[:4]
            summary = ", ".join(f"{k} ({r10(counts[k])})" for k in main) or "<10 per category"
            lines.append(f"| {spec.name} | {window} | {layer} | {row['n_union']} | {row['rate']} | {summary} |")
            writer.writerow([spec.name, window, layer, *(row.get(k, "NA") for k in fields),
                             ", ".join(f"{k}={r10(n)}" for k, n in counts.items()), row.get("confusion", "")])
            if prior != (spec.name, window):
                details.extend(["", f"## {spec.name} · {window}", "", spec.definition,
                                f"EasyICU `{spec.key}` · `{spec.owner}`.", ""])
            prior = spec.name, window
            details.append(f"- {layer} · " + " · ".join(f"{k} {row.get(k, 'NA')}" for k in fields[2:]))
            if row.get("confusion"):
                details.append(f"  - Reference rows × EasyICU columns, stages {spec.categories}: {row['confusion']}")
            default = "builder:tools_data" if layer == "L1–L2" else f"kernel:{spec.owner}" if layer == "L2" else "unclear"
            for k, n in counts.items():
                owner = row["owners"].get(k, "builder:tools_data" if k.startswith("l1_unavailable") else default)
                details.append(f"  - {k} ({r10(n)}) · suspected owner `{owner}`")
    for label, passes in (("≥98%", True), ("<98%", False)):
        names = [f"{s.name} {s.window or 'stay'} {layer}" for s, layer, row in rows
                 if row["rate"] != "NA" and row["passes"] == passes]
        lines[2:2] = [f"- {label} · " + (", ".join(names) or "none")]
    (out / "CONFORMANCE.md").write_text("\n".join(lines + details) + "\n")
