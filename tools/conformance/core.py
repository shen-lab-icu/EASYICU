"""In-memory, aggregate-only ICU concept comparisons."""
import csv
from dataclasses import dataclass, field
from functools import wraps
import importlib
from pathlib import Path
import sys
from typing import Callable

import numpy as np
import pandas as pd

from .call_origin import CallOriginError, ConformanceError, guard_calls

ID = "stay_id"
DATABASE = "miiv"
CODEX = Path.home() / "workspace/claude-ws/_codex"
LANE = Path.home() / "workspace/claude-ws/_data/v6_97f508c6/s732h2/laneD"
class ReleaseMismatch(Exception):
    pass

class NotEvaluable(Exception):
    pass
def masked(fn):
    @wraps(fn)
    def call(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ConformanceError:
            raise
        except Exception as exc:
            error = type(exc).__name__
        raise ConformanceError(error) from None
    return call
@dataclass(frozen=True)
class ConceptSpec:
    name: str
    key: str
    window: tuple[float, float] | None
    closed_end: bool = field(default=False, kw_only=True)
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
    missing_components: str = "available_criteria"
    fixes: dict[str, str] = field(default_factory=dict)
    grid_hour: float | None = None
    assessable: Callable | None = None
    reference_source: str = ""
    conformance_status: str = ""
    difference_reason: str = ""
    definition_versions: dict[str, str] | None = field(default=None, kw_only=True)

@dataclass
class Context:
    db: object
    source: Path
    stays: pd.Index
    scratch: dict = field(default_factory=dict)
    layer: str = ""

    def sql(self, query, params=None):
        return self.db.execute(query, params).df()

    def load(self, keys, stays, *, tables=False, **kwargs):
        from easyicu.api import load_concepts
        from easyicu.concept.availability_signal import table_availability
        from easyicu.resources import registered_definition

        definition = registered_definition(keys[0]) if len(keys) == 1 else None
        interval = "1h" if definition and (definition.sub_concepts or definition.depends_on) else None
        availability = {}
        options = dict(interval=interval, aggregate=False, merge=False, r_compatible=False,
                       parallel_workers=1, concept_workers=1, verbose=False, progress=False,
                       align_to_admission=True, availability_sink=availability)
        result = load_concepts(keys, database=DATABASE, data_path=self.source,
                               patient_ids={ID: stays}, **(options | kwargs))
        for key in keys:
            record = availability.get(key) or table_availability(result.get(key), key)
            if record and (record.status == "blocked" or record.evaluation_status == "not_evaluable"):
                raise NotEvaluable
        if tables:
            return result
        return {k: unwrap(v) for k, v in result.items()}


@guard_calls()
def discover():
    return [
        spec
        for file in sorted(Path(__file__).parent.glob("concepts_*.py"))
        if not file.stem.startswith("concepts_d2_")
        for spec in getattr(
            importlib.import_module(f"{__package__}.{file.stem}"), "CONCEPTS", ()
        )
    ]


def compare_tables(a, b, key=ID):
    if str(CODEX) not in sys.path:
        sys.path.insert(0, str(CODEX))
    from safe_compare import safe_compare

    result = safe_compare(a, b, keys=[key])
    if "error_type" in result:
        raise RuntimeError
    return result
@masked
def gate(ctx):
    from easyicu.pi_engine.tools_data import Population, _select_stays

    stays, _ = _select_stays(Population(exclude_chronic_dialysis=False), DATABASE, ctx.source)
    ref, easy = ctx.sql("SELECT stay_id FROM mimiciv_icu.icustays"), pd.DataFrame({ID: stays})
    if not ref[ID].is_unique or not easy[ID].is_unique or ref[ID].hasnans or easy[ID].hasnans:
        raise ValueError
    data = compare_tables(ref, easy)
    counts = dict(reference=len(ref), easy=len(easy), delta=len(easy) - len(ref),
                  reference_only=data["keys_only_a"], easy_only=data["keys_only_b"])
    ctx.stays = pd.Index(stays, name=ID)
    return counts, not any(counts[k] for k in ("delta", "reference_only", "easy_only"))
def dialysis_flow(ctx, batches):
    from easyicu.pi_engine.tools_data import _screen_dialysis, research_capability_profile
    profile = research_capability_profile(DATABASE)
    excluded = unavailable = 0
    for batch in batches:
        try:
            keep, screen = _screen_dialysis(batch, {}, profile, ctx.source, ID, True)
            if screen.get("status") == "applied":
                excluded += len(batch) - len(keep)
            else:
                unavailable += len(batch)
        except Exception:
            unavailable += len(batch)
    return f"dialysis screen excluded {r10(excluded)}, unavailable {r10(unavailable)}."
def unwrap(item):
    if getattr(item, "dur_var", None) is not None or getattr(item, "duration_column", None) is not None:
        raise TypeError
    return item if isinstance(item, pd.DataFrame) else item.data
def hours(series):
    if pd.api.types.is_timedelta64_dtype(series):
        return series.dt.total_seconds() / 3600
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        raise TypeError
    return series
def reduce_window(item, key, window, aggregation, time_col=None):
    frame = unwrap(item)
    if window is not None:
        time_col = time_col or getattr(item, "index_column", None)
        if not time_col:
            names = ("charttime", "time", "starttime", "datetime")
            candidates = (column for column in names if column in frame)
            time_col = next(candidates, "charttime") if frame.empty else next(candidates)
    if frame.empty:
        required = [ID, key] if window is None else [ID, key, time_col]
        missing = [column for column in required if column not in frame]
        if missing:
            raise KeyError(missing[0])
        return pd.Series(dtype=float, name=key, index=pd.Index([], name=ID))
    if window is not None:
        t = hours(frame[time_col])
        if not np.isfinite(t.to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError
        frame = frame.loc[t.ge(window[0]) & t.lt(window[1])]
    grouped = frame.groupby(ID, sort=False)[key]
    return grouped.sum(min_count=1) if aggregation == "sum" else grouped.agg(aggregation)


@guard_calls()
def easyicu_arm(ctx, spec, batch, *, layer):
    """Return the layer values and a cohort-indexed unknown mask."""
    from easyicu.pi_engine.tools_data import (
        AKI_REFERENCE_VALUES,
        ConceptColumn,
        Window,
        _ColumnError,
        _load_column,
    )

    if layer not in ("L1", "L2"):
        raise ValueError("Expected L1 or L2")
    window = spec.window
    if window is not None and spec.closed_end:
        # Both generic reducers use a half-open interval over float hours.
        window = (window[0], np.nextafter(window[1], np.inf))
    if layer == "L1":
        if not spec.l1:
            raise _ColumnError("Unavailable", code="harness_definition")
        w = Window(start_hours=window[0], end_hours=window[1]) if window else None
        if w is not None and spec.closed_end:
            # Preserve the float64 comparison bound for float32 time columns.
            w = w.model_copy(update={"end_hours": window[1]})
        mode = spec.missing_components if spec.key in AKI_REFERENCE_VALUES else None
        column = ConceptColumn(
            key=spec.key,
            window=w,
            aggregation=spec.aggregation if w else None,
            missing_components=mode,
            definition_versions=spec.definition_versions,
        )
        try:
            frame, _ = _load_column(column, DATABASE, ctx.source, ID, batch)
        except TypeError:
            if spec.key != "ggt" or w is None:
                raise
            item = ctx.load([spec.key], batch, tables=True)[spec.key]
            frame = unwrap(item)
            dtype = frame.dtypes.get(getattr(item, "index_column", None))
            if not frame.empty or getattr(dtype, "kind", None) not in ("m", "M"):
                raise
            values = reduce_window(item, spec.key, window, spec.aggregation)
        else:
            values = frame.set_index(ID, verify_integrity=True)[spec.key]
    elif spec.kernel:
        values = spec.kernel(ctx, spec, batch)
    else:
        versions = spec.definition_versions
        pins = {"definition_versions": versions} if versions else {}
        item = ctx.load([spec.key], batch, tables=True, **pins)[spec.key]
        frame = unwrap(item)
        value_col = (
            spec.key if spec.key in frame else getattr(item, "value_column", None)
        )
        if value_col is None or value_col == getattr(item, "index_column", None):
            raise KeyError
        values = reduce_window(item, value_col, window, spec.aggregation)
    return values, values.reindex(batch).isna()


def project_aki_stage(frame, spec):
    from easyicu.pi_engine.builder_aki import apply_aki_mode

    frame = frame.rename(columns={"aki_stage_reference": "kdigo_aki"})
    mode = spec.missing_components
    frame[spec.key], _ = apply_aki_mode(frame, spec.key, ID, "charttime", mode)
    return reduce_window(frame, spec.key, spec.window, "max")


def run_layers(ctx, spec, batch, results, errors):
    from easyicu.pi_engine.tools_data import _ColumnError

    for layer in results:
        try:
            values, _ = easyicu_arm(ctx, spec, batch, layer=layer)
            results[layer].append(pd.Series(values.array, index=values.index, name=values.name))
        except Exception as exc:
            reason = type(exc).__name__
            if isinstance(exc, CallOriginError):
                reason = str(exc)
            if isinstance(exc, _ColumnError):
                code = exc.detail.get("code") or exc.detail.get("availability_reason")
                allowed = {"harness_definition", "source_unavailable", "not_evaluable", "blocked",
                           "producer_returned_no_physical_output"}
                reason = "l1_unavailable:" + (code if isinstance(code, str) and code in allowed else reason)
            reasons = errors.setdefault(layer, {})
            n, count = reasons.get(reason, (0, 0))
            reasons[reason] = n + len(batch), count + 1
def r10(n):
    return "<10" if abs(n) < 10 else str((abs(n) // 10 * 10) * (-1 if n < 0 else 1))
def levels(x, categories):
    return {**{v: x.eq(v) for v in categories}, "NA": x.isna(),
            "other": x.notna() & ~x.isin(categories)}
def distribution(x, categories):
    if categories:
        return ", ".join(f"{v}={r10(mask.sum())}" for v, mask in levels(x, categories).items())
    n = x.count()
    if n < 10:
        return f"n={r10(n)}, suppressed"
    summary = [x.mean(), x.std(), *x.quantile([0.1, 0.5, 0.9])]
    stats = ", ".join(f"{k}={v:.1f}" for k, v in zip(("mean", "sd", "p10", "p50", "p90"), summary))
    return f"n={r10(n)}, {stats}"
def tolerance(x, spec):
    return 0 if spec.categories else np.maximum(spec.absolute, spec.relative * x.abs())
def equal(x, y, spec):
    return (x.isna() & y.isna()) | ((x - y).abs() <= tolerance(x, spec))
def agreement(n, errors):
    if errors < 10 and n >= 450:
        return "≥98", True
    if min(errors, n - errors) < 10:
        return "NA", None
    tenths = (n - errors) * 1000 // n
    return f"{tenths / 10:.1f}", bool(tenths >= 980)
def aligned(values, stays):
    if not values.index.is_unique or not values.index.isin(stays).all():
        raise ValueError
    return values.reindex(stays).astype(float)

@masked
def metrics(ref, easy, stays, spec, diagnostics=None, assessable=None):
    x, y = aligned(ref, stays), aligned(easy, stays)
    if np.isinf(x).any() or np.isinf(y).any():
        raise ValueError
    narrow = equal(x, y, spec)
    agree = narrow | ((x - y).abs() <= spec.grid_hour) if spec.grid_hour else narrow
    frames = [pd.DataFrame({ID: stays, "value": v.to_numpy()}) for v in (x, y.mask(agree, x))]
    errors = compare_tables(*frames)["per_col"]["value"]["rows_unequal"]
    n, both = len(stays), x.notna() & y.notna()
    missing = (x.isna() & y.isna()).sum()
    na_zero = (x.isna() & y.eq(0)) | (y.isna() & x.eq(0))
    small = both & ~agree & ((x - y).abs() <= np.maximum(2 * tolerance(x, spec), 0.05 * x.abs()))
    masks = dict(missing_easy_only=x.notna() & y.isna() & ~na_zero,
                 missing_ref_only=x.isna() & y.notna() & ~na_zero, na_vs_zero=na_zero,
                 value_small=small & (not spec.categories),
                 value_large=both & ~agree & ~(small & (not spec.categories)))
    owners, residual = {}, ~agree
    if spec.grid_hour:
        masks["grid"] = agree & ~narrow
        owners["grid"] = "design: hourly grid"
    reserved = {*masks, "unexplained", "zero_ref_only", "zero_easy_only"}
    for name, (owner, mask) in (diagnostics or {}).items():
        if name in reserved or not pd.api.types.is_bool_dtype(mask) or not mask.index.is_unique or not mask.index.isin(stays).all():
            raise ValueError
        masks[name] = mask.reindex(stays).fillna(False) & ~agree
        residual = residual & ~masks[name]
        owners[name] = owner
    masks["unexplained"] = residual
    rate, passes = agreement(n - missing, errors)
    negative = na_zero
    if assessable is not None:
        negative = negative | ((x.eq(0) | y.eq(0)) & ~assessable.reindex(stays, fill_value=False))
    negative &= ~agree & ~(x.gt(0) | y.gt(0))
    assessment = ((x.gt(0) & ~y.gt(0)).sum(), (y.gt(0) & ~x.gt(0)).sum(), negative.sum())
    return dict(n_union=r10(n), n_observed=r10(n - missing), n_ref=r10(x.count()), n_easy=r10(y.count()),
                n_both=r10(both.sum()), both_missing=r10(missing), rate=rate, passes=passes,
                rate_with_missing=agreement(n, errors)[0] if missing >= 10 and passes is not None else "NA",
                rate_1min=agreement(n - missing, (n - narrow.sum()))[0] if spec.grid_hour else "NA",
                assessment=tuple(map(r10, assessment)),
                ref_dist=distribution(x, spec.categories), easy_dist=distribution(y, spec.categories),
                counts={k: v.sum() for k, v in masks.items()}, owners=owners,
                zeros={"zero_ref_only": (na_zero & x.eq(0)).sum(), "zero_easy_only": (na_zero & y.eq(0)).sum()},
                confusion=tuple(tuple(r10((a & b).sum()) for b in levels(y, spec.categories).values())
                                for a in levels(x, spec.categories).values()) if spec.confusion else ())

@masked
@guard_calls()
def diagnose(ctx, spec, x, y):
    return spec.diagnose(ctx, spec, x, y) if spec.diagnose else None

@masked
def collect(ctx, specs, batches):
    prepared, rows = [], []
    for s in specs:
        try:
            ref = guard_calls()(s.reference)(ctx, s)
            prepared.append((s, ref, {"L1": [], "L2": []}, {}))
        except Exception as exc:
            cause = str(exc) if isinstance(exc, CallOriginError) else type(exc).__name__
            prepared.append((s, None, {"L1": [], "L2": []}, {"reference": cause}))
    for batch in batches:
        ctx.scratch["batch_frames"] = {}
        for spec, _, results, errors in prepared:
            run_layers(ctx, spec, batch, results, errors)
    ctx.scratch.pop("batch_frames", None)
    for spec, ref, results, errors in prepared:
        values = {k: pd.concat(v) if v else pd.Series(dtype=float) for k, v in results.items() if k not in errors}
        for layer, left, right in [("L1", "reference", "L1"), ("L2", "reference", "L2"), ("L1–L2", "L2", "L1")]:
            ctx.layer = layer
            failures = {f"{side}:{reason}": n for side in (left, right) if side != "reference"
                        for reason, (n, _) in errors.get(side, {}).items()}
            failed_batches = max((sum(n for _, n in errors.get(side, {}).values())
                                  for side in (left, right) if side != "reference"), default=0)
            try:
                if left == "reference" and "reference" in errors:
                    failures[f"reference:{errors['reference']}"] = len(ctx.stays)
                if not failures:
                    x, y = (ref if left == "reference" else values[left]), values[right]
                    assessment = None
                    if spec.assessable and left == "reference":
                        assessment = guard_calls()(spec.assessable)(ctx, spec)
                    row = metrics(x, y, ctx.stays, spec, diagnose(ctx, spec, x, y), assessment)
            except Exception as exc:
                failures[str(exc) if isinstance(exc, ConformanceError) else type(exc).__name__] = len(ctx.stays)
            if failures:
                row = dict(n_union=r10(len(ctx.stays)), rate="NA", counts=failures, owners={},
                           batches=f"{failed_batches}/{len(batches)} failed per most affected side")
            rows.append((spec, layer, row))
    ctx.layer = ""
    return rows
def write(out, notes, rows):
    out.mkdir(parents=True, exist_ok=True)
    fields = ("n_union", "n_observed", "rate", "rate_with_missing", "rate_1min", "n_ref", "n_easy",
              "n_both", "both_missing", "ref_dist", "easy_dist")
    assessment = ("positive_only_ref", "positive_only_easy", "assessable_negative_mismatch")
    header = ["concept", "window", "layer", *fields, *assessment, "discrepancies", "confusion", "failed_batches"]
    lines = ["# Concept conformance", "", *notes, "",
             "| Concept | Window | Layer | n_union | Observed agreement % | " + " | ".join(assessment)
             + " | Main discrepancy categories (count) |", "|---|---|---|---:|---:|---:|---:|---:|---|"]
    details, prior = [], None
    with (out / "conformance.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(header)
        for spec, layer, row in rows:
            window = f"[{spec.window[0]},{spec.window[1]}{']' if spec.closed_end else ')'} h" if spec.window else "stay"
            counts = row["counts"]
            main = sorted((k for k, n in counts.items() if n >= 10), key=counts.get, reverse=True)[:4]
            summary = ", ".join(f"{k} ({r10(counts[k])})" for k in main) or "<10 per category"
            assessed = list(row.get("assessment", ("NA",) * len(assessment)))
            cells = [spec.name, window, layer, row["n_union"], row["rate"], *assessed, summary]
            lines.append("| " + " | ".join(cells) + " |")
            writer.writerow([spec.name, window, layer, *(row.get(k, "NA") for k in fields), *assessed,
                             ", ".join(f"{k}={r10(n)}" for k, n in (counts | row.get("zeros", {})).items()),
                             row.get("confusion", ""), row.get("batches", "")])
            if prior != (spec.name, window):
                details.extend(["", f"## {spec.name} · {window}", "", spec.definition,
                                f"EasyICU `{spec.key}` · `{spec.owner}`.", ""])
            prior = spec.name, window
            details.append(f"- {layer} · " + " · ".join(f"{k} {row.get(k, 'NA')}" for k in fields[1:]))
            if row.get("batches"):
                details.append(f"  - {row['batches']}")
            if row.get("confusion"):
                details.append(f"  - Reference rows × EasyICU columns, {(*spec.categories, 'NA', 'other')}: {row['confusion']}")
            for k, n in (counts | row.get("zeros", {})).items():
                owner = row["owners"].get(k, "unclear")
                details.append(f"  - {k} ({r10(n)}) · suspected owner `{owner}`")
                proposal = spec.fixes.get(k, spec.fixes.get(layer, spec.fixes.get("*")))
                if proposal:
                    details.append(f"    - Fix proposal at 3c135b3ee · {proposal}")
    for label, passes in reversed((("≥98%", True), ("<98%", False), ("Suppressed or unavailable", None))):
        names = [f"{s.name} {s.window or 'stay'} {layer}" for s, layer, row in rows if row.get("passes") is passes]
        lines[2:2] = [f"- {label} · " + (", ".join(names) or "none")]
    (out / "CONFORMANCE.md").write_text("\n".join(lines + details) + "\n")
