# ICU concept conformance

Run `python -m tools.conformance.run --dataset demo|miiv31 --concepts all --out DIR`
from the worktree with `src`, the worktree and the guard on PYTHONPATH.
Use `--concepts name another_name` or comma-separated names for a subset.
For full data, use the lane's admission check, 48 GiB scope and CPUs 144–151.
`--batch-stays N` controls the EasyICU batch size and defaults to 5000.

Add `concepts_<group>.py` next to `core.py` with `CONCEPTS: list[ConceptSpec]`.
The runner discovers these files automatically. Each spec describes one window.

- `name` is the report and CLI name. `key` is the registered EasyICU key.
- `window` is a half-open `(start_hour, end_hour)` relative to ICU admission.
  Use `None` for a stay-level concept. `aggregation` is the pandas reduction.
  The builder accepts mean, median, min or max for a window.
- `reference(ctx, spec)` returns a numeric Series indexed by ICU stay.
  Query stock `mimiciv_derived` via `ctx.sql(sql, params=None)`, with explicit
  projections. `ctx.stays` is the matched ICU stay index.
- `definition` gives both sides' definitions, cited stock SQL files and any
  comparison choices. `owner` is the EasyICU module path.
- `categories` enumerates categorical levels and applies exact equality.
  `confusion=True` reports counts in that order, reference on rows.
  Otherwise equality uses max(`absolute`, `relative` × |reference|).
- By default L2 loads `key` with `ctx.load([key], stays)` and aggregates the
  unmerged frame. The loader returns a mapping of keys to pandas frames.
  `kernel(ctx, spec, stays)` can override this, returning a
  numeric Series indexed by stay for the batch. `reduce_window` accepts a
  frame, key, window, reduction and optional time-column name. Numeric times
  must be in hours. Timedeltas are converted to hours.
- `ctx.scratch` is per-run memory for derived intermediate results. Use keys
  scoped to the spec and window. The runner resets `batch_frames` each batch.
- Set `l1=False` for a quantity the builder cannot represent. Builder
  `_ColumnError` is reported under its masked class.
- `diagnose(ctx, spec, ref, easy)` optionally returns
  `{category: (owner, boolean_series_indexed_by_stay)}`. It runs for L2 vs
  reference. Assign causal categories by recomputation. They can overlap.
  Only mismatches enter discrepancy counts.

Reports show L1 vs reference, L2 vs reference and L1 vs L2. The final pair
uses L2 as the tolerance denominator. The matched cohort is the denominator.
Both-missing agrees and has its own count. NA vs zero is a subset of the
one-sided missing counts. Small continuous discrepancies are within the larger
of twice tolerance and 5% of the comparator. Counts floor to tens. Counts
below ten are suppressed, as are rates and summaries with support below ten.

Keep all stay values in memory. Join any diagnostic filters against in-memory
relations and keep exception output to class names and rounded counts.
