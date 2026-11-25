# ICU concept conformance

Run `python -m tools.conformance.run --dataset demo|miiv31 --concepts all --out DIR`
with the worktree, `src` and the guard on PYTHONPATH. Select a subset with
`--concepts name another_name` or comma-separated names. Full runs use the lane's
memory admission check, 48 GiB scope and assigned CPU affinity.
`--batch-stays N` defaults to 5000. `--tmp-dir` defaults to `TMPDIR` and resolves
inside the caller's lane private directory, which is identified by `TMPDIR`.

Add `concepts_<group>.py` with `CONCEPTS: list[ConceptSpec]`. Each spec describes
one quantity and window. Discovery uses the module filenames.

- `name` is the report and CLI label. `key` is the registered EasyICU key.
- `window` is a half-open `(start_hour, end_hour)` relative to ICU admission.
  Use `None` for stay-level data. The reference query must use the same bounds.
  Stock first-day tables can have different boundaries, so recompute on the
  matched interval from source concepts. Builder window aggregation allows
  mean, median, min or max.
- `reference(ctx, spec)` returns a numeric Series indexed uniquely by ICU stay.
  Use `ctx.sql(sql, params=None)` and explicit projections. `ctx.stays` is the
  matched cohort. `definition` describes both sides and cites stock SQL paths.
  `owner` is the product module path.
- `categories` controls exact equality and categorical output. `confusion=True`
  adds an ordered matrix with reference on rows and NA and other after the
  declared categories. Numeric tolerance is max(`absolute`, `relative` × |ref|).
- `grid_hour` sets the one-hour tolerance in the output units for time values.
  Use a one-minute `absolute` tolerance and `relative=0` for the secondary rate.
  Grid reconciliations carry the owner `design: hourly grid`.
- `assessable(ctx, spec)` optionally returns a Boolean Series keyed by stay
  for the reference assessment rule. The default is reference availability.
  Positive-only counts use numeric values greater than zero.
- By default L2 uses the builder's extraction interval selection.
  `ctx.load([key], stays)` returns frames and checks typed availability.
  Use `tables=True` to receive wrappers for a custom duration-aware reducer.
  `kernel(ctx, spec, stays)` may override L2 and returns a numeric stay Series.
  `reduce_window` accepts a frame or point table, key, window, aggregation and
  optional time column. Numeric times are relative hours. Timedeltas convert
  to hours. Duration tables need a custom reducer.
- Set `l1=False` when the builder cannot represent the quantity. AKI reference
  keys use `missing_components="available_criteria"` by default.
- `ctx.scratch` holds per-run intermediates. `batch_frames` resets each batch.
  Scope scratch keys by quantity and window.
- `diagnose(ctx, spec, ref, easy)` returns
  `{category: (owner, boolean_series_indexed_by_stay)}`. Use `ctx.layer` to
  distinguish L1, L2, and L1–L2. Callbacks can be invoked several times for a spec.
  Derive masks by recomputation. Base buckets are disjoint. Causal masks may
  overlap, and `unexplained` counts the discrepancies outside their union.
  `fixes` maps category or layer names to base file:line proposals, with `*`
  as the fallback.

The 98% threshold uses the observed union. Both-missing is counted separately
and included in a secondary rate. Numeric rates require at least ten errors and
ten agreements. A cohort of at least 450 may report ≥98 when fewer than ten
errors remain even at the worst suppressed count. The secondary rate also
requires at least ten both-missing comparisons. Counts floor to tens.
