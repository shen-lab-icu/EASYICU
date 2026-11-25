STATUS: DONE

## Product

- Guarded publication, grouped extraction and isolated stream batches share the spawn helper (`src/easyicu/api/extraction.py:1617`, `:10892`, `:4439`). It passes the resolved engine budget before imports and restores the caller's environment and Linux CPU affinity after launch.
- `src/easyicu/__init__.py:21` installs DuckDB's serial module default before `src/easyicu/storage_layout.py:21` imports DuckDB. `src/easyicu/runtime/duckdb_spill.py:152` seeds the default at extension level, and `:173` creates owned engines with the configured query budget.
- NumPy and pandas load during startup (`src/easyicu/api/extraction.py:21`). The pre-spawn environment at `:2730`–`:2753` sizes OpenMP, OpenBLAS, MKL, BLIS, Accelerate, Polars/Rayon and both NumExpr limits. Polars and NumExpr were unavailable locally, so their coverage is environment propagation.
- Arrow begins importing at `src/easyicu/storage_layout.py:22`. The spawn environment sizes its initial CPU and I/O pools, and worker setup applies the resolved counts at `src/easyicu/api/extraction.py:2914` and `:2916` when needed. The scanner at `src/easyicu/datasource.py:2923` already avoids resizing an unchanged count.
- Linux affinity at `src/easyicu/api/extraction.py:2778` bounds the worker and descendants across overlapping native pools. The RSS monitor at `:1672` adds a bookkeeping thread. Extraction defaults to in-process concept batching at `:2860` and requests one concept worker at `:4811`, so normal batches bypass the legacy executors at `src/easyicu/base.py:1217`, `:1257` and `src/easyicu/concept/__init__.py:2617`.

## Guarded synthetic run

`tests/core/test_c183b_extraction_worker_startup.py` runs 12 batches with the product RSS guard. Its subprocess removes the harness path and sets `RUN_WW3_GUARD=0`, matching the lead's addendum. Bound is N + 10 threads per process and N + 0.3 cores for mean process-tree CPU, including CI tolerance. Counts are rounded to tens and values below ten are suppressed. Base startup samples contained roughly 390 threads named `python` at both settings. Patched startup name counts were below the reporting threshold.

| N | Tree | Startup threads | Batch peak threads, in order | Batch average CPU cores, in order | Whole worker cores |
|---|---|---:|---|---|---:|
| 1 | Base | 390 | 390, 390, 390, 390, 390, 390, 390, 390, 390, 390, 390, 390 | 3.59, 2.71, 4.61, 4.53, 3.61, 3.75, 4.16, 4.16, 3.43, 4.75, 4.92, 3.79 | 2.78 |
| 1 | Patched | <10 | <10, <10, <10, <10, <10, <10, <10, <10, <10, <10, <10, <10 | 0.50, 0.50, 0.51, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.51, 0.50, 0.50 | 0.49 |
| 4 | Base | 390 | 400, 400, 400, 400, 400, 400, 400, 400, 400, 400, 400, 400 | 4.22, 5.09, 4.71, 4.74, 3.96, 4.04, 5.22, 5.33, 3.94, 4.12, 3.85, 5.30 | 2.81 |
| 4 | Patched | <10 | 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 | 2.08, 1.80, 2.61, 2.64, 2.46, 2.27, 2.56, 2.51, 2.52, 2.43, 3.01, 3.45 | 1.76 |

Both cases failed first on the base at `startup_default_bounded` and passed on the branch. Both published CSV files compare byte-for-byte against their respective base runs.

| Guard removed in a scratch checked-out source copy | Failing assertion at N=1 and N=4 | Result |
|---|---|---|
| Serial DuckDB default initialization | `startup_default_bounded` | FAIL as intended |
| Pre-import native and Arrow I/O environment propagation | `startup_env_correct` | FAIL as intended |
| Linux spawn affinity | `affinity_bounded` | FAIL as intended |

## Verification

- Pytest used `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest <file> -q --tb=no --basetemp="$TMPDIR/bt_c183b_<run>_<index>"` with a private cache. The module graph, slow score-callback contract and demo checks also used `-m ""`. Base and mutation runs prepended their scratch source.
- Named C183 checks, adjacent importers, all successor-v4 files and Figure 2 versioned CI passed, with the skips and known failure below. See `$TMPDIR/c183b_verified_status.txt` for per-file results and `$TMPDIR/c183b_mutation_status.txt` for mutation results.
- `node --test tests/js/c167_extraction_memory_setting.test.js` passed. `~/easyicu_dev9/venv311/bin/ruff check --no-cache` passed on the changed Python files.
- The publication-root file passed with default-source discovery disabled. The first-observed file failed on both revisions during concurrent runs and passed in the standalone branch rerun. The public-demo files skipped. Pinned-thesis tests reproduced the documented missing-contract failure on both revisions (`KNOWN_FAILURES.md:17`).
- A non-reentrant launch lock stalled synchronous fixture adapters during the first sweep. The D3, D8c and stay-table call-scope reruns passed with the fix. Superseded invocations without launch-time child PID receipts were left alone under the process-control rule.
- Both scorer-tree and execution-kernel membership match the base. The v4 rebind updates only `scorer_tree_sha256` at `benchmarks/figure2_canonical9/figure2_paper_rubric_v4.json:1646`.
- The scoped run used synthetic data. S2023 concerns manuscript gates, outside this worker-startup change. Expert fork and forkserver overrides retain inherited native pools. CPU affinity enforcement is Linux-specific. A caller that imports DuckDB before EasyICU can incur an initial default pool.
- The full segmented suite is the lead's merge gate. This run covers the authorized file-level scope.

## #742 real-data sampling

Run the pinned full eICU ventilator and other_scores workloads on base and candidate at the same 12,288 MiB resource budget and source binding. Use `EASYICU_MP_START_METHOD=spawn` without sitecustomize, `EASYICU_PARALLEL_MAX_WORKERS=1`, and both `EASYICU_ARROW_THREADS` and `EASYICU_DUCKDB_THREADS` set first to 1 and then to 4. Give the outer scope CPU capacity for the higher setting. Start sampling before spawn and continue through process-tree exit.

Record per-process `Threads` and thread-name histograms from `/proc` every 50 ms from startup, retaining the peak in each batch. Take CPU and monotonic wall deltas at batch boundaries and at tree exit. Record cgroup `cpu.stat usage_usec` for the enclosing scope separately to capture caller overhead. Compare published file bytes privately and return only rounded aggregate peaks, core ratios, and output parity.
