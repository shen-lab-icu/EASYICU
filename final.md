STATUS: STOP C123 assertion requires authorization to update

## Change

- On the base tip, `src/easyicu/api/extraction.py:274` clamps the worker count for a stop-bound module, and `:220` uses that count for both engines.
- `src/easyicu/api/extraction.py:214` sizes stop-bound Arrow and DuckDB pools from the runtime CPU owner, capped at four and lowered by explicit `max_workers` and per-engine environment limits. The module receipt carries each applied limit and `stop_bound_single_worker_engine_threads=<n>`, where `n` is the larger applied pool size.
- The stop-bound worker, DuckDB memory, wide-column limits and registered batch plans retain their base values. Non-stop-bound receipt bytes matched the base across the matrix below. Kernel membership matched the base file for file.
- `tests/core/test_c137_stop_bound_engine_threads.py` exercises worker setup, receipt limits, cap precedence and tier compatibility using synthetic inputs.

## Tests

All pytest commands used `~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider --basetemp=$TMPDIR/bt_<n> <one file>` with the requested `PYTHONPATH`. Every new test failed at its base assertion line below and passed after the change. Adjacent runs added `-rfEs`; the module graph also used `-m ""`.

| New test | Base assertion line | Scratch mutation and failing assertion |
|---|---:|---|
| `test_stop_bound_receipt_matches_worker_environment` | 71 | Removed engine separation. Worker environment assertion failed at 71. |
| `test_stop_bound_honors_engine_environment_caps` | 82 | Removed each engine cap separately. DuckDB assertion failed at 81, Arrow at 82. |
| `test_stop_bound_honors_explicit_worker_ceiling` | 88 | Removed explicit worker ceiling from engine sizing. Worker/pool tuple failed at 88. |
| `test_non_stop_bound_tiers_keep_base_receipt_bytes` | 110 | Applied stop-bound receipt fields to every tier. Base receipt bytes failed at 109. |
| `test_low_memory_stop_bound_preserves_limits_outside_engine_threads` | 116 | Removed the detected CPU ceiling. Low-memory receipt equality failed at 116. |

- C123 passes at the base. Its existing assertion at `tests/core/test_c123_extraction_resource_guard.py:131` requires both engines to stay at one thread with `max_workers=4`. C137 requires four when four cores are available. The existing-test edit restriction leaves this check red pending authorization.
- Named adjacent files passed for C124, C128, extraction RSS downgrade, extract chunk cap, stream resume and OOM evidence, native export batching, and Sepsis-3 execution mode parity.
- Static architecture, research agent module graph, repository hygiene, architecture measurement, package dependency directions, and execution kernel identity passed.
- Other importing core files: per-file command targets and results are in private scratch `adjacent-results.tsv`. Long-run `EXIT_OK` means successful execution with the summary count omitted. The pinned-thesis file reproduced the base failure recorded at `KNOWN_FAILURES.md:17`. The default slow marker deselected the optional demos and the score callback sweep.
- Ruff and `git diff --check` passed. The lead owns the demo regression and the real-data validation. The merge batch owns the full segmented suite.

## Predicted limits with default CPU caps

| Available GiB | Stop-bound | Workers | Arrow / DuckDB at 2 cores | At 4 cores | At 8 cores | DuckDB MB | Wide columns |
|---:|:---:|---:|:---:|:---:|:---:|---:|:---:|
| 8 | No | 1 | 1 / 1 | 1 / 1 | 1 / 1 | 2048 | default |
| 8 | Yes | 1 | 2 / 2 | 4 / 4 | 4 / 4 | 2048 | 2 |
| 12 | No | 8 | 8 / 8 | 8 / 8 | 8 / 8 | 3072 | default |
| 12 | Yes | 1 | 2 / 2 | 4 / 4 | 4 / 4 | 2048 | 2 |
| 14 | No | 8 | 8 / 8 | 8 / 8 | 8 / 8 | 3584 | default |
| 14 | Yes | 1 | 2 / 2 | 4 / 4 | 4 / 4 | 2048 | 2 |
| 16 | No | 8 | 8 / 8 | 8 / 8 | 8 / 8 | 4096 | default |
| 16 | Yes | 1 | 2 / 2 | 4 / 4 | 4 / 4 | 2048 | 2 |

The resolver cache limit is 512 MB across this matrix.

## Offline manuscript replay

`tools/replay_manuscript_gates.py` and `tools/calibrate_manuscript_replay.py` ran before and after with `--explain` and an after-run `--compare` against their respective base reports. Both used the specified proof root and the private copy under `artifacts/corpus/`. Historical tips were unpacked into private scratch for calibration. Coverage of `corpus83` was about 20 resolvable records, rounded to ten. The replay tool selects archived paths and attributed prior passes or expected drafts.

| Per-record check | Base to C137 |
|---|---|
| Newly blocked, delivered, or draft | None in each category. Every resolved outcome matched. |
| `MANUSCRIPT_REGISTERED_LABEL_LEAK` | Counts matched for every resolved record. |
| `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE` | Counts matched for every resolved record. |
| `MANUSCRIPT_UNVERIFIED_EVIDENCE` | Counts matched for every resolved record. |
| `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` | Counts matched for every resolved record. |

Delivery count held. Private per-record comparisons are in `replay/*-per-record-counts.json`.
