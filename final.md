STATUS: DONE

## Changes

- `src/easyicu/api/extraction.py:229` caps stop-bound engine threads by detected cores, four, and the tier's worker cap before clamping the worker count to one. Explicit `max_workers` and the per-engine environment caps can reduce threads further. The receipt reason stays `stop_bound_single_worker_engine_threads=<n>`.
- `tests/core/test_c123_extraction_resource_guard.py:127` pins the runtime CPU owner to four cores and checks both memory tiers. Its memory, wide-column, RSS and isolation assertions are intact.
- `tests/core/test_c137_stop_bound_engine_threads.py:113` checks the full single-worker tier receipt and the higher tier on two cores.

## Predicted limits with default CPU caps

| Available GiB | Stop-bound | Workers | Arrow / DuckDB at 2 cores | At 4 cores | At 8 cores | DuckDB MB | Wide columns |
|---:|:---:|---:|:---:|:---:|:---:|---:|:---:|
| 8 | No | 1 | 1 / 1 | 1 / 1 | 1 / 1 | 2048 | default |
| 8 | Yes | 1 | 1 / 1 | 1 / 1 | 1 / 1 | 2048 | 2 |
| 12 | No | 8 | 8 / 8 | 8 / 8 | 8 / 8 | 3072 | default |
| 12 | Yes | 1 | 2 / 2 | 4 / 4 | 4 / 4 | 2048 | 2 |
| 14 | No | 8 | 8 / 8 | 8 / 8 | 8 / 8 | 3584 | default |
| 14 | Yes | 1 | 2 / 2 | 4 / 4 | 4 / 4 | 2048 | 2 |
| 16 | No | 8 | 8 / 8 | 8 / 8 | 8 / 8 | 4096 | default |
| 16 | Yes | 1 | 2 / 2 | 4 / 4 | 4 / 4 | 2048 | 2 |

The resolver cache limit is 512 MB throughout. The intermediate 10 GiB tier on 8 cores gives a stop-bound worker 2 / 2 threads. Non-stop-bound receipt bytes matched the C137 baseline across the table. Kernel membership matched file for file at 578.

## Failing-first and S2015 mutation evidence

The updated tests failed on the C137 baseline at the 8 GiB assertions and passed with the fix. Each mutation ran in a private scratch copy.

| Test | C137 baseline | Removed pre-clamp tier ceiling | Coupled engines to the clamped worker count |
|---|---|---|---|
| C123 `test_stop_bound_execution_limits_bound_batch_independent_engine_memory` | FAIL at :143, 8 GiB worker and thread equality | FAIL at :143, same assertion | FAIL at :134, 12 GiB engines equal four |
| C137 `test_stop_bound_engines_respect_memory_tier_and_available_cores` | FAIL at :115, 8 GiB receipt equality | FAIL at :115, same assertion | FAIL at :130, 12 GiB engines equal two |
| C137 `test_stop_bound_receipt_matches_worker_environment` | | | FAIL at :71, 12 GiB worker environment |
| C137 `test_stop_bound_honors_engine_environment_caps` | | | FAIL at :82, Arrow environment cap |
| C137 `test_stop_bound_honors_explicit_worker_ceiling` | | | FAIL at :88, worker and engine tuple |

Removing the detected-core ceiling also failed the updated C137 test at :130.

## Test commands and results

`bash "$TMPDIR/c138_run_pytest.sh" <n> <file>` ran each target in its own pytest invocation with `~/easyicu_dev9/venv311/bin/python`, `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`, `-q -p no:cacheprovider --basetemp=$TMPDIR/bt_<n>`. The module graph used `-m ""`. The wrapper records status and assertion locations with raw pytest output discarded.

| Pytest files | Result |
|---|---|
| C123, C124, C128, C137 | PASS |
| Extraction RSS downgrade, extract chunk cap, stream resume and OOM evidence, native export batching, Sepsis-3 execution mode parity | PASS |
| Static architecture policy, research-agent module graph, repository hygiene, architecture measurement, execution kernel identity, package dependency directions | PASS |
| Other extraction importers in `tests/core` | PASS except the pinned-thesis baseline failure and the default deselections below |

The [per-file result ledger](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_138/tmp/c138_test_results.tsv) lists each target and basetemp. Pinned-thesis failure signatures matched the baseline in scratch. Its frozen hourly contract was unset, as covered by `KNOWN_FAILURES.md:17`. Pytest's default slow filter deselected the eICU demos and score callback sweep. The native export real-data cases remained skipped with the real-data environment unset.

`ruff check --no-cache src tests` and `git diff --check` passed. The full segmented suite remains a merge-batch check. S2023 corpus replay was unnecessary because the unit changed only extraction resource sizing.

Source inspection printed checked-in synthetic fixture literals. The pytest logs contain sanitized outcomes and assertion locations.
