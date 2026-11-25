STATUS: STOP whole-worker pool remains oversized; sealed scorer manifest fails.

Changes: `src/easyicu/runtime/duckdb_spill.py` configures engine threads and memory at connection creation; `src/easyicu/api/extraction.py` sizes Arrow CPU and I/O pools during budgeted worker setup. `tests/core/test_c183_duckdb_thread_startup.py` tests the isolated connection path.

Creation sites: `src/easyicu/datasource.py:345` opens the cached engine and only sets its threads at `src/easyicu/datasource.py:352`; batch cleanup closes it at `src/easyicu/api/extraction.py:3267`. Concept paths also open short-lived engines, e.g. `src/easyicu/concept/__init__.py:3236`; all go through `src/easyicu/runtime/duckdb_spill.py:164`. Arrow scanner sizing is at `src/easyicu/datasource.py:2923`. The guard's pre-worker global DuckDB pool is sized at `/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/_guard666/duckdb_threads_hook.py:20` and `:30`; it remains outside this unit's patch.

Synthetic samples (rounded to tens; less than ten suppressed): base isolated per-batch peaks: [70, 70, 70, 70, 70, 70, 70, 70, 70, 50, 60, 70]; patched isolated peaks: [<10, <10, <10, <10, <10, <10, <10, <10, <10, <10, <10, <10]. Name snapshots by batch were python [10, 40, 30, 40, <10, 60, 10, 50, 30, 50, 40, 10] and jemalloc_bg_thd [<10 throughout] before; both were <10 throughout after. Thread exits during the snapshot can make name counts lower than the peak. Synthetic output files compared byte-identical with `cmp -s`.

The isolated test explicitly reduces the guard's global engine pool before sampling. Without that reset, the patched worker still samples [70, 70, 70, 70, 70, 70, 70, 70, 70, 70, 70, 70] and fails the process bound. A startup/environment fix and a whole-worker passing test remain necessary.

Fail-first: base source with the new test returned FAIL; patched source returned PASS. Mutation proof, each in a scratch source copy:
| Removed guard | Failing assertion | Result |
| --- | --- | --- |
| DuckDB connect-time threads | `all_batches_bounded` | FAIL as intended |
| DuckDB connect-time memory limit | `engine_settings_correct` | FAIL as intended |
| Arrow CPU and I/O pool settings | `arrow_settings_correct` | FAIL as intended |

Test command: `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest <file> -q --tb=no --basetemp="$TMPDIR/bt_<name>" -o cache_dir="$TMPDIR/cache"`; one file per invocation. The module graph file additionally uses `-m ""`. Executed file-by-file results are in `$TMPDIR/c183_results.txt`, rechecks in `$TMPDIR/c183_recheck_results.txt`, and the isolated test in `$TMPDIR/c183_final_recheck.txt`.
`node --test tests/js/c167_extraction_memory_setting.test.js`: PASS. `ruff check src/easyicu/runtime/duckdb_spill.py src/easyicu/api/extraction.py tests/core/test_c183_duckdb_thread_startup.py`: PASS. `git diff --check`: PASS. `ruff check .`: FAIL (diagnostics E401, E402, E702, F401, S606 in unchanged files; no changed-file diagnostics).

`tests/benchmarks/figure2_canonical9/successor_v4/test_scoring.py` remained running when this report was written. `test_first_observed_guarded_process.py` initially failed during the batch run, then passed on separate current and base reruns; cause undetermined. `test_paper_rubric_v4.py::test_committed_v4_manifest_binds_the_current_full_scorer_tree` fails because `benchmarks/figure2_canonical9/successor_v4/paper_rubric_v4.py:83` hashes all source files. Replacing the two changed source hashes with base hashes in memory restored the sealed-manifest match. The manifest and scorer remain untouched.

Not completed: whole-worker thread bound; CPU-per-batch measurements and CPU-bound mutation proof at both requested thread settings; all same-directory importers; full suite; performance comparison; a mergeable sealed-manifest resolution. No manuscript gate was changed. Ask #742 to sample thread counts and thread names across full eICU ventilator plus other_scores workers, including startup and every batch, and measure process-tree CPU divided by wall time at both requested thread settings, after the startup fix.

Per-file results captured so far:
- tests/core/test_c183_duckdb_thread_startup.py: PASS
- tests/core/test_duckdb_spill.py: PASS
- tests/core/test_duckdb_spill_tools.py: PASS
- tests/core/test_duckdb_query_interrupt.py: PASS
- tests/core/test_c137_stop_bound_engine_threads.py: PASS
- tests/core/test_stop_bound_engine_threads_follow_cpu.py: PASS
- tests/core/test_c167_extraction_memory_budget.py: PASS
- tests/core/test_c167_cli_extraction_budget.py: PASS
- tests/core/test_c168_guarded_worker_failure.py: PASS
- tests/core/test_c123_extraction_resource_guard.py: PASS
- tests/core/test_extract_chunk_cap.py: PASS
- tests/core/test_concept_batch_extraction.py: PASS
- tests/core/test_extraction_budget_execution.py: PASS
- tests/core/test_extraction_module_execution_limits.py: PASS
- tests/core/test_extraction_rss_downgrade.py: PASS
- tests/core/test_effective_memory_detection.py: PASS
- tests/webserver/test_c167_web_extraction_memory_budget.py: PASS
- tests/webserver/test_multitable_guarded_process.py: PASS
- tests/webserver/test_first_observed_guarded_process.py: FAIL
- tests/governance/test_static_architecture_policy.py: PASS
- tests/governance/test_research_agent_module_graph.py: PASS
- tests/governance/test_repository_hygiene.py: PASS
- tests/governance/test_arch_measure.py: PASS
- tests/research_agent/core/test_package_dependency_directions.py: PASS
- tests/research_agent/authority/test_execution_kernel_identity.py: PASS
- tests/benchmarks/figure2_canonical9/successor_v4/test_paper_rubric_v4.py: FAIL
- tests/benchmarks/figure2_canonical9/successor_v4/test_bench_sealer.py: FAIL
- tests/benchmarks/figure2_canonical9/successor_v4/test_scoring_inputs.py: FAIL
- tests/governance/test_figure2_versioned_ci.py: FAIL
