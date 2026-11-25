STATUS: DONE

The app entered the same planner as the API, then used its answer as an inner `load_concepts` hint. The API executed and committed isolated stay partitions. The app also ran cohort-wide LOS resolution before starting the guarded score worker.

| Configuration | Base app default in a 12 GiB scope | Base API fixed at 12,288 MiB |
|---|---|---|
| Budget received / planner headroom in the config probe | 9,216 / 9,216 MiB. Old automatic planning also clamps to detected available memory. | 12,288 / 12,288 MiB |
| Plan and modeled peak | `patient_batches`, `measured_profile_fastest_safe_batch`, 7,372.3 MiB | Same mode and reason, 9,830.0 MiB |
| Initial batch cap and rounded partition count | 6,198 / about 30 | 9,059 / about 20 |
| Stop-bound policy and memory tier | Active through profile, no explicit flag. Limited, 12.9 GiB modeled. | Active through profile, no explicit flag. Standard, 17.1 GiB modeled. |
| Worker × engine threads | 1 × 2 in score worker. LOS prep runs under the parent tier. | 1 × 4 in score batches. Run-level defaults are 8 × 8. |
| Engine/cache settings | 2,048 MiB DuckDB, 512 MiB resolver cache, wide-column batch cap 2. Parent opens `keep_cache` before budgeted execution. | Same stop-bound caps. `keep_cache` opens after budget setup. |
| Pre-batch reads | Source proof and conversion receipts, then projected stay keys, then cohort-wide LOS. | Source seal and projected stay keys. LOS publication authority comes from the outcome file when present. |
| Dispatch and publication | One guarded score worker uses legacy in-process batches and returns a whole module. Launch plan is an SSE event. Budget and RSS receipts reach the manifest only at completion. | The module worker spawns an isolated worker per measured partition. Each part is committed before assembly. |

Config inputs were synthetic. Both paths selected the stop-bound batch profile at `src/easyicu/api/extraction.py:374` and retained the historical batch observation at `src/easyicu/api/extraction.py:710`. The raw export route performs no conversion, separate bucket build, prefetch or demo export-cache lookup. Demo preparation can reuse a completed export at `src/easyicu/webserver/demo_source_prepare.py:202`. The app follows request module order. The API uses its preferred ordering for an implicit all-module request at `src/easyicu/api/extraction.py:115`. The one-module comparison has the same order.

The parent reads effective memory directly at `src/easyicu/runtime/parallel_config.py:84`. Budgeted workers model the available envelope using the fraction in `src/easyicu/api/extraction.py:254`. Worker setup installs `EASYICU_PARALLEL_MAX_WORKERS`, `EASYICU_ARROW_THREADS`, `EASYICU_DUCKDB_THREADS`, `EASYICU_DUCKDB_MEMORY_LIMIT`, `EASYICU_CACHE_BUDGET_MB` and the stop-bound wide-column cap at `src/easyicu/api/extraction.py:2840`.

**Divergence.** The extraction screen used by desktop and web posts to `/api/jobs/extract` at `src/easyicu/webserver/static/js/screens-extraction.js:538`. The route enters the job owner at `src/easyicu/webserver/routes/jobs.py:189`. Base `dataio.py:3091` passed detected headroom to the planner, `dataio.py:3172` initialized the parent loader, and `dataio.py:3232` loaded LOS for the whole cohort before `dataio.py:3286` dispatched the guarded worker. The worker forces legacy in-process batching at `src/easyicu/api/extraction.py:2838`. The API dispatches physical batches at `src/easyicu/api/extraction.py:4817` and isolates this profiled target at `src/easyicu/api/extraction.py:4382`.

The short-lived workers in the lead addendum are consistent with parent LOS batching through `src/easyicu/api/concepts.py:1766` and `src/easyicu/runtime/memory_manager.py:1157`. The aggregate archive gives no worker labels. Base `src/easyicu/api/extraction.py:1680` retries the entire operation after an RSS trip, so that path would repeat previously processed batches. The archive has no receipt proving why the second score worker started. Synthetic demo runs reached publication on both versions, and a separate patched smoke run committed and assembled guarded partitions. The timings are in the private scratch logs.

**Fix.** `dataio.py:3177` sends the resolved app budget to the planner and RSS guard as a fixed contract. At the same budget the app and explicit API produce equal plans and limits. The app still detects its default from effective total memory. `dataio.py:2977` resolves LOS and extracts only the worker's stay slice. `dataio.py:3065` applies the shared partition order and guard, emits batch progress, and advances past accepted work after a downgrade. Assembly reads bounded Arrow batches and retains the app's CSV, Parquet and Excel outputs. `extraction.py:8387` accepts the aggregate LOS count for publication. The legacy path is preserved for injected loaders or writers. Existing publication checks still own root manifest acceptance.

**Failing-first and S2015.** The new test file failed every test on the base archive and passed on the patched tree. Each mutation used a scratch copy.

| Test | Removed guard and failing assertion | Result |
|---|---|---|
| `test_app_resolved_plan_matches_explicit_api_budget` | Fixed budget conversion. Startup plans differed. | Failed |
| `test_web_concepts_only_load_a_guarded_partition` | Parent and worker stay slicing. The concept call exceeded the partition. | Failed |
| `test_web_downgrade_keeps_committed_partitions` | Receipt-based retry sizing. The uncommitted remainder was skipped. | Failed |
| `test_web_los_is_bounded_and_parent_does_not_open_loader` | Guarded-path LOS preflight bypass. LOS ran over the cohort in the parent. | Failed |
| `test_web_los_is_bounded_and_parent_does_not_open_loader` | Parent-cache bypass. The resolver opened in the parent. | Failed |

**Verification.** Ran the requested and adjacent files individually with `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=no -p no:cacheprovider --basetemp="$TMPDIR/bt_<n>" <file>`. Used `-m ""` for the module graph and v4 tests. Ran the C167 settings test with `node --test` and repository lint with `ruff check src tests`.

C167 web, CLI, core and JS settings, C169 and C169b, planning, limits, RSS, web export, dependency directions, kernel identity, static architecture, module graph, repository hygiene, architecture measurements, all v4 successor files, versioned CI and Ruff passed. Adjacent direct importers passed with the default pytest marker selection. The synthetic score callback file passed with `-m ""`. The local demo files were skipped with their raw path disabled. The pinned thesis-support file was excluded to avoid opening the external data contract. [Per-file results](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_184/tmp/c184_test_results.tsv)

[Config diff](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_184/tmp/c184_config_diff.txt) · [Base demo timings](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_184/tmp/c184_demo_base_retry.log) · [Patched demo timings](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_184/tmp/c184_demo_fixed.log) · [Partition smoke](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_184/tmp/c184_demo_partitions.log) · [Baseline test summary](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_184/tmp/c184_base2.log) · [Mutation exit codes](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_184/tmp/c184_mutation.status)

Two preliminary pytest sessions stalled inside the initial mock submission gate. The corrected harness completed in fresh sessions. The initial launch PIDs were never recorded, so the stalled sessions were left for session cleanup.

Checked v4 scorer membership against the sealed list, then rebound only `scorer_tree_sha256` at `benchmarks/figure2_canonical9/figure2_paper_rubric_v4.json:1647`. The manuscript gates did not change, so the archived manuscript replay did not apply. The full segmented merge suite is outside this unit's file-scoped tests.

**#742 rerun.** Rerun case3 with the same eICU source, CPU scope, memory limit and app defaults. Capture the startup budget and plan, first committed partition time, executed partitions, resets and retries, process-tree and cgroup RSS, wall time, and terminal export status. Compare with an API run at the app's resolved budget. Set the app advanced budget to 12,288 MiB in a matched comparison with case2. No real cohort was read by this unit.
