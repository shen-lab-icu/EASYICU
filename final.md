STATUS: STOP C122 and C123 guard mock edits need authorization

Implementation commits `881989740df` and `81e33e9d163` change `src/easyicu/api/extraction.py`, `docs/extraction_resource_strategy.md`, the three authorized existing test files below, and add `tests/core/test_c124_extraction_memory_snapshot.py`.
Linux walks each task's procfs children and reads one `statm` per process. psutil handles unsupported procfs and other platforms. Each guard poll uses one snapshot for the caller tree, caller and worker subtree, and reads the caller's cgroup v2 memory in that poll. Projected tree RSS drives stopping. Kernel membership matches base at 578.

**Read time.** Over 200 reads with about 4,080 host processes and a caller with two child branches and one leaf per branch, tree read p50/max were 2.882/3.160 ms. Including cgroup reads, p50/max were 3.380/3.708 ms.

**#742 fields.** `measured_tree`, `process_tree_rss_mb`, `process_tree_peak_rss_mb`, `parent_rss_mb`, `worker_tree_rss_mb`, `cgroup_memory_current_mb`, `cgroup_memory_peak_mb`, `cgroup_memory_unavailable_reason` when current is null, `rss_sample_ms`, `effective_poll_ms` for slow polls, and `projected_rss_mb` on trips. The `rss_guard` receipt also includes `threshold_mb`, `guard_code`, `resource_execution_limits`, `downgrades`, `final_batch_size`, `executed_batch_count`, and `planned_batch_count`.

### Failing first and scratch mutations

The original chunk-cap tests failed their evidence assertions at the C124 base. The original audit cases below failed with `resource_budget_rss_floor_exhausted` at a fixed 512 MiB. All revised cases pass. The audits retain their publication assertions, use `get_rss_mb() + 512` at runtime to preserve the 512 MiB worker allowance, and require `parent_rss_mb > 0`.
Restoring C122 evidence fails both chunk-cap checks. Switching the snapshot root from caller to worker makes the caller RSS assertion fail in each audit case.
The case labels below refer to `test_extract_chunk_cap.py`, `test_extraction_audit_round5_bnd5.py` and `test_extraction_audit_round5b_r6a.py` under `tests/core`.

| File and test case | Before → after | Revised run and scratch failure |
|---|---|---|
| Chunk cap, full-cohort blood gas | 1,104.6 MiB → 6.45 GiB completed peak and its headroom, retaining one-shot | Pass, mutation fails `measured_peak_rss_mb` |
| Chunk cap, full eICU request | 25,000-stay fastest measured batch → 7,570-stay stop-bound pilot and advisory | Pass, mutation fails `reason_code` |
| BND5, HiRID | Fixed 512 budget and QC publication → caller baseline + 512 and same QC publication | Pass, mutation fails `parent_rss_mb > 0` |
| BND5, AUMC | Fixed 512 budget and QC publication → caller baseline + 512 and same QC publication | Pass, mutation fails `parent_rss_mb > 0` |
| BND5, SIC | Fixed 512 budget and QC publication → caller baseline + 512 and same QC publication | Pass, mutation fails `parent_rss_mb > 0` |
| R6a, AUMC PEEP flat | Fixed budget and converted hourly PEEP → caller baseline + 512 and same PEEP | Pass, mutation fails `parent_rss_mb > 0` |
| R6a, AUMC PEEP bucket | Fixed budget and converted hourly PEEP → caller baseline + 512 and same PEEP | Pass, mutation fails `parent_rss_mb > 0` |
| R6a, AUMC PIP flat | Fixed budget and converted hourly PIP → caller baseline + 512 and same PIP | Pass, mutation fails `parent_rss_mb > 0` |
| R6a, AUMC PIP bucket | Fixed budget and converted hourly PIP → caller baseline + 512 and same PIP | Pass, mutation fails `parent_rss_mb > 0` |
| R6a, AUMC dense pressure | Fixed budget and ICU-clock median → caller baseline + 512 and same median | Pass, mutation fails `parent_rss_mb > 0` |
| R6a, eICU mechanical mode flat | Fixed budget and mode mapping → caller baseline + 512 and same mapping | Pass, mutation fails `parent_rss_mb > 0` |
| R6a, eICU support mode flat | Fixed budget and mode mapping → caller baseline + 512 and same mapping | Pass, mutation fails `parent_rss_mb > 0` |
| R6a, eICU mechanical mode bucket | Fixed budget and mode mapping → caller baseline + 512 and same mapping | Pass, mutation fails `parent_rss_mb > 0` |
| R6a, eICU support mode bucket | Fixed budget and mode mapping → caller baseline + 512 and same mapping | Pass, mutation fails `parent_rss_mb > 0` |
| R6a, HiRID rates flat | Fixed budget and duplicate-dose conservation → caller baseline + 512 and same conservation | Pass, mutation fails `parent_rss_mb > 0` |
| R6a, HiRID rates bucket | Fixed budget and duplicate-dose conservation → caller baseline + 512 and same conservation | Pass, mutation fails `parent_rss_mb > 0` |
| R6a, AUMC measured PEEP fallback flat | Fixed budget and measured channel fallback → caller baseline + 512 and same fallback | Pass, mutation fails `parent_rss_mb > 0` |
| R6a, AUMC measured PEEP fallback bucket | Fixed budget and measured channel fallback → caller baseline + 512 and same fallback | Pass, mutation fails `parent_rss_mb > 0` |

The new fake-procfs cases failed at base and pass on the implementation. An extra worker read fails `snapshots == [caller, caller]`. Removing cgroup observation fails the current-MiB assertion and, separately, the unavailable-reason assertion. The mutations ran in private scratch copies.

### Verification

Command per file: `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD systemd-run --user --scope -p MemoryMax=16G taskset -c 112-127 ~/easyicu_dev9/venv311/bin/python "$TMPDIR/c124/run_tests.py" RESULT.json FILE --basetemp=$TMPDIR/bt_TAG -p no:cacheprovider -q --tb=no -rN`. The wrapper calls pytest and saves aggregate results. The callback-total file used `-m ""`.

The full C123 file manifest was replayed, including the extraction-adjacent files. The updated chunk-cap, BND5, R6a and snapshot files exited zero. Per-file exit results and notes are in [pytest-results.tsv](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_124/tmp/c124/pytest-results.tsv).

| Nonzero file | Reason |
|---|---|
| `test_c123_extraction_resource_guard.py` | The old scalar mock bypasses synthetic caller trips, projections and slow timing at the new snapshot path. |
| `test_extraction_rss_downgrade.py` | Synthetic triggers use the old scalar mock. The `ps` fallback fixture also needs to make procfs unavailable. |
| `test_mimic_demo_extraction.py`, `test_module_labs_stay_in_the_icu_window.py` | Known D14 read guard denial on synthetic MetaVision fixture setup. |
| `test_r13_formal_dict_overlay.py` | Known r13 formal harness setup, missing `CLAIMED_SHA`. |
| `test_s732sup4_pinned_thesis_support.py` | Known missing pinned hourly contract, `frozen_hourly_contract_path_unconfigured`. |

The two legacy guard files pass in scratch with their assertions retained and the mocks redirected to the snapshot reader. The unit authorizes existing-test edits in chunk-cap, BND5 and R6a.
The real MIMIC and eICU demo paths were excluded under the no-real-data constraint and took their fixture skips. The wider segmented suite remains the merge check. Manuscript replay is inapplicable to this extraction-resource change.
