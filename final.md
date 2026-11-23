STATUS: DONE

## Implementation

- `src/easyicu/api/extraction.py` is the only changed execution-kernel file. Kernel membership remains 578 paths.
- Fixed-budget runs isolate each module. The parent polls the worker and its descendants every 50 ms and aborts at 87.5% of budget, or 7,168 MiB at 8,192 MiB. It removes the killed attempt's private output and spill directory before retrying.
- The first retry uses the smaller of half the prior size and `floor(size * 0.60 * threshold / peak)`. Later trips halve the size to a one-stay floor. The module and native run manifests and API telemetry record the threshold, `resource_budget_rss_downgrade`, the tripped peak, retry sizes, and planned and executed batch counts.
- Terminal reasons are `resource_budget_rss_floor_exhausted`, `resource_budget_rss_explicit_batch`, and `resource_budget_rss_streaming_unavailable`. The guard honors explicit batch sizes.
- The full-cohort eICU planner uses Table 3.7 RSS stop lower bounds and the existing `measured_profile_insufficient_memory` reason. Sepsis-3 reads completed score and infection products by stay, including when both producer and consumer are batched. Missing outputs raise `SpecialDependencyError` with the upstream module and reason.
- `docs/extraction_resource_strategy.md` records the contract. `tests/core/test_extraction_rss_downgrade.py` is new. The eICU SOFA-2 append-after-child and AUMC respiratory deferred-merge schedules retain their existing flags.

## Regression evidence

- Test invocation, once per file, used `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" systemd-run --user --scope -p MemoryMax=16G taskset -c <assigned-cores> ~/easyicu_dev9/venv311/bin/python -m pytest <file> --basetemp="$TMPDIR/bt_<n>" -q`.
- New file against base `4d6cd8b12` in scratch had 8 failures. It has 8 passes with the change. The synthetic vitals, SOFA-2 and Sepsis-3 comparisons matched exact row counts and SHA-256 multisets of native stay and charttime, retaining duplicates.
- Resource planner and dispatch files passed `test_extract_chunk_cap.py` (166), `test_extraction_budget_execution.py` (137), `test_s732_tb1_fluid_io.py` (69), `test_sepsis3_execution_mode_parity.py` (8), `test_extraction_resource_plan_contract.py` (12), and `test_native_export_time_window.py` (41).
- Native export batching (5), stream resume and OOM evidence (31), kernel identity (9), and package dependency directions (7) passed. Worker-scoped budget retests passed `test_extraction_audit_round5_bnd5.py` (79) and `test_extraction_audit_round5b_r6a.py` (34).
- A synthetic CareVue source published all 19 MIMIC demo modules. `test_mimic_demo_extraction.py` had 2 passes and 40 fixture setup errors covered by the MetaVision read-guard entry in `KNOWN_FAILURES.md`. Local demo cases requiring patient-derived archives used their prerequisite skip.
- The 149 adjacent and required existing files had 5,517 passes. The score callback suite passed 72 with its default slow filter removed. The freeze-contract prerequisites in `test_s732sup4_pinned_thesis_support.py` left 52 known failures. Both environmental red sets reproduced on the base. See `$TMPDIR/c122-regression-results.txt` for every file and `c122-regressions*.sh` for the runner.

## Mutation proofs

Scratch copies only. The corresponding assertions failed in every mutation.

- `test_guard_retries_wide_score_and_dependent_outputs` lost the downgrade event and its reason assertion when RSS enforcement was disabled. Killing only the root broke the descendant cleanup assertion. Sampling the caller tree triggered floor exhaustion during the successful baseline call.
- Both cases of `test_guard_failure_is_typed_and_never_collects_partial` missed the expected typed exception when RSS enforcement was disabled.
- `test_sepsis_reports_missing_selected_score_as_a_typed_dependency` failed its no-recomputation assertion after removing the selected-producer failure check.
- `test_sepsis_reports_missing_published_score_without_recomputing` missed the expected typed exception after allowing replacement of the missing published artifact.
- `test_eicu_over_budget_measurement_splits_even_a_small_cohort` and `test_eicu_full_cohort_rss_stop_supersedes_older_oneshot_profile` each returned one-shot after restoring their corresponding stale planning branch.
- `test_rss_fallback_still_counts_descendants_without_psutil` failed the tree-RSS sum assertion after disabling the POSIX fallback. Evidence is in `$TMPDIR/c122-proof-final-summary.txt` and `c122-proof-81*.log`.

## Offline replay and real-data handoff

- `tools/replay_manuscript_gates.py` replayed the checked-in archive selection against the base and current source. The run sets, blocking reasons and delivery totals matched. There were zero new blocks and zero lost deliveries. Both had zero deliveries.
- The #742 executor still needs the real eICU runs at 8 and 12 GiB to confirm completion within the external envelope, the size and peak of each retried attempt, SOFA-2 to Sepsis-3 handoff, and non-outcome row-count and native-key multiset parity. All in-unit extraction fixtures used invented data.

- The lead's full segmented suite remains the merge-batch verification.
