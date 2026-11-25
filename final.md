STATUS: DONE

Base `362e4a857`. Branch `s732/c186`.

## Changes

- `runtime/parallel_config.py` owns usable cores. It reads affinity first, falls back to the host count, and applies the tightest readable cgroup v2 or v1 CPU quota from the process hierarchy.
- `datasource.py` uses the owner for Arrow scan defaults, `load_concepts.py` for automatic concept workers, `runtime/performance.py` for the batch worker default, and `tools/reextract_native_export_v2.py` for launcher sizing defaults.
- `api/extraction.py` uses the owner for the server worker plan and its existing stop-bound engine cap. Direct Arrow pool-capacity reads in extraction and datasource compare configured capacity before setting it. Spawn affinity reads select CPU IDs. Formal benchmark affinity reads validate the requested masks. Existing descriptive logging remains in its owner.
- Automatic native server streams overlap eligible isolated batches within the modeled per-batch RSS allocation and existing caller-tree stop line. Contiguous partitions commit in order, and canonical publication fixes Parquet row order. Tests pin workstation, standard, and limited plans and the C184 app partitions.
- The module RSS receipt carries `expected_concurrency`, `planned_batches`, `workers`, `usable_cores`, `limiting_factor`, and `observed_concurrency`. The API result also records whole-run observed concurrency. CPU accounting uses caller and reaped descendant CPU seconds over wall seconds, rounded to 0.1. The module value is null where that accounting is unavailable.
- The guarded worker accepts the C183b budget adapter with only `budget_mb`. Full budget objects still supply the stop-bound planning allowance.

## Guarded synthetic comparison

| Tip | Batches | Workers | Expected concurrency | Observed concurrency | Wall (s) | Peak (MiB) | Parquet parity |
|---|---:|---:|---:|---:|---:|---:|---|
| Base | 4 | 1 | 1 | 1.3 | 22.0 | 922.1 | Reference |
| Branch | 17 | 8 | 8 | 3.2 | 14.2 | 2606.2 | Same rows and SHA-256 |

The test ran under an eight-CPU taskset with the synthetic producer and canonical Parquet writer. Base worker and expected counts follow the serial join. Base observed CPU comes from the same external process-tree measurement used to cross-check the new result. Evidence is in `$TMPDIR/c186-synthetic-comparison.txt`.

## Failing-first and mutation evidence

`test_c186_usable_cores.py` and `test_c186_server_stream_batches.py` were red on base and both pass on the branch. Logs are `cpu-before.log`, `plan-base.log`, `cpu-final.log`, and `plan-final-v2.log` under `$TMPDIR`. Mutations ran in scratch and were reverted there.

| Removed guard | Named test and failing assertion |
|---|---|
| Affinity read | `test_affinity_precedes_host_count`, `test_unreadable_quota_uses_affinity`, and unlimited `test_v2_quota` rejected the host count. |
| Cgroup cap | `test_missing_affinity_uses_host_count_then_quota`, finite `test_v2_quota`, `test_tightest_v2_ancestor`, and `test_v1_cpu_quota` rejected uncapped counts. |
| CPU sizing owner | `test_host_cpu_count_has_one_sizing_owner` reported the injected launcher bypass. |
| Two-wave floor | `test_ample_memory_plans_two_waves` reported fewer than two waves. |
| Pool RSS budget | `test_memory_limited_plan_preserves_the_safe_batch_boundary` rejected the altered batch size. |
| Server tier check | `test_non_server_tiers_preserve_the_base_plan` rejected changed plans for each tier. |
| Module receipt fields | `test_guarded_server_receipt_and_published_bytes` reported missing concurrency fields. |

## Verification

- Pytest commands used `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider --basetemp="$TMPDIR/bt_<n>" <one-file>`. The module graph, v4, score callback, and synthetic laptop checks also used `-m ""`. Per-file outcomes and log names are in `$TMPDIR/c186-adjacent/verified-status.tsv`.
- C183, C183b, C184, both stop-bound engine checks, architecture, hygiene, module graph, package dependency directions, and kernel identity passed. The C137 and C183b reruns are `$TMPDIR/c137-corrected.log` and `$TMPDIR/c183b-corrected.log`.
- The derivation context and bounds-audit files passed targeted reruns. The remaining reds match `KNOWN_FAILURES.md` entries for the MIMIC demo and module-lab fixtures, the synthetic Windows laptop fixture, and the pinned thesis-support contract. Real-data-only demo cases stayed excluded.
- `lint-imports --no-cache`, `ruff check --no-cache` on changed Python files, and `git diff --check` passed.
- Offline `tools/replay_manuscript_gates.py --corpus ~/easyicu_dev9/demo_drive/corpus_s1972.json --scratch "$TMPDIR/replay_c186" --output "$TMPDIR/replay_c186/<tip>.json"` on base and branch produced identical reports. Newly blocked manuscripts are none, and passed plus watermarked draft deliveries match. The change touches CPU detection and extraction scheduling and receipts.
- Figure 2 v4 membership matched the sealed roster. With `$L` unset, the v4 scorer owner computed the digest and only that line was rebound from `2f6426ef7a8c8` to `8c4b39e0729d`. All four successor files and versioned CI passed. Proof and results are under `$TMPDIR/v4-c186-proof.json` and `$TMPDIR/c186-v4-tests/status.tsv`.
- The full segmented suite remains a merge-batch check. Real ICU extraction was reserved for #742.

## #742 acceptance recipe

Rerun the p3gbsrv1 eICU `sofa2_score` command on base `362e4a857` and on this branch. Use the same r14 source binding, the same 16-core taskset and 64 GiB budget, server mode, and fresh output directories. Use the automatic batch plan with the worker ceiling allowed to reach the assigned cores. Record process-tree CPU, wall time, peak RSS, and the receipt for both runs.

Accept when average process-tree CPU reaches at least 10 cores and wall time is clearly below 2,109 s. Verify that rows and the published Parquet hash match r14 and peak RSS is below the stop line. Check that the receipt records `usable_cores == 16` and the expected and observed concurrency.
