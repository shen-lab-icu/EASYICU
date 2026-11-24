STATUS: STOP pending existing-test authorization and archived replay input

C123 implementation commit `f43895157fd` on base `19cc25dba`.
Changed `src/easyicu/api/extraction.py` (kernel member), `docs/extraction_resource_strategy.md`, and new `tests/core/test_c123_extraction_resource_guard.py`. Kernel membership measured at 578 paths at both tips.

### Design and evidence

- The budget samples the caller's process tree from `os.getpid()`. It trips at `rss + max(0, rss - previous_rss)` and stops only the worker group. The nominal guard fraction stays 0.875. Stop-dominated modules use 0.84, leaving 558.7 MiB and 838.1 MiB before the 8 GiB and 12 GiB external stop lines. These exceed the observed 453.3 MiB overshoot. The full-cohort burst maximum still needs the lead's trace.
- Vitals already used per-batch spawn. The wide-table path selects candidate files before adding the stay predicate. Its median state can exceed DuckDB's buffer ceiling. A synthetic wide query peaked at 989.1 MiB under the original 12 GiB configuration and 326.2 MiB with the new caps. A synthetic streaming append probe retained about 100 MiB in the assembler. A fork probe showed RSS/PSS growth of 258.7/5.1 MiB. Default spawn avoids inheriting those fork pages. The engine and assembler shares of the production peak remain unmeasured.
- Stop-bound workers use one worker, one Arrow/DuckDB thread, a 2,048 MiB DuckDB ceiling, and at most two wide value columns per query. Streamed eICU vitals and ventilator isolate each batch and assemble after the child phase. Synthetic guards exercised both and preserved their payloads.
- A stop bound above the completed peak, or with no completed peak, forces patient batches using `measured_profile_insufficient_memory` for covered modules. The initial pilot scales the 12,550-stay ceiling by the guarded-budget-to-bound ratio. Explicit batch sizes retain authority. Chemistry qualifies for one-shot at 12 GiB.

| eICU evidence at full-cohort scale | GiB |
|---|---|
| Completed maxima | chemistry 9.17, blood_gas 6.45, hematology 4.61, demographics 1.58, renal_urine_chem 2.29, outcome 1.12 |
| Stop lower bounds | ventilator 11.14, vitals 10.74, chemistry 7.29, vasopressors 7.28 |

- Native-v2 longitudinal publication depends on `outcome.los_icu`. The synthetic standalone hematology run raises `NativeExportTimeBoundsDependencyError` with `dependency_module=outcome` and publishes successfully with the outcome file staged.
- Receipt and downgrade fields include `measured_tree=caller_process_tree`, `process_tree_peak_rss_mb`, `process_tree_rss_mb`, `parent_rss_mb`, `worker_tree_rss_mb`, and `rss_sample_ms`. Trips add `projected_rss_mb` and slow periods add `effective_poll_ms`. Synthetic vitals and ventilator RSS reads reached 262.14 ms and 251.31 ms. The receipt also provides `guard_code` and the applied execution limits. A completed guarded attempt without a trip reports `resource_budget_rss_monitored`.

### Verification

Each file ran with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD systemd-run --user --scope -p MemoryMax=16G taskset -c 112-127 ~/easyicu_dev9/venv311/bin/python -m pytest FILE --basetemp=$TMPDIR/bt_N`. Across 152 files, 145 exited zero and 7 exited nonzero. Commands and per-file counts are in `$TMPDIR/c123/pytest-results.tsv` and the adjacent logs.
- C123 cases went from 8 failures on base to 8 passes. C122 RSS downgrade 8 passed. Budget execution 137 passed. Sepsis execution-mode parity 8 passed. Fluid I/O 69 passed.
- Web resource-plan contract 12 passed. Native time-window tests 41 passed. Execution kernel identity 9 passed. Package dependency directions 7 passed.
- Native batching 5 passed. Stream resume and OOM evidence 31 passed. Synthetic all-module native-v2 31 passed and 6 real-database cases skipped.
- Bucket storage 73 passed with 5 slow cases deselected by pytest's defaults. Native deterministic order 6 passed, including byte parity across batch sizes. The score callback total suite ran with `-m ""` and had 72 passes and 9 skips.
- Chunk cap 164 passed and 2 failed. Its eICU blood-gas peak and full-request plan assertions pin superseded evidence.
- Adjacent audit fixtures with a 512 MiB budget can now refuse. Synthetic HiRID reproduced success on base and a typed floor refusal in C123 at 507.6 MiB whole-tree RSS against 448.0 MiB. Caller/worker samples were 272.1/235.6 MiB. `test_extraction_audit_round5_bnd5.py` had 76 passes and 3 failures. `test_extraction_audit_round5b_r6a.py` had 21 passes and 13 failures. Existing test edits need authorization.
- The official MIMIC demo check and the synthetic MIMIC converter test hit `READ_GUARD D14_METAVISION_TABLES` on `INPUTEVENTS_MV.csv`. The MIMIC demo 19-module regression remains unverified. The local eICU demo fixture was absent.
- Formal dictionary overlay setup had 12 errors. The pinned thesis-support contract had 52 failures. Both match environment entries in `KNOWN_FAILURES.md`.

### Scratch mutation proofs

| C123 case | Removed product guard and failing assertion |
|---|---|
| Caller contribution | Sampling the worker PID left the stop-call list empty. |
| Growth projection | Comparing sampled RSS alone left the stop-call list empty. |
| Slow read | Suppressing slow-period recording removed `effective_poll_ms`. |
| Stop with completed evidence | Ignoring dominant bounds returned a one-shot requirement. |
| Stop with no completed evidence | Ignoring dominant bounds lost the measured-insufficient reason. |
| Registered profiles | Ignoring dominant bounds admitted one-shot. Reverting chemistry evidence lost its fast path. Removing pilot scaling failed the batch-size ordering. |
| Batch-independent limits | Removing the worker clamp, wide-column cap, reserve, isolation, or deferred assembly failed its corresponding limit or policy assertion. |
| Standalone hematology | Wrapping the typed dependency again yielded the generic publication reason. |

### Merge checks pending

- `tools/replay_manuscript_gates.py` returned `replay_empty_or_invalid_corpus`. The local baseline contains path hashes and the corresponding archive and proof roots were unavailable. Newly blocked manuscripts and delivery changes against base remain unverified. The affected gates govern budget admission and runtime RSS stopping.
- The 12 GiB and 8 GiB replays must complete ventilator and vitals through publication below their external whole-tree stops of 11,160 MiB and 7,440 MiB. Check the guard code, caller and worker samples, fixed boundaries, and output parity. Chemistry should stay one-shot at 12 GiB and start batched at 8 GiB. Full segmented verification remains a merge check.
