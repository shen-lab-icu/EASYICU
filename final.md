STATUS: DONE

## Changes

- `src/easyicu/api/extraction.py:8650` reports each failed module in name order with its stable `reason_code` and first error. The original `failures=[...]` list remains available to the formal receipt harness. Missing result names are sorted. The first error is capped at 240 characters, including the truncation marker (`:8570`).
- `src/easyicu/api/extraction.py:8560` retains typed stream failures and module reason codes when reading producer manifests. Legacy text errors use `module_extraction_failed` when typed evidence is unavailable (`:8584`).
- `_publication_failed.json` records the exact refusal text through its existing `error` field (`src/easyicu/api/extraction.py:9435`).
- `tests/core/test_native_export_publication_diagnostics.py` adds synthetic coverage. Publication, seal, row-grain and primary-binding decisions and the C137/C138 limits are preserved. The kernel source manifest matched the base at 578 members.
- Corpus replay was unnecessary because this unit changes diagnostics for existing native export refusals and leaves manuscript gates untouched.

## Exception-chain audit

- The module refusal chains an available original exception (`src/easyicu/api/extraction.py:8654`). Serialized worker manifests preserve typed diagnostics and text.
- Metadata binding (`src/easyicu/api/extraction.py:9046`), sidecar I/O (`src/easyicu/concept/metadata_sidecar.py:674`) and the public extraction wrapper (`src/easyicu/api/extraction.py:10930`) already chain the caught exception. Pinned publication re-raises it directly (`src/easyicu/api/extraction.py:9583`).
- Checked direct refusals for an existing root (`src/easyicu/api/extraction.py:8630`), projection (`:8682`, `:8689`, `:8695`), duplicate physical columns (`:8748`), missing bindings (`:8831`, `:9166`), stale temporary output (`:8841`), and bounded pandas fallback (`:8878`). Event numeric checks also raise directly (`src/easyicu/api/event_extraction.py:74`, `:76`).

## Failing-first and mutation evidence

The same new file failed on the base at the locations below and passed with the product change. Scratch copies of the product reproduced these failures. `test_` is omitted in the table.

| Synthetic test | Base | Removed or changed in scratch | Mutant failure |
|---|---|---|---|
| `typed_first_errors_and_cause_reach_the_refusal_receipt` | Failed at line 48 | Replaced typed reason codes with the generic fallback | Failed at line 48, expected the module's typed code and first error |
| `typed_first_errors_and_cause_reach_the_refusal_receipt` | Failed at line 48 | Dropped stream failure evidence on manifest readback | Failed at line 49, expected the stream failure classification |
| `typed_first_errors_and_cause_reach_the_refusal_receipt` | Failed at line 48 | Removed `from cause` | Failed at line 53, expected the original exception object |
| `typed_first_errors_and_cause_reach_the_refusal_receipt` | Failed at line 48 | Replaced receipt text with the exception type | Failed at line 57, expected the exact refusal text |
| `missing_results_name_every_missing_module_in_sorted_order` | Failed at line 67 | Removed sorting of missing results | Failed at line 67, expected both missing names in sorted order |
| `long_first_error_is_truncated_at_a_stable_boundary` | Failed at line 82 | Disabled truncation | Failed at line 82, expected the bounded first error with an ellipsis |
| `success_after_refusal_seals_the_same_module_as_a_fresh_publish` | Failed at line 108 | Expanded the refusal condition to include completed results | Failed at the retry publication on line 99 |
| `success_after_refusal_seals_the_same_module_as_a_fresh_publish` | Failed at line 108 | Replaced the stable legacy error code | Failed at line 108, expected `module_extraction_failed` |

## Commands and results

- New file, before and after: `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest -v --tb=line -p no:cacheprovider --basetemp=$TMPDIR/bt_<n> tests/core/test_native_export_publication_diagnostics.py`. The scratch mutation commands add `::<test_name>`.
- RSS downgrade, stream resume and OOM evidence tests passed. The batching harness assertion at `tests/core/test_native_export_batching.py:215` caught the initial formatting change and passed after the original `failures=[...]` list was restored alongside the details.
- All adjacent core files exercising the publisher or its refusal text, and the other `tests/core` importers, were run one file per command. The pinned thesis-support failure names matched the base with the frozen contract unavailable (`KNOWN_FAILURES.md:17`). The remaining ordinary core cases passed or reported their configured skips.
- Kernel identity and package dependency-direction tests passed. The base and candidate kernel source path lists matched exactly.
- `~/easyicu_dev9/venv311/bin/python -m ruff check --no-cache src tests` passed. `git diff --check` passed.
- Exact adjacent commands and file results are in [verified_scope_results.txt](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_161/verified_scope_results.txt). The bucket-layout run completed all ordinary cases successfully before I interrupted the optional slow tail.
- Governance ran offline, one file per command. The Figure 2 binding and offline release archive failures are listed in `KNOWN_FAILURES.md:18` and `KNOWN_FAILURES.md:9`. The runner-image check skipped.
- Real/demo data and external-corpus cases were excluded. The core run deselected `test_processes_bound_before_and_after_a_rewrite_keep_their_own_bindings` and `test_a_child_process_verifies_against_the_parent_binding` in `test_d8c_stay_table_run_binding.py` because their process queues use `/dev/shm` on this host.
