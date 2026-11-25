STATUS: DONE

## Integration

- Part 1 merge `a2cb9b657` joins `s732/c167bd2` at `f79cfc06c`. C184 supplies per-partition stay IDs, LOS bounds, `staged=` publication, retries, `planned_partition_count`, `executed_partition_count` and `bounded_stays` in `src/easyicu/webserver/dataio.py:2983`.
- C167B supplies shared-input LRU priority in `src/easyicu/concept/__init__.py` and cache observation in `src/easyicu/api/concepts.py` and `src/easyicu/runtime/memory_manager.py`. The web merge carries unmapped schemas and sums per-table hits/misses from successful partitions at `src/easyicu/webserver/dataio.py:3104`. Its planned and executed batch counts use C184's partition plan and commits at `src/easyicu/webserver/dataio.py:3118`. Elapsed wall seconds and the counters are in the module job receipt at `src/easyicu/webserver/dataio.py:3472`.
- Archived the incoming report at `$L/pe_finals/c167bd2.final.md` and verified it against the branch file.
- Part 2 `23f766359` uses `EASYICU_EXTRACTION_KEEP_CACHE=1` at `src/easyicu/api/extraction.py:6280`. `src/easyicu/api/concepts.py:488` applies the worker's flag. The public context keeps its loader and default at `src/easyicu/api/concepts.py:469`. `src/easyicu/api/extraction.py:6340` selects the worker behavior and `src/easyicu/api/extraction.py:10396` records it.
- The app scopes opt-in retention to guarded worker attempts at `src/easyicu/webserver/dataio.py:2992` via `src/easyicu/webserver/dataio.py:3098` and `src/easyicu/webserver/dataio.py:3452`. The embedded path enters its existing loader context and applies the flag at `src/easyicu/webserver/dataio.py:3354` and the job records it at `src/easyicu/webserver/dataio.py:3677`. Part 2 totals 40 changed product lines.

The table key includes the source table and exact sorted stay filter (`src/easyicu/concept/__init__.py:3451`). Raw concept keys include the patient-scope hash, aggregator and optional cache scope (`src/easyicu/concept/__init__.py:1443`). Disjoint partitions have different keys. The app launches an isolated process for each guarded partition (`src/easyicu/api/extraction.py:1670`), and native streaming clears its loaders between commits (`src/easyicu/api/extraction.py:4702`). A retained cross-call hit is plausible on the same resolver with an identical scope and an admitted entry. In-call forwarded-input hits use the separate LRU (`src/easyicu/concept/__init__.py:9804`), which clears at call exit (`src/easyicu/concept/__init__.py:2941`). The per-table receipt can include those in-call hits.

## Byte identity

The synthetic eICU fixture met the batch floor with `extract_database(resource_budget_mb=…)` and `make_export_runner`. Both module pairs use `respiratorycharting`. Figures below are row totals rounded to ten. The file hashes were checked against the manifest inventories.

| Path | Published file | Rows | SHA-256 | Base → merge | Merge → default off |
|---|---|---:|---|---|---|
| API | ventilator.parquet | 30 | `54e3a3d85b5a5df380a46c6a7d7d1aff187ff4ab1c019879b49a7081f6a1a874` | equal | equal |
| API | respiratory.parquet | 210 | `1ae60a940f9110641d090f31b7aa16cd1b0b6c1f57b3902b2884ea196c15039b` | equal | equal |
| API | demographics.parquet | 30 | `533e8a77cb8d75c39352c0fe7f40b5505ddde03a6ba25e242724f1a40a46609a` | equal | equal |
| API | outcome.parquet | 30 | `0e84ef3795e689a8217b98cf8dea85faacb339062ecdb1cb749e49b245bbe7a9` | equal | equal |
| App | ventilator.csv | 30 | `322e30debf44de5bee0b90985cced53cfe0c6447d164733448eccb5379b79888` | equal | equal |
| App | other_scores.csv | 30 | `22b7904ae12717bdd51bef9e95b418f96c5a720ac756de113687262b9155c5af` | equal | equal |

Both column-metadata sidecars match. The app README also matches with its timestamp fixed. Final API and app receipts show `keep_cache: false`. The guarded app opt-in publishes the same bytes and reports `true`. The root manifests contain per-run timing and RSS measurements. See `$TMPDIR/parity_final.txt`.

## S2015 mutation proof

| Test | Scratch mutation | Result and failing assertion |
|---|---|---|
| API `test_module_worker_retains_source_cache_only_on_opt_in[default]` | Restore default retention | FAIL on cache lifetime, `test_c191_extraction_cache_retention.py:53` |
| API `test_module_worker_retains_source_cache_only_on_opt_in[opt_in]` | Break switch recognition | FAIL on cache lifetime, `test_c191_extraction_cache_retention.py:53` |
| App `test_app_keep_cache_opt_in_is_scoped_to_guarded_workers[default]` | Restore default retention | FAIL on worker cache scope, `test_c191_partition_cache_receipt.py:93` |
| App `test_app_keep_cache_opt_in_is_scoped_to_guarded_workers[opt_in]` | Break switch recognition | FAIL on worker cache scope, `test_c191_partition_cache_receipt.py:93` |
| App `test_execution_receipt_counts_committed_partitions` | Report the inner load's count | FAIL on executed partition count, `test_c191_partition_cache_receipt.py:83` |
| App `test_embedded_app_loader_context_disables_retention_by_default` | Force retention in the embedded context | FAIL on the forwarded default flag, `test_c191_partition_cache_receipt.py:109` |
| C167B `test_guarded_batches_reuse_shared_inputs_and_unmapped_schema` | Remove cross-partition schema handoff | FAIL on unmapped note assertion, `test_c167_export_cache_reuse.py:150` |
| C167B `test_shared_inputs_preserve_release_base_rows_and_bytes` | Remove the source-table lookup | FAIL on positive cache hits, `test_c167_export_cache_reuse.py:160` |
| C167B `test_module_execution_aggregates_live_outside_export_manifest` | Drop partition table metrics | FAIL on nonempty table diagnostics, `test_c167_export_cache_reuse.py:172` |

The committed C191 tests failed first on the base for the missing partition receipt and on the merge for cache persistence, switch scope and the missing cache receipt. The embedded context check failed first before the loader-context correction. They pass on the final tree. The imported tests' failing-first evidence is in the archived C167B report.

## Verification

- Pytest used `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD` and `~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=line --show-capture=no -rN -p no:cacheprovider FILE --basetemp=$TMPDIR/bt_<n>` per file. The module graph and callback contract used `-m ""`.
- Before Part 2, C184, C167 app and core, C183/C183b and every `tests/webserver` dataio importer passed.
- The keep-cache files, direct web and core owner tests, and final app-context rechecks passed apart from the frozen-contract baseline in `KNOWN_FAILURES.md:17`. Local demo cases were skipped to keep execution synthetic. `tests/support/data_provenance.py` collected no tests.
- The initial conversion, guarded app setup and resource-plan errors cleared on focused reruns. The prepared-continuation thread deadline reproduced on base and final under concurrent testing and passed on a lower-load retry. Per-file commands, outcomes, skips, and retries are in `$TMPDIR/c191_test_receipts.txt`.
- Governance, v4 successor tests and the kernel identity test passed. `lint-imports --no-cache` and `ruff check --no-cache src tests` passed.
- Sealed check `bash $L/sealed_paths_check.sh 2a562556a HEAD` passed. `v4rows.py` produced identical path lists at base, merge and final. The rubric diff updates the digest from `2f6426ef7a8c8eb05222a92a8846666a810a14e7702d07dff4b778e5c3a2db5b` to `a3a421891864809cab6caaac941f9b66faf4849d618bad4055a04e9b0e51ccc1`. S2023 is inapplicable because the changes concern extraction retention and diagnostics. The lead owns the full segmented suite under S2025.

## #742 lead gate

On the approved sealed full-eICU host, set `C191_FULL_EICU_SOURCE`, `C191_FULL_EICU_OUTPUT` to a fresh output directory, and `C191_R14_MANIFEST` to the frozen r14 app export manifest. Match the accepted c167bd2 resource environment and leave the cache switch unset. Set `C191_GATE_SCRIPT` to the private proof script linked below. From this branch run `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python "$C191_GATE_SCRIPT"`. The recipe invokes the app runner for CSV ventilator and other_scores, checks r14 rows and SHA-256, requires wall time ≤6,858 seconds and requires `keep_cache: false`. This unit used synthetic data for execution.

[Full-eICU gate script](</home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_191/tmp/c191_full_eicu_gate.py>)
