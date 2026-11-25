STATUS: DONE
Commits: base 0b4e9038b; implementation adc578b07c283bd0ac39e50920b0517d90502d39; report HEAD.
Changes: `src/easyicu/concept/__init__.py:1005` keys the active grid; `:1024` and `:1034` sort dictionaries; `:1920` disables skipped caches; `:3029` forwards the cache. Caller resets it per batch.
fmtloc: `TOTAL_PY_FORMATTED added=11 deleted=3; OTHER_RAW added=0 deleted=0; PRODUCT_LOC_ADDED=11`. Copy hashes: private `copy_sha256.txt`.
| Mutation | Failing test (`test_sep3_sofa_batch_cache.py::`) | Exit; full summary |
| --- | --- | --- |
| resolver | test_cache_is_scoped_to_resolver_source_and_dictionary | 1; <10 failed, ~10 passed in 1.71s |
| source | test_cache_is_scoped_to_resolver_source_and_dictionary | 1; <10 failed, ~10 passed in 1.80s |
| dictionary | test_cache_is_scoped_to_resolver_source_and_dictionary | 1; <10 failed, ~10 passed in 1.67s |
| interval | test_request_key_fields_and_canonical_order | 1; <10 failed, ~10 passed in 1.87s |
| aggregator | test_request_key_fields_and_canonical_order | 1; <10 failed, ~10 passed in 1.66s |
| align_to_admission | test_request_key_fields_and_canonical_order | 1; <10 failed, ~10 passed in 1.68s |
| keep_components | test_request_key_fields_and_canonical_order | 1; <10 failed, ~10 passed in 1.72s |
| worst_val_fun | test_request_key_fields_and_canonical_order | 1; <10 failed, ~10 passed in 1.68s |
| patient_type | test_request_key_fields_and_canonical_order | 1; <10 failed, ~10 passed in 1.58s |
| patient_dict | test_request_key_fields_and_canonical_order | 1; <10 failed, ~10 passed in 1.57s |
| patient_none_bypass | test_request_key_fields_and_canonical_order | 1; <10 failed, ~10 passed in 1.63s |
| sort_options | test_request_key_fields_and_canonical_order | 1; <10 failed, ~10 passed in 1.60s |
| sort_patient_ids | test_request_key_fields_and_canonical_order | 1; <10 failed, ~10 passed in 1.70s |
| minute_grid | test_active_minute_grid_distinguishes_cache_key | 1; <10 failed, ~10 passed in 1.70s |
| guard_sofa | test_cache_guard_rejects_non_sofa_name | 1; <10 failed, ~10 passed in 1.56s |
| guard_sofa_score | test_cache_guard_rejects_other_callback | 1; <10 failed, ~10 passed in 1.59s |
| copy_return | test_cached_tables_do_not_alias | 1; <10 failed, ~10 passed in 1.49s |
| copy_store | test_cached_tables_do_not_alias | 1; <10 failed, ~10 passed in 1.86s |
| forward | test_minute_recursion_forwards_cache | 1; <10 failed, ~10 passed in 1.53s |
| skip_allocation | test_skip_cache_does_not_auto_allocate | 1; <10 failed, ~10 passed in 1.68s |
| skip_supplied | test_skip_cache_disables_supplied_and_automatic_cache | 1; <10 failed, ~10 passed in 1.68s |
Equality vs P6: sofa: schema/per-column sha256 EQUAL; bytes EQUAL; rows ~14480; sep3: schema/per-column sha256 EQUAL; bytes EQUAL; rows ~60.
| Verification file | Exit; full summary |
| --- | --- |
| `tests/core/test_grouped_web_sofa_gw1.py` | 0; ~20 passed, <10 warning in 87.93s (0:01:27) |
| `tests/core/test_native_grouped_export_sofa.py` | 0; <10 passed in 2.48s |
| `tests/core/test_sep3_batch_invariance.py` | 0; <10 passed, <10 warnings in 1.38s |
| `tests/core/test_sep3_declared_definitions.py` | 0; ~20 passed in 1.36s |
| `tests/core/test_sep3_sofa2_unscored_hours.py` | 0; <10 passed in 1.27s |
| `tests/core/test_sep3_sofa_batch_cache.py` | 0; ~10 passed in 2.28s |
| `tests/core/test_sepsis.py` | 0; ~10 passed, <10 warning in 1.37s |
| `tests/core/test_sepsis3_execution_mode_parity.py` | 0; <10 passed in 2.98s |
| `tests/core/test_sepsis_batch_invariant_receipts.py` | 0; ~10 passed in 1.99s |
| `tests/core/test_sofa_partition_invariance.py` | 0; ~10 skipped in 0.38s |
| `tests/governance/test_repository_hygiene.py` | 0; <10 passed in 4.87s |
| `tests/governance/test_static_architecture_policy.py` | 0; <10 passed in 0.02s |
ruff: changed files exit 0; repository exit 1 from unchanged base files (~10 diagnostics).
lint-imports exit 0; sealed_check exit 0, 0 BLOCKING, expected INFO.
