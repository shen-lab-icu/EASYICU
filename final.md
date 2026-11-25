STATUS: PASS

- Implementation commit: `93d50acbac85ad1cfcd8e7495a8b0ecbef48aa72`; report is committed separately.
- LOW1 guard: `src/easyicu/concept/__init__.py:1021`; multi-key dictionaries bypass the cache, while single-key dictionaries retain caching.
- New tests: grouped allocation (`tests/core/test_sep3_sofa_batch_cache.py:258`); minute reuse (`:283`); dictionary guard (`:315`); minute grid separation (`:338`).
- Product LOC: <10, within the 15-line cap. Sealed check: 0 BLOCKING; expected concept scorer-tree INFO.
- Turn-1 is unaffected: no pi_engine change.
- Counts below are suppressed or rounded under the privacy prefix.

Mutations (scratch copy; exit code and summary):
- Guard removed: `test_patient_id_dict_cache_guard`, exit 1; <10 failed, ~10 deselected in 1.16s.
- Allocation removed: `test_grouped_auto_allocates_cache`, exit 1; <10 failed, ~10 deselected in 1.17s.
- Minute forwarding removed: `test_minute_load_reuses_sofa_and_separates_hourly`, exit 1; <10 failed, ~10 deselected in 1.16s.
- Grid key removed: `test_minute_grid_separates_sofa_cache_entries`, exit 1; <10 failed, ~10 deselected in 1.23s.

Serial tests (exit code; summary):
- `test_sep3_sofa_batch_cache.py`: 0; ~10 passed in 1.49s.
- `test_sep3_batch_invariance.py`: 0; <10 passed, <10 warnings in 1.32s.
- `test_sepsis.py`: 0; ~10 passed, <10 warning in 1.20s.
- `test_sepsis3_execution_mode_parity.py`: 0; <10 passed in 1.97s.
- `test_sepsis_batch_invariant_receipts.py`: 0; ~10 passed in 1.93s.
- `test_native_grouped_export_sofa.py`: 0; <10 passed in 1.93s.

0.1.6 note: LOW2 remains: a future chunked caller that supplies a persistent `sofa_cache` could retain entries across chunks; no current caller does so.
