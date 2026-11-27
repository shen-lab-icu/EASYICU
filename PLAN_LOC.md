# bt2 plan

Preserve bt1 preflight (45 product fmtloc measured by bt1). Prepare only the pinned public demo through product extraction and conversion. Profile three real build requests against base and this branch before selecting a successful-build change.

- Successful-build optimization: estimate 15 additional product fmtloc; select only after profile, preserve byte identity and all source, definition and window semantics.
- Synthetic regression tests: estimate 55 total additional test fmtloc; prove failing first and mutation sensitivity for every key or guard.
- Product estimate 60 total from base; hard limit 66. The 90% stop is explicitly waived. Test cap 60 (+10% final allowance).
- Verify demo parity, timing, RSS, preflight behavior, standard corpus replay, Turn-1, all importing test files, governance, direction and lint. Check I/O hold and PSI before heavy operations. Scratch stays in the private directory.

## Demo profile before optimization

Pinned demo prepared through product extract and convert; see private `prepare_demo.log`. Base `profile_base_0_1.log`, `profile_base_reuse.log`, `profile_base_2_1.log` show successful builds. The repeated terminal/output request made four `_load_column` calls, spending 1.408931 s in that phase; terminal clipping took 1.093438 s. The landmark request already reuses its materialized exit columns. Candidate: reuse only the exact default stay-level load made for terminal evaluation, inside the same build and fixed cohort/source; estimate 15 additional product fmtloc. No global cache and no caching across builds.

The preliminary three-request profile and exact table digests are recorded in private `perf_pre/summary.log`; case 1 removed one `_load_column` call. Formatted measurement is in `fmtloc_pre.log`: product net 59 and cumulative tests 124. The test total exceeds the 66 allowance; reduce shared bt1/bt2 fixture duplication with lead authorization to edit the prior unit's test, while retaining the negative reuse-key cases. Further profile terminal-clipping mortality work in `perf_pre/base_1_1.log` for a subsequent unit.
Additional synthetic version-pin and window mutation cases raise the formatted test total to 142 (`fmtloc_expanded.log`); the same fixture consolidation cut remains necessary.
