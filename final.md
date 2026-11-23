STATUS: DONE

## Cause and changes

- Product cleanup defect at base `fa819f80e`. The first retained unit comes from `tests/core/test_resolver_call_lifetime.py::test_an_interrupt_in_the_cleanup_window_leaks_nothing[nested-unit-release]`. Its tracer interrupts the resolver just before the nested storage release. The resolver guard is released, while the binding and its payload survive the test. See `tests/core/test_resolver_call_lifetime.py:875`.
- Running that node immediately before the first stay-table call-scope node reproduces the latter's failure at `tests/core/test_stay_table_call_scope.py:67`. A standalone synthetic `PermissionError` propagates and cleans up on both versions. The reproduced leak occurs during interrupted cleanup.
- `src/easyicu/storage_binding.py:91` tracks an individual hold for each opener and joiner. Releasing a hold is idempotent. The final release clears the payload and unregisters the binding.
- `src/easyicu/concept/__init__.py:820` retries the interrupted nested release, then propagates the exception. The existing fault-injection test still targets the same cleanup boundary.
- `tests/core/test_stay_table_binding_cleanup.py:14` checks a synthetic permission denial and then repeats it with an interrupt during cleanup. It checks both exceptions, context cleanup, an empty live registry and an empty payload cache.

## Failing first and mutation proof

- `test_a_denied_nested_call_releases_storage_even_if_cleanup_is_interrupted` failed on the base at `tests/core/test_stay_table_binding_cleanup.py:60` (`assert live_units() == ()`), then passed with the fix.
- Removing the `except BaseException` release retry at `src/easyicu/concept/__init__.py:822` in a scratch copy made the same test fail at the same assertion. See `first-final-evidence.trace`, `fixed-final-evidence.trace` and `mutation-final-evidence.trace`.

## Verification

- Commands used `"$scratch/c106_run" LABEL FILE` with `scratch=${TMPDIR%/tmp}`. The launcher applies the server memory gate, CPU affinity, requested venv/PYTHONPATH and `--basetemp="$TMPDIR/bt_LABEL"`. The child ran offline with external datasets and system temporary paths inaccessible.
- `stay-scope tests/core/test_stay_table_call_scope.py` and `resolver-lifetime tests/core/test_resolver_call_lifetime.py` passed. The first stay-table case passed alone on the base (`base-first-alone.trace`). The minimal reproducer passed after the fix (`fixed-pair.trace`).
- `dependency-check tests/research_agent/core/test_package_dependency_directions.py` and `kernel-check tests/research_agent/authority/test_execution_kernel_identity.py` passed.
- `ruff check --no-cache src/easyicu/storage_binding.py src/easyicu/concept/__init__.py tests/core/test_stay_table_binding_cleanup.py` and `git diff --check` passed.
- Kernel membership matched the base exactly at 578. Both product files are members. The new test and this report are outside the kernel. See `membership.result`.
- Base bisection used `resolver-before-culprit -p c106_prefix tests/core/test_resolver_call_lifetime.py` (pass, empty registry) and `C106_STOP_AT_LEAK=1` with `resolver-base-prefix tests/core/test_resolver_call_lifetime.py` (stopped at the culprit). `pair-before.trace` records the failure in the following stay-table test.
- Failing-first and fixed regression runs used `first-final-evidence tests/core/test_stay_table_binding_cleanup.py` in the frozen base and `fixed-final-evidence tests/core/test_stay_table_binding_cleanup.py` in the worktree. The mutation used `mutation-final-evidence -p c106_mutation tests/core/test_stay_table_binding_cleanup.py`.

The adjacent verification ran one pytest file per command with `c106_adjacent FILE`. See the per-file outcomes in `adjacent-results.txt` in the private scratch directory. Storage-binding importers passed or matched the frozen base. The earlier cache-digest and chmod-only failures passed when rerun in writable scratch using the server user's identity. The replay retained the existing read guard.

The remaining adjacent failures matched the base in both test names and outcomes. The offline sandbox excludes external contract and demo inputs and operating-system semaphore storage. The sparse-export failures are recorded in `KNOWN_FAILURES.md`. During inspection, diagnostic tool output included literals from synthetic fixture source. Dataset access was limited to synthetic fixtures.

This change affects storage lifecycle cleanup. The manuscript gate replay trigger does not apply. Unit verification covers the ordered core prefix and the requested per-file checks.

## Archived order

The prefix ran in one pytest process through `tests/core/test_stay_table_call_scope.py`, in the order given by `land9prep/b112_core_b.list`.

```bash
mapfile -t order < <(sed -n '1,/^tests\/core\/test_stay_table_call_scope\.py$/p' "$land/b112_core_b.list")
C106_FAILURES=1 "$scratch/c106_run" frozen-base-order "${order[@]}"
C106_FAILURES=1 "$scratch/c106_run_root" fixed-order "${order[@]}"
```

The frozen base emitted the first leak at `frozen-base-order.trace:171` and reproduced the stay-table failures. The fixed replay recorded no leaked unit and the entire stay-table call-scope file passed. Both prefix runs had unrelated failures under offline restrictions. The fixed replay used a root-mapped user namespace. Its extra cache-digest, chmod, Parquet-permission and spill-test failures cleared in matched non-root reruns. See `order-result.txt` and the corresponding traces.

The repository-default bucket-layout run passed with `bucket-default tests/core/test_bucket_storage_b6.py -m "not slow"`. The additional all-markers run was stopped during the slow byte-parity group. Those slow cases remain unverified by this unit.
