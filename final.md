STATUS: DONE

## Cause and fix

- In core A, the polluter was `tests/core/test_audit_tool_truthfulness.py:203`, `test_crossdb_resume_normalizes_legacy_full_count_shapes`. Importing the script executed the base call at `scripts/r4_crossdb_sofa2_extract.py:37`, which left `logging.root.manager.disable` at `WARNING` from `NOTSET`.
- In core B, the polluters were `tests/core/test_public_api_concept_sweep_tool.py:24` and `:51`, `test_failures_are_recorded_by_class_and_set_the_exit_code` and `test_a_clean_sweep_exits_zero`. Calling the sweep executed the base call at `tools/public_api_concept_sweep.py:61`, which left the same threshold at `CRITICAL` from `NOTSET`.
- Both leaks were product-side. `scripts/r4_crossdb_sofa2_extract.py:266` and `tools/public_api_concept_sweep.py:101` now set log and warning suppression only under `__main__`. Victim assertions still check the emitted diagnostics. `tests/core/test_audit_tools_logging.py` checks that both in-process paths preserve a pre-existing caller threshold.

## Failing-first and mutation proof

- Bisected ordered b116 slices with victims appended. Core A lines `1–10` passed and `11–12` reproduced the platform failure. Core B lines `153–156` passed and `157–158` reproduced both CLI assertions and the owner-log failure. A wider B probe was interrupted in a native-export test before the narrowed runs.
- The single-polluter sequences failed on the base and passed after the fix, including a separate sequence for the successful sweep path. Both new tests failed at the base and passed after the fix.

| Scratch mutation | Failing assertion |
| --- | --- |
| Removed the cross-database `__main__` logging boundary and restored the import-time disable | `test_audit_tools_logging.py:34`, caller threshold preserved |
| Removed the sweep `__main__` logging boundary and restored disable in `main()` | `test_audit_tools_logging.py:45`, caller threshold preserved |
| Removed the missing-resource warning | `test_platform_compat.py:361`, degradation warning in `caplog` |
| Removed the credentialed refusal log calls | `test_s856_cli_ux.py:128` in every download case and `:138` for setup, refusal error in `caplog` |
| Replaced the private owner log stream handler with `NullHandler` | `test_windows_laptop_acceptance.py:631`, diagnostic routed to owners log |

## Commands and results

The harness invoked `pytest.main` via `~/easyicu_dev9/venv311/bin/python` with `-q -m "" -p no:cacheprovider --basetemp="$TMPDIR/bt_<label>" --tb=no --show-capture=no --no-summary <target>`. Runs used `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`, `taskset -c 96-111` and `systemd-run --user --scope -p MemoryMax=16G`. The bisection and focused runs were sequential. The full lists ran in separate scopes in their archived file order. The harness isolated network access and masked external demo data and system temp paths. It saved test outcomes and rounded aggregate counts.

- `tests/core/test_audit_tools_logging.py`, `test_audit_tool_truthfulness.py`, `test_public_api_concept_sweep_tool.py`, `test_s856_cli_ux.py`, `test_platform_compat.py`, and `test_windows_laptop_acceptance.py` passed individually.
- `tests/research_agent/authority/test_execution_kernel_identity.py` and `tests/research_agent/core/test_package_dependency_directions.py` passed individually. Kernel membership stayed at 578.
- Both direct CLI `--help` invocations passed.
- Full `b116_core_a.list` in order passed the Windows resource-capture victim. Full `b116_core_b.list` in order passed every credentialed download and setup case and the owner-log victim. Both pytest processes exited nonzero on other tests.
- Ran `tools/replay_manuscript_gates.py --corpus <archived manifest> --scratch <private scratch> --output <private JSON>` on the base and the candidate with `--compare <base JSON>` for the candidate. Across the same archived manuscripts (70 rounded), deliveries were unchanged and no manuscript was newly blocked.
- `tools/replay_gate_code_diff.py --replay <base> base <base JSON> --replay <candidate> C121 <candidate JSON>` passed. Blocking reasons and codes were identical.
- Most remaining red files match the archived b116 red set and entries in `KNOWN_FAILURES.md`. The extra files reproduced on both the base and candidate under the read-only temp mounts, outside the logging change.
- `test_c565_renal_history.py:165` raised `RuntimeError` from `src/easyicu/base.py:730` wrapping `OSError(EROFS)`. `test_d8c_stay_table_run_binding.py:270` and `:303` raised `OSError(EROFS)` when creating multiprocessing queue locks.
