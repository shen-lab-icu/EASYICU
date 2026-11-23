STATUS: STOP archived manuscript corpus manifest unavailable

## Implementation

- `tools/hosted_instances.py` serializes start and stop per instance. Stop checks the recorded PID, exact create time, and command. It waits for SIGTERM, escalates to SIGKILL on timeout, then waits before removing the PID file and probing for a stale socket. The CLI prints the typed outcome.
- Start rejects a live socket, clears a refused socket, and waits for a successful connection to the newly launched child. Exit and timeout errors point to the private `run/web.log`. An unready child is reaped before its record is removed.
- The installed Uvicorn version was `0.54.0`. The launcher checks the installed CLI for `--timeout-graceful-shutdown` and passes a 10-second bound. The tool defaults to 20 seconds for `stop --grace-timeout` and 60 seconds for `start --startup-timeout`.
- `tests/webserver/test_hosted_instance_lifecycle.py` adds synthetic child and socket regressions. `tests/webserver/test_hosted_instance_tooling.py` updates the mocked starts to model readiness.
- `src/easyicu/webserver/routes/attention.py:36` returns one feed page directly. The handler has no long-poll loop to interrupt. Gateway configuration, deployed instances, sealed paths, and kernel membership were untouched.

## Verification

Each row ran `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=short --disable-warnings -p no:cacheprovider --basetemp="$TMPDIR/<basetemp>" <file>`.

| Basetemp | File | Result |
| --- | --- | --- |
| `bt_30` | `tests/webserver/test_hosted_instance_tooling.py` | Pass |
| `bt_13` | `tests/webserver/test_a_hosted_instance_can_move_to_another_model.py` | Pass |
| `bt_14` | `tests/webserver/test_a_hosted_instance_follows_a_rebuilt_runner_image.py` | Pass |
| `bt_15` | `tests/webserver/test_attention_api.py` | Pass |
| `bt_29` | `tests/webserver/test_hosted_instance_lifecycle.py` | Pass |
| `bt_16` | `tests/research_agent/core/test_package_dependency_directions.py` | Pass |
| `bt_17` | `tests/governance/test_static_architecture_policy.py` | Pass |

`ruff check tools/hosted_instances.py tests/webserver/test_hosted_instance_lifecycle.py tests/webserver/test_hosted_instance_tooling.py` and `git diff --check` passed.

## Failing-first and mutation proof

On the base launcher, every new lifecycle test failed. Stop timed out in the unresponsive and create-time mismatch cases. Start attempted launch against live and stale sockets, failed the immediate-exit case before producing a typed error, and returned success for a child that never listened. The same test file passed with the fix.

Each mutation ran in a private scratch copy with only its corresponding test selected, or all affected mocks for the shared readiness guard.

| Test | Guard removed | Observed failure |
| --- | --- | --- |
| `test_stop_kills_unresponsive_child` | SIGKILL escalation | `TimeoutExpired` at the `killed_after_timeout` assertion |
| `test_stop_kills_unresponsive_child` | Post-stop stale socket cleanup | `assert not path.exists()` |
| `test_stop_preserves_other_process_and_socket` | Exact create-time check | `assert process.poll() is None` |
| `test_start_refuses_live_socket` | Live socket refusal before launch | Launch sentinel failed |
| `test_start_removes_stale_socket_and_waits` | Stale socket unlink before launch | `assert not path.exists()` in the launch fixture |
| `test_start_reports_child_exit_with_private_log` | Typed immediate child-exit error | `error.value.code` was absent |
| `test_start_timeout_reaps_child` | Failed startup child cleanup | `assert started[0].poll() is not None` |
| `test_start_uses_shared_checkout_image_and_socket_and_records_identity` | Wait for readiness | `assert ready_socket == [instance / "run/web.sock"]` |
| `test_an_instance_env_sets_its_own_memory_admission` | Wait for readiness | Same readiness assertion failed |
| `test_started_process_creates_private_files_and_directories` | Wait for readiness | Same readiness assertion failed |
| `test_start_repairs_legacy_home_without_following_symlinks_or_touching_data` | Wait for readiness | Same readiness assertion failed |

## Merge verification

The changed checks cover process identity, socket ownership, socket readiness, and startup and shutdown timeouts. No manuscript gate code changed. The offline `tools/replay_manuscript_gates.py` invocation returned `replay_invocation_failed`. The available `replay_baseline.json` contains comparison results without archive paths or attribution inputs. Newly blocked manuscripts and delivery changes could not be measured. The full segmented suite remains lead verification under the unit's pytest scope.
