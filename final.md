STATUS: STOP archived manuscript corpus selection unavailable; lead must replay

Changes:
- `tools/run_js_contracts.py`: register the exposure regeneration and target-trial treatment choice JS contracts with their required arguments.
- `tests/webserver/copilot/test_pi_copilot_contract.py`: wait up to eight seconds for a terminal job status; still require the failed status and the sanitized provider error.

Failing-first evidence:
- Base ownership invocation check failed before registering the two contracts; the complete ownership file passes afterward.
- A scratch copy of the provider test delayed the synthetic gateway for 3.5 seconds: base test failed; changed test passed with the same delay.

Mutation proof (scratch copy only):
- Changed `Job.fail_from_runner` to finish with `done` instead of `failed`; the provider-error test failed at `job.status == "failed"` with `done` observed. The mutated jobs module was explicitly preloaded from the scratch copy before pytest.

Verification (all passed; `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`):
- `~/easyicu_dev9/venv311/bin/python -m pytest tests/webserver/test_static_frontend_ownership.py -q --basetemp=$TMPDIR/bt_ownership --tb=no`
- `~/easyicu_dev9/venv311/bin/python -m pytest tests/webserver/copilot/test_pi_copilot_contract.py -q --basetemp=$TMPDIR/bt_copilot --tb=no`
- `~/easyicu_dev9/venv311/bin/python tools/run_js_contracts.py guided_pi_exposure_choice_regeneration`
- `~/easyicu_dev9/venv311/bin/python tools/run_js_contracts.py guided_pi_target_trial_treatment_choice`
- `~/easyicu_dev9/venv311/bin/ruff check tools/run_js_contracts.py tests/webserver/copilot/test_pi_copilot_contract.py`

Outstanding:
- No archived corpus selection was found in the permitted worktree or private working directory. `tools/replay_manuscript_gates.py` is present but needs that selection; no corpus replay or base comparison was possible. The registered JS checks cover exposure choice regeneration and target-trial treatment choice; no manuscript product gate was changed. Newly blocked manuscripts and delivery changes remain unverified; lead must replay before merge under S2023.
- The full segmented suite was not run: this unit explicitly restricts pytest to the named files. No product module changed, so no product-module adjacency expansion applies.
