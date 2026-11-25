STATUS: DONE

## C196 landmark and risk set

| File | Total lines | Added / removed | Change |
| --- | ---: | ---: | --- |
| `src/easyicu/pi_engine/tools_data.py` | 615 | 111 / 18 | Landmark eligibility, exposure and horizon validation, rebased follow-up, rounded cohort flow, and atomic Parquet metadata |
| `src/easyicu/pi_engine/tools_methods.py` | 780 | 48 / 7 | Optional Cox and logistic `model.risk_set` and `model.landmark_hours`, verified against the opened table |
| `src/easyicu/pi_engine/guard.py` | 371 | 19 / 0 | Preserve validated landmark metadata and projected cohort flow when the risk-set total is suppressed |
| `tests/pi_engine/test_c196_landmark.py` | 147 | 147 / 0 | Synthetic dispatch and artifact checks |

- Entry requires verified ICU follow-up and survival strictly beyond the landmark. A timed concept window may end at entry. ICU death models get `icu_followup_hours`. Registered fixed-horizon follow-up and `los_icu` requested as an outcome are rebased in days.
- Owners reused: `src/easyicu/concept/catalog.py:224` (LOS concept and unit), `src/easyicu/scores/icu_mortality.py:67` (ICU death and timing), `src/easyicu/research_agent/authority/care_unit_landmark.py:21` (strict risk set), `src/easyicu/outcome_availability.py:92` (fixed endpoints), `src/easyicu/research_agent/methods/patient_cluster_survival.py:145` (Cox), `src/easyicu/research_agent/robustness/estimators.py:297` (logistic).
- C195's definitions record is absent from this base. `data.landmark` carries the time origin, duration columns and timing kind. The integration TODO is at `src/easyicu/pi_engine/tools_data.py:568`.

## Verification

- `~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=no -p no:cacheprovider <file> --basetemp="$TMPDIR/bt_<unique>"` with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`. Each invocation targeted one file. The new file failed all 11 cases against the base and passed all 11 after the change.
- All `tests/pi_engine/test_*.py` passed, including `test_pm2_skills.py` and its benchmark-phrase check. The first W6 run exposed a caller that only supplies a table path. Passing risk-set validation explicitly from Cox and logistic restored `test_w6_tools.py` to green on rerun.
- `test_static_architecture_policy.py`, `test_research_agent_module_graph.py -m ""`, `test_repository_hygiene.py`, `test_arch_measure.py`, `test_package_dependency_directions.py`, and `test_execution_kernel_identity.py` passed. The full segmented suite remains a merge-batch check outside this unit's allowed test scope.
- `lint-imports --no-cache`, `ruff check` on the changed Python files, and `git diff --check` passed. `tools/pi_engine/run_engine_pi.sh DE1 "$TMPDIR/c196_demo_final" --stub --synthetic` completed.
- Offline replay used `tools/replay_manuscript_gates.py --corpus "$HOME/easyicu_dev9/demo_drive/scratch_s2432/corpus_now.json" --scratch <private> --output <private>` at the base and with `--compare <base-result>` after the change. No manuscripts were newly blocked, no blocking reasons changed, and deliveries did not decrease. Both replays report `replay_protected_proof_missing` for some archives. Those archives need their authorized proof bundles for full replay coverage.

## S2015 mutation proof

Each mutation was run from a scratch copy. The assertions below failed under the indicated mutation.

| Test case in `test_c196_landmark.py` | Mutation | Failing assertion |
| --- | --- | --- |
| `test_landmark_risk_set_flow` | Bypassed exclusion for ICU exit at entry | Rounded flow equality, line 75 |
| `test_landmark_risk_set_flow` | Bypassed exclusion for death at entry | Rounded flow equality, line 75 |
| `test_landmark_flow_remains_visible_when_the_risk_set_is_small` | Removed aggregate flow retention under total suppression | Suppressed flow count, line 85 |
| `test_exposure_window_must_close_by_landmark` | Removed window-end check | `pe_landmark_window`, line 92 |
| `test_mortality_horizon_must_extend_past_landmark` | Removed endpoint-horizon check | `pe_landmark_horizon`, line 101 |
| `test_outcome_times_start_at_landmark[icu_followup_hours]` | Removed subtraction in hours | Duration agreement, line 118 |
| `test_outcome_times_start_at_landmark[followup_days_28d]` | Removed subtraction in days | Duration agreement, line 118 |
| `test_outcome_times_start_at_landmark[los_icu]` | Removed subtraction in days | Duration agreement, line 118 |
| `test_methods_accept_the_table_landmark[cox]` | Removed persisted landmark binding | Success status, line 134 |
| `test_methods_accept_the_table_landmark[logistic]` | Removed persisted landmark binding | Success status, line 134 |
| `test_methods_refuse_a_different_landmark[cox]` | Removed declaration mismatch rejection | `method_risk_set_mismatch`, line 145 |
| `test_methods_refuse_a_different_landmark[logistic]` | Removed declaration mismatch rejection | `method_risk_set_mismatch`, line 145 |
