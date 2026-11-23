STATUS: STOP archived H2 study context missing

**Root cause.** At the base tip, `target_trial_proposal.py:263` applies a Unicode word boundary to initiation cues, so a cue embedded in a Chinese sentence cannot find the registered class. At `target_trial_proposal.py:866` and `target_trial_proposal.py:910`, both the C70 draft and the Continue action depended on recognizing a treatment.

**Changes**
- `src/easyicu/webserver/target_trial_proposal.py` uses the intake's checked exposure concept and quote and accepts a question-bound, host-recorded causal reading for clarification. Registered bilingual class labels handle loose treatment wording. The selected package supplies exact-capture choices and supports the C70 defaults. Explicit unread timing and other requirements still need clarification.
- `src/easyicu/webserver/static/js/screens-guided-pi-target-trial.js` offers Continue on partial drafts and sends a visible user confirmation with the chosen treatment and draft values. Approval remains a separate action on the compiled trial.
- Added the multilingual Python regression and Node card-action regression named below.

**Failing first and scratch mutations**

| New case | Base failure and result on the fix | Removed guard or behavior and failing assertion |
| --- | --- | --- |
| Unresolved antibiotic strategy, Chinese | Forward action false → PASS | Restored treatment prerequisite → forward action false. Removed package filter → unsupported class included. Removed unresolved grace and adjustment defaults → missing fields. |
| Unresolved antibiotic strategy, English | Forward action false → PASS | Same independent mutations failed the forward, package-filter, grace and adjustment assertions. |
| Registered Chinese class in a sentence | Typed class absent → PASS | Restored Unicode cue boundary → typed class absent. |
| Checked intake exposure | Typed class absent → PASS | Removed checked intake exposure resolution → typed class absent. |
| Stored intake reading | Clarification card absent → PASS | Removed stored-reading fallback → card absent. Removed quote binding → stale reading incorrectly produced a card. |
| Unverified inventory | Forward action false → PASS | Restored treatment prerequisite → recovery action false. |
| Node treatment selection | Selector absent → PASS | Removed selected-class lookup → visible confirmation omitted treatment. |

**Commands and results**
- `~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider FILE --basetemp="$TMPDIR/bt_<n>"`, one file per command, with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`. All files below passed.
- `tests/webserver/copilot/` — `test_target_trial_multilingual_forward.py`, `test_target_trial_clarification_forward.py`, `test_pi_copilot_trial_proposal.py`, `test_pi_copilot_study_readings_ui.py`, `test_a_causal_study_approves_its_target_trial_on_its_card.py`, `test_a_target_trial_is_stated_through_one_catalogued_tool.py`.
- `tests/webserver/` — `test_a_causal_question_records_its_design_before_planning.py`, `test_a_causal_study_on_a_database_without_trials_is_told_first.py`, `test_a_confirmed_target_trial_binds_the_signed_suite.py`, `test_a_confirmed_target_trial_runs_from_its_study_on_a_synthetic_export.py`, `test_a_kept_target_trial_record_is_read_by_its_digest.py`, `test_a_run_compiles_the_trial_its_card_compiled.py`, `test_a_stated_target_trial_starts_one_compile.py`, `test_a_target_trial_card_shows_the_record_its_study_names.py`, `test_a_trial_shaped_question_is_read_as_a_target_trial.py`, `test_webserver_route_contracts.py`.
- `tests/governance/` — `test_static_architecture_policy.py`, `test_research_agent_module_graph.py` with `-m ""`, `test_repository_hygiene.py`, `test_arch_measure.py`. Also passed `tests/research_agent/core/test_package_dependency_directions.py` and `tests/research_agent/authority/test_execution_kernel_identity.py`.
- `node --test FILE` passed separately for `tests/js/guided_pi_target_trial_treatment_choice.test.js` and `tests/js/guided_pi_audit_recovery_choices.test.js`. `ruff check --no-cache` on the changed Python files and `git diff --check` passed.

**Offline corpus replay**
- Ran `tools/replay_manuscript_gates.py` and `tools/calibrate_manuscript_replay.py` with `--corpus artifacts/corpus/corpus.json --proof-root <supplied proofs> --scratch "$TMPDIR/c83_replay" --explain`, private outputs and calibration diagnostics. Compared to the unit's pre-change results via `--compare`.
- The replay resolved 20 archived records out of 80 corpus entries, rounded. Coverage is limited to the archived manuscript runs the corpus tool resolves. Replay limits remain outside the gate failure count.

| Replay measure | Result |
| --- | --- |
| Newly blocked, newly passed, newly delivered draft | None in any replayed record |
| Deliveries and blocking reasons | Unchanged in every replayed record |
| `MANUSCRIPT_REGISTERED_LABEL_LEAK` | Per-record counts unchanged |
| `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE` | Per-record counts unchanged |
| `MANUSCRIPT_UNVERIFIED_EVIDENCE` | Per-record counts unchanged |
| `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` | Per-record counts unchanged |

Private outputs and per-record counts are in `$TMPDIR/c83_replay`. Lead runs `tools/audit_web_popovers.py` and `tools/audit_web_fit.py` after merge.

**Pending.** The assigned `artifacts/h2ctx/` directory is empty. The archived `h2_study_context_rc3h.json` before/after check remains pending. Synthetic regressions reproduced the lost action on the base and verified the fix.
