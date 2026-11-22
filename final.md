STATUS: DONE

## Cause

The confirm card submitted a display label. The setup assessment and launch guard block while `unconfirmed_outcome` is present, and a bare mortality label carries neither a setting nor a horizon. The original click gave the update owner no definition to persist. See `screens-guided-pi-confirmation.js:265`, `study_scientific_configuration.py:408`, and `research_pipeline_run_preparation.py:263`.

## Server changes

- `pi_copilot/plan_decisions.py` and `pi_copilot/workflow.py` project `study_primary_outcome_scope_required` with database-supported definitions and bilingual composer prefill. When the question already states one supported scope, the ordinary confirmation clears the stop and the candidate plan proposes that scope for review.
- `pi_copilot/study_context_update.py`, `pi_copilot/service.py`, and `routes/pi_copilot.py` validate the answer and atomically save the label and typed endpoint against the displayed study revision. Repeating the bare confirm yields the scope action. An unavailable or differently anchored free-text definition yields `study_primary_outcome_scope_edit_required` and leaves the pending choice intact.
- `study_intent.py`, `research_launch_scientific.py`, and `agent_pipeline_runs.py` carry the confirmed definition into the planning and materialization outcome rosters. Bare mortality wording specializes to the chosen scope, while separately named endpoints keep their definitions.

## Failing-first and verification

In the base worktree, the new test file failed across its cases. The generic label projected the old stop, the old click did not yield a scope action, and the host selection route was absent. With the server change, the file passed. It covers database option filtering, stale clicks, atomic persistence, out-of-date revisions, free-text validation, a conflicting time origin, the planning outcome roster, and a scope specified in the question.

```bash
PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest \
  tests/webserver/copilot/test_pi_copilot_outcome_scope.py --basetemp="$TMPDIR/bt_6" --tb=no -qq
# Base: FAIL
PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest \
  tests/webserver/copilot/test_pi_copilot_outcome_scope.py --basetemp="$TMPDIR/bt_8" --tb=short -qq
# Fixed: PASS
git diff --check
# PASS
```

## Lead-owned JS handoff

- In `screens-guided-pi-confirmation.js`, render a distinct “明确主要死亡结局的范围” card for `workflow.outcome_confirmation.code === 'study_primary_outcome_scope_required'`. Render `scope_options` using the localized labels and available horizon/origin. Keep “输入其他定义” available when the option list is empty, using `composer_prefill` for the current language.
- In `screens-guided-pi.js`, submit explicit clicks to `POST /api/copilot/pi/sessions/{session_id}/outcome-confirmation` with `project_id`, `expected_revision`, and `option_id` set to the selected `concept`. Use `option_id: 'confirm'` on the ordinary confirmation card. Submit the scoped composer answer as `outcome_text` in place of `option_id`. Keep the general outcome-change composer action available.
- Refresh the project workflow after success. For a conflict, read `detail.error` and `detail.details.outcome_confirmation`. Use the returned scope card on `study_primary_outcome_scope_required` and display guidance to choose or edit the definition on `study_primary_outcome_scope_edit_required`. Refresh for stale revisions. Update the session action/banner copy for the scope codes.

`artifacts/M3_loop/` was absent. Browser verification is pending the lead-owned JS wiring. Verification used synthetic study metadata.
