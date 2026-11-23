STATUS: DONE

- Updated `tests/research_agent/planning/test_planning_blocker_forward_paths.py`: a quoted secondary remains uncovered while the primary is offered for revision; after marking the primary covered, the secondary is offered for revision without a default option. No product code changed.
- Failing-first: before the edit, both quoted variants failed the primary-first offer assertion; the remaining cases passed. After the edit, the file passed.

| Case | Scratch mutation in `question_requirement_can_adopt_default` | Result |
|---|---|---|
| Quoted, inferred primary | Remove source-span condition | Expected failure at the disposition assertion |
| Quoted, explicit primary | Remove source-span condition | Expected failure at the disposition assertion |
| Unquoted, inferred primary | Remove primary-role guard | Expected failure at the disposition assertion |
| Unquoted, explicit primary | Remove primary-role guard | Expected failure at the disposition assertion |

Mutations ran against disposable source copies, one parameterized case per command, using the edited file and `-k` to select each case. The unmutated file passed. No mutation was committed.

Verification used `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest FILE -q --tb=short -p no:cacheprovider --basetemp="$TMPDIR/bt_c97_<label>"`, one file per command:
- PASS: `tests/research_agent/planning/test_planning_blocker_forward_paths.py`.
- PASS: `tests/research_agent/planning/test_u25_generic_question_requirements_and_default_limitation.py`.
- PASS: `tests/webserver/copilot/test_u25_question_requirement_card_and_decision.py`.
- PASS: `tests/research_agent/planning/test_s732c28_design_partial_answer.py`.
- PASS: `tests/webserver/copilot/test_c89_exposure_choice_regeneration.py`.
- PASS: `tests/research_agent/planning/test_explicit_question_requirement_cannot_default.py`.
- PASS: `tests/research_agent/planning/test_c71_reviewed_requirement_coverage.py`.
- PASS: `tests/research_agent/planning/test_question_requirement_extraction_recovery.py`.
- PASS: `tests/research_agent/planning/test_a_question_states_what_its_plan_must_answer.py`, split into `-k m1` and `-k 'not m1'`.
- PASS: `tests/research_agent/core/test_package_dependency_directions.py`.
- PASS: `tests/governance/test_static_architecture_policy.py`.
- PASS: `node tests/js/guided_pi_exposure_choice_regeneration.test.js src/easyicu/webserver/static/js/screens-guided-pi-plan-actions.js`.
- PASS: `~/easyicu_dev9/venv311/bin/ruff check tests/research_agent/planning/test_planning_blocker_forward_paths.py`; `git diff --check`.
- No gate was added or tightened; corpus replay was not required. The full suite was not run under this unit's test scope.
