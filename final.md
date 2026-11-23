STATUS: STOP quoted-case offer coverage requires an out-of-scope source change

- Updated `tests/research_agent/planning/test_planning_blocker_forward_paths.py` with unquoted and quoted supporting requirements for both existing primary-role variants. Both existing disposition and offer assertions remain; the quoted variant expects both requirements and revision options only.
- Replaced the inherited C91 report with this report. No product file changed.
- Before the fixture fix, the existing file failed, and the new unquoted parameters failed their disposition assertion. After the fix, the unquoted parameters pass; both quoted parameters pass their disposition assertion but fail the offer-coverage assertion at `tests/research_agent/planning/test_planning_blocker_forward_paths.py:146`.
- `src/easyicu/webserver/pi_copilot/question_requirement_notes.py:190` selects primary requirements ahead of other revision-required items. Consequently the requested offer cannot cover both requirements in these cases without an out-of-scope change. The quoted cases remain failing in the committed test; this unit is not merge-ready.

| Case | Scratch mutation | Result |
|---|---|---|
| Unquoted, inferred primary | Remove shared primary-role guard | Disposition assertion fails |
| Unquoted, explicit primary | Remove shared primary-role guard | Disposition assertion fails |
| Quoted, inferred primary | Remove shared source-span condition | Disposition assertion fails |
| Quoted, explicit primary | Remove shared source-span condition | Disposition assertion fails |

The quoted mutation observations do not constitute a passing-regression proof: the unmutated quoted cases already fail the later offer assertion. Mutations were made in a scratch source copy and not committed.

Verification used `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest FILE -q --tb=no -p no:cacheprovider --basetemp=$TMPDIR/bt_<name>`, one file per command:
- Edited file: FAIL as described above; unquoted parameters PASS individually.
- PASS: `tests/webserver/copilot/test_u25_question_requirement_card_and_decision.py`, `tests/research_agent/planning/test_s732c28_design_partial_answer.py`, `tests/webserver/copilot/test_c89_exposure_choice_regeneration.py`, `tests/research_agent/planning/test_explicit_question_requirement_cannot_default.py`, `tests/research_agent/planning/test_c71_reviewed_requirement_coverage.py`, `tests/research_agent/planning/test_question_requirement_extraction_recovery.py`.
- `tests/research_agent/planning/test_a_question_states_what_its_plan_must_answer.py` was interrupted after the blocker was established; it has no test result. Remaining requested question-requirement and governance files were not run.
- PASS: `node tests/js/guided_pi_exposure_choice_regeneration.test.js src/easyicu/webserver/static/js/screens-guided-pi-plan-actions.js`; `~/easyicu_dev9/venv311/bin/ruff check tests/research_agent/planning/test_planning_blocker_forward_paths.py`; `git diff --check`.
- No product gate was added or tightened; corpus replay was not run. Full suite not run.
