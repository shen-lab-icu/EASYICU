STATUS: STOP C81 fixture expects a quoted supporting aim to default

## Merge and policy

- Resolved the Copilot notes conflict in `src/easyicu/webserver/pi_copilot/question_requirement_notes.py`. The card prioritizes revision for primary aims, keeps the typed capability-gap route, and uses the planning owner's eligibility rule for other uncovered requirements.
- `src/easyicu/research_agent/planning/question_requirements.py:1302` is the shared predicate. It protects primary aims and source-quoted requirements while allowing default handling for eligible unquoted supporting requirements. The existing clause-extraction fallback still records extraction gaps.
- Review uses the parent quote span for individual clauses and checks saved spans before adopting a default. Legacy judgment rows keep their original quote representation.
- C89's exposure-choice path is in `pi_copilot/{contracts,host_study_extraction,plan_revision_intent,service,tools}.py`, `pi_copilot/node_app/src/main.mjs`, and `static/js/screens-guided-pi-plan-actions.js`. The bound Analyse both choice submits a fresh candidate before the conversation reply.

## Edited assertions and failing-first evidence

- U25, `tests/webserver/copilot/test_u25_question_requirement_card_and_decision.py:687`. The old approval assertion now covers both a supporting unquoted requirement that unlocks approval and a quoted one that keeps the plan blocked with a typed revision prefill. The quoted case failed on the lead parent because approval was offered.
- C28, `tests/research_agent/planning/test_s732c28_design_partial_answer.py:72`. The quoted design gap used to offer partial confirmation. It now offers only typed regeneration and executable design revisions. The lead parent offered a decision.
- C28, `tests/research_agent/planning/test_s732c28_design_partial_answer.py:99`. The omission test retains the bound limitation and manuscript claim checks for the unquoted supporting requirement. The quoted case stays open with or without the recorded question text. The lead parent adopted the quoted limitation.
- The unquoted cases are positive controls for the existing approval and partial-answer routes. C89's inherited Python and Node regression cases also failed on the lead parent.

## Scratch mutation results

| Test or parameter | Removed or inverted guard | Failing assertion |
|---|---|---|
| U25 `supporting_quoted` | Removed the shared source-span condition | Review reason incorrectly requested approval |
| U25 `supporting_unquoted` | Disabled unquoted eligibility in the shared predicate | Review reason blocked eligible approval |
| C28 `test_gap_and_forward_offer_are_typed_and_plan_bound` | Removed the shared source-span condition | Revision-only option list included a decision |
| C28 `supporting_quoted` | Removed the shared source-span condition | Quoted disposition became a limitation |
| C28 `supporting_unquoted` | Disabled unquoted eligibility in the shared predicate | Supporting disposition stayed open |
| C28 `supporting_quoted`, legacy record | Skipped the saved span before judgment | Disposition became a limitation after the question text was removed |
| C89 `test_default_handling_cannot_waive_an_explicit_measurement_audit` | Removed the shared source-span condition | Audit disposition became a limitation |
| C89 `test_uncovered_explicit_requirement_offers_revision_without_default` | Removed the shared source-span condition | Option list included adopt-default |
| C89 `test_analyse_both_submits_the_bound_candidate_without_a_model_tool_call[typed]` | Disabled host pre-reply dispatch | `job.status == "done"` failed |
| C89 `test_analyse_both_submits_the_bound_candidate_without_a_model_tool_call[host_prompt]` | Disabled host pre-reply dispatch | `job.status == "done"` failed |
| C89 `test_queued_exposure_choice_cannot_authorize_a_future_candidate` | Removed direct exposure choice queue rejection | Expected `PiCopilotError` was absent |
| `guided_pi_exposure_choice_regeneration.test.js` | Disabled the exposure decision click branch | `assert.deepEqual(calls, ...)` failed |

## Verification

- Ran the unit Python with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD` and one `python -m pytest FILE -q --tb=short -p no:cacheprovider --basetemp=$TMPDIR/bt_<n>` per test file. Module graph used `-m ""`. Scratch logs include the exact commands and exit statuses.
- The U25 and C28 files, C89's Python files, and `node tests/js/guided_pi_exposure_choice_regeneration.test.js src/easyicu/webserver/static/js/screens-guided-pi-plan-actions.js` pass.
- C71 choices and reviewed coverage, extraction recovery, the remaining in-scope question-requirement files, adjacent importers, adjacent JS, and all requested governance files passed. The per-file index is `${TMPDIR%/tmp}/c91-logs/segments-final.tsv`. The long question-statement file passed by splitting its test functions across single-file commands.
- Ruff on all changed Python files, `node --check` on all touched JS, and `git diff --check` pass. Repository-wide Ruff reported diagnostics on untouched paths.
- C81's `tests/research_agent/planning/test_planning_blocker_forward_paths.py:135` passes on the lead parent and fails here for both primary-role variants. Its secondary aim is also quoted, so the shared predicate correctly keeps it open. The unit authorizes U25 and C28 edits. The C81 fixture needs separate authorization. A standalone synthetic probe passed for declared and inferred primary roles against an unquoted supporting aim. Removing the primary-role guard failed its primary disposition assertion.
- Planning-only change. Corpus replay was not required. The full repository suite remains a merge-batch check beyond this unit's file scope.
