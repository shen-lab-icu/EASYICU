STATUS: STOP legacy assertions require an explicit quoted requirement to be defaulted

## Cause and fix

- The live review records missing per-exposure ownership at `artifacts/m1g6rc3i/question_requirements_review.json:226` and a source-quoted measurement audit as a default limitation at `:247` and `:258`.
- The generic roster confirmation could return `continue_review` with other decisions pending (`src/easyicu/webserver/pi_copilot/service.py:4494`). A candidate revision otherwise relied on the conversation model submitting the replan tool.
- `screens-guided-pi-plan-actions.js:1127` routes the live exposure card answer into the conversation. `pi_copilot/{plan_revision_intent,service,contracts,tools,host_study_extraction}.py` bind and recheck the answer, submit one fresh candidate through the existing owner and return its typed receipt. `node_app/src/main.mjs:1547` reports that receipt with tools disabled.
- `planning/question_requirements.py:1286` and `pi_copilot/question_requirement_notes.py:183` share the source-quote rule. A well-formed quoted requirement stays open while uncovered. Existing per-exposure coverage review determines whether the revised plan is approvable. The optional composer edit is still available.

## Failing-first and scratch mutation

| Regression | Base failure | Removed product guard and resulting assertion failure |
|---|---|---|
| `test_analyse_both_submits_the_bound_candidate_without_a_model_tool_call[typed]` | Revision never submitted | Host pre-reply dispatch removed, `job.status == "done"` fails |
| `test_analyse_both_submits_the_bound_candidate_without_a_model_tool_call[host_prompt]` | Exact roster label rejected | Host pre-reply dispatch removed, `job.status == "done"` fails |
| `test_uncovered_explicit_requirement_offers_revision_without_default` | Default option offered | Explicit-only option filter removed, option list still contains adopt-default |
| `test_queued_exposure_choice_cannot_authorize_a_future_candidate` | Busy turn queued | Queue rejection for direct exposure choices removed, expected `PiCopilotError` absent |
| `test_default_handling_cannot_waive_an_explicit_measurement_audit` | Audit recorded as a limitation | Source-quote guard removed, `disposition == "not_covered"` fails |
| `guided_pi_exposure_choice_regeneration.test.js` | Card click sends no conversation turn | Exposure click branch disabled, `sendText` call assertion fails |

All new tests pass on the implementation. Base, current and mutated logs use `c89-first-*`, `c89-after-*` and `c89-mutation-*` under the unit scratch directory.

## Verification

- Ran each Python file with `~/easyicu_dev9/venv311/bin/python -m pytest <file> -q --tb=short --basetemp="$TMPDIR/bt_<n>"` and the unit PYTHONPATH. Module graph also used `-m ""`.
- The new pytest files were `test_c89_exposure_choice_regeneration.py` and `test_explicit_question_requirement_cannot_default.py`. Browser action passed with `node tests/js/guided_pi_exposure_choice_regeneration.test.js "$PWD/src/easyicu/webserver/static/js/screens-guided-pi-plan-actions.js"`. Sidecar `node --check` passed. Live provider/browser verification was unavailable offline.
- Governance passed in `test_static_architecture_policy.py`, `test_research_agent_module_graph.py`, `test_repository_hygiene.py`, `test_arch_measure.py`, `test_package_dependency_directions.py`, and `test_execution_kernel_identity.py`. Ruff, `git diff --check`, and the execution-phase architecture ratchet passed.
- The segmented run covered 171 adjacent and governance files. The U25 and C28 conflicts below are the failing segments. The complete per-file list, exit codes and log paths are in `$TMPDIR/c89-segments-final.tsv`.
- The U25 approval assertion (`tests/webserver/copilot/test_u25_question_requirement_card_and_decision.py:682`) and C28 partial-answer assertions (`tests/research_agent/planning/test_s732c28_design_partial_answer.py:67` and `:89`) pass on base and conflict with the new source-quote rule. Existing test files require authorization to change.

## Offline manuscript replay

- This change affects planning only. The offline manuscript comparisons ran with `--explain` and post-change `--compare` against `e91fb89b427`. Calibration at the implementation commit reproduced the same record-level results.
- The 83-record manifest yielded 17 attributed runs after the replay selection (`tools/replay_manuscript_gates.py:1482`), with 17 resolvable verdicts. Coverage excludes unselected entries and replay-limit outcomes. `replay_llm_call_required` is a replay limit.

| Measure | Before | After |
|---|---:|---:|
| Passed | 0 | 0 |
| Draft with open items | 0 | 0 |
| Blocked | 17 | 17 |
| Replay limited | 0 | 0 |
| `MANUSCRIPT_REGISTERED_LABEL_LEAK` | 8 | 8 |
| `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE` | 5 | 5 |
| `MANUSCRIPT_UNVERIFIED_EVIDENCE` | 3 | 3 |
| `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` | 0 | 0 |

New blocks: 0. Newly passed: 0. Newly draft: 0. Per-record transitions and reason counts are in `artifacts/corpus/c89-record-comparison.json`.
