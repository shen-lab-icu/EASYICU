STATUS: DONE

## Owner and regression
- Host card and contract `src/easyicu/webserver/pi_copilot/plan_decisions.py:2533`, projected at `src/easyicu/webserver/pi_copilot/workflow.py:645`. Renderer `src/easyicu/webserver/static/js/screens-guided-pi-outcome-scope.js:37`, mounted by `screens-guided-pi-confirmation.js:1114`.
- Forward action enters `screens-guided-pi-events.js:610` and `screens-guided-pi-plan-actions.js:1104`. The outcome route at `src/easyicu/webserver/routes/pi_copilot.py:1436` checks session and study revision in `pi_copilot/service.py:4213`.
- First-parent bisect reproduced the option-only card at both `7c9bff9eb` and `941c00217`. Extended to `ff067d1bc0` (good). First bad `6f9116de4b2` (C19) emitted only `scope_options` at its `plan_decisions.py:2479`. Its compiler rejected a bare confirm at :2518. `f78094f9deb` first rendered only the option buttons at its `screens-guided-pi-outcome-scope.js:37`. The probe used an ambiguous synthetic marker question and the deterministic host projection.

## Changes
- `plan_decisions.py` and `research_launch_scientific.py` recommend in-hospital death, then ICU death from the bound capability record. Verified export metadata narrows database capability. The card shows the localized reason, alternative definitions and a typed data-selection action if it cannot recommend either episode outcome.
- The outcome renderer, plan action owner and `static/index.html` provide and load the primary confirmation control. The click names the recommendation it displayed, and a successful save continues through the existing candidate-plan action.
- `study_context_update.py`, `study_contexts.py` and `demo_planning_authority.py` retain the researcher’s selected definition and basis in the revision-checked write, including for a valid signed raw Demo. `agent_pipeline_runs.py` projects the receipt into ResearchContext. `planning/endpoint_contract.py`, `planning/final_plan_shape.py` and `pipeline.py` attach the endpoint and reason to the plan.
- `study_scientific_configuration.py` and `research_pipeline_run_preparation.py` use the question’s explicit fixed horizon when it resolves the pending label.

## Failing first and mutation proof
The new Python file `test_a_mortality_scope_has_a_recommended_confirmation.py` and JS contract `guided_pi_recommended_outcome_confirmation.test.js` failed on the base with the assertions below. They pass with the fix. The JS registry follows C111. Each scratch mutation failed at the named assertion.

| Test | Removed guard | Failing assertion |
| --- | --- | --- |
| One click records the definition and basis | Plan rationale projection | `plan.rationale == expected` |
| ICU death when hospital death is unavailable | ICU fallback | `recommended_concept == "icu_death"` |
| Explicit time-bounded mortality | Question-stated horizon bypass | `outcome_confirmation is None` |
| No supported definition | Typed data-selection fallback | `forward_action == "begin_local_selection"` |
| Bound export capability | Restriction to recorded event columns | `recommended_concept == "icu_death"` |
| Confirmed raw Demo | Signed source carry-forward | `resolve_choice(saved) == source_identity` |
| JS confirmation contract | Primary button rendering, then plan continuation | Primary button present, then one click starts planning once |

## Verification
- Used `~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=short -p no:cacheprovider <file> --basetemp=$TMPDIR/bt_<file>` with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`. One file per invocation. The module graph ran with `-m ""`.
- Governance passed for `test_static_architecture_policy.py`, `test_research_agent_module_graph.py`, `test_repository_hygiene.py`, `test_arch_measure.py`, `test_package_dependency_directions.py` and `test_execution_kernel_identity.py`. `ruff check --no-cache <touched Python files>` and `git diff --check` passed.
- The owner, Copilot, source-authority and direct-import adjacent tests ran individually. The private `$TMPDIR/checks/verification.tsv` lists the result for each file. Relevant slow checks used `-m ""`.
- Ran `python tools/run_js_contracts.py <name>` for the new contract and registered contracts loading the changed owners. All passed.

- The full segmented merge-batch suite remains pending. The expanded slow runs of `test_pipeline.py` and `test_signed_trajectory_suite_end_to_end.py` each passed their first end-to-end case before interruption. The focused `test_pipeline.py -m "" -k final_plan_shape` checks passed.

## Archived corpus
- Ran offline `tools/calibrate_manuscript_replay.py --explain` at base and on the fixed working tree with the corpus copy and supplied proof root, then `--compare` against the base. The calibration invoked `tools/replay_manuscript_gates.py`. The index contains about 80 records and about 20 resolved for replay (rounded). The remainder were outside the resolvable selection.
- Both producing-tip calibrations passed. Every resolved record retained its outcome and reasons. Replay-only limitations were excluded from new-block counts.

| Replay check | Base to tip |
| --- | --- |
| Newly blocked manuscripts | None |
| Passed or draft deliveries gained or lost | None in either outcome |
| `MANUSCRIPT_REGISTERED_LABEL_LEAK` | Identical per record |
| `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE` | Identical per record |
| `MANUSCRIPT_UNVERIFIED_EVIDENCE` | Identical per record |
| `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` | Identical per record |

Private replay and mutation summaries are under `$TMPDIR`.
