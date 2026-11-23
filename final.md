STATUS: DONE

## Owner map and behavior

- `target_trial_proposal.py` resolves the draft for `target_trial_card.py`. It keeps the named treatment and contrast when the registry and question resolve them. Exact capture gaps, unresolved contrasts, indications, control choices and other protocol requirements stay open.
- Timing defaults use ICU admission plus the earliest supported landmark (1 h after ICU admission) and a 6 h initiation window. The card shows both values. Eligibility requires the indication before time zero, survival and ICU presence at time zero, and no prior recorded treatment start.
- The draft checks endpoint and follow-up concepts against the registered package inventory or database capability catalog. It explicitly offers a supported fixed-horizon all-cause outcome when the question names a care-setting outcome. That choice changes the estimand.
- The default adjustment roster uses available admission demographics with dictionary-defined baseline provenance. The method row identifies the host's clone–censor–weight estimator, shows the requested weighting or matching options when present, and labels the change. The draft describes the supported diagnostics and sensitivity analyses.
- `screens-guided-pi-target-trial.js` displays the values, bases and pending decisions. The primary action sends the displayed partial draft in a visible user turn with an empty grant list. A complete draft uses the existing revision-and-digest-checked compile endpoint. `target_trial_setup.py` keeps a user confirmation event bound to that revision and digest in the compile job record.
- The compiled-trial approval remains a separate click with the existing `confirm_all_on_approval` and tick contract. The lead's JS owners require zero follow-up edits.

## Regression evidence

`tests/webserver/copilot/test_target_trial_clarification_forward.py` failed on the base and passed with the patch. Each scratch mutation produced the indicated failure again.

| Test | Base failure | Removed guard and failing assertion |
|---|---|---|
| `test_partial_draft_names_estimand_change_and_remaining_choices` | Partial draft lacked a forward action | Removed the backend continuation flag. “A typed partial proposal must offer a user action” failed. |
| `test_compilation_records_confirmation_for_the_selected_statement` | Resolved draft stayed in clarification | Removed the persisted user confirmation event. “Only the selected proposal should acquire a user confirmation record” failed. |
| `test_clarification_button_uses_the_existing_user_action` | Clarification primary action stayed disabled | Removed the JS continuation branch. “The clarification primary action must be enabled” failed. |

## Checks

Each Python file ran separately with the requested interpreter and `PYTHONPATH` using `-m pytest <file> --basetemp="$TMPDIR/bt_<n>" -p no:cacheprovider -q`. The module graph ran with `-m ""`.

- PASS for the new contract, `test_pi_copilot_trial_proposal.py`, and target-trial files under `tests/webserver` and `tests/research_agent` (including their subdirectories).
- PASS for `test_webserver_static_routes.py`, `test_guided_project_root.py`, `test_webserver_route_contracts.py`, `test_hosted_write_owners.py`, `test_research_capability_scope.py`, and `test_stop_next_actions.py`.
- PASS for `test_a_run_compiles_the_trial_its_card_compiled.py`, `test_a_causal_question_records_its_design_before_planning.py`, and `test_a_causal_study_on_a_database_without_trials_is_told_first.py`.
- PASS for `test_a_causal_study_plans_once_its_trial_is_approved.py`, `test_an_unapprovable_card_always_offers_a_forward_step.py`, `test_pi_copilot_static.py`, `test_pi_copilot_tool_catalog.py` (existing skip), and `test_every_source_path_consumer_is_classified.py`.
- PASS for `test_static_architecture_policy.py`, `test_research_agent_module_graph.py`, `test_repository_hygiene.py`, `test_package_dependency_directions.py`, and `test_execution_kernel_identity.py`.
- PASS for all `tests/research_agent/reporting/test_manuscript_*.py` smoke files. The manuscript gates are untouched, so corpus replay was outside scope.
- PASS for `python tools/run_js_contracts.py <name>` with `guided_pi_inline_decisions`, `guided_pi_decision_records`, `guided_pi_study_readings`, `guided_pi_audit_recovery_choices`, `guided_pi_plan_card_forward_actions`, `guided_pi_non_executable_proposal`, and `guided_gate_state`.
- PASS for Ruff on touched Python files and `git diff --check`. No configured worktree server was available for `tools/audit_web_popovers.py` and `tools/audit_web_fit.py`. The full segmented suite is a merge-batch check and was outside this unit's pytest scope.
