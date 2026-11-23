STATUS: DONE

## Root cause and change

- The archive records a cohort validation error at `artifacts/m3g6rc3i/diagnostics/research_pipeline_review_resume_failure.json:16` and the manuscript reader as its source at line 28. The archived population spec (`progressive_plan_foundation.json:10`) validated and compiled using the saved metadata, preserving the selected policy shown at `artifacts/m3g6rc3i/agent_plan.json:10`. Parsing the approved payload without its cohort scope reproduced the archived exception digest exactly. The rejected field was the predicate's run-scoped `concept_id` (`planning/cohort_contract.py:441`), reported at `cohort` by `schema.py:2402`.
- `reporting/registered_plan_sources.py:50` and `reporting/manuscript_method_facts.py:464` now use the approved envelope's scoped reader (`authority/plan_lifecycle.py:413`) for typed manuscript facts and retain the original registered payload for source coordinates. The archived approval then produced registered method facts.
- `orchestration/workflow.py:1054` preserves the original pause on a typed validation stop while preparing an approved execution input. The same approval can retry before Execute begins. The existing web diagnostic projects the validation type and resumability (`agent_pipeline_runs.py:1283`, `agent_review_recovery.py:160`). Failures after execution starts follow the existing phase rules. Primary-aim disposition belongs to C81.

## Failing-first and scratch mutation proof

| New test or parameter | Baseline and mutation failure | Guard removed | Fixed |
| --- | --- | --- | --- |
| `test_reviewed_policy_round_trips_into_registered_manuscript_facts[complete_case-exclude]` | Registered plan reader rejected the approved cohort, `test_reviewed_population_policy_round_trip.py:89` | Scoped approved-plan read | Pass |
| `test_reviewed_policy_round_trips_into_registered_manuscript_facts[treat_as_not_met-retain]` | Same rejection and assertion | Scoped approved-plan read | Pass |
| `test_reviewed_policy_round_trips_into_registered_manuscript_facts[stop-stop]` | Same rejection and assertion | Scoped approved-plan read | Pass |
| `test_approved_cohort_validation_stops_before_execution_and_can_resume` | `assert workflow.state == "paused"` observed `failed`, `test_approved_population_validation_resume.py:75` | Approved-input validation keeps the review paused | Pass |

## Offline corpus replay

`tools/calibrate_manuscript_replay.py --corpus artifacts/corpus/corpus.json --proof-root "$HOME/workspace/claude-ws/_data/v6_97f508c6/s732h2/tmp_c50cal/proofs" --scratch "$TMPDIR/c88-replay" --explain --diagnostics artifacts/corpus/<phase>-diagnostics.json --output artifacts/corpus/<phase>-calibrated.json` ran before and after, with `--compare artifacts/corpus/before-calibrated.json` on the after run. Calibration invoked `tools/replay_manuscript_gates.py` offline.

| Coverage and outcome | Before | After |
| --- | ---: | ---: |
| Attributed archives selected by calibration, from the 83-record input | 17 | 17 |
| Blocked | 17 | 17 |
| Passed or draft with open items | 0 | 0 |
| Replay requiring LLM | 0 | 0 |

Newly blocked, newly passed, newly draft, and changed reasons were all zero. No record changed outcome. The replay comparison covers only archives attributable under the calibration selector.
Per-record counts for `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE`, and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` are in `artifacts/corpus/record_comparison.json`, by replay order. Each count was identical before and after.

Per-record before → after counts, grouped by identical counts. Ordinals follow the sorted replay reports. Counts use detailed findings where available and also account for the blocking reasons.

| Replay ordinals | Registered label leak | Primary result coverage incomplete | Unverified evidence | Method record contradiction |
| --- | --- | --- | --- | --- |
| 1, 6, 7, 10, 16, 17 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| 2, 4, 8 | 0 → 0 | 0 → 0 | 1 → 1 | 0 → 0 |
| 3, 11, 12 | 1 → 1 | 0 → 0 | 0 → 0 | 0 → 0 |
| 5, 9, 13, 14, 15 | 1 → 1 | 1 → 1 | 0 → 0 | 0 → 0 |

## Verification

Each pytest invocation used `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest <file> --basetemp="$TMPDIR/bt_<n>" -q -p no:cacheprovider`. The module-graph check and slow-only integration files used `-m ""`. Scratch mutation used the mutated source tree with `--noconftest --import-mode=importlib`.

- PASS new owner files `test_reviewed_population_policy_round_trip.py` and `test_approved_population_validation_resume.py`. PASS planning/Copilot `test_a_population_spec_compiles_to_the_cohort_it_states.py`, `test_c71_plan_review_choices.py`, and web `test_an_approved_run_that_fails_is_recorded_as_failed.py`.
- PASS governance `test_static_architecture_policy.py`, `test_research_agent_module_graph.py`, `test_repository_hygiene.py`, `test_arch_measure.py`, `test_package_dependency_directions.py`, and `test_execution_kernel_identity.py`.
- PASS workflow/core/integration `test_workflow.py`, `test_human_review_state_drift.py`, `test_deferred_review_handoff.py`, `test_durable_human_review_checkpoint.py`, `test_pipeline_authority_regressions.py`, `test_pipeline_instance_lifecycle.py`, `test_review_resume_and_egress_authority.py`, `test_review_resume_measurement_companion.py`, and `test_a_run_plans_on_the_exposure_groups_its_study_formed.py`.
- PASS adjacent reporting `test_a_grouped_exposures_rules_are_stated_in_the_methods.py`, `test_a_limitation_the_plan_review_left_is_stated.py`, `test_a_prediction_comparison_is_reported_from_its_verified_table.py`, `test_a_prepared_context_states_its_definitions.py`, `test_association_manuscript_reporting_contract.py`, `test_delivered_manuscript_population_and_claims.py`, `test_descriptive_interval_limitations.py`, `test_descriptive_prose_revision.py`, `test_manuscript_method_facts.py`, `test_publication_authority_limitations.py`, `test_recorded_definition_host_repair.py`, and `test_u40_host_convergence_and_claim_feedback.py`.
- PASS ruff on all touched Python files and `git diff --cached --check`. The archived plan was reproduced offline. Live execution and the full segmented merge suite are outside this unit's verification.
