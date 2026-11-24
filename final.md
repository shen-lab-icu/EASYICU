STATUS: DONE

## Root cause

- `59a47af3439` (U34) introduced the answerability regression. Its `src/easyicu/research_agent/planning/adjustment_authority.py:478` calls the new menu, and `src/easyicu/research_agent/planning/confounder_menu.py:447` eagerly reads the feature window. The unchanged provider test passes on its parent and fails on U34. The same transition occurs at its first-parent integration, `b397d7f076a`. The later `91f95e9afc8` moves the delegation into `src/easyicu/research_agent/planning/adjustment_context.py:109`.
- The latent inference defect starts at `1c9ddfd9b05`, where the parser begins emitting `unresolved` (`src/easyicu/research_agent/research_context/temporal_semantics.py:985`). On the unit base, `src/easyicu/research_agent/gates/data_answerability.py:29` asks adjustment authority for covariates. Its materialization reader reinfers the question (`src/easyicu/research_agent/research_context/materialization_window.py:184`) and passes the constraint’s anchor into `TimeWindow` (`src/easyicu/research_agent/research_context/temporal_semantics.py:1088`). `src/easyicu/research_agent/schema.py:267` allows only concrete anchors. A direct inference probe passes on `1c9ddfd9b05^` and raises on `1c9ddfd9b05`.

## Changes

- `src/easyicu/research_agent/research_context/temporal_semantics.py:1086` preserves the unresolved constraint and skips constructing its canonical window.
- `src/easyicu/research_agent/research_context/materialization_window.py:189` and `:209` return no bound window for an unresolved origin read from legacy wording or a saved constraint. Resolved ICU bounds keep their prior value.
- New `tests/research_agent/core/test_unresolved_feature_window_origin.py` covers the saved constraint and legacy inference. The unchanged provider test reaches `unresolved_clinical_origin_vs_icu_materialization`, checks the blocked blueprint note, and passes the ICU-admission control.

## Failing first and S2015

| Test | Base result | Guard removed in scratch | Mutant result |
|---|---|---|---|
| `test_unresolved_care_unit_origin_blocks_icu_materialization_only` (unchanged) | `TimeWindow.anchor` validation error | Existing test | Passes with fix |
| `test_recorded_unresolved_origin_has_no_bound_feature_window` | Expected `None`, got the 12.0-hour bound | Saved unresolved constraint check | Fails `bound_feature_window_end_hours(unresolved) is None` at test line 46 |
| `test_legacy_unresolved_origin_has_no_bound_feature_window` | `TimeWindow.anchor` validation error | Legacy inferred-constraint check | Fails the same assertion at test line 55, with the 12.0-hour bound |
| `test_legacy_unresolved_origin_has_no_bound_feature_window` | `TimeWindow.anchor` validation error | Unresolved guard on `TimeWindow` construction | Fails at test line 55 with `TimeWindow.anchor` validation error |

Both new tests pass with all guards present. Their resolved controls returned the same synthetic bound on the base.

## Test commands and results

One file per `~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=short -p no:cacheprovider --basetemp="$TMPDIR/bt_${file##*/}" "$file"`, with the prescribed `PYTHONPATH`. The module graph also used `-m ""`.

- `tests/governance/` passed — `test_arch_measure.py`, `test_repository_hygiene.py`, `test_research_agent_module_graph.py`, `test_static_architecture_policy.py`.
- `tests/research_agent/authority/` passed — `test_adjustment_authority.py`, `test_execution_kernel_identity.py`.
- `tests/research_agent/core/` passed — `test_a_predicate_reads_only_the_window_its_column_was_summarized_over.py`, `test_an_onset_is_read_over_a_window_of_its_own.py`, `test_an_outcome_module_concept_is_read_at_stay_level.py`, `test_an_unmeasured_summary_is_not_an_analysis_variable.py`, `test_catalog_only_context_metadata.py`, `test_legacy_materialization_window_binding.py`, `test_package_dependency_directions.py`, `test_temporal_semantics.py`, `test_unresolved_feature_window_origin.py`.
- `tests/research_agent/gates/` passed — `test_data_answerability_gate.py`.
- `tests/research_agent/planning/` passed — `test_a_declared_window_is_not_the_outer_window.py`, `test_a_measured_trajectory_class_question_plans_on_metadata.py`, `test_a_plans_own_population_is_decided_by_time_zero.py`, `test_a_post_baseline_exposure_reads_the_hosts_window.py`, `test_a_proposed_survival_design_times_covariates_to_its_landmark.py`, `test_a_question_states_the_event_its_time_zero_counts_from.py`, `test_a_study_without_an_exposure_keeps_its_time_zero.py`, `test_a_trajectory_keeps_the_window_its_question_states.py`, `test_a_window_the_builder_synthesized_binds_nothing.py`, `test_an_event_that_qualifies_the_study_is_no_time_zero.py`, `test_covariate_operationalization_omission_review.py`, `test_family_spec_planner.py`, `test_landmark_stated_adjustment.py`, `test_progressive_bound_adjustment_roster.py`, `test_u34_association_confounder_menu.py`, `test_unstated_adjustment_is_family_owned.py`.
- `tests/research_agent/providers/` passed — `test_candidate_outcome_literature.py`.
- `tests/research_agent/reporting/` passed — `test_a_limitation_the_plan_review_left_is_stated.py`.
- `tests/webserver/copilot/` passed — `test_conversation_survival_stop_uses_run_coordinates.py`.
- `tests/webserver/` passed — `test_association_study_carries_optional_icu_stay_length.py`, `test_baseline_grouped_runtime_sealing.py`, `test_s732c32_family_adjustment_operationalization.py`, `test_unset_family_launch_carries_optional_icu_stay_length.py`, `test_web_agent_contract_delivery.py`.

`~/easyicu_dev9/venv311/bin/ruff check --no-cache src/easyicu/research_agent/research_context/{materialization_window,temporal_semantics}.py tests/research_agent/core/test_unresolved_feature_window_origin.py` passed. The kernel membership comparison verified the same 578 paths. Pytest coverage is the requested unit scope.

## S2023 offline replay

Both tools used the prescribed Python, `--corpus` pointing to the private `artifacts/corpus/corpus.json` copy, `--proof-root "$HOME/workspace/claude-ws/_data/v6_97f508c6/s732h2/tmp_c50cal/proofs"`, `--scratch "$TMPDIR"`, and `--explain`.

- `tools/replay_manuscript_gates.py --output "$TMPDIR/c162-replay-base.json"`, then `--output "$TMPDIR/c162-replay-after.json" --compare "$TMPDIR/c162-replay-base.json"`.
- `tools/calibrate_manuscript_replay.py --output "$TMPDIR/c162-calibrated-base.json" --diagnostics "$TMPDIR/c162-calibration-base-diagnostics.json"`, then `--output "$TMPDIR/c162-calibrated-after.json" --diagnostics "$TMPDIR/c162-calibration-after-diagnostics.json" --compare "$TMPDIR/c162-calibrated-base.json"`.

| Measure | Result versus base |
|---|---|
| Resolvable archives | About 20, rounded. Coverage is limited to the corpus entries with attributable archives selected by `tools/replay_manuscript_gates.py:1497`. `replay_llm_call_required` is a coverage limit. |
| Newly blocked, newly delivered, newly watermarked draft, lost deliveries | 0 each. Every selected record kept its outcome. |
| `MANUSCRIPT_REGISTERED_LABEL_LEAK` | Same count for every record. |
| `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE` | Same count for every record. |
| `MANUSCRIPT_UNVERIFIED_EVIDENCE` | Same count for every record. |
| `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` | Same count for every record. |

Counts include blocking reasons and model-repair codes. Audit-attempt occurrences also show no increase. The exact coverage and per-record counts are in private `$TMPDIR/c162-replay-summary.json` and `$TMPDIR/c162-replay-record-comparison.json`. Direct and calibrated replays agree.
