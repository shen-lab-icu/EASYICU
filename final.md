STATUS: STOP adjacent caption assertion requires authorization

## Changes

- `execution/runners/robustness_figure_executor.py` and `figures/robustness.py` share the role filter. The renderer labels primary contrast estimates as references, retains the restatement label, and omits the count when the grid has no independent rows.
- `reporting/robustness_consistency.py` and `reporting/writer_evidence.py` use the same row rule for the total and report fit status separately.
- `reporting/write_phase.py` and `reporting/manuscript_post.py` repair explicit English Writer totals in Abstract, Methods and Results. The existing numeric-auditor warning records the mismatch. The corrected count binds to the verified originating rows.
- Kernel membership is 578. The two figure files above are the only kernel members changed. Both constrained write-phase functions retain their base line counts. Sealed paths are untouched.

## Tests and mutation proof

Every new test failed against `deea0d728` and passed on the candidate. Each mutation ran independently with an altered product source copied to private scratch.

| Test and failing assertion | Guard removed | Result |
| --- | --- | --- |
| `test_independent_sensitivity_caption.py:44` mixed-grid total | Primary-axis and restatement exclusions from the count | Failed |
| `test_independent_sensitivity_caption.py:45` reference label | Primary reference annotation in the specification table | Failed |
| `test_independent_sensitivity_caption.py:52` no count | Zero-count caption omission | Failed |
| `test_independent_sensitivity_count.py:38` host summary total | Independent-row filter in consistency reporting | Failed |
| `test_independent_sensitivity_count.py:62` Writer fact total | Separate independent denominator in the executed digest | Failed |
| `test_independent_sensitivity_count.py:89` Writer text repair | Repair using the registered count before adjudication | Failed |
| `test_independent_sensitivity_count.py:95` citation binds the correct fact | Binding the count to its registered numeric field | Failed |

Each pytest invocation used `~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider <one file> --basetemp="$TMPDIR/bt_<n>"` with the requested `PYTHONPATH`. The new files are `tests/research_agent/figures/test_independent_sensitivity_caption.py` and `tests/research_agent/reporting/test_independent_sensitivity_count.py`. The per-file statuses and log paths are in the private receipt `$TMPDIR/c112-adjacent/results.tsv`.

### Adjacent results

Directory prefixes are relative to `tests/research_agent/`. The standard `test_` prefix and `.py` suffix are implicit.
- authority/ (pass) `execution_kernel_identity`
- figures/ (pass) `c16_reader_figure_layout`, `other_executors_long_label_visual_qa`, `robustness_figure_reads_its_own_producers_grid`, `robustness_specification_display_labels`, `u39_forest_axis_limits`
- figures/ (pass with skips or deselections) `robustness_figure_evidences_every_parent_it_reads`
- reporting/ (pass) `a_citation_does_not_shield_an_orphaned_sentence`, `a_claim_reads_by_the_names_of_its_variables`, `a_cohort_characteristics_keeps_its_own_facts`, `a_draft_without_an_owner_section_is_the_writers_failure`, `a_grouped_exposures_rules_are_stated_in_the_methods`, `a_limitation_the_plan_review_left_is_stated`, `a_line_under_repair_does_not_state_a_claim`, `a_manuscript_repair_tells_the_writer_what_to_fix`, `a_manuscript_states_the_population_it_analyzed`
- reporting/ (pass) `a_manuscript_states_the_stays_each_criterion_excluded`, `a_misspelled_evidence_id_keeps_the_draft_repair`, `a_number_binds_only_to_the_fact_it_names`, `a_number_binds_only_when_its_words_name_the_fact`, `a_prediction_comparison_is_reported_from_its_verified_table`, `a_prepared_context_states_its_definitions`, `a_ratio_label_reads_only_its_own_numbers`, `a_recorded_fact_carries_its_claim_only_for_the_bytes_it_names`, `a_repair_claim_already_stated_is_dropped`
- reporting/ (pass) `a_restored_conclusion_states_every_primary_estimate`, `a_robustness_panel_reads_each_variant_against_the_primary`, `a_writer_failure_is_not_a_projection_error`, `a_writer_failure_is_reported_as_its_own_cause`, `a_writer_transport_failure_names_its_stop`, `an_owner_states_the_design_it_executed`, `an_owner_target_is_found_in_any_case`, `association_manuscript_reporting_contract`, `audit_markup_has_one_definition`
- reporting/ (pass) `blocked_manuscript_analysis_artifacts`, `c11_reader_presentation`, `c31_manuscript_delivery`, `c38_reader_label_surfaces`, `c42_prediction_evidence_refill`, `c72_prediction_metric_citation`, `c80_writer_budget_fallback`, `c87_prediction_metric_ownership`, `c93_stale_citation_authority`
- reporting/ (pass) `causal_delivery_gate`, `claim_placement_follows_plan_roles`, `delivered_manuscript_population_and_claims`, `descriptive_interval_limitations`, `descriptive_prose_revision`, `descriptive_question_coverage`, `descriptive_report_fact_reader_coordinates`, `descriptive_report_facts`, `editorial_critique_delivery`
- reporting/ (pass) `first_observed_local_report`, `host_manuscript_numeric_authority`, `landmark_writer_method_receipt`, `late_local_report_joint`, `layout_only_figure_qa_write_phase_delivery`, `manuscript_audit_repair_integrity_receipt`, `manuscript_baseline_coverage`, `manuscript_bibliographic_years`, `manuscript_definition_numerics`
- reporting/ (pass) `manuscript_editorial_draft_delivery`, `manuscript_host_model_rosters`, `manuscript_method_facts`, `manuscript_primary_aims_and_timing`, `manuscript_quality`, `manuscript_registered_sentence_integrity`, `manuscript_repair_pass`, `manuscript_required_section_refill`, `manuscript_sentence_context`
- reporting/ (pass) `manuscript_tables`, `manuscript_truncation_and_baseline_host_fill`, `novelty_packet_registration`, `numeric_trailing_placeholders`, `p_value_reporting`, `plan_owned_manuscript_results`, `post_binding_writer_recovery`, `prediction_manuscript_reporting`, `publication_authority_limitations`
- reporting/ (pass) `publication_small_cells_are_listed_for_review`, `record_and_target_checklists`, `recorded_definition_host_repair`, `registered_demo_manuscript_source`, `registered_report_inputs`, `registered_writer_fallback_delivery`, `replay_current_tip_repairs`, `replay_manuscript_gates`, `replay_offline_repair_diagnostics`
- reporting/ (pass) `replay_protected_cohort_proofs`, `replay_registered_aggregates`, `replay_saved_writer_scaffold`, `reporting_write_phase_boundary`, `required_section_open_items`, `results_calls_each_declared_reader_table`, `review_number_binding_receipt`, `study_population_occurrence_report_facts`, `the_owning_step_is_cited_beside_the_writers_own`
- reporting/ (pass) `the_rmst_horizon_reads_as_methods_states_it`, `the_survival_suite_states_its_landmark_cohort`, `the_survival_suite_states_the_design_it_executed`, `u14_descriptive_manuscript_audit_and_repair`, `u31_manuscript_host_convergence`, `u32_pdf_language_and_source_name`, `u33_manuscript_completeness_and_dedup`, `u40_host_convergence_and_claim_feedback`, `wilson_primary_report_facts`
- reporting/ (pass) `writer_authority_stop_after_refill`, `writer_digest_panel_block`, `writer_digest_v2`, `writer_egress_small_cell`, `writer_evidence_repair_fallback`, `writer_failure_recovery`, `writer_hallucination_blocked_in_strict`, `writer_literature_citation_wrappers`, `writer_prompt_budget_recovery`
- reporting/ (pass) `writer_section_size_receipts`, `writer_step_placeholder_repair`, `replay_manuscript_gates`, `replay_gate_code_diff`
- reporting/ (pass with skips or deselections) `bibtex`, `pdf_render`, `the_binder_reads_the_citation_the_writer_wrote`
- `tests/research_agent/figures/test_robustness_figure_executor.py:778` fails only at the legacy caption-total assertion. It expects the full row count under the old wording. The corrected assertion passes in scratch. The tracked assertion needs authorization under the new-test-files-only rule.

## Offline corpus replay

Ran `tools/replay_manuscript_gates.py --corpus <archived manifest> --scratch "$TMPDIR" --output <private replay JSON>` on the base and candidate. Ran `tools/replay_gate_code_diff.py --replay deea0d728 base <base JSON> --replay ab410f64f31 C112 <candidate JSON>`.

| Coverage | New blocking codes | Newly blocked manuscripts | Passed | Watermarked draft | Blocked |
| --- | --- | --- | --- | --- | --- |
| All 83 records on both tips | None | None | Suppressed on both | Suppressed on both | 80 on both (rounded) |

Per-record delivery and blocked outcomes were identical. The code-diff table had no rows.

The full segmented suite is a merge-batch check. Unit verification followed the one-file command scope.
