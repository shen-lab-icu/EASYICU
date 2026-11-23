STATUS: DONE

## Changes

- Product commit `1afd03be62` on `s732/c114`.
- `reporting/writer_evidence.py` classifies the English grid totals, preserves subset prose, and records an error when a subset exceeds the verified total.
- `reporting/write_phase.py` sends intact oversized-subset sentences to the existing numeric audit. `reporting/manuscript_audit_repair.py` gives the section Writer the registered total and the rejected sentence.
- `reporting/manuscript_post.py` binds classified denominators to the registered count and keeps previously audited subset numerals subject to provenance checks.
- Added `tests/research_agent/reporting/test_writer_sensitivity_count_scope.py` and updated the figure legend assertion in `tests/research_agent/figures/test_robustness_figure_executor.py`.
- Kernel membership matches the base at 578. `_draft_manuscript` and `_bind_and_review_manuscript` retain their base lengths. The sealed-path diff is empty.

## Tests

Each file ran via `~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider -p c114_receipt <file> --basetemp="$TMPDIR/bt_<n>"` with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD:$TMPDIR/c114`.
Every new regression assertion failed on `f1856227d` and passed on the candidate. The base figure test failed at the legacy assertion on line 778. The authorized correction passes.

- Passed `test_writer_sensitivity_count_scope.py`, `test_independent_sensitivity_count.py`, `test_independent_sensitivity_caption.py`, and `test_robustness_figure_executor.py`.
- Passed `test_manuscript_audit_repair_integrity_receipt.py`, `test_manuscript_repair_pass.py`, `test_replay_manuscript_gates.py`, `test_execution_kernel_identity.py`, and `test_package_dependency_directions.py`.
- Adjacent reporting files also passed. The lists use filenames without the standard `test_` prefix and `.py` suffix.
  - `a_citation_does_not_shield_an_orphaned_sentence`, `a_claim_reads_by_the_names_of_its_variables`, `a_cohort_characteristics_keeps_its_own_facts`, `a_draft_without_an_owner_section_is_the_writers_failure`, `a_grouped_exposures_rules_are_stated_in_the_methods`, `a_limitation_the_plan_review_left_is_stated`, `a_line_under_repair_does_not_state_a_claim`, `a_manuscript_repair_tells_the_writer_what_to_fix`, `a_manuscript_states_the_population_it_analyzed`, `a_manuscript_states_the_stays_each_criterion_excluded`, `a_misspelled_evidence_id_keeps_the_draft_repair`, `a_number_binds_only_to_the_fact_it_names`, `a_number_binds_only_when_its_words_name_the_fact`, `a_prediction_comparison_is_reported_from_its_verified_table`
  - `a_prepared_context_states_its_definitions`, `a_ratio_label_reads_only_its_own_numbers`, `a_recorded_fact_carries_its_claim_only_for_the_bytes_it_names`, `a_repair_claim_already_stated_is_dropped`, `a_restored_conclusion_states_every_primary_estimate`, `a_writer_failure_is_not_a_projection_error`, `a_writer_failure_is_reported_as_its_own_cause`, `a_writer_transport_failure_names_its_stop`, `an_owner_states_the_design_it_executed`, `an_owner_target_is_found_in_any_case`, `association_manuscript_reporting_contract`, `audit_markup_has_one_definition`, `blocked_manuscript_analysis_artifacts`, `c100_reader_hygiene`
  - `c11_reader_presentation`, `c11_reader_rendering_regressions`, `c31_manuscript_delivery`, `c38_reader_label_surfaces`, `c42_prediction_evidence_refill`, `c72_prediction_metric_citation`, `c80_writer_budget_fallback`, `c87_prediction_metric_ownership`, `c93_stale_citation_authority`, `causal_delivery_gate`, `claim_placement_follows_plan_roles`, `cohort_and_diagnostic_facts_c68`, `delivered_manuscript_population_and_claims`, `descriptive_interval_limitations`
  - `descriptive_prose_revision`, `descriptive_question_coverage`, `descriptive_report_fact_reader_coordinates`, `descriptive_report_facts`, `editorial_critique_delivery`, `first_observed_local_report`, `host_manuscript_numeric_authority`, `landmark_writer_method_receipt`, `late_local_report_joint`, `layout_only_figure_qa_write_phase_delivery`, `manuscript_baseline_coverage`, `manuscript_bibliographic_years`, `manuscript_covariate_aliases`, `manuscript_definition_numerics`
  - `manuscript_editorial_draft_delivery`, `manuscript_host_model_rosters`, `manuscript_method_facts`, `manuscript_primary_aims_and_timing`, `manuscript_quality`, `manuscript_registered_sentence_integrity`, `manuscript_required_section_refill`, `manuscript_sentence_context`, `manuscript_tables`, `manuscript_truncation_and_baseline_host_fill`, `novelty_packet_registration`, `numeric_trailing_placeholders`, `p_value_reporting`, `plan_owned_manuscript_results`
  - `post_binding_writer_recovery`, `prediction_manuscript_reporting`, `publication_authority_limitations`, `publication_small_cells_are_listed_for_review`, `record_and_target_checklists`, `recorded_definition_host_repair`, `registered_demo_manuscript_source`, `registered_report_inputs`, `registered_writer_fallback_delivery`, `replay_current_tip_repairs`, `replay_gate_code_diff`, `replay_offline_repair_diagnostics`, `replay_protected_cohort_proofs`, `replay_registered_aggregates`
  - `replay_saved_writer_scaffold`, `reporting_package_boundary`, `reporting_write_phase_boundary`, `required_section_open_items`, `results_calls_each_declared_reader_table`, `review_number_binding_receipt`, `study_population_occurrence_report_facts`, `the_owning_step_is_cited_beside_the_writers_own`, `the_rmst_horizon_reads_as_methods_states_it`, `the_survival_suite_states_its_landmark_cohort`, `the_survival_suite_states_the_design_it_executed`, `u14_descriptive_manuscript_audit_and_repair`, `u31_manuscript_host_convergence`, `u32_pdf_language_and_source_name`
  - `u33_manuscript_completeness_and_dedup`, `u40_host_convergence_and_claim_feedback`, `wilson_primary_report_facts`, `writer_authority_stop_after_refill`, `writer_digest_panel_block`, `writer_digest_v2`, `writer_egress_small_cell`, `writer_evidence_repair_fallback`, `writer_failure_recovery`, `writer_hallucination_blocked_in_strict`, `writer_literature_citation_wrappers`, `writer_prompt_budget_recovery`, `writer_section_size_receipts`, `writer_step_placeholder_repair`
- Passed with skips or deselections `bibtex`, `pdf_render`, `the_binder_reads_the_citation_the_writer_wrote`.
- The private command and result receipts are `$TMPDIR/c114/tests.tsv`, `recheck.tsv`, and `last-tests.tsv`. The full segmented suite remains a merge-batch check.

## Scratch mutation proof

Each mutation ran in an isolated source copy. Lines refer to the new reporting test file unless otherwise specified. All parameters of each listed test failed.

| Line | Assertion | Guard removed | Mutation result |
| --- | --- | --- | --- |
| 55 | Subset text, findings, and count registration | Bypass classification and treat matched counts as grid totals | Failed |
| 79 | Explicit totals are corrected, warned, and bound | Remove design and total-marker recognition | Failed |
| 105 | Partitive changes only the denominator and is idempotent | Remove partitive denominator recognition | Failed |
| 121 | Equal subset numeral remains untraced by the denominator | Permit subset numerals to bind to the registered grid total | Failed |
| 161 | Oversized subset remains intact and receives scoped repair | Disable the oversized-subset check | Failed |
| 161 | Repair instruction contains the registered total | Remove the total from the existing instruction formatter | Failed |
| 177 | Invalid partitive remains intact through Writer preflight | Disable deferral of the rejected sentence to section repair | Failed |
| 189 | Chinese manuscript keeps the technical gloss | Remove the language guard | Failed |
| Figure test 781 | Caption total follows independent rows | Use the full row count in the caption | Failed |

## Offline corpus replay

Ran `tools/replay_manuscript_gates.py --corpus <resolved archived manifest> --scratch <private scratch> --output <private JSON>` on both tips. Ran `tools/replay_gate_code_diff.py --replay f1856227d base <base JSON> --replay 1afd03be62 C114 <candidate JSON>`.
The resolved manifest `codex_98/c98_corpus_all.json` covers the archive index. Every manuscript retained its outcome, deliveries held steady, and the code-diff table had no rows. Counts are rounded and small cells suppressed.

| Outcome | Base | Candidate |
| --- | --- | --- |
| Coverage | 80 | 80 |
| Passed | suppressed | suppressed |
| Watermarked draft | suppressed | suppressed |
| Blocked | 80 | 80 |
| New blocking codes | — | None |
| Newly blocked manuscripts | — | None |
