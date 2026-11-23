STATUS: STOP M2 g6 rejected Writer sentence absent from the supplied artifacts

## M2 g6 evidence

- The stop is after the Writer returns prose. The raw registered-sentence audit runs at `reporting/write_phase.py:2153`, before the scaffold checkpoint at `reporting/write_phase.py:2384`. It compares prose against verified study coordinates and can raise before the first repair attempt.
- In `artifacts/m2g6`, the pipeline `manuscript_audit_repair.json:5` records the contradiction code and `manuscript_scaffold_bound.md:7` repeats it. The outer `manuscript_draft.json:3` has an empty preview. The supplied files have no rejected Writer sentence or bound body.
- The registered question asks for in-hospital mortality prediction using the first 24 ICU hours (`question_requirements.json:567`). The packet is for a prediction model (`manuscript_packet.json:4`), the plan endpoint is binary with no endpoint time origin (`analysis_plan.json:1369`), and the context separately specifies a feature-materialization window from 0 to 24 hours after ICU admission (`research_context.json:18443`). The outer cohort summary agrees on the window length (`cohort_summary.json:6`). The plan review did not assess rendered outputs (`scientific_plan_review.json:5`).
- The registered records supply the authority side of the comparison. The missing prose prevents identifying the coordinate that fired or classifying the historical stop as a true contradiction or a false positive. A comparison-policy change would require the original sentence or a new replay that reproduces the same stop.

## Changes and receipt contract

- `reporting/manuscript_method_facts.py` and `reporting/manuscript_finding_classes.py` carry the compared coordinate, claimed value, registered values, and verified record kind, ID, and field. The contradiction classifier still rejects conflicting registered statements under STRICT.
- `reporting/manuscript_audit_repair.py`, `reporting/manuscript_draft_delivery.py`, and `reporting/write_phase.py` retain attempt history and write per-finding diagnostics, including section, sentence index when present, an excerpt capped at 300 characters, and leaked codes when present. The forward action identifies the record field or leaked code.
- `reporting/manuscript_state.py` stores the exact rejected candidate with a SHA-256 digest. Bound candidates use `manuscript_scaffold_bound.blocked.md`. Pre-binding candidates use `manuscript_scaffold.blocked.md` with the Writer-scaffold stage. The receipt marks the body non-deliverable. The pipeline still writes the canonical blocked placeholder, clears the manuscript reader preview, and withholds export.
- `tools/replay_manuscript_gates.py` includes typed findings in the private `--explain` report. No JS changes were needed for the receipt or the existing forward-action field.

## Failing-first and S2015

- New file `test_manuscript_audit_repair_integrity_receipt.py` passed on the final product. On the base product, the early-stop test failed on missing `attempts` and the label-stop test failed on missing `findings` (private `c69-801.log`).
- `test_early_contradictions_name_each_sentence_and_plan_record` failed with the registered-record handoff removed from the coordinate owner. The assertion requiring `analysis_plan` in `forward_action` failed (private `c69-802.log`).
- `test_bound_label_leak_preserves_attempts_and_quarantines_audited_body` failed with the reader-label finding handoff removed from the delivery stop. The assertion reading `leaked_codes` failed (private `c69-803.log`).

## Archived replay

- Ran `tools/calibrate_manuscript_replay.py --explain --compare replay_baseline.json` before and after, using `artifacts/corpus/corpus.json`, the supplied proof root, and private `--output` and `--diagnostics` paths. Both producing-tip calibrations passed.
- The final and base-tip replays matched for every outcome and blocking reason. The newly blocked list against the checked-in baseline was empty and deliveries did not decrease. No corpus replay produced a contradiction with a sentence and registered record. M2 g6 had no retained Writer body to replay. Private reports are `c69-replay-before.json` and `c69-replay-final.json`.

## Test commands and results

- Ran each file with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=short --basetemp=$TMPDIR/bt_<n> <file>`. The module graph used `-m ""`. The post-binding recovery file ran as disjoint node selections of that file.
- Ruff `check --no-cache` passed on every touched Python file. `git diff --check` passed. Verification covered the unit and adjacent files, with no full segmented suite run.
- Governance and boundaries passed: `tests/governance/test_arch_measure.py`, `tests/governance/test_repository_hygiene.py`, `tests/governance/test_research_agent_module_graph.py`, `tests/governance/test_static_architecture_policy.py`, `tests/research_agent/authority/test_execution_kernel_identity.py`, `tests/research_agent/core/test_package_dependency_directions.py`.
- Reporting tests passed under the configured marker selection. Below are the filenames under `tests/research_agent/reporting/`. Private per-file results are in `c69-verified-test-matrix.tsv`.
  - `test_a_draft_without_an_owner_section_is_the_writers_failure.py`, `test_a_grouped_exposures_rules_are_stated_in_the_methods.py`, `test_a_limitation_the_plan_review_left_is_stated.py`, `test_a_manuscript_repair_tells_the_writer_what_to_fix.py`, `test_a_manuscript_states_the_population_it_analyzed.py`
  - `test_a_misspelled_evidence_id_keeps_the_draft_repair.py`, `test_a_prediction_comparison_is_reported_from_its_verified_table.py`, `test_a_prepared_context_states_its_definitions.py`, `test_a_recorded_fact_carries_its_claim_only_for_the_bytes_it_names.py`, `test_a_restored_conclusion_states_every_primary_estimate.py`
  - `test_a_writer_failure_is_not_a_projection_error.py`, `test_a_writer_failure_is_reported_as_its_own_cause.py`, `test_a_writer_transport_failure_names_its_stop.py`, `test_an_owner_target_is_found_in_any_case.py`, `test_association_manuscript_reporting_contract.py`
  - `test_bibtex.py`, `test_blocked_manuscript_analysis_artifacts.py`, `test_c11_reader_rendering_regressions.py`, `test_c31_manuscript_delivery.py`, `test_c38_reader_label_surfaces.py`
  - `test_c42_prediction_evidence_refill.py`, `test_causal_delivery_gate.py`, `test_claim_placement_follows_plan_roles.py`, `test_delivered_manuscript_population_and_claims.py`, `test_descriptive_interval_limitations.py`
  - `test_descriptive_prose_revision.py`, `test_descriptive_question_coverage.py`, `test_descriptive_report_fact_reader_coordinates.py`, `test_descriptive_report_facts.py`, `test_editorial_critique_delivery.py`
  - `test_late_local_report_joint.py`, `test_layout_only_figure_qa_write_phase_delivery.py`, `test_manuscript_audit_repair_integrity_receipt.py`, `test_manuscript_covariate_aliases.py`, `test_manuscript_editorial_draft_delivery.py`
  - `test_manuscript_finding_classes.py`, `test_manuscript_method_facts.py`, `test_manuscript_quality.py`, `test_manuscript_registered_sentence_integrity.py`, `test_manuscript_repair_pass.py`
  - `test_manuscript_required_section_refill.py`, `test_manuscript_state.py`, `test_manuscript_tables.py`, `test_manuscript_truncation_and_baseline_host_fill.py`, `test_novelty_packet_registration.py`
  - `test_pdf_render.py`, `test_plan_owned_manuscript_results.py`, `test_post_binding_writer_recovery.py`, `test_prediction_manuscript_reporting.py`, `test_publication_authority_limitations.py`
  - `test_publication_small_cells_are_listed_for_review.py`, `test_record_and_target_checklists.py`, `test_recorded_definition_host_repair.py`, `test_registered_demo_manuscript_source.py`, `test_registered_writer_fallback_delivery.py`
  - `test_replay_archive_authority.py`, `test_replay_current_tip_repairs.py`, `test_replay_legacy_cohort_flow.py`, `test_replay_manuscript_gates.py`, `test_replay_model_disclosure_and_reports.py`
  - `test_replay_offline_repair_diagnostics.py`, `test_replay_protected_cohort_proofs.py`, `test_replay_registered_aggregates.py`, `test_replay_saved_writer_scaffold.py`, `test_replay_step_code.py`
  - `test_reporting_write_phase_boundary.py`, `test_required_section_open_items.py`, `test_results_calls_each_declared_reader_table.py`, `test_review_number_binding_receipt.py`, `test_the_owning_step_is_cited_beside_the_writers_own.py`
  - `test_u14_descriptive_manuscript_audit_and_repair.py`, `test_u31_manuscript_host_convergence.py`, `test_u32_pdf_language_and_source_name.py`, `test_u33_manuscript_completeness_and_dedup.py`, `test_u39_pdf_hygiene_and_table_one.py`
  - `test_u40_host_convergence_and_claim_feedback.py`, `test_writer_authority_stop_after_refill.py`, `test_writer_digest_v2.py`, `test_writer_evidence_repair_fallback.py`, `test_writer_failure_recovery.py`
  - `test_writer_literature_citation_wrappers.py`
