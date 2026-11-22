# KNOWN_FAILURES

Supervisor rules (S2025): a merge batch counts as merged only when the FULL segmented suite is green, or every red test is listed here with its reason, owner unit and entry date. Entries only go down; an entry may not be added after its introducing batch merged unless the batch is rolled back or fixed first. RC3g may carry at most the three governance items that were red at 91f95e9af (they were fixed by C29, so the target is an EMPTY list).

| Test | Reason | Owner unit | Entered |
|---|---|---|---|
| `45b5c04b8` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C47 | 2026-11-22 |
| `tests/research_agent/authority/test_provenance_prisma_evalue_notebook.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C45 | 2026-11-22 |
| `tests/research_agent/figures/test_robustness_figure_executor.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C45 | 2026-11-22 |
| `tests/research_agent/gates/test_causal_audit.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C45 | 2026-11-22 |
| `tests/research_agent/planning/test_a_planner_that_cannot_express_the_question_says_so.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C45 | 2026-11-22 |
| `tests/research_agent/planning/test_capability_gap_confirmation_and_question_row_contract.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C45 | 2026-11-22 |
| `tests/research_agent/planning/test_outline_retry_journal.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C45 | 2026-11-22 |
| `tests/research_agent/planning/test_progressive_module_repair.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C45 | 2026-11-22 |
| `tests/research_agent/planning/test_progressive_planner_checkpoints.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C45 | 2026-11-22 |
| `tests/research_agent/planning/test_progressive_planner_v2.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C45 | 2026-11-22 |
| `tests/research_agent/planning/test_stay_values_do_not_need_a_trajectory.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C45 | 2026-11-22 |
| `tests/research_agent/planning/test_unverifiable_capability_gap_bounded_reconsideration.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C45 | 2026-11-22 |
| `tests/research_agent/reporting/test_a_claim_reads_by_the_names_of_its_variables.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C47 | 2026-11-22 |
| `tests/research_agent/reporting/test_a_draft_without_an_owner_section_is_the_writers_failure.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C47 | 2026-11-22 |
| `tests/research_agent/reporting/test_a_grouped_exposures_rules_are_stated_in_the_methods.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C47 | 2026-11-22 |
| `tests/research_agent/reporting/test_a_limitation_the_plan_review_left_is_stated.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C46 | 2026-11-22 |
| `tests/research_agent/reporting/test_a_manuscript_states_the_population_it_analyzed.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C46 | 2026-11-22 |
| `tests/research_agent/reporting/test_a_misspelled_evidence_id_keeps_the_draft_repair.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C46 | 2026-11-22 |
| `tests/research_agent/reporting/test_bibtex.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C47 | 2026-11-22 |
| `tests/research_agent/reporting/test_c11_reader_presentation.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C47 | 2026-11-22 |
| `tests/research_agent/reporting/test_c11_reader_rendering_regressions.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C47 | 2026-11-22 |
| `tests/research_agent/reporting/test_c16_reader_labels.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C47 | 2026-11-22 |
| `tests/research_agent/reporting/test_c23_paper_language_concept_labels.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C47 | 2026-11-22 |
| `tests/research_agent/reporting/test_delivered_manuscript_population_and_claims.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C46 | 2026-11-22 |
| `tests/research_agent/reporting/test_descriptive_prose_revision.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C46 | 2026-11-22 |
| `tests/research_agent/reporting/test_descriptive_question_coverage.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C46 | 2026-11-22 |
| `tests/research_agent/reporting/test_manuscript_quality.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C47 | 2026-11-22 |
| `tests/research_agent/reporting/test_manuscript_required_section_refill.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C46 | 2026-11-22 |
| `tests/research_agent/reporting/test_post_binding_writer_recovery.py` | fails at the 0.1.5 tip, passes at 91f95e9af (full run b101 on 749dae5de; list truncated at 50/segment) | C46 | 2026-11-22 |
| `tests/research_agent/reporting/test_reporting_write_phase_boundary.py` | `_bind_and_review_manuscript` over the function-length limit (split it; do not raise the limit) | C47 | 2026-11-22 |
| `tests/research_agent/reporting/test_manuscript_required_section_refill.py::<abstract-label receipt case>` | fails identically at the pre-C42 base | C46 | 2026-11-22 |
| `tests/research_agent/reporting/test_writer_failure_recovery.py::test_writer_failure_retries_and_delivers_registered_facts` | after merging C43 with C40/C42 the host-fallback draft is not judged delivered-with-open-items (critique blocked: "registered scaffold did not pass editorial draft delivery checks"); C43 passes alone | C49 | 2026-11-22 |
