STATUS: DONE

Changes: moved disclosure projection and editorial registry to kernel-safe `manuscript_surface.py`; `administrative_authority.py`, `manuscript_labels.py`, `manuscript_finding_classes.py`, and `writer_stop.py` import shared definitions. Registered the existing JS contract in `tools/run_js_contracts.py`.
Exact path-set comparison against `git archive 3a771470e`: identical (see private `c113_membership.txt`). Disclosure functions match the original AST.
Failing first: `test_execution_kernel_manifest_tracks_runtime_not_control_plane` rejected structured_diagnostics membership; `test_every_js_contract_test_has_a_recorded_invocation` rejected the unlisted C110 JS file.
Existing C110 proofs: `test_c110_reader_disclosures.py` and `c110_manuscript_editorial_appendix.test.js` pass. No tests or assertions changed; mutation proof is not required.
No gate added or tightened; archived-corpus replay is not applicable. The full segmented suite was not run because this unit permits only named and adjacent test files; the merge-batch requirement remains for the lead.

Python command for each file below (one file per command): `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest FILE --basetemp="$TMPDIR/bt_c113p_<index>" -p no:cacheprovider -q`.
Other required files:
- tests/research_agent/authority/test_execution_kernel_identity.py: PASS
- tests/research_agent/core/test_package_dependency_directions.py: PASS
- tests/webserver/test_static_frontend_ownership.py: PASS
Reporting directory files and results:
- test_a_claim_reads_by_the_names_of_its_variables.py: PASS; test_a_manuscript_repair_tells_the_writer_what_to_fix.py: PASS; test_a_misspelled_evidence_id_keeps_the_draft_repair.py: PASS
- test_a_repeated_or_valueless_sentence_is_flagged.py: PASS; test_a_variable_name_reads_in_its_sentence.py: PASS; test_a_writer_transport_failure_names_its_stop.py: PASS
- test_association_manuscript_reporting_contract.py: PASS; test_audit_markup_has_one_definition.py: PASS; test_c100_reader_hygiene.py: PASS
- test_c110_reader_disclosures.py: PASS; test_c11_reader_rendering_regressions.py: PASS; test_c16_reader_article.py: PASS
- test_c16_reader_labels.py: PASS; test_c31_manuscript_delivery.py: PASS; test_c38_reader_label_surfaces.py: PASS
- test_c42_prediction_evidence_refill.py: PASS; test_c75_data_quality_tick_labels.py: PASS; test_c80_writer_budget_fallback.py: PASS
- test_c93_stale_citation_authority.py: PASS; test_cohort_and_diagnostic_facts_c68.py: PASS; test_descriptive_prose_revision.py: PASS
- test_editorial_critique_delivery.py: PASS; test_empty_sensitivity_cross_reference.py: PASS; test_host_manuscript_numeric_authority.py: PASS
- test_manuscript_administrative_authority.py: PASS; test_manuscript_audit_repair_integrity_receipt.py: PASS; test_manuscript_covariate_aliases.py: PASS
- test_manuscript_editorial_draft_delivery.py: PASS; test_manuscript_finding_classes.py: PASS; test_manuscript_host_model_rosters.py: PASS
- test_manuscript_required_section_refill.py: PASS; test_manuscript_sections.py: PASS; test_manuscript_surface.py: PASS
- test_post_binding_writer_recovery.py: PASS; test_prediction_manuscript_reporting.py: PASS; test_reader_label_host_convergence.py: PASS
- test_recorded_definition_host_repair.py: PASS; test_registered_demo_manuscript_source.py: PASS; test_registered_writer_fallback_delivery.py: PASS
- test_replay_current_tip_repairs.py: PASS; test_replay_manuscript_gates.py: PASS; test_replay_offline_repair_diagnostics.py: PASS
- test_replay_protected_cohort_proofs.py: PASS; test_required_section_open_items.py: PASS; test_u31_manuscript_host_convergence.py: PASS
- test_u32_pdf_language_and_source_name.py: PASS; test_u33_manuscript_completeness_and_dedup.py: PASS; test_u39_pdf_hygiene_and_table_one.py: PASS
- test_u40_host_convergence_and_claim_feedback.py: PASS; test_writer_authority_stop_after_refill.py: PASS
JS: `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python tools/run_js_contracts.py c110_manuscript_editorial_appendix` — PASS.
