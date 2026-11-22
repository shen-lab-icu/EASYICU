STATUS: DONE

`manuscript_finding_classes.py`, `manuscript_draft_delivery.py` and `write_phase.py` share the typed fallback literature verdict. Exact citation coverage is an open item only for a host fallback with an empty unknown-key list. The binding scan had treated that finding as `MANUSCRIPT_EXACT_LITERATURE_BINDING_INCOMPLETE`, leaving the receipt at `writer_failed / integrity_finding_present` before PDF or bibliography publication. The draft now records each missing administrative heading by name. The host critique continues through deterministic integrity checks with reviewer `HostWriterFallback`.

`test_registered_writer_fallback_delivery.py` covers binding, preparation, watermarked TeX, PDF and appendix receipt binding, bibliography verification, and the `draft_with_open_items` outcome with the typed Writer reason and “Write the report again”. It uses a synthetic PDF renderer. `test_post_binding_writer_recovery.py` completes the affected Abstract fixtures through the shared helper and exercises an omitted registered outcome risk in the distribution recovery cases because verified prevalence is now projected automatically. `KNOWN_FAILURES.md` drops the repaired Writer entries and the section-refill entries that were already green on the base.

## Failing-first and verification

- On `c7ded4e0f`, the existing Writer fallback and the new delivery regression both hit `blocked` where they expected `needs_revision`. Post-binding recovery failed with incomplete Abstract findings and downstream repair or receipt mismatches. Section refill passed on the base and after the change.
- Each file ran separately with `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest <file> --basetemp="$TMPDIR/bt_<run>" -p no:cacheprovider -q`.
- Passed `test_writer_failure_recovery.py`, `test_a_writer_failure_is_not_a_projection_error.py`, `test_a_writer_failure_is_reported_as_its_own_cause.py`, `test_editorial_critique_delivery.py`, `test_c42_prediction_evidence_refill.py`, `test_c31_manuscript_delivery.py`, `test_reporting_write_phase_boundary.py`, `test_manuscript_required_section_refill.py`, `test_post_binding_writer_recovery.py`, `test_registered_writer_fallback_delivery.py` and `test_replay_manuscript_gates.py`.
- Adjacent files imported or referenced the changed reporting modules.
  - Passed `test_a_draft_without_an_owner_section_is_the_writers_failure.py`, `test_a_grouped_exposures_rules_are_stated_in_the_methods.py`, `test_a_manuscript_states_the_population_it_analyzed.py`, `test_a_misspelled_evidence_id_keeps_the_draft_repair.py`, `test_a_prediction_comparison_is_reported_from_its_verified_table.py`, `test_a_recorded_fact_carries_its_claim_only_for_the_bytes_it_names.py`, `test_a_restored_conclusion_states_every_primary_estimate.py`, `test_a_writer_transport_failure_names_its_stop.py`.
  - Passed `test_an_owner_target_is_found_in_any_case.py`, `test_bibtex.py`, `test_c38_reader_label_surfaces.py`, `test_claim_placement_follows_plan_roles.py`, `test_descriptive_question_coverage.py`, `test_descriptive_report_fact_reader_coordinates.py`, `test_descriptive_report_facts.py`, `test_late_local_report_joint.py`.
  - Passed `test_manuscript_finding_classes.py`, `test_manuscript_quality.py`, `test_manuscript_registered_sentence_integrity.py`, `test_manuscript_repair_pass.py`, `test_manuscript_tables.py`, `test_novelty_packet_registration.py`, `test_pdf_render.py`, `test_plan_owned_manuscript_results.py`.
  - Passed `test_prediction_manuscript_reporting.py`, `test_record_and_target_checklists.py`, `test_registered_demo_manuscript_source.py`, `test_reporting_package_boundary.py`, `test_review_number_binding_receipt.py`, `test_the_owning_step_is_cited_beside_the_writers_own.py`, `test_u33_manuscript_completeness_and_dedup.py`, `test_u39_pdf_hygiene_and_table_one.py`.
  - Passed `test_writer_authority_stop_after_refill.py`, `test_writer_evidence_repair_fallback.py`, `test_writer_literature_citation_wrappers.py`, `test_writer_repair_decision.py`.
  - Failed with the same cases on the base and this branch `test_causal_delivery_gate.py`, `test_manuscript_editorial_draft_delivery.py`, `test_publication_small_cells_are_listed_for_review.py`, `test_recorded_definition_host_repair.py`, `test_required_section_open_items.py`, `test_results_calls_each_declared_reader_table.py`, `test_u14_descriptive_manuscript_audit_and_repair.py`, `test_u31_manuscript_host_convergence.py`, `test_u32_pdf_language_and_source_name.py`, `test_u40_host_convergence_and_claim_feedback.py`, `test_writer_digest_v2.py`.
- Governance passed `test_arch_measure.py`, `test_research_agent_module_graph.py`, `test_static_architecture_policy.py`, `test_research_agent_critical_ci.py`, `test_research_agent_resource_baseline.py`, `test_shared_owners_carry_no_benchmark_answers.py`, `test_current_foundation_lock.py`, `test_repository_contract.py` and `test_check_agent_runtime.py`. The architecture and module-graph CLI checks, import-linter and changed-file Ruff also passed.
- `test_figure2_versioned_ci.py` passed with a private scratch manifest rebound to the current source tree. The checked-in v4 manifest needs the lead’s normal rebind because benchmarks are outside unit scope. `test_test_organization.py` retains base failures for the planning test size and existing Node argv calls. The full segmented merge suite was outside the unit’s pytest scope.

## Offline replay

- Ran `tools/replay_manuscript_gates.py --corpus ~/easyicu_dev9/demo_drive/corpus_s1972.json --scratch "$TMPDIR/replay_c49_scratch" --output "$TMPDIR/replay_c49.json" --compare replay_baseline.json`. The replay matched the live base replay and the checked-in comparison baseline. No manuscript was newly blocked or delivered, and no blocking reason or corpus membership changed.

## Mutation proof

Each listed case failed with its guard changed in private scratch and passed with production code. Cases within a parameter group are named by their fixture setting.

| Test and case | Guard removed or bypassed | Observed failure |
|---|---|---|
| `test_registered_writer_fallback_publishes_a_review_draft` | Typed literature exception in binding integrity scan | Critique was `blocked`. |
| Same delivery test | Canonical administrative heading mapping | Expected named missing sections collapsed to `Manuscript`. |
| `test_repeated_sentence_joins_callout_repair_and_must_keep_its_citation`, keeping citation | Allowlisted warning added to an active repair | Expected Conclusion repair call was absent. |
| Same repeated-sentence test, dropping citation | Section token preservation | Expected evidence-binding exception was absent. |
| `test_previously_unlisted_editorial_error_gets_the_same_bounded_repair`, warning | Callout-only finding routed to repair | Expected callout-only code was absent from receipt. |
| Same editorial error test, error | Unlisted owned error routed to repair | Receipt was `pass` instead of `exhausted`. |
| `test_repeated_sentence_warning_alone_does_not_spend_a_writer_attempt` | Require an active error before repairing warnings | The unexpected repair exhausted before the no-attempt assertion. |
| `test_numeric_failure_never_enters_editorial_repair` | Numeric and evidence invariants | Raised with the wrong stop code for the expected pre-repair failure. |
| `test_each_final_structural_finding_returns_to_its_writer_owner`, empty Abstract Results | Abstract-label finding routing | Expected label code was absent from repair feedback. |
| Same structural test, Abstract Conclusions and Conclusion | Conclusion-interpretation finding routing | Expected interpretation code was absent from both repair prompts. |
| Same structural test, Methods | Baseline Methods finding routing | Critique stayed blocked. |
| Same structural test, empty Results subsection | Empty-subsection finding routing | Expected subsection code was absent from repair feedback. |
| Same structural test, truncated Results | Truncation finding routing | Critique stayed blocked. |
| `test_repair_model_can_keep_opaque_values_without_receiving_or_changing_them` | Mask existing numeric prose before Writer calls | The prompt exposed a protected synthetic literal. |
| `test_adjustment_repair_keeps_methods_tokens_verbatim`, accepted repair | Route adjustment conflict to Methods | Spurious Results repair exhausted before expected pass. |
| Same adjustment test, drop and replace | Section token preservation | Expected evidence-binding exception was absent for both variants. |
| `test_final_repair_splices_results_into_the_original_scaffold`, keeps token | Restrict splice to requested owners | Unrelated Discussion entered binding and blocked expected pass. |
| Same splice test, drops token | Section token preservation | Expected evidence-binding exception was absent. |
| `test_a_repair_candidate_with_new_filter_removals_is_still_rejected`, no recovery and recovery | Numeric and evidence invariants | Expected rejection was absent and recovery had no second Writer call, respectively. |
| `test_adjustment_repair_cannot_drop_a_definition_written_in_scientific_notation` | Compare before and after numeric authority | Expected authority-change exception was absent. |
| `test_cited_paraphrases_do_not_block_repair_of_a_callout_only_subsection` | Callout-only finding routing | Expected callout code was absent from repair feedback. |
| `test_final_audit_retries_rejected_candidate_with_typed_feedback` | Carry rejected-candidate feedback into retry | Expected subsection code was absent from the second prompt. |
| `test_final_repair_covers_the_distribution_question`, both add cases and omit | Route uncovered question facts to repair | Expected Writer calls were absent in each case. |
| Same distribution test, no fact | Keep uncovered question stop active | Receipt was `not_needed` instead of `non_repairable`. |
| `test_methods_adjustment_repair_checks_both_protected_sources`, drops tokens | Section token preservation | Expected evidence-binding exception was absent. |
| Same protected-sources test, keeps tokens | Route adjustment conflict to Methods | Spurious Results repair exhausted before expected pass. |
| `test_callout_repair_keeps_methods_bytes_despite_whole_draft_rendering` | Restrict splice to requested owners | Expected unchanged Methods bytes differed. |
