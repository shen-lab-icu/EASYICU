STATUS: DONE

## Contract and implementation

C31 (`1d6373a1fe`) stopped publication on a blocked critique. C45 (`e654fb8aa3`) restored causal and reproducibility output for that returned critique. The mock pipelines instead raised `MANUSCRIPT_REGISTERED_LABEL_LEAK` and reached `strict_evidence_enforcement_failed` after completed analysis, bypassing C45 and publication. C55 (`80ce01f33`) retains the blocked critique for a causal delivery stop.

- `reporting/write_phase.py` persists causal, checklist, notebook and lock artifacts on completed-analysis stops through the same writers used for delivery. A STRICT stop is re-raised even if diagnostic persistence fails. A returned blocked critique still exits before publication. The existing source-provenance, PRISMA and E-value producers are exercised by the integration witness.
- `reporting/reporting_checklist.py` owns persistence and selection. STRICT rejections supply analysis evidence without rejected prose or earlier manuscript credit. Retries refresh root files, remove inactive projections and register changed output bytes under new evidence versions.
- `test_blocked_manuscript_analysis_artifacts.py` exercises the retry and diagnostic-write failure with synthetic evidence. Existing tests and the mock Writer were kept because the registered-label finding is a valid delivery stop.

## Failing first and mutation proof

Base `ecaa3c7ace` → branch, integration markers enabled. The completed mock runs retain the typed STRICT stop.

| Test file and witness | Base failure | Branch |
|---|---|---|
| `test_reporting_checklist.py::test_pipeline_writes_strobe_by_default` | Missing STROBE Markdown | Pass |
| `test_reporting_checklist.py::test_pipeline_explicit_override_selects_tripod_too` | Missing STROBE Markdown on the STROBE/TRIPOD path | Pass |
| `test_reporting_checklist.py::test_pipeline_emits_internal_phenotype_core_when_requested` | Missing phenotype checklist Markdown | Pass |
| `test_causal_audit.py::test_pipeline_writes_causal_audit_by_default` | Missing causal audit JSON | Pass |
| `test_provenance_prisma_evalue_notebook.py::test_pipeline_writes_provenance_prisma_evalue_notebook_lockfile` | Missing requirements lock | Pass |

Both parameters of the new test failed at base on stale causal hits and passed on the branch. Scratch mutations for `test_integrity_stop_refreshes_analysis_artifacts_without_using_rejected_prose`:

- `[refresh]` Removing persistence on a typed STRICT stop failed the empty language-hits assertion. Removing prior-manuscript exclusion failed the open checklist-item assertion. Reusing the old audit evidence reference failed the current evidence-version assertion.
- `[write-error]` Removing preservation of the STRICT exception during diagnostic I/O failed the expected `EvidenceEnforcementError` when a synthetic `OSError` escaped. This also failed before the exception-handling fix.

## Commands and outcomes

Per file, `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest FILE -q -o addopts= -p no:cacheprovider --basetemp=$TMPDIR/bt_PHASE_FILE`. The integration witness files and module graph used `-m ""`. Mutation runs used `--assert=plain --show-capture=no`. Private logs are in `$TMPDIR/c57_logs`. A preliminary mutation traceback printed a synthetic evidence identifier. The saved traceback was scrubbed and the mutation rerun without assertion-value output.

Passing requested reporting files (each name has prefix `test_` and suffix `.py`) were `causal_delivery_gate`, `manuscript_editorial_draft_delivery`, `u31_manuscript_host_convergence`, `u40_host_convergence_and_claim_feedback`, `registered_writer_fallback_delivery`, `writer_failure_recovery`, `post_binding_writer_recovery` and `reporting_write_phase_boundary`.

Passing governance and contract files were `static_architecture_policy`, `research_agent_module_graph`, `repository_hygiene`, `arch_measure`, `package_dependency_directions`, `execution_kernel_identity`, `deliverable_acceptance`, `registered_event_group_labels`, `first_result_literature`, `first_result_tier` and `host_execution_policy`. Ruff and `git diff --check` passed.

Passing adjacent reporting files (same filename convention):

- `a_draft_without_an_owner_section_is_the_writers_failure`, `a_grouped_exposures_rules_are_stated_in_the_methods`, `a_manuscript_states_the_population_it_analyzed`, `a_misspelled_evidence_id_keeps_the_draft_repair`, `a_number_binds_only_when_its_words_name_the_fact`, `a_prediction_comparison_is_reported_from_its_verified_table`, `a_recorded_fact_carries_its_claim_only_for_the_bytes_it_names`, `a_restored_conclusion_states_every_primary_estimate`, `a_writer_failure_is_not_a_projection_error`, `a_writer_failure_is_reported_as_its_own_cause`, `a_writer_transport_failure_names_its_stop`, `an_owner_target_is_found_in_any_case`.
- `bench_reporting_checklist_wiring`, `bibtex`, `c31_manuscript_delivery`, `c38_reader_label_surfaces`, `c42_prediction_evidence_refill`, `claim_placement_follows_plan_roles`, `descriptive_question_coverage`, `descriptive_report_fact_reader_coordinates`, `descriptive_report_facts`, `editorial_critique_delivery`, `imputation_methods_facts`, `late_local_report_joint`.
- `manuscript_finding_classes`, `manuscript_method_facts`, `manuscript_quality`, `manuscript_registered_sentence_integrity`, `manuscript_repair_pass`, `manuscript_required_section_refill`, `manuscript_tables`, `novelty_packet_registration`, `pdf_render`, `plan_owned_manuscript_results`, `publication_small_cells_are_listed_for_review`, `record_and_target_checklists`, `recorded_definition_host_repair`, `registered_demo_manuscript_source`.
- `replay_manuscript_gates`, `reporting_package_boundary`, `required_section_open_items`, `results_calls_each_declared_reader_table`, `review_number_binding_receipt`, `strobe_checklist_evidence_and_disclosures`, `the_owning_step_is_cited_beside_the_writers_own`, `u14_descriptive_manuscript_audit_and_repair`, `u32_pdf_language_and_source_name`, `writer_authority_stop_after_refill`, `writer_digest_v2`, `writer_evidence_repair_fallback`, `writer_literature_citation_wrappers`, `writer_repair_decision`.

S2023. Delivery decisions precede the blocked-path persistence and existing STRICT and causal export checks run as before. Offline `tools/replay_manuscript_gates.py --corpus FILE --scratch DIR --output FILE --compare BASE` produced identical outcomes and reasons on the same synthetic inputs, including a passed manuscript. No newly blocked synthetic manuscripts and no delivery decrease. The archived corpus selection and proofs were unavailable in this worktree, so the archived delivery delta is unmeasured. No gate was added or tightened. The full segmented suite remains the lead's merge-batch check.
