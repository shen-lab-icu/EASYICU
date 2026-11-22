STATUS: STOP requested kernel file set differs from the reference due to pre-C43 runtime dependencies

## Boundary and changes

Product commit `65ff3ceb08`.

- C43's reachable path starts at `reporting/manuscript_surface.py → reporting/manuscript_finding_classes.py → reporting/writer_stop.py`. From there, `reporting/host_delivery_receipt.py` and `providers/structured_retry.py` are direct imports.
- `structured_retry` imports `contracts/control_signals` and `providers/{prompt_budget,structured_diagnostics,llm}`. `llm` imports `providers/{codex_app_server,subprocess_env,mocks}`. `mocks` imports `skills`, `planning/method_literature`, and `reporting/article_contract`.
- `article_contract → planning/association_scope → planning/progressive_contract → planning/progressive_module_ids`. Its other branch is `article_contract → planning/scientific_action_catalog`, which imports `contracts/method_kernels`, `planning/target_trial_spec`, and `planning/method_adapter_catalog → planning/prediction_timing → planning/cohort_eligibility`.
- Moved the shared editorial placeholder pattern to `reporting/manuscript_surface.py`. `reporting/manuscript_finding_classes.py` now imports the pattern from the renderer.
- `contracts/control_signals.py` owns the empty-output type and section-retry outcomes. `providers/structured_diagnostics.py` owns the shared typed provider classifier. `agents/reporting.py` and `reporting/manuscript_sections.py` use those owners. `reporting/writer_stop.py` retains stop receipts and compatibility imports. `providers/structured_retry.py` retains its classifier export.
- Re-emitted `tools/arch_baselines/research_agent_module_graph.json` for the changed import edges. The snapshot also records the base tip's existing `manuscript_state` imports. The module and cycle limits are identical.
- Compared `91f95e9af`, `40f175707`, `43b17722f`, `b5f771561`, and the candidate using the production closure resolver. The candidate removes all C43 additions and the earlier host finding classifier. Every candidate member already existed before C43.
- The older reference still differs by `acquisition/hospital_mortality_followup.py`, `authority/{landmark_manuscript_methods,ordered_stratified_step_spec,robustness_replay_step_spec}.py`, `contracts/landmark_spline_validation.py`, `execution/runners/robustness_variant_audit.py`, and `figures/strata_missingness_panels.py`. These are prior runtime dependencies. Restoring the exact reference set needs separate scope. No reseal was performed.

## Verification

Ran the requested `git diff 43b17722f b5f771561` and audited `git diff 91f95e9af --stat` over agents and changed closure members. The direct C43 import in `agents/reporting.py` was also removed. That agent was outside the computed kernel.

Failing first at `a6fe700247` with 3 failures and 6 passes. The failing assertions were in `test_execution_kernel_manifest_tracks_runtime_not_control_plane`, `test_figure_renderers_do_not_bind_host_publication_workflows`, and `test_execution_kernel_planning_and_agents_allowlist`. The final kernel run passed all 9.

Each file below ran separately with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest -p no:cacheprovider -q --tb=no --basetemp="$TMPDIR/bt_<n>" <file>`. The module-graph run added `-m ""`.

**Requested files**

- `test_execution_kernel_identity.py` (9 passed), `test_static_architecture_policy.py` (2 passed)
- `test_research_agent_module_graph.py` (16 passed), `test_shared_owners_carry_no_benchmark_answers.py` (2 passed)
- `test_repository_hygiene.py` (5 passed), `test_arch_measure.py` (35 passed)
- `test_package_dependency_directions.py` (7 passed), `test_writer_failure_recovery.py` (4 passed)
- `test_registered_writer_fallback_delivery.py` (1 passed), `test_a_writer_failure_is_not_a_projection_error.py` (5 passed)
- `test_a_writer_failure_is_reported_as_its_own_cause.py` (2 passed), `test_a_writer_transport_failure_names_its_stop.py` (21 passed)
- `test_writer_evidence_repair_fallback.py` (6 passed), `test_post_binding_writer_recovery.py` (208 passed)

**Adjacent files**

- `test_a_truncated_json_answer_is_recorded_as_truncated.py` (34 passed), `test_a_truncated_response_is_sent_again_once.py` (13 passed), `test_empty_planning_response_retry.py` (17 passed), `test_llm_client.py` (38 passed)
- `test_provider_http_diagnostics.py` (31 passed), `test_real_llm_parsers.py` (35 passed), `test_a_draft_without_an_owner_section_is_the_writers_failure.py` (4 passed), `test_a_manuscript_repair_tells_the_writer_what_to_fix.py` (5 passed)
- `test_a_manuscript_states_the_population_it_analyzed.py` (108 passed), `test_a_repeated_or_valueless_sentence_is_flagged.py` (6 passed), `test_a_variable_name_reads_in_its_sentence.py` (15 passed), `test_association_manuscript_reporting_contract.py` (10 passed)
- `test_audit_markup_has_one_definition.py` (11 passed), `test_c11_reader_rendering_regressions.py` (3 passed), `test_c16_reader_article.py` (3 passed), `test_c31_manuscript_delivery.py` (10 passed)
- `test_c42_prediction_evidence_refill.py` (5 passed), `test_descriptive_prose_revision.py` (21 passed), `test_descriptive_report_facts.py` (34 passed), `test_editorial_critique_delivery.py` (17 passed)
- `test_manuscript_baseline_coverage.py` (16 passed), `test_manuscript_finding_classes.py` (45 passed), `test_manuscript_policy_composition.py` (35 passed), `test_manuscript_quality.py` (54 passed)
- `test_manuscript_repair_pass.py` (10 passed), `test_manuscript_required_section_refill.py` (3 passed), `test_manuscript_sections.py` (39 passed), `test_manuscript_surface.py` (8 passed)
- `test_manuscript_truncation_and_baseline_host_fill.py` (9 passed), `test_plan_driven_result_structure.py` (11 passed), `test_prediction_manuscript_reporting.py` (7 passed), `test_registered_demo_manuscript_source.py` (3 passed)
- `test_reporting_write_phase_boundary.py` (9 passed), `test_structured_retry_reports_every_violation.py` (8 passed), `test_the_survival_suite_states_the_design_it_executed.py` (24 passed), `test_the_writer_is_told_a_claim_token_is_its_own_paragraph.py` (4 passed)
- `test_u33_manuscript_completeness_and_dedup.py` (8 passed), `test_u39_pdf_hygiene_and_table_one.py` (8 passed), `test_writer_egress_small_cell.py` (7 passed), `test_writer_literature_citation_wrappers.py` (2 passed)
- `test_writer_only_migration.py` (40 passed)

**Adjacent failures at both the base and candidate**

- `test_manuscript_editorial_draft_delivery.py` (5 failed, 1 passed), `test_recorded_definition_host_repair.py` (6 failed, 8 passed)
- `test_required_section_open_items.py` (1 failed), `test_u14_descriptive_manuscript_audit_and_repair.py` (2 failed, 2 passed)
- `test_u31_manuscript_host_convergence.py` (5 failed, 7 passed), `test_u40_host_convergence_and_claim_feedback.py` (4 failed, 4 passed)

The matching failing test nodes were verified in a private scratch copy of `a6fe700247`. These failures are absent from the current `KNOWN_FAILURES.md` and remain a merge blocker.

`ruff check --no-cache` passed on all edited Python files. A synthetic exception matrix matched the base Writer categories.
S2015 mutation proof was inapplicable because no tests changed. S2023 corpus replay was inapplicable because no gates changed.
The full segmented suite was outside this unit's file-by-file scope.
