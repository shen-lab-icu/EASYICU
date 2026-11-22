STATUS: STOP five pipeline artifact failures share the C55 delivery path

## Changes

- `planning/method_vocabulary.py` keeps variance display names out of the Planner method-head exports. `reporting/manuscript_labels.py` preserves supplied English labels that also serve as identifiers and retains recovery for underscore-delimited internal codes.
- Updated the named reporting fixtures below. `tests/support/writer_ast.py` inspects routing through extracted Writer stages. `tests/support/descriptive_report.py` supplies a typed synthetic Wilson plan.

## Failing-first and mutation evidence

The untouched `cedba4bcbb` checkout reproduced the listed failures. The table records the first red merge, including regressions inherited by RC3f, and the assertion or exception observed in private scratch mutations.

| Test | First red and cause | Class, change and mutation result |
|---|---|---|
| `test_vocabulary_constants_are_normalised_method_heads` | `bb2535d712`, variance display map joined `__all__` | (a) Restrict method exports. Re-exporting the map fails the method-head regex check with TypeError. |
| `test_sealed_renderer_planner_methods_come_from_the_vocabulary` | `bb2535d712`, same exported map | (a) Same fix. Re-exporting the map fails construction of the known method set with TypeError. |
| `test_supplied_label_matching_identifier_is_not_replaced` | C46 `c81845941`, source fallback treated a supplied English word as a placeholder | (a) Preserve supplied English. Removing precedence fails the expected label equality. |
| `test_a_prepared_context_quotes_its_exposure_and_outcome` | C41 `87af0bef1`, optional timing facts use the cohort subsection | (b) Use the host placer and typed binder inputs. Removing exact Methods-scope admission raises STRICT rejection before the assertion that no facts were removed. |
| `test_the_review_follows_binding_outside_the_writer_probe` | C16 `0b3fb69089`, reader label checks moved artifact persistence behind preliminary critique | (b) Assert ordering from numeric binding to persisted critique and verify binding-map forwarding. Removing the probe guard fails the conditional assertion. |
| `test_the_write_phase_carries_the_declared_tables_to_every_callout_gate` | C22 `291e5185ba`, registered report projection and callout repair extracted | (b) Assert both draft exits, repair and quality gates. Dropping the binding-stage table argument fails the `draft.reader_tables` assertion. |
| `test_english_manuscript_tables_latex_and_pdf_have_zero_cjk_and_exact_source_name` | C31 `1d6373a1fe`, published reader rejects unlabelled internal codes | (b) Keep the raw table fallback check, assert reader refusal, then supply a valid English label for reader and PDF. Disabling the blocking-label guard fails `pytest.raises`. |
| `test_shared_report_compiler_admits_sealed_wilson_source_and_binds_all_parts` | C21 `702875e305`, prediction headings read the plan's analysis family | (b) Use a typed plan and test registered byte drift. Bypassing the path and post-read digest checks fails `pytest.raises`. |
| `test_write_phase_never_reads_append_only_evidence_without_current_ledger` | C10 `0323c40265`, requested-outcome audit reads plan-review metadata separately | (b) Require an exact metadata-only exception and verified result callback. Removing the callback fails the ledger assertion. |
| `test_live_writer_digest_uses_verified_result_envelope_records` | U39 `0feaaa9a5d`, digest construction extracted | (b) Assert envelope provenance through both digests and prompt dispatch. Bypassing the projected records fails the widened-digest argument assertion. |
| `test_pipeline_writes_strobe_by_default` | C31 `1d6373a1fe`, blocked delivery exits before the checklist owner | (a) Open, default STROBE Markdown missing. Mutation N/A. |
| `test_pipeline_explicit_override_selects_tripod_too` | C31 `1d6373a1fe`, same checklist path | (a) Open, STROBE and TRIPOD route skipped. Mutation N/A. |
| `test_pipeline_emits_internal_phenotype_core_when_requested` | C31 `1d6373a1fe`, same checklist path | (a) Open, phenotype checklist missing. Mutation N/A. |
| `test_pipeline_writes_causal_audit_by_default` | C31 `1d6373a1fe`, blocked delivery exits before post-binding audit | (a) Open, causal audit JSON missing. Mutation N/A. |
| `test_pipeline_writes_provenance_prisma_evalue_notebook_lockfile` | C31 `1d6373a1fe`, blocked delivery exits before reproducibility persistence | (a) Open, requirements lock missing. Mutation N/A. |

All five pipeline cases pass at C31's first parent `7273d19c6c` and fail at C31, RC3f and integrated C45 with integration markers enabled. C45 added causal and reproducibility diagnostics for a blocked critique returned from delivery. Current synthetic runs complete execution and record `strict_evidence_enforcement_failed` with `MANUSCRIPT_REGISTERED_LABEL_LEAK` before reaching that branch. The shared C55 path checks integrity at `src/easyicu/research_agent/reporting/write_phase.py:4625`, ahead of diagnostic persistence at line 4968. The checklist runs inside publication at line 4028.

## Verification

- One file per pytest invocation with `~/easyicu_dev9/venv311/bin/python`, `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`, `-q -p no:cacheprovider --basetemp="$TMPDIR/bt_<file>"` and a scratch source-only result hook. Used `-m ""` for the marked integration files and the module graph. Ten named tests pass after failing on the base and fail under their individual scratch mutations. Five named pipeline tests remain red.
- PASS adjacent reporting files `test_a_claim_reads_by_the_names_of_its_variables.py`, `test_a_variable_name_reads_in_its_sentence.py`, `test_c11_reader_rendering_regressions.py`, `test_c16_reader_labels.py`, `test_c31_manuscript_delivery.py`, `test_c38_reader_label_surfaces.py`, `test_manuscript_surface.py`, `test_reader_label_host_convergence.py`, `test_replay_manuscript_gates.py` and `test_writer_authority_stop_after_refill.py`.
- PASS support importers `test_descriptive_prose_revision.py`, `test_descriptive_question_coverage.py`, `test_descriptive_report_facts.py` and `test_plan_owned_manuscript_results.py`.
- The two adjacent C55 files `test_recorded_definition_host_repair.py` and `test_u40_host_convergence_and_claim_feedback.py` reproduce identical failing cases on base and candidate.
- PASS `test_static_architecture_policy.py`, `test_research_agent_module_graph.py`, `test_repository_hygiene.py`, `test_arch_measure.py`, `test_package_dependency_directions.py`, `test_execution_kernel_identity.py`, `test_reporting_write_phase_boundary.py`, Ruff, and `git diff --check`. Full segmented suite remains a batch-level check.
- Offline `tools/replay_manuscript_gates.py --corpus artifacts/corpus/corpus.json --scratch "$TMPDIR" --output "$TMPDIR/current.json"` could not start because the corpus manifest is absent. Newly blocked manuscripts and delivery parity are unverified. The replay-sensitive change is English display-label precedence.
