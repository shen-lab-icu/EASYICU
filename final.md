STATUS: STOP full archive delivery verification unavailable

## Bisect and root cause

- Pre-existing at `e91fb89b4`. The offline E1 replay was blocked at that tip, base `88c55c055`, and the fix. The archived bundle lacks the analysis plan, the run status, and the authoritative evidence registry required by the replay tool.
- The new synthetic cases reproduce the failure at both older tips. `8609ae388b5` introduced the stale-citation sentence deletion path. `f18507f00bc` introduced the host convergence stop. Both are ancestors of the older tip.
- E1 stripped the unregistered placeholders and recorded that both sentences survived. A host rebind reported the same removals again, and Writer repair lost protected Methods tokens. The archived provenance SHA matches `manuscript_scaffold_bound.blocked.md`. The canonical body contains the STRICT stop sentinel and has a different SHA.

## Fix

- `manuscript_audit_repair.py` preserves section-level multiplicities for registered tokens on stale-citation sentences. A fresh STRICT host rebind retires only matching, non-deleting removal feedback and compares bound numeric authority before accepting the result.
- `write_phase.py` applies token preservation to numeric filtering and writes the final editorial body and provenance together. The provenance owner reads the saved bytes and verifies them against the audited body before computing the SHA.
- `manuscript_draft_delivery.py` delegates final body publication to the write owner before certifying delivery. Terminal integrity stops remove the canonical provenance file and retain the blocked-body diagnostics.

## Tests and mutation proof

- Invoked one file per command as `~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider --basetemp=$TMPDIR/bt_<n> <file>` with the requested `PYTHONPATH`. Used `--tb=short` for the new cases and `--tb=no` for adjacent files.
- `test_c93_stale_citation_authority.py` recorded 4 failures at the older tip, 4 failures at base, and 4 passes on the fix.

| New case | Guard removed in scratch | Failed assertion or stop |
|---|---|---|
| Host reconciliation and delivery | Retiring matched host-removal feedback | `MANUSCRIPT_BINDING_FILTER_REPAIR_EXHAUSTED` before delivery |
| Host reconciliation and delivery | Rebuilding provenance from the final body | Stored provenance SHA differs from the delivered bytes |
| Numeric authority [drop] | Prior-versus-rebound numeric comparison | Expected `MANUSCRIPT_REPAIR_AUTHORITY_CHANGED` |
| Numeric authority [source] | Prior-versus-rebound numeric comparison | Expected `MANUSCRIPT_REPAIR_AUTHORITY_CHANGED` |
| Section token count | Token-count check before deleting the rejected stale-citation sentence | Expected `MANUSCRIPT_REPAIR_AUTHORITY_CHANGED` was absent |

- Adjacent files and acceptance/kernel checks. 76 files, 1189 passed, 0 skipped, 0 failed. Per-file commands and results are in private scratch `adjacent-isolated-results.json` and `replay-adjacent-result.json`.
- The final adjacent pass used a private memory-backed mount under the assigned scratch directory. The first pass caught an error-detail compatibility regression. The original section-token details were restored and the affected case passed on rerun.
- Per-file passed/skipped/failed totals follow.
- `test_a_draft_without_an_owner_section_is_the_writers_failure.py` 4/0/0, `test_a_grouped_exposures_rules_are_stated_in_the_methods.py` 26/0/0, `test_a_manuscript_repair_tells_the_writer_what_to_fix.py` 5/0/0, `test_a_manuscript_states_the_population_it_analyzed.py` 108/0/0, `test_a_misspelled_evidence_id_keeps_the_draft_repair.py` 3/0/0, `test_a_prediction_comparison_is_reported_from_its_verified_table.py` 11/0/0
- `test_a_recorded_fact_carries_its_claim_only_for_the_bytes_it_names.py` 9/0/0, `test_a_restored_conclusion_states_every_primary_estimate.py` 12/0/0, `test_a_writer_failure_is_not_a_projection_error.py` 5/0/0, `test_a_writer_failure_is_reported_as_its_own_cause.py` 2/0/0, `test_a_writer_transport_failure_names_its_stop.py` 21/0/0, `test_an_owner_target_is_found_in_any_case.py` 2/0/0
- `test_bibtex.py` 20/0/0, `test_blocked_manuscript_analysis_artifacts.py` 2/0/0, `test_c11_reader_rendering_regressions.py` 3/0/0, `test_c31_manuscript_delivery.py` 10/0/0, `test_c38_reader_label_surfaces.py` 3/0/0, `test_c42_prediction_evidence_refill.py` 5/0/0
- `test_c72_prediction_metric_citation.py` 4/0/0, `test_c80_writer_budget_fallback.py` 3/0/0, `test_c87_prediction_metric_ownership.py` 5/0/0, `test_causal_delivery_gate.py` 7/0/0, `test_claim_placement_follows_plan_roles.py` 13/0/0, `test_cohort_and_diagnostic_facts_c68.py` 8/0/0
- `test_descriptive_question_coverage.py` 20/0/0, `test_descriptive_report_fact_reader_coordinates.py` 14/0/0, `test_descriptive_report_facts.py` 34/0/0, `test_editorial_critique_delivery.py` 17/0/0, `test_host_manuscript_numeric_authority.py` 8/0/0, `test_late_local_report_joint.py` 3/0/0
- `test_layout_only_figure_qa_write_phase_delivery.py` 1/0/0, `test_layout_qa_completion_reason_codes.py` 1/0/0, `test_manuscript_audit_repair_integrity_receipt.py` 2/0/0, `test_manuscript_covariate_aliases.py` 8/0/0, `test_manuscript_editorial_draft_delivery.py` 6/0/0, `test_manuscript_finding_classes.py` 45/0/0
- `test_manuscript_host_model_rosters.py` 9/0/0, `test_manuscript_quality.py` 54/0/0, `test_manuscript_registered_sentence_integrity.py` 17/0/0, `test_manuscript_repair_pass.py` 10/0/0, `test_manuscript_required_section_refill.py` 3/0/0, `test_manuscript_tables.py` 39/0/0
- `test_manuscript_truncation_and_baseline_host_fill.py` 9/0/0, `test_novelty_packet_registration.py` 1/0/0, `test_pdf_render.py` 9/0/0, `test_plan_owned_manuscript_results.py` 3/0/0, `test_post_binding_writer_recovery.py` 208/0/0, `test_prediction_manuscript_reporting.py` 7/0/0
- `test_publication_small_cells_are_listed_for_review.py` 58/0/0, `test_record_and_target_checklists.py` 28/0/0, `test_recorded_definition_host_repair.py` 14/0/0, `test_registered_demo_manuscript_source.py` 3/0/0, `test_registered_writer_fallback_delivery.py` 1/0/0, `test_replay_offline_repair_diagnostics.py` 9/0/0
- `test_replay_saved_writer_scaffold.py` 5/0/0, `test_reporting_package_boundary.py` 16/0/0, `test_reporting_write_phase_boundary.py` 9/0/0, `test_required_section_open_items.py` 1/0/0, `test_results_calls_each_declared_reader_table.py` 7/0/0, `test_review_number_binding_receipt.py` 3/0/0
- `test_the_owning_step_is_cited_beside_the_writers_own.py` 14/0/0, `test_u14_descriptive_manuscript_audit_and_repair.py` 4/0/0, `test_u31_manuscript_host_convergence.py` 12/0/0, `test_u32_pdf_language_and_source_name.py` 8/0/0, `test_u33_manuscript_completeness_and_dedup.py` 8/0/0, `test_u40_host_convergence_and_claim_feedback.py` 8/0/0
- `test_writer_authority_stop_after_refill.py` 2/0/0, `test_writer_digest_v2.py` 28/0/0, `test_writer_evidence_repair_fallback.py` 6/0/0, `test_writer_failure_recovery.py` 4/0/0, `test_writer_literature_citation_wrappers.py` 2/0/0, `test_writer_prompt_budget_recovery.py` 2/0/0
- `test_writer_repair_decision.py` 18/0/0, `test_deliverable_acceptance.py` 86/0/0, `test_execution_kernel_identity.py` 9/0/0, `test_replay_manuscript_gates.py` 5/0/0
- The merge batch's full segmented suite remains outside the unit's permitted pytest scope. `KNOWN_FAILURES.md` was left intact.

## Offline replay

- Ran `tools/replay_manuscript_gates.py <E1-archive> --scratch $TMPDIR --output <report>` at the older tip, base, and fix. With the supplied E1 artifacts, delivery remains unverified.
- Inspected all 83 corpus records. The manifest's recorded run paths and the tool's attribution resolver supplied 70 distinct archives. The remaining 13 entries had no recorded run or project and no expected manuscript delivery.
- Replayed the full attributable selection on base and fix using `tools/replay_manuscript_gates.py --corpus <private-selection> --scratch $TMPDIR --output <report>`. Compared the fix with `--compare <base-report>`.
- Base → fix. Passed 0 → 0, draft with open items 0 → 0, blocked 70 → 70, legacy incompatible 0 → 0, model call required 0 → 0. Newly blocked 0, newly delivered 0, changed reason sets 0.
- Every tracked reason count was unchanged. Protected-cohort proof missing 26 → 26, authority changed 0 → 0, unbindable numeric sentence 0 → 0, unsupported result claim 0 → 0, stale-placeholder removal 0 → 0, provenance digest mismatch 0 → 0. Full aggregate counts are in private scratch `c93-aggregate-report.json`.
- Original deliveries blocked by archive replay 6 → 6. Missing archive authority limits the merge evidence.

## Ratchets

- `_bind_and_review_manuscript` has 443 → 443 lines and `_draft_manuscript` has 485 → 485. The longest write-phase function has 485 lines. Kernel membership is 578 → 578 with identical paths.
- Sealed paths and execution rules were left intact.
