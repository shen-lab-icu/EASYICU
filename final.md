STATUS: DONE

## Cause and archive evidence
- Both RC3i run manifests record `ReportingPromptBudgetError` (E1 manifest.json:9334, E3 manifest.json:8484). Both failure receipts name `provider_budget` at diagnostics/research_pipeline_failure.json:12. This is the host 64,000-byte UTF-8 prompt ceiling checked before transport (agents/reporting.py:64,359 and agents/_support.py:538). The provider categorizer groups budget exceptions at providers/structured_diagnostics.py:29 and classifies HTTP 429 separately at :62. The source manifests record zero Writer transport failures (E1 source_run_manifest.json:262 and E3 source_run_manifest.json:345).
- Saved packet and digest sizes are directly measured. The packet is a provenance artifact. Section requests use scoped inputs (reporting/write_phase.py:1429 and :2007). Abstract request sizes below are offline reconstructions using archived plan, context, evidence references, digest, and preplan literature, with no outbound calls. Neither archive preserves the per-call transport receipts or the rejected message, so exact wire bytes and the failed request's output reservation are unavailable. Both tips specify 2,048 output tokens for Abstract (RC3 reporting/manuscript_sections.py:371 and C86 :359).

| Case | Saved digest bytes, RC3 → RC3i | Saved packet bytes, RC3 → RC3i | Reconstructed Abstract bytes, RC3 → RC3i → compact |
| --- | ---: | ---: | ---: |
| E1 g56 | 9,670 → 22,870 | 48,950 → 75,040 | 45,600 → 64,520 → 59,670 |
| E3 g6 | 32,040 → 32,050 | 68,270 → 68,960 | 63,190 → 65,710 → 61,100 |

- The first-parent review found the Writer ceiling unchanged across RC3. C9 added the longer landmark population instruction (reporting/population_selection.py:360 and reporting/manuscript_sections.py:976). C20's event-time digest addition is absent here, C21's Abstract addition applies to prediction, C29 moved the projection unchanged, and C43 exposed the typed Writer stop through the fallback route. C8 changed the separate shared-role budget. Most measured growth comes from E1 evidence (7,610 to 17,960 bytes) and context (9,550 to 12,640 bytes) and E3 literature (6,260 to 8,750 bytes). The archives cannot isolate an upstream unit for those input differences.

## Changes
- `agents/reporting.py` and `agents/writer_digest_projection.py` compact the optional guide and citation menu on retry. The section keeps its machine digest, cited owners and repair feedback, with the same input caps and output reservation.
- `reporting/manuscript_sections.py` allows one compact attempt after a local preflight stop, using the existing repair allowance. Failure reaches the existing strict host fallback. `reporting/writer_stop.py` projects the closed size diagnostic, and `agents/manuscript.py` forwards successful structural repair receipts.

## Offline corpus replay
Ran `tools/calibrate_manuscript_replay.py --corpus artifacts/corpus/corpus.json --proof-root <tmp_c50cal/proofs> --scratch "$TMPDIR/c86_replay" --explain --output <report> --diagnostics <details>` before and after. The second used `--compare "$TMPDIR/c86_replay/before.json"`. The calibrator invokes `tools/replay_manuscript_gates.py`. Coverage is about 20 of 80 entries after rounding. The selector admits attributable original passes and expected-draft records. The replay revalidates saved manuscripts without calling the Writer.

| Replay measure | Base | C86 | Change |
| --- | --- | --- | --- |
| Blocked, rounded | 20 | 20 | No record changed |
| Passed or draft with open items | 0 | 0 | No new delivery or downgrade |
| Newly blocked | — | 0 | None |
| Replay requiring a model call | 0 | 0 | None |
| Per-record `MANUSCRIPT_REGISTERED_LABEL_LEAK` count | Same | Same | 0 increases |
| Per-record `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE` count | Same | Same | 0 increases |
| Per-record `MANUSCRIPT_UNVERIFIED_EVIDENCE` count | Same | Same | 0 increases |
| Per-record `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` count | Same | Same | 0 increases |

## Tests and mutations
- Commands used `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest FILE -q --basetemp="$TMPDIR/bt_N"`, one file per invocation. New file `tests/research_agent/reporting/test_writer_prompt_budget_recovery.py` was red on base and green with the fix.
- `test_writer_compacts_oversized_packet_with_all_cited_facts` initially raised `ReportingPromptBudgetError`. Removing preflight in scratch failed the outgoing UTF-8 size assertion at test line 66. Bypassing citation-menu compaction also failed with the budget error.
- `test_irreducible_writer_packet_has_one_retry_then_bound_fallback` initially failed the attempt-count assertion. Removing budget-triggered retry in scratch failed the same assertion at test line 143. The fixed test verifies the typed receipt, zero provider calls and strictly bound fallback prose.
- Passing files are grouped below by directory. Each bare name denotes one `test_<name>.py` invocation.
- `tests/governance` · arch_measure, repository_hygiene, research_agent_module_graph (`-m ""`), static_architecture_policy
- `tests/research_agent/authority` · execution_kernel_identity
- `tests/research_agent/core` · agent_package_boundary, credentialed_egress_policy, outbound_diagnostic_envelope, package_dependency_directions, scientific_maturity, user_extensions
- `tests/research_agent/integration` · pipeline (Writer selection, `-m "" -k writer`), pipeline_report_legacy_finding_scope, writer_resume_scaffold
- `tests/research_agent/planning` · deliverable_acceptance, grouped_contrast_authority, reporting_prompt_budget, research_context_v2_prompts
- `tests/research_agent/providers` · provider_budget, provider_budget_runtime, real_llm_parsers
- `tests/research_agent/reporting`
  - a_draft_without_an_owner_section_is_the_writers_failure, a_manuscript_repair_tells_the_writer_what_to_fix, a_manuscript_states_the_population_it_analyzed, a_writer_failure_is_not_a_projection_error, a_writer_failure_is_reported_as_its_own_cause, a_writer_transport_failure_names_its_stop, c16_reader_article
  - descriptive_report_facts, editorial_critique_delivery, manuscript_baseline_coverage, manuscript_editorial_draft_delivery, manuscript_policy_composition, manuscript_quality, manuscript_sections
  - manuscript_truncation_and_baseline_host_fill, plan_driven_result_structure, post_binding_writer_recovery, publication_skills, recorded_definition_host_repair, registered_writer_fallback_delivery, replay_model_disclosure_and_reports
  - reporting_write_phase_boundary, required_section_open_items, the_survival_suite_states_the_design_it_executed, the_writer_is_told_a_claim_token_is_its_own_paragraph, u14_descriptive_manuscript_audit_and_repair, u33_manuscript_completeness_and_dedup, u40_host_convergence_and_claim_feedback
  - writer_egress_small_cell, writer_literature_citation_wrappers, writer_only_migration, writer_prompt_budget_recovery
- Ruff passed on all touched Python files. The execution kernel and architecture checks passed with the checked-in baselines. The full segmented suite remains batch-level verification.
