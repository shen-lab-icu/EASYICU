STATUS: DONE

## Finding

**Finding VERIFIED.** The base receipt stored the budget-derived or CPU-derived run default at `src/easyicu/api/extraction.py:9847` and `:9970`, and the native manifest copied it at `:9278`. The worker chose the stop-bound setup at `:5916`. The selector at `:10097` supplied the RSS receipt at `:10090` and module manifests at `:10209` and `:10375`. The stop-bound reason was added at `:302`. The synthetic mixed run reproduced the distinction using worker environment settings and manifest metadata.

## Changes

- `src/easyicu/api/extraction.py:9975` adds `resource_execution_limits_scope` with value `run_default` next to the existing limits. The map at `:10855` calls `_module_execution_limits` for each module in the result in sorted order. The same map determines the sorted `overridden_modules`, which is empty when all modules use the default. The native manifest forwards the fields at `:9279`, and the API docstring explains scope at `:9688`. Direct publication callers that supply a receipt without the new fields get null for those fields.
- `tests/core/test_extraction_module_execution_limits.py` checks mixed and default-only execution against the worker environment, module and RSS receipts, and the serialized native manifest. Workers produce synthetic empty outputs. The test fixture supplies the publication time-window policy for those outputs.

## Verification

One file per command with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider <file> --basetemp="$TMPDIR/bt_<n>"`. Adjacent runs used `--tb=no --show-capture=no -r fE`. The module graph and external-demo files used `-m ""`.

| Test in the new file | Base (`bt_1`) | Fixed (`bt_2`) | Scratch mutation and result |
| --- | --- | --- | --- |
| `test_mixed_module_limits_preserve_run_default` | FAIL, missing `module_execution_limits` at line 109 | PASS | In `bt_3`, use the run default in place of the per-module selector. FAIL at line 109, where the map must contain the stop-bound limit dict. |
| `test_default_module_limits_are_explicit_in_receipt_and_manifest` | FAIL, missing `module_execution_limits` at line 121 | PASS | In `bt_4`, remove the manifest projection of `module_execution_limits`. FAIL on the missing manifest field at line 121. In `bt_5`, remove the override-list difference filter. FAIL at line 125 on the expected empty list. |

The per-file command and result records are `$TMPDIR/c165_adjacent_commands.txt` and `$TMPDIR/c165_adjacent_results.tsv`.

- Core files that passed (names below use `tests/core/test_<name>.py`).
  - `api_module_ownership`, `bounds_drops_batch_invariant`, `bucket_fallback_publication`, `c123_extraction_resource_guard`, `c124_extraction_memory_snapshot`, `c128_eicu_other_scores_stop_bound`, `c137_stop_bound_engine_threads`, `c565_renal_history`, `concept_bounds_enforcement`, `concept_merge_empty_batch_slice`
  - `concept_value_kind`, `d10d_storage_delivery`, `d17w_declared_table_record_or_raise`, `d2_oom_evidence_only`, `d2_path_dependence_typed`, `d3_ledger_reject_policy`, `d3_oom_evidence_attribution`, `d3_resume_identity`, `d3_stream_events_reach_the_receipt`, `d3_stream_failure_typed`
  - `d4_driver_oom_attribution`, `d8c_stay_table_run_binding`, `data_correctness_regressions`, `derivation_context`, `duckdb_spill`, `eicu_dense_status`, `eicu_vasopressor_orders`, `ett_gcs_published_grid`, `every_death_time_label_says_whether_an_hour_can_be_read`, `export_publication`
  - `extract_chunk_cap`, `extract_module_grouping`, `extraction_audit_round5_aumc5`, `extraction_audit_round5_bnd5`, `extraction_audit_round5_eicu5`, `extraction_audit_round5_hirid5`, `extraction_audit_round5_ivl5`, `extraction_audit_round5_sic5`, `extraction_audit_round5_u5`, `extraction_audit_round5b_r6a`
  - `extraction_audit_round5b_r6l`, `extraction_audit_round5b_r6m`, `extraction_audit_round5b_r6v`, `extraction_audit_round5b_rb5`, `extraction_audit_round5b_ri5`, `extraction_audit_round5b_rr5_review`, `extraction_audit_round5b_ru5`, `extraction_audit_round5b_rv5`, `extraction_audit_round6_specimen_status`, `extraction_audit_round7_u7`
  - `extraction_audit_round7_v7`, `extraction_audit_round8_w8a`, `extraction_budget_execution`, `extraction_performance_p8`, `extraction_rss_downgrade`, `extraction_worker_failure_metadata`, `fio2_set`, `gcs_streamed_empty_airway_batch`, `grouped_web_sofa_gw1`, `icu_unit_type_concept`
  - `merge_receipt_followup`, `module_time_index_alignment`, `native_export_batching`, `native_export_deterministic_order`, `native_export_publication_diagnostics`, `native_grouped_export`, `native_grouped_export_sofa`, `outcome_assumption_flags`, `planner_opt_in_menu`, `r13_code_identity_provenance`
  - `r13_formal_run_receipt`, `r13_storage_read_receipt`, `reextract_native_export_v2`, `renal_urine_chem_module`, `resolver_call_lifetime`, `resolver_pool`, `s2hn_haemo_native`, `s2recr_vent_native`, `s732_support_exports`, `s732_tb1_cardiac_markers`
  - `s732_tb1_chemistry`, `s732_tb1_circulatory`, `s732_tb1_diuretic_nephrotoxin`, `s732_tb1_fluid_io`, `s732_tb1_gas_specimen`, `s732_tb1_haemo_advanced`, `s732_tb1_hematology`, `s732_tb1_inflam_detail`, `s732_tb1_renal_detail`, `s732_tb1_renal_urine_chem`
  - `s732_tb1_rrt_detail`, `s732_tb1_sedation_analgesia`, `s732_tb1_skipped`, `s732_tb1_vent_mechanics`, `s732_tb1_vis_inputs`, `s732fe_fluid_events`, `s732fe_interval_rates`, `s732sup2_thesis_support`, `s853_minute_resolution`, `s853c_subhour_rates_and_grid`
  - `seal_publication_closure_identity`, `seal_publication_run_start`, `selected_module_refresh`, `sepsis3_execution_mode_parity`, `sic_case_landmark_fields`, `sic_case_overlay_identity`, `sofa1_extraction_temporal_contract`, `sofa2_extraction_temporal_contract`, `source_bounds_audit_failures`, `special_dependency_process_isolation`
  - `special_output_column_order`, `stay_table_call_scope`, `stream_produced_concepts_batch_invariant`, `stream_resume_and_oom_evidence`, `urine_chemistry_uc1`, `value_coercion_counts`, `value_gate_publication`, `variable_stay_layout`
- Core files that passed with skips or pytest's default slow-test deselection.
  - `bucket_storage_b6`, `native_v2_all_modules_export`, `score_module_callback_total_contract`
- Skipped core files.
  - `eicu_isolated_batches_demo_local`, `variable_layout_demo_local`
- `test_score_module_callback_total_contract.py` initially had every case deselected by the default marker filter. Rerun with `-m ""` and `bt_302` passed with the source-native callback skips.
- Known environment failure in `test_s732sup4_pinned_thesis_support.py`. Base (`bt_300`) and patch (`bt_301`) reproduced the same failing cases with `frozen_hourly_contract_path_unconfigured`, listed in `KNOWN_FAILURES.md:17`.
- Governance and research-agent checks.
  - PASS `tests/governance/test_arch_measure.py`
  - PASS `tests/governance/test_repository_hygiene.py`
  - PASS `tests/governance/test_research_agent_module_graph.py`
  - PASS `tests/governance/test_static_architecture_policy.py`
  - PASS `tests/research_agent/authority/test_execution_kernel_identity.py`
  - PASS `tests/research_agent/core/test_package_dependency_directions.py`
- PASS `~/easyicu_dev9/venv311/bin/python -m ruff check --no-cache src/easyicu/api/extraction.py tests/core/test_extraction_module_execution_limits.py`

## Boundaries

The base and patched execution kernel membership lists match across all 578 paths. The diff contains the extraction module, new synthetic test file, and this report.
External eICU demo checks and real-source cases skipped for data isolation. The merge batch owns the full segmented suite.

| Corpus replay | Disposition |
| --- | --- |
| Archived manuscript corpus | Exempt under C165. The patch adds extraction receipt metadata only. |
