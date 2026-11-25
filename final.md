STATUS: DONE

Added feedback-only PI validators in `src/easyicu/pi_engine/validators_w2b.py` and registered them in `registry.py`. Each uses `EngineConfig.disabled_tools` and the existing advisory egress guard. The base validator modules, kernel membership, and sealed files are unchanged. New module 706 lines. Registry diff +4/-3. New test file 610 lines.

| Row | Finding code | Legacy owner reused (under `research_agent/`) | Test (omit `test_`) | Removed guard and result |
|---|---|---|---|---|
| 1 | `lossy_numeric_coercion`, `scalar_cast_before_reduction` | `gates/coercion_guard.py:92`, `gates/preflight.py:5246`, `gates/preflight.py:2859` | `script_owner[coercion,mask]` | Loss proof and mask reduction separately. Both fail. |
| 2 | `single_imputation_*` | `gates/preflight.py:6137` | `script_owner[imputation]` | Single-value imputation check. Fails. |
| 3 | `variable_aggregation_mismatch` | `audits/validators.py:191` | `typed_script_owner[aggregation]` | Concept usage audit. Fails. |
| 4 | `nominal_group_used_as_linear_term`, `nominal_group_read_as_ordered` | `audits/nominal_groups.py:550` | `typed_script_owner[nominal]` | Nominal terms check. Fails. |
| 5 | `variable_method_mismatch` | `gates/method_compatibility.py:2150` | `typed_script_owner[method]` | Method compatibility predicate. Fails. |
| 6 | `confidence_interval_method_mislabeled` | `gates/interval_method.py:169` | `script_owner[interval]`, `interval_display_label` | Statsmodels interval label check. Both fail. |
| 7 | `event_receipt_contradictory`, `event_absent_with_time`, `event_time_before_origin_reported`, receipt reconciliation codes | `review/step_semantics.py:246`, `review/step_semantics.py:307` | `event_receipt` | Each issue projection or before-origin predicate. All fail. |
| 8 | `registered_physiologic_exact_zero` | `research_context/builder.py:1363` via `reporting/manuscript_quality.py:175` | `physiologic_zero`, `versioned_research_context` | Physiological-zero receipt projection. All fail. |
| 9 | `trajectory_zero_imputation`, `trajectory_future_imputation` | `trajectory/contract.py:530` | `typed_script_owner[trajectory_zero,trajectory_future]` | Trajectory script audit. Both fail. |
| 10 | `target_trial_binding_incomplete` | `planning/target_trial_compile.py:540`, `planning/population_compile.py:472` | `target_trial` | Compile approval blockers. Fails. |
| 11 | `robustness_variant_repeats_primary` | `planning/robustness_independence.py:224` | `robustness_independence` | Variant independence predicate. Fails. |
| 12 | `recorded_definition_mismatch` | `reporting/manuscript_labels.py:2037` | `method_definitions` | Recorded definition audit. Fails. |
| 13 | `calibration_direction_mismatch` | `audits/manuscript_claims.py:58`, `audits/manuscript_claims.py:739` | `calibration_direction`, `bound_calibration_direction` | Typed direction comparison and bound audit separately. Both fail. |
| 14 | `sensitivity_count_mismatch` | `reporting/robustness_consistency.py:103`, `reporting/robustness_consistency.py:156`, `robustness/panel.py:1002` | `sensitivity_counts` | Sensitivity claim matcher. Fails. |
| 15 | `reader_display_label_issue` | `reporting/manuscript_labels.py:773` | `reader_labels`, `reader_display_labels` | Reader surface audit. Both fail. |
| 16 | `manuscript_section_incomplete` | `reporting/manuscript_quality.py:1750` | `manuscript_completeness` | Completeness finding filter. Fails. |
| 17 | `incomplete_literature_reference`, `unknown_literature_citation` | `reporting/manuscript_literature.py:201`, `reporting/manuscript_literature.py:683` | `manuscript_literature` | Bibliography completeness and unknown-key outputs. Fails. |
| 18 | `reporting_checklist_item_open` | `reporting/reporting_checklist.py:1710`, `reporting/reporting_checklist.py:1935` | `reporting_checklist` | Open-item status predicate. Fails. |
| 19 | `figure_privacy_issue` | `gates/figure_privacy.py:285`, `gates/figure_privacy.py:374` | `figure_privacy` | Figure table disclosure check. All fail. |
| 20 | `figure_source_mismatch` | `audits/figures.py:3893` | `figure_reconciliation` | Figure-to-table verdict. Fails. |
| 21 | `figure_claim_boundary_incomplete` | `reporting/figure_claim_boundaries.py:43` receipt from `reporting/figure_claim_boundaries.py:65` | `figure_boundaries` | Boundary receipt completeness predicate. Fails. |
| 22 | `figure_svg_layout_issue`, `figure_svg_value_missing` | `gates/visual_qa.py:225`, `gates/visual_qa.py:374` | `figure_visual_layout`, `figure_svg_numeric_annotations` | SVG layout and numeric audits separately. Both fail. |
| 23 | `question_requirement_unanswered` | `planning/question_requirements.py:3806` | `question_requirements` | Recorded judgment findings. Fails. |
| 24 | `typed_requirement_not_covered`, related non-covered states | `planning/requirement_typing/matcher.py:127` | `typed_requirement` | Typed non-covered decision branch. Fails. |
| 25 | `requested_deliverable_missing`, `excluded_deliverable_present` | `contracts/product_files.py:380` | `requested_deliverables` | Owner delivery-request decisions. Fails. |
| 26 | `replication_disclosure_issue` | `audits/publication.py:137` | `replication_claims` | Publication claim audit. Fails. |
| 27 | `concept_dictionary_drift` | `concept_dict_audit.py:225` | `dictionary_drift` | Recorded dictionary comparison. Fails. |

**Remaining coverage.** Row 9 covers script imputation and future-value leakage. Membership, refit stability, and outcome-cluster replay require restricted cohort rows. Row 19 screens supplied aggregate tables and visible text. File-bound figure egress remains with its owner. Row 20 compares typed aggregate results tables. Row 21 consumes the typed boundary audit. Rebuilding the inventory and binding it to exact live files require legacy figure artifact authority. Row 22 covers deterministic editable SVG QA.

**Fail-first and mutation.** Every case failed the positive finding-code membership assertion at `tests/pi_engine/test_w2b_validators.py:57` with the base registry loaded from Git. Every case passed at the tip, including clean, individual disable, guard and owner-agreement checks. Each scratch mutation above restored the same assertion failure, while keeping registration, parameter validation and the egress guard active.

**Replay.** Ran `tools/replay_manuscript_gates.py --corpus ~/easyicu_dev9/demo_drive/corpus_s1972.json` offline at the base and with a private advisory hook on the final code. The comparison found no newly blocked manuscripts, no reason changes, and identical delivery totals for both passed and watermarked drafts.
- Advisory manuscript counts rounded to 10 are `figure_privacy_issue` 10, `reporting_checklist_item_open` 10. Suppressed codes are `event_time_before_origin_reported`, `figure_svg_layout_issue`, `incomplete_literature_reference`, `manuscript_section_incomplete`, `question_requirement_unanswered`, `reader_display_label_issue`, `recorded_definition_mismatch`, `requested_deliverable_missing`. No adapter errors.
- Replayed checks when compatible artifacts were present in the allowlisted snapshot. Figure source reconciliation, figure claim boundaries, target-trial compilation, typed requirements and replication lacked those inputs in the snapshot.
- Evidence in `$TMPDIR/c189_replay_verdict.json` and `$TMPDIR/c189_advisory_versioned_counts.json`. The hook at `$TMPDIR/c189_replay_advisory.py` invokes the original CLI with `--compare`.

**Tests.** Ran `$HOME/easyicu_dev9/venv311/bin/python -m pytest <file> -q -p no:cacheprovider --basetemp=$TMPDIR/bt_<run>` with the unit PYTHONPATH, one file per command. All PI files, the owner tests and the requested governance checks passed, including module graph with `-m ""`, dependency directions, and kernel identity. Per-file commands and results are in `$TMPDIR/c189_{adjacent,pi_and_governance,owner_extra}{,_commands}.log`.
- Failing-first, passing and scratch mutation logs are `c189_failing_first_verified.log`, `c189_versioned_new.log` and `c189_mutation_verified.log` under `$TMPDIR`.
- `lint-imports --no-cache` and `ruff check --no-cache` on the edited Python files passed. Repository-wide Ruff reported violations only in unchanged scripts and `tools/formal/memgate.py`.
- `tools/pi_engine/run_engine_pi.sh DE1 $TMPDIR/c189_stub_e2e_final --stub --synthetic` passed. The full segmented merge-batch suite is outside this unit's test scope.
