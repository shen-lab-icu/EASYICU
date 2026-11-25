STATUS: STOP archived corpus selection unavailable

## Changes and coverage
- `src/easyicu/pi_engine/validators_w2.py` (759 lines) adds guarded scientific feedback over ResultsDocument and typed tool arguments for facts the document does not store.
- `src/easyicu/pi_engine/registry.py` (128 lines, +26/−2) registers W2 under the validator receipt group. The `validators_w2` ablation filters that extension. Finding fields pass through the existing privacy guard as metadata.
- `src/easyicu/pi_engine/contracts.py` (127 lines, +1) adds the ablation selector. `tests/pi_engine/test_w2_validators.py` (344 lines) exercises guarded dispatch. Product additions are within the 900-line budget.
- DESIGN_CARRYOVER.md mapping by line. Timing → 64–66, 71, 94. Adjustment → 66, 74–75, 94. Plausibility → 83–85. Table 1 → 63, 69, 89, 104.
- Causal prose → 101. Requested effect scale → 117. Cox PH → 49, with timing and PH contributing to 86. Viability and observed levels → 62, 70. Bound source and requested outcome definition → 73.
- Balance and prediction split → 86–88. Exposure partition → 90. Sensitivity tier and null inclusion → 100 for variants declared comparable by the caller.
- Reused `validators.py:111`, `:116`, `:153`, `:227`, `:348`, `research_agent/concept_availability.py:218`, `contracts/manuscript_sentence_context.py:98`, `:188`, `review/causal_audit.py:136`, `validity_signals.py:61`, `contracts/exposure_group_rules.py:169`, `contracts/effect_scale.py:82`, `reporting/robustness_consistency.py:273`.

## Not implemented
- 63, 69 (remaining) — not implemented: parquet schema/row reconciliation and downstream subset provenance. W2 checks typed flow, primary and Table 1 counts. Existing flow validator handles sequential arithmetic.
- 67–68, 72, 73 (remaining) — not implemented: trial compiler bindings, extraction bindings/units, dictionary digests and database-concept availability require extraction receipts or registry provenance.
- 76–82 — not implemented: estimator and aggregation compatibility, categorical encoding, preprocessing leakage, CI provenance, coercion and imputation require typed method inputs or execution provenance.
- 83, 85–86 (remaining) — not implemented: cluster partitions, cross-artifact quantity reconciliation, survival curves, prediction calibration, phenotyping stability and complete-case missingness need linked artifacts. W2 checks explicitly crude rates against counts and declared units.
- 87–89 (remaining) — not implemented: independent verification of split overlap, unique units, probability/class/calibration/confusion consistency, Table 1 group assignment, standardized differences and summary/test pairings need prediction or table provenance. W2 checks the declared split, observed contrast levels and aggregate Table 1 group totals.
- 91–93, 94 (remaining) — not implemented: variant independence, trajectory validation, indicator/timestamp contradictions, competing-risk handling and causal identification disclosures require design or execution evidence.
- 95–99 — not implemented: numeric binding and identity, prediction metric and calibration claims, and verified independent-variant counts. The PM3 numeric audit remains available for existing binding coverage.
- 100 (remaining) — not implemented: automatic discovery of eligible variants requires recorded estimand and sensitivity bindings.
- 102–103, 105–108 — not implemented: manuscript labels and clinical definition wording, completeness, integrity/style classification, citation verification and reporting checklists require manuscript or bibliography coverage beyond the W2 causal audit.
- 109–116, 118–119 — not implemented: figure claims/data/rendering/privacy, replication disclosure, license profiles, typed question and delivery coverage, and physiological-zero evidence require artifact or plan bindings.

## Tests and replay
- The failing-first run used the final W2 file against base `ff2efeaaa` registry and contracts in a scratch overlay. All cases failed assertions with W2 unregistered (90 rounded). On the current branch all passed (90 rounded), including all PMP overclaim paraphrases. The secondary-contrast case also failed before the primary-fit restriction.
- Each file ran as `~/easyicu_dev9/venv311/bin/python "$TMPDIR/w2_test_report.py" FILE --basetemp="$TMPDIR/bt_NAME"`, with required PYTHONPATH. The scratch wrapper calls pytest with `-q --tb=no -p no:cacheprovider` and reports aggregate outcomes.
- The passing PI files were `test_m1c_results.py`, `test_m4_endpoints.py`, `test_m4_registry.py`, `test_m4_workspace.py`, `test_m5_guard.py`, `test_m5_sandbox.py`, `test_pe8_carryover.py`, `test_pm1a_data.py`, `test_pm1b_methods.py`, `test_pm2_skills.py`, `test_pm3_validators.py`, `test_pm7_harness.py`, `test_pmp_paraphrase_set.py`, `test_pmr_roles_and_workflow.py`, `test_pmr_subagent_guard.py`, `test_w2_validators.py`.
- `test_m4_copilot.py::test_pi_copilot_turn_uses_the_python_catalog_and_records_a_guarded_call` failed on base and branch (PM4t stub roster). `KNOWN_FAILURES.md` was left as supplied. Full merge-batch suite remains outside the specified files.
- Dependency, governance and lint passed for `test_package_dependency_directions.py`, `test_static_architecture_policy.py`, `test_research_agent_module_graph.py -m ""`, `test_repository_hygiene.py`, `test_arch_measure.py`, and `ruff check --no-cache src/easyicu/pi_engine tests/pi_engine`.
- The offline replay command `tools/replay_manuscript_gates.py --corpus replay_baseline.json` returned `replay_invocation_failed`. The checked-in baseline has hashed outcomes. Matching archive paths were unavailable under the configured pilot root. Corpus delivery deltas and manuscript-level attribution remain unverified.
- A synthetic saved-manuscript fixture replayed on base and branch with identical delivery outcomes and reasons. It had no new blocks. W2 adds advisory checks only and has no delivery-gate dependency.

## Mutation proof
Each mutation disabled its named product predicate in a scratch copy and broke the corresponding assertion. All cases passed the unmodified W2 invocation. The private `$TMPDIR/w2_mutations.summary` records every failing pytest case.

| Removed predicate or guard | Assertion that failed |
|---|---|
| Fixed exposure availability, eligibility timing, outcome-dependent eligibility, anchor mismatch, reversed window and static risk-set entry | `test_timing` expected its respective finding code for each case. |
| Registered or declared outcome feature, outcome-window overlap, mediator, collider, exposure constituent and late static feature | `test_adjustment` expected its respective finding code for each case. |
| Negative or excessive events, inverted/zero-width CI, point outside CI, low EPV, nonpositive ratio, invalid fraction/percentage and p-value | `test_plausibility` expected its respective finding code for each case. |
| Crude rate versus typed counts, Table 1 versus analysis, final flow versus analysis, group sum versus overall | `test_observed_prevalence_scale`, `test_table_one` and the native-table case expected their mismatch code. |
| Asserted causal/independence language | All finding-labelled `test_causal_paraphrases` cases lost the required finding. Removing the requirement for an assertion instead caused all clear paraphrases to report a finding. |
| Observational design scope, disclaimer exclusions, time-varying exemption and declared Table 1 scope | `test_randomized_design_is_clear`, `test_causal_disclaimers`, `test_explicit_time_varying_exposure` and the native-table scope assertion produced unwanted findings. |
| Missing requested scale and Cox model without bound diagnostic | `test_effect_measure`, `test_cox_diagnostics` and `test_cox_checks_each_model` expected their missing-evidence code. |
| Requested scale restricted to the primary fit by default | `test_effect_measure_binds_primary_contrast` lost the missing-scale finding because a secondary result supplied it. |
| Cohort size, minority events, observed predictors and observed contrast variation | `test_viability` expected its respective finding code for each case. |
| Bound database, outcome variant, incomplete balance, residual imbalance, subject overlap and prediction split unit | The corresponding `test_bound_source`, `test_requested_outcome_definition`, `test_validity_balance` and `test_validity_prediction_split` code assertions failed. |
| Threshold overlap, uncovered domain and unreachable group | `test_grouping` expected its respective finding code for each case. |
| Sensitivity tier and interval null inclusion | Both corresponding `test_robustness_tier` assertions failed across the tier cases. |
| Unreadable artifact conversion, ablation filter and findings-field privacy projection | `test_unreadable_artifact_returns_feedback` lost advisory status, `test_ablation_hides_tools` saw the tools, and `test_advisory_fields_pass_the_same_privacy_guard` lost the blocked status. |
