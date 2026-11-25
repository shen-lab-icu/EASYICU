STATUS: DONE

Added W6 adapters in `src/easyicu/pi_engine/`, one registry roster edit, and `tests/pi_engine/test_w6_tools.py` (428 test lines). The 897 product lines are split across `tools_methods_w6.py` (375), `tools_methods_w6_extended.py` (297), `tools_w6_common.py` (89), `tools_w6_trial.py` (71), and `tools_w6_validation.py` (65).
All tools use the `methods` group and have per-tool toggles. They write per-call aggregate JSON under `results/` and return the same aggregates through guarded dispatch. Multiplicity accepts precomputed aggregate p-values. The panel tool publishes construction diagnostics, and the Cox tool takes a private start/stop table. External validation uses typed cohort bindings. Its parity test substitutes synthetic intake at the binding boundary, and the existing external executor tests cover actual binding verification.

| Carry-over row | Tool | Existing owner | W6 test | Scratch mutation and assertion that failed |
|---|---|---|---|---|
| Competing risks | `pe_methods_competing_risks` | `competing_risks.estimate_cif`, `cif_difference`, `fit_fine_gray`, `gray_test.gray_test` | `test_competing_risks` | Swap CIF cause → group CIF estimate |
| RMST | `pe_methods_rmst` | `rmst.rmst`, `rmst_difference` | `test_rmst` | Shorten contrast tau → RMST difference |
| Multiplicity | `pe_methods_multiple_testing` | `multiple_testing.build_multiple_testing_report` | `test_multiple_testing` | Merge family labels → BH-adjusted p-value |
| DeLong | `pe_methods_delong_auc` | `delong_auc.delong_auc_ci`, `delong_test` | `test_delong_auc` | Force default alpha → AUROC lower bound |
| Decision curve | `pe_methods_decision_curve` | `decision_curve.net_benefit_curve` | `test_decision_curve` | Shift threshold → net benefit row |
| Prediction validation | `pe_methods_prediction_validation` | `prediction_validation.evaluate_binary_predictions`, `prediction_model_executor._bootstrap_pipeline_validation` | `test_prediction_validation` | Change bootstrap seed → AUROC optimism metrics |
| External validation | `pe_methods_external_validation` | `prediction_validation.run_external_validation`, `typed_cohort_source.validation_source_from_binding` | `test_external_validation` | Change recalibration mode → intercept |
| Doubly robust | `pe_methods_doubly_robust` | `doubly_robust.aiptw_ate`, `positivity_diagnostics` | `test_doubly_robust` | Reverse treatment in fit → ATE |
| Parametric g-formula | `pe_methods_gformula` | `gformula.gformula_ate` | `test_gformula` | Increase bootstrap replicates → ATE lower bound |
| Missing data | `pe_methods_missing_data` | `missing_data.multiple_impute`, `tipping_point_analysis`, `rubin_pool` via `model_matrix._pool_association` | `test_missing_data` | Change imputation seed → pooled odds ratio |
| Complete-case IPW | `pe_methods_ipw_missing` | `ipw_missing.fit_ipw_complete_case_sensitivity` | `test_ipw_missing` | Reset truncation quantiles → weighted effect |
| Exposure panel | `pe_methods_time_varying_panel` | `time_varying_exposure.build_early_running_max_exposure_panel` | `test_time_varying_panel` | Select alternate exposure → rounded panel volume |
| Time-varying Cox | `pe_methods_time_varying_cox` | `time_varying_exposure_cox.fit_cluster_robust_time_varying_cox` | `test_time_varying_cox` | Reverse covariate mapping → first hazard ratio |
| Subgroups | `pe_methods_fairness` | `fairness.run_subgroup_analysis` | `test_fairness` | Reverse predictor direction → first subgroup odds ratio |
| Ordered trends | `pe_methods_ordered_trends` | `ordered_trends.wilson_interval`, `cochran_armitage_trend`, `jonckheere_terpstra_trend` | `test_ordered_trends` | Reset alternative → Cochran–Armitage p-value |
| Target trial | `pe_methods_target_trial` | `target_trial.reconcile_eligibility`, `check_time_zero`, `evaluate_dynamic_regime` | `test_target_trial` | Reset confidence level → regime lower bound |

The line budget deferred clone–censor–weight, longitudinal MSM, hospital mortality follow-up, patient grouping, cohort granularity, source status, construct answerability, and run-receipt provenance. The webserver source recommendation belongs with its owner because PI cannot import webserver.
**Failing first and mutation proof.** Base registry overlay at `570fc98b7` failed every new case, including registry, toggles and validation. The current suite passed. Every scratch mutation above failed the corresponding owner comparison after guarded dispatch succeeded. Logs under `$TMPDIR/w6-mutation/` record the base and mutant runs.
**Tests.** Used `~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=no -p no:cacheprovider --basetemp="$TMPDIR/bt_<n>" <file>` with the prescribed `PYTHONPATH`, one file per command.
- All `tests/pi_engine/test_*.py` passed, including the new suite and the existing registry and harness tests. File outcomes are in `$TMPDIR/w6-pi-final.tsv`.
- The owner files below all passed. Paths are under `tests/research_agent/`.
  - core/ — `test_a_prediction_is_compared_with_an_existing_score_on_the_same_stays`, `test_an_auroc_interval_follows_how_its_rows_depend`, `test_critical_care_outcome_types`, `test_decision_curve`, `test_delong_auc`, `test_fine_gray`, `test_gray_test_matches_the_cmprsk_kernel`, `test_method_input_integrity`, `test_multiple_testing`, `test_ordered_trends`, `test_patient_survival_estimator_equivalence`, `test_prediction_external_validation`, `test_prediction_model_executor`, `test_prediction_outcome_spelled_as_logical`, `test_prediction_subgroup`, `test_rmst`, `test_survival_method_extensions`, `test_the_helper_the_prompt_names_publishes_its_own_shape`, `test_time_varying_exposure`, `test_time_varying_exposure_cox`, `test_typed_cohort_class_policy`.
  - execution/ — `test_imputation_outcome_transport`, `test_landmark_survival_runtime_budget`, `test_longitudinal_g_methods`, `test_prediction_external_executor`, `test_prediction_fold_imputation`, `test_reviewed_imputation_runners`, `test_rmst_executor`, `test_ipw_missing_robustness_replay`.
  - gates/ — `test_ordered_stratified_contract`, `test_prediction_validation_owner`.
  - methods/ — `test_multiple_imputation`.
  - planning/ — `test_host_action_robustness`, `test_missing_fairness_hypothesis`.
  - Research agent root — `test_competing_risks_kernel`, `test_doubly_robust_p2skeleton`, `test_dtr_regime_x9q4z2`, `test_gee_mixed_gam_gray_nomogram_v9k4m7`, `test_msm_gformula_x9q4z2`, `test_target_trial_p2skeleton`.
  - authority/ — `test_prediction_validation_provenance`.
- Static architecture, module graph (`-m ""`), repository hygiene, architecture measurements, dependency directions, execution-kernel identity and replay tests passed. File outcomes are in `$TMPDIR/w6-gov-final.tsv`.
- `lint-imports --no-cache`, Ruff on changed Python files, and `git diff --cached --check` passed. `tools/pi_engine/run_engine_pi.sh DE1 "$TMPDIR/w6-stub" --stub --synthetic` exported the package.
- No existing manuscript gates changed. The new checks are tool-input and disclosure-support checks. `tools/replay_manuscript_gates.py` matched the base on the synthetic archive with no new blocks or lost deliveries. The archived corpus input roster was unavailable in the unit, so an actual corpus comparison remains unverified. Full segmented testing remains with the merge batch.
