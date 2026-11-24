# EasyICU research-agent analysis-method suite

_Generated from `easyicu.research_agent.planning.analysis_method_suite`. Do not edit by hand — edit the registry and regenerate._

`capability_registry` declares the ONE primary estimand per family. This matrix declares the **full standard method suite** a reviewer expects for each family, and how each method is produced:

- **Tier** — `primary` (the reported estimand) · `standard_supporting` (diagnostics/robustness a reviewer routinely expects) · `exploratory` (optional deeper add-on, labelled as such) · `planned` (recognised, not yet implemented — fails closed, never approximated).
- **Implementation** — deterministic (source-data-backed runner/panel) · LLM-coded (value-provenance verified) · planned.

A `planned` method carries no runner. It must fail closed if requested as a primary estimand — e.g. competing-risks CIF is never answered with a Cox HR.

## Reviewed Planner → Coder resource bindings

These exact coordinates are published to Planner through the scientific-action catalog and selected into Coder authority when that action is chosen. A reviewed kernel remains Coder-generated unless a deterministic runner is named above; the binding does not upgrade its claim ceiling.

| Scientific action | Reviewed kernels | Runtime packages |
| --- | --- | --- |
| `data_preparation.outlier_rules` | `missing` | — |
| `data_preparation.window_aggregation` | `missing` | — |
| `data_preparation.unit_harmonisation` | `missing` | — |
| `data_preparation.missing_data` | `missing_data` | — |
| `data_preparation.scaling_coding` | `missing`, `rcs_dose_response` | — |
| `time_to_event.cox_hr` | — | `lifelines` |
| `time_to_event.km_logrank` | — | `lifelines` |
| `time_to_event.ph_check` | `ph_schoenfeld` | `lifelines` |
| `time_to_event.rmst` | `rmst` | — |
| `time_to_event.competing_risks_cif` | `competing_risks`, `gray_test` | `lifelines` |
| `causal_emulation.iptw_or` | `propensity_weighting` | — |
| `causal_emulation.propensity_adjustment` | `propensity_weighting` | — |
| `causal_emulation.doubly_robust` | `survival_inputs`, `doubly_robust` | — |
| `causal_emulation.mediation` | `mediation` | — |
| `causal_emulation.g_methods` | `msm`, `gformula` | — |
| `association.mixed_effects` | `mixed_effects` | `statsmodels` |
| `association.gee` | `gee` | `statsmodels` |
| `association.proportional_odds` | — | `statsmodels` |
| `association.free_days` | — | `statsmodels` |
| `association.count_outcome` | — | `statsmodels` |
| `association.rcs_spline` | `rcs_dose_response` | — |
| `prediction.delong_ci` | `delong_auc` | — |
| `prediction.benchmark_comparison` | `delong_auc` | — |
| `prediction.decision_curve` | `decision_curve` | — |
| `prediction.feature_attribution` | — | `shap` |
| `prediction.conformal_intervals` | `conformal` | — |
| `prediction.external_validation` | `prediction_validation` | — |
| `prediction.reclassification` | `reclassification` | — |
| `prediction.dynamic_prediction` | `dynamic_prediction`, `temporal_features` | `sklearn` |
| `phenotyping.early_subtype_assignment` | `subtype_assignment` | `sklearn` |
| `phenotyping.mixed_effects_growth` | `mixed_effects` | `statsmodels` |

## Data preparation

| Method | Tier | Implementation | Produces | Runner |
| --- | --- | --- | --- | --- |
| Plausibility ranges and winsorization | standard_supporting | deterministic ✅ | data_preparation_provenance.json: outlier rule and removed/capped counts | `methods.missing` |
| Time-window aggregation | standard_supporting | deterministic ✅ | data_preparation_provenance.json: window, function and measurement counts | `methods.missing` |
| Unit harmonisation status | standard_supporting | deterministic ✅ | data_preparation_provenance.json: captured per-database unit conversion status | `methods.missing` |
| Complete case and multiple imputation | standard_supporting | deterministic ✅ | pooled coefficients, within/between variance, df, FMI and aggregate diagnostics in data_preparation_provenance.json | `methods.missing_data` |
| Standardization, reference coding and spline knots | standard_supporting | deterministic ✅ | model design columns and data_preparation_provenance.json: reviewed scaling/coding choices | `methods.missing` |

## Survival / time-to-event

| Method | Tier | Implementation | Produces | Runner |
| --- | --- | --- | --- | --- |
| Cox proportional-hazards hazard ratio | primary | deterministic ✅ | host-bound Cox result + PH diagnostic + digest receipt | `survival_primary_cox` |
| Kaplan-Meier curves + log-rank by exposure | standard_supporting | deterministic ✅ | kaplan_meier curve data + log-rank; KM panel | `time_to_event` |
| Proportional-hazards check (Schoenfeld residuals / PH test) | standard_supporting | deterministic ✅ | schoenfeld_test.csv (covariate, chi2, p) + schoenfeld_plot (diagnostics panel slot) | `survival_primary_cox` |
| Subgroup hazard ratios / interaction forest | standard_supporting | LLM-coded ⚠️ | subgroup HR forest | — |
| Restricted mean survival time (RMST) | standard_supporting | deterministic ✅ | rmst_summary.csv (group rmst/ci + difference) + receipt | `signed_rmst_contrast` |
| Competing risks: Aalen-Johansen CIF, Gray, cause-specific Cox and Fine-Gray | standard_supporting | deterministic ✅ | group CIF + Gray test + cause-specific Cox HR + Fine-Gray subdistribution HR + digest receipt | `survival_primary_cox` |
| Time-varying coefficients / landmark survival | planned | planned ⛔ | time-varying HR / landmark curves | — |

## Causal inference / target-trial emulation

| Method | Tier | Implementation | Produces | Runner |
| --- | --- | --- | --- | --- |
| Baseline propensity weighting or matching | primary | deterministic ✅ | Causal effect with robust confidence interval, propensity overlap, and SMD before and after adjustment | `baseline_propensity_primary` |
| Covariate balance before and after weighting | standard_supporting | deterministic ✅ | covariate_balance.csv and source-bound covariate_balance_receipt.json | `covariate_balance` |
| Positivity / overlap (propensity distribution + trimming) | standard_supporting | LLM-coded ⚠️ | propensity distribution + trimming report | — |
| Propensity-score matching / stabilised weighting diagnostics | standard_supporting | LLM-coded ⚠️ | propensity scores + matched pairs or stabilised weights + SMD balance table | — |
| E-value (sensitivity to unmeasured confounding) | standard_supporting | deterministic ✅ | e_values.csv (term, odds_ratio, ci, e_value, e_value_lower_bound) | `sensitivity` |
| Negative-control outcome / exposure | standard_supporting | LLM-coded ⚠️ | negative-control contrast | — |
| Doubly-robust AIPTW sensitivity | exploratory | LLM-coded ⚠️ | AIPTW ATE + influence-function SE/CI + positivity diagnostics | — |
| Product-method mediation sensitivity | exploratory | LLM-coded ⚠️ | natural direct/indirect/total effect table + bootstrap intervals | — |
| Longitudinal MSM / point-intervention g-formula | exploratory | deterministic ✅ | g_method_estimates.csv + g_method_weight_diagnostics.csv + g_method_receipt.json + g_method_checklist.md | `time_varying_g_methods` |

## Association (general + graded ordinal / dose-response)

| Method | Tier | Implementation | Produces | Runner |
| --- | --- | --- | --- | --- |
| Linear mixed model for repeated outcomes | standard_supporting | deterministic ✅ | aggregate repeated_measure_effects.csv + repeated_measure_diagnostics.csv + repeated_measure_profile.csv | `repeated_measures` |
| GEE for repeated binary or continuous outcomes | standard_supporting | deterministic ✅ | aggregate repeated_measure_effects.csv + repeated_measure_diagnostics.csv + repeated_measure_profile.csv | `repeated_measures` |
| Ordinal dose-response (OR per +1 stage, per-stage forest, monotonicity) | primary | LLM-coded ⚠️ | agent-declared ordered trend + dose_response.csv; deterministic forest | — |
| Adjusted association (binary / continuous / ordered / free-days / count) | primary | deterministic ✅ | host-bound adjusted effect + typed model/coefficient contract + deterministic forest | `adjusted_association_estimates` |
| Proportional odds for ordered outcomes | standard_supporting | LLM-coded ⚠️ | common OR and CI + proportional-odds score test + ordered bar summary | — |
| Support-free days with explicit death scoring | standard_supporting | LLM-coded ⚠️ | aggregate derivation audit + median/IQR + ordered distribution + common OR and CI | — |
| Poisson or negative-binomial count association | standard_supporting | LLM-coded ⚠️ | rate ratio and CI + dispersion test + exposure/offset receipt | — |
| Multiple adjustment sets (crude / minimal / full) | standard_supporting | LLM-coded ⚠️ | nested-model effect table | — |
| Effect modification / interaction + subgroup forest | standard_supporting | deterministic ✅ | interaction test + subgroup forest | `baseline_association` |
| Missing-data audit + complete-case vs imputation sensitivity | standard_supporting | deterministic ✅ | missingness_summary.csv + sensitivity contrast | `missing_data` |
| Multiple-testing correction (FDR / Bonferroni) | standard_supporting | deterministic ✅ | adjusted p-value table | `multiple_testing` |
| Restricted cubic spline dose-response (continuous exposure) | standard_supporting | LLM-coded ⚠️ | spline_dose_response.csv (x, log_or, ci) + spline panel | — |
| E-value (sensitivity to unmeasured confounding) | standard_supporting | deterministic ✅ | e_values.csv | `sensitivity` |
| Robustness panel (alternative specifications) | exploratory | deterministic ✅ | robustness_panel.csv | `robustness_sensitivity` |

## Prediction / risk modelling

| Method | Tier | Implementation | Produces | Runner |
| --- | --- | --- | --- | --- |
| Discrimination + calibration (AUROC + calibration curve) | primary | LLM-coded ⚠️ | AUROC + calibration curve + ROC panels (figure deterministic) | `prediction` |
| Calibration slope/intercept + Brier score | standard_supporting | LLM-coded ⚠️ | calibration metrics row; Brier annotated on the calibration panel when present | — |
| DeLong CI / test on AUROC | standard_supporting | LLM-coded ⚠️ | auroc_delong.csv (auroc, ci_low, ci_high [, comparison p]) | — |
| Comparison with an existing score on the same stays | standard_supporting | deterministic ✅ | benchmark_comparison.csv (per comparator: both AUROCs, their paired difference and interval; calibration side by side when compared; the comparator's information window) | `static_prediction_model` |
| Decision-curve analysis / net benefit (DCA) | standard_supporting | LLM-coded ⚠️ | decision_curve.csv (threshold, net_benefit, net_benefit_all) | — |
| Sensitivity/specificity/PPV/NPV at clinical thresholds | standard_supporting | LLM-coded ⚠️ | threshold_metrics.csv; confusion matrix at chosen thresholds | — |
| Feature attribution (SHAP / permutation importance) | standard_supporting | LLM-coded ⚠️ | feature_importance.csv; beeswarm/bar summary | — |
| Subgroup prediction performance | standard_supporting | deterministic ✅ | per-subgroup performance table | `prediction_subgroup_performance` |
| Internal validation (bootstrap optimism / cross-validation) | standard_supporting | LLM-coded ⚠️ | internal-validation performance table | — |
| Conformal prediction intervals | exploratory | LLM-coded ⚠️ | conformal coverage table | — |
| External / cross-database validation | standard_supporting | deterministic ✅ | per-database external performance, spline calibration figure, decision curve, case mix and TRIPOD map; separate recalibration | `prediction_external_validation` |
| Net reclassification / IDI vs a baseline model | exploratory | LLM-coded ⚠️ | bootstrap categorical/continuous NRI + IDI table | — |
| Dynamic / landmark prediction (time-updated risk) | primary | LLM-coded ⚠️ | landmark performance over time | — |

## Phenotyping / clustering (cross-sectional + longitudinal trajectory)

| Method | Tier | Implementation | Produces | Runner |
| --- | --- | --- | --- | --- |
| Cluster solution + stability (cross-sectional subphenotypes) | primary | LLM-coded ⚠️ | cluster assignments + stability; heatmap + stability + outcome-by-cluster figure (deterministic) | `phenotyping` |
| Number-of-clusters selection (silhouette / gap / BIC) | standard_supporting | LLM-coded ⚠️ | k-selection criterion curve | — |
| Stability / reproducibility (bootstrap, consensus, adjusted Rand) | standard_supporting | LLM-coded ⚠️ | stability report | — |
| Typed trajectory-cluster stability refits | standard_supporting | deterministic ✅ | digest-bound stability specification, refit ledger, adjusted-Rand table, aligned assignments, and freeze/report decision | `trajectory_cluster_stability` |
| Cluster sizes + degenerate-cluster flag | standard_supporting | deterministic ✅ | cluster_sizes.csv and source-bound cluster_sizes_receipt.json | `cluster_sizes` |
| Outcome-by-cluster descriptive comparison | standard_supporting | deterministic ✅ | outcome_by_cluster.csv with clinical/outcome rows, observed denominators and missing counts | `phenotype_comparison` |
| Trajectory-feature clustering | primary | LLM-coded ⚠️ | agent-declared feature representation + cluster assignments + silhouette/stability/size QC + outcome-by-trajectory | `phenotyping` |
| Early-feature assignment to frozen trajectory subtypes | exploratory | LLM-coded ⚠️ | held-out subtype probabilities + balanced accuracy/macro-F1/log-loss/multiclass-Brier + calibration/confusion/coefficient tables | — |
| LCGA / group-based trajectory modelling (GBTM) | planned | planned ⛔ | latent-class trajectory model | — |
| Mixed-effects growth curves | exploratory | deterministic ✅ | aggregate growth fixed effects, random-effect covariance, ICC at time zero and observed time profiles | `repeated_measures` |
| DTW / time-series distance clustering | planned | planned ⛔ | DTW distance clustering | — |
| Landmark trajectory prediction | planned | planned ⛔ | landmark trajectory-prediction model | — |

## Descriptive / measurement audit

| Method | Tier | Implementation | Produces | Runner |
| --- | --- | --- | --- | --- |
| Descriptive summaries / Table 1 / measurement-process audit | primary | LLM-coded ⚠️ | descriptive summary table (bound); base figure deterministic | — |
| Baseline-characteristics table (Table 1) | standard_supporting | LLM-coded ⚠️ | table_one.csv | — |
| Missing-data / completeness audit | standard_supporting | deterministic ✅ | missingness_summary.csv | `missing_data` |

## Planned methods (declared, not implemented — fail closed)

| Family | Method | Why it matters |
| --- | --- | --- |
| time_to_event | Time-varying coefficients / landmark survival | Relax the constant-HR assumption over follow-up. |
| phenotyping | LCGA / group-based trajectory modelling (GBTM) | Latent-class growth / group-based trajectory model — a model-based longitudinal method. |
| phenotyping | DTW / time-series distance clustering | Cluster raw trajectories under a shape-aware (dynamic time warping) distance. |
| phenotyping | Landmark trajectory prediction | Predict outcome from trajectory shape up to a landmark time. |

