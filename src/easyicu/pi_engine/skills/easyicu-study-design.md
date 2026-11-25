---
name: easyicu-study-design
description: Consult before calling pe_methods_* to plan study design, time zero and landmark risk-set choice.
triggers:
  tools: ["pe_methods_*", "pe_spec_*", "pe_replicate_*"]
  families: [outcome]
  methods:
    causal: [doubly_robust, gformula, iptw, psm, target_trial, time_varying_panel]
    descriptive: [describe, ordered_trends, trajectory]
    missing: [ipw_missing, missing_data]
    multiplicity: [multiple_testing]
    prediction: [decision_curve, delong_auc, external_validation, fairness, linear, logistic, prediction_validation]
    survival: [competing_risks, cox, km, landmark, rmst, time_varying_cox]
sections:
  descriptive: "Design Scoping & Protocol (研究框架与方案设计)"
  causal: &time "Temporal Alignment & Bias Safeguards (时间零点与偏倚控制)"
  missing: &modeling "Missing Data, Modeling & Sensitivity (缺失值、统计建模与敏感性分析)"
  survival: *time
  prediction: *modeling
  multiplicity: *modeling
---

# ICU Study Design & Bias Safeguards (临床研究设计与偏倚控制)

When to use: Read before choosing `pe_methods_*` models, setting `T0` or a landmark risk set `[0, L]`, screening prevalent/chronic-dialysis stays, or selecting confounders. Disclose each design choice in Methods.

## Design Scoping & Protocol (研究框架与方案设计)
- **Estimand-driven design & reporting:** Drive study design, reporting guideline choice (STROBE, RECORD, TRIPOD+AI, TARGET, or phenotyping), and main vs supplementary displays from the clinical estimand rather than generic templates. <!-- carry: src/easyicu/research_agent/planning/study_design_playbook.py:246 -->
- **Literature-grounded design:** Ground design choices across seven structured dimensions (population, time zero/windows, variable definitions, missingness/censoring, primary model/sensitivities, database choice, conclusion boundaries) with verified citations. <!-- carry: src/easyicu/research_agent/planning/literature_design_authority.py:37 -->
- **Prior-art novelty & feasibility floor:** Apply conservative prior-art novelty grading (`already_done < crowded_but_differentiable < sparse < apparently_gap`) and require minimum joint completeness (`n >= 100` and `>= 2%`) before recommending an idea. <!-- carry: src/easyicu/research_agent/discovery/idea_mining_priorart.py:173 -->
- **Target-trial protocol:** Specify all target-trial protocol elements explicitly: treatment concepts, distinct initiate vs defer strategies, time zero (`<= 168 h`), grace period, outcome endpoint, indication criteria, and baseline confounders. <!-- carry: src/easyicu/research_agent/planning/target_trial_spec.py:174 -->

## Temporal Alignment & Bias Safeguards (时间零点与偏倚控制)
- **Time zero & immortal-time bias:** Distinguish admission-anchored time zero from event-anchored time zero (e.g. syndrome onset or organ-support initiation) and trajectory windows; align eligibility, exposure, and follow-up at one explicit `T0` and never classify exposure from post-`T0` events while counting survival from an earlier `T0`. <!-- carry: src/easyicu/research_agent/research_context/temporal_semantics.py:21 -->
- **Strict window ordering:** Ensure exposure and predictor windows strictly precede outcome ascertainment windows to prevent outcome-window leakage. <!-- carry: src/easyicu/research_agent/icu_rules.py:881 -->
- **Prevalent-exposure exclusion:** Distinguish incident from prevalent exposures and exclude prevalent users already exposed prior to `T0` in initiation-style studies; disclose lookback window and excluded count. <!-- carry: src/easyicu/research_agent/icu_rules.py:1062 -->
- **Landmarking & delayed treatment:** Distinguish baseline-assigned exposure designs (baseline PSM/IPTW) from delayed treatment initiation; route delayed assignments or early-window `[0, L]` exposures to landmark (starting follow-up at `L`, excluding prior events/censoring), time-varying, or target-trial designs. <!-- carry: src/easyicu/research_agent/planning/primary_result_contract.py:55 -->
- **Confounding vs post-exposure mediators:** Adjust only for pre-`T0` confounders (multivariable regression, IPTW/PSM, stratification); distinguish post-exposure treatments (potential mediators) from baseline confounders and never condition on post-baseline treatments or colliders. <!-- carry: src/easyicu/research_agent/icu_rules.py:1963 -->
- **Confounder selection:** Select confounders only from baseline/pre-`T0` variables with `<= 50%` missingness covering severity and comorbidity while excluding ID/time/outcome/companion columns and exposure constituents. <!-- carry: src/easyicu/research_agent/planning/confounder_menu.py:54 -->
- **Competing risks:** When discharge alive or another terminal event precludes the outcome (e.g. ICU death vs discharge, AKI vs death), use Fine–Gray subdistribution hazards or cause-specific Cox with Aalen–Johansen CIF rather than naive Kaplan–Meier censoring.
- **First stay vs all stays:** Deduplicate to one eligible stay per patient by default, or model patient-level clustering (cluster-robust sandwich SE or mixed effects) whenever multiple ICU stays per subject are possible. <!-- carry: src/easyicu/research_agent/icu_rules.py:806 -->
- **Patient-level data splitting:** Split train, validation, and test sets by patient identifier rather than stay or row to prevent subject-level data leakage. <!-- carry: src/easyicu/research_agent/icu_rules.py:956 -->

## Missing Data, Modeling & Sensitivity (缺失值、统计建模与敏感性分析)
- **Missing data semantics:** Treat missingness as informative clinical information rather than assuming MCAR, and avoid silent single-value or zero imputation. <!-- carry: src/easyicu/research_agent/icu_rules.py:1083 -->
- **Multiple imputation & MNAR checks:** Prefer Rubin-pooled multiple imputation (excluding the outcome during prediction-model fitting) or IPW/tipping-point sensitivity analyses over single-value imputation. <!-- carry: src/easyicu/research_agent/methods/missing_data.py:135 -->
- **Proportional hazards checks:** Test PH for every Cox model via Schoenfeld residuals (clustered by patient when stays repeat) and complement violations with RMST or time-split intervals. <!-- carry: src/easyicu/research_agent/methods/ph_schoenfeld.py:101 -->
- **Collinearity & separation:** Detect collinearity or complete/quasi-complete separation in regression models and disclose any penalisation or fallback estimator used. <!-- carry: src/easyicu/research_agent/icu_rules.py:1017 -->
- **OR vs RR on common outcomes:** Warn that odds ratios overstate risk ratios when binary ICU outcomes are common (`> 10%` prevalence) and pair ORs with absolute risk or risk difference context. <!-- carry: src/easyicu/research_agent/method_skills.py:1113 -->
- **Splines & nonlinearity:** Use Harrell quantile knot placement (3–7 knots, default 4) for restricted cubic splines and accompany dose-response curves with a formal Wald test of nonlinearity. <!-- carry: src/easyicu/research_agent/methods/rcs_dose_response.py:84 -->
- **Structured sensitivity axes:** Prespecify sensitivity analyses along typed axes: timing (landmark/time-varying/alternate window), missingness (complete-case/IPW/MI), cohort restriction, outcome definition, and functional form. <!-- carry: src/easyicu/research_agent/planning/sensitivity_authority.py:50 -->
- **Scoped complete-case sensitivity:** When specifying a complete-case sensitivity analysis, list the exact model variables required to be non-missing rather than applying an unscoped cohort-wide `dropna`. <!-- carry: src/easyicu/research_agent/planning/robustness_contract.py:48 -->
- **Unmeasured confounding:** Require observed baseline outcome prevalence when converting odds ratios to risk ratios for E-value sensitivity analysis, and support negative-control outcome checks. <!-- carry: src/easyicu/research_agent/methods/sensitivity.py:204 -->
- **Replication:** After a supported primary estimate, run `pe_replicate_across_dbs` by default when the tool is available, as supporting evidence; the primary estimand stays primary.
