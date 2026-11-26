---
name: easyicu-study-design
description: Consult before calling pe_methods_* to plan study design, time zero and landmark risk-set choice.
triggers:
  tools: ["pe_methods_*", "pe_spec_*", "pe_replicate_*"]
  families: [outcome]
  methods:
    causal: [clone_censor_weight, doubly_robust, gformula, iptw, psm, target_trial, time_varying_panel]
    causal: [doubly_robust, gformula, iptw, psm, target_trial, time_varying_panel, msm]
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

When to use: before `pe_methods_*`, setting `T0` or landmark risk set `[0, L]`, screening prevalent/chronic-dialysis stays, or selecting confounders; disclose choices in Methods.

## Design Scoping & Protocol (研究框架与方案设计)
- **Estimand-driven design & reporting:** Drive design, reporting guideline (STROBE, RECORD, TRIPOD+AI, TARGET, or phenotyping), and main vs supplementary displays from the clinical estimand, not generic templates. <!-- carry: src/easyicu/research_agent/planning/study_design_playbook.py:246 -->
- **Literature-grounded design:** Ground choices with verified citations across 7 dimensions: population, time zero/windows, variable definitions, missingness/censoring, primary model/sensitivities, DB choice, conclusion boundaries. <!-- carry: src/easyicu/research_agent/planning/literature_design_authority.py:37 -->
- **Prior-art novelty & feasibility floor:** Apply conservative novelty grading (`already_done < crowded_but_differentiable < sparse < apparently_gap`) and require joint completeness (`n >= 100`, `>= 2%`) before recommending an idea. <!-- carry: src/easyicu/research_agent/discovery/idea_mining_priorart.py:173 -->
- **Target-trial protocol:** Specify explicitly: treatment concepts, distinct initiate vs defer strategies, time zero (`<= 168 h`), grace period, outcome endpoint, indication criteria, baseline confounders. <!-- carry: src/easyicu/research_agent/planning/target_trial_spec.py:174 -->

## Temporal Alignment & Bias Safeguards (时间零点与偏倚控制)
- **Time zero & immortal-time bias:** Distinguish admission- vs event-anchored time zero (syndrome onset, organ-support initiation) and trajectory windows; align eligibility, exposure, follow-up at one explicit `T0`; never classify exposure from post-`T0` events while counting survival from earlier `T0`. <!-- carry: src/easyicu/research_agent/research_context/temporal_semantics.py:21 -->
- **Strict window ordering:** Exposure/predictor windows must strictly precede outcome ascertainment windows (no outcome leakage). <!-- carry: src/easyicu/research_agent/icu_rules.py:881 -->
- **Prevalent-exposure exclusion:** Distinguish incident vs prevalent exposures and exclude pre-`T0` prevalent users in initiation studies; disclose lookback window and excluded count. <!-- carry: src/easyicu/research_agent/icu_rules.py:1062 -->
- **Landmarking & delayed treatment:** Distinguish baseline-assigned (baseline PSM/IPTW) from delayed initiation; route delayed assignments or `[0, L]` exposures to landmark (starting follow-up at `L`, excluding prior events/censoring), time-varying, or target-trial designs. <!-- carry: src/easyicu/research_agent/planning/primary_result_contract.py:55 -->
- **Confounding vs post-exposure mediators:** Adjust only for pre-`T0` confounders (multivariable regression, IPTW/PSM, stratification); distinguish post-exposure treatments (mediators) from baseline confounders and never condition on post-baseline treatments or colliders. <!-- carry: src/easyicu/research_agent/icu_rules.py:1963 -->
- **Confounder selection:** Select confounders only from baseline/pre-`T0` variables (`<= 50%` missingness) covering severity and comorbidity; exclude ID/time/outcome/companion columns and exposure constituents. <!-- carry: src/easyicu/research_agent/planning/confounder_menu.py:54 -->
- **Competing risks:** When discharge alive or another terminal event precludes the outcome (ICU death vs discharge, AKI vs death), use Fine–Gray subdistribution or cause-specific Cox + Aalen–Johansen CIF, not naive Kaplan–Meier censoring.
- **First stay vs all stays:** Deduplicate to one eligible stay/patient by default, else model patient clustering (cluster-robust sandwich SE or mixed effects) when stays can repeat. <!-- carry: src/easyicu/research_agent/icu_rules.py:806 -->
- **Patient-level data splitting:** Split train/validation/test by patient ID (never stay/row) to prevent subject leakage. <!-- carry: src/easyicu/research_agent/icu_rules.py:956 -->

## Missing Data, Modeling & Sensitivity (缺失值、统计建模与敏感性分析)
- **Missing data semantics:** Treat missingness as informative (do not assume MCAR); avoid silent single-value or zero imputation. <!-- carry: src/easyicu/research_agent/icu_rules.py:1083 -->
- **Multiple imputation & MNAR checks:** Prefer Rubin-pooled multiple imputation (exclude outcome during prediction fitting) or IPW/tipping-point sensitivity over single-value imputation. <!-- carry: src/easyicu/research_agent/methods/missing_data.py:135 -->
- **Proportional hazards checks:** Test PH for every Cox model via Schoenfeld residuals (patient-clustered if stays repeat); complement violations with RMST or time-split intervals. <!-- carry: src/easyicu/research_agent/methods/ph_schoenfeld.py:101 -->
- **Collinearity & separation:** Detect collinearity or complete/quasi-complete separation in regression models; disclose penalisation or fallback estimator. <!-- carry: src/easyicu/research_agent/icu_rules.py:1017 -->
- **OR vs RR on common outcomes:** Warn that ORs overstate RRs when binary ICU outcomes are common (`> 10%` prevalence); pair ORs with absolute risk or risk difference. <!-- carry: src/easyicu/research_agent/method_skills.py:1113 -->
- **Splines & nonlinearity:** Use Harrell quantile knots (3–7, default 4) for restricted cubic splines and pair dose-response curves with a formal Wald nonlinearity test. <!-- carry: src/easyicu/research_agent/methods/rcs_dose_response.py:84 -->
- **Structured sensitivity axes:** Prespecify typed sensitivity axes: timing (landmark/time-varying/alt window), missingness (complete-case/IPW/MI), cohort restriction, outcome definition, functional form. <!-- carry: src/easyicu/research_agent/planning/sensitivity_authority.py:50 -->
- **Scoped complete-case sensitivity:** List exact required non-missing model variables rather than unscoped cohort-wide `dropna`. <!-- carry: src/easyicu/research_agent/planning/robustness_contract.py:48 -->
- **Unmeasured confounding:** Require observed baseline outcome prevalence for OR->RR E-value conversion; support negative-control outcome checks. <!-- carry: src/easyicu/research_agent/methods/sensitivity.py:204 -->
- **Replication:** After a supported primary estimate, run `pe_replicate_across_dbs` by default when the tool is available, as supporting evidence; the primary estimand stays primary.
