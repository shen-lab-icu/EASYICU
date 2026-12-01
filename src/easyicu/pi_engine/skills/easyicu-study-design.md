---
name: easyicu-study-design
description: Consult before calling pe_methods_* to plan study design, time zero and landmark risk-set choice.
triggers:
  tools: ["pe_methods_*", "pe_spec_*", "pe_replicate_*"]
  families: [outcome]
  methods:
    causal: [tte, doubly_robust, gformula, iptw, psm, target_trial, time_varying_panel]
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

When to use: before `pe_methods_*`, setting `T0` or landmark risk set `[0, L]`, screening prevalent/chronic-dialysis stays, or choosing confounders. Report choices in Methods.

## Design Scoping & Protocol (研究框架与方案设计)
- **Estimand:** Base design, reporting guideline (STROBE, RECORD, TRIPOD+AI, TARGET, phenotyping), and main vs supplementary displays on the clinical estimand; avoid generic templates. <!-- carry: src/easyicu/research_agent/planning/study_design_playbook.py:246 -->
- **Design citations:** Verify support for choices across 7 dimensions: population, time zero/windows, variable definitions, missingness/censoring, primary model/sensitivities, DB choice, conclusion boundaries. <!-- carry: src/easyicu/research_agent/planning/literature_design_authority.py:37 -->
- **Novelty & feasibility:** Grade novelty conservatively (`already_done < crowded_but_differentiable < sparse < apparently_gap`) and require joint completeness (`n >= 100`, `>= 2%`) before recommending an idea. <!-- carry: src/easyicu/research_agent/discovery/idea_mining_priorart.py:173 -->
- **Target-trial protocol:** Treatment concepts, distinct initiate/defer strategies, time zero (`<= 168 h`), grace period, outcome endpoint, indication criteria, baseline confounders. <!-- carry: src/easyicu/research_agent/planning/target_trial_spec.py:174 -->
- **Design confirm:** At study_design `questionnaire`, send `payload.summary` of the frozen protocol (no new content) and ask open `definition_scope`/`sensitivity_pair`/`phenotyping_scope` choices in that call.

## Temporal Alignment & Bias Safeguards (时间零点与偏倚控制)
- **Time zero & immortal-time bias:** Distinguish admission vs event anchors (syndrome onset, organ-support initiation) and trajectory windows. Align eligibility, exposure, and follow-up at one explicit `T0`; never assign exposure from post-`T0` events while counting survival from earlier `T0`. <!-- carry: src/easyicu/research_agent/research_context/temporal_semantics.py:21 -->
- **Window ordering:** Exposure/predictor windows must strictly precede outcome ascertainment windows to prevent leakage. <!-- carry: src/easyicu/research_agent/icu_rules.py:881 -->
- **Prevalent-exposure exclusion:** Distinguish from incident exposures. Exclude pre-`T0` prevalent users in initiation studies; report lookback and number excluded. <!-- carry: src/easyicu/research_agent/icu_rules.py:1062 -->
- **Delayed treatment:** Distinguish baseline assignment (PSM/IPTW) from delayed initiation. Route delayed assignments or `[0, L]` exposures to landmark (starting follow-up at `L`, excluding prior events/censoring), time-varying, or target-trial designs. <!-- carry: src/easyicu/research_agent/planning/primary_result_contract.py:55 -->
- **Confounding:** Adjust only for pre-`T0` confounders (multivariable regression, IPTW/PSM, stratification); distinguish post-exposure treatments (mediators) from baseline confounders; never condition on post-baseline treatments or colliders. <!-- carry: src/easyicu/research_agent/icu_rules.py:1963 -->

For PSM, `model.caliper="auto"` uses 0.2 * SD(logit PS) and requires variation.
- **Confounder selection:** Use only baseline/pre-`T0` variables (`<= 50%` missingness) covering severity/comorbidity as confounders; exclude ID/time/outcome/companion columns and exposure constituents. <!-- carry: src/easyicu/research_agent/planning/confounder_menu.py:54 -->
- **Competing risks:** For terminal events precluding the outcome (ICU death vs discharge alive, AKI vs death), use Fine–Gray subdistribution or cause-specific Cox + Aalen–Johansen CIF. Avoid naive Kaplan–Meier censoring.
- **First stay vs all stays:** Default to one eligible stay/patient; if stays can repeat, model patient clustering (cluster-robust sandwich SE or mixed effects). <!-- carry: src/easyicu/research_agent/icu_rules.py:806 -->
- **Data splitting:** To prevent subject leakage, split train/validation/test by patient ID (never stay/row). <!-- carry: src/easyicu/research_agent/icu_rules.py:956 -->

## Missing Data, Modeling & Sensitivity (缺失值、统计建模与敏感性分析)
- **Missing data semantics:** Treat missingness as informative; never assume MCAR or silently impute a single value or zero. <!-- carry: src/easyicu/research_agent/icu_rules.py:1083 -->
- **Imputation & MNAR:** Prefer Rubin-pooled MI (exclude outcome when fitting predictions) or IPW/tipping-point sensitivity to single-value imputation. <!-- carry: src/easyicu/research_agent/methods/missing_data.py:135 -->
- **Proportional hazards:** Test PH for every Cox model with Schoenfeld residuals (cluster by patient for repeat stays); use RMST or time-split intervals for violations. <!-- carry: src/easyicu/research_agent/methods/ph_schoenfeld.py:101 -->
- **Regression:** Detect collinearity and complete/quasi-complete separation; report penalisation or fallback estimator. <!-- carry: src/easyicu/research_agent/icu_rules.py:1017 -->
- **Common binary ICU outcomes:** Flag ORs overstating RRs (`> 10%` prevalence); pair ORs with absolute risk or risk difference. <!-- carry: src/easyicu/research_agent/method_skills.py:1113 -->
- **Restricted cubic splines:** Use Harrell quantile knots (3–7, default 4) and pair dose-response curves with a Wald nonlinearity test. <!-- carry: src/easyicu/research_agent/methods/rcs_dose_response.py:84 -->
- **Sensitivity:** Prespecify typed axes: timing (landmark/time-varying/alt window), missingness (complete-case/IPW/MI), cohort restriction, outcome definition, functional form. <!-- carry: src/easyicu/research_agent/planning/sensitivity_authority.py:50 -->
- **Complete-case sensitivity:** Name exact required non-missing model variables. Avoid cohort-wide `dropna`. <!-- carry: src/easyicu/research_agent/planning/robustness_contract.py:48 -->
- **Unmeasured confounding:** OR->RR E-value conversion needs observed baseline outcome prevalence. Support outcome negative controls. <!-- carry: src/easyicu/research_agent/methods/sensitivity.py:204 -->
- **Replication:** After a supported primary estimate, run `pe_replicate_across_dbs` by default when the tool is available, as supporting evidence; the primary estimand stays primary.
