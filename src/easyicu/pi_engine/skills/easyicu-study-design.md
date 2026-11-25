---
name: easyicu-study-design
description: "Apply ICU observational study-design safeguards for time zero, immortal-time bias, prevalent exposure, landmarking, confounding, competing risks, missing data, repeat stays, and proportional hazards. Use when designing analyses or choosing pe_methods_* models (研究设计、偏倚控制、统计建模)."
---

# ICU Study Design & Bias Safeguards (临床研究设计与偏倚控制)

Run models via `pe_methods_*` (or guarded `pe_sandbox_run_python`) against `<ws>/tables/` so only aggregate diagnostics and estimates leave the workspace. Follow one rule per bias source and disclose each choice in Methods and `ResultsDocument`:

1. **Time zero & immortal-time bias (时间零点与永生时间偏倚):** Align eligibility, exposure definition, and follow-up start at a single explicit `T0`; never classify exposure using post-`T0` events while counting survival from an earlier `T0`. *Disclose:* `T0`, follow-up clock, and censoring rules.
2. **Prevalent-exposure exclusion (既往暴露排除 / 新发使用者设计):** For treatment or exposure effects, exclude stays already exposed prior to `T0` (or pre-ICU) to avoid prevalent-user bias; prefer an incident-user design when feasible. *Disclose:* lookback window and excluded count.
3. **Landmarking (界标分析 / Landmark 分析):** If exposure is defined over an early window `[0, L]` (e.g. first 24 h), start follow-up at landmark `L` and exclude stays with the outcome, discharge, or censoring before `L` (or model exposure as time-varying). *Disclose:* landmark `L`, pre-landmark exclusions, and conditional interpretation.
4. **Confounding adjustment (混杂控制与倾向评分):** Adjust only for pre-`T0` confounders (multivariable regression, IPTW/PSM, stratification); never condition on post-exposure mediators or colliders. *Disclose:* covariate list, method, covariate balance (e.g. SMD), and weight trimming/positivity overlap.
5. **Competing risks (竞争风险):** When discharge alive or another terminal event precludes the outcome (e.g. ICU death vs discharge, AKI vs death), use Fine–Gray subdistribution hazards or cause-specific Cox with Aalen–Johansen CIF rather than naive Kaplan–Meier censoring. *Disclose:* competing event(s) and estimand (cause-specific vs subdistribution HR).
6. **Missing data (缺失数据处理):** Audit missingness rates and mechanisms before modeling; avoid silent complete-case bias or ad-hoc zero/mean fill—prefer multiple imputation (MICE) or explicit missingness sensitivity checks. *Disclose:* per-variable missingness %, imputation/handling method, and sensitivity findings.
7. **First stay vs all stays (首次入ICU vs 全部入ICU):** Default to the first eligible ICU stay per patient for independent observations; if analyzing all stays, account for within-patient clustering (cluster-robust sandwich SE or mixed effects). *Disclose:* stay-selection rule and clustering estimator.
8. **Proportional hazards checks (比例风险假设检验):** Test PH (Schoenfeld residuals / log-log plots) for every Cox model; if violated, report time-stratified effects, time-interaction terms, or RMST. *Disclose:* PH test results and any remedial specification.
