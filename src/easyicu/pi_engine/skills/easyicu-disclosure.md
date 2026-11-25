---
name: easyicu-disclosure
description: "Consult before finalizing pe_results_record, pe_results_write_manuscript, or pe_export_package: verify disclosure of builder defaults, landmark risk set, KDIGO missing-component ascertainment, chronic-dialysis screening, cohort flow, units, missingness, uncertainty, limitations, and unsupported estimates (透明披露、默认参数与风险集核查决策点)."
triggers:
  tools: ["pe_results_record", "pe_results_write_manuscript", "pe_export_package", "pe_validators_*", "pe_replicate_*"]
  families: [aki, sepsis, outcome]
  methods: {}
sections:
  cohort_definitions_defaults: "Cohort, Definitions & Defaults (队列、定义与默认参数)"
  uncertainty_limitations_replication: "Uncertainty, Limitations & Replication (不确定性、局限与跨库验证)"
---

# EasyICU Disclosure Checklist (研究透明披露核查清单)

When to use: Read before `pe_results_record`, `pe_results_write_manuscript`, and `pe_export_package` to confirm every builder default, risk-set rule, renal ascertainment caveat, and unsupported estimate is disclosed.

Confirm every item below is explicitly documented in `<ws>/results/result_tables.json` and the manuscript before running `pe_export_package`:

## Cohort, Definitions & Defaults (队列、定义与默认参数)
- **Cohort flow (队列筛选流程):** Step-by-step `FlowStep` counts from source ICU stays to the final analytic cohort, with rounded `n`, `excluded`, and `reason` at every step (counts follow `round_to`; small cells suppressed as `<min_cell`).
- **Definitions (变量与临床定义):** Exact registered concept keys, variants, time windows, ascertainment rules (e.g. `missing_components`), EasyICU provenance of extracted variables, and any deviation with rationale (`ResultsDocument.definitions`).
- **Builder defaults, landmark risk set & renal screening (构表默认参数、界标风险集与肾病筛查):** Explicitly disclose accepted `pe_data_build_table` defaults (population, first-stay rule, aggregation, extraction/lab-linkage window, absence coding), any landmark time `L` and pre-landmark risk-set exclusions, KDIGO component availability (`missing_components`), and chronic-dialysis / ESRD screening coverage.
- **Units (单位与量纲):** Explicit units for every lab, vital sign, dose, score, and time scale (e.g. hours vs days, mmol/L vs mg/dL), plus any unit conversion applied.
- **Exclusions (排除标准与数量):** Every exclusion criterion—age/pediatric, repeat stays, pre-landmark events, prevalent exposure, missing key fields, or indeterminate ascertainment—with rounded excluded counts or `<min_cell` suppression.
- **Missingness (缺失率与处理):** Per-variable missingness percentage, assumed mechanism/pattern, handling strategy (multiple imputation, complete-case, or missing indicator), and sensitivity check against complete-case or alternative assumptions.
## Uncertainty, Limitations & Replication (不确定性、局限与跨库验证)
- **Uncertainty (不确定性与检验诊断):** Point estimates paired with 95% confidence intervals (and p-values/SEs where appropriate), effect measure scale (HR, OR, RR, RD, RMST), clustering/balance/PH diagnostics, and guard rounding note.
- **Causal assumptions & claim ceiling (因果假设与结论边界):** Disclose untestable causal assumptions (consistency, conditional exchangeability, positivity, non-informative censoring) and cap automated emulation claims at `analysis_only` unless confirmed. <!-- carry: src/easyicu/research_agent/methods/target_trial.py:466 -->
- **Repeated-stay dependence (重复入ICU相关性披露):** When repeated ICU stays per patient are possible without verified patient grouping or first-stay restriction, restrict descriptive/inferential claims to counts-only or disclose the dependence limitation. <!-- carry: src/easyicu/research_agent/planning/dependence_authority.py:462 -->
- **Limitations (研究局限性):** Residual confounding, observational design, database/lab-linkage windows, ascertainment gaps, sample size/power, and generalizability (`ResultsDocument.limitations`).
- **Unsupported estimates (无法支持/无法估计的结果及原因):** Never fabricate or force an estimate when data cannot support it (e.g. cell `<min_cell`, zero events, non-convergence, complete separation, missing required concept, or insufficient ascertainment). Set `Estimate.supported = false`, `estimate = null`, and state the exact `unsupported_reason` in both JSON and manuscript text.
- **Cross-database replication gaps & verdicts (跨库验证缺口与结论):** When the tool is available and `pe_replicate_across_dbs` is run, disclose concept coverage gaps and any databases that could not be used with their reasons; report "not replicated", discordant, or insufficient results as they are, never omitted or softened.
- **Cross-database heterogeneity (跨库异质性披露):** Describe pooled estimates across databases with high heterogeneity (I²) as heterogeneous, not as one effect, and present replication as supporting evidence so the primary estimate and its estimand stay primary.

- **Replay disclosure:** Use `pe_validators_replication_claims` with `from_records: true` when B3 has written `<workspace>/results/replay_deviation.json`. The object has an `estimates` mapping keyed by estimate ID and a `summary` with `n_compared` and `n_failed`. Each estimate contains `recorded`, `replayed`, `abs_diff`, `rel_diff` (numeric or null), numeric `tolerance`, and Boolean `passed`. Disclose estimates whose `passed` value is false as deviations.
