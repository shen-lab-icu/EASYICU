---
name: easyicu-disclosure
description: "Verify complete scientific and privacy disclosure across cohort flow, definitions, units, exclusions, missingness, uncertainty, limitations, and unsupported estimates. Use before finalizing ResultsDocument and manuscript text (透明披露清单、缺失率、不确定性、局限性与无法估计项说明)."
---

# EasyICU Disclosure Checklist (研究透明披露核查清单)

Confirm every item below is explicitly documented in `<ws>/results/result_tables.json` and the manuscript before running `pe_export_package`:

- **Cohort flow (队列筛选流程):** Step-by-step `FlowStep` counts from source ICU stays to the final analytic cohort, with rounded `n`, `excluded`, and `reason` at every step (counts follow `round_to`; small cells suppressed as `<min_cell`).
- **Definitions (变量与临床定义):** Exact registered concept keys, variants, time windows, ascertainment rules (e.g. `aki_ascertainment`), EasyICU provenance of extracted variables, and any deviation with rationale (`ResultsDocument.definitions`).
- **Units (单位与量纲):** Explicit units for every lab, vital sign, dose, score, and time scale (e.g. hours vs days, mmol/L vs mg/dL), plus any unit conversion applied.
- **Exclusions (排除标准与数量):** Every exclusion criterion—age/pediatric, repeat stays, pre-landmark events, prevalent exposure, missing key fields, or indeterminate ascertainment—with rounded excluded counts or `<min_cell` suppression.
- **Missingness (缺失率与处理):** Per-variable missingness percentage, assumed mechanism/pattern, handling strategy (multiple imputation, complete-case, or missing indicator), and sensitivity check against complete-case or alternative assumptions.
- **Uncertainty (不确定性与检验诊断):** Point estimates paired with 95% confidence intervals (and p-values/SEs where appropriate), effect measure scale (HR, OR, RR, RD, RMST), clustering/balance/PH diagnostics, and guard rounding note.
- **Limitations (研究局限性):** Residual confounding, observational design, database/lab-linkage windows, ascertainment gaps, sample size/power, and generalizability (`ResultsDocument.limitations`).
- **Unsupported estimates (无法支持/无法估计的结果及原因):** Never fabricate or force an estimate when data cannot support it (e.g. cell `<min_cell`, zero events, non-convergence, complete separation, missing required concept, or insufficient ascertainment). Set `Estimate.supported = false`, `estimate = null`, and state the exact `unsupported_reason` in both JSON and manuscript text.
