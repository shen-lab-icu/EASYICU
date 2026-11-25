---
name: easyicu-definitions
description: "Consult before calling pe_concepts_* or freezing cohort, exposure, and endpoint definitions in pe_data_build_table: choose registered variants, handle KDIGO missing components via missing_components, screen chronic dialysis/ESRD, and disclose deviations (临床定义、KDIGO缺失组分与慢性透析筛查决策点)."
triggers:
  tools: ["pe_concepts_*", "pe_data_build_table", "pe_validators_definitions"]
  families: ["kdigo", "sepsis", "ventilation", "vasopressor", "urine", "los_mortality", "chemistry", "blood gas", "vitals", "output", "medications", "respiratory", "outcome"]
  methods: []
sections:
  registered_first: "Registered-First Rule (优先使用已注册定义)"
  definition_pitfalls: "Key EasyICU Definition Pitfalls (常见定义陷阱)"
  disclosing_deviations: "Disclosing Deviations (偏离标准定义的披露)"
---

# EasyICU Clinical Definitions (临床定义与标准口径)

When to use: Read before selecting `pe_concepts_*` keys or building cohort/endpoint definitions, especially for KDIGO missing-component ascertainment, chronic-dialysis screening, and custom deviations.

## Registered-First Rule (优先使用已注册定义)
- **Use registered concepts (禁止重复造轮子):** Always check `pe_concepts_*` first and use EasyICU's registered definitions for syndromes, severity scores, organ support, labs, and outcomes. Never invent an ad-hoc rule when a registered concept exists.
- **State the variant and why (说明所用变体及理由):** Many concepts have multiple clinically valid variants (e.g. SOFA vs SOFA-2 with organ sub-scores, ICU vs in-hospital vs fixed-horizon mortality, maximum vs time-weighted exposure). Name the exact `key` and `variant` and state why it matches the clinical question.
- **Record in `ResultsDocument.definitions`:** Log every `population` (研究人群), `exposure` (暴露), `outcome` (结局), `covariate` (协变量), and `other` definition with `role`, `key`, `variant`, and `note`.

## Key EasyICU Definition Pitfalls (常见定义陷阱)
- **KDIGO AKI ascertainment & missing components (AKI 判定完整性与缺失组分):** Extract `aki_stage` with `aki_stage_creat`, `aki_stage_uo`, and `aki_stage_rrt`, and set `missing_components` (`available_criteria` default vs `all_required`). When urine output, creatinine, or RRT is missing, never pool partial or indeterminate rows into complete non-AKI controls and disclose any creatinine-only operationalization as a deviation.
- **Chronic-dialysis / ESRD screening (慢性透析与终末期肾病筛查):** Before defining an AKI cohort or acute renal endpoint, screen for pre-existing chronic dialysis, maintenance RRT, or end-stage renal disease (diagnosis codes and pre-T0 RRT records); exclude or stratify maintenance-dialysis stays and disclose screening coverage and excluded counts (or state if chronic-dialysis status is unavailable in the database).
- **Sepsis-3 & severity scores (脓毒症与评分):** Use registered `sep3`, `sofa`, or `sofa2` (with component sub-scores when organ breakdown is needed) rather than hand-coding thresholds from raw labs/vitals.
- **Table absence semantics (表格缺失语义):** For a `positive_only_event` column, code absence among observed stays as negative only if Methods state “stays without a recorded <concept> event in the window were classified as negative”. Never code `missing_is_unknown` columns as negative. Record the analysis choice in `Definition.absence_coded_negative`.
- **Diagnosis codes are stay-level (诊断编码无发病时间戳):** Treat ICU diagnosis codes as stay-level cohort membership rather than timestamped onset times. <!-- carry: src/easyicu/research_agent/icu_rules.py:788 -->
- **Exposure groupings & reference level (暴露分组与参照组):** Define exposure groupings as mutually exclusive ordered intervals with an explicit policy for unmeasured stays (separate group vs excluded) and an explicit reference level. <!-- carry: src/easyicu/research_agent/planning/exposure_group_spec.py:124 -->
- **Eligibility missing-value policy (纳排标准缺失值策略):** Require an explicit missing-value policy (`complete_case`, `treat_as_not_met`, or `stop`) for every cohort inclusion/exclusion criterion referencing a partially observed variable. <!-- carry: src/easyicu/research_agent/planning/population_spec.py:316 -->
- **Units & time windows (单位与时间窗校验):** Verify measurement units (e.g. mmol/L vs mg/dL, mmHg, hours vs days), baseline reference windows, and hospital-lab linkage (pre-/post-ICU window vs ICU-only) before freezing a definition.

## Disclosing Deviations (偏离标准定义的披露)
- If the clinical question or database coverage forces a custom operationalization (e.g. creatinine-only AKI when urine output is missing, alternate cutoff, modified time window):
  1. Confirm no registered variant covers it.
  2. Document the exact formula, threshold, and time anchor in `Definition.note` and the manuscript Methods.
  3. Explain the reason for the deviation and its expected direction of bias (misclassification / ascertainment bias 错分或判定偏倚) in Limitations.
