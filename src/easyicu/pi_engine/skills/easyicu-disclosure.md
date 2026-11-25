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

# EasyICU Disclosure Checklist

When to use: before `pe_results_record`, `pe_results_write_manuscript` and `pe_export_package`.

Record each item in `<ws>/results/result_tables.json` and the manuscript before export:

## Cohort, Definitions & Defaults (队列、定义与默认参数)
- **Cohort flow:** Step-by-step `FlowStep` (`step`, `n`, `excluded`, `reason`) from source ICU stays to final cohort (rounded by `round_to`; small cells `<min_cell`).
- **Definitions:** Registered concept keys, variants, time windows, ascertainment rules (`missing_components`), provenance, and deviations (`ResultsDocument.definitions`).
- **Builder defaults, landmark & renal screening:** Disclose `pe_data_build_table` defaults (population, first-stay, aggregation, lab-linkage window, absence coding), landmark time `L` and pre-landmark risk-set exclusions, KDIGO component availability (`missing_components`), and chronic-dialysis / ESRD screening.
- **Units & exclusions:** Explicit units (hours/days, mmol/L vs mg/dL) and conversions; every exclusion (age, repeat stays, pre-landmark events, prevalent exposure, missing key fields, indeterminate ascertainment) with rounded counts or `<min_cell`.
- **Missingness:** Per-variable missingness %, assumed mechanism, handling (MI, complete-case, missing indicator), and sensitivity check.
- **Auto-appended Methods:** `pe_results_write_manuscript` appends `### Builder definitions` to `sections.methods` (`population_rules`, per-variable `rule_elements`; `applied: false` stamped `; declared, not applied by the builder`). Write the other sections without contradicting it; disclose frozen `pe_spec_freeze` (`kind`, `estimand`, `index_time`, `endpoints`, `sensitivity_variants`, `amends` deviations) and `applied: false` slots.
- **Table 1 (`pe_methods_describe`):** Stratify via `group_by`, `group_levels`, `variables`, `missing_group` (`"fail"` default or `"exclude_and_report"`) for `analysis_groups`, `table_one` and `excluded_rows`; disclose missingness vs denominators.
## Uncertainty, Limitations & Replication (不确定性、局限与跨库验证)
- **Uncertainty:** Point estimates with 95% CIs (p-values/SEs as appropriate), scale (HR/OR/RR/RD/RMST), clustering/balance/PH diagnostics, and guard rounding note.
- **Causal ceiling:** Disclose untestable causal assumptions (consistency, conditional exchangeability, positivity, non-informative censoring); cap automated emulation claims at `analysis_only` unless confirmed. <!-- carry: src/easyicu/research_agent/methods/target_trial.py:466 -->
- **Repeated-stay dependence:** Without verified patient grouping or first-stay restriction, restrict claims to counts-only or disclose dependence. <!-- carry: src/easyicu/research_agent/planning/dependence_authority.py:462 -->
- **Limitations:** Residual confounding, observational design, lab-linkage windows, ascertainment gaps, power, generalizability (`ResultsDocument.limitations`).
- **Unsupported estimates:** Never fabricate when unsupported (`<min_cell`, zero events, non-convergence, separation, missing concept, insufficient ascertainment). Set `Estimate.supported = false`, `estimate = null`, and exact `unsupported_reason` in JSON and prose.
- **Cross-database replication:** When the tool is available and `pe_replicate_across_dbs` runs, disclose coverage gaps and databases that could not be used, with the reason; report "not replicated", discordant or insufficient verdicts as-is, never omitted or softened; describe high heterogeneity (I²) as heterogeneous, not as one effect, and keep the primary estimand primary.
- **Replay disclosure:** Run `pe_validators_replication_claims` (`from_records: true`) when B3 writes `<workspace>/results/replay_deviation.json` (`estimates` keyed by ID with `recorded`, `replayed`, `abs_diff`, `rel_diff`, `tolerance`, `passed`; `summary` with `n_compared`, `n_failed`). Disclose `passed: false` estimates as deviations.
- **Advisory checklists:** Run non-blocking `pe_validators_reporting_checklist` (`strobe`/`record`/`tripod_ai`/`target`/`internal_phenotype`), `pe_validators_manuscript_completeness`, and `pe_validators_literature_completeness` (`from_records: true`) before export; fix gaps in `ResultsDocument`, prose, or `manuscript/references.bib` (`pe_literature_search` + `citation_keys`) and re-run `pe_results_write_manuscript`, or state why inapplicable.
- **Export status:** `pe_export_package` writes `analysis_status` to `receipts/deliverables.json`: `"completed"` requires >=1 `Estimate` with `supported: true` and non-null `estimate` plus non-empty `manuscript/references.bib` (when prose cites or has Introduction/Background); else `"not_completed"` (`reason: "empty_bibliography"`); `pe_results_write_manuscript` prefixes `Analysis not completed:` if unsupported.
