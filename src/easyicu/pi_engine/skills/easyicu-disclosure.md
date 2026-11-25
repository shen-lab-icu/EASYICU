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

Record in `<ws>/results/result_tables.json` and manuscript:

## Cohort, Definitions & Defaults (队列、定义与默认参数)
- **Cohort flow:** `FlowStep` (`step`, `n`, `excluded`, `reason`) from source ICU stays to final cohort (`round_to`; `<min_cell`).
- **Definitions:** Registered concept keys, variants, windows, `missing_components`, provenance, deviations (`ResultsDocument.definitions`).
- **Defaults & screening:** `pe_data_build_table` defaults (population, first-stay, aggregation, lab-linkage window, absence coding), landmark time `L` risk-set exclusions, KDIGO component availability (`missing_components`), chronic-dialysis / ESRD screening.
- **Units & exclusions:** Units (hours/days, mmol/L vs mg/dL), conversions; exclusions (age, repeat stays, pre-landmark, prevalent exposure, missing fields, indeterminate ascertainment) (rounded/`<min_cell`).
- **Missingness:** Per-variable %, mechanism, handling (MI, complete-case, missing indicator), sensitivity check.
- **Methods:** `pe_results_write_manuscript` appends `### Builder definitions` to `sections.methods` (`population_rules`, `rule_elements`; `applied: false` stamped `; declared, not applied by the builder`). Match it; disclose `pe_spec_freeze` (`kind`, `estimand`, `index_time`, `endpoints`, `sensitivity_variants`, `amends`) and unapplied slots.
- **Table 1 (`pe_methods_describe`):** `group_by`, `group_levels`, `variables`, `missing_group` (`"fail"` default/`"exclude_and_report"`) -> `analysis_groups`, `table_one`, `excluded_rows`; missingness vs denominators.
## Uncertainty, Limitations & Replication (不确定性、局限与跨库验证)
- **Uncertainty:** Estimates, 95% CIs (p-values/SEs), scale (HR/OR/RR/RD/RMST), clustering/balance/PH diagnostics, guard rounding.
- **Causal ceiling:** Disclose untestable assumptions (consistency, conditional exchangeability, positivity, non-informative censoring); cap automated emulation at `analysis_only` unless confirmed. <!-- carry: src/easyicu/research_agent/methods/target_trial.py:466 -->
- **Repeated-stay dependence:** Without verified patient grouping or first-stay filter, limit to counts-only or disclose dependence. <!-- carry: src/easyicu/research_agent/planning/dependence_authority.py:462 -->
- **Limitations:** Residual confounding, observational design, lab-linkage, ascertainment gaps, power, generalizability (`ResultsDocument.limitations`).
- **Unsupported / not-estimable:** Never fabricate (`<min_cell`, zero events, non-convergence, separation, missing concept, insufficient ascertainment). Set `Estimate.supported=false`, `estimate=null`, `endpoint_id`, `status` (`"delivered"`/`"completed_with_suppression"`/`"not_estimable"`), `unsupported_reason`, and `not_estimable_reason` (`concept_unavailable`, `outcome_horizon_unavailable`, `insufficient_events`, `model_not_identifiable`, `design_not_supported`, `computation_failed`, `source_unavailable`).
- **Cross-database replication:** When the tool is available and `pe_replicate_across_dbs` runs, disclose coverage gaps and databases that could not be used (reason); report "not replicated", discordant or insufficient verdicts never omitted or softened; describe high heterogeneity (I²) as heterogeneous, not as one effect, keeping the primary estimand primary.
- **Replay:** Run `pe_validators_replication_claims` (`from_records: true`) on `<ws>/results/replay_deviation.json` (`estimates` by ID: `recorded`, `replayed`, `abs_diff`, `rel_diff`, `tolerance`, `passed`; `summary`: `n_compared`, `n_failed`); disclose `passed: false` deviations.
- **Advisory checks:** Non-blocking `pe_validators_reporting_checklist` (`strobe`/`record`/`tripod_ai`/`target`/`internal_phenotype`), `pe_validators_manuscript_completeness`, `pe_validators_literature_completeness` (`from_records: true`); fix `ResultsDocument`, prose, or `references.bib` (`pe_literature_search` + `citation_keys`) and re-render, or state why inapplicable.
- **Export status:** `pe_export_package` writes `analysis_status` to `receipts/deliverables.json`. Frozen `endpoints` (`delivered`/`suppressed`/`not_estimable`/`substituted`/`open`): `"not_completed"` if `open`/`substituted`, `"completed"` (>=1 `delivered`/`suppressed`), else `"completed_not_estimable"` (needs `not_estimable_reason`). Unfrozen (`protocol: "missing"`): 1st export nudges (`"not_completed"`, `reason: "protocol_missing"`, `protocol_nudged: true`); retry uses >=1 `supported: true` non-null `Estimate`. Empty `manuscript/references.bib` -> `"not_completed"` (`reason: "empty_bibliography"`); `pe_results_write_manuscript` prefixes `Analysis not completed:` if `"not_completed"`.
