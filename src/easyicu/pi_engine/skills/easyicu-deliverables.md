---
name: easyicu-deliverables
description: "Consult before calling pe_results_record, pe_validators_*, pe_results_write_manuscript, or pe_export_package: enforce ResultsDocument JSON schema, numeric traceability, verified BibTeX references, and the finish validation sequence (结果文档、校验、手稿与导出收尾决策点)."
triggers:
  tools: ["pe_results_record", "pe_results_write_manuscript", "pe_export_package", "pe_validators_*", "pe_numeric_audit_manuscript", "pe_literature_search"]
  families: []
  methods: {}
sections:
  results_document_contract: "`ResultsDocument` Contract (`contracts.py`)"
  figures_manuscript_refs: "Figures, Manuscript & References (图表、论文手稿与参考文献)"
  finish_sequence: "Required Finish Sequence (标准收尾顺序)"
---

# EasyICU Deliverables & Finish Pipeline (交付物规范与收尾流程)

When to use: Read before `pe_results_record`, `pe_validators_*`, `pe_numeric_audit_manuscript`, `pe_results_write_manuscript`, or `pe_export_package` when recording outputs, building figures, or running the finish sequence.

## `ResultsDocument` Contract (`contracts.py`)
Write `<ws>/results/result_tables.json` conforming strictly to `ResultsDocument` (`schema_version: "easyicu.pi_engine.results/1"`, extra keys forbidden):
- **Metadata:** `question`, `database`.
- **Flow & definitions:** `cohort_flow` (`FlowStep`: `step`, `n`, `excluded`, `reason`) and `definitions` (`Definition`: `role`, `key`, `variant`, `note`).
- **Estimates & tables:** `estimates` (`Estimate`: `id`, `label`, `measure`, `estimate`, `ci_low`, `ci_high`, `p_value`, `n`, `events`, `method`, `model_id`, `supported`, `unsupported_reason`) and `tables` (`ResultTable`: `id`, `title`, `columns`, `rows`).
- **Exact p-value formatting (精确P值格式):** Format exact p-values with a lower floor of `1e-300` (never printing `0.000` from underflow) and consistent reader-facing decimal precision. <!-- carry: src/easyicu/research_agent/reporting/p_values.py:8 -->
- **Artifacts & caveats:** `figures` (relative paths under `<ws>/figures/`) and `limitations`.

## Figures, Manuscript & References (图表、论文手稿与参考文献)
- **Figure family roles (主图分工与结构):** Structure main manuscript figures with distinct chart types covering family roles: cohort/data quality, descriptive exposure-outcome, primary estimand, and robustness/calibration. <!-- carry: src/easyicu/research_agent/planning/figure_strategy.py:56 -->
- **Publication typography & privacy (出版级图表规范):** Enforce publication-grade figure typography (minimum annotation font 5.5 pt, log-spaced ticks for ratio scales, no overlapping labels, paired SVG+PNG output) with clear titles, units, and rounded aggregate sample sizes; never plot per-patient identifiers or `<min_cell` counts. <!-- carry: src/easyicu/research_agent/figures/publication.py:45 -->
- **Manuscript IMRaD & numeric traceability (论文结构与数值溯源):** Structure `<ws>/manuscript/manuscript.md` (`manuscript.pdf`) with IMRaD sections (structured Abstract, Introduction, Methods with Design/Variables/Statistics, Results, Discussion, Limitations, Conclusions) and zero internal tool jargon; **every number in prose must trace directly to `<ws>/results/result_tables.json`**. <!-- carry: src/easyicu/research_agent/reporting/manuscript_quality.py:52 -->
- **Cross-database replication reporting (跨库验证报告):** When the tool is available and `pe_replicate_across_dbs` writes `results/replication/<id>.json`, report the per-database results and the random-effects pooled summary (with I²) in Results or the Supplement as supporting evidence, while the primary estimate and its estimand stay primary.
- **BibTeX (`<ws>/manuscript/references.bib`):** Find supporting sources with `pe_literature_search`, save the selected `citation_keys` with `pe_results_record`, and use those keys in the manuscript; never fabricate authors, titles, journals, or DOIs.

## Required Finish Sequence (标准收尾顺序)
Validators give structured feedback rather than hard gates—fix every flagged issue and re-run until clean:
1. **`pe_validators_*` (一致性与数值核查):** Validate `ResultsDocument` schema, cohort-flow arithmetic, definition completeness, and numeric audit between manuscript prose and `result_tables.json`.
2. **`pe_results_write_manuscript` (生成论文手稿与PDF):** Render the verified manuscript and bibliography under `<ws>/manuscript/`.
3. **`pe_export_package` (导出研究交付包):** Bundle `<ws>/results/`, `<ws>/figures/`, and `<ws>/manuscript/` (excluding raw/prepared tables) into the final deliverable package.

Use the export feedback to resolve each open or substituted endpoint. Record a matching estimate or a supported not_estimable reason code. Keep suppressed results disclosed. If the export reports empty_bibliography, add verified references and render again. For protocol_missing, freeze the protocol if feasible and export again. The package can close as completed_not_estimable when every endpoint has a supported reason.
