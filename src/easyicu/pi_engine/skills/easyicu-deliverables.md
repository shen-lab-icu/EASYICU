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

When to use: before `pe_results_record`, `pe_validators_*`, `pe_numeric_audit_manuscript`, `pe_results_write_manuscript`, `pe_export_package` (outputs, figures, finish sequence).

## `ResultsDocument` Contract (`contracts.py`)
Write `<ws>/results/result_tables.json` as `ResultsDocument` (`schema_version: "easyicu.pi_engine.results/1"`, extra keys forbidden):
- **Metadata:** `question`, `database`.
- **Flow & definitions:** `cohort_flow` (`FlowStep`: `step`, `n`, `excluded`, `reason`) and `definitions` (`Definition`: `role`, `key`, `variant`, `note`).
- **Estimates & tables:** `estimates` (`Estimate`: `id`, `label`, `measure`, `estimate`, `ci_low`, `ci_high`, `p_value`, `n`, `events`, `method`, `model_id`, `supported`, `unsupported_reason`) and `tables` (`ResultTable`: `id`, `title`, `columns`, `rows`).
- **P-values:** Floor exact p-values at `1e-300` (underflow must never print `0.000`) with consistent display precision. <!-- carry: src/easyicu/research_agent/reporting/p_values.py:8 -->
- **Artifacts & limitations:** `figures` (relative paths under `<ws>/figures/`) and `limitations`.

## Figures, Manuscript & References (图表、论文手稿与参考文献)
- **Main figures:** Distinct chart types for cohort/data quality, descriptive exposure-outcome, primary estimand, robustness/calibration. <!-- carry: src/easyicu/research_agent/planning/figure_strategy.py:56 -->
- **Typography & privacy:** Publication-grade typography (>=5.5 pt annotation font, log-spaced ratio ticks, non-overlapping labels, paired SVG+PNG) with clear titles, units, and rounded aggregate n; never plot patient IDs or `<min_cell` counts. <!-- carry: src/easyicu/research_agent/figures/publication.py:45 -->
- **Manuscript:** Use IMRaD for `<ws>/manuscript/manuscript.md` (`manuscript.pdf`) (structured Abstract, Introduction, Methods: Design/Variables/Statistics, Results, Discussion, Limitations, Conclusions) without tool jargon; **trace every prose number directly to `<ws>/results/result_tables.json`**. <!-- carry: src/easyicu/research_agent/reporting/manuscript_quality.py:52 -->
- **Cross-database replication reporting:** When the tool is available and `pe_replicate_across_dbs` writes `results/replication/<id>.json`, report per-database results and random-effects pooled summary (with I²) in Results or the Supplement as supporting evidence; primary estimate/estimand stay primary.
- **BibTeX (`<ws>/manuscript/references.bib`):** Search via `pe_literature_search`, save selected `citation_keys` via `pe_results_record`, and cite them. Never fabricate authors, titles, journals, or DOIs.

## Required Finish Sequence (标准收尾顺序)
Validators give non-blocking structured feedback. Fix issues and rerun until clean:
1. **`pe_validators_*`:** Check `ResultsDocument` schema, flow arithmetic, complete definitions, and prose numbers vs `result_tables.json`.
2. **`pe_results_write_manuscript`:** Render verified manuscript/PDF and bibliography to `<ws>/manuscript/`.
3. **`pe_export_package`:** Package `<ws>/results/`, `<ws>/figures/`, and `<ws>/manuscript/`; exclude raw/prepared tables.

Resolve each open/substituted endpoint from export feedback (matching estimate or supported not_estimable reason code). Disclose suppression. On empty_bibliography, add verified references and re-render. On protocol_missing, freeze if feasible and re-export. All endpoints with supported reasons close as completed_not_estimable.
