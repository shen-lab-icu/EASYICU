---
name: easyicu-deliverables
description: "Produce ResultsDocument JSON, figures, manuscript sections, and BibTeX references with full numeric traceability, then finish with pe_validators_*, pe_results_write_manuscript, and pe_export_package. Use when assembling results, writing the manuscript, or exporting the study package (结果文档、图表、论文手稿、参考文献与导出打包)."
---

# EasyICU Deliverables & Finish Pipeline (交付物规范与收尾流程)

## `ResultsDocument` Contract (`contracts.py`)
Write `<ws>/results/result_tables.json` conforming strictly to `ResultsDocument` (`schema_version: "easyicu.pi_engine.results/1"`, extra keys forbidden):
- **Metadata:** `question`, `database`.
- **Flow & definitions:** `cohort_flow` (`FlowStep`: `step`, `n`, `excluded`, `reason`) and `definitions` (`Definition`: `role`, `key`, `variant`, `note`).
- **Estimates & tables:** `estimates` (`Estimate`: `id`, `label`, `measure`, `estimate`, `ci_low`, `ci_high`, `p_value`, `n`, `events`, `method`, `model_id`, `supported`, `unsupported_reason`) and `tables` (`ResultTable`: `id`, `title`, `columns`, `rows`).
- **Artifacts & caveats:** `figures` (relative paths under `<ws>/figures/`) and `limitations`.

## Figures, Manuscript & References (图表、论文手稿与参考文献)
- **Figures (`<ws>/figures/`):** Save publication-ready PNG/SVG with clear titles, axis labels, units, and rounded aggregate sample sizes; never plot per-patient identifiers or unmasked small cells (`<min_cell`).
- **Manuscript (`<ws>/manuscript/manuscript.md`, `manuscript.pdf`):** Include Title, Abstract, Introduction, Methods, Results, Discussion, Limitations, and References. **Every number in the text must trace directly to `<ws>/results/result_tables.json`** (数值全链路溯源); never invent, round inconsistently, or copy unverified scratch numbers.
- **BibTeX (`<ws>/manuscript/references.bib`):** Populate verified citations via `pe_literature_*` matching every in-text citation key; never fabricate authors, titles, journals, or DOIs.

## Required Finish Sequence (标准收尾顺序)
Validators give structured feedback rather than hard gates—fix every flagged issue and re-run until clean:
1. **`pe_validators_*` (一致性与数值核查):** Validate `ResultsDocument` schema, cohort-flow arithmetic, definition completeness, and numeric audit between manuscript prose and `result_tables.json`.
2. **`pe_results_write_manuscript` (生成论文手稿与PDF):** Render the verified manuscript and bibliography under `<ws>/manuscript/`.
3. **`pe_export_package` (导出研究交付包):** Bundle `<ws>/results/`, `<ws>/figures/`, and `<ws>/manuscript/` (excluding raw/prepared tables) into the final deliverable package.
