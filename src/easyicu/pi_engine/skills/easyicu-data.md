---
name: easyicu-data
description: "Consult before calling pe_data_sources, pe_concepts_*, or pe_data_build_table: verify data sources, units, time-zero alignment, hospital-lab linkage, and disclose accepted builder defaults while keeping row-level tables in the workspace (数据源、构表默认参数与变量提取决策点)."
triggers:
  tools: ["pe_data_sources", "pe_concepts_*", "pe_data_build_table", "pe_data_outcomes", "pe_ideas_*"]
  families: [cardiovascular, demographics, labs, medications, microbiology, neurological, outcome, output, renal, respiratory, severity, vitals]
  methods: {}
sections:
  core_tool_flow: &core "Core Tool Flow (`pe_data_*` / `pe_concepts_*`)"
  time_alignment_semantics: &time "Time Alignment, Aggregation & Data Semantics (时间对齐、聚合与数据语义)"
  lab_linkage_window: "Hospital-Lab Linkage & Time Window (检验指标与入ICU时间窗)"
  privacy_workspace: "Privacy & Workspace Boundary (隐私红线与工作区边界)"
  family_demographics: *core
  family_medications: *core
  family_microbiology: *core
  family_severity: *core
  family_cardiovascular: *time
  family_neurological: *time
  family_renal: *time
  family_respiratory: *time
---

# EasyICU Data & Concepts (数据源、队列与变量提取)

When to use: before `pe_data_sources`, `pe_concepts_*`, `pe_data_build_table` (sources, windows, aggregation, linkage, defaults).

## Core Tool Flow (`pe_data_*` / `pe_concepts_*`)
- **Sources:** List DBs (e.g. `miiv`, `eicu_demo`). Verify conversion/preparation before extracting. Never query raw unindexed downloads.
- **Concepts:** Find registered keys via `pe_concepts_*` (e.g. `lact`, `crea`, `bili`, `hr`, `map`, `sep3`, `sofa`, `sofa2`, `aki_stage`) then verify canonical units, aggregation semantics, and DB coverage before extraction.
- **Cohort tables:** `pe_data_*` extracts demographics (age, sex, admission info), outcomes (mortality, ICU/hospital LOS), and time-aligned concepts to Parquet in `<ws>/tables/`.
- **Feasibility tiers:** Classify ideas into 4 tiers (`executable`, `T1_reextract`, `T2_new_concept`, `T3_not_in_db`) by DB concept and item-index availability. <!-- carry: src/easyicu/research_agent/discovery/idea_mining_feasibility_tier.py:187 -->

## Time Alignment, Aggregation & Data Semantics (时间对齐、聚合与数据语义)
- **Feature timing:** Anchor windowed features to explicit study time zero (ICU/hospital admission or event onset). Before joins, check columns, dtypes, rounded non-missing counts. <!-- carry: src/easyicu/research_agent/icu_rules.py:828 -->
- **Within-window aggregation by variable kind:** median/IQR (skewed labs, ordinal scores), any/presence (binary interventions), worst/max (severity scores). <!-- carry: src/easyicu/research_agent/icu_rules.py:861 -->
- **Across ICU DBs:** Harmonise units and handle outliers before scaling, pooling, or external validation. <!-- carry: src/easyicu/research_agent/icu_rules.py:934 -->
- **Measurement frequency:** It reflects acuity; audit companion indicators/counts alongside values. <!-- carry: src/easyicu/research_agent/icu_rules.py:1104 -->
- **Event indicators vs true missingness:** Distinguish positive-only event indicators (absence = no recorded event) and conditional event-time columns (missing = N/A when `event = 0`) from true measurement missingness. <!-- carry: src/easyicu/research_agent/research_context/observation_semantics.py:76 -->
- **Treatment capture:** Check DB coverage (care setting, pre-admission visibility, absent agents) before authorizing a binary unexposed control arm or causal treatment contrast. <!-- carry: src/easyicu/research_agent/planning/treatment_capture.py:122 -->

## Hospital-Lab Linkage & Time Window (检验指标与入ICU时间窗)
- Hospital lab tables often lack native ICU stay IDs; EasyICU links each lab to one stay via admission discharge ordering (earliest ICU discharge >= measurement, else latest; ties by stay order) or a bounded stay window when admission linkage is absent.
- Default extraction includes pre-admission/post-discharge windows around the ICU stay before binning. For strictly in-ICU measurements, request unbinned extraction and filter to ICU-relative hours `[0, icu_los]` before aggregating.
- Always check units, time anchor, coverage, and linkage against the question. Document EasyICU-sourced variables in manuscript.
- **Disclose builder defaults:** Record every accepted `pe_data_build_table` default (population filter, first-stay deduplication, concept aggregation/window, pre-/post-ICU lab linkage, absence coding) explicitly in `ResultsDocument.definitions` and Methods.

## Privacy & Workspace Boundary (隐私红线与工作区边界)
- **Rows:** Keep patient/stay/event tables in `<ws>/tables/`. Never expose raw rows, record lists, or patient/stay/admission IDs to the model.
- **Tool outputs:** Paths, schemas, guarded aggregates only (counts rounded to `round_to`; cells below `min_cell` suppressed as `<min_cell`).
- **Deliverables:** Never copy prepared tables or raw exports into `<ws>/manuscript/` or the final package.
