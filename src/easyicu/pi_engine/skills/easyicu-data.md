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

When to use: Read before `pe_data_sources`, `pe_concepts_*`, or `pe_data_build_table` when choosing sources, concept windows, aggregations, lab linkage, or accepting builder defaults.

## Core Tool Flow (`pe_data_*` / `pe_concepts_*`)
- **Discover sources (数据源发现):** Inspect available databases (e.g. `miiv`, `eicu_demo`) and verify a source is converted/prepared before extraction; never query raw unindexed downloads directly.
- **Inspect concepts (概念与单位查询):** Use `pe_concepts_*` to search registered concept keys (e.g. `lact`, `crea`, `bili`, `hr`, `map`, `sep3`, `sofa`, `sofa2`, `aki_stage`) and confirm canonical units, aggregation semantics, and database coverage before extracting.
- **Build cohorts & tables (队列与分析表构建):** Use `pe_data_*` to extract demographics (人口学特征: age, sex, admission info), clinical outcomes (临床结局: mortality, ICU/hospital length of stay), and time-aligned concepts into parquet files under `<ws>/tables/`.
- **Feasibility tiers (可行性分级):** Classify candidate ideas into four feasibility tiers (`executable`, `T1_reextract`, `T2_new_concept`, `T3_not_in_db`) using database concept and item-index availability. <!-- carry: src/easyicu/research_agent/discovery/idea_mining_feasibility_tier.py:187 -->

## Time Alignment, Aggregation & Data Semantics (时间对齐、聚合与数据语义)
- **Align features to time zero (对齐时间零点):** Align all time-windowed features to an explicit study time zero (ICU admission, hospital admission, or event onset) and inspect returned schema summaries (column names, dtypes, rounded non-missing counts) before joining. <!-- carry: src/easyicu/research_agent/icu_rules.py:828 -->
- **Aggregation by variable kind (按变量类型选择聚合函数):** Choose within-window aggregation functions by variable kind: median/IQR for skewed labs or ordinal scores, any/presence for binary interventions, and worst/max for severity scores. <!-- carry: src/easyicu/research_agent/icu_rules.py:861 -->
- **Units & outliers across databases (单位统一与异常值处理):** Harmonise clinical units and handle outliers before scaling, pooling, or externally validating across ICU databases. <!-- carry: src/easyicu/research_agent/icu_rules.py:934 -->
- **Measurement frequency & acuity (测量频次反映病情严重度):** Recognise that measurement frequency reflects clinical acuity and audit companion measurement-indicator/count columns alongside observed values. <!-- carry: src/easyicu/research_agent/icu_rules.py:1104 -->
- **Event indicators vs true missingness (阳性事件指示与真实缺失区分):** Distinguish positive-only event indicators (absence means no recorded event) and conditional event-time columns (missing time is not-applicable when `event = 0`) from true measurement missingness. <!-- carry: src/easyicu/research_agent/research_context/observation_semantics.py:76 -->
- **Treatment-capture coverage (治疗记录覆盖核查):** Verify database treatment-capture coverage (care setting, pre-admission visibility, and absent agents) before authorizing a binary unexposed control arm or causal treatment contrast. <!-- carry: src/easyicu/research_agent/planning/treatment_capture.py:122 -->

## Hospital-Lab Linkage & Time Window (检验指标与入ICU时间窗)
- Hospital lab tables often lack native ICU stay IDs. EasyICU links each lab to one stay using admission-level discharge ordering (earliest ICU discharge at or after measurement; otherwise latest discharge; ties by stay order) or a bounded stay-level window when admission linkage is absent.
- Default concept extraction includes a pre-admission and post-discharge window around the ICU stay before binning. When the research question requires strictly in-ICU measurements (仅限ICU住院期间指标), request unbinned extraction and filter to ICU-relative hours within `[0, icu_los]` before aggregating.
- Always check units, time anchor (时间锚点), coverage, and linkage against the clinical question, and record in the manuscript which variables came from EasyICU.
- **Disclose builder defaults (披露构表默认参数):** Whenever accepting `pe_data_build_table` defaults (population filter, first-stay deduplication, concept aggregation/window, pre-/post-ICU lab linkage, or absence coding), record every accepted default explicitly in `ResultsDocument.definitions` and Methods.

## Privacy & Workspace Boundary (隐私红线与工作区边界)
- **Workspace-only rows (行级数据仅留存工作区):** All patient/stay/event-level analysis tables stay in `<ws>/tables/`. The model never sees raw rows, record lists, or patient/stay/admission identifiers.
- **Aggregates only (仅返回汇总统计):** Tool outputs return file paths, schemas, and guarded aggregates (counts rounded to `round_to`, cells below `min_cell` suppressed as `<min_cell`).
- **Keep prepared data out of deliverables (交付物不含原始/预处理表):** Never copy prepared tables or raw exports into `<ws>/manuscript/` or the final export package.
