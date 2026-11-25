---
name: easyicu-data
description: "Discover ICU data sources, build cohorts, and extract standardized concepts and outcomes via pe_data_* and pe_concepts_* tools while keeping row-level tables in the workspace (aggregates only). Use when selecting sources, checking concepts/units, or building analysis tables (数据源、队列构建、变量与结局提取)."
---

# EasyICU Data & Concepts (数据源、队列与变量提取)

## Core Tool Flow (`pe_data_*` / `pe_concepts_*`)
- **Discover sources (数据源发现):** Inspect available databases (e.g. `miiv`, `eicu_demo`) and verify a source is converted/prepared before extraction; never query raw unindexed downloads directly.
- **Inspect concepts (概念与单位查询):** Use `pe_concepts_*` to search registered concept keys (e.g. `lact`, `crea`, `bili`, `hr`, `map`, `sep3`, `sofa`, `sofa2`, `aki_stage`) and confirm canonical units, aggregation semantics, and database coverage before extracting.
- **Build cohorts & tables (队列与分析表构建):** Use `pe_data_*` to extract demographics (人口学特征: age, sex, admission info), clinical outcomes (临床结局: mortality, ICU/hospital length of stay), and time-aligned concepts into parquet files under `<ws>/tables/`.
- **Time alignment & binning (入ICU相对时间与分箱):** EasyICU aligns observations to ICU admission in relative hours and aggregates per interval (e.g. hourly/24 h min/max/median). Inspect returned schema summaries (column names, dtypes, rounded non-missing counts) before joining.

## Hospital-Lab Linkage & Time Window (检验指标与入ICU时间窗)
- Hospital lab tables often lack native ICU stay IDs. EasyICU links each lab to one stay using admission-level discharge ordering (earliest ICU discharge at or after measurement; otherwise latest discharge; ties by stay order) or a bounded stay-level window when admission linkage is absent.
- Default concept extraction includes a pre-admission and post-discharge window around the ICU stay before binning. When the research question requires strictly in-ICU measurements (仅限ICU住院期间指标), request unbinned extraction and filter to ICU-relative hours within `[0, icu_los]` before aggregating.
- Always check units, time anchor (时间锚点), coverage, and linkage against the clinical question, and record in the manuscript which variables came from EasyICU.

## Privacy & Workspace Boundary (隐私红线与工作区边界)
- **Workspace-only rows (行级数据仅留存工作区):** All patient/stay/event-level analysis tables stay in `<ws>/tables/`. The model never sees raw rows, record lists, or patient/stay/admission identifiers.
- **Aggregates only (仅返回汇总统计):** Tool outputs return file paths, schemas, and guarded aggregates (counts rounded to `round_to`, cells below `min_cell` suppressed as `<min_cell`).
- **Keep prepared data out of deliverables (交付物不含原始/预处理表):** Never copy prepared tables or raw exports into `<ws>/manuscript/` or the final export package.
