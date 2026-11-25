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
  family_windowed: "Windowed Concept Defaults"
  family_labs: "Labs (crea, lact)"
  family_vitals: "Vitals (map, hr)"
  family_kdigo: "KDIGO / AKI"
  family_sepsis: "Sepsis-3 (sep3)"
  family_ventilation: "Ventilation (mech_vent, vent_ind)"
  family_vasopressors: "Vasopressors (norepi_rate, vaso_ind, norepi_equiv)"
  family_urine: "Urine Output (urine, urine24)"
  family_los_mortality: "LOS & Mortality"
---
# EasyICU Clinical Definitions (临床定义与标准口径)
When to use: Read before `pe_concepts_*` or `pe_data_build_table` for KDIGO missing-component ascertainment, chronic-dialysis screening, family defaults, and deviations.
## Registered-First Rule (优先使用已注册定义)
- **Use registered concepts:** Check `pe_concepts_*` first and use registered definitions for syndromes, scores, organ support, labs, and outcomes; avoid ad-hoc rules when a registered concept exists.
- **State the variant and why:** Name the exact `key` and `variant` (e.g. SOFA vs SOFA-2, mortality horizon, max vs mean exposure) and state why it fits the question.
- **Record in `ResultsDocument.definitions`:** Log every `population`, `exposure`, `outcome`, `covariate`, and `other` definition with `role`, `key`, `variant`, and `note`.
## Key EasyICU Definition Pitfalls (常见定义陷阱)
- **KDIGO AKI ascertainment & missing components:** Extract `aki_stage` with `aki_stage_creat`, `aki_stage_uo`, `aki_stage_rrt` and set `missing_components` (`available_criteria` default vs `all_required`). When urine output, creatinine, or RRT is missing, never pool partial rows into non-AKI controls; disclose creatinine-only rules as a deviation.
- **Chronic-dialysis / ESRD screening:** Before an AKI cohort or renal endpoint, screen pre-existing chronic dialysis, maintenance RRT, or ESRD; exclude/stratify maintenance-dialysis stays and disclose coverage/excluded counts (or unavailability).
- **Sepsis-3 & severity scores:** Use registered `sep3`, `sofa`, or `sofa2` (with sub-scores when needed) rather than hand-coding raw thresholds.
- **Table absence semantics:** Code `positive_only_event` absence as negative only if Methods state unrecorded stays were classified negative; never code `missing_is_unknown` as negative; log `Definition.absence_coded_negative`.
- **Diagnosis codes are stay-level:** Treat ICU diagnosis codes as stay-level cohort membership rather than timestamped onset times. <!-- carry: src/easyicu/research_agent/icu_rules.py:788 -->
- **Exposure groupings & reference level:** Define exposure groupings as mutually exclusive ordered intervals with an explicit policy for unmeasured stays (separate group vs excluded) and an explicit reference level. <!-- carry: src/easyicu/research_agent/planning/exposure_group_spec.py:124 -->
- **Eligibility missing-value policy:** Require an explicit missing-value policy (`complete_case`, `treat_as_not_met`, or `stop`) for every cohort inclusion/exclusion criterion referencing a partially observed variable. <!-- carry: src/easyicu/research_agent/planning/population_spec.py:316 -->
- **Units & time windows:** Verify units (mmol/L vs mg/dL, mmHg, hours vs days), baseline windows, and lab linkage before freezing a definition.
## Disclosing Deviations (偏离标准定义的披露)
- If coverage forces a custom rule: confirm no registered variant fits, log exact formula/threshold/anchor in `Definition.note` and Methods, and state bias direction in Limitations.
### Windowed Concept Defaults
- Default: concept-dict min/max bounds (out-of-range counts undisclosed), half-open `[s,e)` ICU window without terminal clip (`builder_terminal_clipping=False`, ±24 h episode), unweighted `mean/median/min/max`, left-join missingness. Impact: post-discharge/death values and unweighted rates bias summaries. Set/declare: `aggregation`, `declare{window, validity_filter, tie_break, weighting, missingness}` (`window.clip` when supported).
### Labs (crea, lact)
- Default: bounds (`crea` 0–25 mg/dL, `lact` 0–50 mmol/L); labs roll to earliest ICU discharge >= collection (unlinked fallback ±24 h stay, 12 h pre-ICU) over ±24 h episode; item IDs undisclosed. Impact: cross-stay or pre-/post-ICU labs skew in-ICU baselines. Set/declare: `aggregation`, `declare{source_precedence, window, validity_filter, code_list}`.
### Vitals (map, hr)
- Default: `map` 1–250 mmHg, `hr` 0–300 bpm; invasive vs cuff MAP precedence is producer-internal and undisclosed; unweighted window aggregations without terminal clip. Impact: source mixing and charting density distort nadir/mean acuity. Set/declare: `aggregation`, `declare{source_precedence, weighting, window, validity_filter}`.
### KDIGO / AKI
- Default: `MIT_LCP_KDIGO_REFERENCE_PORT_V1`, lowest prior `crea` in `[t-48h,t)`/`[t-168h,t)` (no pre-admission/imputed baseline), complete 6/12/24 h urine windows needing single static `weight`, `missing_components="available_criteria"` (one negative gives stage 0), dialysis screen only on AKI keys. Impact: partial-criterion stage-0 and unscreened dialysis bias AKI risk. Set/declare: `missing_components`, `declare{window, weighting, missingness, source_precedence}` (`absence` when supported).
### Sepsis-3 (sep3)
- Default: SI = abx→culture <=24 h or culture→abx <=72 h, first SI only (`si_window="first"`), SOFA delta >=2 from cummin in `[SI-48h, SI+24h]`, `positive_only_event` with no producer declaration. Impact: unrecorded `sep3` mixes non-sepsis with uncaptured abx/cultures and misses later episodes. Set/declare: `declare{missingness, tie_break, source_precedence, window, code_list}` (`absence` when supported).
### Ventilation (mech_vent, vent_ind)
- Default: `win_tbl` (`dur_var`) concepts currently rejected by `pe_data_build_table` on stay-level and windowed paths. Impact: ad-hoc proxies risk misclassifying invasive ventilation onset/duration. Set/declare: `declare{window, source_precedence, missingness, code_list}` and disclose any sandbox derivation as a deviation.
### Vasopressors (norepi_rate, vaso_ind, norepi_equiv)
- Default: `norepi_rate` 0–5 mcg/kg/min, equivalence factors undisclosed, unweighted max/mean rate (no cumulative dose), absence positive-only or unknown via capture registry. Impact: unweighted rates overweight burst charting and unverified capture mislabels controls. Set/declare: `aggregation`, `declare{weighting, source_precedence, missingness, validity_filter}` (`absence` when supported).
### Urine Output (urine, urine24)
- Default: `urine` 0–5000 mL/charting; dict specifies `sum` but builder supports only `mean/median/min/max` (no window total), `urine24` needs complete 24 h coverage, single static `weight`, no terminal clip. Impact: averaged charts miss oliguria volume and unclipped windows skew discharge/death output. Set/declare: `aggregation`, `declare{tie_break, weighting, window, censoring}`.
### LOS & Mortality
- Default: `death` uses profile mortality meaning; landmark restarts follow-up; `mort_{28,90,365}d` censor at horizon and drop stays lacking horizon support; `los_*` do not separate deaths from live discharges. Impact: pooling deaths with survivors biases LOS and missing horizon support biases fixed-horizon rates. Set/declare: `declare{censoring, source_precedence, window}` (disclose death handling in `los_*`).
