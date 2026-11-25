---
name: easyicu-definitions
description: "Consult before calling pe_concepts_* or freezing cohort, exposure, and endpoint definitions in pe_data_build_table: choose registered variants, handle KDIGO missing components via missing_components, screen chronic dialysis/ESRD, and disclose deviations (临床定义、KDIGO缺失组分与慢性透析筛查决策点)."
triggers:
  tools: ["pe_concepts_*", "pe_data_build_table", "pe_validators_definitions"]
  families: ["aki", labs, outcome, output, sepsis, vasopressors, ventilation, vitals]
  methods: {}
sections:
  registered_first: "Registered-First Rule (优先使用已注册定义)"
  definition_pitfalls: "Key EasyICU Definition Pitfalls (常见定义陷阱)"
  disclosing_deviations: "Disclosing Deviations (偏离标准定义的披露)"
  windowed_default: "Windowed Concept Defaults"
  family_labs: "Labs (crea, lact)"
  family_vitals: "Vitals (map, hr)"
  family_aki: "KDIGO / AKI"
  family_sepsis: "Sepsis-3 (sep3)"
  family_ventilation: "Ventilation (mech_vent, vent_ind)"
  family_vasopressors: "Vasopressors (norepi_rate, vaso_ind, norepi_equiv)"
  family_output: "Urine Output (urine, urine24)"
  family_outcome: "LOS & Mortality"
---
# EasyICU Clinical Definitions (临床定义与标准口径)
When to use: Read before `pe_concepts_*` or `pe_data_build_table` for KDIGO missing-component ascertainment, chronic-dialysis screening, family defaults, and deviations.
## Registered-First Rule (优先使用已注册定义)
- **Registered concepts:** Check `pe_concepts_*` first; use registered definitions over ad-hoc rules.
- **Variant & rationale:** Name exact `key`/`variant` (SOFA vs SOFA-2, mortality horizon, max vs mean) and why.
- **`ResultsDocument.definitions`:** Log `population`/`exposure`/`outcome`/`covariate`/`other` with `role`, `key`, `variant`, `note`.
## Key EasyICU Definition Pitfalls (常见定义陷阱)
- **KDIGO AKI:** Extract `aki_stage`, `aki_stage_creat`, `aki_stage_uo`, `aki_stage_rrt`; set `missing_components`. When urine output, creatinine, or RRT is missing, never pool partial rows as non-AKI; disclose creatinine-only as deviation.
- **Chronic-dialysis / ESRD screening:** Before AKI/renal endpoints, exclude/stratify maintenance RRT/dialysis stays; disclose coverage or unavailability.
- **Sepsis-3 & scores:** Use `sep3`, `sofa`, `sofa2` (with sub-scores), not hand-coded rules.
- **Table absence semantics:** Code `positive_only_event` absence negative only when capture-justified and stated in Methods; never code `missing_is_unknown` negative; log `Definition.absence_coded_negative`.
- **Diagnosis codes:** Stay-level membership, not onset timestamps. <!-- carry: src/easyicu/research_agent/icu_rules.py:788 -->
- **Exposure groups:** Mutually exclusive ordered intervals, reference level, explicit unmeasured policy (separate vs excluded). <!-- carry: src/easyicu/research_agent/planning/exposure_group_spec.py:124 -->
- **Eligibility missingness:** Set `complete_case`, `treat_as_not_met`, or `stop` for every cohort criterion on partially observed variables. <!-- carry: src/easyicu/research_agent/planning/population_spec.py:316 -->
- **Units & windows:** Check mmol/L vs mg/dL, mmHg, hours vs days, baselines, lab linkage.
## Disclosing Deviations (偏离标准定义的披露)
- Custom rule: log formula/threshold/anchor in `Definition.note`/Methods; state bias direction in Limitations.
### Windowed Concept Defaults
- Default: concept-dict min/max bounds (exclusions undisclosed), `[s,e)` unclipped (`builder_terminal_clipping=False`, ±24 h episode), unweighted `mean/median/min/max`, left-join missingness. Impact: post-discharge/death & unweighted values skew summaries. Set/declare: `aggregation`, `declare{window,validity_filter,tie_break,weighting,missingness}` (`window.clip` when supported).
### Labs (crea, lact)
- Default: `crea` 0-25 mg/dL, `lact` 0-50 mmol/L; MIIV ranked roll to earliest discharge>=collect (unlinked fallback ±24 h stay, 168 h pre-ICU); `[s,e)` `crea` (`lab>chart`) omits `first_day_lab.sql` -6 h pre-ICU. Audit (MIMIC-IV 1st-day vs mimic-code, stay agreement; descriptive, not target): `lact` art/ven/untyped BG w/o pO2 vs `bg.sql` (80.2%); `glu` max chem+BG vs `chemistry.sql` (85.1%, 99.3% chem; no `vitalsign.sql` chart). Impact: cross-stay/pre-ICU labs skew baselines. Set/declare: `aggregation`, `declare{source_precedence,window,validity_filter,code_list}`.
### Vitals (map, hr)
- Default: `map` 1-250, `sbp` 1-300 mmHg, `hr` 0-300 bpm; unweighted, unclipped; every `map`/`sbp` agg uses invasive preferred per ICU-relative hour, cuff only if absent; `resp` pools mapped channels raw. Audit (MIMIC-IV 1st-day vs mimic-code `vitalsign.sql`, stay agreement; descriptive, not a target): `map`/`sbp` min vs timestamp-avg & `<300/<400` (MAP 92.5% agreement, SBP 93.1% agreement); RR max vs timestamp-avg + cap (94.1% agreement). Impact: source/density skew. Set/declare: `aggregation`, `declare{source_precedence,weighting,window,validity_filter}`.
### KDIGO / AKI
- Default: `MIT_LCP_KDIGO_REFERENCE_PORT_V1`, lowest prior `crea` `[t-48h,t)`/`[t-168h,t)` (no pre-adm/imputed baseline), complete 6/12/24 h urine with static `weight`, active RRT=stage 3, `missing_components="available_criteria"` (1 negative->stage 0; logs `criterion_combinations`) vs `all_required` (all 3 observed), dialysis screen on AKI keys only. Impact: partial stage-0/unscreened dialysis bias. Set/declare: `missing_components`, `declare{window,weighting,missingness,source_precedence}` (`absence` when supported).
### Sepsis-3 (sep3)
- Default: SI = abx->culture <=24 h or culture->abx <=72 h, `si_window="first"`, SOFA delta >=2 vs cummin `[SI-48h, SI+24h]`, undeclared `positive_only_event`. Impact: unrecorded `sep3` mixes non-sepsis/uncaptured abx-cultures; misses later episodes. Declare: `declare{missingness,tie_break,source_precedence,window,code_list}` (`absence` when supported).
### Ventilation (mech_vent, vent_ind)
- Default: `win_tbl` (`dur_var`) rejected by `pe_data_build_table` (stay/windowed). Impact: ad-hoc proxies misclassify vent onset/duration. Declare: `declare{window,source_precedence,missingness,code_list}`; disclose sandbox derivation as deviation.
- Audit (MIMIC-IV vs mimic-code `ventilation.sql`, stay agreement; descriptive, not target): 91.3% 24 h invasive vent, 71.3% duration, 87.2% class (raw-chart replay >=99.9% on all 3); drivers: `procedureevents` vs `chartevents`, endpoint carry (replay dur 80.0% w/o), 14 h gap split, tracheostomy override.
### Vasopressors (norepi_rate, vaso_ind, norepi_equiv)
- Default: `norepi_rate` 0-5 mcg/kg/min, unweighted max/mean (no cum.), positive-only/unknown absence (capture reg.); `norepi_rate_max` peak rate. Audit (MIMIC-IV 1st-day vs mimic-code norepinephrine_equivalent_dose.sql, stay agreement; descriptive, not target): `norepi_equiv` hourly sum (dopa/150, +2 `phn_rate`) vs concurrent-interval peak (/100): 43.8%. Impact: bursts skew rates; unverified capture biases controls. Set/declare: `aggregation`, `declare{weighting,source_precedence,missingness,validity_filter}` (`absence` when supported).
### Urine Output (urine, urine24)
- Default: `urine` 0-5000 mL/chart; dict `sum` unsupported (`mean/median/min/max` only, no total), `urine24` needs full 24 h, unclipped. Impact: averaged charts miss oliguria; unclipped skews terminal output. Set/declare: `aggregation`, `declare{tie_break,weighting,window,censoring}`.
### LOS & Mortality
- Default: `death` uses profile mortality; landmark restarts follow-up; `mort_{28,90,365}d` censor at horizon, drop unsupported stays; `los_*` pool deaths & live discharges. Impact: pooled deaths bias LOS; missing support biases horizon rates. Declare: `declare{censoring,source_precedence,window}` (disclose `los_*` deaths).
