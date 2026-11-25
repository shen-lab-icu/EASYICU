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
- **KDIGO AKI:** Extract `aki_stage`, `aki_stage_creat`, `aki_stage_uo`, `aki_stage_rrt`; set `missing_components`. When urine output, creatinine, or RRT is missing, never pool partial rows as non-AKI; disclose creatinine-only.
- **Chronic-dialysis / ESRD screening:** Before AKI/renal endpoints, exclude/stratify maintenance RRT/dialysis stays; disclose coverage or unavailability.
- **Sepsis-3 & scores:** Use `sep3`, `sofa`, `sofa2` (with sub-scores), not hand-coded rules.
- **Table absence semantics:** Code `positive_only_event` absence negative only when capture-justified and stated in Methods; never code `missing_is_unknown` negative; log `Definition.absence_coded_negative`.
- **Diagnosis codes:** Stay-level membership, not onset timestamps. <!-- carry: src/easyicu/research_agent/icu_rules.py:788 -->
- **Exposure groups:** Mutually exclusive ordered intervals, reference level, explicit unmeasured policy (separate vs excluded). <!-- carry: src/easyicu/research_agent/planning/exposure_group_spec.py:124 -->
- **Eligibility missingness:** Set `complete_case`, `treat_as_not_met`, or `stop` on partially observed criteria. <!-- carry: src/easyicu/research_agent/planning/population_spec.py:316 -->
- **Units & windows:** Check mmol/L vs mg/dL, mmHg, hours vs days, baselines, lab linkage.
## Disclosing Deviations (偏离标准定义的披露)
- Custom rule: log formula/threshold/anchor in `Definition.note`/Methods; state bias direction in Limitations.
### Windowed Concept Defaults
- Default: concept-dict min/max bounds (exclusions undisclosed), `[s,e)` unclipped (`builder_terminal_clipping=False`, ±24 h episode), unweighted `mean/median/min/max`, left-join missingness. Impact: post-discharge/death & unweighted values skew summaries. Declare: `aggregation`, `declare{window,validity_filter,tie_break,weighting,missingness}` (`window.clip` if supported).
### Labs (crea, lact)
- Default: `crea` 0-25 mg/dL, `lact` 0-50 mmol/L; MIIV rolls to earliest discharge>=collect (±24 h stay/episode, 168 h pre-ICU). 1st-day vs mimic-code: ranked stay attribution (subject-day <=0.7 pts >=98%; MIIV unit conv 0.0); in-ICU max=kdigo_creatinine.sql (~1.6 pts vs first_day_lab crea); `lact` keeps art/ven/untyped BG w/o pO2 vs bg.sql#L93-L94 (80.2%; Singer 2016 doi 10.1001/jama.2016.0287); `glu` max: chem+BG vs chemistry.sql#L15-L25 (chart vitalsign.sql#L54; 85.1%, 99.3% chem). Declare: `aggregation`, `declare{source_precedence,window,validity_filter,code_list}`.
### Vitals (map, hr)
- Default: `map` 1-250, `sbp` 1-300 mmHg, `hr` 0-300 bpm; unweighted, unclipped. MAP/SBP min: invasive/ICU hour, else cuff vs mimic-code timestamp channel-avg (vitalsign.sql#L10-L27), bounds <300/<400 (EasyICU <=250/<=300; MAP 92.5%, SBP 93.1%). RR max: max across channels vs mimic-code timestamp-avg + upper bound (vitalsign.sql#L31-L36,#L55-L62; 94.1%, 99.7% timestamp-avg). Impact: source/density skew. Declare: `aggregation`, `declare{source_precedence,weighting,window,validity_filter}`.
### KDIGO / AKI
- Default: `MIT_LCP_KDIGO_REFERENCE_PORT_V1`, lowest prior `crea` `[t-48h,t)`/`[t-168h,t)` (no pre-adm/imputed baseline), complete 6/12/24 h urine with static `weight`, active RRT=stage 3, `missing_components="available_criteria"` (1 negative->stage 0; logs `criterion_combinations`) vs `all_required` (all 3 observed), dialysis screen on AKI keys only. Impact: partial stage-0/unscreened dialysis bias. Declare: `missing_components`, `declare{window,weighting,missingness,source_precedence}` (`absence` if supported).
### Sepsis-3 (sep3)
- Default: SI = abx->culture <=24 h or culture->abx <=72 h, `si_window="first"`, SOFA delta >=2 vs cummin `[SI-48h, SI+24h]`, undeclared `positive_only_event`. Impact: unrecorded `sep3` mixes non-sepsis/uncaptured abx-cultures; misses later episodes. Declare: `declare{missingness,tie_break,source_precedence,window,code_list}` (`absence` if supported).
### Ventilation (mech_vent, vent_ind)
- Default: `win_tbl` (`dur_var`) rejected by `pe_data_build_table` (stay/windowed). Impact: ad-hoc proxies misclassify invasive vent onset/duration. Set/declare: `declare{window,source_precedence,missingness,code_list}`; disclose sandbox derivation as deviation.
- Procedure-based ventilation vs mimic-code stock flag agrees 91.3% (any invasive vent in 24 h), 71.3% (duration), 87.2% (class; chart replay >=99.9%); drivers: `procedureevents` vs `chartevents`, endpoint carry to next class (duration 80.0% without), 14 h gap split, tracheostomy override.
### Vasopressors (norepi_rate, vaso_ind, norepi_equiv)
- Default: `norepi_rate` 0-5 mcg/kg/min, unweighted max/mean (no cum. dose), positive-only/unknown (capture registry). `norepi_equiv` sums hourly intensities (dopamine/150, +2 phenylephrine `phn_rate` items) vs mimic-code concurrent-agent peak (dopamine/100): agrees 43.8%, 84.3% concurrent peak, 89.8% +/100; `norepi_rate_max` conformant (97.9%; Khanna 2017 ATHOS-3 /150; Goradia 2021, Kotani 2023 /100). Declare: `aggregation`, `declare{weighting,source_precedence,missingness,validity_filter}` (`absence`).
### Urine Output (urine, urine24)
- Default: `urine` 0-5000 mL/chart; dict `sum` unsupported (`mean/median/min/max` only, no total), `urine24` needs full 24 h, unclipped. Impact: averaged charts miss oliguria; unclipped skews terminal output. Declare: `aggregation`, `declare{tie_break,weighting,window,censoring}`.
### LOS & Mortality
- Default: `death` uses profile mortality; landmark restarts follow-up; `mort_{28,90,365}d` censor at horizon, drop unsupported stays; `los_*` pool deaths & live discharges. Impact: pooled deaths bias LOS; missing support biases horizon rates. Declare: `declare{censoring,source_precedence,window}` (disclose `los_*` deaths).
