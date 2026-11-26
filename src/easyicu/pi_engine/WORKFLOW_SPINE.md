# WORKFLOW_SPINE

Status: approved S2516

**Problem.** In scored dev runs the estimate was right on one task. Errors fell in two places. (a) **Definitions**: lab-to-stay attribution, no terminal clipping, the creatinine baseline source, urine weight and windows, partial KDIGO evidence read as stage 0, the dialysis screen switched off, and unit checks not disclosed. (b) **Analysis completeness**: in 2 of 3 tasks the run ended without the requested endpoints and reported a different headline estimate. The cause is in the code. `_analysis_status` (`tools_results.py:362-365`) marks a package `completed` once **any one** supported estimate exists, and `system_prompt.md:18` repeats that rule. Nothing records which endpoints were requested.

**Approach.** Give the run an explicit spine of six records, each machine-readable and each consumed downstream. Records extend existing files and tools; this adds **no new receipt, authority or gate layer and no stage machine**. The agent may work in any order and loop. Validators stay advisory. Completion runs through the existing `INCOMPLETE_NUDGE` loop (`tools/pi_engine/pi_runner.mjs:77-80,87-90,110-116`) with one added rule, endpoint coverage (§2).

## 1. Spine overview

| # | Record (existing file) | Schema (new fields in **bold**) | Producer | Consumers |
|---|---|---|---|---|
| 1 | **Protocol**: `results/specs/<id>.json` + `freeze` event in `receipts/discovery.jsonl` | `Spec` (`discovery_safeguards.py:57-65`): `idea_id`, `discovery_db`, `population: Population`, `exposure: ConceptColumn` (**optional**, for descriptive and prevalence work), `outcome`, `covariates[]`, `method{tool,arguments}`, `target_trial: TargetTrialSpec?`, `negative_control?`; **`kind: confirmatory\|discovery\|descriptive`**, **`question: str≤2000`**, **`estimand{population_summary, contrast, measure, intercurrent: str}`**, **`index_time{anchor: icu_admission\|landmark, landmark_hours?}`**, **`endpoints: [Endpoint]`**, **`sensitivity_variants: [{id, axis: timing\|missingness\|cohort\|outcome_definition\|functional_form, change: str}]`**, **`amends: idea_id?`** | `pe_spec_freeze` (exists; immutable per id, `:190-191`. An amendment is a new id with `amends`, and the ledger records it as a deviation) | outcome-read-order audit (`observe`, `:337-373`), §2 coverage, `pe_validators_effect_measure`, `pe_validators_robustness_independence`, `pe_validators_target_trial`, Methods renderer, `pe_replicate_across_dbs` |
| 2 | **Cohort**: build output `definitions[key=population]` + `cohort_flow`, journaled in `receipts/analysis_calls.json` (`receipts.py:93-123`) | `population_rules{icu_stays, first_stay_order, adult/age/LOS bounds, chronic_dialysis{status,used,unavailable,not_used}, landmark}` (`tools_data.py:632-648`); **`index_stay: all\|first\|first_per_hospitalization`**; **`criteria: [{include\|exclude, key, window≤index, missing_policy: complete_case\|treat_as_not_met\|exclude}]`**; flow `{step: {n, excluded}}` rounded to 10 | `pe_data_build_table` | `pe_validators_flow`, `pe_validators_timing`, Table 1, Methods/flow figure, replication replay |
| 3 | **Definitions**: the C195 record per concept (same journal) | `key, source_concept, window, aggregation, missing_handling, absence_semantics, linkage, baseline, units, population_rules, null_reasons` + optional `terminal_clipping, unit_validation, availability, missing_components, criterion_combinations, rrt_scope, profile, smoothing` (`builder_definitions.py:7-14`); **`rule_elements{slot: RuleElement}`** (§3); **`absence: as_recorded\|assessable_negative`** | `pe_data_build_table` | Methods renderer (`render_definitions`, `tools_results.py:380`), `pe_validators_definitions` (absence coding, `validators.py:194-263`), `pe_validators_method_definitions`, replication coverage |
| 4 | **Analysis**: `analyses[]` in `receipts/analysis_calls.json` + `ResultsDocument.estimates` | analysis call `{tool, arguments (typed roles: outcome/event/treatment/group_by/covariates/strata/cluster, seed), table, database, estimates}` (`receipts.py:115-120`); `Estimate` (`contracts.py:100-114`) **+ `endpoint_id?`, `variant_id?`, `status: delivered\|completed_with_suppression\|not_estimable`, `not_estimable_reason?: NotEstimable`, `error_code?`** | `pe_methods_*` (25 tools), `pe_sandbox_run_python`, `pe_results_record` | §2 coverage, `pe_validators_flow`/`viability`/`plausibility`/`robustness`, numeric audit, replication `_primary` (`tools_replication.py`) |
| 5 | **Replication**: `results/replication/*.json` | `ReplicationReport` (`replication_artifacts.py:88-96`): per-database `status: replicated_estimate\|not_estimable\|concept_unavailable\|source_unavailable` (`:43-51`), pooled estimate, concordance verdict | `pe_replicate_across_dbs` (C192), `pe_spec_confirm` | `pe_validators_replication`, `pe_validators_replication_claims`, export manifest (`tools_results.py:544`) |
| 6 | **Reporting**: `manuscript/*`, `deliverables/result_tables.json`, `receipts/deliverables.json` | export feedback `{analysis_status, reason?}` (`tools_results.py:557-561`) **+ `endpoints{delivered, suppressed, not_estimable, open, substituted}: [id]`** | `pe_results_write_manuscript`, `pe_export_package` | `INCOMPLETE_NUDGE`, UI, scorer |

`Endpoint = {id, priority: primary|secondary, kind: effect|prevalence|incidence|descriptive|survival|contrast, outcome: ConceptColumn, exposure?: key, levels?: [ref, comparator], measure: OR|RR|HR|RD|mean_difference|median_difference|proportion|rate|RMST|AUROC, subgroup?: str, method_tool?: pe_methods_*}`. The agent copies the endpoints from the user's question; the prompt describes how in one generic sentence and holds nothing task-specific. Taxonomy "other" clauses also sit in records: model encoding, seeds, splits and matching (36 in all) are in the typed method arguments of record 4; eligibility gates (11) are `criteria` in record 2. The renderer prints both.

## 2. Completion rule: endpoint coverage

- An endpoint counts as **covered** when one of three holds. (1) Some estimate with its `endpoint_id` is `delivered`. (2) It is `completed_with_suppression`: estimated, with n or events below `min_cell`. The system derives this status, the agent does not set it; export already reports these as `privacy_suppressed` (`tools_results.py:481-493`). (3) It is `not_estimable` with a typed reason. **`NotEstimable`** = `concept_unavailable | outcome_horizon_unavailable | insufficient_events | model_not_identifiable | design_not_supported | computation_failed | source_unavailable`. The values match the replication vocabulary and map from existing error codes: `pe_column_unavailable`/`pe_population_unavailable` → concept; `pe_landmark_horizon` → horizon; viability findings → events; `sandbox_*` (C197) → computation. If no failed call in `run_receipt.tools_called` carries a matching `error_code`, the result gets an advisory flag only.
- **Substitution does not count.** The estimate's call must bind the endpoint's outcome key and exposure through the typed roles in record 4, and its `measure` must equal `endpoint.measure`. Otherwise it is `substituted`. Sandbox estimates bind through declared `roles` and are labelled `binding: declared`.
- **Package status.** `_analysis_status` returns `completed` iff every endpoint in the latest protocol is covered and at least one is `delivered` (or suppressed). If no protocol exists, today's ≥1-supported rule applies (backward compatible). With `not_completed`, the existing loop already resends `INCOMPLETE_NUDGE` while time remains; its text gains one generic clause: "for each id in endpoints.open or endpoints.substituted, estimate it or record it not_estimable with a reason code". There is no new gate: export still succeeds and only the honest status changes. `system_prompt.md:18` changes the same way.
- Method calls gain optional `endpoint_id`/`variant_id`. They are injected the way `idea_id`/`spec_hash` are (`registry.py:43-45`) and stamped into record 4 by `record_analysis`, so labels come from the call and not from later prose.

## 3. Definitions: rule-element slots

`RuleElement = {value: str|number|object, origin: engine_default|producer|declared, applied: bool, disclosure: str≤300}`. `applied=false` marks a declared value that the builder did not execute. Methods then states it as "declared; applied in code/…" (sandbox) or flags it. The slots follow the gap taxonomy (counts of clauses that published papers leave unspecified): **validity_filter (43), source_precedence (42), window (34), tie_break (21), weighting (10), censoring (3), missingness (13), code_list (16)**. The agent overrides through `ConceptColumn.declare{slot: str}` (declaration only) or through typed fields the builder executes: `window.clip`, `aggregation`, `absence`, `missing_components`. Every value is guarded text: no IDs and no row values.

Current engine defaults (per code). ⚠ = clinically questionable.

| Family | validity_filter | source_precedence | window / lookback | tie_break / aggregation | weighting | censoring | missingness / absence | code_list |
|---|---|---|---|---|---|---|---|---|
| All windowed concepts | concept-dict min/max via `filter_bounds` (`src/easyicu/concept/loader.py:51`); out-of-range count not disclosed ⚠ | producer | ICU-admission-relative half-open `[s,e)` (`tools_data.py:443-444`); **no terminal clip** (`builder_terminal_clipping: False`, `:687`), and the episode reaches +24 h after ICU discharge (`utils/time_units.py:42`) ⚠ | mean/median/min/max only (`:113`): no first/last/sum/count/any ⚠ | none: each observation weighs the same (`aggregate_by`) ⚠ for rates | — | left join; missing stays missing (`builder_definitions.py:39-43`) | `definition_version` only |
| Labs (crea, lact, …) | e.g. crea 0–25 mg/dL, lact 0–50 | MIIV labs **roll** to the earliest ICU discharge at or after collection; unlinked labs use ±24 h stay windows and a 168 h pre-ICU fallback (`tools_data.py:407-414`; `datasource.py:5366-5371`) ⚠ (not stay-bounded) | episode clip −24 h … +24 h (`tools_data.py:415-421`; `time_units.py:40,42`) | as above | — | — | as above | item ids not surfaced |
| Vitals (map, hr) | map 1–250, hr 0–300 | invasive vs non-invasive MAP precedence is producer-internal and not disclosed ⚠ | as above | as above | — | — | as above | — |
| KDIGO/AKI | — | profile `MIT_LCP_KDIGO_REFERENCE_PORT_V1` (`src/easyicu/data/aki-profile-registry.json`); RRT = any active RRT | **baseline = lowest strictly prior creatinine in [t−48h,t) and [t−168h,t)**; no pre-admission or imputed baseline ⚠; urine on complete 6/12/24 h windows | window max of the stage | urine/kg uses the static `weight` and **only when one value per stay** exists, otherwise urine stage is NA (`urine_weight_linkage.py:56-80`, `scores/urine_windows.py:101-109`) ⚠ | — | **`available_criteria`** default (`tools_data.py:130`; `builder_aki.py:108-112`): stage 0 requires assessed-negative creatinine. `all_required` requires creatinine and urine assessment; RRT is positive-only. Combinations disclosed. **Dialysis screen on only when an AKI key is built** (`tools_data.py:628-630`) ⚠ | — |
| Sepsis-3 (`sep3`) | — | SI = antibiotics→culture ≤24 h or culture→antibiotics ≤72 h (`scores/sepsis.py:131-136`) | SOFA Δ≥2 from the cumulative minimum in [SI−48h, SI+24h] (`sepsis.py:447-457`) | **first SI event only** (`si_window="first"`) ⚠ | — | — | Windowed default `assessable_negative`: zero requires antibiotic and culture capture, an observed SOFA component, and the whole window before ICU exit or death. The producer declares the SI rule, SOFA baseline and first SI. | infection codes by DB (eICU: keyword match, not Angus; concept-dict `infection_icd`) |
| Ventilation (`mech_vent`, `vent_ind` = `win_tbl`) | — | — | **cannot be built**: the stay-level path rejects timed concepts (`tools_data.py:422-425`) and the window path rejects `dur_var` (`:430-431`); read from code, not executed ⚠ | — | — | — | — | — |
| Vasopressors (`norepi_rate`, `vaso_ind`, `norepi_equiv`) | norepi 0–5 µg/kg/min | equivalence factors not disclosed ⚠ | as above | max/mean of the rate | unweighted mean rate, no cumulative dose ⚠ | — | capture registry chooses positive-only or unknown (`tools_data.py:358-360`) | — |
| Urine output (`urine`, `urine24`) | 0–5000 mL per charting | — | as above | the dict says `aggregate: sum`, but the builder cannot sum, so a window total is impossible ⚠; `urine24` requires complete 24 h coverage | weight as in KDIGO | terminal clip ⚠ | — | — |
| LOS / mortality | — | `death` = profile mortality meaning (`tools_data.py:267-271`) | landmark restarts follow-up (`:536-550`) | — | — | `mort_{28,90,365}d`: death time or administrative censoring at the horizon; rows without horizon support excluded (`src/easyicu/outcome_availability.py:85-89`). **`los_*` do not separate deaths** (survivors-only vs death as competing is undeclared) ⚠ | — | — |

Planned **`absence: assessable_negative`**: 0 only when the phenotype's inputs were assessable in the window and the criteria were not met; NA otherwise. It applies to sep3, KDIGO and positive-only treatments (via the capture registry), and the record reports how many stays were assessable (rounded). The input sets need a ruling (Q2, Q3).

## 4. Just-in-time skill pointers

Today all five skills are appended whole to the system prompt (`pi_runner.mjs:105`, `noSkills: true`, builtins off). The model cannot open a skill file on demand, and the skills/no-skills difference was small (n=1). The design adds a pointer at the point of use:
- **Metadata.** Each skill's front-matter gains `triggers: {tools: [glob], families: [concept-dict category or derived family], methods: [method family]}` and `sections: {anchor: heading}`. Families are derived without benchmark text: `is_aki()` (`builder_aki.py:118`) → `kdigo`; `CONCEPT_GROUPS_INTERNAL` sepsis groups → `sepsis`; otherwise the concept-dict `category` (chemistry, blood gas, vitals, output, medications, respiratory, outcome). Method family comes from the tool name: survival, causal, prediction, missing, multiplicity, descriptive.
- **Dispatch.** `registry._dispatch` adds `skills: [{skill, section}]` (at most 2, ranked tool > family > method) **after** the guard, as it already does for the spec digest (`registry.py:119-125`). The values are static metadata, so the guard has nothing to check. Build results point by the families of the requested keys, method results by method family, export and write results by `easyicu-disclosure`/`deliverables`.
- **Skills.** `easyicu-definitions` gains one section per family in §3 that states the defaults and the slots to declare; budget ≤120 md lines net, against the 600-line PM2 budget with 152 used. The stale name `aki_ascertainment` is fixed to `missing_components` (`skills/easyicu-definitions.md:3`, `skills/easyicu-disclosure.md:13-14`).

## 5. Reachability finding (feeds G9)

C189/W2b added 27 adapters (`validators_w2b.py:679-705`, tested). Sixteen of them need typed legacy inputs that no `pe_*` tool produces: `ResearchContextAuthority` (`_Context`, `validators_w2b.py:88`), `AnalysisPlan` + question record (`:163`), `TargetTrialSpec`+`PopulationSpec` (`:100`), RobustnessSpec variants (`:105`), `FactAuthority`/dictionary snapshot (`:168`), the extraction manifest (`:185`), the deviation report (`:181`), the boundary audit (`:154`) and `NumericClaim` lists. The appendix marks these rows **IMPL†**. In practice they run only if the agent hand-writes those artifacts. G9 builds the inputs from records 1–4 (`from_records: true`).

## 6. Gap units (minimal set)

Backend units go to Codex and skills/docs to agy Neon. LOC counts non-test source lines.

| Unit | Scope | Files | LOC | Model | Depends | Wave |
|---|---|---|---:|---|---|---|
| **G1 Protocol record** | Extend `Spec` (§1 row 1): `kind`, `question`, `estimand`, `index_time`, `endpoints`, `sensitivity_variants`, `amends`; optional exposure for descriptive work; add a helper `latest_protocol(ctx)` | `discovery_safeguards.py`; tests | ≤120 | Codex | — | 1 ∥ |
| **G3 Rule-element slots** | `rule_elements` built from producer attrs and a per-family default table (§3); `ConceptColumn.declare`; `render_definitions` prints one slot row per concept | `builder_definitions.py`, `tools_data.py` (`ConceptColumn`) | ≤140 | Codex | — | 1 ∥ |
| **G6a Skill pointer** | front-matter parser, family resolver, `skills` field after the guard | `registry.py` | ≤70 | Codex | metadata schema fixed in G6b's first commit | 1 ∥ |
| **G6b Skill metadata** | `triggers`/`sections` front-matter; per-family definition sections; name fix | `skills/*.md` | ≤120 md | agy Neon | — | 1 ∥ |
| **G2 Endpoint coverage** | `Estimate` fields; derived suppression status; `_analysis_status` coverage; export `endpoints{…}`; `endpoint_id`/`variant_id` injection; nudge clause; `_effect_measure` reads the protocol by default | `contracts.py` (lead), `tools_results.py`, `registry.py`, `receipts.py`, `validators_w2.py`, `tools/pi_engine/pi_runner.mjs`, `system_prompt.md` | ≤150 | Codex | G1 | 2 |
| **G4 Builder options** | `window.clip{start: none\|icu_admission, end: none\|icu_discharge\|hospital_discharge\|death}`, reusing the `los_icu`/ICU-death loads already used for landmarks (`tools_data.py:514-533`); aggregations `first,last,sum,count,any`; `win_tbl` overlap (`any`, `hours`); dialysis default for the renal family (Q4) | `tools_data.py` | ≤160 | Codex | G3 | 2 |
| **G9 Record→validator inputs** | Project records 1–4 into `_RecordedContext`, variants, summary, manifest and trial/population, so the IMPL† adapters run with `from_records: true`; composite-constituent closure for `pe_validators_adjustment` | `validators_w2b.py` (params), small helper in `receipts.py` | ≤150 | Codex | G1, G3 | 2 |
| **G4b assessable_negative** | `absence` option; per-family input sets; assessable counts in the record; also covers `source_status.py:56` | `tools_data.py`, `builder_aki.py` | ≤140 | Codex | G4, Q2/Q3 | 3 |
| **G5 Cohort record** | `index_stay=first_per_hospitalization`; `criteria[]` with `missing_policy` and one flow step each; builder flow written into `ResultsDocument.cohort_flow` when the agent leaves it empty | `tools_data.py`, `tools_results.py` | ≤130 | Codex | G4 (same file) | 3 |
| **G7 Methods renderer** | Methods §Design/§Cohort/§Definitions/§Statistical analysis rendered from records 1–4 (incl. method args: encoding, seed, matching) and provenance (`launch_pi.py` `engine_identity`); run the RECORD+STROBE checklist and literature completeness inside `write_manuscript` (advisory findings in its result); Table 1 SMD/missingness from `pe_methods_describe` | `tools_results.py`, `builder_definitions.py` | ≤120 | Codex | G1, G3 | 3 |

The spine totals ≤1,180 LOC plus ≤120 md lines. Wave 1 runs four units in parallel. In wave 2, G2, G4 and G9 can run in parallel. In wave 3, G4b, G5 and G7 can run in parallel, but G4b and G5 both touch `tools_data.py`: one Codex session, or G5 rebases on G4b. Rows outside the spine stay in their existing backlogs: **BK-W6b** (deferred by C188: CCW, MSM, hospital-mortality follow-up, patient grouping, granularity, construct answerability, PS caliper/ESS); **BK-val** (PARTIAL legacy validators); **BK-guard** (timestamps, secrets, complementary cells, figure egress, budget, data clearance); **BK-agents**.

## 7. Open questions (product-owner rulings)

1. **Terminal clip default.** Today: none. Option: windows for non-outcome concepts end at `min(ICU discharge, death)`. This changes existing numbers.
2. **KDIGO stage 0.** Keep `available_criteria` (one negative criterion gives 0), or require both creatinine and urine to be assessable, with RRT treated as positive-only? Should `all_required` stop requiring RRT to be "observed"?
3. **`assessable_negative` input sets.** For sep3: which SOFA components and which SI capture count as assessed? Until ruled, the default stays `as_recorded`.
4. **Dialysis screen scope.** AKI keys only (C195), or any renal-family concept (crea, urine, rrt)?
5. **Creatinine baseline.** Keep MIT-LCP 48 h/168 h lowest-prior, or add declared executable options (first ICU value, pre-admission lookback, imputed eGFR 75)?
6. **No protocol frozen.** Fall back to the ≥1-supported rule (as proposed), or report `protocol: missing` and nudge?
7. **All endpoints `not_estimable`.** Report `completed` (an honest null) or `not_completed`?
8. **Pointer content.** Name and section only, or a ≤600-character excerpt on first use per run?
9. **`contracts.py` is lead-owned and frozen.** G2 needs the lead's approval to add the four `Estimate` fields.
10. **Ventilation.** Fix the `win_tbl` path in the builder (G4), or point the agent to the sandbox?

## Appendix A. 154 kept carry-over rows mapped to the spine

Stage codes: P protocol · C cohort · D definitions · A analysis · R replication · W reporting · X cross-cutting (guard/runtime/roles). The W4c column is the status in `CARRYOVER_COVERAGE.md` (audited at `410d1894d`). The Now column re-checks that status against later merges, per code. Markers: **IMPL†** means the adapter and its test exist but its typed input is not produced by any `pe_*` tool (§5). **IMPL‡** means subagent mode only (`EngineConfig.subagents`, default False), so the default single-agent run never sees it. Skill holders: DA=easyicu-data, DF=easyicu-definitions, DL=easyicu-deliverables, DS=easyicu-disclosure, SD=easyicu-study-design (`file:line` of the `carry:` marker). `w2b:N` = `validators_w2b.py:N`; `w6_ext` = `tools_methods_w6_extended.py`. Source paths are under `src/easyicu/research_agent/` unless marked webserver/node.

| Stage | IMPL | IMPL† | IMPL‡ | PARTIAL | MISSING | Total |
|---|---:|---:|---:|---:|---:|---:|
| P | 12 | 4 | 2 | 6 | 2 | 26 |
| C | 6 | 0 | 1 | 3 | 2 | 12 |
| D | 9 | 3 | 0 | 2 | 2 | 16 |
| A | 34 | 2 | 0 | 12 | 2 | 50 |
| R | 0 | 2 | 0 | 0 | 0 | 2 |
| W | 17 | 5 | 1 | 11 | 0 | 34 |
| X | 6 | 0 | 0 | 7 | 1 | 14 |
| **All** | **84** | **16** | **4** | **41** | **9** | **154** |

W4c baseline for the same rows: IMPL 58, PARTIAL 40, MISSING 56. The changes come from C189/W2b (27 validator rows), C188/W6 (15 tool rows), W5 (4 agent rows), C196 (landmark Cox) and 886cc828d (engine identity in the run receipt).

Rows per gap unit: BK-W6b 10, BK-agents 5, BK-guard 8, BK-val 12, G1 8, G2 6, G3 3, G4 2, G4b 2, G5 7, G7 6, G9 14, — 71.


### Skills (37)

| # | Source | Rule (short) | Stage | Held by | W4c | Now | Gap |
|---:|---|---|---|---|---|---|---|
| 1 | `icu_rules.py:788` | ICU dx codes = stay-level membership | D | skill DF:20; slot code_list | IMPL | IMPL | G3 |
| 2 | `icu_rules.py:806` | one stay/patient or cluster | C | skill SD:24; Population.icu_stays (tools_data.py:78) | IMPL | IMPL | G5 |
| 3 | `icu_rules.py:828` | windows aligned to explicit T0 | P | skill DA:17; Window ICU-relative (tools_data.py:100-112) | IMPL | IMPL | G1 |
| 4 | `icu_rules.py:861` | aggregation by variable kind | D | skill DA:18; ConceptColumn.aggregation (tools_data.py:113) | IMPL | IMPL | G4 |
| 5 | `icu_rules.py:881` | exposure window precedes outcome | P | skill SD:18; pe_validators_timing | IMPL | IMPL | — |
| 6 | `icu_rules.py:934` | harmonise units before pooling | D | skill DA:19; record.units/unit_validation | IMPL | IMPL | G3 |
| 7 | `icu_rules.py:956` | split by patient | A | skill SD:25 | IMPL | IMPL | — |
| 8 | `icu_rules.py:1017` | separation/collinearity disclosure | A | skill SD:31 | IMPL | IMPL | — |
| 9 | `icu_rules.py:1062` | incident vs prevalent exposure | C | skill SD:19 | IMPL | IMPL | G5 |
| 10 | `icu_rules.py:1083` | missingness informative, no silent impute | D | skill SD:28; slot missingness | IMPL | IMPL | G3 |
| 11 | `icu_rules.py:1104` | measurement frequency = acuity | D | skill DA:20 | IMPL | IMPL | G4 |
| 12 | `icu_rules.py:1963` | post-exposure treatment ≠ confounder | P | skill SD:21 | IMPL | IMPL | — |
| 13 | `method_skills.py:1113` | OR vs RR when outcome common | A | skill SD:32 | IMPL | IMPL | — |
| 14 | `study_design_playbook.py:246` | estimand drives design + guideline | P | skill SD:11; protocol.estimand | IMPL | IMPL | G1 |
| 15 | `figure_strategy.py:56` | main-figure family roles | W | skill DL:19 | IMPL | IMPL | — |
| 16 | `confounder_menu.py:54` | baseline-only confounders | P | skill SD:22; protocol.covariates | IMPL | IMPL | — |
| 17 | `target_trial_spec.py:174` | all target-trial elements explicit | P | skill SD:14; Spec.target_trial (discovery_safeguards.py:64) | IMPL | IMPL | G1 |
| 18 | `target_trial.py:466` | disclose untestable assumptions | W | skill DS:19 | IMPL | IMPL | — |
| 19 | `treatment_capture.py:122` | treatment capture before unexposed arm | D | skill DA:22; absence via capture registry (tools_data.py:358) | IMPL | IMPL | — |
| 20 | `sensitivity_authority.py:50` | sensitivity on typed axes | P | skill SD:34; protocol.sensitivity_variants | IMPL | IMPL | G1 |
| 21 | `robustness_contract.py:48` | complete-case variable list | A | skill SD:35 | IMPL | IMPL | — |
| 22 | `primary_result_contract.py:55` | PS vs delayed initiation routing | A | skill SD:20 | IMPL | IMPL | — |
| 23 | `dependence_authority.py:462` | repeat stays → disclose dependence | C | skill DS:20 | IMPL | IMPL | — |
| 24 | `exposure_group_spec.py:124` | exclusive ordered exposure groups | D | skill DF:21; pe_validators_exposure_groups | IMPL | IMPL | — |
| 25 | `population_spec.py:316` | missing policy per cohort criterion | C | skill DF:22 | IMPL | IMPL | G5 |
| 26 | `temporal_semantics.py:21` | admission vs event-anchored T0 | P | skill SD:17; protocol.index_time | IMPL | IMPL | G1 |
| 27 | `observation_semantics.py:76` | positive-only vs true missing | D | skill DA:21; absence_semantics (tools_data.py:349-366) | IMPL | IMPL | G4b |
| 28 | `missing_data.py:135` | MI/IPW over single imputation | A | skill SD:29; pe_methods_missing_data | IMPL | IMPL | — |
| 29 | `rcs_dose_response.py:84` | RCS knots + nonlinearity test | A | skill SD:33 | IMPL | IMPL | — |
| 30 | `ph_schoenfeld.py:101` | Schoenfeld PH test | A | skill SD:30; pe_methods_cox PH test | IMPL | IMPL | — |
| 31 | `sensitivity.py:204` | E-value needs baseline prevalence | A | skill SD:36 | IMPL | IMPL | — |
| 32 | `manuscript_quality.py:52` | IMRaD, no tool jargon | W | skill DL:21 | IMPL | IMPL | — |
| 33 | `p_values.py:8` | exact p-value floor | W | skill DL:15 | IMPL | IMPL | — |
| 34 | `publication.py:45` | figure typography | W | skill DL:20 | IMPL | IMPL | — |
| 35 | `literature_design_authority.py:37` | 7 literature-grounded dimensions | P | skill SD:12 | IMPL | IMPL | — |
| 36 | `idea_mining_feasibility_tier.py:187` | feasibility tiers | P | skill DA:14; pe_ideas_demand tier (ideas_signals.py:354) | IMPL | IMPL | — |
| 37 | `idea_mining_priorart.py:173` | conservative novelty grading | P | skill SD:13; pe_ideas_novelty | IMPL | IMPL | — |

### Validators (58)

| # | Source | Rule (short) | Stage | Held by | W4c | Now | Gap |
|---:|---|---|---|---|---|---|---|
| 38 | `viability.py:41` | n≥100, ≥10 events, predictors | A | pe_validators_viability | IMPL | IMPL | — |
| 39 | `primary_cohort_integrity.py:216` | flow reconciles to cohort | C | pe_validators_flow | PARTIAL | PARTIAL | G5 |
| 40 | `cohort_eligibility.py:88` | immortal time from post-T0 criteria | C | pe_validators_timing | IMPL | IMPL | — |
| 41 | `cohort_eligibility.py:490` | no outcome-conditioned eligibility | C | pe_validators_timing | IMPL | IMPL | — |
| 42 | `prediction_timing.py:81` | predictors at/before prediction T0 | A | pe_validators_timing | IMPL | IMPL | — |
| 43 | `target_trial_compile.py:540` | target-trial bindings validated | P | pe_validators_target_trial (w2b:688) | MISSING | IMPL† | G9 |
| 44 | `schema.py:2076` | no whole-stay read for bounded window | D | builder refuses timed concept w/o window (tools_data.py:422-442) | PARTIAL | PARTIAL | G5 |
| 45 | `cross_step.py:54` | denominator consistency | A | pe_validators_flow (estimate.n == final flow) | PARTIAL | PARTIAL | G2 |
| 46 | `data_answerability.py:58` | ≥2 levels exposure/outcome | A | pe_validators_viability | IMPL | IMPL | — |
| 47 | `temporal_semantics.py:637` | anchors agree with T0 | P | pe_validators_timing | IMPL | IMPL | — |
| 48 | `concept_dict_audit.py:52` | dictionary fingerprint drift | R | pe_validators_dictionary_drift (w2b:705) | MISSING | IMPL† | G9 |
| 49 | `concept_availability.py:235` | no silent mortality-setting substitution | A | endpoint substitution check | PARTIAL | PARTIAL | G2 |
| 50 | `icu_rules.py:1608` | overadjustment by composite parts | A | pe_validators_adjustment | PARTIAL | PARTIAL | G9 |
| 51 | `icu_rules.py:1891` | outcome leakage in predictors | A | pe_validators_adjustment | IMPL | IMPL | — |
| 52 | `method_compatibility.py:93` | estimator vs variable kind | A | pe_validators_method_compatibility (w2b:683) | MISSING | IMPL† | G9 |
| 53 | `audits/validators.py:91` | forbidden aggregation by kind | D | pe_validators_aggregations (w2b:681) | MISSING | IMPL† | G9 |
| 54 | `nominal_groups.py:550` | nominal as numeric term | A | pe_validators_nominal_groups (w2b:682) | MISSING | IMPL† | G9 |
| 55 | `patterns.py:488` | split/ID/outcome leakage in code | A | — | PARTIAL | PARTIAL | BK-val |
| 56 | `interval_method.py:169` | Wald CI mislabelled | A | pe_validators_interval_method (w2b:684) | MISSING | IMPL | — |
| 57 | `coercion_guard.py:92` | lossy numeric coercion | A | pe_validators_coercion (w2b:679) | MISSING | IMPL | — |
| 58 | `preflight.py:6137` | silent single imputation | A | pe_validators_single_imputation (w2b:680) | MISSING | IMPL | — |
| 59 | `statistical.py:35` | degenerate clusters, rate coherence | A | pe_validators_plausibility | PARTIAL | PARTIAL | BK-val |
| 60 | `result_integrity.py:99` | implausible primary results | A | pe_validators_plausibility | IMPL | IMPL | — |
| 61 | `cross_step.py:419` | fraction/percent scale coherence | W | pe_validators_plausibility | PARTIAL | PARTIAL | BK-val |
| 62 | `methodological_rigor.py:82` | family-level rigor checks | A | pe_validators_validity | PARTIAL | PARTIAL | G9 |
| 63 | `validity_signals.py:61` | patient split; SMD≤0.1 | A | pe_validators_validity | PARTIAL | PARTIAL | BK-val |
| 64 | `prediction_validation.py:31` | prediction validation checks | A | pe_validators_validity | PARTIAL | PARTIAL | BK-val |
| 65 | `table_one.py:80` | Table 1 groups/SMD/tests | W | pe_validators_table_one | PARTIAL | PARTIAL | G7 |
| 66 | `exposure_group_rules.py:169` | exhaustive exposure partition | D | pe_validators_exposure_groups | IMPL | IMPL | — |
| 67 | `robustness_independence.py:51` | variant ≠ primary | P | pe_validators_robustness_independence (w2b:689) | MISSING | IMPL† | G9 |
| 68 | `trajectory/contract.py:421` | trajectory leakage/stability | A | pe_validators_trajectory (w2b:687), script-only | MISSING | PARTIAL | BK-val |
| 69 | `step_semantics.py:246` | event/time receipt contradictions | D | pe_validators_event_semantics (w2b:685) | MISSING | IMPL† | G9 |
| 70 | `audits/clinical.py:54` | causal disclosures, competing risks | A | pe_validators_* (partial) | PARTIAL | PARTIAL | BK-val |
| 71 | `reported_numbers.py:142` | prose numbers bound to results | W | pe_numeric_audit_manuscript | PARTIAL | PARTIAL | BK-val |
| 72 | `numeric_claim_identity.py:567` | quantity-kind identity | W | pe_numeric_audit_manuscript | PARTIAL | PARTIAL | BK-val |
| 73 | `manuscript_claims.py:119` | AUROC/Brier/CI claims bound | W | pe_numeric_audit_manuscript | PARTIAL | PARTIAL | BK-val |
| 74 | `manuscript_claims.py:714` | calibration direction prose | W | pe_validators_calibration_direction (w2b:691) | MISSING | IMPL† | G9 |
| 75 | `robustness_consistency.py:40` | sensitivity count claims | W | pe_validators_sensitivity_counts (w2b:692) | MISSING | IMPL† | G9 |
| 76 | `robustness_consistency.py:273` | variant consistency tiers | A | pe_validators_robustness | PARTIAL | PARTIAL | G9 |
| 77 | `causal_audit.py:72` | causal overclaim scan | W | pe_validators_causal_language | IMPL | IMPL | — |
| 78 | `manuscript_labels.py:773` | raw codes / labels leak | W | pe_validators_reader_labels (w2b:693) | MISSING | IMPL | — |
| 79 | `manuscript_labels.py:2037` | Methods defs = recorded thresholds | W | pe_validators_method_definitions (w2b:690); render_definitions (tools_results.py:380) | MISSING | IMPL† | G7 |
| 80 | `manuscript_tables.py:54` | Table 1 n = analysis n | W | pe_validators_table_one | IMPL | IMPL | — |
| 81 | `manuscript_quality.py:92` | completeness, word floors | W | pe_validators_manuscript_completeness (w2b:694) | MISSING | IMPL | — |
| 82 | `manuscript_finding_classes.py:427` | integrity vs editorial classes | W | validator severities | PARTIAL | PARTIAL | BK-val |
| 83 | `manuscript_literature.py:201` | bibliographic completeness | W | pe_validators_literature_completeness (w2b:695) | MISSING | IMPL† | G7 |
| 84 | `reporting_checklist.py:1710` | STROBE/RECORD/TRIPOD checklists | W | pe_validators_reporting_checklist (w2b:696) | MISSING | IMPL | G7 |
| 85 | `figure_claim_boundaries.py:65` | figure claim boundaries | W | pe_validators_figure_boundaries (w2b:699) | MISSING | IMPL† | BK-val |
| 86 | `audits/figures.py:49` | plotted values reconcile | W | pe_validators_figure_reconciliation (w2b:698) | MISSING | IMPL | — |
| 87 | `visual_qa.py:225` | SVG overlap/clipping | W | pe_validators_visual_qa (w2b:700) | MISSING | IMPL | — |
| 88 | `audits/publication.py:137` | replication self-identification | R | pe_validators_replication_claims (w2b:704) + pe_validators_replication | MISSING | IMPL† | G9 |
| 89 | `publication_disclosure.py:38` | licence disclosure profiles | X | pe_validators_small_cells | PARTIAL | PARTIAL | BK-guard |
| 90 | `figure_privacy.py:60` | figure source privacy | W | pe_validators_figure_privacy (w2b:697) | MISSING | IMPL | — |
| 91 | `requirement_typing/contract.py:173` | typed requirement parts | P | pe_validators_typed_requirement (w2b:702) | MISSING | IMPL† | G2 |
| 92 | `question_requirements.py:1194` | clause coverage of question | P | pe_validators_question_requirements (w2b:701) | MISSING | IMPL† | G2 |
| 93 | `question_requirements.py:366` | requested measure not substituted | A | pe_validators_effect_measure (caller-supplied list) | IMPL | IMPL | G2 |
| 94 | `product_files.py:204` | requested vs excluded deliverables | W | pe_validators_requested_deliverables (w2b:703) | MISSING | IMPL | — |
| 95 | `builder.py:1383` | physiological-zero counts | D | pe_validators_physiologic_zeros (w2b:686) | MISSING | IMPL† | G9 |

### Agents/workflow (13)

| # | Source | Rule (short) | Stage | Held by | W4c | Now | Gap |
|---:|---|---|---|---|---|---|---|
| 96 | `roles.py:49` | focused roles | X | agents/*.md | IMPL | IMPL | — |
| 97 | `reviewer.py:523` | 3-perspective advisory review | P | agents/reviewer.md | PARTIAL | PARTIAL | BK-agents |
| 98 | `agents/reporting.py:141` | section-by-section writing | W | agents/writer.md | PARTIAL | PARTIAL | BK-agents |
| 99 | `critic_evidence.py:25` | auditor binds findings | W | agents/auditor.md | IMPL | IMPL | — |
| 100 | `idea_mining.py:264` | idea-miner workflow | P | agents/idea_miner.md; pe_ideas_generate | PARTIAL | PARTIAL | BK-agents |
| 101 | `idea_mining.py:3167` | verbatim source quote per idea | P | agents/idea_miner.md:12 (W5) | MISSING | IMPL‡ | — |
| 102 | `target_trial_configuration.py:158` | design confirmation summary | P | research_workflow.md CP2; protocol record | PARTIAL | PARTIAL | G1 |
| 103 | `cohort_eligibility.py(webserver):136` | eligibility scope options | C | research_workflow.md:29 (W5) | MISSING | IMPL‡ | — |
| 104 | `deliverables_default.py:32` | deliverables at export confirm | W | research_workflow.md CP3 | PARTIAL | PARTIAL | BK-agents |
| 105 | `registered_source_offer.py:26` | confirm data source | P | research_workflow.md CP1 | PARTIAL | PARTIAL | BK-agents |
| 106 | `question_requirement_notes.py:320` | consolidate open choices | P | research_workflow.md CP2; protocol record | PARTIAL | PARTIAL | G1 |
| 107 | `plan_decisions.py:5729` | one ask: primary vs secondary | P | research_workflow.md:30 (W5); protocol.endpoints.priority | MISSING | IMPL‡ | G1 |
| 108 | `manuscript_answer_coverage.py:116` | every aim in Abstract+Results | W | agents/writer.md:13 (W5) | MISSING | IMPL‡ | G2 |

### Tools (36)

| # | Source | Rule (short) | Stage | Held by | W4c | Now | Gap |
|---:|---|---|---|---|---|---|---|
| 109 | `concept_availability.py:347` | cross-DB availability, outcome-blind | P | pe_concepts_get; replication _coverage (tools_replication.py:88) | PARTIAL | PARTIAL | BK-W6b |
| 110 | `concept_catalog.py:614` | dict metadata, synonyms | D | pe_concepts_search/get | PARTIAL | PARTIAL | BK-W6b |
| 111 | `first_icu_stay.py:32` | first stay (per hospitalization) | C | Population.icu_stays (tools_data.py:78,313-324) | PARTIAL | PARTIAL | G5 |
| 112 | `hospital_mortality_followup.py:102` | hospital mortality follow-up | D | — | MISSING | MISSING | BK-W6b |
| 113 | `patient_grouping.py:237` | surrogate patient keys | C | — | MISSING | MISSING | BK-W6b |
| 114 | `time_varying_exposure.py:233` | start/stop panel | A | pe_methods_time_varying_panel (w6_ext:290) | MISSING | IMPL | — |
| 115 | `cohort_granularity.py:94` | patient vs stay unit | C | — | MISSING | MISSING | BK-W6b |
| 116 | `source_status.py:56` | event vs source status vs timing | D | — | MISSING | MISSING | G4b |
| 117 | `schema.py:1836` | inclusion/exclusion predicates + flow | C | Population (age/LOS/first only) | PARTIAL | PARTIAL | G5 |
| 118 | `source_recommendation.py:88` | recommend registered exports | P | — (webserver owner) | MISSING | MISSING | BK-W6b |
| 119 | `idea_mining_construct_answerability.py:559` | construct answerability | P | — | MISSING | MISSING | BK-W6b |
| 120 | `table_one.py(methods):430` | Table 1 tests/SMD/missingness | W | pe_methods_describe | PARTIAL | PARTIAL | G7 |
| 121 | `patient_cluster_survival.py:122` | landmark Cox, clustered | A | pe_methods_cox (landmark, cluster; C196) + time_varying_cox | PARTIAL | IMPL | — |
| 122 | `time_varying_exposure_cox.py:163` | TV-exposure Cox | A | pe_methods_time_varying_cox | MISSING | IMPL | — |
| 123 | `competing_risks.py:219` | CIF, Gray, Fine-Gray | A | pe_methods_competing_risks | MISSING | IMPL | — |
| 124 | `rmst.py:158` | RMST + difference | A | pe_methods_rmst | MISSING | IMPL | — |
| 125 | `clone_censor_weight.py:930` | clone-censor-weight TTE | A | — | MISSING | MISSING | BK-W6b |
| 126 | `target_trial.py:191` | TT eligibility/time-zero audit | A | pe_methods_target_trial | MISSING | IMPL | — |
| 127 | `propensity_weighting.py:558` | PS/IPTW with ESS, caliper | A | pe_methods_iptw/psm | PARTIAL | PARTIAL | BK-W6b |
| 128 | `doubly_robust.py:242` | AIPTW + positivity | A | pe_methods_doubly_robust | MISSING | IMPL | — |
| 129 | `gformula.py:355` | parametric g-formula | A | pe_methods_gformula | MISSING | IMPL | — |
| 130 | `msm.py:373` | longitudinal MSM | A | — | MISSING | MISSING | BK-W6b |
| 131 | `missing_data.py:489` | MI + Rubin + tipping point | A | pe_methods_missing_data | MISSING | IMPL | — |
| 132 | `ipw_missing.py:283` | IPW complete-case sensitivity | A | pe_methods_ipw_missing | MISSING | IMPL | — |
| 133 | `prediction_validation.py:337` | prediction evaluation | A | pe_methods_prediction_validation/external_validation | MISSING | IMPL | — |
| 134 | `delong_auc.py:192` | DeLong CI/test | A | pe_methods_delong_auc | MISSING | IMPL | — |
| 135 | `decision_curve.py:82` | net benefit | A | pe_methods_decision_curve | MISSING | IMPL | — |
| 136 | `ordered_trends.py:223` | Wilson, CA, JT trends | A | pe_methods_ordered_trends | MISSING | IMPL | — |
| 137 | `multiple_testing.py:960` | BH/Bonferroni families | A | pe_methods_multiple_testing; pe_ledger_summary BH (C193) | MISSING | IMPL | — |
| 138 | `fairness.py:300` | subgroups + interaction | A | pe_methods_fairness | MISSING | IMPL | — |
| 139 | `literature.py:771` | PubMed querying | W | pe_literature_search (offline packet) | PARTIAL | PARTIAL | — |
| 140 | `bibtex.py:173` | BibTeX export | W | pe_results_write_manuscript | IMPL | IMPL | — |
| 141 | `pdf_render.py:195` | PDF render | W | pe_results_write_manuscript | IMPL | IMPL | — |
| 142 | `provenance.py:460` | reproducibility metadata → Methods | W | run_receipt engine_identity (launch_pi.py, 886cc828d) | MISSING | PARTIAL | G7 |
| 143 | `runner.py:414` | sandbox process group, limits | X | sandbox.py | IMPL | IMPL | — |
| 144 | `raw_snapshot_sandbox.py:45` | read-only raw mounts | X | sandbox.py | IMPL | IMPL | — |

### Extension hooks (10)

| # | Source | Rule (short) | Stage | Held by | W4c | Now | Gap |
|---:|---|---|---|---|---|---|---|
| 145 | `outbound.py:44` | aggregate projection + complementary cells | X | guard.py | PARTIAL | PARTIAL | BK-guard |
| 146 | `mcp_policy.py:97` | block IDs/timestamps | X | guard.py | PARTIAL | PARTIAL | BK-guard |
| 147 | `secret_redaction.py:116` | redact secrets | X | guard.py | PARTIAL | PARTIAL | BK-guard |
| 148 | `figure_egress.py:370` | figure egress audit | X | — | MISSING | MISSING | BK-guard |
| 149 | `tools.py:5661` | data clearance incl. subagents | X | guard_hook (subagent) | PARTIAL | PARTIAL | BK-guard |
| 150 | `shell-budget.mjs:226` | token/cost budget | X | pi_runner wall clock + MAX_NUDGES only | PARTIAL | PARTIAL | BK-guard |
| 151 | `session-lifecycle.mjs:70` | hot-session lifecycle | X | main.mjs | IMPL | IMPL | — |
| 152 | `workspace_csv_download.py:20` | download allow-list + caps | X | engine-runs files endpoint | PARTIAL | PARTIAL | BK-guard |
| 153 | `event-projection.mjs:71` | sanitize UI projection | X | main.mjs | IMPL | IMPL | — |
| 154 | `main.mjs:1942` | shutdown/cancel tree | X | cancel.py | IMPL | IMPL | — |

## Appendix B. Rulings S2516

# WF1 rulings S2516 (supervisor, 11-25 ~12:30Z): WORKFLOW_SPINE draft v1 approved with these rulings

The draft is `WORKFLOW_SPINE.md.draft` (289 lines, base 6d9a00f5d), copied locally as `wf1/WORKFLOW_SPINE_draft_v1.md`. The §1–§6 design is approved as written. Rulings on the open questions in §7:

1. **Terminal clip.** Default ON. For non-outcome windowed concepts, the window ends at min(ICU discharge, death) when the unit is an ICU stay. Use hospital discharge when the unit is a hospitalization.
   - The start of the window is unchanged; concept-declared pre-ICU lookback stays.
   - The disclosure in the definitions record must state that clipping is on. This changes numbers, which is intended.
   - `window.clip.end: none` remains available as a declared override.
2. **KDIGO stage 0.** Keep `available_criteria`, but stage 0 requires creatinine to have been **assessed negative**.
   - A negative from urine alone, with creatinine unassessed, gives NA. Reason: the urine stage relies on a unique-weight restriction and is unreliable as the only negative.
   - In `all_required`, creatinine and urine must both be assessed. RRT is treated as positive-only and is never required to be observed.
3. **sep3 `assessable_negative`.** A stay is assessable when both hold:
   - (a) the database captures antibiotics and cultures for that unit type, checked once per DB;
   - (b) at least one SOFA component was observed in the window.

   Disclose the assessable count. sep3 must also carry a producer declaration: the SI rule, the SOFA Δ≥2 baseline, and the first-SI-only rule.
4. **Dialysis screen scope.** The screen applies when a renal-family concept is used as an **outcome**: AKI keys, creatinine, urine or RRT. It does not apply when they are covariates.
5. **Creatinine baseline.** Keep MIT-LCP lowest-prior (48 h / 168 h) as the default. Add two executable options: `first_icu_value` and `lowest_prior_days: N`. Each is disclosed.
6. **No protocol frozen.** The first export without a protocol triggers one nudge to freeze it. If there is still none, the ≥1-supported rule applies with `protocol: missing` in the status and the Methods.
7. **All endpoints `not_estimable`.** This is a distinct status, `completed_not_estimable`: an honest null, never shown as plain `completed`.
8. **Pointer content.** The skill name and section, plus an excerpt of at most 600 characters on first use per run.
9. **`contracts.py`.** The four `Estimate` fields for G2 are approved by the supervisor. S732 is informed.
10. **Ventilation.** Fix the `win_tbl` path in the builder as part of G4. Ventilation is core to our research.

**Added to G4:** an LOS death-handling slot, `los_death: include|survivors_only|competing_declared`. The default is `include`, and it is disclosed.

**Dispatch** (lane B; S732 is the sole merger):
- Wave 1, now, in parallel: G1 and G3 on Codex, G6a on Codex once G6b's first commit fixes the schema, G6b on agy Neon.
- Wave 2: G2, G4 and G9 in parallel.
- Wave 3: G4b, G5, G7.
- B2 (`assessable_negative`) is folded into G4b. B1 and B3 continue.
- The LOC budgets in §6 are hard caps. Over budget means stop and report.

## Appendix C. Freezing protocols without an exposure

A protocol can omit exposure when its kind is descriptive or it has only prevalence,
incidence or descriptive endpoints. In `pe_methods_describe`, include the protocol outcome
in `variables` and declare the grouping and summary columns in the protocol table.
The selected method's schema determines whether adjustment covariates may be omitted.
Linear, logistic and Cox models require at least one predictor.
