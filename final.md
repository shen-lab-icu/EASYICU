# W1 Final Report — Carry-Over Skills Fill

## STATUS
**PASS** — All 37 `skill .md` carry-over rows from `src/easyicu/pi_engine/DESIGN_CARRYOVER.md` landed in the 5 existing skill files under `src/easyicu/pi_engine/skills/`, each tagged with its exact `<!-- carry: <source file:line> -->` comment. Total markdown lines across all skills is **136 / 600**. All new coverage, budget, case-neutrality, and `disabled_skills` ablation tests pass with full S2015 mutation proofs.

## Budget & Guardrail Summary
- **Total skill markdown lines:** `136` (budget: `<= 600`; `TOTAL_MAX_LINES = 600` added to `tests/pi_engine/test_pm2_skills.py`).
- **`MAX_LINES` in `tests/pi_engine/test_pm2_skills.py`:** kept unchanged at **`60`** (largest skill file is 36 lines).
- **`MAX_BYTES` in `tests/pi_engine/test_pm2_skills.py`:** raised from `4096` to **`8192`** (largest skill file `easyicu-study-design.md` is 7,984 bytes).
- **New skill files added:** None (all 37 rows fit cleanly within the 5 existing topic skills).
- **Untouched protected/sealed files:** `tools/pi_engine/pi_runner.mjs`, `src/easyicu/pi_engine/system_prompt.md`, `tools/pi_engine/codex_bridge.mjs`, `tools/pi_engine/gateway_pi.py`, `concept-dict.json`, `sofa2-dict.json`, `research_agent/schema.py`, `authority/evidence_store.py`, `authority/runtime_artifacts.py`, Figure 2 scorer/evaluator/rubric.

## Modified Files & Line Counts

| File | Lines | Bytes | Carry Rules |
|---|---:|---:|---:|
| `src/easyicu/pi_engine/skills/easyicu-data.md` | 30 | 5,005 | 7 |
| `src/easyicu/pi_engine/skills/easyicu-definitions.md` | 25 | 3,506 | 3 |
| `src/easyicu/pi_engine/skills/easyicu-study-design.md` | 36 | 7,984 | 21 |
| `src/easyicu/pi_engine/skills/easyicu-disclosure.md` | 19 | 3,300 | 2 |
| `src/easyicu/pi_engine/skills/easyicu-deliverables.md` | 26 | 3,632 | 4 |
| **Skills subtotal** | **136** | **23,427** | **37** |
| `tests/pi_engine/test_pm2_skills.py` | 373 | 14,762 | — |

## Row → Skill Mapping (All 37 `skill .md` Rows)

| # | Source `file:line` (`DESIGN_CARRYOVER.md`) | Flag | Target Skill File | Rule Summary |
|---:|---|---|---|---|
| 1 | `src/easyicu/research_agent/icu_rules.py:788` | — | `easyicu-definitions.md` | Diagnosis codes represent stay-level membership, not timestamped onset |
| 2 | `src/easyicu/research_agent/icu_rules.py:806` | — | `easyicu-study-design.md` | Deduplicate to one stay per patient or model patient-level clustering |
| 3 | `src/easyicu/research_agent/icu_rules.py:828` | — | `easyicu-data.md` | Align all time-windowed features to an explicit study time zero |
| 4 | `src/easyicu/research_agent/icu_rules.py:861` | — | `easyicu-data.md` | Choose within-window aggregation by variable kind (median/IQR, any, worst/max) |
| 5 | `src/easyicu/research_agent/icu_rules.py:881` | — | `easyicu-study-design.md` | Exposure and predictor windows strictly precede outcome ascertainment |
| 6 | `src/easyicu/research_agent/icu_rules.py:934` | — | `easyicu-data.md` | Harmonise clinical units and handle outliers across ICU databases |
| 7 | `src/easyicu/research_agent/icu_rules.py:956` | — | `easyicu-study-design.md` | Split train/validation/test sets by patient identifier to prevent leakage |
| 8 | `src/easyicu/research_agent/icu_rules.py:1017` | — | `easyicu-study-design.md` | Detect collinearity or complete/quasi-complete separation; disclose penalisation/fallback |
| 9 | `src/easyicu/research_agent/icu_rules.py:1062` | — | `easyicu-study-design.md` | Distinguish incident vs prevalent exposures; exclude prevalent users prior to T0 |
| 10 | `src/easyicu/research_agent/icu_rules.py:1083` | — | `easyicu-study-design.md` | Treat missingness as informative rather than MCAR; avoid silent single-value/zero fill |
| 11 | `src/easyicu/research_agent/icu_rules.py:1104` | — | `easyicu-data.md` | Recognise measurement frequency as acuity; audit companion indicator/count columns |
| 12 | `src/easyicu/research_agent/icu_rules.py:1963` | — | `easyicu-study-design.md` | Distinguish post-exposure treatments (mediators) from baseline confounders |
| 13 | `src/easyicu/research_agent/method_skills.py:1113` | — | `easyicu-study-design.md` | Warn ORs overstate RRs on common outcomes (>10%); pair with absolute risk/RD |
| 14 | `src/easyicu/research_agent/planning/study_design_playbook.py:246` | — | `easyicu-study-design.md` | Drive design, STROBE/RECORD/TRIPOD+AI/TARGET/phenotyping, and displays from estimand |
| 15 | `src/easyicu/research_agent/planning/figure_strategy.py:56` | — | `easyicu-deliverables.md` | Structure main figures with distinct chart types covering four family roles |
| 16 | `src/easyicu/research_agent/planning/confounder_menu.py:54` | — | `easyicu-study-design.md` | Select pre-T0 confounders (<=50% missing, severity/comorbidity), excluding IDs/constituents |
| 17 | `src/easyicu/research_agent/planning/target_trial_spec.py:174` | — | `easyicu-study-design.md` | Explicitly specify all target-trial protocol elements (T0 <=168 h, grace period, strategies) |
| 18 | `src/easyicu/research_agent/methods/target_trial.py:466` | — | `easyicu-disclosure.md` | Disclose untestable causal assumptions; cap automated emulation at `analysis_only` |
| 19 | `src/easyicu/research_agent/planning/treatment_capture.py:122` | — | `easyicu-data.md` | Verify treatment-capture coverage before authorizing binary unexposed controls |
| 20 | `src/easyicu/research_agent/planning/sensitivity_authority.py:50` | — | `easyicu-study-design.md` | Prespecify sensitivity analyses along typed axes (timing, missingness, cohort, outcome, form) |
| 21 | `src/easyicu/research_agent/planning/robustness_contract.py:48` | — | `easyicu-study-design.md` | List exact model variables for complete-case sensitivity rather than unscoped `dropna` |
| 22 | `src/easyicu/research_agent/planning/primary_result_contract.py:55` | `rewrite typed` | `easyicu-study-design.md` | Principle (no phrase list): distinguish baseline PSM/IPTW from delayed initiation; route delayed initiation to landmark/time-varying/target-trial |
| 23 | `src/easyicu/research_agent/planning/dependence_authority.py:462` | — | `easyicu-disclosure.md` | Restrict to counts-only or disclose dependence when repeat stays lack verified patient grouping |
| 24 | `src/easyicu/research_agent/planning/exposure_group_spec.py:124` | — | `easyicu-definitions.md` | Define exposure groups as mutually exclusive ordered intervals with unmeasured policy & reference |
| 25 | `src/easyicu/research_agent/planning/population_spec.py:316` | — | `easyicu-definitions.md` | Require explicit missing-value policy (`complete_case`, `treat_as_not_met`, `stop`) per eligibility rule |
| 26 | `src/easyicu/research_agent/research_context/temporal_semantics.py:21` | `rewrite typed` | `easyicu-study-design.md` | Principle (no phrase list): distinguish admission-anchored vs event-anchored T0 and trajectory windows |
| 27 | `src/easyicu/research_agent/research_context/observation_semantics.py:76` | — | `easyicu-data.md` | Distinguish positive-only indicators and conditional event-time columns from true missingness |
| 28 | `src/easyicu/research_agent/methods/missing_data.py:135` | — | `easyicu-study-design.md` | Prefer Rubin-pooled MI (excluding outcome for prediction fitting) or IPW/tipping-point checks |
| 29 | `src/easyicu/research_agent/methods/rcs_dose_response.py:84` | — | `easyicu-study-design.md` | Harrell quantile knots (3–7, default 4) for RCS + formal Wald nonlinearity test |
| 30 | `src/easyicu/research_agent/methods/ph_schoenfeld.py:101` | — | `easyicu-study-design.md` | Patient-clustered Schoenfeld PH tests for Cox models; RMST/time-split on violation |
| 31 | `src/easyicu/research_agent/methods/sensitivity.py:204` | — | `easyicu-study-design.md` | Require observed baseline prevalence for OR→RR E-value conversion + negative-control checks |
| 32 | `src/easyicu/research_agent/reporting/manuscript_quality.py:52` | — | `easyicu-deliverables.md` | Structure manuscripts with IMRaD sections and zero internal tool jargon |
| 33 | `src/easyicu/research_agent/reporting/p_values.py:8` | — | `easyicu-deliverables.md` | Exact p-values floored at `1e-300` (no `0.000` underflow) with consistent decimal precision |
| 34 | `src/easyicu/research_agent/figures/publication.py:45` | — | `easyicu-deliverables.md` | Publication typography (>=5.5 pt font, log-spaced ratio ticks, no overlap, SVG+PNG) |
| 35 | `src/easyicu/research_agent/planning/literature_design_authority.py:37` | — | `easyicu-study-design.md` | Ground design choices across seven structured dimensions with verified citations |
| 36 | `src/easyicu/research_agent/discovery/idea_mining_feasibility_tier.py:187` | — | `easyicu-data.md` | Classify candidate ideas into four feasibility tiers (`executable`..`T3_not_in_db`) |
| 37 | `src/easyicu/research_agent/discovery/idea_mining_priorart.py:173` | — | `easyicu-study-design.md` | Conservative prior-art novelty grading and minimum joint completeness (`n>=100`, `>=2%`) |

## Tests Run (One File Per Command) & Ruff

Python environment: `/home/zhuhb/miniconda3/bin/python` (`pytest 8.4.2`, `ruff 0.14.11`), `PYTHONPATH=src:$PYTHONPATH`.

| Command / File | Result | Notes |
|---|---|---|
| `tests/pi_engine/test_m1c_results.py` | **6 passed** | — |
| `tests/pi_engine/test_m4_copilot.py` | **1 failed** (pre-existing) | Verified identical failure on base `ff2efeaaa` before any edits (`enabled_tools` returns full catalog vs stub `["pe_data_measure"]`, owned by PM4t) |
| `tests/pi_engine/test_m4_endpoints.py` | **1 passed** | — |
| `tests/pi_engine/test_m4_registry.py` | **4 passed** | — |
| `tests/pi_engine/test_m4_workspace.py` | **4 passed** | — |
| `tests/pi_engine/test_m5_guard.py` | **18 passed** | — |
| `tests/pi_engine/test_m5_sandbox.py` | **22 passed** | — |
| `tests/pi_engine/test_pe8_carryover.py` | **4 passed** | — |
| `tests/pi_engine/test_pm1a_data.py` | **9 passed** | — |
| `tests/pi_engine/test_pm1b_methods.py` | **22 passed** | — |
| `tests/pi_engine/test_pm2_skills.py` | **25 passed** | Includes 4 new tests + real Node pi-coding-agent 1.6.0 loader |
| `tests/pi_engine/test_pm3_validators.py` | **24 passed** | — |
| `tests/pi_engine/test_pm7_harness.py` | **12 passed** | — |
| `tests/pi_engine/test_pmp_paraphrase_set.py` | **8 passed** | — |
| `tests/pi_engine/test_pmr_roles_and_workflow.py` | **5 passed** | — |
| `tests/pi_engine/test_pmr_subagent_guard.py` | **7 passed** | — |
| `ruff check src/easyicu/pi_engine/ tests/pi_engine/test_pm2_skills.py` | **All checks passed** | 0 errors |

## S2015 Mutation Proof Table

All mutations were applied temporarily and restored byte-for-byte (verified via SHA-256).

| ID | Mutation | Target Test | Observed Outcome |
|---|---|---|---|
| M1 | Delete the `icu_rules.py:788` carry line from `easyicu-definitions.md` | `test_every_carryover_skill_row_present_in_exactly_one_skill` | **KILLED** (`rc=1`, missing ref detected) |
| M2 | Point `icu_rules.py:788` carry comment at wrong row `icu_rules.py:9999` in `easyicu-definitions.md` | `test_no_carry_comment_points_to_unknown_row` | **KILLED** (`rc=1`, unknown row detected) |
| M3 | Duplicate `icu_rules.py:788` carry comment into `easyicu-data.md` | `test_every_carryover_skill_row_present_in_exactly_one_skill` | **KILLED** (`rc=1`, duplicate ref detected) |
| M4 | Inject forbidden word `benchmark` into newly added E-value carry rule in `easyicu-study-design.md` | `test_skill_has_no_identifiers_or_benchmark_phrases[easyicu-study-design]` | **KILLED** (`rc=1`, forbidden phrase detected) |
| M5 | Append 500 filler lines to `easyicu-disclosure.md` (total > 600 lines) | `test_total_skill_lines_within_budget` | **KILLED** (`rc=1`, total line budget exceeded) |
| M6 | Replace `disabled = {s.lower() for s in config.disabled_skills}` with `disabled = set()` in `tools/pi_engine/launch_pi.py` | `test_disabling_all_skills_stages_none` | **KILLED** (`rc=1`, disabled skills still staged) |
