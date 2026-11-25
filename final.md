# U4 Final Report: Are Skills Consulted? Skill-Effect Audit and Trigger Fixes

## STATUS

- **STATUS:** `COMPLETE_WITH_TRANSPORT_FINDING` (U4 skill trigger fixes, coverage record, tests, and S2015 mutation proof are complete and green; audit also uncovered an out-of-scope harness transport bug in `tools/pi_engine/codex_bridge.mjs:32-46` that silently dropped `role: "developer"` system prompts—including all appended skills—during the scored runs).
- **Branch / Base:** `s732/cu4` from `3f8a364a0` (`s732/pi-engine`).
- **Budget & Constraints:**
  - Changed skill/description lines: **18 added / 7 removed** across `src/easyicu/pi_engine/skills/*.md` (budget: `≤40`).
  - Product Python changes: **0** (only `src/easyicu/pi_engine/CARRYOVER_COVERAGE.md`, `src/easyicu/pi_engine/skills/*.md`, `tests/pi_engine/test_u4_skill_triggers.py`, and `final.md`).
  - `src/easyicu/pi_engine/system_prompt.md`: **untouched**.
  - Sealed files: **untouched**.
  - Skill budgets: every file `22–36` lines (`15–60`) and `3,793–8,129` bytes (`≤8,192`); total **148 lines** (`≤600`).

---

## 1. Run-Record Audit & Consultation Table

### How `engine=pi` exposes skills (wiring trace)
1. **Stage:** `tools/pi_engine/stage_pi.py:19-63` copies all 5 skill files from `src/easyicu/pi_engine/skills/` into `<run>/skills/pi_skills/` for every run (both `diag2` and `diag-noskills2`).
2. **Filter:** `tools/pi_engine/launch_pi.py:71-75` (`filter_staged_skills`) and `tools/pi_engine/launch_pi.py:94-111` (`prepare_pi_config_bundle`) filter `<run>/skills/pi_skills/` against `config.disabled_skills` into `<run>/pi_config/pi_skills/` (5 files in `diag2`; 0 files in `diag-noskills2`).
3. **Sandbox bind:** `tools/pi_engine/sandbox_pi.py:79` (`agent_command`) read-only binds `<run>/pi_config/pi_skills` to `/pi_engine/pi_skills`.
4. **Runner loading & skill-read events:** `tools/pi_engine/pi_runner.mjs:20-35,66-68` configures `DefaultResourceLoader` with `noSkills: true` and `createAgentSession` with `noTools: "builtin"`. Instead of pi's native progressive-disclosure loader (`loadSkillsFromDir` + `formatSkillsForPrompt` + builtin `read` tool on `/pi_engine/pi_skills/<name>.md`), `collectSkillPrompts("/pi_engine/pi_skills")` reads all `.md` files and appends them to `appendSystemPrompt` (producing a 22,417-char `session.systemPrompt` in `pi-coding-agent` v1.6.0). Because `noSkills: true` and `noTools: "builtin"`, **no skill-read tool event can be emitted**; `events.jsonl` and `guard.jsonl` record only `pe_*` custom tools (0 skill-read events, 0 skill mentions across all 4 runs).
5. **Root cause of 0-token / 0-effect parity (harness transport bug, out of U4 edit scope):** In `@earendil-works/pi-coding-agent` v1.6.0, the `openai-responses` provider serializes `session.systemPrompt` (both `system_prompt.md` and all 5 appended skills) into `req.input[0]` with `role: "developer"` and leaves `req.instructions` unset (`null`/`undefined`). `tools/pi_engine/codex_bridge.mjs:32-46` iterates `req.input` handling only `user`, `assistant`, `function_call`, and `function_call_output`—**silently dropping `role: "developer"`**—and passes `systemPrompt: req.instructions || undefined` (= `undefined`) to `rt.completeSimple()`.
   - **Empirical proof from `events.jsonl` Turn-1 `usage`:**
     - `pi-E2miiv-s1-diag2` (5 skills, 23,427 B): Turn 1 total input = **13,873** (`13,873 + 0 cached`) vs `pi-E2miiv-s1-diag-noskills2` (0 skills, 0 B): Turn 1 total input = **13,873** (`7,601 + 6,272 cached`) — **0-token delta**.
     - `pi-E3-s1-diag2` (5 skills, 23,427 B): Turn 1 total input = **13,795** (`13,795 + 0 cached`) vs `pi-E3-s1-diag-noskills2` (0 skills, 0 B): Turn 1 total input = **13,795** (`13,795 + 0 cached`) — **0-token delta**.
   - Thus all 5 skills were loaded into `pi_runner.mjs`'s `AgentSession.systemPrompt`, **0 skills reached the model API** (dropped by `codex_bridge.mjs`), and **0 skills were read/invoked via tool events**.

### Consultation Table (run × skill × loaded / reached model / read)

| Run | Skill | Staged (`skills/pi_skills`) | Bundled & Bound (`/pi_engine/pi_skills`) | Loaded in `pi_runner.mjs` `systemPrompt` | Reached Model API (`codex_bridge.mjs`) | Read / Invoked Event (`events.jsonl` / `guard.jsonl`) |
|---|---|---|---|---|---|---|
| `pi-E2miiv-s1-diag2` | `easyicu-data` | Yes | Yes | Yes (appended) | No (dropped `role: developer`; Δ=0 tok) | No (0 events) |
| `pi-E2miiv-s1-diag2` | `easyicu-definitions` | Yes | Yes | Yes (appended) | No (dropped `role: developer`; Δ=0 tok) | No (0 events) |
| `pi-E2miiv-s1-diag2` | `easyicu-study-design` | Yes | Yes | Yes (appended) | No (dropped `role: developer`; Δ=0 tok) | No (0 events) |
| `pi-E2miiv-s1-diag2` | `easyicu-deliverables` | Yes | Yes | Yes (appended) | No (dropped `role: developer`; Δ=0 tok) | No (0 events) |
| `pi-E2miiv-s1-diag2` | `easyicu-disclosure` | Yes | Yes | Yes (appended) | No (dropped `role: developer`; Δ=0 tok) | No (0 events) |
| `pi-E2miiv-s1-diag-noskills2` | `easyicu-data` | Yes | No (filtered out) | No | No | No (0 events) |
| `pi-E2miiv-s1-diag-noskills2` | `easyicu-definitions` | Yes | No (filtered out) | No | No | No (0 events) |
| `pi-E2miiv-s1-diag-noskills2` | `easyicu-study-design` | Yes | No (filtered out) | No | No | No (0 events) |
| `pi-E2miiv-s1-diag-noskills2` | `easyicu-deliverables` | Yes | No (filtered out) | No | No | No (0 events) |
| `pi-E2miiv-s1-diag-noskills2` | `easyicu-disclosure` | Yes | No (filtered out) | No | No | No (0 events) |
| `pi-E3-s1-diag2` | `easyicu-data` | Yes | Yes | Yes (appended) | No (dropped `role: developer`; Δ=0 tok) | No (0 events) |
| `pi-E3-s1-diag2` | `easyicu-definitions` | Yes | Yes | Yes (appended) | No (dropped `role: developer`; Δ=0 tok) | No (0 events) |
| `pi-E3-s1-diag2` | `easyicu-study-design` | Yes | Yes | Yes (appended) | No (dropped `role: developer`; Δ=0 tok) | No (0 events) |
| `pi-E3-s1-diag2` | `easyicu-deliverables` | Yes | Yes | Yes (appended) | No (dropped `role: developer`; Δ=0 tok) | No (0 events) |
| `pi-E3-s1-diag2` | `easyicu-disclosure` | Yes | Yes | Yes (appended) | No (dropped `role: developer`; Δ=0 tok) | No (0 events) |
| `pi-E3-s1-diag-noskills2` | `easyicu-data` | Yes | No (filtered out) | No | No | No (0 events) |
| `pi-E3-s1-diag-noskills2` | `easyicu-definitions` | Yes | No (filtered out) | No | No | No (0 events) |
| `pi-E3-s1-diag-noskills2` | `easyicu-study-design` | Yes | No (filtered out) | No | No | No (0 events) |
| `pi-E3-s1-diag-noskills2` | `easyicu-deliverables` | Yes | No (filtered out) | No | No | No (0 events) |
| `pi-E3-s1-diag-noskills2` | `easyicu-disclosure` | Yes | No (filtered out) | No | No | No (0 events) |

### Tool-Call Argument Differences (`pe_tool_replay.py` CALLS & `guard.jsonl`)

- **Pair 1 (`pi-E2miiv-s1-diag2` [9 tool calls] vs `pi-E2miiv-s1-diag-noskills2` [11 tool calls]):**
  - **Identical scientific inputs:** `pe_data_sources` (`{}`), `pe_data_outcomes` (`{}`), `pe_export_package` (`{}`), `pe_data_build_table` (`concepts=[{key:"lact", aggregation:"max", window:{start_hours:0, end_hours:24}}]`, `outcomes=["death"]`, `population={adult:true, icu_stays:"first"}`), and `pe_methods_logistic` (`model={covariates:["lact"], outcome:"death"}`) — differing only in table alias (`lactate_mortality` vs `adult_lactate`). Neither run called any `pe_validators_*` or `pe_literature_search`; both hit 1 `pe_output_blocked` on `pe_sandbox_run_python`.
  - **Differing non-primary arguments:**
    - `pe_concepts_search`: skills passed `{query:"lactate", limit:5}` vs noskills `{query:"lactate"}`.
    - `pe_methods_missing_data`: not called in skills; called once in noskills (returned `pe_invalid_arguments`).
    - `pe_results_record`: skills called once (1 primary estimate, 3 limitations) vs noskills called twice (added an unsupported `adjusted` estimate + updated 5 limitations).
    - `pe_results_write_manuscript`: both `language:"en"`, differing in free-text prose lengths/hashes only.
- **Pair 2 (`pi-E3-s1-diag2` [21 tool calls] vs `pi-E3-s1-diag-noskills2` [14 tool calls]):**
  - **Identical scientific inputs:** `pe_data_sources` (`{}`), `pe_data_outcomes` (`{}`), `pe_concepts_get` (`{key:"kdigo_aki"}`), and `pe_methods_logistic` (`model={covariates:["kdigo_aki"], outcome:"death"}`) — differing only in table alias (`aki_death_only` vs `aki24`). Neither run extracted `aki_stage_creat`/`aki_stage_uo`/`aki_stage_rrt`/`aki_ascertainment`, neither screened chronic dialysis, neither applied a landmark risk set, and neither called any `pe_validators_*`.
  - **Differing non-primary arguments:**
    - `pe_concepts_search`: skills made 2 calls (`limit:10`, `"KDIGO AKI"` and `"ICU length of stay mortality"`) vs noskills 1 call (`"KDIGO AKI"`).
    - `pe_data_build_table`: final successful call in skills requested only `kdigo_aki` (0–24 h max) + `death` (`adult:true, icu_stays:"first"`; 2 successful + 3 failed calls), whereas noskills also included `age` and `sex` in its successful call (`aki24`; 1 successful + 2 failed calls).
    - `pe_sandbox_run_python`: skills called once (`pe_output_blocked`); noskills did not call it.
    - `pe_results_record` / `pe_results_write_manuscript` / `pe_export_package`: skills ran 3 cycles (`language:"zh"`, added a 1-row `tables` entry on cycle 3) vs noskills 2 cycles (`language:"en"`).

---

## 2. Carry-Over Skill Coverage Table (Before vs After U4)

| Skill File | (a) Disclosure of builder defaults | (b) Landmark / risk-set choice | (c) KDIGO missing-component handling | (d) Chronic-dialysis screening |
|---|---|---|---|---|
| `src/easyicu/pi_engine/skills/easyicu-data.md` | **Before:** Partial (`:23-25` lab linkage / extraction window only). **After:** **Covered** (`:3` trigger, `:8` when-to-use, `:25-28` explicit `pe_data_build_table` default disclosure). | Indirect (`:17` time-zero alignment; primary home is `easyicu-study-design.md`). | Mention only (`:12` `aki_stage` key; primary home is `easyicu-definitions.md`). | None (primary home is `easyicu-definitions.md`). |
| `src/easyicu/pi_engine/skills/easyicu-definitions.md` | Partial (`:12-13,18,22` concept variants, `absence_coded_negative`, units/windows). | None (primary home is `easyicu-study-design.md`). | **Before:** Covered in body (`:14,23-26`), not in trigger. **After:** **Covered + triggered** (`:3`, `:8`, `:16`, `:25-28`). | **Before:** **Missing.** **After:** **Covered + triggered** (`:3`, `:8`, `:17` chronic-dialysis / ESRD screening & disclosure). |
| `src/easyicu/pi_engine/skills/easyicu-study-design.md` | Partial (`:8,24` design disclosure, first-stay default). | **Before:** Covered in body (`:17,20,34`), weak trigger (`:3`). **After:** **Covered + triggered** (`:3`, `:8`, `:17`, `:20`, `:34`). | General missingness (`:28-29`; KDIGO-specific home is `easyicu-definitions.md`). | **Before:** Prevalent exposure only (`:19`). **After:** **Triggered** (`:3`, `:8` prevalent/chronic-dialysis exclusions; rule in `easyicu-definitions.md:17`). |
| `src/easyicu/pi_engine/skills/easyicu-deliverables.md` | None (schema contract & finish sequence `:8-28`; triggered at `:3`, `:8`). | None. | None. | None. |
| `src/easyicu/pi_engine/skills/easyicu-disclosure.md` | **Before:** Partial (`:11,18`). **After:** **Covered + triggered** (`:3`, `:8`, `:14` explicit `pe_data_build_table` builder defaults). | **Before:** Partial (`:13` pre-landmark exclusions). **After:** **Covered + triggered** (`:3`, `:8`, `:14`, `:16` landmark time `L` & risk-set exclusions). | **Before:** Partial (`:11,13,19` `aki_ascertainment`). **After:** **Covered + triggered** (`:3`, `:8`, `:13`, `:14`, `:16`, `:22`). | **Before:** **Missing.** **After:** **Covered + triggered** (`:3`, `:8`, `:14` chronic-dialysis / ESRD screening coverage). |

---

## 3. Lines Changed (`file:line`) & Budget Check

| File | Changed Lines (`file:line`) | Diff (`+ / -`) | Final Lines | Final Bytes | Budget Status |
|---|---|---:|---:|---:|---|
| `src/easyicu/pi_engine/skills/easyicu-data.md` | `:3`, `:8-9`, `:28` | `+4 / -1` | 33 | 5,476 | PASS (`15–60`, `≤8192`) |
| `src/easyicu/pi_engine/skills/easyicu-definitions.md` | `:3`, `:8-9`, `:16-17` | `+5 / -2` | 29 | 4,692 | PASS (`15–60`, `≤8192`) |
| `src/easyicu/pi_engine/skills/easyicu-study-design.md` | `:3`, `:8` | `+2 / -2` | 36 | 8,129 | PASS (`15–60`, `≤8192`) |
| `src/easyicu/pi_engine/skills/easyicu-deliverables.md` | `:3`, `:8-9` | `+3 / -1` | 28 | 3,793 | PASS (`15–60`, `≤8192`) |
| `src/easyicu/pi_engine/skills/easyicu-disclosure.md` | `:3`, `:8-9`, `:14` | `+4 / -1` | 22 | 3,977 | PASS (`15–60`, `≤8192`) |
| **Skill subtotal** | 5 skill files | **`+18 / -7`** | **148** | **26,067** | **PASS (`≤40` changed, `≤600` total)** |
| `src/easyicu/pi_engine/CARRYOVER_COVERAGE.md` | `:34-39` | `+6 / -0` | 270 | — | Coverage record (W4 finding) |
| `tests/pi_engine/test_u4_skill_triggers.py` | `:1-250` (new) | `+250 / -0` | 250 | — | New trigger + S2015 mutation tests |

---

## 4. Tests & S2015 Mutation Proof

### Test & Lint Results
- `pytest -q tests/pi_engine/`: **409 passed, 0 failed** (including all `test_pm2_skills.py`, `test_pe8_carryover.py`, and new `test_u4_skill_triggers.py` tests; benchmark-phrase grep tests green).
- `ruff check tests/pi_engine/ src/easyicu/pi_engine/`: **All checks passed!**
- `@earendil-works/pi-coding-agent` v1.6.0 `loadSkillsFromDir` + `formatSkillsForPrompt`: **5/5 skills loaded, `diagnostics: []`**, description lengths `253–327` chars (`≤1,024`).

### S2015 Mutation Table (Live File-Mutation Proof + Unit Parametrized Proof)

Each mutant was applied to the live skill file, tested via `pytest -q tests/pi_engine/test_u4_skill_triggers.py tests/pi_engine/test_pm2_skills.py`, verified killed (`rc=1`), and restored byte-identically (SHA-256 verified):

| Mutant ID | Target Skill File | Mutation Applied | Pytest RC | Failed Tests | Killing Test | Result |
|---|---|---|---:|---:|---|---|
| `M1` | `easyicu-data.md` | Replace front-matter `description` with generic text (drop `pe_data_build_table` & timing cue) | 1 | 2 | `test_u4_skill_triggers.py::test_skill_description_and_header_name_decision_point[easyicu-data]` | **KILLED** |
| `M2` | `easyicu-definitions.md` | Remove `When to use:` decision-point trigger line | 1 | 2 | `test_u4_skill_triggers.py::test_skill_description_and_header_name_decision_point[easyicu-definitions]` | **KILLED** |
| `M3` | `easyicu-data.md` | Remove `Disclose builder defaults` bullet | 1 | 2 | `test_u4_skill_triggers.py::test_all_four_audited_safeguards_covered` | **KILLED** |
| `M4` | `easyicu-study-design.md` | Replace `landmark risk-set choice` in description with `cohort design choice` | 1 | 2 | `test_u4_skill_triggers.py::test_skill_description_and_header_name_decision_point[easyicu-study-design]` | **KILLED** |
| `M5` | `easyicu-definitions.md` | Remove `aki_ascertainment` / KDIGO missing-component guidance | 1 | 6 | `test_u4_skill_triggers.py::test_skill_description_and_header_name_decision_point[easyicu-definitions]` | **KILLED** |
| `M6` | `easyicu-definitions.md` | Remove `Chronic-dialysis / ESRD screening` bullet | 1 | 4 | `test_u4_skill_triggers.py::test_skill_description_and_header_name_decision_point[easyicu-definitions]` | **KILLED** |
| `M7` | `easyicu-deliverables.md` | Drop `pe_validators_*` / `pe_export_package` from description | 1 | 2 | `test_u4_skill_triggers.py::test_skill_description_and_header_name_decision_point[easyicu-deliverables]` | **KILLED** |
| `M8` | `easyicu-disclosure.md` | Inject forbidden benchmark phrase (`dev9 benchmark`) into description | 1 | 3 | `test_u4_skill_triggers.py::test_skill_description_and_header_name_decision_point[easyicu-disclosure]` | **KILLED** |

**Mutation score:** **8 / 8 KILLED (100%)**.

---

## 5. Recommended Follow-Up (Outside U4 Skill Budget)

To make skills actually reach the model and produce measurable ablation deltas in future `s2432` runs:
1. Fix `tools/pi_engine/codex_bridge.mjs:32-46` to extract `item.role === "developer"` and `item.role === "system"` from `req.input` and forward them as `systemPrompt` to `rt.completeSimple()` (otherwise both `system_prompt.md` and appended skills are silently dropped).
2. Decide whether `tools/pi_engine/pi_runner.mjs:66-68` should keep eager `appendSystemPrompt` injection (once `codex_bridge.mjs` forwards `role: "developer"`) or enable pi's native progressive-disclosure loader (`noSkills: false`, `additionalSkillPaths: ["/pi_engine/pi_skills"]`) with a read-only skill-read tool so `events.jsonl` logs explicit skill consultations.
