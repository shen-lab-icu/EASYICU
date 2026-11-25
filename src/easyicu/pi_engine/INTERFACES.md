# pi_engine interfaces (FROZEN by the lead; changes go through the lead)

Goal for today: an end-to-end `engine=pi` research run in the existing pi copilot session on the MIMIC-IV demo (DE1, E2_miiv, E3), producing deliverables and scored by 51bf. Cut anything not needed for the first E2E.

## Package layout and owners
| Path | Owner unit | Content |
|---|---|---|
| `src/easyicu/pi_engine/contracts.py` | lead | frozen types (this file's contract) |
| `src/easyicu/pi_engine/tools_data.py` | M1a | `TOOLS: tuple[ToolSpec, ...]` for groups `data`, `concepts` |
| `src/easyicu/pi_engine/tools_methods.py` | M1b | `TOOLS` for group `methods` |
| `src/easyicu/pi_engine/tools_results.py` | M1c | `TOOLS` for `results`, `export`, `literature` |
| `src/easyicu/pi_engine/validators.py` | M3 | `TOOLS` for `validators`, `numeric_audit` |
| `src/easyicu/pi_engine/guard.py` | M5 | `guard_output(payload: dict, ctx) -> tuple[dict, GuardStatus]`, `log_guard(ctx, tool, status, detail)` |
| `src/easyicu/pi_engine/sandbox.py` | M5 | `TOOLS` for `sandbox` (`pe_sandbox_run_python`) |
| `src/easyicu/pi_engine/registry.py` | M4 | `all_tools(config) -> list[ToolSpec]` (applies toggles), `catalog(config) -> list[dict]` (name, description, JSON schema), `dispatch(name, args: dict, ctx) -> dict` |
| `src/easyicu/pi_engine/config.py`, `receipts.py`, `workspace.py` | M4 | EngineConfig persistence per study/session; run receipt; workspace creation |
| `src/easyicu/pi_engine/skills/*.md` | M2 (agy) | pi skill files |
| `webserver/pi_copilot/node_app/src/main.mjs`, `tools.py` routing, `service.py` engine switch | M4 | wiring only, behind `engine` |
| UI (existing panes only) | M6 (agy) | after M4 |
| `tools/pi_engine/run_engine_pi.sh`, harness glue | M7 (agy) | S2432 harness → 51bf scorer |
| `src/easyicu/pi_engine/extensions/subagent/` (vendored pi example), `agents/*.md`, `prompts/research_workflow.md` | PMR (agy) | roles as agent .md files (planner/design, scientific reviewer (advisory), analyst/executor, writer, manuscript auditor, idea miner), each with its own tool allow-list and model; one workflow template: plan → review → execute → validate → write; ≤3 human confirm points (data source, study design, export) via the plan-mode/questionnaire extensions |
| `src/easyicu/pi_engine/DESIGN_CARRYOVER.md` | PE8 (agy) appends below the lead rows | design-rule inventory of the old pipeline |
| `tests/pi_engine/test_<unit>_*.py` | each unit | own tests only |

No unit edits another unit's file. Need a change in someone else's file? Write it in your final.md under "requests to the lead".

## Tool contract
- Every tool is a `ToolSpec` (contracts.py): name `pe_<group>_<verb>`, a pydantic `params` model, and `run(params, ctx) -> ToolResult`.
- `ToolResult.data` must be aggregate-shaped already. The guard is still applied by `registry.dispatch`, never by tools themselves:
  validate params → run → `guard.guard_output` → `guard.log_guard` → return a model-visible dict `{status, summary, data, files, guard}`.
- `dispatch` never raises. An exception becomes `{status:"error", error_code, summary}`, and that output is guarded too.
- Tools never return row-level values, identifiers or file contents of tables. They return paths and schema summaries (column names, dtypes, n non-missing rounded).

## Guard (M5)
- Counts are rounded to `config.round_to`. Any group/cell with n < `config.min_cell` is suppressed (value replaced by `"<10"`, statistics dropped).
- Row-like payloads are blocked: lists of per-record dicts, identifier keys (subject_id, hadm_id, stay_id, icustay_id, patientunitstayid, patientid, admissionid, …), and long numeric arrays that look like per-record values.
- Each output appends one JSONL line to `ctx.guard_log`: `{ts, run_id, tool, status, reasons}`.
- Until M5 lands, `guard.py` is a stub that blocks everything except `ToolResult.summary` (fail closed).

## Workspace layout (per run; created by M4 `workspace.py`)
```
<ws>/tables/        analysis tables (parquet), written by data tools; model never sees rows
<ws>/results/result_tables.json   ResultsDocument (contracts.py), written by M1c
<ws>/figures/       png/svg, written by methods/results tools
<ws>/manuscript/    manuscript.md, manuscript.pdf, references.bib (M1c)
<ws>/code/          analysis scripts the agent wrote or the sandbox ran
<ws>/receipts/run_receipt.json    M4: engine config (toggles), tools called, guard summary, model, timings
<ws>/guard_log.jsonl
```
Where `<ws>` lives: under the existing pi copilot workspace for the study (M4 decides and documents it). The existing conversation's artifact panes read from there (M6).

## Routing (M4)
- `engine=pi`: main.mjs registers the `pe_*` tools from `registry.catalog(config)` through the existing `hostTool` → `requestHostTool` → Python `tools.execute_tool` path, with a `pe_` prefix route to `registry.dispatch`. The research system prompt plus the skills replace the `easyicu_run` instructions, and `easyicu_run` is not active.
- `engine=legacy`: everything is exactly as today.
- Engine config comes from the study/session (default `legacy`; `pi` default only on branch s732/pi-engine via a setting or env `EASYICU_ENGINE=pi`). It is recorded in every run receipt.
- Ablation: `disabled_tool_groups`, `disabled_tools`, `disabled_skills`, `raw_tables_mode` (concept tools off, raw source tables mounted read-only for the sandbox, still guarded).

## Library reuse (call, do not reimplement)
- Data: `easyicu.api` (extraction/concepts/cohort), the concept registry, source configs.
- Methods: `easyicu.research_agent.methods.*` (Cox, patient-cluster sandwich, landmark, IPTW/PSM, …) and execution runners where they are plain functions.
- Writer: the existing manuscript/scaffold templates and the PDF/BibTeX writers.
Cite each function you wrap (file:line) in final.md.

## Subagents
Subagents are pi subprocesses (the vendored subagent extension). The guard applies inside them too: PM5's hook covers spawned pi processes, and PMR adds a test.

## Rules
- Aggregates only, demo data only in tests. No Dev9/S2432 wording. Never read `sealed_ref*`, `build_ref*` or scorer prompts.
- Sealed files untouched (concept-dict.json, sofa2-dict.json, research_agent/schema.py, authority/evidence_store.py, authority/runtime_artifacts.py, Figure 2 scorer/rubric). No edits to screens-guided-pi.js or screens-guided-pi-confirmation.js.
- No new gates, cards or orchestration. pi is the loop.
- Speed: a working first E2E beats completeness. Mark what you cut in final.md.
## Anti-bloat rule (user via supervisor 11-25; binding for every pi_engine unit)
- Write thin wrappers over existing library functions. Add **no** new authority, receipt or contract layers, and no defensive re-validation of inputs the library already checks. Add no stop codes, gate cards or multi-layer receipts: the integration review rejects anything that rebuilds the old pipeline's patterns.
- LOC budgets (non-test source lines; an overrun needs a written reason in final.md):

| Unit | Budget |
|---|---|
| PM1a data tools | ≤ 600 |
| PM1b methods tools | ≤ 700 |
| PM1c results/manuscript/export | ≤ 500 |
| PM3 validators | ≤ 600 |
| PM5 guard + sandbox | ≤ 800 (cancel wrapper ≤ 150 of it) |
| PM4 registry/config/receipts/workspace + wiring | ≤ 500 |
| PMR subagent extension vendoring + agents + workflow | vendored code as-is, plus ≤ 300 of our own (agents and prompts ≤ 400 lines of md) |
| PM2 skills | ≤ 600 lines of md |
| PM6 UI | ≤ 800 |
| PM7 harness glue | ≤ 400 |

## UI endpoints (PM4 implements; PM6 consumes; frozen)
- `GET /api/copilot/pi/engine-config?project_id=<id>` → the EngineConfig JSON (contracts.py).
- `PUT /api/copilot/pi/engine-config?project_id=<id>`, body EngineConfig → `{ok, config}`. It takes effect for the next run.
- `GET /api/copilot/pi/engine-runs?project_id=<id>` → `[{run_id, started, ended, status: running|done|failed|cancelled, engine}]`
- `GET /api/copilot/pi/engine-runs/<run_id>/receipt` → `receipts/run_receipt.json`, which holds `{run_id, engine_config, model, started, ended, status, tools_called: [{tool, ts, guard_status}], deliverables: [{path, sha256, bytes}], validator_findings: [{severity, code, message, fix_hint, location}]}`.
- `GET /api/copilot/pi/engine-runs/<run_id>/files/<relpath>` → a workspace file under `results/`, `figures/`, `manuscript/` or `receipts/` only; never `tables/` or `code/`. Correct media type.
- Cancel uses the existing `POST /api/jobs/<job_id>/cancel` (the receipt carries `job_id`).
