---
description: Bounded multi-role clinical research workflow (plan -> reviewer -> analyst -> validators -> fix -> writer -> auditor -> revise) with at most 2 review/revise rounds and 3 confirm points
argument-hint: "<research question>"
---
Run the EasyICU multi-role research workflow for: ${@:-the user's clinical research question}

Follow this bounded loop using the `subagent` tool (with `agentScope: "user"`), `pe_*` tools, and `questionnaire`:
`plan -> reviewer (advisory) -> analyst -> validators -> fix -> writer -> auditor -> revise`.

Loop rules:
- At most **2** review/revise rounds across the run (`reviewer` and `auditor`). Once 2 rounds have run, do not trigger another review/revise pass; proceed to export.
- The loop never blocks: `reviewer` and `auditor` are strictly advisory and never gate, reject, or halt execution.
- Log every round (round number, role, finding count, action taken) in `work/receipts/run_receipt.json`.
- Subagents inherit the same sandbox: no builtin tools, `pe_*` tools only, `guard_hook` on every tool call and guard on every result. Outputs remain aggregate-only (rounded to 10, `<10` suppressed, no rows or IDs).

## Optional Feasibility Probe
If database feasibility is uncertain, call `subagent` with `agent: "idea_miner"` to inspect concepts, aggregate feasibility, and prior art.

## Confirm Point 1 — Data Source (`data_source`)
Call `questionnaire` with `confirm_point: "data_source"` (recommended source first; auto-accepted in headless/eval mode and logged in `work/receipts/run_receipt.json`).

## Stage 1 — Plan & Advisory Reviewer (Round 1)
Use `subagent` in `chain` mode:
1. `planner`: Produce the study design and numbered analysis plan (read-only: `pe_data_*`, `pe_concepts_*`, `pe_methods_*`).
2. `reviewer`: Perform an advisory scientific review of `{previous}`. Return Major/Minor suggestions without blocking; log the round in `work/receipts/run_receipt.json`.

## Confirm Point 2 — Study Design (`study_design`)
Summarize the plan and applicable advisory adjustments, then call `questionnaire` with `confirm_point: "study_design"` (auto-accepted in headless/eval mode).
- Offer concise confirm options for cohort eligibility scope (for example adult first ICU stay, all adult ICU stays, or custom criteria) instead of guessing silently, through this plan-review confirmation handoff. <!-- carry: src/easyicu/webserver/pi_copilot/cohort_eligibility.py:136 -->
- When multiple exposures or competing endpoints are named, ask once at design confirmation whether to analyze one primary exposure/endpoint, separate primary and secondary models, or both. <!-- carry: src/easyicu/webserver/pi_copilot/plan_decisions.py:5729 -->
- At CP2, prepare the frozen protocol with `kind`, `estimand`, `index_time`, and `sensitivity_variants`. Set `amends` for a revision.
- Send `payload.summary` (time_zero, grace_period, eligibility; treatment_strategies, confounders, limitations as lists).
- Ask open plan choices in the same call as questions `definition_scope`, `sensitivity_pair`, `phenotyping_scope` (recommended first).

## Stage 2 — Analyst, Validators & Fix
1. Call `subagent` with `agent: "analyst"` to execute the plan, writing `<ws>/tables/`, `<ws>/results/result_tables.json`, and `<ws>/figures/`.
   Call `pe_replicate_across_dbs` when available, using the primary estimate reference supplied by the analyst. Give the writer the replication output and its coverage gaps.
2. Run `pe_validators_*` and `pe_numeric_audit_*` on the generated results.
3. If validators flag issues, dispatch a targeted fix to `subagent` with `agent: "analyst"` and re-check with `pe_validators_*`.

## Stage 3 — Writer, Advisory Auditor & Revise (Round 2)
1. Call `subagent` with `agent: "writer"` to draft `<ws>/manuscript/manuscript.md` and `<ws>/manuscript/references.bib` grounded strictly in `result_tables.json` and `pe_literature_*`.
2. Call `subagent` with `agent: "auditor"` to perform an advisory validation and numeric binding audit (`pe_validators_*`, `pe_numeric_audit_*`). Log the round in `work/receipts/run_receipt.json`; never block.
3. If `auditor` reports advisory fixes (within the 2-round budget), dispatch a single revision pass to `subagent` with `agent: "writer"` and proceed.

## Confirm Point 3 — Export (`export`)
Call `questionnaire` with `confirm_point: "export"` (auto-accepted in headless/eval mode), then invoke `pe_export_*` to package final deliverables and report aggregate summaries and artifact paths.
