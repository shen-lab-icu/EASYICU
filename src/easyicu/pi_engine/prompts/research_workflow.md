---
description: Multi-role clinical research workflow (plan -> review -> execute -> validate -> write) with at most 3 confirm points
argument-hint: "<research question>"
---
Run the EasyICU multi-role research workflow for: ${@:-the user's clinical research question}

Follow these phases in order using the `subagent` tool (with `agentScope: "user"`) and the `questionnaire` tool. Keep the loop lightweight: no extra gate cards or stop codes. The `reviewer` is strictly advisory and never gates execution. Every model-visible output must remain aggregate-only (rounded to 10, `<10` suppressed, no rows or IDs).

## Optional Feasibility Probe
If the question is underspecified or database feasibility is uncertain, run `subagent` with `agent: "idea_miner"` first to check available concepts, aggregate feasibility, and prior art.

## Confirm Point 1 — Data Source (`data_source`)
Call `questionnaire` with `confirm_point: "data_source"` to confirm the target database/source (put the recommended source first). In headless/eval mode this auto-accepts the recommended choice and records a system confirmation in `run_receipt.json`.

## Phase 1 & 2 — Plan then Advisory Review
Use `subagent` in `chain` mode:
1. `planner`: Design the study and numbered analysis plan for the confirmed data source and question (read-only: `pe_data_*`, `pe_concepts_*`, `pe_methods_*`).
2. `reviewer`: Perform an advisory scientific review of the plan from `{previous}`. Return Major/Minor suggestions without blocking.

## Confirm Point 2 — Study Design (`study_design`)
Summarize the `planner` design and the applicable `reviewer` adjustments, then call `questionnaire` with `confirm_point: "study_design"` to confirm proceeding to execution (recommended option first; auto-accepted in headless/eval mode).

## Phase 3 — Execute
Call `subagent` with `agent: "analyst"` to execute the confirmed plan (incorporating applicable reviewer suggestions), writing tables to `<ws>/tables/`, `ResultsDocument` to `<ws>/results/result_tables.json`, and figures to `<ws>/figures/`.

## Phase 4 — Validate & Review Results
1. Call `subagent` with `agent: "auditor"` to run `pe_validators_*` and `pe_numeric_audit_*` on the generated results.
2. Optionally call `subagent` with `agent: "reviewer"` for an advisory scientific check of the estimates.
3. If `auditor` reports required fixes for `analyst`, dispatch them to `analyst` and re-run `auditor`.

## Phase 5 — Write & Audit Manuscript
1. Call `subagent` with `agent: "writer"` to draft `<ws>/manuscript/manuscript.md` and `<ws>/manuscript/references.bib` grounded strictly in `result_tables.json` and `pe_literature_*`.
2. Call `subagent` with `agent: "auditor"` to verify manuscript-to-results numeric binding (`pe_numeric_audit_*`). If any mismatch is found, dispatch fixes to `writer` and re-audit.

## Confirm Point 3 — Export (`export`)
Once audit findings are resolved, call `questionnaire` with `confirm_point: "export"` to confirm packaging the final deliverables (recommended option first; auto-accepted in headless/eval mode). After confirmation, invoke `pe_export_*` to produce the final deliverable bundle and present the aggregate summary and artifact paths.
