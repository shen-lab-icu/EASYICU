STATUS: DONE

## Implementation

- The deliverables owner is `src/easyicu/research_agent/planning/requirement_coverage.py:951`. It prefers the plan's typed stated requirements and falls back to the delivery grammar in `contracts/product_files.py:340`. A manuscript request recommends PDF, references, figures and tables. Other requests recommend tables, figures and a short methods/results summary. Explicit delivery exclusions still apply.
- `planning/approval_stops.py`, `planning/question_requirements.py`, `pipeline.py` and `orchestration/config.py` bind the recommendation to the reviewed plan and recheck delivery authority. `orchestration/run_entry.py:34` sends a confirmed analysis-only default through the analysis path without manuscript production. A confirmed PDF still requires an article-capable runtime.
- `pi_copilot/deliverables_default.py:32`, `pi_copilot/workflow.py`, `pi_copilot/service.py:4435`, `agent_pipeline_runs.py`, `study_contexts.py` and `routes/study_contexts.py` bind the option to the plan digest, run and study revision. Confirmation uses the existing SYSTEM choice receipt and starts a fresh plan. The inline form accepts user edits before or after confirmation.
- `screens-guided-pi-plan-actions.js`, `screens-guided-pi-plan-decisions.js`, `screens-guided-pi-events.js` and `screens-guided-pi-aside.js` render and route the choice. The line-neutral `screens-guided-pi-confirmation.js` hooks are at lines 670, 676, 1105 and 1134. `guided-pi-clinical-card.css:14` increases the selector hit area.
- `reporting/completion.py`, `reporting/host_delivery_receipt.py`, `reporting/write_phase.py` and the Web run projection retain `deliverables_selection` with SYSTEM provenance and its reason. `tools/walk/conversations.py` uses the bound default without filling the form. `tools/run_js_contracts.py` registers the renderer invariant.

## Replays and audits

- Saved DE1, E2_miiv and E3 replayed through the host and renderer with one enabled recommended confirmation each. DE1 inferred manuscript intent. E2_miiv and E3 inferred the analysis package. The replays reconstruct review coordinates from the saved request and card because the original live review payloads are unavailable.
- `tools/replay_manuscript_gates.py --corpus artifacts/corpus/corpus.json --scratch "$TMPDIR/c177b_corpus" --output <report> --compare <base-report>` found 0 newly blocked manuscripts, equal delivery totals and unchanged blocking reasons. The delivery selection approval and result-product clarification checks are the changed gates.
- `tools/audit_web_fit.py` and `tools/audit_web_popovers.py` passed at all default viewports. Both ran against localhost using the installed `drive_venv` Playwright and a private Chrome wrapper for long paths. A private route mounted the production renderer with a synthetic plan projection. The browser confirmed the recommendation was visible and enabled. No provider calls or downloads were used.

## Verification

- Pytest ran one file per command with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest <file> -q --basetemp=$TMPDIR/bt_<n>`. The verification scripts and ledgers in `$TMPDIR/c177b_verify{,_extra,_shards,_continuations}` record files, commands and results, including the slow Web walk and the long-file reruns.
- Passed the new host tests, C177 host and JS, `test_unsealed_plan_component_forward.py`, `test_typed_clarification_defaults.py`, `test_plan_approval_contract.py`, plan review/decisions, and C151/C151b/C152 including `test_plan_repair_reuse.py`. Requirement coverage, delivery and walk/driver passed.
- Passed `test_static_frontend_ownership.py`, `test_pi_copilot_static.py`, static architecture, repository hygiene, architecture measurement, dependency directions and execution-kernel identity. Module graph passed with `-m ""`.
- `~/easyicu_dev9/venv311/bin/python tools/run_js_contracts.py` passed. Ruff passed on all touched Python files. `git diff --name-only 8b0aa81a2` showed the scoped files. Sealed files, kernel membership and ratchets were preserved.
- The full segmented suite is a merge-batch check outside the unit's file-by-file scope. The Playwright fixture was restarted and stopped using exact-path process matching before I read the recorded-PID instruction in `KNOWN_FAILURES.md:70`.

## Failing-first and mutation proof

Both new test files failed in the base scratch copy and passed against the change. Each mutation below failed in the changed scratch copy.

| Test | Removed guard and failing assertion |
| --- | --- |
| Plan projection, analysis request | Removed the summary from the analysis package. The expected output list differed. |
| Plan projection, paper wording | Removed the request-text branch. The expected manuscript basis differed. |
| Plan projection, typed manuscript | Removed the stated-requirement branch. The expected stated basis differed. |
| Driver and edit | Recorded USER provenance instead of SYSTEM, then separately removed digest validation. The SYSTEM choice and stale digest rejection assertions failed. |
| Run and document receipts | Removed each receipt's selection field separately. Each `deliverables_selection` assertion failed. |
| Analysis-only execution | Removed the system analysis scope from run entry. The manuscript-skip assertion failed. |
| Result-product alternatives | Restored the clarification hold after both products were selected. The covered assertion failed. |
| Host forward invariant | Removed the projected recommendation. The plan-stage control assertion failed. |
| JS recommended choice | Removed the action, restored duplicate pending choices, and removed confirmed provenance separately. The one-control and SYSTEM copy assertions failed. |
| JS forward invariant | Disabled the legacy form submit, then restored the extra runtime-conflict edit control separately. The enabled forward control and one-remedy assertions failed. |
