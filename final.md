STATUS: STOP H1 and H3 still require planning authority in the archived replay.

### Change and boundaries

- The bounded repair loop previously returned the same non-approvable request after it stopped revising. The review boundary now offers a digest-bound partial-plan card for unresolved question coverage and the verified supplemental occurrence-coverage gate. The card lists the clauses and reasons, recommends proceeding with the covered plan, and uses the existing confirmation action. `src/easyicu/research_agent/orchestration/workflow.py:522` and `src/easyicu/research_agent/orchestration/workflow.py:555`
- `authority/plan_review.py`, `authority/plan_lifecycle.py` and `orchestration/human_review_restore.py` persist the system confirmation and exact open items. Only findings bound by the card become warnings after confirmation. `src/easyicu/research_agent/orchestration/workflow.py:769` and `src/easyicu/research_agent/orchestration/workflow.py:1528`
- `reporting/manuscript_audit_repair.py` and `reporting/manuscript_draft_delivery.py` carry the items into the watermarked draft and receipt, including after a clean manuscript audit. The appendix uses safe locators and the typed receipt holds the full clauses and reasons. `src/easyicu/research_agent/reporting/manuscript_audit_repair.py:1641` and `src/easyicu/research_agent/reporting/manuscript_draft_delivery.py:459`
- `webserver/agent_pipeline_runs.py`, `webserver/routes/agent.py`, `webserver/pi_copilot/workflow.py` and the plan-decisions JS sibling project and confirm the card. Both lead-owned JS files are untouched. `src/easyicu/webserver/static/js/screens-guided-pi-plan-decisions.js:107`
- The walk driver uses `--approve-test-runs`. Its bound review submission requests the recommendation when the card is offered. The host records system provenance and leaves the claimed reviewer empty. `tools/walk/cli.py:20`, `tools/walk/conversations.py:318`, `src/easyicu/webserver/routes/agent.py:858`
- Explicit exposure choices, unavailable capabilities, unrequested effect measures, and other scientific blockers keep their typed actions. Unsealed survival or trajectory execution and repeated-stay design remain with their owners. `src/easyicu/research_agent/orchestration/workflow.py:586`, `src/easyicu/research_agent/planning/scientific_review.py:3065`, `src/easyicu/research_agent/planning/scientific_review.py:3228`, `src/easyicu/research_agent/planning/scientific_review.py:5223`
- Privacy, sealed cohort definitions, package/source binding, and runner identity retain their existing refusals. Compiler exhaustion without a validated executable plan retains its recovery action. `src/easyicu/webserver/run_artifact_disclosure.py:395`, `src/easyicu/research_agent/planning/cohort_contract.py:441`, `src/easyicu/webserver/agent_pipeline_runs.py:10119`, `src/easyicu/webserver/agent_pipeline_runs.py:9901`, `src/easyicu/webserver/agent_pipeline_runs.py:9852`

### Recorded planning replay

Replayed the last bound RC3m planning metadata for each driver interval with the archived cohort concept scope. The replay exercised bounded review and confirmation with inert execution callbacks. Per-question receipts are in `$TMPDIR/c151-tests/planning-final-bound/planning-results.json`.

| Question | Result |
| --- | --- |
| E1 | Covered plan under current review. |
| DE1 | Covered plan under current review. |
| M1 | System-confirmed partial-plan card with scope omissions. |
| M3 | System-confirmed partial-plan card with scope omissions. |
| H1 | Typed exposure-arrangement stop. The question still requires a choice among exposures. `src/easyicu/research_agent/planning/question_requirements.py:2258` |
| H3 | Typed scientific stop. The trajectory owner is unsealed and the repeated-stay method is unresolved. |

### Tests and mutation proof

`$PY -m pytest -q <one file> --basetemp="$TMPDIR/bt_<n>"` with the prescribed venv and PYTHONPATH. The new file is `tests/research_agent/planning/test_c151_exhausted_plan_review.py`. All its cases fail on the base before the new repair option exists and pass with C151.

| New test | Removed guard in scratch | Failing assertion |
| --- | --- | --- |
| Interactive exhaustion | Exhausted-review branch | The request must contain the card. |
| Supplemental coverage | Omission-only scientific allowlist | The bounded repair receipt must exist. |
| Driver confirmation | Walk-driver forwarding, then system provenance recording | The request must select the default and the decision must say system. Both mutations fail. |
| Hard refusal | Veto on an unrelated refusal | The original non-approvable request must remain. |
| Draft with open items | Clean-audit draft conversion, then exact-finding warning projection | The appendix and confirmed open finding must exist. Both mutations fail. |

The static architecture, module graph (`-m ""`), repository hygiene, architecture measurement, dependency directions and kernel identity files pass. Ruff passes on touched Python files. The walk and Demo tests pass, as do `$PY tools/run_js_contracts.py <filter>` for the Demo, plan decisions, turn layout and audit recovery contracts. Adjacent per-file results are in `$TMPDIR/c151-tests/adjacent-results.tsv`. The C80 writer-budget test has the same keywords-placeholder assertion failure on the base and branch. The full segmented suite was outside this unit's file scope. `tests/research_agent/reporting/test_c80_writer_budget_fallback.py:143`

The signed first-observed candidate passed on frozen source after an earlier test correctly refused a runtime digest that changed during the test. The multitable worker smoke still reports `guarded_preparation_failed` in the worktree. The base and candidate pass in private scratch, and the candidate scratch runtime sources and packaged data match the worktree byte for byte. `tests/webserver/test_multitable_guarded_process.py:115`

### Manuscript corpus

Ran `tools/replay_manuscript_gates.py` and `tools/calibrate_manuscript_replay.py` before and after with `--corpus artifacts/corpus/corpus.json`, the supplied `--proof-root`, `--explain` and an after-to-base `--compare`. Producing-tip calibration passed. No newly blocked or delivered records. Passed and watermarked deliveries are unchanged.
The archive selector resolves about twenty eligible records and the replay resolves about twenty, rounded per the privacy rule. The selector admits archived passes and candidate drafts with matching artifacts. Metadata without a replayable manuscript is outside coverage. `tools/replay_manuscript_gates.py:1497`
Per-record before/after counts for `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE` and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` are in `$TMPDIR/c151-corpus/per-record-counts.json`. None rose.

Archived replay used metadata and aggregate evidence. One source preview in the tool transcript included literals from a synthetic test fixture.
