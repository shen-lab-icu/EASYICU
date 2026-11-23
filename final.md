STATUS: DONE

### Artifact replay and verdicts

- **H3 (a), with an intended preparation gate.** The saved lifecycle binds the candidate and its checkpoint requests `operator_plan_approval_required`. The scientific review permits approval and the manifest records `metadata_only`. Replaying those records through workflow projection selects `plan_execution_upgrade_required`. The old judge marked the registered longitudinal candidate fit as a limitation. The signed candidate now covers clustering when its sealed coordinates and typed products match. The saved plan has no outcome endpoint, so its requested outcome association remains a limitation. The card exposes the partial answer, explains the preparation gate, and offers revision alongside the existing preparation action.
- **M1 (a).** The checkpoint holds `question_requirement_not_covered` even though the separate scientific review permits its design. The saved planning requirement record carries `primary_and_secondary` and `only_primary` decisions, with no `analyse_both` receipt. The saved plan still owns only one exposure's outcome analysis. A direct “Analyse both” now binds to the current offer and follows the plan-only revision path. The judge matches unambiguous column lineage and requires a distinct outcome model for each exposure. An absent owner remains visible and blocking after defaults. The workflow projects one set of exposure controls when the typed roster card is available.
- **M3 (b), with an actionable-card defect.** The saved lifecycle, checkpoint, and verified population spec reproduce `population_criterion_decision_unconfirmed`. The scientific review permits the design, and the checkpoint prevents approval until the criterion is assessable. The card now offers complete-case exclusion as the recommended default, treat-as-not-met, and stop. A click records the researcher's choice against the reviewed plan and the criterion's coordinates. Replanning applies that policy, then requires separate approval. The edit action remains available for threshold units and criterion-specific wording.

### Changes

- Planner ownership and rejudgment in `planning/requirement_coverage.py` and `planning/question_requirements.py`. Population policy binding in `planning/population_spec.py` and `planning/population_compile.py`.
- Copilot projection, choice, and dispatch in `pi_copilot/{workflow,question_requirement_notes,population_spec_review,plan_decisions,plan_revision_intent,service,tools}.py`, with host-owned persistence in `webserver/study_contexts.py`.
- `screens-guided-pi-question-requirements.js` renders partial scope and missing exposure owners. Lead JS changes needed for these cards are **none**. The existing decision renderer and handlers cover the new payloads. The pilot whitelist is separate.

### Failing first and mutation proof

All new cases failed against the base and passed with the fix. The scratch-copy mutations below each reproduced the indicated failure.

| New regression | Failing first | Product guard removed and failing assertion |
|---|---|---|
| Signed trajectory candidate | Clustering was recorded as a limitation | Signed candidate ownership → expected `covered`. Sole-candidate check → duplicate owner must remain a limitation. |
| Both-exposure coverage | Bound columns did not match the recorded choice | Unique exposure lineage → expected `covered`. Chosen-owner protection → incomplete plan must remain `not_covered`. |
| Metadata candidate with a limitation | Partial flag and revision action absent | Partial-answer projection → missing `notes["partial_answer"]` |
| Direct exposure reply | “Analyse both” did not target the candidate | Explicit reply admission → expected current candidate |
| Bound exposure replan | Plan-only run refused the bound reply | Scoped replan grant → expected admission. Live choice recheck → a changed offer must refuse the replan. |
| Population choice and compile | Card offered only a draft | Policy binding → expected compiled `stop`. Card digest check → stale selection must raise. |
| Population policy write | Generic study edit could create a confirmation | Host-owned confirmation check → generic edit must raise |

### Verification

- Ran the new files `tests/research_agent/planning/test_c71_reviewed_requirement_coverage.py` and `tests/webserver/copilot/test_c71_plan_review_choices.py` on base, branch, and scratch mutations. [Mutation ledger](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_71/mutation-results.tsv)
- Scoped Python checks passed, including static routes, adjacent owner imports, plan-review and requirement tests, architecture policy, module graph, repository hygiene, architecture measures, dependency directions, and kernel identity. The guided, confirmation, and requirement JS contracts passed with registered owner arguments. [Per-file test ledger](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_71/test-results-final.tsv)
- Python commands used `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest <file> --basetemp=$TMPDIR/bt_<n>` one file at a time. Module graph used `-m ""`. JS used `node <file> <owners from tools/run_js_contracts.py>`. Ruff, JS syntax, and `git diff --check` passed.
- Offline archived corpus replay used `tools/replay_manuscript_gates.py --corpus <archived corpus> --scratch "$TMPDIR" --output <private result>` on base and branch, with `--compare` on the branch. No newly blocked manuscripts, no changed blocker reasons, and no decrease in either delivered outcome. Numeric/evidence binding, manuscript integrity, causal claim, label, and source/definition gates were untouched. [Replay comparison](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_71/replay-current.json)
- Artifact reconstruction used saved metadata and the pilot description for the H3 retry copy. Live provider replanning, extraction, and browser pilot execution were outside the offline replay. Batch-wide release verification is separate from this unit's scoped checks. [Rendered card checks](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_71/cards-rendered.json)
