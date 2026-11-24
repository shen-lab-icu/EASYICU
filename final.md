STATUS: STOP guarded multitable check fails in the unit worktree

## Owner and cause

- The draft card is owned by `src/easyicu/webserver/static/js/screens-guided-pi-data-consent.js:138`, with the original copy at line 170. `cf21734c85b` introduced draft-first routing and the advisory reply hint.
- The browser's legacy offer inferred the database from the first visible user message in `src/easyicu/webserver/static/js/screens-guided-pi-host-jobs.js:400`, using a bounded choice label from `src/easyicu/webserver/static/js/screens-guided-pi-next-actions.js:24`. The host already recognized database names in `src/easyicu/webserver/pi_copilot/turn_authority.py:262`, and message preparation returned no source for text without a path in `src/easyicu/webserver/pi_copilot/message_input.py:42`. Named registration never reached source binding before the draft route.
- Study setup and exact source binding belong to `src/easyicu/webserver/pi_copilot/registered_source_offer.py:84`, which calls the StudyContext update owner at line 150. Session confirmation and continuation belong to `src/easyicu/webserver/pi_copilot/service.py:2274` and line 3248.
- Pilot registry metadata confirms the named family has a saved registration. I could not match the stopped turn to a retained transcript in the supplied pilot window, so I could not verify the exact browser state of that turn. The archive check used only question identification and source names and IDs, with no restricted cohort reads.

## Change

- `service.py`, `sources.py`, `turn_authority.py`, `source_recommendation.py`, `registered_source_offer.py`, `contracts.py` and `tools.py` resolve names and aliases against validated saved registrations. A unique source uses the same binding and planning transition as the source card. The session records `resolved_from_question`. Multiple matches require an exact typed choice, and an empty match keeps the draft.
- `screens-guided-pi-data-consent.js`, `screens-guided-pi-session-view.js`, `main.mjs` and `post-tool-finalization.mjs` present those host states and preserve the opening question in the conversation. Product commits `36ec72c522e` and `d74bbf32068`.

## Failing first and scratch mutations

All cases in `tests/webserver/copilot/test_prompt_registered_source_resolution.py` failed on the base and passed on the final product tip.

| Case | Guard removed in scratch | Failing assertion |
|---|---|---|
| Named registered export reaches planning | Admitted-turn question-source resolution | Confirmation mode must equal `resolved_from_question` |
| Unregistered name keeps draft | Admitted-turn resolution and, separately, saved-registration-only lookup | The authoritative match list must be empty |
| Unnamed source keeps draft | Admitted-turn question-source resolution | The authoritative match list must be empty |
| Ambiguous registered family offers typed choices | Admitted-turn resolution and, separately, pending-source model-tool binding block | The typed choice set must include both matches. The model-side bind must return `pi_session_data_source_confirmation_required`. |

## Segmented checks

- Command per Python file `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=short --basetemp=$TMPDIR/bt_<n> <file>`. The module-graph segment also used `-m ""`.
- Static architecture, module graph, repository hygiene, architecture measures, package dependency directions and execution kernel identity passed. Ruff on touched Python files, both changed sidecar syntax checks and the adjacent JS source-card segments passed.
- Per-file Copilot and source-registry results are in `$TMPDIR/c135-segmented*.tsv`. The legacy authorization and discussion-receipt regressions cleared after the compatibility fixes. FIFO, gateway, metadata-outline and slow ASGI smoke checks passed on rerun.

- `tests/webserver/test_multitable_guarded_process.py:120` consistently failed in the unit worktree with `guarded_preparation_failed`. The full file passed on both base and final tip in detached private worktrees, and the same approved synthetic projection completed directly in both locations. The unit-worktree failure is unlisted in `KNOWN_FAILURES.md`, so merge validation is blocked.
- Sidecar tests requiring pinned Node dependencies skipped where those dependencies were unavailable. The source-card tests ran with Node. The full merge-batch suite remains outside this unit's test scope.

## Offline replay

- `tools/calibrate_manuscript_replay.py --corpus artifacts/corpus/corpus.json --proof-root <tmp_c50cal/proofs> --scratch "$TMPDIR" --explain --diagnostics <private-json> --output <private-json>` used the existing gate replay. The product pass supplied `--compare` with this unit's base replay. The final tip also matched on a direct `tools/replay_manuscript_gates.py --compare --explain` run.
- About 20 resolvable of about 80 input records, rounded to tens. The replay selects attributable passes and expected draft deliveries from the corpus in `tools/replay_manuscript_gates.py:1497`. Base and product coverage matched.
- Per-record outcomes matched, with no new blocks or transitions into passed or watermarked draft. Delivery totals matched.

| Reason | Per-record base → product |
|---|---|
| MANUSCRIPT_REGISTERED_LABEL_LEAK | Unchanged |
| MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE | Unchanged |
| MANUSCRIPT_UNVERIFIED_EVIDENCE | Unchanged |
| MANUSCRIPT_METHOD_RECORD_CONTRADICTION | Unchanged |

Per-record counts are in the private `$TMPDIR/c135-replay-delta.json`. The manuscript replay treats `replay_llm_call_required` as a coverage limit.
