STATUS: STOP sealed schema LOC and resource snapshot drift

`orchestration/reviewed_requirements.py:61` routes the named propensity plan under the same authority conditions. `orchestration/reviewed_requirements.py:79` binds the approved CCW receipt at the existing fresh-plan stage (`pipeline.py:2776`). `pipeline.py:413` uses its existing reviewed-requirements dependency for both. `test_reviewed_plan_dependency_boundary.py:18` guards that owner boundary.

### Architecture

`tools/arch_measure.py:482` counts direct import paths. At `tools/arch_measure.py:552`, LOC is the gated file metric. The checked-in baseline was left intact.

| File | Checked-in edge count | Parent `cfed16f6c` | Candidate `8500cdfc7` | Refactor |
|---|---:|---:|---:|---:|
| `pipeline.py` | 142 | 144 | 146 | 144 |
| `execution/phase.py` | 103 | 107 | 107 | 107 |
| `execution/phase_support.py` | 61 | 64 | 64 | 64 |
| `execution/run_coordination.py` | 2 | 6 | 6 | 6 |
| `reporting/publication_bundles.py` | 9 | 10 | 10 | 10 |

`tools/arch_measure.py --diff tools/arch_baselines/execution_phase.json` passed on the parent. On the candidate and refactor its sole gated regression was `schema.py` LOC, 3181 → 3185, from the sealed receipt at `schema.py:2271`. The refactor restores the parent edge counts. The resolved module graph proves identical pipeline reachability and one fewer edge overall. The parent’s informational overages still exceed the historical display values.

### Resource snapshot and Figure 2

`tools/research_agent_resource_baseline.py --diff tools/arch_baselines/research_agent_resource_context.current.json` printed `FAIL: research-agent resource/context baseline drifted`. The schema control kept the parent method-suite declaration and isolated `schema.py` identity drift with identical prompts. The actual C156 tip also changes `analysis_method_suite.py:506`. One planner fixture grows from 55587 to 55671 bytes without resources and from 60028 to 60112 with resources. Maxima stay at 59074 and 63482 bytes, respectively. The snapshot and sealed schema were left intact.

The Figure 2 v4 scorer-core roster adds or removes no members relative to `cfed16f6c`. Both v4 test files remain red on the C163 roster issue. Execution kernel membership is identical at 578 files.

### Tests and mutation proofs

Pytest used `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest <file> -q --basetemp=$TMPDIR/bt_<n>`, with `-m ""` for the module graph. The command logs and per-file results are in `$TMPDIR/scoped-test-ledger.log`, `$TMPDIR/adjacent-test-ledger.log`, and `$TMPDIR/test-logs/`.

The new boundary test failed on `8500cdfc7` and passed on the refactor. All named propensity cases failed on `cfed16f6c` and passed on the refactor. Typed clarification, the target-trial card and forward tests, real-run authority, module graph, dependency directions, kernel identity, static architecture policy, and repository hygiene passed. Ruff and both JS contracts passed. The planner population, deliverable acceptance, and source substitution files passed on retry with one BLAS thread. The architecture and resource tests still fail on the blockers above. The full segmented suite remains at merge-batch scope.

| Test | Scratch mutation | Observed failure |
|---|---|---|
| `test_stated_propensity_primary_executes[IPTW]` | Apply unit weights | SMD improvement assertion (line 113) |
| `test_stated_propensity_primary_executes[PSM]` | Include unmatched units in post-match balance | SMD improvement assertion (line 113) |
| `test_approved_ccw_receipt_is_bound_to_the_plan` | Drop binding of the confirmed receipt | Serialized basis assertion (line 166) |
| Same CCW test | Skip comparing the compiled trial digest | Mismatched receipt absence assertion (line 170) |
| `test_unsupported_propensity_coordinates_offer_ccw_with_reason` | Drop the typed reason | `post_baseline_strategy` assertion (line 177) |
| `test_pipeline_routes_reviewed_methods_through_orchestration` | Restore each direct pipeline import independently | Forbidden direct edge assertion in both cases (line 18) |

The scratch proof commands and assertions are recorded in `$TMPDIR/mutation-ledger.log` and `$TMPDIR/boundary-mutation-ledger.log`.

### Offline manuscript replay

`tools/calibrate_manuscript_replay.py --corpus "$TMPDIR/artifacts/corpus/corpus.json" --proof-root "$HOME/workspace/claude-ws/_data/v6_97f508c6/s732h2/tmp_c50cal/proofs" --scratch <private> --explain --diagnostics <private-json> --output <private-json>` invoked `tools/replay_manuscript_gates.py` offline. The refactor run used `--compare "$TMPDIR/corpus-before.json"`.

| Comparison | Result |
|---|---|
| Coverage | About 20 of about 80 records resolved from local archives. `replay_llm_call_required` is a replay limit. |
| Newly blocked | None |
| Newly passed or watermarked drafts | None. Dispositions match for every resolved record. |
| Registered label leak, primary-result coverage incomplete, unverified evidence, and method-record contradiction | Each code's count is unchanged on every resolved record. |

Privacy-filtered per-record counts for `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE`, and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION` are in `$TMPDIR/corpus-per-record-redacted.json`. Counts below 10 are suppressed.
