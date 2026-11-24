STATUS: DONE

# C130 — Question requirement coverage

## Root cause and history

- The compiled planner facts choose `family_template` and the host records the route in `src/easyicu/research_agent/orchestration/progressive_planning.py:559` and `:620`. The clause judge is in `src/easyicu/research_agent/planning/question_requirements.py:1821`. Any uncovered clause blocks the parent at `:2527`. Review rejudges the saved inputs at `:3515` and `:3671`. The judgement needs no model call.
- The pre-existing compound-clause path credited registered method facts and typed specialist checks. It skipped subject-free report handling when the parent carried concepts, and it had no match for a database scope clause or ordinary registered exposure and outcome roles. Its original implementation is in `a269b303e4d`, already an ancestor of RC3i. The separate UI finding predates the interval as well (`f03943c6950`). Its owner is `src/easyicu/webserver/pi_copilot/plan_decisions.py:2822`, called by `workflow.py:2113` and rendered by `src/easyicu/webserver/static/js/screens-guided-pi-confirmation-data.js:576`.
- Fixed-input replay of the RC3l E3 and H1 archives blocks at `e91fb89b4`, C81 merge `6486f51894f`, C91/C94/C97 merge `9df7dda4524`, and base `941c00217`. The RC3i reader needed the newer `aim_role` field removed from scratch copies. The actual Writer-reaching RC3i E3 record has no compound analysis clauses and clears on both RC3i and the base. Changed model extraction exposed an older host gap. There is no pass-to-block boundary to bisect for the ordinary host judgement.
- In a separate replay with default adoption explicitly enabled, the boundary for E3 is C81 `250d7ca759a`, which introduces `aim_role`, protects primary aims, and changes clause retry feedback. For H1 it is C91/C94/C97 `e04eef02a49`, which protects quoted requirements. Those boundaries explain the fallback behaviour. The archive cannot isolate which prompt or retry change led to the model's new clause breakdown.

## Change

- `question_requirements.py:1365` and `:1851` bind source-only ICU clauses to the verified source and stay key. `requirement_coverage.py:671` accepts the named locked-cohort product with its matching typed identity.
- `question_requirements.py:1706` binds whole exposure and outcome clauses to declared model or runtime roles. `:1751` and `:1861` resolve standard report surfaces through their planned producers, regardless of route or parent concepts. Signed PH policies use the registered diagnostics and alternatives at `requirement_coverage.py:823` and `question_requirements.py:2554`.
- `plan_decisions.py:2822` uses the same source-scope parser for the UI advisory. Different datasets and genuinely absent restrictions remain actionable.

## Verification

- Used `~/easyicu_dev9/venv311/bin/python -m pytest -q <file> --basetemp="$TMPDIR/bt_<n>" --tb=short -p no:cacheprovider` with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`. The new test file failed on all cases in an isolated base checkout and passed on the unit. All tests were run one file per command.
- All same-directory importers and governance checks passed. The [per-file results](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_130/verification.json) also record final-tip rechecks of the survival, delivery, quoted-requirement, and population-advisory tests. Governance covered the architecture policy, module graph (`-m ""`), repository hygiene, architecture measures, dependency directions, and execution kernel identity. Kernel membership is identical to base at 578 paths. `ruff check` passed on all touched Python files.
- Full segmented verification remains the lead's merge-batch gate under S2025. This unit ran the scoped files and left `KNOWN_FAILURES.md` intact.

| Synthetic test in `test_s732c130_bound_question_coverage.py` | Scratch mutation and resulting failing assertion |
| --- | --- |
| Compound primary aim, line 92 | Restored attrition-only source binding, then separately removed registration-based role evidence. Each mutation failed `assert not findings`. |
| Standard survival report, family and outline, line 115 | Removed report-section matching, forced product presence, and removed the standalone PH-policy branch in separate copies. Both parametrizations failed the covered disposition, missing-figure disposition, and PH-owner assertions respectively. |
| Whole clause with unsupported interaction, line 139 | Replaced whole-clause matching with substring matching. The `not_covered` assertion failed. |
| Plan-card dataset scope, line 150 | Removed the bound-dataset filter. The empty-advisory assertion failed. |

## Offline replays

| Archive | Base | Unit tip |
| --- | --- | --- |
| E3 | Question-requirement stop | No question-requirement stop. Source scope and both outcomes resolved. |
| H1 | Question-requirement stop | Standard report and PH-policy requests resolved. One signed timing conflict remains. The plan's prevalence cutoff precedes follow-up, so the plan retains exposures the question asks to exclude. |

- Tip replay used archived context metadata to derive the newly recorded source receipt. The source-only card advisory clears on both reconstructed study bindings. The archive figures above describe planning review, without running a model or a downstream workflow.
- Ran `tools/replay_manuscript_gates.py` and `tools/calibrate_manuscript_replay.py` against the copied corpus with the supplied `--proof-root`, `--explain`, and tip `--compare` to each pre-change replay. Both resolved 20 records rounded to the nearest ten from the `corpus83` manifest. Coverage is limited to attributable archived manuscript inputs. Neither comparison found newly blocked records, new deliveries or drafts, lost deliveries, or a reason change.
- The private [per-record comparison](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_130/artifacts/corpus/record-comparison.json) and [calibrated comparison](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_130/artifacts/corpus/calibration-record-comparison.json) include the before/after counts for `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE`, and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION`. No record increased for any code.
