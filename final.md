STATUS: DONE

# C136 — Registered inputs for question coverage

## Root cause and fix

- At base `924eb8a33`, C130's `planning/question_requirements.py:1815–1816` classifies abbreviations and matches concepts against the diagnostic quote alone. The predicate `any(local.find(column) or local.find(column.replace("_", " ")) for column in columns)` drops an exposure named earlier in the question. The atomic call at `:2555` reaches this filter, so `planning/requirement_coverage.py:844` receives an empty input constraint and credits the diagnostic products.
- `src/easyicu/research_agent/planning/question_requirements.py:2598` now preserves atomic diagnostic input groups and resolves statistical aliases using the whole question. The diagnostic producer must register each group through its inputs or an analysis role (`:1833–1834`). Output-only report and delivery checks require registration of attached measured concepts named in the question. The compound judge scopes dataset identity to the source clause. C130's bound cohort, typed outcome and exposure roles, and default report sections passed their existing tests. The reader's lightweight plan records retain input-based coverage at `:1709`.
- `tests/research_agent/planning/test_s732c136_named_diagnostic_input.py` adds the synthetic `marker_q` regression. The same diagnostic products yield `not_covered` without the input and `covered` with it.

## Failing-first and mutation proof

The scratch mutation removed whole-question input inheritance from the atomic diagnostic and restored the quote-only filter. Both failures were assertion mismatches with actual `covered` and expected `not_covered`.

| Test | Base | Fixed | Scratch mutation | Failing assertion |
| --- | --- | --- | --- | --- |
| `test_diagnostic_outputs_do_not_replace_the_named_exposure` | Fail | Pass | Fail | `test_s732c136_named_diagnostic_input.py:44` `assert disposition(plan) == "not_covered"` |
| `test_ph_diagnostic_on_a_named_lab_exposure_still_requires_that_input` | Fail | Pass | Fail | `test_c12_question_abbreviations.py:147` `assert absent.disposition == "not_covered"` |

## Verification

- Ran one file per command with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD` and `~/easyicu_dev9/venv311/bin/python -m pytest -q <file> --basetemp="$TMPDIR/bt_<n>" --tb=no -p no:cacheprovider --show-capture=no -rN`. The full c12 and C130 files, all test files importing `question_requirements`, `requirement_coverage`, or `plan_decisions`, and the governance checks passed. The module graph used `-m ""`. The sweep found a reader regression caused by requiring model-roster fields on lightweight records. The reader file, both owner files, the new regression, and governance passed on the final source after the compatibility fix. [Complete file list and results](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_136/test-results-latest.tsv)
- Governance covered static architecture policy, module graph, repository hygiene, architecture measures, dependency directions, and execution kernel identity. Kernel membership matched the base path for path at 578. Ruff passed for both touched Python files.
- Full segmented verification remains the S2025 merge-batch gate.

## Offline corpus replay

Used `tools/replay_manuscript_gates.py` and `tools/calibrate_manuscript_replay.py` with the `corpus83` manifest copied to `artifacts/corpus/corpus.json`, the supplied `--proof-root`, `--explain`, and `--compare` against each pre-change replay.

| Replay | Resolved records, rounded | Newly blocked | Reason changes | New passes or drafts | Lost deliveries |
| --- | --- | --- | --- | --- | --- |
| Manuscript gates | 20 | None | None | None | None |
| Producing-tip calibrated | 20 | None | None | None | None |

- Coverage is limited to attributable archived manuscripts and available proof bundles. `replay_llm_call_required` is a replay limit.
- Each record's outcome and before/after counts are in the private comparisons for `MANUSCRIPT_REGISTERED_LABEL_LEAK`, `MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE`, `MANUSCRIPT_UNVERIFIED_EVIDENCE`, and `MANUSCRIPT_METHOD_RECORD_CONTRADICTION`. No record increased for any monitored reason. [Replay comparison](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_136/artifacts/corpus/replay-record-comparison.json) · [Calibrated comparison](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_136/artifacts/corpus/calibration-record-comparison.json)
