STATUS: DONE

## Changes

- `planning/question_requirements.py` judges recognized survival-design clauses against the signed owner of the plan under review. It records clause evidence and keeps existing approval stops and forward cards for unsupported clauses.
- `planning/requirement_coverage.py` verifies the bound survival suite and projects its time origin, landmark, exposure window, risk-set exclusion, and event and censoring rules. Source-only ICU population clauses require a matching database and a typed cohort producer consumed by the primary analysis.
- `orchestration/progressive_planning.py` and `pipeline.py` pass the typed runtime authority into the planning record so re-review can verify it after plan binding.
- `tests/research_agent/planning/test_s732c25_survival_design_requirements.py` adds synthetic signed binary and continuous cases, recorded review, and negative cases for missing or mismatched authority and populations.

## Failing-first evidence

Before the fix, the compound design failed its coverage assertion, both atomic alignment variants were only attested, and the typed source population was judged uncovered. Every new test case failed at a coverage assertion. The same cases pass after the fix.

## Tests

Each command below used `~/easyicu_dev9/venv311/bin/python -m` and `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`.

```sh
# Before the fix, expected failure
pytest tests/research_agent/planning/test_s732c25_survival_design_requirements.py -q --tb=short -p no:cacheprovider --basetemp=$TMPDIR/bt_251
# After the fix, all passed
pytest tests/research_agent/planning/test_s732c25_survival_design_requirements.py -q --tb=short -p no:cacheprovider --basetemp=$TMPDIR/bt_260
pytest tests/research_agent/planning/test_u37_requirement_judge_and_exposure_choice.py -q --tb=short -p no:cacheprovider --basetemp=$TMPDIR/bt_261
pytest tests/research_agent/planning/test_s732c13_delivery_and_editorial_requirements.py -q --tb=short -p no:cacheprovider --basetemp=$TMPDIR/bt_262
pytest tests/webserver/copilot/test_s732c3_requirement_forward_actions.py -q --tb=short -p no:cacheprovider --basetemp=$TMPDIR/bt_263
pytest tests/research_agent/planning/test_population_requirements.py -q --tb=short -p no:cacheprovider --basetemp=$TMPDIR/bt_264
```

`git diff --check` passed.

## Limits

- A requirement to exclude exposure throughout the period before follow-up remains uncovered when the signed prevalence cutoff precedes the landmark. The suite keeps eligible incident exposures between that cutoff and the landmark.
- The supplied review JSON showed the design omissions and the typed cohort publisher. The reported population omission was reproduced with a synthetic definition because it was absent from the supplied review rows. Verification used planning metadata and synthetic cases.
