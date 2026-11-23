STATUS: DONE

## Changes

- Added `tests/research_agent/reporting/test_c115_executed_landmark_surfaces.py`. One synthetic spline run supplies the registered Methods fact, the digest-bound flow CSV consumed by the production figure renderer, and the emitted sensitivity CSV header.
- The same receipt supplies the denominator for both attrition clauses. STRICT binding checks each printed numerator and denominator against its receipt field and the registered summary. Equal synthetic numerator counts exercise field disambiguation.
- The production spline authority fixes the landmark at 24 hours (`src/easyicu/research_agent/authority/current_case_scientific_runtime.py:1401`). The test uses a digest-validated subtype that varies only the landmark constraint so it can execute at 30 hours on the hospital observation clock.
- The diff is limited to the new test and this report. Offline corpus replay applies to product gate changes.

## Failing-first mutation proof

Each run used the new test file and a separate private copy of the base source. The mutated sources stayed in scratch.

| Mutation | Failing assertion in the new test | Result |
| --- | --- | --- |
| Methods eligibility received a hard-coded hour in place of the receipt hour | Line 96, Methods eligibility must match the executed predicate | FAIL |
| Figure caption received a hard-coded hour in place of the flow-table hour | Line 116, Figure caption eligibility must match the executed predicate | FAIL |
| Sensitivity header received a hard-coded hour in place of the runner's hour | Line 120, Sensitivity header must match the executed predicate | FAIL |
| Attrition prose omitted the short-observation denominator | Line 133, short_observation_n must state its source denominator | FAIL |

## Tests on unmodified product code

Each invocation used the required Python and `PYTHONPATH`. Only test outcomes and the expected mutation diagnostics were logged.

```bash
PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest tests/research_agent/reporting/test_c115_executed_landmark_surfaces.py -q --tb=short --show-capture=no -p no:cacheprovider --basetemp=$TMPDIR/bt_c115_new
PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest tests/research_agent/reporting/test_c109_landmark_population_reporting.py -q --tb=short --show-capture=no -p no:cacheprovider --basetemp=$TMPDIR/bt_c115_c109
```

Both files passed. Private outcomes are in `$TMPDIR/c115-*.log`. Full segmented-suite verification is part of the merge batch.
