STATUS: DONE

## Changes

- `src/easyicu/research_agent/reporting/write_phase.py` gives the Critic the bound scientific draft before emitting the typed demo-source metadata. The reader draft retains the source statements. The Critic's sentence checks and STRICT binding run as before.
- `src/easyicu/research_agent/reporting/prediction_report_facts.py` admits current, digest-verified calibration, internal-validation, and decision-curve tables for their typed plan roles. The host restores the corresponding Results headings and evidence-bound summaries. Plans without a secondary role already omit the secondary requirement.
- `src/easyicu/research_agent/reporting/descriptive_report_facts.py` carries the registered exposure distribution into Results when interval claims independently supply the outcome risks. The artifact's coverage finding concerned the exposure distribution. The repair had compiled the fact, but no successful Writer token carried it into Results.
- `tests/research_agent/reporting/test_plan_owned_manuscript_results.py` covers the Critic projection, prediction plans with and without secondary analyses, sensitivity placement, unavailable prediction evidence, STRICT rejection of a changed value, and descriptive coverage without a Writer token.

## Failing first

The new test file failed on the base. The Critic flagged the projected demo source, the prediction Results omitted the secondary heading and facts, and the coverage check reported the missing exposure distribution. The same file passes after the changes.

## Tests

```bash
export PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD
py=$HOME/easyicu_dev9/venv311/bin/python
"$py" -m pytest tests/research_agent/reporting/test_plan_owned_manuscript_results.py -q -p no:cacheprovider --basetemp="$TMPDIR/bt_14" --tb=short
"$py" -m pytest tests/research_agent/reporting/test_plan_owned_manuscript_results.py -q -p no:cacheprovider --basetemp="$TMPDIR/bt_11" --tb=short
"$py" -m pytest tests/governance/test_arch_measure.py -q -p no:cacheprovider --basetemp="$TMPDIR/bt_12" --tb=short
"$py" -m pytest tests/governance/test_research_agent_module_graph.py -q -p no:cacheprovider --basetemp="$TMPDIR/bt_13" --tb=short -m ''
"$py" -m pytest tests/research_agent/reporting/test_prediction_manuscript_reporting.py -q -p no:cacheprovider --basetemp="$TMPDIR/bt_15" --tb=short
"$py" -m pytest tests/research_agent/reporting/test_registered_demo_manuscript_source.py -q -p no:cacheprovider --basetemp="$TMPDIR/bt_16" --tb=short
"$py" -m pytest tests/research_agent/reporting/test_descriptive_question_coverage.py -q -p no:cacheprovider --basetemp="$TMPDIR/bt_8" --tb=short
"$py" -m pytest tests/research_agent/reporting/test_descriptive_question_coverage.py -q -p no:cacheprovider --basetemp="$TMPDIR/bt_10" --tb=short
```

The failing-first run used `bt_14`. The patched regression file, both governance files including the production cycle check, and the prediction and demo-source companions passed. The descriptive companion hit the same existing `SimpleNamespace.table_one_spec` fixture error on the patch and on the base (`bt_10`).

## Verification limits

- The supplied prediction artifacts include the typed steps and evidence registrations. Their registered table files were unavailable for a report replay. Verification used synthetic aggregate tables.
- The existing scorer core files changed. The lead needs to refresh the tracked scorer digest during integration. This unit leaves `benchmarks/**` untouched as required.
