STATUS: DONE

## Changes

All production changes are under `src/easyicu/research_agent/reporting/`.

- `prediction_report_facts.py`, `descriptive_report_facts.py`, `manuscript_sections.py`, and `manuscript_host_convergence.py` place the registered held-out AUROC and interval, validation outcome frequency, and a cohort-scoped interpretation in the Abstract. Results also carry registered repeated-split variation and complete-case estimates or non-estimability. The Abstract completeness check runs after binding.
- `prediction_manuscript_methods.py`, `manuscript_definition_numerics.py`, `write_phase.py`, and `registered_report_inputs.py` project cohort predicates and their complete time windows, explain early discharges and deaths, and state the executed predictor roster, grouped split, missing-data strategy, and fitted-model availability. Definition numbers require the exact registered sentence and citation in the cohort subsection.
- `manuscript_quality.py` and `manuscript_finding_classes.py` detect admission-time prediction claims that contradict the landmark and Discussion interpretations that lack a complete-case result.
- `manuscript_tables.py` adds registered units, death-group labels, and the SMD expansion. `manuscript_figures.py` uses registered panel titles or roles for figures lacking explanatory legends and retains the review finding.
- `manuscript_surface.py`, `manuscript_draft_delivery.py`, and `latex.py` render unnumbered completion notes and hide internal codes and bracketed completion markers in reader outputs. Audit receipts retain their codes.
- Added `tests/research_agent/reporting/test_prediction_manuscript_reporting.py`. Existing tests and assertions were left intact.

## Verification

Each row is a separate command with the following options. Test filenames below are relative to `tests/research_agent/reporting/`.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" \
  "$HOME/easyicu_dev9/venv311/bin/python" -m pytest \
  "tests/research_agent/reporting/$file" --basetemp="$TMPDIR/$base" \
  -p no:cacheprovider --tb=line -q
```

| Test file | Base temp | Result |
| --- | --- | --- |
| test_prediction_manuscript_reporting.py | bt_21_40 | Every regression failed against the base code |
| test_prediction_manuscript_reporting.py | bt_21_41 | Every regression passed with the fix |
| test_manuscript_editorial_draft_delivery.py | bt_21_30 | Passed |
| test_manuscript_required_section_refill.py | bt_21_31 | Passed |
| test_manuscript_quality.py | bt_21_32 | Passed |
| test_manuscript_tables.py | bt_21_33 | Passed |
| test_manuscript_figures.py | bt_21_34 | Passed |
| test_manuscript_sections.py | bt_21_35 | Passed |
| test_manuscript_definition_numerics.py | bt_21_45 | Passed |
| test_a_prediction_comparison_is_reported_from_its_verified_table.py | bt_21_46 | Passed |
| test_u31_manuscript_host_convergence.py | bt_21_47 | Passed |

Base failures showed the missing Abstract requirement, validation and sensitivity facts, cross-reference finding, and Methods projector. The base reader also showed the completion marker, generic caption, and raw death-group codes. The fixed regressions exercise strict binding of synthetic Abstract, Results, and Methods values.

## Scope limits

- In `src/easyicu/research_agent/execution/runners/cohort_flow_figure_executor.py:395` and `src/easyicu/research_agent/execution/runners/cohort_flow_figure_executor.py:497`, the existing image labels print only the raw concept, operator, and value. The manuscript Methods now carries the full conditions. Changing labels inside generated images belongs to that executor.
- The static executor registers scores and performance at `src/easyicu/research_agent/execution/runners/prediction_model_executor.py:943`. It exports no fitted coefficient artifact there. Its preparation-based complete-case result at `src/easyicu/research_agent/execution/runners/prediction_model_executor.py:1676` supplies a point estimate. Reporting uses an interval when the registered refit supplies one.
- Subgroup execution currently declares point estimates only in `src/easyicu/research_agent/contracts/prediction_subgroup.py:86`. The manuscript reports outcome-stratified patient-bootstrap intervals when the validation output registers them.
- The supplied archive contained the rendered draft and aggregate preview, but lacked the registered performance CSV bytes needed to regenerate the draft under STRICT binding. The alternate failure archive was absent.
- The initial caption inspection surfaced an unrounded aggregate from the supplied PDF source. Subsequent artifact checks emitted only structural information. No patient-level files were opened.
