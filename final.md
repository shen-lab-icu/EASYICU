STATUS: STOP existing figure-suite failures on the unit base

Changes:
- `src/easyicu/research_agent/figures/display_labels.py` and `src/easyicu/research_agent/reporting/manuscript_labels.py`: preserve supplied English figure descriptions and labels before registry fallback.
- `src/easyicu/research_agent/figures/distribution_availability.py`: project internal availability states to reader wording.
- `src/easyicu/research_agent/figures/skill.py`: keep the reconstructed-interval note readable in exports.
- `src/easyicu/research_agent/execution/runners/missingness_measurement_figure_executor.py`: reserve enough tick-label space to avoid unnecessary wrapping.
- `tests/research_agent/figures/test_c30_reader_label_precedence.py`: synthetic precedence regressions.

Failing-first evidence: each new test failed against the untouched unit base and passed after the changes. The named robustness and distribution preflight cases both failed on pre-C23 commit `860c31caf`: the former wrapped its reconstructed-interval note; the latter printed an internal status in the plot. The named measurement label case also failed there because layout split the label. These failures predate C23.

Verification (all pytest calls use `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`, `~/easyicu_dev9/venv311/bin/python -m pytest`, and a private `--basetemp`):
- `tests/research_agent/figures/test_c30_reader_label_precedence.py`: FAIL before, PASS after.
- `tests/research_agent/reporting/test_c23_paper_language_concept_labels.py`: PASS.
- Each `tests/research_agent/figures/test_*.py` was run separately using the private `run_figure_tests.py` driver. The named regression files passed. The initial availability-layout failure passed on rerun after the wording fix.
- The full run still has pre-existing failures in `test_cohort_flow_figure_executor.py::test_landmark_flow_stops_at_eligibility_without_bound_analysis_selection` and `test_robustness_figure_executor.py::test_the_specification_table_states_its_own_reader_legend`; each was reproduced from an untouched unit-base archive. The former passes at pre-C23 base. These unrelated behaviors were not changed.
- `PYTHONPATH=$PWD/src:$PWD python3 tools/research_agent_module_graph.py --diff tools/arch_baselines/research_agent_module_graph.json`: PASS.
- `git diff --check`: PASS.

Could not make the entire figure suite green without changing the unrelated existing cohort-flow and robustness-legend behavior outside this unit's scope. No network or push was used.
