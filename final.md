STATUS: DONE

Changes: moved the repeated-stay identity tests from
`tests/research_agent/planning/test_plan_scientific_review.py` to
`tests/research_agent/planning/test_plan_scientific_review_repeated_stays.py`;
replaced Node argv execution with `tests.support.node.run_node` in
`tests/webserver/test_editorial_draft_with_open_items_projection.py` and
`tests/webserver/test_layout_only_figure_qa_delivery_projection.py`.
Moved test bodies and both harness programs and assertions are byte-identical.

Failing-first: the baseline governance run failed both
`test_large_test_modules_only_shrink` and `test_node_programs_are_never_passed_through_argv`;
the same governance file passes after the changes.
Collection: before and after rounded counts are both 90; normalized collected test
names match exactly across the original and new module.

Mutation proof (scratch copy only): replaced the collection's
`draftWithOpenItems(latestRun)` authority with `false` in
`src/easyicu/webserver/static/js/screens-guided-pi-run-outcome.js`.
- `test_copilot_ui_run_outcome_card_offers_pdf_bib_for_draft_with_open_items`:
  FAIL at the PDF membership assertion, as required.
- `test_layout_only_figure_qa_failure_delivers_watermarked_draft_pdf_bib_and_researcher_to_complete`:
  FAIL at the PDF membership assertion, as required.

Each file below passed individually with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`
and `~/easyicu_dev9/venv311/bin/python -m pytest FILE -m "" --basetemp=$TMPDIR/bt_check_<unique>`:
- `tests/governance/test_test_organization.py`
- `tests/governance/test_static_architecture_policy.py`
- `tests/governance/test_repository_hygiene.py`
- `tests/governance/test_arch_measure.py`
- `tests/governance/test_research_agent_module_graph.py`
- `tests/webserver/test_editorial_draft_with_open_items_projection.py`
- `tests/webserver/test_layout_only_figure_qa_delivery_projection.py`
- `tests/research_agent/planning/test_plan_scientific_review.py`
- `tests/research_agent/planning/test_plan_scientific_review_repeated_stays.py`
Collection used the same command with `--collect-only -q`, separately per module.
Ruff passed for all changed Python files; `git diff --check` passed.
No product gate or JS file was added; corpus replay and JS contracts were not required.
The full segmented suite was not run under this unit's named-files-only constraint;
the merge batch must satisfy the full-suite/known-failures rule.
