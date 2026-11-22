STATUS: DONE

## Changes

- `reporting/manuscript_tables.py` labels the grouped source cohort and reports the complete-case model denominator separately. The signed population receipt and the shared planned input establish the distinction. Unexplained denominator mismatches still block projection.
- `planning/figure_plan_shaping.py` and `execution/runners/cohort_flow_figure_executor.py` bind and render the primary model's recorded selection stages, including landmark eligibility, valid exposure and complete cases. The broader attrition ledger remains available as a table.
- `execution/runners/robustness_figure_executor.py`, `reporting/manuscript_surface.py`, `reporting/manuscript_quality.py` and `reporting/manuscript_labels.py` revise sensitivity wording, detect leaked terms in reader prose and displays, and deduplicate identical contrast sentences in the main text.
- `reporting/cohort_and_diagnostic_facts.py` projects verified nested-model statistics, degrees of freedom and p values for the primary and independent sensitivity comparisons. Missing statistics are disclosed.
- `authority/landmark_manuscript_methods.py`, `authority/manuscript_method_facts.py`, `authority/manuscript_claim_policy.py` and `reporting/manuscript_method_facts.py` place source-bound landmark eligibility, exclusions and follow-up in Methods.
- `authority/numeric_claim_identity.py` and `reporting/manuscript_post.py` bind short diagnostic and typed Methods values in STRICT mode. `reporting/write_phase.py` keeps the entry point under its length limit.
- Added `tests/research_agent/reporting/test_association_manuscript_reporting_contract.py` and refreshed `tools/arch_baselines/research_agent_module_graph.json` for the added leaf and its imports.

## Verification

- Failing first. `c27_before.log` records 10 failures in the new synthetic contract file before the fixes.
- Test command used for both passes. Before used `bt_1` with `--tb=no`. Final verification used `bt_9` with `--tb=short`.
  ```bash
  PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest tests/research_agent/reporting/test_association_manuscript_reporting_contract.py -q --tb=short --basetemp="$TMPDIR/bt_9"
  ```
- Final result. 10 passed, including STRICT binding of the landmark hour and the comparison statistics.
- `python3 tools/research_agent_module_graph.py --diff tools/arch_baselines/research_agent_module_graph.json` passed after `--emit`. The graph has 0 cyclic modules.
- `git diff --check` passed. The `run_write_phase` function went from 301 to 299 lines.
- `python3 tools/arch_measure.py --diff tools/arch_baselines/execution_phase.json` still flags five pre-existing LOC regressions. Each flagged source file matches the base. The LOC baseline was kept as supplied.

## Limits

- The reviewed artifacts are an aggregate snapshot without the registered run evidence directory. Verification used synthetic registered evidence.
- The reviewed landmark used hospital observation. The Methods projection says patients were alive and under hospital observation at the landmark, with follow-up through hospital discharge or in-hospital death. ICU-based eligibility wording is used when the typed rule specifies ICU observation duration.
