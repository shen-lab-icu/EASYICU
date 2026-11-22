STATUS: DONE

## Changes

- Added `authority/robustness_replay_step_spec.py` as the shared replay validation owner. `planning/requirement_coverage.py` requires it and a valid proposed grid before crediting replay. `execution/runners/deterministic_robustness.py` uses the same predicate and preserves its imports for callers.
- Updated `planning/approval_stops.py` to resolve selected delivery owners through `contracts/product_files.py`.
- Expanded `test_governed_plan_repair.py` and `test_deliverable_acceptance.py` to check exact owners, current-plan coverage and approval. The PDF refusal is exercised with the scientific clause covered.
- Expanded `test_plan_scientific_review.py` to verify exact owners and the blocker for invalid ordered bindings. `test_typed_question_requirement_shadow.py` now checks V1 attestation and host verification directly.
- Regenerated `tools/arch_baselines/research_agent_module_graph.json` for the added authority module and rebound the sorted roster and digest in `benchmarks/figure2_canonical9/figure2_paper_rubric_v4.json`. The graph is acyclic. The generated snapshot captured a pre-existing quote import. Module inventory was the sole changed gate metric.

## Failing-first evidence

The strengthened replay and PDF identity checks failed on the base product at `test_governed_plan_repair.py:393`, `:710` and `:1233`. The base already refused a removed PDF owner and enforced the ordered and atomic cases. Those checks passed on the base and failed under the guard bypasses below. The same focused selections passed on the corrected product after the mutation runs.

## Scratch mutations

- Removing typed replay eligibility, output-kind matching, complete output coverage, grid validation or rejudgment with a retained grid and removed step failed at `test_governed_plan_repair.py:710`.
- Bypassing the selected-PDF stop or accepting an empty owner identity failed at `test_governed_plan_repair.py:1233`. Giving PDF credit to an unrelated step failed at `test_deliverable_acceptance.py:731`.
- Dropping the ordered step's binary owner failed at `test_plan_scientific_review.py:1063`. Ignoring parent wiring or inferring coverage from raw inputs with invalid ordinal coding failed at `:1070`. Removing the incomplete-outcome blocker failed at `:1072`.
- Making an atomic method quote block or appear host-verified failed at `test_typed_question_requirement_shadow.py:160` and `:162`, respectively.

## Test commands and results

Each command ran one pytest file. The scratch wrapper uses a Python socket audit hook and records aggregate status and source coordinates.

```bash
checks="${TMPDIR%/tmp}/checks"
env -u READ_GUARD_LOG -u EASYICU_DATA_PATH -u EASYICU_CORPUS_ROOT \
  PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" PYTHONDONTWRITEBYTECODE=1 \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 C37_RESULT="$checks/$label.status" \
  "$HOME/easyicu_dev9/venv311/bin/python" "$checks/run_pytest.py" "$file" \
  -q --tb=short --show-capture=no -p no:cacheprovider --basetemp="$TMPDIR/bt_$label" "$@"
```

- PASS `tests/research_agent/planning/test_governed_plan_repair.py`
- PASS `tests/research_agent/planning/test_deliverable_acceptance.py`
- PASS `tests/research_agent/planning/test_plan_scientific_review.py`
- PASS `tests/research_agent/planning/test_typed_question_requirement_shadow.py`
- PASS `tests/research_agent/core/test_package_dependency_directions.py`
- PASS `tests/governance/test_arch_measure.py`
- PASS `tests/governance/test_research_agent_module_graph.py`
- PASS `tests/governance/test_figure2_versioned_ci.py`

Base and post-mutation runs appended `-k` for the changed test functions. Scratch `mutation_checks.py` records the exact bypasses and selectors. Verification used synthetic fixtures. All requested checks completed.
