STATUS: DONE

## Cause and decision

- Product defect introduced by `a7dc7bc17` (Consolidate draft review and retain integrity vetoes). At that revision, `src/easyicu/research_agent/execution/step_candidate_recovery.py:262` starts rejecting exact repeats after restoring the capsule parent. Its generic error bypassed the runtime loop's semantic no-op retry branch, which matched only its own error text.
- The synthetic regression passed at parent `6525b0f90` and failed at `a7dc7bc17` and base `30990aa4b`. The failure was the logical-repair attempt assertion at `tests/research_agent/providers/test_deferred_llm_audit_and_runtime_repair.py:618`. The existing retry and no-reexecution assertions express the intended contract.

## Changes

- `src/easyicu/research_agent/execution/step_candidate_recovery.py:272` raises a typed error after the existing exact-repeat checkpoint rejection.
- `src/easyicu/research_agent/execution/candidate_loop.py:2688` routes that error and AST-equivalent repairs through the existing bounded retry. The failed code stays out of the runner, and an exhausted retry stays `repair_failed`.
- Both edited modules are outside the execution kernel. Its membership and source digest match the base. Import cycle components match the base. The change restores runtime retry routing, so S2023 manuscript corpus replay does not apply.

## Failing first and mutation proof

| Test | Failing first | Fixed | Scratch mutation and failing assertion |
|---|---|---|---|
| `test_noop_runtime_repair_is_retried_without_reexecution` | Failed at the origin and base | Passed | Forced `is_noop_repair` to false in the runtime retry branch. Failed at `test_deferred_llm_audit_and_runtime_repair.py:618` on `assert record["step_llm_repair_attempts"] == 2`. |

## Commands and results

Pytest used `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider --tb=line --show-capture=no --basetemp="$TMPDIR/bt_<tag>" <file-or-node>` for each entry separately. Historical and mutation commands ran the named node in scratch snapshots. The base run used the whole target file and default marker selection.

- Passed in `tests/governance/` — `test_static_architecture_policy.py`, `test_research_agent_module_graph.py` (`-m ""`), `test_repository_hygiene.py`, `test_arch_measure.py`.
- Passed in `tests/research_agent/authority/` — `test_execution_kernel_identity.py`, `test_host_writes_the_receipt_before_the_gate_demands_it.py`, `test_plausibility_receipt_gate.py`, `test_step_attempt_authority.py`, `test_the_host_files_the_receipt_the_agent_could_not.py`, `test_typed_binding_authority.py`.
- Passed in `tests/research_agent/core/` — `test_a_declared_list_is_not_frame_order.py`, `test_candidate_loop_decomposition.py`, `test_descriptive_input_repair_contract.py`, `test_package_dependency_directions.py`, `test_step_executor.py`, `test_step_worker_state.py`.
- Passed in `tests/research_agent/execution/` — `test_a_standard_executor_names_its_stop.py`, `test_deterministic_repair_attempt_record.py`, `test_host_execution_policy.py`, `test_recovery_preserves_hard_stop.py`, `test_repair_coordination.py`, `test_repair_registry.py`, `test_repair_unchanged_candidate.py`, `test_resolved_input_manifest_runtime_repair.py`, `test_runtime_coordinate_repairs.py`, `test_step_execution_cohort_routing.py`.
- Passed in `tests/research_agent/figures/` — `test_publication_figure_receipt_policy.py`.
- Passed in `tests/research_agent/gates/` — `test_execution_phase_contract.py`, `test_gate_evaluator_contract.py`, `test_ordered_stratified_contract.py`, `test_the_last_gate_is_never_starved_by_an_earlier_one.py`.
- Passed in `tests/research_agent/integration/` — `test_anti_pipeline_robustness.py`, `test_resume_revalidation.py`.
- Passed in `tests/research_agent/planning/` — `test_optional_rendering_steps.py`.
- Passed in `tests/research_agent/providers/` — `test_deferred_llm_audit_and_runtime_repair.py` (`-m ""`), `test_failed_attempt_transport_time.py`, `test_primary_model_contract.py`, `test_provider_budget.py`, `test_provider_budget_runtime.py`, `test_provider_hard_stop.py`, `test_provider_ledger_require_existing.py`, `test_value_privacy_and_provider_boundaries.py`.
- `ruff check --no-cache` on both edited modules passed. The production module-graph diff against its checked-in baseline passed. `git diff --check` passed and `git diff --name-only 30990aa4b` showed only the edited modules and this report.
- Corpus-dependent tests in the authority and gate files were skipped in the synthetic environment. Full segmented suite verification remains batch-level.
