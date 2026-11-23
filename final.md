STATUS: DONE

Case (a). C75 commit `fe0902d00bf` (Fix landmark robustness and data-quality figure labels) first introduced this failure in landmark robustness execution. It reached the lead branch in `00b500d082c` (Merge codex/c75).
The test passed at creation `1c78adf1959`, after producer ordering `18ba66f9e88`, and on the immediate parent `37fda3fdcaa`. It failed on `fe0902d00bf`, `00b500d082c`, RC3 base `e91fb89b427`, and unit base `91d6fb9aac6`, with the same `ValueError: variable display requires one exact context variable` in calls and setup. Historical tests ran in private Git archives.

At base, `test_functional_form_effect_products.py:114` borrowed a progressive-planner context and added only the exposure. Its refit columns had no exact descriptors. C75 calls the bound display loader for each refit target at `landmark_spline_robustness_executor.py:686`. The loader matches the exact column name at `bound_variable_display.py:117`, and rejects missing or duplicate matches at `:119`. A synthetic check resolved separate columns sharing one source concept. Omitting only the refit descriptors from the repaired fixture in scratch reproduced the same error.

Changed `tests/research_agent/authority/test_functional_form_effect_products.py`. It builds a standalone synthetic authority, plan, cohort and matching digest-bound context from the authority's required columns. It retains producer-before-consumer order, the deliberate clock discrepancy, independent and clustered fits, consumed curve/contrast evidence, and STRICT numeric assertions. All cases passed after the fixture repair.

### Verification

Each pytest command used `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python` with one file and `--basetemp="$TMPDIR/bt_<n>"`. The private `c103_pytest.py` wrapper ran pytest and retained only outcomes and failure locations.

- `tests/research_agent/authority/test_functional_form_effect_products.py` — red at base, all passed after.
- `tests/research_agent/authority/test_functional_form_target.py` — passed.
- `tests/research_agent/authority/test_current_case_scientific_runtime_authority.py` — passed.
- `tests/research_agent/reporting/test_manuscript_quality.py` — passed.
- `tests/research_agent/reporting/test_post_binding_writer_recovery.py` — passed.
- `tests/research_agent/core/test_package_dependency_directions.py` — passed.
- `tests/governance/test_static_architecture_policy.py` — passed.
- `~/easyicu_dev9/venv311/bin/ruff check --no-cache --output-format json src tests` and `git diff --check` — passed.

### S2015 mutation proof

Every repaired test case failed in scratch at the named assertion after product mutation. Lines refer to the edited test file. Each parameter listed in a row failed individually.

| Test or parameters | Product check removed or behavior replaced | Failing assertion |
| --- | --- | --- |
| `test_binding_orders_covariate_effect_producer_before_robustness_consumer` | Removed producer reordering and the ordering rejection | Producer index precedes consumer, line 238 |
| `test_full_plan_to_native_effects_robustness_claims_and_strict_numbers` | Dropped returned STRICT numeric bindings. Separately removed humanization of the target in claim scope | Source-bound numeric value, line 309. Reader estimand, line 299 |
| `test_full_curve_matches_independent_truncated_power_basis` (both targets and both covariance modes) | Ignored reviewed target knots in the refit | Independent exposure curve and interval equality, line 366 |
| `test_wrong_scientific_identity_never_becomes_robustness` for `status`, both `analysis_role` cases, `independent_refit` | Removed the effect receipt's literal constraints | Expected `ValueError`, line 384 |
| Same test for `step_id`, `spec_id`, `exposure`, `outcome_time_column`, `observation_duration_column`, `landmark_hours`, `runtime_projection_sha256`, `execution_contract_sha256`, and `protocol_content_sha256` | Removed scope equality and effect-row exposure equality | Expected `ValueError`, line 384 |
| Same test for `n`, `events`, `cluster_count`, `reference`, `primary_exposure_nonlinearity_p_value` | Removed parent population and probability agreement, event bounds, cluster agreement and sealed reference agreement | Expected `ValueError`, line 384 |
| `test_incomplete_or_forged_effect_products_fail_closed` for `fit_only`, `missing_point`, `partial_curve`, `ci`, `coordinate`, `vector`, `different_parent`, `mixed_receipt` | Removed the curve receipt requirement, completeness, grid and pair agreement, OR/CI and contrast-vector validation, and primary and paired receipt agreement | Expected `ValueError`, line 410 |
| `test_incomplete_approved_plan_requires_revision` for `old_single_output`, `missing_curve_edge`, `producer_after_consumer` | Removed output, edge and ordering closure | Expected `ValueError`, line 423 |
| `test_alternate_claims_cannot_lose_their_curve_or_become_primary` | Removed consumed curve validation. Separately removed primary-only identity and contrast-group coherence | Expected `ValueError` at lines 430 and 434, respectively |
| `test_invalid_refit_never_writes_success_products` for `wrong_parent_effect`, `missing_lineage`, `nonconverged` | Removed parent-effect reproduction, exact input lineage and fit convergence checks | Expected `ValueError`, line 456 |

The kernel manifest matches the base and the expected membership. The diff is fixture-only, so S2023 corpus replay was not triggered. The full segmented suite remains a merge-batch check under S2025.
