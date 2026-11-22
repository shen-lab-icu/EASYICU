STATUS: DONE

## Changes

- `manuscript_post.py` checks explicit prediction metric citations against current, digest-verified numeric claims. A unique owner that matches the printed precision replaces the token and creates `evidence_token_rebound_to_registered_source`. Ambiguous and unsupported attributions that could otherwise bind are blocked. Untraceable literals still go through the existing STRICT filter and its audit.
- `write_phase.py` runs the repair before evidence and numeric binding and includes unresolved attributions in the Critic block. Bound scaffold registration is factored out to meet the existing stage-length checks.
- `prediction_report_facts.py` and `manuscript_host_convergence.py` refill the Conclusion from the verified primary performance table and the results carried into the manuscript. They name the endpoint, interpret registered discrimination and calibration findings, and retain the independent-validation caveat without introducing numeric literals. The artifact's binding-authority failure had stopped the audit before host refill.
- `test_c42_prediction_evidence_refill.py` exercises the binding stage with synthetic registered evidence.

## Failing-first and mutation proofs

Each case below failed on base and passed after the changes. Each isolated scratch mutation reproduced the indicated assertion failure. Line references are in `test_c42_prediction_evidence_refill.py`.

| Case | Removed host guard or operation | Failing assertion |
|---|---|---|
| Unique rounded owner | Replace the misattributed token | Correct owner replaces the original citation, line 69 |
| Ambiguous owner | Reject multiple matching records | Ambiguity reason is present, line 89 |
| No owner for the metric | Require exact metric field identity | Missing registered metric value reason is present, line 89 |
| Wrong value | Require equality at printed precision | Missing registered metric value reason is present, line 89 |
| Prediction Conclusion | Invoke the registered primary interpretation | Conclusion names the predicted endpoint, line 131 |

## Test commands and results

Ran each file separately with `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" "$HOME/easyicu_dev9/venv311/bin/python" -m pytest "$file" --basetemp="$TMPDIR/bt_<n>" -q -p no:cacheprovider --tb=short`. Mutation runs used the matching case selector and an isolated source copy.

| File or selector | Result |
|---|---|
| `tests/research_agent/reporting/test_c42_prediction_evidence_refill.py` | Failing-first reproduced, final pass |
| `tests/research_agent/reporting/test_c31_manuscript_delivery.py` | Pass |
| `tests/research_agent/reporting/test_prediction_manuscript_reporting.py` | Pass |
| `tests/research_agent/reporting/test_the_owning_step_is_cited_beside_the_writers_own.py` | Pass |
| `tests/research_agent/reporting/test_reporting_write_phase_boundary.py` | Pass |
| `tests/research_agent/core/test_numeric_binding_disambiguation.py` | Pass |
| `tests/governance/test_research_agent_module_graph.py` | Pass |
| `tests/governance/test_static_architecture_policy.py` | Pass |
| `tests/governance/test_arch_measure.py` | Pass |
| `tests/governance/test_shared_owners_carry_no_benchmark_answers.py` | Pass |
| `tests/research_agent/reporting/test_manuscript_required_section_refill.py` | Existing Abstract-label receipt assertion fails at line 274 on base and branch. Other cases pass. |
| `tests/governance/test_figure2_versioned_ci.py::test_current_manifest_is_engineering_only_and_covers_delegated_owners` | Checked-in manifest reports a scorer-tree digest mismatch. The production loader verified a scratch-only digest rebind. The sealed manifest rebind remains with the lead. |

The supplied artifacts contain the audit diagnosis and manuscript projections. Verification used synthetic registered evidence because the executable run store was unavailable in the artifacts.
