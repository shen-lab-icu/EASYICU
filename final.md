STATUS: STOP existing singleton-files assertion requires an authorized update

C201 writes ordered, rounded cohort flow to `results/cohort_flow_<name>.json`. The per-run `private/` receipt stores exact step counts, row totals, and column coverage for `receipts.private_flow`.
Hosted and replication workspaces get isolated parents. Hosted lifecycle receipt and cancellation paths remain available.
Product diff after Ruff range formatting (158 additions, 22 deletions, 180 changed lines). `cancel.py` +17/−7, `guard.py` +8/−0, `receipts.py` +39/−2, `tools_data.py` +60/−7, `tools_replication.py` +6/−2, `workspace.py` +27/−3, `launch_pi.py` +1/−1. Tests added in `tests/pi_engine/test_c201_reporting.py`.
Failing first at `802efd5c5` — C201 pytest exit 1, 0 passed, 4 failed. Failures covered the missing ordered artifact, private sibling receipt, deliverables receipt entry, and exact receipt. C201 after the fix — pytest exit 0, 4 passed, 0 failed.
Blocker at `tests/pi_engine/test_pm1a_data.py:122`. Its exact singleton `files` assertion conflicts with the required flow path. The base file had pytest exit 0, 18 passed, 0 failed. The existing assertion was left intact pending authorization.
Ruff check passed. `lint-imports --no-cache` kept 7 contracts and broke 0. The filename guard admits the new artifact at the existing table-name limit. Archived replay applies to changes to manuscript gates.
Offline `tools/pi_engine/run_engine_pi.sh DE1 "$TMPDIR/c201-de1-final" --stub --synthetic` exited 0. Run-root `private/` mode was 0700, the agent and compute mount probes passed, and deliverables contained no private paths. C201 pytest verifies the 0600 exact file on successful synthetic builds.

| Mutation in scratch | Expected assertion that failed | Result |
| --- | --- | --- |
| Sort steps instead of using application order | `test_c201_reporting.py:144` reports every step in application order | pytest exit 1 |
| Place the exact file under the workspace | `test_c201_reporting.py:182` finds the sibling receipt | pytest exit 1 |
| Remove suppression of public column coverage before dispatch | `test_c201_reporting.py:203` requires suppression | pytest exit 1 |
| Apply public rounding to the private receipt | `test_c201_reporting.py:251` requires the exact row count | pytest exit 1 |
| Remove the filename-length compatibility path | `test_c201_reporting.py:171` requires the guard to pass | pytest exit 1 |

Run one file per command with `~/easyicu_dev9/venv311/bin/python -m pytest -q <file> --basetemp=$TMPDIR/bt_<n> -p no:cacheprovider --tb=no --show-capture=no` and `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`. Mutation runs selected the named test.

- tests/pi_engine/test_c187_absence_semantics.py — pytest exit 0, 19 passed, 0 failed
- tests/pi_engine/test_c195_definitions.py — pytest exit 0, 17 passed, 0 failed
- tests/pi_engine/test_c196_landmark.py — pytest exit 0, 11 passed, 0 failed
- tests/pi_engine/test_c197_sandbox_literature.py — pytest exit 0, 14 passed, 0 failed
- tests/pi_engine/test_c201_reporting.py — pytest exit 0, 4 passed, 0 failed
- tests/pi_engine/test_im1_signals.py — pytest exit 0, 8 passed, 0 failed
- tests/pi_engine/test_im2_safeguards.py — pytest exit 0, 32 passed, 0 failed
- tests/pi_engine/test_m1c_results.py — pytest exit 0, 9 passed, 0 failed
- tests/pi_engine/test_m4_cancel_tree.py — pytest exit 0, 3 passed, 0 failed
- tests/pi_engine/test_m4_copilot.py — pytest exit 0, 1 passed, 0 failed
- tests/pi_engine/test_m4_endpoints.py — pytest exit 0, 1 passed, 0 failed
- tests/pi_engine/test_m4_registry.py — pytest exit 0, 4 passed, 0 failed
- tests/pi_engine/test_m4_workspace.py — pytest exit 0, 4 passed, 0 failed
- tests/pi_engine/test_m5_guard.py — pytest exit 0, 31 passed, 0 failed
- tests/pi_engine/test_m5_sandbox.py — pytest exit 0, 22 passed, 0 failed
- tests/pi_engine/test_pe8_carryover.py — pytest exit 0, 4 passed, 0 failed
- tests/pi_engine/test_pm1a_data.py — pytest exit 1, 17 passed, 1 failed
- tests/pi_engine/test_pm1b_methods.py — pytest exit 0, 52 passed, 0 failed
- tests/pi_engine/test_pm2_skills.py — pytest exit 0, 29 passed, 0 failed
- tests/pi_engine/test_pm3_validators.py — pytest exit 0, 24 passed, 0 failed
- tests/pi_engine/test_pm7_harness.py — pytest exit 0, 22 passed, 0 failed
- tests/pi_engine/test_pm8_ideas.py — pytest exit 0, 7 passed, 0 failed
- tests/pi_engine/test_pmp_paraphrase_set.py — pytest exit 0, 8 passed, 0 failed
- tests/pi_engine/test_pmr_roles_and_workflow.py — pytest exit 0, 5 passed, 0 failed
- tests/pi_engine/test_pmr_subagent_guard.py — pytest exit 0, 7 passed, 0 failed
- tests/pi_engine/test_u4_skill_triggers.py — pytest exit 0, 15 passed, 0 failed
- tests/pi_engine/test_w2_validators.py — pytest exit 0, 91 passed, 0 failed
- tests/pi_engine/test_w2b_validators.py — pytest exit 0, 39 passed, 0 failed
- tests/pi_engine/test_w3_subagents.py — pytest exit 0, 7 passed, 0 failed
- tests/pi_engine/test_w6_tools.py — pytest exit 0, 33 passed, 0 failed
- tests/pi_engine/test_xr2_replication_skills.py — pytest exit 0, 4 passed, 0 failed
- tests/pi_engine/test_xr_replicate.py — pytest exit 0, 24 passed, 0 failed
- tests/governance/test_static_architecture_policy.py — pytest exit 0, 2 passed, 0 failed
- tests/governance/test_research_agent_module_graph.py -m "" — pytest exit 0, 16 passed, 0 failed
- tests/governance/test_repository_hygiene.py — pytest exit 0, 5 passed, 0 failed
- tests/governance/test_arch_measure.py — pytest exit 0, 35 passed, 0 failed
- tests/research_agent/core/test_package_dependency_directions.py — pytest exit 0, 7 passed, 0 failed
- tests/research_agent/authority/test_execution_kernel_identity.py — pytest exit 0, 9 passed, 0 failed
