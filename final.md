STATUS: DONE

- `tools/pi_engine/gateway_pi.py` (fmtloc +19/-4) maps estimate IDs by position and matching metadata. The recipe replaces whole string values recursively and counts mapped IDs in `summary.ref_remaps`.
- `tests/pi_engine/test_b3_replay_e2e.py` (fmtloc +157/-14) records logistic and replication calls over synthetic parquet. It seeds the fresh workspace with the table and builder receipt so the exported recipe has only those calls.
- Failing first at the base with updated tests was pytest exit 1, 1 passed, 8 failed. The live reference returned `not_replicable`, its rejection-control cases could not reach the bad reference after a success, and the mismatch case lacked the mapping count.
- Pytest used `~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider --basetemp="$TMPDIR/bt_<n>" --tb=no --show-capture=no <file>` once per file. The module graph added `-m ""`. The failing-first and mutation runs used `--tb=line`.
- `ruff check tools/pi_engine/gateway_pi.py tests/pi_engine/test_b3_replay_e2e.py`, `lint-imports --no-cache`, and `tools/pi_engine/run_engine_pi.sh DE1 "$TMPDIR/c207-stub" --stub --synthetic` each exited 0. A scratch check of the generated recipe verified dict and list recursion and key preservation.
- Manuscript corpus replay was inapplicable to this recipe change. The full segmented suite is a merge-batch check.

| Scratch mutation | Test and failing assertion | Result |
| --- | --- | --- |
| Bypass argument remapping | Live reference, recipe exit should equal 0 | pytest exit 1, 0 passed, 1 failed |
| Resolve unknown IDs to an existing mapping | Unrecorded reference, recipe exit should equal 1 | pytest exit 1, 0 passed, 1 failed |
| Replace substrings | Substring reference, the original argument should reach replication | pytest exit 1, 0 passed, 1 failed |
| Bypass metadata equality when mapping | Label mismatch, `ref_remaps` should equal 0 | pytest exit 1, 0 passed, 1 failed |
| Omit the count | Existing replay modes `default`, `workspace`, `section-two-failure` and estimate drift, the summary should include `ref_remaps` in each | pytest exit 1, 0 passed, 4 failed |

### Per-file pytest results under `tests/pi_engine/`

| File | Result | File | Result |
| --- | --- | --- | --- |
| `test_b3_analysis_two_sections.py` | pytest exit 0, 4 passed, 0 failed | `test_b3_replay_e2e.py` | pytest exit 0, 9 passed, 0 failed |
| `test_b3_review_fixes.py` | pytest exit 0, 3 passed, 0 failed | `test_c187_absence_semantics.py` | pytest exit 0, 19 passed, 0 failed |
| `test_c195_definitions.py` | pytest exit 0, 17 passed, 0 failed | `test_c196_landmark.py` | pytest exit 0, 11 passed, 0 failed |
| `test_c197_sandbox_literature.py` | pytest exit 0, 14 passed, 0 failed | `test_c198_evo.py` | pytest exit 0, 3 passed, 0 failed |
| `test_c201_reporting.py` | pytest exit 0, 4 passed, 0 failed | `test_c201b_private_workspace.py` | pytest exit 0, 3 passed, 0 failed |
| `test_c202_sent_system.py` | pytest exit 0, 1 passed, 0 failed | `test_c203_catalog_budget.py` | pytest exit 0, 4 passed, 0 failed |
| `test_g1_protocol_record.py` | pytest exit 0, 20 passed, 0 failed | `test_g1_protocol_review.py` | pytest exit 0, 26 passed, 0 failed |
| `test_g3_rule_element_review.py` | pytest exit 0, 23 passed, 0 failed | `test_g3_rule_elements.py` | pytest exit 0, 8 passed, 0 failed |
| `test_g6a2_skill_pointer.py` | pytest exit 0, 23 passed, 0 failed | `test_g6b_skill_frontmatter.py` | pytest exit 0, 12 passed, 0 failed |
| `test_im1_signals.py` | pytest exit 0, 8 passed, 0 failed | `test_im2_safeguards.py` | pytest exit 0, 33 passed, 0 failed |
| `test_m1c_results.py` | pytest exit 0, 9 passed, 0 failed | `test_m4_cancel_tree.py` | pytest exit 0, 3 passed, 0 failed |
| `test_m4_copilot.py` | pytest exit 0, 1 passed, 0 failed | `test_m4_endpoints.py` | pytest exit 0, 1 passed, 0 failed |
| `test_m4_registry.py` | pytest exit 0, 4 passed, 0 failed | `test_m4_workspace.py` | pytest exit 0, 4 passed, 0 failed |
| `test_m5_guard.py` | pytest exit 0, 31 passed, 0 failed | `test_m5_sandbox.py` | pytest exit 0, 22 passed, 0 failed |
| `test_pe8_carryover.py` | pytest exit 0, 4 passed, 0 failed | `test_pm1a_data.py` | pytest exit 0, 18 passed, 0 failed |
| `test_pm1b_methods.py` | pytest exit 0, 52 passed, 0 failed | `test_pm2_skills.py` | pytest exit 0, 29 passed, 0 failed |
| `test_pm3_validators.py` | pytest exit 0, 24 passed, 0 failed | `test_pm7_harness.py` | pytest exit 0, 22 passed, 0 failed |
| `test_pm8_ideas.py` | pytest exit 0, 7 passed, 0 failed | `test_pmp_paraphrase_set.py` | pytest exit 0, 8 passed, 0 failed |
| `test_pmr_roles_and_workflow.py` | pytest exit 0, 5 passed, 0 failed | `test_pmr_subagent_guard.py` | pytest exit 0, 7 passed, 0 failed |
| `test_u4_skill_triggers.py` | pytest exit 0, 15 passed, 0 failed | `test_w2_validators.py` | pytest exit 0, 91 passed, 0 failed |
| `test_w2b_validators.py` | pytest exit 0, 39 passed, 0 failed | `test_w3_subagents.py` | pytest exit 0, 7 passed, 0 failed |
| `test_w6_tools.py` | pytest exit 0, 33 passed, 0 failed | `test_xr2_replication_skills.py` | pytest exit 0, 4 passed, 0 failed |
| `test_xr_replicate.py` | pytest exit 0, 24 passed, 0 failed |  |  |

### Governance and dependency pytest results

- `tests/governance/test_arch_measure.py` · pytest exit 0, 35 passed, 0 failed
- `tests/governance/test_held_out_sources_stay_closed.py` · pytest exit 0, 117 passed, 0 failed
- `tests/governance/test_repository_hygiene.py` · pytest exit 0, 5 passed, 0 failed
- `tests/governance/test_research_agent_module_graph.py` · pytest exit 0, 16 passed, 0 failed
- `tests/governance/test_static_architecture_policy.py` · pytest exit 0, 2 passed, 0 failed
- `tests/research_agent/authority/test_execution_kernel_identity.py` · pytest exit 0, 9 passed, 0 failed
- `tests/research_agent/core/test_package_dependency_directions.py` · pytest exit 0, 7 passed, 0 failed
