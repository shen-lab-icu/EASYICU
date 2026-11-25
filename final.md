STATUS: DONE
The stub gateway records per-turn SHA-256 and UTF-8 bytes using the existing JavaScript `translate` function. `launch_pi.py` retains `stub_provider` for null metadata. Regression coverage is in `tests/pi_engine/test_c209_stub_sent_system.py`. fmtloc from `git diff --numstat` shows `tools/pi_engine/codex_bridge_request.mjs` +5, `tools/pi_engine/gateway_pi.py` +5, 10 product lines total. The manuscript gate replay requirement did not apply to this telemetry change. The turn-one meter over the synthetic DE1 stub returned `sent_system_source=run_receipt`, 36,090 B recorded, +46 B versus 36,044 B reconstructed at `91bc23170`.
Commands ran offline with `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`. `~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider --tb=line --basetemp=$TMPDIR/bt_<n> <file>` ran per file (`-m ""` for module graph). `ruff check --no-cache` on changed Python, `node --check` on changed JS, `lint-imports --no-cache` and `git diff --check` passed. Failing first at `91bc23170` returned pytest exit 1, 0 passed, 4 failed. With the fix, pytest exit 0, 4 passed, 0 failed. The initial pytest diagnostic rendered escaped synthetic fixture bytes. The retained failure log contains only assertion metadata.

| Scratch mutation | Failing assertions and result |
| --- | --- |
| Skip recording metadata in the stub branch | DE1 failed `identity["sent_system_bytes"] == size` (assert None == 36090). Instructions and developer items failed `size == expected_size`. No system text and missing Node failed `metadata == (None, None)` in each case. pytest exit 1, 0 passed, 4 failed. |
| Join with one newline | Instructions and developer items failed `size == expected_size` (assert 20 == 22). pytest exit 1, 0 passed, 1 failed. |

- test_static_architecture_policy.py — pytest exit 0, 2 passed, 0 failed · test_research_agent_module_graph.py — pytest exit 0, 16 passed, 0 failed · test_repository_hygiene.py — pytest exit 0, 5 passed, 0 failed
- test_arch_measure.py — pytest exit 0, 35 passed, 0 failed · tests/research_agent/core/test_package_dependency_directions.py — pytest exit 0, 7 passed, 0 failed · tests/research_agent/authority/test_execution_kernel_identity.py — pytest exit 0, 9 passed, 0 failed
- test_b3_analysis_two_sections.py — pytest exit 0, 4 passed, 0 failed
- test_b3_replay_e2e.py — pytest exit 0, 6 passed, 0 failed
- test_b3_review_fixes.py — pytest exit 0, 3 passed, 0 failed
- test_c187_absence_semantics.py — pytest exit 0, 19 passed, 0 failed
- test_c195_definitions.py — pytest exit 0, 17 passed, 0 failed
- test_c196_landmark.py — pytest exit 0, 11 passed, 0 failed
- test_c197_sandbox_literature.py — pytest exit 0, 14 passed, 0 failed
- test_c198_evo.py — pytest exit 0, 3 passed, 0 failed
- test_c201_reporting.py — pytest exit 0, 4 passed, 0 failed
- test_c201b_private_workspace.py — pytest exit 0, 3 passed, 0 failed
- test_c202_sent_system.py — pytest exit 0, 1 passed, 0 failed
- test_c203_catalog_budget.py — pytest exit 0, 4 passed, 0 failed
- test_c209_stub_sent_system.py — pytest exit 0, 4 passed, 0 failed
- test_g1_protocol_record.py — pytest exit 0, 20 passed, 0 failed
- test_g1_protocol_review.py — pytest exit 0, 26 passed, 0 failed
- test_g3_rule_element_review.py — pytest exit 0, 23 passed, 0 failed
- test_g3_rule_elements.py — pytest exit 0, 8 passed, 0 failed
- test_g6a2_skill_pointer.py — pytest exit 0, 23 passed, 0 failed
- test_g6b_skill_frontmatter.py — pytest exit 0, 12 passed, 0 failed
- test_g9_record_inputs.py — pytest exit 0, 26 passed, 0 failed
- test_g9_review.py — pytest exit 0, 8 passed, 0 failed
- test_im1_signals.py — pytest exit 0, 8 passed, 0 failed
- test_im2_safeguards.py — pytest exit 0, 33 passed, 0 failed
- test_m1c_results.py — pytest exit 0, 9 passed, 0 failed
- test_m4_cancel_tree.py — pytest exit 0, 3 passed, 0 failed
- test_m4_copilot.py — pytest exit 0, 1 passed, 0 failed
- test_m4_endpoints.py — pytest exit 0, 1 passed, 0 failed
- test_m4_registry.py — pytest exit 0, 4 passed, 0 failed
- test_m4_workspace.py — pytest exit 0, 4 passed, 0 failed
- test_m5_guard.py — pytest exit 0, 31 passed, 0 failed
- test_m5_sandbox.py — pytest exit 0, 22 passed, 0 failed
- test_pe8_carryover.py — pytest exit 0, 4 passed, 0 failed
- test_pm1a_data.py — pytest exit 0, 18 passed, 0 failed
- test_pm1b_methods.py — pytest exit 0, 52 passed, 0 failed
- test_pm2_skills.py — pytest exit 0, 29 passed, 0 failed
- test_pm3_validators.py — pytest exit 0, 24 passed, 0 failed
- test_pm7_harness.py — pytest exit 0, 22 passed, 0 failed
- test_pm8_ideas.py — pytest exit 0, 7 passed, 0 failed
- test_pmp_paraphrase_set.py — pytest exit 0, 8 passed, 0 failed
- test_pmr_roles_and_workflow.py — pytest exit 0, 5 passed, 0 failed
- test_pmr_subagent_guard.py — pytest exit 0, 7 passed, 0 failed
- test_u4_skill_triggers.py — pytest exit 0, 15 passed, 0 failed
- test_w2_validators.py — pytest exit 0, 91 passed, 0 failed
- test_w2b_validators.py — pytest exit 0, 39 passed, 0 failed
- test_w3_subagents.py — pytest exit 0, 7 passed, 0 failed
- test_w6_tools.py — pytest exit 0, 33 passed, 0 failed
- test_xr2_replication_skills.py — pytest exit 0, 4 passed, 0 failed
- test_xr_replicate.py — pytest exit 0, 24 passed, 0 failed
