STATUS: DONE
Changed files (total file lines): tools/pi_engine/codex_bridge.mjs: 55; tools/pi_engine/gateway_pi.py: 369; tools/pi_engine/launch_pi.py: 257; tests/pi_engine/test_c202_sent_system.py: 60.
Product diff: 29 lines added, 6 removed (within the product line cap).
Bridge records the folded system text hash and UTF-8 size on stderr; gateway records first turn and ordered distinct hashes, rejects missing metadata; receipt records null plus reason where unavailable.
Failing-first: new test, pytest exit 1, 0 passed, 1 failed; final test, pytest exit 0, 1 passed, 0 failed.
Mutation (scratch): hash instructions alone: exit 1; failed sent_system_sha256 assertion. Missing-metadata guard replaced with fallback: exit 1; failed gateway failure assertion.
Offline archived corpus: base and current replay completed; 0 newly blocked, none to identify or explain; outcomes and blocking reasons unchanged; deliveries did not decrease.
Stub E2E: run_engine_pi.sh DE1 <scratch> --stub --synthetic, exit 0; sent_system_sha256=null, sent_system_bytes=null, sent_system_reason=stub_provider; sent_system_distinct absent.
lint-imports exit 0; ruff check changed Python files exit 0; git diff --check exit 0.
Tests: PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD ~/easyicu_dev9/venv311/bin/python -m pytest -q <file> --tb=no --basetemp=$TMPDIR/bt_suite_<index>; graph test also uses -m "". Results:
0: tests/pi_engine/test_c187_absence_semantics.py: pytest exit 0, 19 passed, 0 failed.
1: tests/pi_engine/test_c195_definitions.py: pytest exit 0, 17 passed, 0 failed.
2: tests/pi_engine/test_c196_landmark.py: pytest exit 0, 11 passed, 0 failed.
3: tests/pi_engine/test_c197_sandbox_literature.py: pytest exit 0, 14 passed, 0 failed.
4: tests/pi_engine/test_c202_sent_system.py: pytest exit 0, 1 passed, 0 failed.
5: tests/pi_engine/test_im1_signals.py: pytest exit 0, 8 passed, 0 failed.
6: tests/pi_engine/test_im2_safeguards.py: pytest exit 0, 32 passed, 0 failed.
7: tests/pi_engine/test_m1c_results.py: pytest exit 0, 9 passed, 0 failed.
8: tests/pi_engine/test_m4_cancel_tree.py: pytest exit 0, 3 passed, 0 failed.
9: tests/pi_engine/test_m4_copilot.py: pytest exit 0, 1 passed, 0 failed.
10: tests/pi_engine/test_m4_endpoints.py: pytest exit 0, 1 passed, 0 failed.
11: tests/pi_engine/test_m4_registry.py: pytest exit 0, 4 passed, 0 failed.
12: tests/pi_engine/test_m4_workspace.py: pytest exit 0, 4 passed, 0 failed.
13: tests/pi_engine/test_m5_guard.py: pytest exit 0, 31 passed, 0 failed.
14: tests/pi_engine/test_m5_sandbox.py: pytest exit 0, 22 passed, 0 failed.
15: tests/pi_engine/test_pe8_carryover.py: pytest exit 0, 4 passed, 0 failed.
16: tests/pi_engine/test_pm1a_data.py: pytest exit 0, 18 passed, 0 failed.
17: tests/pi_engine/test_pm1b_methods.py: pytest exit 0, 52 passed, 0 failed.
18: tests/pi_engine/test_pm2_skills.py: pytest exit 0, 29 passed, 0 failed.
19: tests/pi_engine/test_pm3_validators.py: pytest exit 0, 24 passed, 0 failed.
20: tests/pi_engine/test_pm7_harness.py: pytest exit 0, 22 passed, 0 failed.
21: tests/pi_engine/test_pm8_ideas.py: pytest exit 0, 7 passed, 0 failed.
22: tests/pi_engine/test_pmp_paraphrase_set.py: pytest exit 0, 8 passed, 0 failed.
23: tests/pi_engine/test_pmr_roles_and_workflow.py: pytest exit 0, 5 passed, 0 failed.
24: tests/pi_engine/test_pmr_subagent_guard.py: pytest exit 0, 7 passed, 0 failed.
25: tests/pi_engine/test_u4_skill_triggers.py: pytest exit 0, 15 passed, 0 failed.
26: tests/pi_engine/test_w2_validators.py: pytest exit 0, 91 passed, 0 failed.
27: tests/pi_engine/test_w2b_validators.py: pytest exit 0, 39 passed, 0 failed.
28: tests/pi_engine/test_w3_subagents.py: pytest exit 0, 7 passed, 0 failed.
29: tests/pi_engine/test_w6_tools.py: pytest exit 0, 33 passed, 0 failed.
30: tests/pi_engine/test_xr2_replication_skills.py: pytest exit 0, 4 passed, 0 failed.
31: tests/pi_engine/test_xr_replicate.py: pytest exit 0, 24 passed, 0 failed.
32: tests/governance/test_static_architecture_policy.py: pytest exit 0, 2 passed, 0 failed.
33: tests/governance/test_research_agent_module_graph.py: pytest exit 0, 16 passed, 0 failed.
34: tests/governance/test_repository_hygiene.py: pytest exit 0, 5 passed, 0 failed.
35: tests/research_agent/core/test_package_dependency_directions.py: pytest exit 0, 7 passed, 0 failed.
New test rerun after final edits: same pytest command with --basetemp=$TMPDIR/bt_final_c202_v2; exit 0, 1 passed, 0 failed.
Not run: full repository suite; this unit permits only the named and adjacent files. Batch-level full segmented suite remains for the lead.
