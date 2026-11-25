STATUS: DONE

- `src/easyicu/pi_engine/tools_data.py` 1252 → 1303 (+60/-9, net +51) formatted lines. Binds key the cache by the canonical entry digest and recheck registry, role, database, path and all signatures. The cache evicts oldest first and resets after fork.
- `tests/pi_engine/test_c205_manifest_cache.py` 0 → 196 (+196/-0, net +196) formatted lines. Synthetic fixtures exercise cold and warm binding, invalidation, refusal and eviction.
- Failing first on base `89c06bbbd` (scratch module) was pytest exit 1, 0 passed, 9 failed. At head, pytest exit 0, 9 passed, 0 failed.
- Tests used `~/easyicu_dev9/venv311/bin/python -m pytest -q -p no:cacheprovider --tb=no -rfE --basetemp="$TMPDIR/bt_<n>" <file>` with the unit PYTHONPATH and `-m ""` for the module graph. The default test registry was a private empty file. PM7 used a scratch plugin to redirect its fixture directory to `$TMPDIR`.
- `lint-imports --no-cache`, `ruff check --no-cache` on both changed Python files, and `git diff --check` passed.
- This checkout has no `tests/evo/` files. The EVO coverage under `tests/pi_engine/` ran. The repository-wide merge suite was outside the unit's test scope.
- Archive replay was outside scope because the cache adds no manuscript gate. A cache miss still performs the existing snapshot manifest verification.

| Test file | Result | Test file | Result |
| --- | --- | --- | --- |
| `tests/governance/test_arch_measure.py` | pytest exit 0, 35 passed, 0 failed | `tests/governance/test_held_out_sources_stay_closed.py` | pytest exit 0, 115 passed, 0 failed |
| `tests/governance/test_repository_hygiene.py` | pytest exit 0, 5 passed, 0 failed | `tests/governance/test_research_agent_module_graph.py` | pytest exit 0, 16 passed, 0 failed |
| `tests/governance/test_static_architecture_policy.py` | pytest exit 0, 2 passed, 0 failed | `tests/pi_engine/test_c187_absence_semantics.py` | pytest exit 0, 19 passed, 0 failed |
| `tests/pi_engine/test_c195_definitions.py` | pytest exit 0, 17 passed, 0 failed | `tests/pi_engine/test_c196_landmark.py` | pytest exit 0, 11 passed, 0 failed |
| `tests/pi_engine/test_c197_sandbox_literature.py` | pytest exit 0, 14 passed, 0 failed | `tests/pi_engine/test_c198_evo.py` | pytest exit 0, 3 passed, 0 failed |
| `tests/pi_engine/test_c201_reporting.py` | pytest exit 0, 4 passed, 0 failed | `tests/pi_engine/test_c201b_private_workspace.py` | pytest exit 0, 3 passed, 0 failed |
| `tests/pi_engine/test_c202_sent_system.py` | pytest exit 0, 1 passed, 0 failed | `tests/pi_engine/test_c203_catalog_budget.py` | pytest exit 0, 4 passed, 0 failed |
| `tests/pi_engine/test_c204_snapshot_registry.py` | pytest exit 0, 15 passed, 0 failed | `tests/pi_engine/test_c205_manifest_cache.py` | pytest exit 0, 9 passed, 0 failed |
| `tests/pi_engine/test_im1_signals.py` | pytest exit 0, 8 passed, 0 failed | `tests/pi_engine/test_im2_safeguards.py` | pytest exit 0, 33 passed, 0 failed |
| `tests/pi_engine/test_m1c_results.py` | pytest exit 0, 9 passed, 0 failed | `tests/pi_engine/test_m4_cancel_tree.py` | pytest exit 0, 3 passed, 0 failed |
| `tests/pi_engine/test_m4_copilot.py` | pytest exit 0, 1 passed, 0 failed | `tests/pi_engine/test_m4_endpoints.py` | pytest exit 0, 1 passed, 0 failed |
| `tests/pi_engine/test_m4_registry.py` | pytest exit 0, 4 passed, 0 failed | `tests/pi_engine/test_m4_workspace.py` | pytest exit 0, 4 passed, 0 failed |
| `tests/pi_engine/test_m5_guard.py` | pytest exit 0, 31 passed, 0 failed | `tests/pi_engine/test_m5_sandbox.py` | pytest exit 0, 22 passed, 0 failed |
| `tests/pi_engine/test_pe8_carryover.py` | pytest exit 0, 4 passed, 0 failed | `tests/pi_engine/test_pm1a_data.py` | pytest exit 0, 19 passed, 0 failed |
| `tests/pi_engine/test_pm1b_methods.py` | pytest exit 0, 52 passed, 0 failed | `tests/pi_engine/test_pm2_skills.py` | pytest exit 0, 29 passed, 0 failed |
| `tests/pi_engine/test_pm3_validators.py` | pytest exit 0, 24 passed, 0 failed | `tests/pi_engine/test_pm7_harness.py` | pytest exit 0, 22 passed, 0 failed |
| `tests/pi_engine/test_pm8_ideas.py` | pytest exit 0, 7 passed, 0 failed | `tests/pi_engine/test_pmp_paraphrase_set.py` | pytest exit 0, 8 passed, 0 failed |
| `tests/pi_engine/test_pmr_roles_and_workflow.py` | pytest exit 0, 5 passed, 0 failed | `tests/pi_engine/test_pmr_subagent_guard.py` | pytest exit 0, 7 passed, 0 failed |
| `tests/pi_engine/test_u4_skill_triggers.py` | pytest exit 0, 15 passed, 0 failed | `tests/pi_engine/test_w2_validators.py` | pytest exit 0, 91 passed, 0 failed |
| `tests/pi_engine/test_w2b_validators.py` | pytest exit 0, 39 passed, 0 failed | `tests/pi_engine/test_w3_subagents.py` | pytest exit 0, 7 passed, 0 failed |
| `tests/pi_engine/test_w6_tools.py` | pytest exit 0, 33 passed, 0 failed | `tests/pi_engine/test_xr2_replication_skills.py` | pytest exit 0, 4 passed, 0 failed |
| `tests/pi_engine/test_xr_replicate.py` | pytest exit 0, 24 passed, 0 failed | `tests/research_agent/authority/test_execution_kernel_identity.py` | pytest exit 0, 9 passed, 0 failed |
| `tests/research_agent/core/test_package_dependency_directions.py` | pytest exit 0, 7 passed, 0 failed |  |  |

| Guard removed in scratch | Failed test and assertion | Result |
| --- | --- | --- |
| Fork reset | `test_forked_child_verifies_manifest_before_caching` (L195), child must hash before reusing state | pytest exit 1, 1 failed |
| Warm-cache return | `test_second_bind_uses_verified_signatures` (L32), warm bind makes no hash calls | pytest exit 1, 1 failed |
| mtime and ctime in signatures | `test_touched_member_rehashes_and_refreshes_cache` (L79), touch triggers a fresh hash | pytest exit 1, 1 failed |
| ctime in signatures | `test_changed_bytes_with_restored_size_and_mtime_are_refused` (L91), same-size byte flip with restored mtime is refused | pytest exit 1, 1 failed |
| Extra-member comparison | `test_extra_and_missing_nested_members_are_refused` (L105), extra nested member is refused | pytest exit 1, 1 failed |
| Missing-member comparison | `test_extra_and_missing_nested_members_are_refused` (L111), missing nested member is refused | pytest exit 1, 1 failed |
| Canonical entry digest (used snapshot ID) | `test_changed_registry_entry_is_rechecked` (L131), altered manifest is refused | pytest exit 1, 1 failed |
| Publish only after verification | `test_failed_verification_is_never_cached` (L141), repeat invalid bind is refused | pytest exit 1, 1 failed |
| Fallback on stat OSError | `test_signature_error_falls_back_to_full_verification` (L163), bind succeeds via full verification | pytest exit 1, 1 failed |
| Oldest-first capacity eviction | `test_snapshot_cache_evicts_oldest_verified_entry` (L180), first entry is rehashed after overflow | pytest exit 1, 1 failed |

1,000,000,000 synthetic bytes, 50 files, median of 3 fresh processes per cell. The same staged snapshot was reused. Every measured process started with an empty cache.

| Version | bind ×1 | bind ×5 |
| --- | ---: | ---: |
| base | 0.7181 s | 3.6001 s |
| head | 0.7252 s | 0.7234 s |
Synthetic snapshot and registry deleted.
