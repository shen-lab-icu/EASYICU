STATUS: DONE

Cherry-picked C193 onto `e87481b28` with XR, IM1/PM8 and W2b registrations intact. Unlabelled methods retain the native guarded result. Bound methods include the audit and keep the native estimates and tables. XR uses the frozen attempt’s journaled estimate reference. Build observation uses the builder’s typed outcome normalization and leaves the native result intact.

## Files and line counts

`src/easyicu/pi_engine/contracts.py` (+1/−0) · `src/easyicu/pi_engine/discovery_safeguards.py` (+519/−0) · `src/easyicu/pi_engine/receipts.py` (+2/−0) · `src/easyicu/pi_engine/registry.py` (+49/−3)
`src/easyicu/pi_engine/system_prompt.md` (+3/−1) · `src/easyicu/pi_engine/validators_discovery.py` (+102/−0) · `tests/pi_engine/test_im2_safeguards.py` (+392/−0) · `tools/pi_engine/stub_model_pi.py` (+20/−0)

## Test commands and per-file tails

With `PYTHONPATH=$PWD/src:$PWD:$RUN_WW3_GUARD`, each file ran as `~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=no -p no:cacheprovider --basetemp="$TMPDIR/bt_<n>" <file> -m ""`. PI paths are under `tests/pi_engine/`. Governance paths are under `tests/governance/`.

| PI test file | Tail | PI test file | Tail |
| --- | --- | --- | --- |
| `test_c187_absence_semantics.py` | 19 passed in 5.83s | `test_c195_definitions.py` | 17 passed in 7.02s |
| `test_c196_landmark.py` | 11 passed in 6.78s | `test_c197_sandbox_literature.py` | 14 passed in 6.76s |
| `test_im1_signals.py` | 8 passed in 5.69s | `test_im2_safeguards.py` | 32 passed in 13.36s |
| `test_m1c_results.py` | 9 passed in 6.87s | `test_m4_cancel_tree.py` | 3 passed in 15.83s |
| `test_m4_copilot.py` | 1 passed in 11.00s | `test_m4_endpoints.py` | 1 passed in 6.73s |
| `test_m4_registry.py` | 4 passed in 1.17s | `test_m4_workspace.py` | 4 passed in 1.49s |
| `test_m5_guard.py` | 31 passed in 1.28s | `test_m5_sandbox.py` | 22 passed in 5.38s |
| `test_pe8_carryover.py` | 4 passed in 0.07s | `test_pm1a_data.py` | 18 passed in 51.39s |
| `test_pm1b_methods.py` | 52 passed in 12.49s | `test_pm2_skills.py` | 29 passed in 1.38s |
| `test_pm3_validators.py` | 24 passed in 2.54s | `test_pm7_harness.py` | 22 passed in 42.88s |
| `test_pm8_ideas.py` | 7 passed in 12.63s | `test_pmp_paraphrase_set.py` | 8 passed in 0.16s |
| `test_pmr_roles_and_workflow.py` | 5 passed in 0.83s | `test_pmr_subagent_guard.py` | 7 passed in 5.69s |
| `test_u4_skill_triggers.py` | 15 passed in 0.16s | `test_w2_validators.py` | 91 passed in 7.36s |
| `test_w2b_validators.py` | 39 passed in 12.26s | `test_w3_subagents.py` | 7 passed in 7.82s |
| `test_w6_tools.py` | 33 passed in 11.88s | `test_xr2_replication_skills.py` | 4 passed in 0.15s |
| `test_xr_replicate.py` | 24 passed in 35.96s |  |  |
`test_static_architecture_policy.py` 2 passed in 0.02s · `test_research_agent_module_graph.py` 16 passed in 54.24s · `test_repository_hygiene.py` 5 passed in 4.54s · `test_arch_measure.py` 35 passed in 12.48s
`test_package_dependency_directions.py` 7 passed in 46.82s · `test_execution_kernel_identity.py` 9 passed in 11.56s
`lint-imports --no-cache` — Contracts: 7 kept, 0 broken. `ruff check --no-cache` on changed Python files — All checks passed!

## Failing first and mutation proof

With integrated C193 product code in scratch, every new or changed case failed first (`7 failed in 7.56s`, `bt_72`). The final IM2 file passed. C195’s unchanged timed-outcome test also failed before the builder outcome normalization fix and passed after it.

Each mutation ran the indicated test in a scratch product copy. Assertion line numbers refer to `tests/pi_engine/test_im2_safeguards.py`.

| Test | Removed guard | Failing assertion |
| --- | --- | --- |
| `test_unlabelled_logistic_keeps_native_result` | Projection gated on a bound call (`bt_73`) | Native response equality (line 236) |
| `test_confirmation_refusal_is_typed` | Executed XR refusals classified as failed (`bt_74`) | `replication_failed` (line 209) |
| `test_bound_primary_reaches_journal_and_results` | Native estimates preserved by the discovery projection (`bt_75`) | Journal contains the native estimate (line 257) |
| `test_bound_primary_reaches_journal_and_results` | Discovery metadata stripped before validating native receipt arguments (`bt_76`) | Journal contains the native estimate (line 257) |
| `test_confirmation_dispatches_frozen_spec` | Explicit native estimate reference passed to XR (`bt_77`) | XR request includes the selected estimate (line 183) |
| `test_confirmation_unavailable_is_typed[tool-disabled]` | Explicit native estimate reference passed to XR (`bt_77`) | Disabled XR request includes the selected estimate (line 201) |
| `test_confirmation_unavailable_is_typed[no-independent-source]` | Empty independent roster classified as unavailable (`bt_78`) | `replication_unavailable` (line 197) |
| `test_confirmation_unavailable_is_typed[tool-disabled]` | Disabled XR classified as unavailable (`bt_79`) | `replication_unavailable` (line 197) |
| `test_confirmation_without_verified_target_is_unavailable` | All unverified target sources classified as unavailable (`bt_80`) | `replication_unavailable` (line 218) |

## Offline replay and stub demos

Ran `tools/replay_manuscript_gates.py --corpus "$C199_CORPUS" --scratch <private-dir> --output <private-json>` on a scratch copy of the base and on the reland, then compared them with `compare_replays`. The corpus was C104’s saved `corpus_selection.json` from the release gate audit.
Same corpus selection on base and reland. No newly blocked manuscripts, no changes to blocking reasons, and no decrease in deliveries. Neither replay establishes archived delivery. Baseline blocks and replay limitations are unchanged.
Ran `tools/pi_engine/run_engine_pi.sh DE1 <scratch> --stub --synthetic` once by default and once with `--config-json '{"engine":"pi","disabled_tool_groups":["safeguards"]}'`. Safeguards on exited 0 and produced a manuscript and results package, with a discovery ledger call. Safeguards off exited 0 and produced a manuscript and results package, with discovery disabled.
The full segmented release suite remains a merge-batch check.
