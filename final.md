STATUS: DONE

Product commit `7c1af169b` tightens evaluator registry and snapshot checks, publishes cache entries only for aged signatures, and canonicalizes the builder database. The launcher caps the model catalog, and EVO requires a regular model receipt. Hosted refusal and the requested long lines are covered.
**Formatted product lines (base → head)** src/easyicu/pi_engine/evo.py: 557 → 557 (+0) · src/easyicu/pi_engine/tools_data.py: 1333 → 1391 (+58) · src/easyicu/webserver/pi_copilot/service.py: 7319 → 7319 (+0) · tools/pi_engine/launch_pi.py: 609 → 610 (+1). **Net product fmtloc: +59**.
The `other_ref` acceptance case uses a sibling of the baseline root. Other children under that root receive `snapshot_path_refused` to preserve the no-I/O rule.

| Refusal | Trigger |
|---|---|
| `snapshot_registry_invalid` | Registry path/type/owner/mode/JSON/schema invalid, duplicate key or ID, or equal/nested entry paths |
| `snapshot_unregistered` | Snapshot ID absent from a valid registry |
| `role_not_allowed` | Registered role is `dev` or `held_out` |
| `snapshot_database_mismatch` | Requested schema database differs from the registry |
| `snapshot_sealed_path_refused` | Baseline root or ancestor, or path within a `sealed_ref*` or `build_ref*` child |
| `snapshot_path_refused` | Missing or symlinked selected directory, excluded overlap, or another child of the baseline root |
| `snapshot_manifest_mismatch` | Member set, type, hash or readability fails verification |
| `tool_catalog_too_large` | Non-stub catalog exceeds 120,000 UTF-8 bytes |
| `evaluator_snapshot_hosted_refused` | Hosted Copilot receives an evaluator snapshot binding |
| `run_receipt_missing` | Non-stub EVO receipt is absent, non-regular or symlinked |

**Failing first.** tests/pi_engine/test_c204_snapshot_registry.py — pytest exit 1, 20 passed, 21 failed. tests/pi_engine/test_c205_manifest_cache.py — pytest exit 1, 12 passed, 5 failed. Positive controls and existing guards are covered by scratch mutations. [Base failures](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_204c/tmp/before_final.txt).
**Head.** tests/pi_engine/test_c198_evo.py — pytest exit 0, 3 passed, 0 failed. tests/pi_engine/test_c204_snapshot_registry.py — pytest exit 0, 41 passed, 0 failed. tests/pi_engine/test_c205_manifest_cache.py — pytest exit 0, 17 passed, 0 failed.
`test_c205_manifest_cache.py` passed 25/25 separate runs. [Repeat results](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_204c/tmp/repeat_results.txt).
One file per `~/easyicu_dev9/venv311/bin/python -m pytest -q --basetemp=$TMPDIR/bt_<n>` command with the requested PYTHONPATH. The module graph and offline walk smoke used `-m ""`. 386/388 file commands passed. [Every file and result](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_204c/tmp/suite_final.txt).
lint-imports and ruff check passed. Whole-file ruff format check flags inherited formatting in the product files. The changed test files pass formatting.
`tools/pi_engine/run_engine_pi.sh DE1 "$TMPDIR/c204c-stub-final" --stub --synthetic` returned success with `source_binding: {"kind": "synthetic", "snapshot_id": null}`. [Stub result](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_204c/tmp/stub_final.txt).
Offline `tools/replay_manuscript_gates.py --corpus corpus83/corpus.json` on base and head found no newly blocked manuscripts, changed blocking reasons, or reduction in deliveries. [Replay comparison](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_204c/tmp/replay_compare.txt).

**S2015 mutations.** Every listed guard removal produced the expected failure in a scratch copy. [Complete mutation results](/home/zhuhb/workspace/claude-ws/_data/v6_97f508c6/s732h2/codex_204c/tmp/mutation_results.md).
| Guard removed | Failing assertion | Failing test(s) | Exit |
|---|---|---|---|
| duplicate JSON keys | expected registry refusal | test_registry_checks_do_not_touch_protected_paths[duplicate-key] | 1 |
| pair containment | expected registry refusal before protected path access | test_registry_checks_do_not_touch_protected_paths[evolve-nested], test_registry_checks_do_not_touch_protected_paths[held-out-nested] | 1 |
| cross-entry lexical-only check | assert no recorded access under held-out or baseline | test_registry_checks_do_not_touch_protected_paths[sibling] | 1 |
| registry SecureDirectory | expected registry refusal | test_registry_checks_do_not_touch_protected_paths[registry-parent] | 1 |
| registry owner | expected registry refusal | test_registry_checks_do_not_touch_protected_paths[registry-owner] | 1 |
| excluded resolve | expected path refusal | test_registry_checks_do_not_touch_protected_paths[excluded-link] | 1 |
| sealed path check | expected sealed-path refusal | test_registry_checks_do_not_touch_protected_paths[sealed-ref] | 1 |
| build_ref prefix | expected sealed-path refusal | test_registry_checks_do_not_touch_protected_paths[build-ref] | 1 |
| baseline ancestor check | expected sealed-path refusal | test_registry_checks_do_not_touch_protected_paths[baseline-ancestor] | 1 |
| checks after cache lookup | expected excluded, overlap and sealed refusals on unchanged binding | test_unchanged_cache_hit_rechecks_binding[excluded], test_unchanged_cache_hit_rechecks_binding[overlap], test_unchanged_cache_hit_rechecks_binding[sealed] | 1 |
| racy timestamp cutoff | assert cache empty for fresh signature | test_racy_timestamps_are_rehashed_until_aged[member], test_racy_timestamps_are_rehashed_until_aged[directory] | 1 |
| catalog ceiling | expected launch error before write | test_non_stub_catalog_ceiling_precedes_write | 1 |
| catalog stub exemption | assert stub launch completes | test_real_launch_records_evaluator_binding_with_oversized_stub_catalog | 1 |
| hosted evaluator refusal | expected PiCopilotError | test_hosted_service_refuses_evaluator_binding | 1 |
| role refusal code | assert refusal reason | test_held_out_snapshot[held_out], test_held_out_snapshot[dev] | 1 |
| cache role refusal code | expected role_not_allowed | test_changed_registry_entry_is_rechecked | 1 |
| canonical database | assert aliased source builds | test_evolve_binds_builds_rounded_aggregates_and_records_identity | 1 |
| EVO receipt guard | assert failed status and reason | test_model_run_requires_regular_run_receipt[missing], test_model_run_requires_regular_run_receipt[symlink] | 1 |
| cached directory signature | assert member rehashed after directory touch | test_touched_directory_rehashes | 1 |
| cache member-set check | assert cache empty with incomplete signatures | test_incomplete_or_unstable_signatures_are_not_cached[member-set] | 1 |
| cache post-hash signature check | assert cache empty with changed signatures | test_incomplete_or_unstable_signatures_are_not_cached[changed-during-hash] | 1 |
| miss eviction | assert third bind rehashes | test_signature_error_falls_back_to_full_verification | 1 |
| receipt source identity | assert receipt engine_identity source_binding | test_real_launch_records_evaluator_binding_with_oversized_stub_catalog | 1 |
Remaining suite failures appear in the per-file log. Affected files are test_a_saved_numerical_question_offers_its_quick_card_after_the_source_click.py, test_every_source_path_consumer_is_classified.py.
Every remaining failing test is already listed in `KNOWN_FAILURES.md`.
