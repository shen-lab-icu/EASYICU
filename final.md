STATUS: STOP governance owner files require scope expansion and archive build dependencies are unavailable offline

The historical tip `20b6af0e383` reproduced all 12 named red tests on this server. The handoff lists 12 unique nodes including the server-only archive test. The scoped repair `a8d4da113b8` makes 9 of them green. The two checklist paths now have separate ordering cases.

| Test | First red and classification | Change and scratch mutation result |
| --- | --- | --- |
| `test_every_data_reader_gates_exports_or_states_its_contract` | `3a2898c13b8` C50, bookkeeping | `test_export_reader_gates.py` declares the proof builder's archived-run fingerprint and footer contract. Removing the declaration fails `assert not unclassified`. |
| `test_acquire_limits_agent_catalog_to_configured_modules` | `eed2175f713` C39, fixture signature | `test_data_foundation.py` forwards `retry` from the catalog spy. Removing configured-module filtering fails the catalog roster assertion. |
| `test_outcome_free_acquisition_materialises_required_trajectory_concept` | `eed2175f713` C39, selection contract | Uses host-exact authority and synthetic concepts. Removing host-exact dispatch fails `result.blocked is False` on the rejected empty model response. |
| `test_required_trajectory_concept_missing_blocks_before_materialisation` | `eed2175f713` C39, selection contract | Asserts the typed missing concept and no model/materializer call. Removing host-exact dispatch fails the no-model-call assertion. Removing required-feature coverage fails `result.blocked is True`. |
| `test_the_checklist_snapshot_is_taken_after_the_phase_registers_its_own` | `0feaaa9a5de` U39, fixture marked the inlined registration | `test_the_checklist_sees_what_its_own_phase_produced.py` covers the delivered and blocked paths. Moving checklist persistence before causal audit fails the call-order assertion in each path. |
| `test_the_snapshot_is_the_same_digest_verified_kind` | `59618aeb9a7` C57, fixture pointed at the former owner | Tests the shared persistence owner with a registered and then tampered synthetic artifact. Reading raw registry records fails the tampered sensitivity-item status assertion. |
| `test_pipeline_writes_reviewer_report_by_default` | `1d6373a1fec` C31, fixture reaches a blocked Writer draft after the blocked-critique return was added | `test_reviewer.py` supplies a registered bound manuscript at the draft boundary, then runs actual delivery and finalization. Suppressing reviewer dispatch fails the Markdown report existence assertion. |
| `test_structured_retry_feedback_includes_validation_error_detail` | `d0a4e8673d2` C18, obsolete input-echo expectation | `test_structured_retry.py` asserts the field and allowed value plus absence of the rejected value. Restoring input echo fails the redaction assertion. |
| `test_every_zero_inbound_module_has_an_explicit_disposition` | Red at `91f95e9afc8`, bookkeeping | `docs/research_agent_capability_inventory.md` covers `execution/runners/effect_scale.py` and `planning/revision_authority_registry.py`. Removing the entries fails the empty-findings assertion. |
| `test_large_test_modules_only_shrink` | Local pass at `91f95e9afc8` and RC3f's parent, first local red at `40f17570711` C37 | `test_plan_scientific_review.py` grew to 2719 lines against the 2712 limit. The split requires edits and test runs outside the named scope. The baseline stays at 2712. |
| `test_node_programs_are_never_passed_through_argv` | First local red at `09405d47b3a` U17, already red at `91f95e9afc8`. `f5fd4c418fe` U24 added the second harness. | `tests/webserver/test_editorial_draft_with_open_items_projection.py:354` and `tests/webserver/test_layout_only_figure_qa_delivery_projection.py:434` pass inline programs via argv. These harnesses require permission to edit and run. |
| `test_release_archives_preserve_reviewer_contract_and_package_data` | Server environment. Same failure at historical tip and unit tip. | The isolated source build fails at `tests/governance/test_release_archive_contract.py:112` because it cannot resolve the setuptools requirement from the offline environment. Archive content assertions were never reached. |

## Verification

Each file ran separately under the designated interpreter using `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD"`, `-m ""`, an isolated network namespace and `PIP_NO_INDEX=1`.

```bash
~/easyicu_dev9/venv311/bin/python -m pytest "$file" -q -m "" --basetemp="$TMPDIR/bt_$label" -p no:cacheprovider --show-capture=no --tb=short -r fEs
```

- First-parent checks used the same command with `-k`. Historical red and parent green were reproduced for the first-red changes above. Mutation results are recorded per test in the table.
- Named core files. `test_data_foundation.py` 22 passed. `test_the_checklist_sees_what_its_own_phase_produced.py` 7 passed, 1 corpus skip. `test_reviewer.py` 49 passed, 13 optional archive skips. `test_structured_retry.py` 21 passed. `test_capability_inventory_governance.py` 8 passed.
- Named governance files. `test_export_reader_gates.py` 7 passed. `test_test_organization.py` 9 passed, 2 failed. `test_release_archive_contract.py` 2 passed, 1 failed.
- Additional governance files. `test_static_architecture_policy.py` 2 passed. `test_research_agent_module_graph.py` 16 passed. `test_repository_hygiene.py` 5 passed. `test_arch_measure.py` 35 passed. `test_figure2_versioned_ci.py` 24 passed.
- `test_package_dependency_directions.py` 7 passed. `test_execution_kernel_identity.py` 9 passed. Ruff on all changed Python files and `git diff --check` passed.
- Total across requested files was 223 passed, 3 failed, 14 skipped. The wider segmented suite was outside this unit's run scope.

The change contains test fixtures and inventory entries. The acquisition rejection and both verified checklist refresh paths were checked against the existing product. No manuscript gate was added or tightened, so `tools/replay_manuscript_gates.py` was not run and corpus delivery deltas are unmeasured. The archive mount for the optional core replay tests was unavailable.
