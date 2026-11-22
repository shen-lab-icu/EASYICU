STATUS: STOP Windows HTTP first-red merge blocked by read policy

C64 fixture and snapshot fixes are in `bc9bcb1d4d2`. The reported tip `20b6af0e383` reproduced every listed failure. First-parent bisects used private detached worktrees and verified each identified merge's first parent.

## Failing first, classification, and mutation proof

| Test or case | First red and cause | Class, change, and scratch mutation result |
| --- | --- | --- |
| `test_every_route_and_mount_has_a_reviewed_boundary` | `649db02f703` C1 added Codex model selection. `6f9116de4b2` C19 added outcome confirmation. Both lacked inventory entries. | (b) Reviewed the account-authenticated catalog selection and the session-bound revisioned outcome edit in `tests/fixtures/hosted_route_inventory.json`. Removing either route registration failed observed vs. reviewed equality. |
| `test_pi_copilot_route_method_path_and_operation_name_snapshot` | Same C1 and C19 route additions. | (b) Added both methods, paths, and operation names in registration order in `test_webserver_route_contracts.py`. Removing either registration failed `actual == expected`. |
| Hosted recovery `stale_error / continue-reply` | `649db02f703` C1. The fake provider supplied credentials but lacked a model, so session setup recorded no connection pin. All four cases returned `pi_session_connection_unpinned` before reaching the intended refusal. | (b) Configured a synthetic model in `tests/support/pi_reply_continuation.py`. Removing the stale-error identity comparison failed the refusal status assertion. |
| Hosted recovery `stale_error / retry-unstarted` | Same C1 fixture mismatch. | (b) Same fixture. Removing the stale-error identity comparison failed the refusal status assertion. |
| Hosted recovery `wrong_recovery / continue-reply` | Same C1 fixture mismatch. | (b) Same fixture. Removing the recovery-kind comparison failed the refusal status assertion. |
| Hosted recovery `wrong_recovery / retry-unstarted` | Same C1 fixture mismatch. | (b) Same fixture. Removing the recovery-kind comparison failed the refusal status assertion. |
| `test_every_stop_card_has_a_forward_action_with_an_owner` | `9457220e9d2` C8 added a prompt-budget question-edit stop whose wrapped action opens a draft. C31 added a critique stop and C38/C43 gave critique and Writer stops conditional report-only authority. | (b) Updated `test_stop_next_actions.py` to expect the draft route and require the typed report-only action when authorized. Removing the question-edit classification failed the Node catalog assertion. Removing rewrite availability failed the no-action assertion, and removing the approved offer failed the typed-action assertion. |
| `test_layout_only_figure_qa_failure_delivers_watermarked_draft_pdf_bib_and_researcher_to_complete` | `45b5c04b897` C40 required the renderer appendix and its digest. The fixture lacked both, so the draft readiness axis was false. | (b) Used the complete shared renderer fixture in `tests/support/manuscript_delivery.py` and checked changed appendix bytes in `test_layout_only_figure_qa_delivery_projection.py`. Removing the digest comparison failed `manuscript_draft_with_open_items is False`. Removing the analysis-error check also failed the neighboring data/mixed-QA test's `analysis_validated is False` assertion. |
| `test_budgeted_metadata_client_uses_durable_slots[500]` | `eed2175f713` C39 made acquisition retries opt-in. All five tip reruns raised `MetadataProviderError` on the first HTTP failure. | (b) Opted into retry in `test_metadata_provider_worker.py`. All five reruns passed. Removing the failed-attempt state classification failed the `failed_usage_unknown` assertion. Disabling HTTP retry raised `MetadataProviderError` before selection. Removing successful slot release failed the slot-cleanup assertion for `[200]`. |
| `test_synthetic_laptop_acceptance_over_http[False]` | Blocked at both bounds. `D14_METAVISION_TABLES` denied the fixture's synthetic CSV creation at `tests/support/windows_laptop_demo.py:26`. | Environment blocker. `report["failures"] == []` failed with `PermissionError` and `demo_exports_unavailable_for_web`. No change or mutation. |
| `test_synthetic_laptop_acceptance_over_http[True]` | Same denial at both bounds. | Environment blocker. The same assertion also recorded `demo_exports_unavailable_for_research`. No change or mutation. |

## Verification

Each file ran in its own pytest process using the equivalent of the command below, with normal diagnostics captured and a sanitized result retained.

```bash
PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest \
  -m "" -p no:cacheprovider --basetemp="$TMPDIR/bt_<n>" <test-file>
```

- Group B named files passed except the two full-source Windows HTTP cases. The Windows child-process cleanup case passed. Nine of the eleven reported red cases are now green.
- Adjacent files passed. `test_hosted_route_data_boundary.py`, `test_metadata_provider_worker_file_fallback.py`, `test_pi_reply_continuation.py`, `test_a_report_the_writer_never_reached_can_be_written_again.py`, `test_c39_foundation_retry.py`, `test_manuscript_editorial_draft_delivery.py`, `test_recorded_definition_host_repair.py`.
- Governance files passed. `test_static_architecture_policy.py`, `test_research_agent_module_graph.py`, `test_repository_hygiene.py`, `test_arch_measure.py`, `test_package_dependency_directions.py`, `test_execution_kernel_identity.py`.
- `~/easyicu_dev9/venv311/bin/ruff check --no-cache <changed-python-files>` and `git diff --check` passed.
- No product gate changed. The archived corpus replay requirement did not apply. No JS owner changes are needed for the green stop-card and draft projections.
- Both Windows variants passed a scratch-only diagnostic omitting the guarded synthetic MetaVision source at `91f95e9afc8` and `20b6af0e383`. The full-source first-red merge and product cause remain unverified. The read guard stayed enabled. The full segmented suite remains a lead merge gate.
