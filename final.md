STATUS: STOP protected Figure 2 manifest needs a digest rebind

## E1 evidence

- E1_g6_leak `manifest.json:5125` reports `adm`, `age`, `sex`, and `cluster_robust`. In `manuscript_scaffold_bound.md:59`, `adm` is in the Methods baseline-availability sentence. At line 85, all three variable keys occur in the Results baseline sentence. The figure-label leak is `cluster_robust`.
- E1_g56_leak `manifest.json:5563` reports `cluster_robust` and `death` on the figure-label surface. The standalone cohort-flow renderer can print the raw concept as a stage label. The archive omits the SVG, so the exact `death` panel remains unverified.
- Both archives contain substantive raw and bound scaffolds and the audit-repair and critique receipts. Both lack the reader Markdown, SVG exports, and local recovery seed. The critique is blocked by `PipelineCritiqueFailSafe` in both.

## Changes

- `reporting/write_phase.py` projects registered names after numeric binding and before the reader gate. C31 projected the scaffold before host inserts and binding and protected exact source-fact lines. The final pass covers both late Results prose and bound Methods facts while keeping numeric markers and evidence links.
- `execution/runners/exposure_outcome_distribution_render.py` uses the registered covariance name in the rendered annotation and caption. C31 reached the caption but could not change text embedded in a previously exported figure. `cohort_flow_figure_executor.py` and `selection.py` now supply registered concept names when rendering stage labels.
- `webserver/stop_next_actions.py`, `agent_pipeline_runs.py`, and `pi_copilot/workflow.py` offer a typed action after a critique stop when the approved report source is available. Payload kind is `regenerate_manuscript`, label key is `stop_next_actions.regenerate_manuscript`, and params are `{"route":"report_only","requires_explicit_choice":true}`. The existing outcome button uses `report_rewrite_available` and submits `report_only` with the exact source run. The server retains the approved recovery configuration and checks the checkpoint and sealed inputs.
- The capability-gap test fixture now uses the real planner stop constructor and a matched source clause from the synthetic question. The old fixture also omitted `question_required=True` on the exception, which the card projection requires.

## Failing-first and scratch mutations

All new tests failed on the original product. The two capability-gap cases reproduced the failed status and missing decision card before the fixture change. All pass after the changes.

| Test | Removed guard in scratch | Failing check |
| --- | --- | --- |
| `test_late_host_prose_is_projected_before_the_reader_label_gate` | Post-binding prose projection | Expected label missing from Results |
| Same test | Unregistered-variable audit finding | Expected blocking prose finding missing |
| `test_cohort_flow_uses_registered_names_in_stage_labels` | Registered stage label lookup | Stage displays the raw name |
| `test_descriptive_figure_covariance_is_reader_text` | Covariance display lookup | SVG lacks the display name |
| `test_critique_rewrite_action_is_typed_and_uses_the_existing_report_button` | Typed critique action branch | Expected one action, received none |
| `test_critique_resume_requires_report_only_and_an_approved_checkpoint` | Critique eligibility in report-only resume | Expected checkpoint guard, received source refusal |
| `test_critique_keeps_the_approved_recovery_configuration` | Critique recovery-seed retention | Expected empty removal list |
| `test_capability_gap_confirmation_projects_user_card_with_forward_actions_and_never_exhausts` | Planner's `question_required=True` flag | Expected `plan_decision_pending`, received `failed` |
| `test_capability_gap_decision_compiles_and_records_via_service_and_chat_tool` | Same planner flag | `manifest["plan_decision"]` raised `KeyError` |

## Test commands and remaining verification

Each invocation used `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest -q --tb=short FILE --basetemp="$TMPDIR/BASE"`, one file per command. The architecture, module-graph, and rebound versioned checks also used `-m ""`.

| File | BASE | Result |
| --- | --- | --- |
| `tests/research_agent/reporting/test_c38_reader_label_surfaces.py` | `bt_19` | PASS |
| `tests/webserver/test_c38_manuscript_critique_rewrite.py` | `bt_17` | PASS |
| `tests/webserver/test_capability_gap_confirmation_card_and_exhaustion_receipt.py` | `bt_15` | PASS |
| `tests/governance/test_arch_measure.py` | `bt_21` | PASS |
| `tests/governance/test_research_agent_module_graph.py` | `bt_16` | PASS, acyclic |
| `tests/governance/test_figure2_versioned_ci.py` | `bt_10`, `bt_20` | Worktree digest mismatch. PASS after scratch-only digest rebind with identical roster. |

The benchmark manifest is protected by this unit's scope. A full E1 rerun was unavailable from the archived artifacts. Historical report-only attempts still depend on intact sealed source exhibits and recovery authority.
