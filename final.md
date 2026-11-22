STATUS: DONE

Product and test commit `240f9ebd37e` on `s732/c65`.

## Cause and changes

- C40 merge `45b5c04b8` is the lead's first red after `9a70a9ed5`. The diff adds `_editorial_delivery_failure` in `completion.py:285`. It requires a digest-bound audit appendix alongside the watermarked PDF and BibTeX. The original projection fixture supplied neither the appendix nor its digest.
- Decision (a), with a stale fixture as well. `reporting/write_phase.py:3710` recognized layout-only QA for watermarking but did not trigger rendering or guarantee a bibliography. It now uses the existing QA classification to render the review PDF and BibTeX, even when optional rendering is off. The PDF receipt binds the canonical empty BibTeX when the run has no citable references.
- `reporting/manuscript_draft_delivery.py:994` emits typed layout reason codes after readiness validation. `webserver/agent_pipeline_runs.py:4555` carries those codes to the run gate. Explicit web deliverable selections still govern which downloads are offered.
- `tests/support/manuscript_delivery.py` supplies the synthetic audit appendix and its receipt entry. The webserver regression checks actual projected download files and the researcher action. The new reporting regression enters `run_write_phase` with a synthetic bound draft and stubs the local compiler while retaining TeX generation, renderer receipt writing, and the completion checks.

## Failing first and S2015 mutation proof

- Base webserver target failed at the original `test_layout_only_figure_qa_delivery_projection.py:248`, where `axes["manuscript_draft_with_open_items"] is True` evaluated false. Updated target PASS.
- New write-phase regression failed on base production at `test_layout_only_figure_qa_write_phase_delivery.py:87`, `receipt_path.is_file()`. Updated regression PASS.
- Scratch mutation, write-phase regression. Removing layout QA from the review export condition FAILED `receipt_path.is_file()`. Removing the empty BibTeX receipt binding FAILED `receipt["bibliography"] == {...}`.
- Scratch mutations, webserver layout-only test. Removing layout reason-code emission or removing its web axes projection each FAILED the typed `gate["manuscript_outcome"]` assertion.
- Scratch mutation, webserver data/mixed QA test. Removing the data-class visual-finding block from analysis readiness FAILED `axes["analysis_validated"] is False`.

## Verification

- One file per command with `PYTHONPATH="$PWD/src:$PWD:$RUN_WW3_GUARD" ~/easyicu_dev9/venv311/bin/python -m pytest -q <file> --basetemp="$TMPDIR/bt_<n>"`. Added `-m ""` for `test_research_agent_module_graph.py`. Per-file commands are reconstructible from basetemp indexes and paths in `$TMPDIR/c65-specified-matrix.tsv` and `$TMPDIR/c65-adjacent-matrix.tsv`. Failing-first and mutation assertions are in `$TMPDIR/c65-base-*.log` and `$TMPDIR/c65-mutation-*.log`.
- PASS reporting files `test_layout_only_figure_qa_write_phase_delivery.py`, `test_manuscript_editorial_draft_delivery.py`, `test_editorial_critique_delivery.py`, `test_registered_writer_fallback_delivery.py`, `test_u31_manuscript_host_convergence.py`, `test_u40_host_convergence_and_claim_feedback.py`, `test_c31_manuscript_delivery.py`, `test_reporting_write_phase_boundary.py`, `test_pdf_render.py`.
- PASS smoke run of the write-phase regression in scratch with the local TeX compiler enabled (`bt_36`). `pdftotext -layout` confirmed the compiled PDF contains `NOT FOR SUBMISSION`.
- PASS webserver target, `test_agent_pipeline_result_projection.py`, `test_agent_pipeline_runtime_sensitivity_defaults.py`, `test_editorial_draft_with_open_items_projection.py`, `test_manuscript_audit_appendix_document.py`, `test_research_job_recovery.py`, `test_truncated_plan_delivery_projection.py`, and `copilot/test_pi_copilot_analysis_projection.py`. The `test_agent_pipeline_runs*.py` glob has no match at base.
- PASS `test_static_architecture_policy.py`, `test_research_agent_module_graph.py`, `test_repository_hygiene.py`, `test_arch_measure.py`, `test_package_dependency_directions.py`, and `test_execution_kernel_identity.py`. Ruff on touched Python files and `git diff --check` PASS.
- Same-directory direct importers ran file by file and passed apart from the webserver failures below. Each reproduced against base production in scratch and remains for merge-batch triage.
  - `test_a_descriptive_plan_binds_its_sources_patient_grouping.py` / `test_runtime_reads_the_study_family_beside_the_validated_variance` and `test_the_launch_declares_the_grouping_it_bound_after_preparation`.
  - `test_a_plan_that_needs_patient_groups_binds_them_or_stops.py` / `test_the_launch_hands_its_runtime_projection_the_owners_dependence`.
  - `test_metadata_provider_worker.py` / `test_budgeted_metadata_client_uses_durable_slots[500]`, transport returns `InternalServerError`.
  - `test_stop_next_actions.py` / `test_every_stop_card_has_a_forward_action_with_an_owner`, missing action for `manuscript_critique_blocked`.
  - `test_u28_covariate_bindings_and_stop_card_wiring.py` / `test_ambiguous_covariate_stop_projects_card_and_typed_button_enables_plan` and `test_absent_covariate_stop_drop_via_chat_tool_clears_card_and_enables_plan`, missing expected drop actions.
- S2023. No acceptance gate was added or tightened. Export is enabled for the closed layout-only class, and the existing appendix, PDF and references checks still decide delivery. The replay tool consumes the editorial item count and completion status, which the added reason-code field does not affect. The archive mapping was unavailable in this worktree, so there is no measured archive delta.
- Full segmented merge-batch run remains with the lead. No JS changes needed.
