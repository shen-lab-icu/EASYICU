#!/usr/bin/env python3
"""Run the executable JS contract tests in tests/js/.

Each harness takes the owner file(s) it exercises as positional arguments
(``process.argv[2]`` onward) and stubs ``window`` before loading them. That
contract was never written down anywhere: CI wires up exactly one of them, and
the other twenty could only be run by whoever remembered the argument list. A
test that cannot be invoked is not a test, so the mapping lives here.

    python tools/run_js_contracts.py              # all of them
    python tools/run_js_contracts.py patient      # substring filter

Order matters where a harness requires its files in stages (see
study_context_lifecycle), so the lists below are positional, not sets.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests" / "js"
JS = ROOT / "src" / "easyicu" / "webserver" / "static" / "js"

CONTRACTS: dict[str, list[str]] = {
    "guided_pi_plan_forward_invariant.test.js": [
        "html-escape.js", "screens-guided-pi-plan-decisions.js", "screens-guided-pi-target-trial.js",
        "screens-guided-pi-confirmation-data.js",
        "screens-guided-pi-confirmation.js", "screens-guided-pi-plan-actions.js",
    ],
    "c167_extraction_memory_setting.test.js": [],
    "c110_manuscript_editorial_appendix.test.js": [],
    "cohort_clinical_semantics.test.js": [],
    "custom_cohort_grouping.test.js": [],
    "settings_control_truth.test.js": [],
    "scientific_readiness_reader.test.js": [],
    "guided_pi_artifact_label_restore.test.js": [],
    "guided_pi_non_executable_proposal.test.js": [],
    "skill_package_import.test.js": [],
    "skill_import_activation.test.js": [],
    "guided_pi_idea_source_network.test.js": [],
    "storage_and_remembered_keys.test.js": [],
    "ui_codes_read_in_the_ui_language.test.js": [],
    "data_preparation_plan.test.js": [],
    "pi_account_model_runtime.test.js": [],
    "pi_action_authorization_receipts.test.js": [],
    "pi_endpoint_nudge.test.js": [],
    "pi_runner_endpoint_completion.test.js": [],
    "pi_runner_guard_budget.test.js": [],
    "pi_outbound_effort.test.js": [],
    "pi_personalization.test.js": [],
    "model_request_receipts.test.js": [],
    "figure_format_downloads.test.js": [],
    "guided_pi_conversation_model.test.js": [],
    "guided_pi_draft_update_failure.test.js": [],
    "guided_pi_partial_preparation_scope.test.js": [],
    "guided_pi_deferred_input_scope.test.js": [],
    "guided_pi_deferred_review_handoff.test.js": [],
    "pi_draft_repair.test.js": [],
    "host_study_extraction_turn.test.js": [],
    "guided_pi_ux_recovery.test.js": [],
    "reply_continuation.test.js": [],
    "workspace_runtime_qa.test.js": [],
    "pi_workspace_resources_ux.test.js": [],
    "guided_pi_audit_model_binding.test.js": [
        "screens-guided-pi-model-menu.js",
        "screens-guided-pi-header.js",
        "screens-guided-pi-session-view.js",
    ],
    "guided_pi_result_append.test.js": [],
    "guided_pi_append_evidence.test.js": [],
    "guided_pi_article_addition_claims_no_manuscript.test.js": [],
    "guided_pi_result_next_steps.test.js": [
        "html-escape.js", "screens-guided-pi-run-outcome.js", "screens-guided-pi-events.js",
    ],
    "guided_pi_stop_buttons.test.js": [
        "html-escape.js", "product-labels.js", "screens-guided-pi-run-stop.js", "screens-guided-pi-events.js",
        "screens-guided-pi-plan-actions.js",
    ],
    "guided_pi_codex_relogin.test.js": [
        "html-escape.js", "screens-guided-pi-provider-control.js",
        "screens-guided-pi-run-stop.js", "screens-guided-pi-events.js",
    ],
    "guided_pi_idea_exploration_hold.test.js": [
        "html-escape.js", "product-labels.js", "screens-guided-pi-confirmation-data.js",
        "screens-guided-pi-confirmation.js", "screens-guided-pi-quick-answers.js",
        "screens-guided-pi-plan-actions.js",
    ],
    "guided_pi_clinical_card.test.js": [
        "html-escape.js", "product-labels.js", "screens-guided-pi-confirmation-data.js", "screens-guided-pi-confirmation.js",
    ],
    "guided_pi_exposure_choice_regeneration.test.js": [
        "screens-guided-pi-plan-actions.js",
    ],
    # Loads its four guided PI owners directly; takes no arguments.
    "guided_pi_target_trial_treatment_choice.test.js": [],
    "guided_pi_typed_clarification_defaults.test.js": [
        "screens-guided-pi-plan-decisions.js",
        "screens-guided-pi-target-trial.js",
        "screens-guided-pi-question-requirements.js",
        "screens-guided-pi-confirmation-data.js",
        "screens-guided-pi-confirmation.js",
    ],
    "guided_pi_registered_source_choices.test.js": ["screens-guided-pi-data-consent.js"],
    "guided_pi_plan_card_forward_actions.test.js": [
        "html-escape.js",
        "screens-agent-reader-vocab.js",
        "screens-guided-pi-plan-decisions.js",
        "screens-guided-pi-confirmation-data.js",
        "screens-guided-pi-confirmation.js",
        "screens-guided-pi-events.js",
    ],
    "guided_pi_host_bindings_and_arrangement_card.test.js": [
        "html-escape.js",
        "screens-agent-reader-vocab.js",
        "screens-guided-pi-plan-decisions.js",
        "screens-guided-pi-confirmation-data.js",
        "screens-guided-pi-confirmation.js",
        "screens-guided-pi-events.js",
    ],
    "guided_pi_capability_gap_names_requirement.test.js": [
        "html-escape.js",
        "screens-agent-reader-vocab.js",
        "screens-guided-pi-confirmation-data.js",
    ],
    "guided_pi_outcome_scope_card.test.js": [
        "html-escape.js",
        "screens-agent-reader-vocab.js",
        "screens-guided-pi-plan-decisions.js",
        "screens-guided-pi-outcome-scope.js",
        "screens-guided-pi-confirmation-data.js",
        "screens-guided-pi-confirmation.js",
        "screens-guided-pi-events.js",
    ],
    "guided_pi_recommended_outcome_confirmation.test.js": [
        "html-escape.js",
        "screens-guided-pi-outcome-scope.js",
        "screens-guided-pi-confirmation-data.js",
        "screens-guided-pi-confirmation.js",
        "screens-guided-pi-plan-actions.js",
    ],
    "guided_pi_plan_decision_options.test.js": [
        "html-escape.js",
        "screens-agent-reader-vocab.js",
        "screens-guided-pi-plan-decisions.js",
        "screens-guided-pi-confirmation-data.js",
        "screens-guided-pi-confirmation.js",
        "screens-guided-pi-events.js",
    ],
    "guided_pi_typed_plan_option_once.test.js": [
        "html-escape.js",
        "screens-agent-reader-vocab.js",
        "screens-guided-pi-plan-decisions.js",
        "screens-guided-pi-confirmation-data.js",
        "screens-guided-pi-confirmation.js",
    ],
    "guided_pi_covariate_and_roster_decisions.test.js": [
        "html-escape.js",
        "screens-agent-reader-vocab.js",
        "screens-guided-pi-plan-decisions.js",
        "screens-guided-pi-confirmation-data.js",
        "screens-guided-pi-confirmation.js",
        "screens-guided-pi-events.js",
    ],
    "guided_pi_capability_downgrade_options.test.js": [
        "html-escape.js",
        "screens-agent-reader-vocab.js",
        "screens-guided-pi-plan-decisions.js",
        "screens-guided-pi-confirmation-data.js",
        "screens-guided-pi-confirmation.js",
        "screens-guided-pi-events.js",
    ],
    "guided_pi_audit_detail_copy.test.js": [],
    "guided_pi_extraction_terminal.test.js": [],
    "guided_pi_source_picker_stability.test.js": [],
    "guided_pi_demo_raw_planning.test.js": [],
    "guided_pi_demo_source_reconfirm.test.js": [],
    "guided_pi_quick_answers.test.js": [],
    "guided_pi_quick_answer_cards.test.js": ["screens-guided-pi-source-adjustments.js", "screens-guided-pi-quick-answers.js"],
    "guided_pi_multi_database_cards.test.js": ["screens-guided-pi-source-adjustments.js", "screens-guided-pi-multi-database.js"],
    "guided_pi_audit_desktop_copy.test.js": [],
    "guided_pi_message_queue.test.js": ["screens-guided-pi-message-queue.js"],
    # engine=pi run view and Settings engine card; mocks the engine-run endpoints itself.
    "guided_pi_engine_ui.test.js": [
        "html-escape.js", "screens-guided-pi-markdown.js",
        "screens-guided-pi-engine.js", "screens-settings-pi-engine.js",
    ],
    "guided_pi_task_table.test.js": ["screens-guided-pi-modules.js", "screens-guided-pi-task-table.js"],
    "windowed_summary_copy.test.js": ["screens-guided-pi-error-text.js"],
    "audit_regressions_20260915.test.js": [],
    "agent_render_security.test.js": ["screens-agent-render.js", "screens-agent-report-reader.js"],
    "composer_keyboard.test.js": ["composer-keyboard.js"],
    "app_boot_watchdog.test.js": ["app-boot-watchdog.js", "app.js"],
    "app_route_transition_bound.test.js": ["app.js", "api.js"],
    "registered_source_reselect.test.js": ["api.js"],
    "guided_startup_typed_stop.test.js": ["screens-guided-startup.js"],
    "copilot_history.test.js": [],
    "guided_pi_audit_recovery_choices.test.js": [],
    "credentialed_egress_copy.test.js": [
        "database-names.js",
        "screens-guided-pi-error-text.js",
        "screens-guided-pi-hosted.js",
        "screens-help.js",
    ],
    "crossdb_job_continuity.test.js": ["screens-viz-crossdb-job-continuity.js"],
    "guided_pi_model_menu_order.test.js": ["screens-guided-pi-model-menu.js"],
    "crossdb_progress_owner.test.js": ["screens-viz-crossdb-progress.js", "database-names.js"],
    "crossdb_raw_scope.test.js": ["screens-viz-crossdb-raw.js"],
    "crossdb_results_owner.test.js": ["screens-viz-crossdb-results.js"],
    "crossdb_setup_owner.test.js": ["screens-viz-crossdb-setup.js"],
    "crossdb_source_choice.test.js": ["screens-viz-crossdb-source.js"],
    "e2_reports_security.test.js": [
        "screens-guided-pi-modules.js",
        "screens-guided-pi-analysis-report.js",
        "screens-guided-pi-article-report.js",
    ],
    "extraction_embedded_scroll.test.js": [
        "screens-guided-pi-modules.js",
        "screens-extraction-embedded.js",
    ],
    "extraction_embedded_handoff.test.js": [
        "screens-guided-pi-modules.js",
        "screens-extraction-embedded.js",
    ],
    "extraction_icd_source_binding.test.js": ["screens-icd.js"],
    "guided_pi_audit_report_labels.test.js": [],
    "guided_pi_source_adjustments.test.js": [],
    "guided_pi_skill_attach.test.js": [],
    "guided_pi_slash_menu.test.js": [],
    "guided_pi_idea_freeze.test.js": [],
    "guided_pi_first_stay_refusal_card.test.js": [],
    "guided_pi_held_plan_freeze.test.js": [],
    "guided_pi_mentions.test.js": [],
    "guided_pi_search.test.js": [],
    "guided_pi_usage.test.js": [],
    "guided_pi_attention.test.js": [],
    "guided_pi_run_trust.test.js": [],
    "guided_pi_project_open.test.js": [],
    "help_whats_new.test.js": [],
    "help_update_notice.test.js": [],
    "skills_tools.test.js": [],
    "dictionary_study_types.test.js": [],
    "dictionary_lineage_integrity.test.js": [],
    "guided_pi_review_items.test.js": [],
    "guided_pi_result_followups.test.js": [],
    "settings_personalization.test.js": [],
    "attached_skills.test.js": [],
    "turn_mentions.test.js": [],
    "guided_pi_claim_lineage_chain.test.js": [],
    "guided_pi_evidence_cache_identity.test.js": [],
    "guided_pi_evidence_restore.test.js": [],
    "evidence_preview_security.test.js": [
        "screens-guided-pi-modules.js",
        "screens-guided-pi-evidence-preview.js",
    ],
    "extraction_job_continuity.test.js": ["screens-extraction-job-continuity.js"],
    "extraction_hosted_workspace.test.js": [
        "screens-extraction.js",
        "screens-extraction-hosted.js",
        "html-escape.js",
    ],
    "extraction_study_roundtrip.test.js": ["screens-extraction-study-context.js"],
    "guided_gate_state.test.js": ["screens-guided-contracts.js"],
    "guided_classic_exit.test.js": [],
    "guided_pi_audit_source_scope.test.js": [],
    "guided_folder_dialog.test.js": [],
    # Loads both dedicated Copilot data-view owners itself; takes no arguments.
    "guided_pi_data_workbench.test.js": [],
    "guided_pi_conversation_timeline.test.js": ["screens-guided-pi-activity.js"],
    "guided_pi_trace_language.test.js": [],
    "guided_pi_job_projection.test.js": [],
    # Rows, then the step workbench: activity owns rows, step-detail the
    # step's Input/Output, source-view the tabs and the code renderer.
    "guided_pi_step_detail.test.js": [
        "screens-guided-pi-activity.js",
        "screens-guided-pi-step-detail.js",
        "screens-guided-pi-source-view.js",
    ],
    # Explicit owner list (E-P2-11): no "." directory marker — every file the
    # harness loads is named here, including product-labels.js, so a rename
    # or deletion fails fast in main()'s existence check instead of silently
    # changing what the harness resolves from the directory.
    "guided_pi_study_results.test.js": [
        "screens-guided-pi-modules.js",
        "screens-guided-pi-error-text.js",
        "screens-guided-pi-resources.js",
        "screens-guided-pi-access.js",
        "screens-guided-pi-study-workspace.js",
        "screens-guided-pi-run-outcome.js",
        "product-labels.js",
        "screens-guided-pi-preview.js",
        "screens-guided-pi-events.js",
        "screens-guided-pi-aside.js",
        "screens-guided-pi-header.js",
    ],
    # The conversation's record lines, rail state, run-file coordinates, stale
    # gate and host-action replay, through the real owners.
    "guided_pi_decision_records.test.js": [
        "html-escape.js",
        "screens-guided-pi-data-consent.js",
        "screens-guided-pi-decision-records.js",
        "screens-agent-reader-vocab.js",
        "screens-agent-report-reader.js",
        "screens-agent-render.js",
        "screens-guided-pi-run-files.js",
        "screens-guided-pi-study-workspace.js",
        "screens-guided-pi-plan-decisions.js",
        "screens-guided-pi-confirmation-data.js", "screens-guided-pi-confirmation.js",
        "screens-guided-pi-activity.js",
        "screens-guided-pi-transcript.js",
        "screens-guided-pi-session-view.js",
    ],
    # One agent turn: the opening sentence and trace (activity, job
    # narration), the running top bar, the stop block, the run-file table,
    # the answer card and rail, and the step's Input/Output.
    "guided_pi_turn_layout.test.js": [
        "html-escape.js",
        "screens-guided-pi-error-text.js",
        "screens-guided-pi-job-narration.js",
        "screens-guided-pi-activity.js",
        "screens-guided-pi-header.js",
        "screens-guided-pi-run-stop.js",
        "screens-agent-reader-vocab.js",
        "screens-agent-report-reader.js",
        "screens-agent-render.js",
        "product-labels.js",
        "screens-guided-pi-resources.js",
        "screens-guided-pi-run-files.js",
        "screens-guided-pi-run-outcome.js",
        "screens-guided-pi-step-detail.js",
        "screens-guided-pi-source-view.js",
        "screens-guided-pi-message-actions.js",
        "screens-guided-pi-session-view.js",
    ],
    "guided_pi_run_files_manuscript.test.js": [
        "screens-guided-pi-modules.js",
        "html-escape.js",
        "screens-guided-pi-error-text.js",
        "screens-guided-pi-resources.js",
        "screens-agent-reader-vocab.js",
        "screens-agent-report-reader.js",
        "screens-agent-render.js",
        "product-labels.js",
        "screens-guided-pi-run-files.js",
    ],
    # Requires the module registry and the access owner.
    "guided_pi_access.test.js": [
        "screens-guided-pi-modules.js",
        "html-escape.js",
        "screens-guided-pi-access.js",
    ],
    # Requires the popover owner, the module registry, and the events and
    # study-workspace owners; reads the shell as text.
    "guided_pi_menu_actions.test.js": [
        "popover-menus.js",
        "screens-guided-pi-modules.js",
        "screens-guided-pi-events.js",
        "screens-guided-pi-study-workspace.js",
        "screens-guided-pi.js",
    ],
    # Requires the module registry and the data-binding owner; reads the shell as text.
    "guided_pi_question_carry.test.js": [
        "screens-guided-pi-modules.js",
        "screens-guided-pi-data-binding.js",
        "screens-guided-pi.js",
    ],
    "guided_pi_job_recovery.test.js": ["screens-guided-pi.js"],
    "guided_pi_study_readings.test.js": [
        "database-names.js", "html-escape.js", "screens-agent-reader-vocab.js",
        "screens-guided-pi-question-requirements.js", "screens-guided-pi-study-readings.js",
        "screens-guided-pi-target-trial-copy.js", "screens-guided-pi-target-trial.js",
        "screens-guided-pi-confirmation-data.js", "screens-guided-pi-confirmation.js", "screens-guided-pi-error-text.js",
        "screens-guided-pi-source-adjustments.js",
    ],
    "guided_pi_study_family_pin_note.test.js": ["screens-guided-pi-study-readings.js"],
    "guided_pi_robustness_variant_stop_copy.test.js": [],
    "guided_pi_restored_requirement_line.test.js": ["screens-guided-pi-question-requirements.js"],
    "guided_pi_design_gap_requirement_line.test.js": ["screens-guided-pi-question-requirements.js"],
    # Requires the module registry, the data-binding and host-jobs owners,
    # and the StudyContext store they write through.
    "guided_pi_study_switch.test.js": [
        "screens-guided-pi-modules.js",
        "screens-guided-pi-data-binding.js",
        "screens-guided-pi-host-jobs.js",
        "study-context.js",
        "screens-guided-pi.js",
        "screens-guided-pi-preview.js",
    ],
    "guided_pi_run_answer_group_names.test.js": [],
    "guided_pi_provider_stop_copy.test.js": [],
    "guided_pi_unreadable_package_stop_copy.test.js": [],
    "guided_pi_compile_loop_stop_card.test.js": [],
    "guided_pi_source_binding_stop_copy.test.js": [],
    "guided_pi_connection_test_message_copy.test.js": [],
    "guided_pi_demo_walkthrough.test.js": [
        "html-escape.js", "screens-guided-pi-demo.js", "screens-guided-pi-demo-trace.js", "screens-guided-pi-demo-walkthrough.js",
    ],
    "guided_pi_stratified_answer_labels.test.js": [],
    "guided_pi_run_answer.test.js": [
        "screens-agent-reader-vocab.js",
        "screens-guided-pi-modules.js",
        "screens-guided-pi-resources.js",
        "screens-guided-pi-result-summary.js",
        "screens-guided-pi-run-answer.js",
        "screens-guided-pi-run-outcome.js",
        "screens-guided-pi-activity.js",
        "screens-guided-pi-transcript.js",
    ],
    "guided_pi_run_answer_loading.test.js": [],
    "quick_answer_offer_recovery.test.js": [],
    # Loads the module registry and plan-confirmation owner itself; takes no arguments.
    "guided_plan_resource_authority.test.js": [],
    "guided_pi_outcome_confirmation.test.js": [],
    "guided_pi_inline_decisions.test.js": [],
    "guided_pi_pending_plan_checks.test.js": [
        "screens-guided-pi-plan-actions.js",
        "html-escape.js", "screens-guided-pi-confirmation-data.js",
        "screens-guided-pi-confirmation.js", "screens-guided-pi-plan-decisions.js",
        "screens-guided-pi-question-requirements.js",
    ],
    "guided_pi_next_step_choices.test.js": [],
    # Reads the host-jobs owner itself; takes no arguments.
    "guided_pi_host_jobs.test.js": [],
    "guided_pi_modules.test.js": ["screens-guided-pi-modules.js"],
    # Requires the popover owner; reads the two repainting consumers as text.
    "popover_keep_open.test.js": [
        "popover-menus.js",
        "screens-guided-pi.js",
        "screens-guided-pi-study-workspace.js",
    ],
    # Requires the popover owner; takes no other files.
    "popover_fit.test.js": ["popover-menus.js"],
    "popover_pointer_focus.test.js": ["popover-menus.js"],
    "viz_embedded_workbench.test.js": [],
    "guided_idea_flow.test.js": ["screens-guided-idea.js"],
    "guided_project_handoff.test.js": [
        "product-labels.js",
        "screens-guided-projects.js",
    ],
    "guided_workflow_copy.test.js": [
        "screens-guided-pi-modules.js",
        "screens-guided-pi-aside.js",
    ],
    "guided_side_panels.test.js": ["screens-guided-panels.js"],
    "progressive_compile_stop_copy.test.js": [],
    # Reads the whole js/ directory itself; takes no arguments.
    "job_continuity_404.test.js": [],
    "guided_pi_audit_stage_labels.test.js": [],
    "manuscript_reader_navigation.test.js": ["screens-guided-pi-preview.js"],
    "method_skills_hub.test.js": ["screens-skills.js"],
    "research_workflows_hub.test.js": [],
    "prediction_external_reader_labels.test.js": [],
    "skill_copy_hub.test.js": ["screens-skills.js"],
    "method_skill_package_view.test.js": ["screens-skills-implementation.js", "screens-skills.js"],
    "skills_implementation.test.js": ["screens-skills-implementation.js", "screens-skills.js"],
    "report_progress_refresh.test.js": ["screens-guided-pi-childjob.js"],
    "patient_browse_owners.test.js": [
        "screens-viz-patient-navigation.js",
        "screens-viz-patient-tables.js",
    ],
    "patient_demo_fidelity.test.js": [
        "data-catalog.js",
        "screens-viz-demo.js",
    ],
    "patient_demo_sources_owner.test.js": ["screens-viz-patient-demo-sources.js"],
    "source_kind_identity.test.js": [],
    "patient_echarts_owner.test.js": ["screens-viz-patient-charts.js"],
    "patient_feature_loader_owner.test.js": ["screens-viz-patient-feature-loader.js"],
    "patient_scope_truth.test.js": ["screens-viz-patient-overview.js"],
    "patient_series_owner.test.js": [
        "data-catalog.js",
        "screens-viz-demo.js",
        "screens-viz-patient-features.js",
        "screens-viz-patient-series.js",
    ],
    "product_labels.test.js": ["product-labels.js"],
    "project_title_projection.test.js": [
        "product-labels.js",
        "screens-agent-study-context.js",
    ],
    "provider_transient_retry.test.js": [
        "../../pi_copilot/node_app/src/main.mjs",
        "../../pi_copilot/node_app/src/shell-budget.mjs",
        "../../pi_copilot/node_app/src/event-projection.mjs",
        "../../pi_copilot/node_app/src/provider-retry.mjs",
    ],
    "dictionary_hosted_instance.test.js": ["database-names.js", "screens-dict.js"],
    "dictionary_variant_fold.test.js": ["database-names.js", "screens-dict.js"],
    "dictionary_unsupported_outcome.test.js": ["database-names.js", "screens-dict.js"],
    "dictionary_structural_unavailability.test.js": ["database-names.js", "screens-dict.js"],
    "dictionary_substitutes_and_study_view.test.js": [
        "html-escape.js", "database-names.js", "study-family-names.js", "screens-dict-studies.js", "screens-dict.js",
    ],
    "review_echarts_owners.test.js": [
        "screens-viz-echarts.js",
        "screens-viz-crossdb-charts.js",
        "screens-viz-cohort-charts.js",
    ],
    "review_screens_zh_labels.test.js": [
        "data-catalog.js",
        "screens-viz-demo.js",
        "screens-viz-patient-features.js",
        "screens-viz-patient-series.js",
        "screens-viz-patient-navigation.js",
        "screens-viz-patient-overview.js",
        "screens-viz-patient.js",
        "screens-viz-cohort-survival.js",
        "screens-viz-cohort-view.js",
        "screens-viz-cohort.js",
    ],
    "run_context_race.test.js": ["screens-agent-study-context.js"],
    "skills_hub_catalog.test.js": ["screens-skills.js"],
    "study_context_lifecycle.test.js": [
        "study-context.js",
        "screens-viz-study-context.js",
        "screens-guided-study-context.js",
        "screens-agent-study-context.js",
        "product-labels.js",
    ],
    "guided_pi_audit_message_actions.test.js": [],
    "technical_report_security.test.js": [
        "screens-guided-pi-modules.js",
        "screens-guided-pi-technical-report.js"
    ],
    "guided_pi_audit_answer_shapes.test.js": [],
    "guided_pi_audit_review_copy.test.js": [],
    "guided_pi_math_readability.test.js": [],
    "guided_pi_research_draft.test.js": [],
    "guided_pi_research_draft_comparison.test.js": [],
    "guided_pi_session_navigation.test.js": [],
    "pi_attempt_recovery_ui.test.js": [],
    "pi_csv_file_card.test.js": [],
    "pi_first_artifact_entry.test.js": [],
    "pi_turn_failure_copy.test.js": [],
}


def main(argv: list[str]) -> int:
    needle = argv[1] if len(argv) > 1 else ""

    on_disk = {path.name for path in TESTS.glob("*.test.js")}
    missing = on_disk - set(CONTRACTS)
    assert not missing, f"contract tests with no argument list here: {sorted(missing)}"
    stale = set(CONTRACTS) - on_disk
    assert not stale, f"argument lists for tests that no longer exist: {sorted(stale)}"

    failed: list[str] = []
    for name in sorted(CONTRACTS):
        if needle and needle not in name:
            continue
        owners = [JS / owner for owner in CONTRACTS[name]]
        for owner in owners:
            assert owner.exists(), f"{name}: {owner.name} does not exist"
        result = subprocess.run(
            ["node", str(TESTS / name), *[str(owner) for owner in owners]],
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        if result.returncode == 0:
            print(f"  ok   {name}")
            continue
        failed.append(name)
        print(f"  FAIL {name}")
        print("       " + (result.stderr or result.stdout).strip().replace("\n", "\n       "))

    print(f"\n{len(failed)} failing of {len(CONTRACTS) if not needle else '(filtered)'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
