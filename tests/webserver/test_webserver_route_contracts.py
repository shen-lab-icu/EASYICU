"""Registration contracts for native FastAPI route modules."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from fastapi import Request
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.routing import Mount

from easyicu.webserver import patient_drilldown
from easyicu.webserver.app import app
from easyicu.webserver.patient_drilldown import eligibility as patient_eligibility
from easyicu.webserver.routes import system
from easyicu.webserver.routes.agent import artifact_router as agent_artifact_router
from easyicu.webserver.routes.agent import control_router as agent_control_router
from easyicu.webserver.routes.copilot import router as copilot_router
from easyicu.webserver.routes.demo_sources import (
    catalog_router as demo_source_catalog_router,
)
from easyicu.webserver.routes.demo_sources import (
    submission_router as demo_source_submission_router,
)
from easyicu.webserver.routes.extraction import router as extraction_router
from easyicu.webserver.routes.guided import router as guided_router
from easyicu.webserver.routes.ideas import router as ideas_router
from easyicu.webserver.routes.jobs import lifecycle_router as job_lifecycle_router
from easyicu.webserver.routes.jobs import submission_router as job_submission_router
from easyicu.webserver.routes.local_data import router as local_data_router
from easyicu.webserver.routes.page_guide import router as page_guide_router
from easyicu.webserver.routes.pi_copilot import router as pi_copilot_router
from easyicu.webserver.routes.reviews import router as reviews_router
from easyicu.webserver.routes.study_contexts import router as study_contexts_router
from easyicu.webserver.routes.system import router as system_router
from easyicu.webserver.routes.workspaces import router as workspaces_router


EXPECTED_SYSTEM_ROUTES = [
    ("GET", "/api/health"),
    ("POST", "/api/client/boot-diagnostics"),
    ("GET", "/favicon.ico"),
    ("GET", "/api/catalog"),
    ("GET", "/api/catalog/lineage/{concept_id}"),
    ("GET", "/api/catalog/source-map/{database}"),
    ("GET", "/api/settings"),
    ("POST", "/api/settings"),
    ("POST", "/api/settings/reset"),
    ("GET", "/api/settings/codex-path"),
    ("POST", "/api/settings/codex-path/validate"),
    ("POST", "/api/settings/codex-path"),
    ("GET", "/api/capabilities"),
    ("GET", "/api/capabilities/research-workflows"),
    ("GET", "/api/capabilities/method-skills/{skill_id}/package"),
    ("POST", "/api/capabilities/tool-check"),
    ("POST", "/api/capabilities/zotero/search"),
    ("POST", "/api/capabilities/zotero/test"),
    ("POST", "/api/capabilities/zotero/source"),
    ("POST", "/api/capabilities/zotero/import"),
    ("POST", "/api/capabilities/audit-events"),
]

EXPECTED_SYSTEM_OPERATION_NAMES = [
    "health",
    "post_boot_diagnostics",
    "favicon",
    "catalog",
    "catalog_lineage",
    "catalog_source_map",
    "get_settings",
    "post_settings",
    "post_settings_reset",
    "get_codex_path",
    "post_codex_path",
    "post_codex_path",
    "get_capabilities",
    "get_research_workflows",
    "get_method_skill_package",
    "post_capability_tool_check",
    "post_capability_zotero_search",
    "post_capability_zotero_test",
    "post_capability_zotero_source",
    "post_capability_zotero_import",
    "post_capability_audit_events",
]

EXPECTED_GUIDED_ROUTES = [
    ("POST", "/api/guided/drafts", "post_guided_draft"),
    ("POST", "/api/guided/drafts/list", "post_guided_drafts_list"),
    ("POST", "/api/guided/drafts/remove", "post_guided_draft_remove"),
    ("DELETE", "/api/guided/drafts/remove", "delete_guided_draft_remove"),
    # Project notes live in the project's local folder (guided_sessions owner).
    ("GET", "/api/guided/projects/{project_id}/notes", "get_guided_project_notes"),
    ("POST", "/api/guided/projects/{project_id}/notes", "post_guided_project_notes"),
    ("POST", "/api/guided/session", "post_guided_session"),
    ("POST", "/api/guided/project/open", "post_guided_project_open"),
    ("POST", "/api/guided/message", "post_guided_message"),
    ("POST", "/api/guided/action", "post_guided_action"),
    ("POST", "/api/guided/sessions/list", "post_guided_sessions_list"),
]

EXPECTED_COPILOT_ROUTES = [
    ("POST", "/api/copilot/study-intent", "post_copilot_study_intent"),
    ("POST", "/api/copilot/sessions", "post_copilot_session"),
    ("POST", "/api/copilot/message", "post_copilot_message"),
    ("POST", "/api/copilot/action", "post_copilot_action"),
    ("POST", "/api/copilot/sessions/list", "post_copilot_sessions_list"),
]

EXPECTED_PI_COPILOT_ROUTES = [
    ("POST", "/api/copilot/pi/multi-database", "propose"),
    ("POST", "/api/copilot/pi/multi-database/follow-up", "followup"),
    ("POST", "/api/copilot/pi/multi-database/approve", "approve"),
    ("POST", "/api/copilot/pi/multi-database/cancel", "cancel"),
    ("GET", "/api/copilot/pi/multi-database/{batch_id}", "status"),
    ("GET", "/api/copilot/pi/projects/{project_id}/runs/{run_id}/append-options", "get_append_options"),
    ("GET", "/api/copilot/pi/projects/{project_id}/runs/{run_id}/follow-ups", "get_result_followups"),
    ("POST", "/api/copilot/pi/sessions/{session_id}/append-run", "post_append_run"),
    ("GET", "/api/copilot/pi/sessions/{session_id}/skills", "get_attachable_skills"),
    ("PUT", "/api/copilot/pi/sessions/{session_id}/draft-skills", "put_draft_skills"),
    ("GET", "/api/copilot/pi/projects/{project_id}/default-skills", "get_default_skills"),
    ("PUT", "/api/copilot/pi/projects/{project_id}/default-skills", "put_default_skills"),
    ("GET", "/api/copilot/pi/sessions/{session_id}/mentions", "search_mentions"),
    ("POST", "/api/copilot/pi/sessions/{session_id}/mentions/resolve", "resolve_mention"),
    ("PUT", "/api/copilot/pi/sessions/{session_id}/draft-mentions", "put_draft_mentions"),
    ("GET", "/api/copilot/pi/preferences", "get_preferences"),
    ("PATCH", "/api/copilot/pi/preferences", "update_preferences"),
    ("GET", "/api/copilot/pi/projects/{project_id}/runs/{run_id}/usage", "get_run_usage"),
    ("GET", "/api/copilot/pi/sessions/{session_id}/usage", "get_conversation_usage"),
    ("GET", "/api/copilot/pi/projects/{project_id}/runs/{run_id}/scientific-review", "get_run_scientific_review"),
    ("GET", "/api/copilot/pi/status", "get_pi_copilot_status"),
    (
        "GET",
        "/api/copilot/pi/literature/sources/{pmid}",
        "get_pi_copilot_literature_source",
    ),
    (
        "GET",
        "/api/copilot/pi/resource-status",
        "get_pi_copilot_resource_status",
    ),
    ("GET", "/api/copilot/pi/engine-config", "get_pi_engine_config"),
    ("PUT", "/api/copilot/pi/engine-config", "put_pi_engine_config"),
    ("GET", "/api/copilot/pi/engine-runs", "get_pi_engine_runs"),
    ("GET", "/api/copilot/pi/engine-runs/{run_id}/receipt", "get_pi_engine_receipt"),
    ("GET", "/api/copilot/pi/engine-runs/{run_id}/review", "engine_review"),
    ("POST", "/api/copilot/pi/engine-runs/{run_id}/review", "engine_review"),
    (
        "GET",
        "/api/copilot/pi/engine-runs/{run_id}/files/{relative_path:path}",
        "get_pi_engine_run_file",
    ),
    (
        "POST",
        "/api/copilot/pi/session-maintenance",
        "post_pi_copilot_session_maintenance",
    ),
    (
        "POST",
        "/api/copilot/pi/provider-config",
        "post_pi_copilot_provider_config",
    ),
    (
        "GET",
        "/api/copilot/pi/provider-config/credentials",
        "get_pi_remembered_credentials",
    ),
    (
        "POST",
        "/api/copilot/pi/provider-config/credentials/{credential_id}/delete",
        "delete_pi_remembered_credential",
    ),
    (
        "GET",
        "/api/copilot/pi/provider-config/declaration",
        "get_pi_copilot_provider_declaration",
    ),
    (
        "POST",
        "/api/copilot/pi/provider-config/declaration",
        "post_pi_copilot_provider_declaration",
    ),
    (
        "POST",
        "/api/copilot/pi/provider-config/models",
        "post_pi_copilot_provider_models",
    ),
    (
        "POST",
        "/api/copilot/pi/provider-config/openrouter/login",
        "post_pi_copilot_openrouter_login",
    ),
    (
        "GET",
        "/api/copilot/pi/provider-config/openrouter/callback",
        "get_pi_copilot_openrouter_callback",
    ),
    ("POST", "/api/copilot/pi/sessions", "post_pi_copilot_session"),
    (
        "GET",
        "/api/copilot/pi/research-provider/codex/status",
        "get_pi_copilot_codex_status",
    ),
    (
        "POST",
        "/api/copilot/pi/research-provider/codex/login",
        "post_pi_copilot_codex_login",
    ),
    (
        "POST",
        "/api/copilot/pi/research-provider/codex/cancel",
        "post_pi_copilot_codex_cancel",
    ),
    (
        "POST",
        "/api/copilot/pi/research-provider/codex/logout",
        "post_pi_copilot_codex_logout",
    ),
    (
        "GET",
        "/api/copilot/pi/research-provider/codex/models",
        "get_pi_copilot_codex_models",
    ),
    (
        "POST",
        "/api/copilot/pi/research-provider/codex/model",
        "post_pi_copilot_codex_model",
    ),
    (
        "POST",
        "/api/copilot/pi/research-provider/codex/verify",
        "post_pi_copilot_codex_verify",
    ),
    (
        "GET",
        "/api/copilot/pi/research-provider/api/models",
        "get_pi_copilot_api_models",
    ),
    (
        "POST",
        "/api/copilot/pi/research-provider/model",
        "post_pi_copilot_api_model",
    ),
    (
        "POST",
        "/api/copilot/pi/projects/initialize",
        "post_pi_copilot_project_initialize",
    ),
    (
        "GET",
        "/api/copilot/pi/projects/{project_id}/workflow",
        "get_pi_copilot_project_workflow",
    ),
    (
        "GET",
        "/api/copilot/pi/projects/{project_id}/workspace/file",
        "get_pi_copilot_workspace_file",
    ),
    (
        "GET",
        "/api/copilot/pi/projects/{project_id}/workspace/download",
        "get_pi_copilot_workspace_download",
    ),
    (
        "GET",
        "/api/copilot/pi/projects/{project_id}/workspace/preview",
        "get_pi_copilot_workspace_preview",
    ),
    (
        "POST",
        "/api/copilot/pi/projects/{project_id}/workspace/runtime-qa",
        "begin_pi_copilot_workspace_runtime_qa",
    ),
    (
        "GET",
        "/api/copilot/pi/projects/{project_id}/workspace/runtime-qa",
        "get_pi_copilot_workspace_runtime_qa",
    ),
    (
        "POST",
        "/api/copilot/pi/projects/{project_id}/workspace/runtime-qa/report",
        "post_pi_copilot_workspace_runtime_qa_report",
    ),
    (
        "POST",
        "/api/copilot/pi/projects/{project_id}/workspace/download-csv",
        "post_pi_copilot_workspace_csv_download",
    ),
    (
        "GET",
        "/api/copilot/pi/projects/{project_id}/runs/{run_id}/artifacts/{artifact_name}",
        "get_pi_copilot_research_artifact",
    ),
    (
        "GET",
        "/api/copilot/pi/projects/{project_id}/runs/{run_id}/artifacts/{artifact_name}/download",
        "download_pi_copilot_research_artifact",
    ),
    (
        "GET",
        "/api/copilot/pi/projects/{project_id}/runs/{run_id}/evidence/{evidence_id}",
        "get_pi_copilot_research_evidence_preview",
    ),
    (
        "GET",
        "/api/copilot/pi/projects/{project_id}/runs/{run_id}/steps/{step_id}",
        "get_pi_copilot_research_step",
    ),
    (
        "GET",
        "/api/copilot/pi/projects/{project_id}/data-package-review",
        "get_pi_copilot_data_package_review",
    ),
    (
        "POST",
        "/api/copilot/pi/projects/{project_id}/data-package-review/prepare",
        "post_pi_copilot_data_package_review_prepare",
    ),
    (
        "GET",
        "/api/copilot/pi/projects/{project_id}/data-workbench-snapshot",
        "get_pi_copilot_data_workbench_snapshot",
    ),
    (
        "POST",
        "/api/copilot/pi/projects/{project_id}/data-workbench-snapshot/prepare",
        "post_pi_copilot_data_workbench_snapshot_prepare",
    ),
    (
        "GET",
        "/api/copilot/pi/projects/{project_id}/runs/{run_id}/documents/{document_name}",
        "get_pi_copilot_research_document",
    ),
    ("GET", "/api/copilot/pi/sessions", "get_pi_copilot_sessions"),
    ("GET", "/api/copilot/pi/sessions/{session_id}", "get_pi_copilot_session"),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/rename",
        "post_pi_copilot_session_rename",
    ),
    ("GET", "/api/copilot/pi/sessions/{session_id}/models", "get_pi_copilot_session_models"),
    ("POST", "/api/copilot/pi/sessions/{session_id}/model", "post_pi_copilot_session_model"),
    # Per-session effort (thinking) level, changed between turns.
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/thinking-level",
        "post_pi_copilot_session_thinking_level",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/delete",
        "post_pi_copilot_session_delete",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/message",
        "post_pi_copilot_message",
    ),
    ("GET", "/api/copilot/pi/sessions/{session_id}/followups", "get_pi_followups"),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/followups/{item_id}/cancel",
        "cancel_pi_followup",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/cohort-eligibility-selection",
        "post_pi_copilot_cohort_eligibility_selection",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/outcome-confirmation",
        "post_pi_copilot_outcome_confirmation",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/plan-decision-selection",
        "post_pi_copilot_plan_decision_selection",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/agent-plan-configuration",
        "post_pi_copilot_agent_plan_configuration",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/population-acceptance",
        "post_pi_copilot_population_acceptance",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/population-preparation",
        "post_pi_copilot_population_preparation",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/continue-reply",
        "post_pi_copilot_continue_reply",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/retry-unstarted",
        "post_pi_copilot_retry_unstarted",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/regenerate",
        "post_pi_copilot_regenerate",
    ),
    (
        "GET",
        "/api/copilot/pi/sessions/{session_id}/registered-source-offer",
        "get_pi_copilot_registered_source_offer",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/data-source-authorization",
        "post_pi_copilot_data_source_authorization",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/rebind",
        "post_pi_copilot_rebind",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/presentation",
        "post_pi_copilot_presentation_pin",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/child-jobs/{job_id}/archive",
        "post_pi_copilot_child_job_archive",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/host-actions",
        "post_pi_copilot_host_action",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/target-trial-proposal",
        "post_pi_copilot_target_trial_proposal",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/target-trial-approval",
        "post_pi_copilot_target_trial_approval",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/quick-answers/{quick_answer_id}/approve",
        "post_pi_quick_answer_approval",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/quick-answers/{quick_answer_id}/expand",
        "post_pi_quick_answer_expand",
    ),
    (
        "POST",
        "/api/copilot/pi/sessions/{session_id}/abort",
        "post_pi_copilot_abort",
    ),
]

EXPECTED_PAGE_GUIDE_ROUTES = [
    ("POST", "/api/page-guide/sessions", "post_page_guide_session"),
    ("POST", "/api/page-guide/message", "post_page_guide_message"),
    ("POST", "/api/page-guide/action", "post_page_guide_action"),
    ("POST", "/api/page-guide/sessions/list", "post_page_guide_sessions_list"),
]

EXPECTED_IDEAS_ROUTES = [
    ("POST", "/api/ideas/mine", "post_ideas_mine"),
    ("POST", "/api/ideas/resolve-source", "post_ideas_resolve_source"),
    ("POST", "/api/ideas/discover", "post_ideas_discover"),
    ("POST", "/api/ideas/ingest-pdf", "post_ideas_ingest_pdf"),
    ("POST", "/api/ideas/literature-folder", "post_ideas_literature_folder"),
    ("POST", "/api/ideas/prior-art", "post_ideas_prior_art"),
    ("POST", "/api/ideas/plan", "post_ideas_plan"),
    (
        "POST",
        "/api/ideas/bounded-feasibility",
        "post_ideas_bounded_feasibility",
    ),
    ("POST", "/api/ideas/handoff", "post_ideas_handoff"),
    (
        "POST",
        "/api/ideas/create-agent-project",
        "post_ideas_create_agent_project",
    ),
    ("POST", "/api/ideas/agent-projects", "post_ideas_agent_projects"),
    ("POST", "/api/ideas/history", "post_ideas_history"),
    ("POST", "/api/ideas/run", "post_ideas_run"),
]

EXPECTED_LOCAL_DATA_ROUTES = [
    ("GET", "/api/fs/list", "fs_list"),
    ("POST", "/api/fs/mkdir", "fs_mkdir"),
    ("GET", "/api/data/candidates", "data_candidates"),
    ("POST", "/api/data/scan", "data_scan"),
    ("POST", "/api/data/setup-candidates", "data_setup_candidates"),
    ("POST", "/api/workspace/summary", "workspace_summary"),
]

EXPECTED_WORKSPACE_ROUTES = [
    (
        "POST",
        "/api/workspaces/crossdb-summary",
        "workspaces_crossdb_summary",
    ),
    ("GET", "/api/workspaces/registry", "workspaces_registry"),
    ("POST", "/api/workspaces/registry", "post_workspaces_registry"),
    ("POST", "/api/workspaces/register", "post_workspaces_register"),
    ("POST", "/api/workspaces/rename", "post_workspaces_rename"),
    ("POST", "/api/workspaces/remove", "post_workspaces_remove"),
    ("POST", "/api/workspaces/download", "post_workspaces_download"),
]

EXPECTED_STUDY_CONTEXT_ROUTES = [
    ("GET", "/api/study-contexts/active", "get_active_study_context"),
    ("GET", "/api/study-contexts", "get_study_contexts"),
    ("POST", "/api/study-contexts", "post_study_context"),
    ("POST", "/api/study-contexts/handoff", "post_study_context_handoff"),
    ("GET", "/api/study-contexts/{context_id}", "get_study_context"),
]

EXPECTED_REVIEW_ROUTES = [
    (
        "POST",
        "/api/patient-review/drilldown",
        "patient_review_drilldown",
    ),
    ("POST", "/api/patient-review/entities", "patient_review_entities"),
    ("POST", "/api/patient-review/entity", "patient_review_entity"),
    (
        "POST",
        "/api/patient-review/table-preview",
        "patient_review_table_preview",
    ),
    ("POST", "/api/patient-review/feature", "patient_review_feature"),
    ("POST", "/api/patient-review/sources", "patient_review_sources"),
    ("POST", "/api/cohort-review/summary", "cohort_review_summary"),
    ("POST", "/api/crossdb-review/summary", "crossdb_review_summary"),
    (
        "POST",
        "/api/crossdb-review/raw-distribution",
        "crossdb_raw_distribution",
    ),
    (
        "POST",
        "/api/crossdb-review/raw-root-scan",
        "crossdb_raw_root_scan",
    ),
]

EXPECTED_EXTRACTION_ROUTES = [
    ("GET", "/api/extraction/module-options", "extraction_modules"),
    (
        "POST",
        "/api/extraction/filter-options",
        "extraction_filter_options",
    ),
    (
        "POST",
        "/api/extraction/filter-preview",
        "extraction_filter_preview",
    ),
]

EXPECTED_DEMO_SOURCE_CATALOG_ROUTES = [
    ("GET", "/api/demo-sources", "get_demo_sources"),
]

EXPECTED_DEMO_SOURCE_SUBMISSION_ROUTES = [
    (
        "POST",
        "/api/jobs/demo-source-prepare",
        "jobs_demo_source_prepare",
    ),
]

EXPECTED_JOB_SUBMISSION_ROUTES = [
    ("POST", "/api/jobs/convert", "jobs_convert"),
    ("POST", "/api/jobs/extract", "jobs_extract"),
    (
        "POST",
        "/api/jobs/crossdb-summary",
        "jobs_crossdb_summary",
    ),
    (
        "POST",
        "/api/jobs/crossdb-raw-distribution",
        "jobs_crossdb_raw_distribution",
    ),
]

EXPECTED_JOB_LIFECYCLE_ROUTES = [
    ("GET", "/api/jobs/{job_id}", "jobs_get"),
    ("POST", "/api/jobs/{job_id}/cancel", "jobs_cancel"),
    ("POST", "/api/jobs/{job_id}/open-output", "jobs_open_output"),
    ("GET", "/api/jobs/{job_id}/events", "jobs_events"),
]

EXPECTED_AGENT_CONTROL_ROUTES = [
    ("POST", "/api/jobs/agent-run", "jobs_agent_run"),
    ("POST", "/api/jobs/raw-preparation-candidate", "raw_preparation_candidate"),
    ("POST", "/api/jobs/raw-preparation-review", "raw_preparation_review"),
    ("POST", "/api/jobs/raw-preparation-projection-download", "raw_preparation_projection_download"),
    ("POST", "/api/jobs/agent-run-review", "jobs_agent_run_review"),
    (
        "GET",
        "/api/agent-runs/codex-auth/status",
        "get_agent_run_codex_auth_status",
    ),
    (
        "POST",
        "/api/agent-runs/codex-auth/login",
        "post_agent_run_codex_auth_login",
    ),
    (
        "POST",
        "/api/agent-runs/codex-auth/cancel",
        "post_agent_run_codex_auth_cancel",
    ),
    (
        "POST",
        "/api/agent-runs/codex-auth/logout",
        "post_agent_run_codex_auth_logout",
    ),
    (
        "GET",
        "/api/agent-runs/provider-status",
        "get_agent_run_provider_status",
    ),
    (
        "POST",
        "/api/agent-runs/provider-config",
        "post_agent_run_provider_config",
    ),
    ("POST", "/api/agent-runs/review", "post_agent_run_review"),
    ("POST", "/api/agent-runs/scientific-review", "post_agent_run_scientific_review"),
    ("POST", "/api/agent-runs/signoff", "post_agent_run_signoff"),
    ("POST", "/api/agent-runs/history", "post_agent_run_history"),
]

EXPECTED_AGENT_ARTIFACT_ROUTES = [
    ("POST", "/api/agent-runs/artifact", "post_agent_run_artifact"),
    (
        "POST",
        "/api/agent-runs/download-artifact",
        "post_agent_run_download_artifact",
    ),
    (
        "POST",
        "/api/agent-runs/download-bundle",
        "post_agent_run_download_bundle",
    ),
]


def _router_routes(router) -> list[APIRoute]:
    return [route for route in router.routes if isinstance(route, APIRoute)]


def _registered_api_routes(routes, prefix=""):
    for route in routes:
        if isinstance(route, APIRoute):
            yield route, prefix + route.path
        elif (included := getattr(route, "original_router", None)) is not None:
            yield from _registered_api_routes(
                included.routes, prefix + route.include_context.prefix
            )


def _route_triplets(routes):
    return [
        (method, path, route.name)
        for route, path in _registered_api_routes(routes)
        for method in sorted(route.methods or set())
    ]


def _router_registration_indices(router) -> list[int]:
    """Support both eager and lazy FastAPI ``include_router`` versions."""
    endpoints = {route.endpoint for route, _ in _registered_api_routes(router.routes)}
    indices = [
        index
        for index, route in enumerate(app.routes)
        if getattr(route, "original_router", None) is router
        or getattr(route, "endpoint", None) in endpoints
    ]
    if not indices:
        raise AssertionError("router is not registered on the FastAPI app")
    return indices


def _router_registration_index(router) -> int:
    return _router_registration_indices(router)[0]


def _assert_router_contract(router, expected: list[tuple]) -> None:
    registration_indices = _router_registration_indices(router)
    mounted = [app.routes[index] for index in registration_indices]

    assert _route_triplets(router.routes) == expected
    assert _route_triplets(mounted) == expected
    if not any(isinstance(route, APIRoute) for route in mounted):
        assert len(mounted) == 1
        assert getattr(mounted[0], "original_router", None) is router
    assert registration_indices == list(
        range(
            registration_indices[0],
            registration_indices[0] + len(registration_indices),
        )
    )


def test_system_route_method_path_snapshot() -> None:
    routes = _router_routes(system_router)
    actual = [
        (method, route.path)
        for route in routes
        for method in sorted(route.methods or set())
    ]

    assert actual == EXPECTED_SYSTEM_ROUTES


def test_system_route_operation_names_and_favicon_schema_contract() -> None:
    routes = _router_routes(system_router)

    assert [route.name for route in routes] == EXPECTED_SYSTEM_OPERATION_NAMES
    favicon_route = next(route for route in routes if route.path == "/favicon.ico")
    assert favicon_route.include_in_schema is False


BOOT_DIAGNOSTICS = "/api/client/boot-diagnostics"


@pytest.fixture
def boot_report():
    return {
        "code": "app_boot_stalled",
        "readyState": "complete",
        "marks": {"app_script": 84, "first_render_start": 86, "boot_hydrated": 304},
        "app_child_count": 0,
        "app_text_length": 0,
        "presence": {
            "SCREENS": True, "__euRender": True, "EU_API": True, "EU_CATALOG": True,
            "EU_CAPABILITIES": True, "EU_GUIDED_STARTUP": True,
        },
        "route_transitioning": False,
        "view_transition_available": True,
        "route_hash": "#patient",
        "viewport_width_bucket": "1181_plus",
        "errors": [{"type": "unhandledrejection", "name": "TypeError"}],
    }


def test_boot_diagnostics_logs_one_valid_report(boot_report, caplog):
    response = TestClient(app, client=("127.0.0.2", 50000)).post(
        BOOT_DIAGNOSTICS, json=boot_report, headers={"Origin": "http://testserver"}
    )

    assert response.status_code == 204 and response.content == b""
    prefix = "client boot stalled: "
    records = [record for record in caplog.records if record.message.startswith(prefix)]
    assert len(records) == 1 and records[0].levelno == logging.WARNING
    assert json.loads(records[0].message.removeprefix(prefix)) == boot_report


@pytest.mark.parametrize("extra", [
    {"message": "What was the patient's baseline creatinine?"},
    {"route_hash": "#patient/123?query=creatinine"},
    {"marks": {"first_render_start": "100"}},
    {"marks": {"arbitrary_mark": 100}},
    {"app_child_count": True},
    {"app_text_length": 2_147_483_648},
    {"errors": [{"type": "error", "name": "ReferenceError"}] * 9},
    {"errors": [{"type": "error", "name": "private error"}]},
    {"errors": [{"type": "error", "name": "Error", "message": "private text"}]},
])
def test_boot_diagnostics_rejects_unbounded_or_untyped_reports(boot_report, extra, caplog):
    response = TestClient(app).post(BOOT_DIAGNOSTICS, json={**boot_report, **extra})
    assert response.status_code == 422
    assert response.json() == {"detail": "invalid_boot_diagnostics"}
    assert "client boot stalled" not in caplog.text


def test_boot_diagnostics_rejects_oversized_raw_body(boot_report, caplog):
    # The decoded document is valid, but the request bytes exceed the budget.
    response = TestClient(app).post(
        BOOT_DIAGNOSTICS,
        content=json.dumps(boot_report) + " " * 4096,
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert "client boot stalled" not in caplog.text


def test_hosted_boot_diagnostics_validates_its_own_bounded_stream(boot_report, monkeypatch):
    async def reject_unbounded_json(source):
        pytest.fail("the hosted guard buffered the boot report before its size check")

    monkeypatch.setenv("EASYICU_HOSTED", "1")
    monkeypatch.setenv("EASYICU_WEB_TRUST_PROXY", "1")
    monkeypatch.setenv("EASYICU_PUBLIC_ORIGIN", "https://icu.example:8443")
    monkeypatch.setattr(Request, "json", reject_unbounded_json)
    client = TestClient(app, client=("127.0.0.5", 50000))
    headers = {"Origin": "https://icu.example:8443", "Sec-Fetch-Site": "same-origin"}
    assert client.post(BOOT_DIAGNOSTICS, json=boot_report, headers=headers).status_code == 204
    assert client.post(BOOT_DIAGNOSTICS, content=b" " * 4097, headers=headers).status_code == 422


def test_boot_diagnostics_is_bounded_per_client(boot_report, caplog, monkeypatch):
    now = [120.0]
    monkeypatch.setattr(system, "monotonic", lambda: now[0])
    monkeypatch.setattr(system, "_boot_diagnostic_clients", {})
    first = TestClient(app, client=("127.0.0.3", 50000))
    second = TestClient(app, client=("127.0.0.4", 50000))

    assert [first.post(BOOT_DIAGNOSTICS, json=boot_report).status_code for _ in range(4)] == [
        204, 204, 204, 429,
    ]
    assert second.post(BOOT_DIAGNOSTICS, json=boot_report).status_code == 204
    now[0] += 60
    assert first.post(BOOT_DIAGNOSTICS, json=boot_report).status_code == 204
    assert caplog.text.count("client boot stalled: ") == 5


@pytest.mark.parametrize("origin", ["https://other.example", "null"])
@pytest.mark.parametrize("hosted", [False, True], ids=["local", "hosted"])
def test_boot_diagnostics_keeps_cross_origin_write_guard(boot_report, caplog, monkeypatch, hosted, origin):
    if hosted:
        monkeypatch.setenv("EASYICU_HOSTED", "1")
        monkeypatch.setenv("EASYICU_WEB_TRUST_PROXY", "1")
        monkeypatch.setenv("EASYICU_PUBLIC_ORIGIN", "https://icu.example:8443")
    response = TestClient(app).post(
        BOOT_DIAGNOSTICS,
        json=boot_report,
        headers={"Origin": origin, "Sec-Fetch-Site": "same-origin"},
    )
    assert response.status_code == 403
    assert response.json() == {"detail": "Cross-origin write requests are not allowed."}
    assert "client boot stalled" not in caplog.text


def test_guided_route_method_path_and_operation_name_snapshot() -> None:
    _assert_router_contract(guided_router, EXPECTED_GUIDED_ROUTES)


def test_copilot_route_method_path_and_operation_name_snapshot() -> None:
    _assert_router_contract(copilot_router, EXPECTED_COPILOT_ROUTES)


def test_pi_copilot_route_method_path_and_operation_name_snapshot() -> None:
    _assert_router_contract(pi_copilot_router, EXPECTED_PI_COPILOT_ROUTES)


def test_page_guide_route_method_path_and_operation_name_snapshot() -> None:
    _assert_router_contract(
        page_guide_router,
        EXPECTED_PAGE_GUIDE_ROUTES,
    )


def test_ideas_route_method_path_and_operation_name_snapshot() -> None:
    _assert_router_contract(ideas_router, EXPECTED_IDEAS_ROUTES)


def test_local_data_route_method_path_and_operation_name_snapshot() -> None:
    _assert_router_contract(local_data_router, EXPECTED_LOCAL_DATA_ROUTES)


def test_workspace_route_method_path_and_operation_name_snapshot() -> None:
    _assert_router_contract(workspaces_router, EXPECTED_WORKSPACE_ROUTES)


def test_study_context_route_method_path_and_operation_name_snapshot() -> None:
    _assert_router_contract(study_contexts_router, EXPECTED_STUDY_CONTEXT_ROUTES)


def test_review_route_method_path_and_operation_name_snapshot() -> None:
    _assert_router_contract(reviews_router, EXPECTED_REVIEW_ROUTES)


def test_extraction_route_method_path_and_operation_name_snapshot() -> None:
    _assert_router_contract(extraction_router, EXPECTED_EXTRACTION_ROUTES)


def test_demo_source_route_method_path_and_operation_name_snapshot() -> None:
    _assert_router_contract(
        demo_source_catalog_router, EXPECTED_DEMO_SOURCE_CATALOG_ROUTES
    )
    _assert_router_contract(
        demo_source_submission_router, EXPECTED_DEMO_SOURCE_SUBMISSION_ROUTES
    )


def test_job_submission_route_method_path_and_operation_name_snapshot() -> None:
    _assert_router_contract(job_submission_router, EXPECTED_JOB_SUBMISSION_ROUTES)


def test_job_lifecycle_route_method_path_and_operation_name_snapshot() -> None:
    _assert_router_contract(job_lifecycle_router, EXPECTED_JOB_LIFECYCLE_ROUTES)


def test_agent_control_route_method_path_and_operation_name_snapshot() -> None:
    _assert_router_contract(agent_control_router, EXPECTED_AGENT_CONTROL_ROUTES)


def test_agent_artifact_route_method_path_and_operation_name_snapshot() -> None:
    _assert_router_contract(agent_artifact_router, EXPECTED_AGENT_ARTIFACT_ROUTES)


def test_route_owner_boundaries() -> None:
    package_root = Path(__file__).parents[2] / "src" / "easyicu" / "webserver"
    app_source = (package_root / "app.py").read_text(encoding="utf-8")
    guided_source = (package_root / "routes" / "guided.py").read_text(encoding="utf-8")
    copilot_source = (package_root / "routes" / "copilot.py").read_text(
        encoding="utf-8"
    )
    page_guide_source = (package_root / "routes" / "page_guide.py").read_text(
        encoding="utf-8"
    )
    ideas_source = (package_root / "routes" / "ideas.py").read_text(encoding="utf-8")
    local_data_source = (package_root / "routes" / "local_data.py").read_text(
        encoding="utf-8"
    )
    workspaces_source = (package_root / "routes" / "workspaces.py").read_text(
        encoding="utf-8"
    )
    reviews_source = (package_root / "routes" / "reviews.py").read_text(
        encoding="utf-8"
    )
    extraction_source = (package_root / "routes" / "extraction.py").read_text(
        encoding="utf-8"
    )
    demo_source = (package_root / "routes" / "demo_sources.py").read_text(
        encoding="utf-8"
    )
    jobs_source = (package_root / "routes" / "jobs.py").read_text(encoding="utf-8")
    agent_source = (package_root / "routes" / "agent.py").read_text(encoding="utf-8")
    study_context_source = (package_root / "routes" / "study_contexts.py").read_text(
        encoding="utf-8"
    )

    assert "/api/guided/" not in app_source
    assert "/api/copilot/" not in app_source
    assert "/api/page-guide/" not in app_source
    assert "/api/ideas/" not in app_source
    assert "/api/fs/" not in app_source
    assert "/api/data/" not in app_source
    assert "/api/workspace/" not in app_source
    assert "/api/workspaces/" not in app_source
    assert "/api/study-contexts" not in app_source
    assert "/api/patient-review/" not in app_source
    assert "/api/cohort-review/" not in app_source
    assert "/api/crossdb-review/" not in app_source
    assert "/api/extraction/" not in app_source
    assert "/api/demo-sources" not in app_source
    assert '"/api/jobs/demo-source-prepare"' not in app_source
    assert '"/api/jobs/convert"' not in app_source
    assert '"/api/jobs/extract"' not in app_source
    assert '"/api/jobs/crossdb-raw-distribution"' not in app_source
    assert '"/api/jobs/{job_id}' not in app_source
    assert '"/api/jobs/agent-run"' not in app_source
    assert "/api/agent-runs/" not in app_source
    assert "/api/guided/" in guided_source
    assert "/api/copilot/" not in guided_source
    assert "/api/page-guide/" not in guided_source
    assert "/api/copilot/" in copilot_source
    assert "/api/guided/" not in copilot_source
    assert "/api/page-guide/" not in copilot_source
    assert "/api/page-guide/" in page_guide_source
    assert "/api/guided/" not in page_guide_source
    assert "/api/copilot/" not in page_guide_source
    assert "/api/ideas/" in ideas_source
    assert "/api/guided/" not in ideas_source
    assert "/api/copilot/" not in ideas_source
    assert "/api/page-guide/" not in ideas_source
    assert "/api/fs/" in local_data_source
    assert "/api/data/" in local_data_source
    assert "/api/workspace/" in local_data_source
    assert "/api/workspaces/" not in local_data_source
    assert "/api/workspaces/" in workspaces_source
    assert "/api/workspace/" not in workspaces_source
    assert "/api/study-contexts" in study_context_source
    assert "/api/jobs/" not in study_context_source
    assert "/api/jobs/" not in local_data_source
    assert "/api/jobs/" not in workspaces_source
    assert "-review/" not in local_data_source
    assert "-review/" not in workspaces_source
    assert "/api/patient-review/" in reviews_source
    assert "/api/cohort-review/" in reviews_source
    assert "/api/crossdb-review/" in reviews_source
    assert "/api/extraction/" not in reviews_source
    assert "/api/workspaces/" not in reviews_source
    assert "/api/jobs/" not in reviews_source
    assert "/api/extraction/" in extraction_source
    assert "-review/" not in extraction_source
    assert "/api/workspaces/" not in extraction_source
    assert "/api/jobs/" not in extraction_source
    assert "/api/demo-sources" in demo_source
    assert '"/api/jobs/demo-source-prepare"' in demo_source
    assert '"/api/jobs/convert"' not in demo_source
    assert '"/api/jobs/{job_id}' not in demo_source
    assert '"/api/jobs/convert"' in jobs_source
    assert '"/api/jobs/extract"' in jobs_source
    assert '"/api/jobs/crossdb-summary"' in jobs_source
    assert '"/api/jobs/crossdb-raw-distribution"' in jobs_source
    assert '"/api/jobs/{job_id}' in jobs_source
    assert '"/api/jobs/agent-run"' not in jobs_source
    assert "/api/agent-runs/" not in jobs_source
    assert "job_store.MANAGER" in jobs_source
    assert '"/api/jobs/agent-run"' in agent_source
    assert "/api/agent-runs/" in agent_source
    assert '"/api/jobs/convert"' not in agent_source
    assert '"/api/jobs/extract"' not in agent_source
    assert '"/api/jobs/{job_id}' not in agent_source
    assert "/api/guided/" not in agent_source
    assert "/api/copilot/" not in agent_source
    assert "/api/ideas/" not in agent_source
    assert "_pubmed_connector_gate" not in app_source
    assert "_pubmed_connector_gate" in ideas_source
    assert "easyicu.webserver.app" not in guided_source
    assert "easyicu.webserver.app" not in copilot_source
    assert "easyicu.webserver.app" not in page_guide_source
    assert "easyicu.webserver.app" not in ideas_source
    assert "easyicu.webserver.app" not in local_data_source
    assert "easyicu.webserver.app" not in workspaces_source
    assert "easyicu.webserver.app" not in reviews_source
    assert "easyicu.webserver.app" not in extraction_source
    assert "easyicu.webserver.app" not in demo_source
    assert "easyicu.webserver.app" not in jobs_source
    assert "easyicu.webserver.app" not in agent_source
    assert "easyicu.webserver.app" not in study_context_source


def test_patient_review_eligibility_owner_boundary() -> None:
    package_root = Path(__file__).parents[2] / "src" / "easyicu" / "webserver"
    patient_package = package_root / "patient_drilldown"
    facade_source = (patient_package / "__init__.py").read_text(encoding="utf-8")
    eligibility_source = (patient_package / "eligibility.py").read_text(
        encoding="utf-8"
    )
    owner_names = (
        "_eligibility_flow_payload",
        "_first_int",
        "_demographic_flow_label",
        "_demographic_flow_note",
        "_target_clinical_flow_preset",
        "_target_clinical_flow_label",
        "_target_clinical_flow_note",
        "_int_or_none",
    )

    assert not (package_root / "patient_drilldown.py").exists()
    for name in owner_names:
        assert getattr(patient_drilldown, name) is getattr(patient_eligibility, name)
        assert f"def {name}(" not in facade_source
        assert f"def {name}(" in eligibility_source
    assert "easyicu.webserver.patient_drilldown" not in eligibility_source


def test_root_static_mount_stays_last() -> None:
    static_mount = app.routes[-1]
    assert (
        _router_registration_index(system_router)
        < _router_registration_index(local_data_router)
        < _router_registration_index(reviews_router)
        < _router_registration_index(extraction_router)
        < _router_registration_index(workspaces_router)
        < _router_registration_index(study_contexts_router)
        < _router_registration_index(demo_source_catalog_router)
        < _router_registration_index(job_submission_router)
        < _router_registration_index(demo_source_submission_router)
        < _router_registration_index(agent_control_router)
        < _router_registration_index(guided_router)
        < _router_registration_index(copilot_router)
        < _router_registration_index(pi_copilot_router)
        < _router_registration_index(page_guide_router)
        < _router_registration_index(ideas_router)
        < _router_registration_index(agent_artifact_router)
        < _router_registration_index(job_lifecycle_router)
        < len(app.routes) - 1
    )
    assert isinstance(static_mount, Mount)
    assert static_mount.name == "static"
    assert static_mount.path == ""
