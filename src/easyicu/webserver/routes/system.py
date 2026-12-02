"""System, settings, and capability HTTP adapters."""

from __future__ import annotations

import json
from logging import getLogger
from os import environ, getenv
from time import monotonic
from typing import Annotated, Any, Dict, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from easyicu.research_agent.method_skills import MethodSkillPackageNotFound
from easyicu.research_agent.providers import codex_app_server as codex
from easyicu.research_agent.providers import subprocess_env
from easyicu.webserver import capabilities, hosted
from easyicu.webserver import settings as settings_store
from easyicu.webserver.catalog import build_catalog, build_concept_lineage
from easyicu.webserver.catalog_source_map import build_source_map
from easyicu.webserver.routes.request_parsing import body_int
from easyicu.webserver.research_workflows import research_workflow_catalog

router = APIRouter()
_logger = getLogger(__name__)
_boot_diagnostic_clients: dict[str, tuple[float, int]] = {}
_last_codex_test = None

_BootMark = Literal[
    "app_script", "first_render_start", "first_render_done",
    "boot_start", "boot_hydrated", "boot_rerender",
    "view_transition_start", "view_transition_finished", "view_transition_skipped",
]
_BootRoute = Literal[
    "", "#guided", "#extraction", "#patient", "#cohort", "#crossdb",
    "#dictionary", "#skills", "#settings", "#tutorial", "#agent", "#assistant",
    "#entry", "#ideas", "#states", "#audit", "#sofareclass", "#icd", "#datamap", "#help", "#other",
]
_BootTimestamp = Annotated[int, Field(ge=0, le=3_600_000)]
_BootCount = Annotated[int, Field(ge=0, le=2_147_483_647)]


class _BootPresence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    SCREENS: bool
    # Pydantic treats leading underscores as private attributes.
    render: bool = Field(alias="__euRender")
    EU_API: bool
    EU_CATALOG: bool
    EU_CAPABILITIES: bool
    EU_GUIDED_STARTUP: bool


class _BootError(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    type: Literal["error", "unhandledrejection"]
    name: Literal[
        "Error", "TypeError", "ReferenceError", "SyntaxError", "RangeError", "URIError",
        "EvalError", "AggregateError", "AbortError", "NetworkError", "SecurityError",
        "InvalidStateError", "NotAllowedError", "UnknownError",
    ]


class _BootDiagnostic(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    code: Literal["app_boot_stalled"]
    readyState: Literal["loading", "interactive", "complete"]
    marks: dict[_BootMark, _BootTimestamp] = Field(max_length=9)
    app_child_count: _BootCount
    app_text_length: _BootCount
    presence: _BootPresence
    route_transitioning: bool
    view_transition_available: bool
    route_hash: _BootRoute
    viewport_width_bucket: Literal["under_768", "768_to_1180", "1181_plus"]
    errors: list[_BootError] = Field(max_length=8)


def _admit_boot_diagnostic(client: str) -> bool:
    """Allow three reports per client per minute with bounded process memory."""
    now = monotonic()
    # Fixed windows expire in insertion order. No await occurs in this update.
    while _boot_diagnostic_clients:
        oldest = next(iter(_boot_diagnostic_clients))
        if now < _boot_diagnostic_clients[oldest][0]:
            break
        del _boot_diagnostic_clients[oldest]
    if client not in _boot_diagnostic_clients and len(_boot_diagnostic_clients) >= 1024:
        return False
    expiry, count = _boot_diagnostic_clients.get(client, (now + 60, 0))
    if count >= 3:
        return False
    _boot_diagnostic_clients[client] = (expiry, count + 1)
    return True


@router.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@router.post("/api/client/boot-diagnostics", status_code=204)
async def post_boot_diagnostics(request: Request) -> Response:
    """Log one allowlisted boot snapshot through the normal WebApp boundary."""
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 4096:
            raise HTTPException(status_code=422, detail="invalid_boot_diagnostics")
        body.extend(chunk)
    try:
        report = _BootDiagnostic.model_validate_json(body)
    except ValidationError:
        raise HTTPException(status_code=422, detail="invalid_boot_diagnostics") from None
    # The server supplies the peer (including trusted UDS forwarding on hosted).
    if not _admit_boot_diagnostic(request.client.host if request.client else "local"):
        raise HTTPException(status_code=429, detail="boot_diagnostics_rate_limited")
    _logger.warning("client boot stalled: %s", report.model_dump_json(by_alias=True))
    return Response(status_code=204)


@router.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    """Avoid noisy browser 404s while the native UI has no branded icon asset."""
    return Response(status_code=204)


@router.get("/api/catalog")
def catalog() -> dict:
    """The concept catalog the Data Dictionary screen renders."""
    return build_catalog(planning_metadata_only=True)


@router.get("/api/catalog/lineage/{concept_id}")
def catalog_lineage(concept_id: str) -> dict:
    """Declared table/field/transformation lineage for one concept."""
    lineage = build_concept_lineage(concept_id)
    if lineage is None:
        raise HTTPException(status_code=404, detail="concept_not_found")
    return lineage


@router.get("/api/catalog/source-map/{database}")
def catalog_source_map(database: str) -> dict:
    """Declared table → field → variable rows of one database's dictionary."""
    source_map = build_source_map(database)
    if source_map is None:
        raise HTTPException(status_code=404, detail="database_not_mapped")
    return source_map


@router.get("/api/settings")
def get_settings() -> dict:
    """Local settings + read-only environment facts for the Settings screen."""
    return settings_store.settings_response(settings_store.load_settings())


@router.post("/api/settings")
def post_settings(patch: Dict[str, Any]) -> dict:
    """Merge-update known settings keys and persist locally.

    A patch naming an unknown, retired or invalid key is a 400. Answering 200
    and dropping the key left the client unable to tell a stored value from a
    discarded one.
    """
    try:
        if "codex_executable_path" in patch:
            raise HTTPException(400, "codex_path_requires_test")
        if "support_contact" in patch:
            raise settings_store.SettingsValidationError([{
                "key": "support_contact", "code": "read_only_setting",
                "reason": "support_contact is managed by the instance administrator",
            }])
        updated = settings_store.update_settings(patch)
    except settings_store.SettingsValidationError as exc:
        raise HTTPException(status_code=400, detail=exc.detail) from exc
    return settings_store.settings_response(updated)


@router.post("/api/settings/reset")
def post_settings_reset() -> dict:
    """Reset local settings to backend defaults."""
    return settings_store.settings_response(settings_store.reset_settings())


@router.get("/api/settings/codex-path")
def get_codex_path() -> dict:
    if hosted.is_hosted():
        hosted.unavailable()
    path = settings_store.load_settings()["codex_executable_path"]
    source = "default"
    if getenv(subprocess_env.CODEX_APP_SERVER_EXECUTABLE_ENV, "").strip():
        source = "environment"
    elif path is not None and not codex._usable(codex.bundled_codex_executable()):
        source = "setting"
    try:
        if source == "environment":
            codex.resolve_codex_app_server_executable(environ)
        elif source == "setting":
            codex.selected_codex_path(path if isinstance(path, str) else "")
    except (OSError, RuntimeError, ValueError):
        source = "unavailable"
    return {"path": path if isinstance(path, str) else None, "source": source}


@router.post("/api/settings/codex-path")
@router.post("/api/settings/codex-path/validate")
async def post_codex_path(request: Request) -> dict:
    global _last_codex_test
    test = request.scope["route"].path.endswith("/validate")
    code = "invalid_request"
    try:
        body = json.loads(await request.body(), object_pairs_hook=tuple)
        ((key, raw),) = body if isinstance(body, tuple) else ()
        if not test and key == "clear" and raw is True:
            code = "path_unavailable"
            settings_store.update_settings({"codex_executable_path": None})
            _last_codex_test = None
            return {"code": "ok", "version": None}
        find = test and key == "find_installed" and raw is True
        if not find and (key != "path" or not isinstance(raw, str)):
            raise ValueError
        code = "path_unavailable"
        path = (
            await run_in_threadpool(codex.find_installed_codex)
            if find
            else codex.selected_codex_path(raw)
        )
        selection = path, path.resolve()
        if test:
            version = await run_in_threadpool(codex.probe_codex_version, path)
            _last_codex_test = selection, version
        elif not _last_codex_test or _last_codex_test[0] != selection:
            code = "test_required"
            raise ValueError
        else:
            settings_store.update_settings({"codex_executable_path": str(path)})
        result = {"code": "ok", "version": _last_codex_test[1]}
        if find:
            result["path"] = str(path)
        return result
    except (TypeError, ValueError, OSError, codex.CodexAppServerError) as exc:
        if test:
            _last_codex_test = None
        code = getattr(exc, "code", code)
        raise HTTPException(400, {"code": code, "version": None}) from None


@router.get("/api/capabilities")
def get_capabilities() -> dict:
    """Return backend capability state consumed by Settings and Agent Science."""
    return capabilities.capability_status()


@router.get("/api/capabilities/research-workflows")
def get_research_workflows() -> dict:
    """Workflow metadata only; starting a study still uses reviewed plans."""
    return research_workflow_catalog(enabled=bool(capabilities.capability_settings()["science_skills_enabled"]))


@router.get("/api/capabilities/method-skills/{skill_id}/package")
def get_method_skill_package(skill_id: str) -> dict:
    """Return the reviewed files for one built-in workflow or method."""

    try:
        return capabilities.builtin_method_skill_package(skill_id)
    except MethodSkillPackageNotFound as exc:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "method_skill_package_not_found",
                "reason": "The requested built-in Skill is not registered.",
            },
        ) from exc


@router.post("/api/capabilities/tool-check")
def post_capability_tool_check(body: Dict[str, Any]) -> dict:
    """Check whether an MCP-style tool is allowed under current Settings."""
    return capabilities.check_tool_allowed(str(body.get("tool_id") or ""))


@router.post("/api/capabilities/zotero/search")
def post_capability_zotero_search(body: Dict[str, Any]) -> dict:
    """Search Zotero through the local Zotero Desktop API when enabled."""
    return capabilities.search_zotero(
        str(body.get("query") or ""),
        limit=body_int(body, "limit", 5, min_value=1, max_value=50),
    )


@router.post("/api/capabilities/zotero/test")
def post_capability_zotero_test(body: Dict[str, Any] | None = None) -> dict:
    """Probe the local Zotero Desktop API and record the decision."""
    return capabilities.test_zotero_connection()


@router.post("/api/capabilities/zotero/source")
def post_capability_zotero_source(body: Dict[str, Any]) -> dict:
    """Convert a selected Zotero item into an Idea Mining source payload."""
    item = body.get("item") if isinstance(body.get("item"), dict) else None
    return capabilities.zotero_source(
        item=item,
        item_key=str(body.get("item_key") or body.get("key") or ""),
    )


@router.post("/api/capabilities/zotero/import")
def post_capability_zotero_import(body: Dict[str, Any]) -> dict:
    """Parse pasted DOI/BibTeX/RIS/title metadata into an Idea Mining source."""
    return capabilities.import_zotero_source(str(body.get("text") or ""))


@router.post("/api/capabilities/audit-events")
def post_capability_audit_events(body: Dict[str, Any] | None = None) -> dict:
    """Read the local capability/tool audit log."""
    return capabilities.audit_events(
        limit=body_int(body or {}, "limit", 20, min_value=1, max_value=100)
    )


__all__ = ["router"]
