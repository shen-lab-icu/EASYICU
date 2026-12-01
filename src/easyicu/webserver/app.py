"""EasyICU native web application composition root.

This module owns host middleware, ordered route registration, and the static
frontend mount. Feature behavior belongs to domain modules under ``routes/``
and their backing services.
"""

from __future__ import annotations

import hashlib
import ipaddress
import logging
import time
from urllib.parse import urlsplit
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers
from starlette.middleware.gzip import GZipMiddleware
from starlette.responses import FileResponse, Response
from starlette.staticfiles import NotModifiedResponse

from easyicu.webserver.host_security import (
    PROXY_HEADERS,
    AllowedHostsMiddleware,
    configured_unix_socket,
    is_local_unix_socket_peer,
    require_private_unix_socket_directory,
    resolve_allowed_hosts,
    trusts_proxy,
    public_origin,
)
from easyicu.webserver import hosted
from easyicu.webserver import hosted_warmup
from easyicu.webserver.deployment_lease import (
    acquire_single_process_lease,
    release_single_process_lease,
)
from easyicu.webserver.desktop_session import install_desktop_session
from easyicu.webserver.codex_account_sessions import shutdown_all as shutdown_codex_auth
from easyicu.webserver.pi_copilot import shutdown_pi_copilot_service
from easyicu.webserver.agent_review_recovery import (
    WebReviewRecoveryError,
    reconcile_records as reconcile_review_recovery_records,
)
from easyicu.webserver.routes.agent import artifact_router as agent_artifact_router
from easyicu.webserver.routes.agent import control_router as agent_control_router
from easyicu.webserver.routes.non_executable_proposal import router as non_executable_proposal_router
from easyicu.webserver.routes.attention import router as attention_router
from easyicu.webserver.routes.clinician_skills import router as clinician_skills_router
from easyicu.webserver.routes.copilot import router as copilot_router
from easyicu.webserver.routes.data_map import router as data_map_router
from easyicu.webserver.routes.demo_sources import (
    catalog_router as demo_source_catalog_router,
)
from easyicu.webserver.routes.demo_sources import (
    submission_router as demo_source_submission_router,
)
from easyicu.webserver.routes.extraction import router as extraction_router
from easyicu.webserver.routes.extensions import router as extensions_router
from easyicu.webserver.routes.guided import router as guided_router
from easyicu.webserver.routes.ideas import router as ideas_router
from easyicu.webserver.routes.jobs import lifecycle_router as job_lifecycle_router
from easyicu.webserver.routes.jobs import submission_router as job_submission_router
from easyicu.webserver.routes.local_data import router as local_data_router
from easyicu.webserver.routes.page_guide import router as page_guide_router
from easyicu.webserver.routes.pi_copilot import router as pi_copilot_router
from easyicu.webserver.routes.reviews import router as reviews_router
from easyicu.webserver.routes.search import router as search_router
from easyicu.webserver.routes.study_contexts import router as study_contexts_router
from easyicu.webserver.routes.study_replay import router as study_replay_router
from easyicu.webserver.routes.system import router as system_router
from easyicu.webserver.routes.trust_help import router as trust_help_router
from easyicu.webserver.routes.workspaces import router as workspaces_router

STATIC_DIR = Path(__file__).with_name("static")
_INDEX_HTML = (STATIC_DIR / "index.html").resolve()
# The page's first render runs before /api/capabilities answers. A hosted
# instance marks its index so that render already shows the hosted page
# (js/api.js reads the mark) instead of flashing the local one.
_HOSTED_MARK = b'<meta charset="UTF-8" />\n<meta name="easyicu-deployment" content="hosted" />'


def _hosted_index_response(status_code: int) -> Response:
    # A clinician's first browser has no stored language, so js/i18n.js
    # starts from the page's lang: the instance's language setting.
    from easyicu.webserver import settings

    lang = b"zh-CN" if settings.load_settings().get("language") == "zh" else b"en"
    body = _INDEX_HTML.read_bytes()
    body = body.replace(b'<html lang="en">', b'<html lang="' + lang + b'">', 1)
    body = body.replace(b'<meta charset="UTF-8" />', _HOSTED_MARK, 1)
    return Response(body, status_code=status_code, media_type="text/html")


class ContentHashedStaticFiles(StaticFiles):
    """Serve packaged assets with ETags derived from bytes, not mtimes."""

    def __init__(self, *, directory: str, html: bool) -> None:
        super().__init__(directory=directory, html=html)
        root = Path(directory)
        self._content_etags = {
            path.resolve(): (
                (path.stat().st_mtime_ns, path.stat().st_size),
                f'"{hashlib.sha256(path.read_bytes()).hexdigest()}"',
            )
            for path in root.rglob("*")
            if path.is_file()
        }

    def file_response(self, full_path, stat_result, scope, status_code=200):
        if hosted.is_hosted() and Path(full_path).resolve() == _INDEX_HTML:
            return _hosted_index_response(status_code)
        request_headers = Headers(scope=scope)
        response = FileResponse(full_path, status_code=status_code, stat_result=stat_result)
        key = Path(full_path).resolve()
        stamp = (stat_result.st_mtime_ns, stat_result.st_size)
        cached = self._content_etags.get(key)
        if cached is None or cached[0] != stamp:
            cached = (stamp, f'"{hashlib.sha256(key.read_bytes()).hexdigest()}"')
            self._content_etags[key] = cached
        response.headers["ETag"] = cached[1]
        if self.is_not_modified(response.headers, request_headers):
            return NotModifiedResponse(response.headers)
        return response


def _package_version() -> str:
    """Single source of truth for the version reported by the web API.

    Hardcoding it here made the OpenAPI doc, error reports and run evidence
    disagree with the installed package (0.1.0 vs 1.0.0), which is exactly the
    kind of drift that wastes time during support triage.
    """

    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("easyicu")
    except PackageNotFoundError:  # pragma: no cover - source checkout w/o install
        return "0+unknown"


app = FastAPI(title="EasyICU", version=_package_version(), dependencies=[Depends(hosted.guard_request)])
app.add_middleware(GZipMiddleware, minimum_size=500)
install_desktop_session(app)


@app.on_event("startup")
def _refuse_a_shared_unix_socket() -> None:
    # First, before the lease or any service starts: uvicorn binds the socket
    # only after startup, so a refusal here never opens it.
    socket_path = configured_unix_socket()
    if hosted.is_hosted() and not socket_path:
        raise RuntimeError("Hosted EasyICU requires its private Unix socket.")
    public_origin()  # Validate administrator configuration before accepting requests.
    if socket_path:
        require_private_unix_socket_directory(socket_path)


@app.on_event("startup")
def _install_stack_dump_signal() -> None:
    from easyicu.webserver import stack_dump

    stack_dump.install()


@app.on_event("startup")
def _acquire_web_deployment_lease() -> None:
    acquire_single_process_lease()
    try:
        from easyicu.webserver import durable_research, jobs, state_paths

        jobs.MANAGER.enable_persistence(state_paths.state_root() / "webserver-jobs.sqlite3")
        try:
            reconcile_review_recovery_records()
        except WebReviewRecoveryError:
            # Individual review recovery queries still fail closed. The job
            # journal itself must load successfully before accepting new jobs.
            pass
        # Starlette runs this handler on the event loop's thread, where DBOS
        # refuses its synchronous calls.  Relaunch re-dispatches an active job
        # and asks its workflow status, so a restart during a run failed to
        # start (preview 11-03).  The service starts on a worker thread.
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="durable-research-start") as starter:
            starter.submit(durable_research.start_service, state_paths.state_root()).result()
    except BaseException:
        from easyicu.webserver import durable_research
        if durable_research.stop_service():
            release_single_process_lease()
        raise
    # After the lease: a second process on the same home never warms.
    hosted_warmup.start()


@app.on_event("shutdown")
def _release_web_deployment_lease() -> None:
    from easyicu.webserver.jobs import MANAGER
    from easyicu.webserver import durable_research

    MANAGER.cancel_all("server_shutdown")
    shutdown_pi_copilot_service()
    shutdown_codex_auth()
    # A synchronous provider callback may still be draining after cancellation.
    # Keep the process lease until it exits; a replacement cannot overlap it.
    if durable_research.stop_service():
        release_single_process_lease()


WEB_ALLOWED_HOSTS = resolve_allowed_hosts()
app.add_middleware(AllowedHostsMiddleware, allowed_hosts=WEB_ALLOWED_HOSTS)


def _is_proxied_request(request: Request) -> bool:
    return any(header in request.headers for header in PROXY_HEADERS)


def _is_local_web_client(request: Request) -> bool:
    if hosted.is_hosted() and trusts_proxy():
        # Uvicorn replaces client with X-Forwarded-For on a trusted UDS peer.
        # The listener coordinate still proves which private socket accepted it.
        socket_scope = {**request.scope, "client": None}
        if is_local_unix_socket_peer(socket_scope):
            return True
    if request.client is None:
        # A Unix-socket peer has no address. Only the private socket this
        # server was configured for counts (host_security).
        return is_local_unix_socket_peer(request.scope)
    peer = request.client.host
    if peer in {"testclient", "testserver"}:
        return True
    try:
        address = ipaddress.ip_address(peer)
    except ValueError:
        return False
    if address.is_loopback:
        return True
    return bool(
        address.version == 6 and address.ipv4_mapped and address.ipv4_mapped.is_loopback
    )


@app.middleware("http")
async def local_clients_only(request: Request, call_next):
    """Keep filesystem and job APIs local until the product has remote auth."""
    if not _is_local_web_client(request):
        return JSONResponse(
            status_code=403,
            content={"detail": "EasyICU WebApp accepts loopback clients only."},
        )
    # A loopback peer is only evidence of a local user when nothing sits in
    # front. Put this behind nginx, caddy, an SSH forward or a desktop proxy
    # and every remote request arrives from 127.0.0.1 — the check above passes
    # for the whole internet, and these APIs read and write the filesystem.
    # The forwarding headers are what gives that away; a browser on this
    # machine does not send them.
    if _is_proxied_request(request) and not trusts_proxy():
        return JSONResponse(
            status_code=403,
            content={
                "detail": (
                    "This request was forwarded by a proxy. EasyICU WebApp has no "
                    "remote authentication, so a loopback peer behind a proxy is "
                    "not proof of a local user. Connect directly, or set "
                    "EASYICU_WEB_TRUST_PROXY=1 if the proxy in front of it "
                    "authenticates every request itself."
                )
            },
        )
    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        origin = request.headers.get("origin")
        cross_site = request.headers.get("sec-fetch-site", "").lower() == "cross-site"
        if origin:
            try:
                source = urlsplit(origin)
                target = public_origin() or urlsplit(str(request.base_url))
                source_port = source.port or (443 if source.scheme == "https" else 80)
                target_port = target.port or (443 if target.scheme == "https" else 80)
                cross_site = cross_site or (
                    source.scheme, source.hostname, source_port
                ) != (target.scheme, target.hostname, target_port)
                cross_site = cross_site or bool(source.username or source.password)
                if hosted.is_hosted():
                    cross_site = cross_site or bool(
                        source.path not in {"", "/"} or source.query or source.fragment
                    )
            except ValueError:
                cross_site = True
        if cross_site:
            return JSONResponse(status_code=403, content={"detail": "Cross-origin write requests are not allowed."})
    return await call_next(request)


@app.middleware("http")
async def native_ui_security_headers(request: Request, call_next):
    started = time.monotonic()
    response = await call_next(request)
    if request.headers.get("X-EasyICU-Restore") == "1":
        elapsed_ms = (time.monotonic() - started) * 1000
        logging.info("guided_restore http %d %.0f", response.status_code, elapsed_ms)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault(
        "Permissions-Policy",
        "camera=(), microphone=(), geolocation=()",
    )
    response.headers.setdefault(
        "Content-Security-Policy",
        "; ".join(
            (
                "default-src 'self'",
                "base-uri 'none'",
                "object-src 'none'",
                "frame-ancestors 'self'",
                "form-action 'self'",
                "script-src 'self'",
                "style-src 'self' 'unsafe-inline'",
                "img-src 'self' data: blob:",
                "font-src 'self'",
                "connect-src 'self'",
                "frame-src 'self' blob:",
            )
        ),
    )
    path = request.url.path
    if path in {"/", "/index.html"}:
        response.headers["Cache-Control"] = "no-store"
        response.headers["Pragma"] = "no-cache"
    elif path.startswith(("/js/", "/css/", "/vendor/")):
        # StaticFiles provides content-derived ETags. ``no-cache`` permits the
        # browser to retain bytes while requiring revalidation, so unchanged
        # assets can return 304 without pretending these unhashed filenames are
        # immutable.
        response.headers["Cache-Control"] = "no-cache"
        if "Pragma" in response.headers:
            del response.headers["Pragma"]
    return response


# Registration order is a compatibility contract; keep the root static mount last.
app.include_router(system_router)
app.include_router(clinician_skills_router)
app.include_router(data_map_router)
app.include_router(search_router)
app.include_router(attention_router)
app.include_router(trust_help_router)
app.include_router(study_replay_router)
app.include_router(extensions_router)
app.include_router(local_data_router)
app.include_router(reviews_router)
app.include_router(extraction_router)
app.include_router(workspaces_router)
app.include_router(study_contexts_router)
app.include_router(demo_source_catalog_router)
app.include_router(job_submission_router)
app.include_router(demo_source_submission_router)
app.include_router(agent_control_router)
app.include_router(non_executable_proposal_router)
app.include_router(guided_router)
app.include_router(copilot_router)
app.include_router(pi_copilot_router)
app.include_router(page_guide_router)
app.include_router(ideas_router)
app.include_router(agent_artifact_router)
app.include_router(job_lifecycle_router)


# Static frontend last, mounted at root, with HTML serving so "/" -> index.html.
app.mount(
    "/",
    ContentHashedStaticFiles(directory=str(STATIC_DIR), html=True),
    name="static",
)

# No ``main()`` here on purpose. This module used to carry a second entry point
# that bound port 8502 while the real console script (``easyicu-webapp`` ->
# ``easyicu.webserver.__main__:main``) binds 8765, so the docs, the launcher and
# this file each named a different port. ``__main__.py`` owns host/port.
