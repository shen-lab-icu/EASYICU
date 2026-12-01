"""Per-browser Codex/ChatGPT authentication for the native Web product.

The browser receives only an opaque HttpOnly session cookie. Codex-managed
tokens stay inside an isolated server-side ``CODEX_HOME``. They are never
returned to the browser or copied into a project; the isolated Pi conversation
process may read the current access credential in memory from that exact home.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import stat
import tempfile
import threading
import time
import webbrowser
from concurrent.futures import Future
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from typing import Any, Literal, Mapping
from urllib.parse import urlsplit

from fastapi import Request, Response

from easyicu.research_agent.providers.codex_app_server import (
    CodexAppServerError,
    CodexAppServerRuntime,
    codex_executed_model,
)
from easyicu.research_agent.providers.subprocess_env import (
    build_provider_subprocess_env,
)
from easyicu.webserver import state_paths
from easyicu.webserver.hosted import deployment_kind
from easyicu.webserver.model_recommendation import (
    PROBE_PROMPT,
    PROBE_TIMEOUT_SECONDS,
    ModelRecommendation,
    ModelSelection,
    RecommendationReason,
    newest_models,
    recommend_model,
)

_LOG = logging.getLogger(__name__)
_ACCOUNT_TTL_SECONDS = 10.0
_MODEL_CATALOG_TTL_SECONDS = 60.0

COOKIE_NAME = "easyicu_codex_user_session"
SESSION_MAX_AGE_SECONDS = 30 * 24 * 60 * 60
_TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{40,100}")
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_USER_CODE_RE = re.compile(r"[A-Za-z0-9-]{4,32}")
_MODEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_SUBSCRIPTION_MODEL_CATALOG_AUTHORITY = "easyicu.codex-subscription-model-catalog/1"
_MAX_CODEX_AUTH_FILE_BYTES = 256 * 1024


class CodexAccountSessionError(ValueError):
    """Stable, sanitized user-session boundary failure."""

    def __init__(self, code: str) -> None:
        self.code = str(code)
        super().__init__(self.code)


# The human sentence the API client shows in place of the code (api.js reads
# detail.reason). Bilingual because the server does not know the reader's
# language; the guided error copy keeps a sentence that contains Chinese.
_REASONS = {
    "codex_auth_executable_missing": (
        "未找到 codex：请安装 codex（npm i -g @openai/codex），或改用「API 连接」填入 API key；"
        "也可以从 GitHub 下载最新版 EasyICU 重新安装（安装包自带 codex）。"
        " Codex was not found: install it (npm i -g @openai/codex), or choose \u201cAPI connection\u201d and enter an API key;"
        " or reinstall the latest EasyICU from GitHub (it includes codex)."
    ),
    "codex_auth_executable_override_invalid": (
        "环境变量 EASYICU_CODEX_EXECUTABLE 必须是可执行的 codex 程序的完整路径。请改正或删除它，然后重启 EasyICU。"
        " EASYICU_CODEX_EXECUTABLE must be the full path of an executable codex program. Fix or remove it, then restart EasyICU."
    ),
    "codex_auth_app_server_start_failed": (
        "Codex 程序无法启动。请重新安装最新版 EasyICU，或改用自己的 API key 连接模型。"
        " The Codex program could not start. Reinstall the latest EasyICU, or connect a model with your own API key."
    ),
}


def error_detail(code: str) -> dict[str, str]:
    """HTTP error detail for a session failure: the stable code plus, when known, what to do."""

    detail = {"error": str(code)}
    reason = _REASONS.get(str(code))
    if reason:
        detail["reason"] = reason
    return detail


@dataclass(frozen=True)
class CodexSessionCoordinates:
    binding_sha256: str
    root: Path
    home: Path
    codex_home: Path
    runtime_cwd: Path


@dataclass
class _ManagedRuntime:
    runtime: CodexAppServerRuntime
    login_id: str = ""
    login_flow: str = ""
    auth_url: str = ""
    verification_url: str = ""
    user_code: str = ""
    account_status: dict[str, Any] | None = None
    account_checked_at: float = 0
    account_refreshed_at: float = float("-inf")
    account_identity: tuple[str, str] | None = field(default=None, repr=False)
    account_notification_cursor: int = 0
    account_update: object | None = field(default=None, repr=False)
    catalog: list[dict[str, Any]] | None = None
    catalog_failure: str = ""
    catalog_checked_at: float = float("-inf")
    catalog_update: Future[None] | None = None
    recommendation_update: threading.Thread | None = None
    model_lock: Any = field(default_factory=threading.RLock, repr=False)
    last_recommendation: ModelRecommendation | None = None
    lock: Any = field(default_factory=threading.RLock, repr=False)
    request_lock: Any = field(default_factory=threading.Lock, repr=False)
    retired: threading.Event = field(default_factory=threading.Event, repr=False)

    def request(
        self, method: str, params: Mapping[str, Any], *, timeout: float,
    ) -> dict[str, Any]:
        # The transport starts a process on request. Serialize that admission
        # with close, and refuse workers that were queued before retirement.
        with self.request_lock:
            if self.retired.is_set():
                raise CodexAppServerError("codex_auth_login_required")
            return self.runtime.request(method, params, timeout=timeout)

    def close(self) -> None:
        self.retired.set()
        _invalidate_catalog(self)
        with self.request_lock:
            self.runtime.close()


_RUNTIMES: dict[str, _ManagedRuntime] = {}
_RUNTIMES_LOCK = threading.RLock()


def _timed(metric: str):
    def decorate(operation):
        @wraps(operation)
        def measured(*args, **kwargs):
            started = time.monotonic()
            try:
                return operation(*args, **kwargs)
            finally:
                _LOG.info("%s=%.1f", metric, (time.monotonic() - started) * 1000)

        return measured

    return decorate


def _sessions_root() -> Path:
    return state_paths.state_root() / "codex-user-sessions"


def _binding(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _coordinates(token: str, *, create: bool) -> CodexSessionCoordinates:
    if _TOKEN_RE.fullmatch(token) is None:
        raise CodexAccountSessionError("codex_auth_session_invalid")
    binding = _binding(token)
    if _DIGEST_RE.fullmatch(binding) is None:  # pragma: no cover - hashlib invariant
        raise CodexAccountSessionError("codex_auth_session_invalid")
    root = (_sessions_root() / binding).resolve()
    sessions_root = _sessions_root().resolve()
    if root.parent != sessions_root:
        raise CodexAccountSessionError("codex_auth_session_invalid")
    coordinates = CodexSessionCoordinates(
        binding_sha256=binding,
        root=root,
        home=root / "home",
        codex_home=root / "codex",
        runtime_cwd=root / "runtime",
    )
    if create:
        for path in (
            sessions_root,
            coordinates.root,
            coordinates.home,
            coordinates.codex_home,
            coordinates.runtime_cwd,
        ):
            if path.is_symlink():
                raise CodexAccountSessionError("codex_auth_session_invalid")
            path.mkdir(parents=True, exist_ok=True, mode=0o700)
            if (
                path.is_symlink()
                or not path.is_dir()
                or path.resolve() != path
            ):
                raise CodexAccountSessionError("codex_auth_session_invalid")
            path.chmod(0o700)
    else:
        for path in (
            coordinates.root,
            coordinates.home,
            coordinates.codex_home,
            coordinates.runtime_cwd,
        ):
            if not path.exists():
                raise CodexAccountSessionError("codex_auth_login_required")
            if (
                path.is_symlink()
                or not path.is_dir()
                or path.resolve() != path
            ):
                raise CodexAccountSessionError("codex_auth_session_invalid")
    return coordinates


def _coordinates_from_binding(
    binding_sha256: str,
) -> CodexSessionCoordinates:
    binding = str(binding_sha256 or "").strip().lower()
    if _DIGEST_RE.fullmatch(binding) is None:
        raise CodexAccountSessionError("codex_auth_session_invalid")
    sessions_root = _sessions_root().resolve()
    root = (sessions_root / binding).resolve()
    if root.parent != sessions_root:
        raise CodexAccountSessionError("codex_auth_session_invalid")
    coordinates = CodexSessionCoordinates(
        binding_sha256=binding,
        root=root,
        home=root / "home",
        codex_home=root / "codex",
        runtime_cwd=root / "runtime",
    )
    for path in (
        coordinates.root,
        coordinates.home,
        coordinates.codex_home,
        coordinates.runtime_cwd,
    ):
        if (
            not path.exists()
            or path.is_symlink()
            or not path.is_dir()
            or path.resolve() != path
        ):
            raise CodexAccountSessionError("codex_auth_login_required")
    return coordinates


def _request_token(request: Request) -> str:
    token = str(request.cookies.get(COOKIE_NAME) or "").strip()
    if not token:
        raise CodexAccountSessionError("codex_auth_login_required")
    return token


def _ensure_session(
    request: Request,
    response: Response,
) -> CodexSessionCoordinates:
    token = str(request.cookies.get(COOKIE_NAME) or "").strip()
    if _TOKEN_RE.fullmatch(token) is None:
        token = secrets.token_urlsafe(32)
    coordinates = _coordinates(token, create=True)
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=SESSION_MAX_AGE_SECONDS,
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="strict",
        path="/",
    )
    return coordinates


def environment_for_coordinates(
    coordinates: CodexSessionCoordinates,
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    source = dict(os.environ if environ is None else environ)
    source["HOME"] = str(coordinates.home)
    source["CODEX_HOME"] = str(coordinates.codex_home)
    source["EASYICU_ALLOW_EXTERNAL_LLM"] = "1"
    source["EASYICU_CODEX_SESSION_SHA256"] = coordinates.binding_sha256
    return build_provider_subprocess_env(
        "codex",
        environment=source,
        required_keys=(
            "EASYICU_ALLOW_EXTERNAL_LLM",
            "EASYICU_CODEX_SESSION_SHA256",
            "EASYICU_CODEX_MODEL",
            "CODEX_MODEL",
        ),
    )


def environment_for_request(request: Request) -> dict[str, str]:
    """Return only the current browser user's isolated account environment."""

    coordinates = _coordinates(_request_token(request), create=False)
    managed = _runtime_for(coordinates)
    with managed.lock:
        if not _status_for_managed(managed).get("authentication_verified"):
            raise CodexAccountSessionError("codex_auth_login_required")
        selection = _read_model_selection(coordinates)
    environment = environment_for_coordinates(coordinates)
    if selection.model:
        environment["EASYICU_CODEX_MODEL"] = selection.model
    return environment


def binding_for_request(request: Request) -> str:
    """Return the current verified browser binding, never its opaque cookie."""

    coordinates = _coordinates(_request_token(request), create=False)
    managed = _runtime_for(coordinates)
    with managed.lock:
        if not _status_for_managed(managed).get("authentication_verified"):
            raise CodexAccountSessionError("codex_auth_login_required")
    return coordinates.binding_sha256


def environment_for_binding(
    binding_sha256: str,
    *,
    model: str,
) -> dict[str, str]:
    """Resolve one immutable Copilot-session binding for a scientific run."""

    coordinates = _coordinates_from_binding(binding_sha256)
    managed = _runtime_for(coordinates)
    with managed.lock:
        if not _status_for_managed(managed).get("authentication_verified"):
            raise CodexAccountSessionError("codex_auth_login_required")
    selected = _validated_model(model, _catalog_for(coordinates, managed))
    environment = environment_for_coordinates(coordinates)
    environment["EASYICU_CODEX_MODEL"] = selected
    return environment


def _private_auth_file(coordinates: CodexSessionCoordinates) -> Path:
    candidate = coordinates.codex_home / "auth.json"
    try:
        metadata = candidate.lstat()
    except OSError as exc:
        raise CodexAccountSessionError("codex_auth_login_required") from exc
    if (
        candidate.is_symlink()
        or not candidate.is_file()
        or candidate.resolve() != candidate
        or candidate.parent.resolve() != coordinates.codex_home
        or metadata.st_size > _MAX_CODEX_AUTH_FILE_BYTES
        or metadata.st_mode & 0o077
    ):
        raise CodexAccountSessionError("codex_auth_file_invalid")
    return candidate


def pi_conversation_environment_for_binding(
    binding_sha256: str,
    *,
    model: str,
) -> dict[str, str]:
    """Project one verified account into an isolated Pi conversation process.

    App Server remains the sole login and refresh owner.  Pi receives only the
    exact private auth-file coordinate and rereads the current access token for
    each provider call; no credential value crosses this Python contract.
    """

    coordinates = _coordinates_from_binding(binding_sha256)
    managed = _runtime_for(coordinates)
    with managed.lock:
        current = _status_for_managed(managed, refresh_token=True)
        if not current["authentication_verified"]:
            raise CodexAccountSessionError(current["account_session_status"])
    # The conversation service admits the requested model against its live
    # snapshot. This coordinate can hold the original binding after a switch.
    selected = model.strip() if isinstance(model, str) else ""
    if not _MODEL_RE.fullmatch(selected):
        raise CodexAccountSessionError("codex_auth_model_unavailable")
    auth_file = _private_auth_file(coordinates)
    environment = environment_for_coordinates(coordinates)
    environment.update(
        {
            "EASYICU_PI_PROVIDER": "openai-codex",
            "EASYICU_PI_MODEL": selected,
            "EASYICU_PI_BASE_URL": "https://chatgpt.com/backend-api",
            "EASYICU_PI_API": "openai-codex-responses",
            "EASYICU_PI_CODEX_AUTH_FILE": str(auth_file),
            "EASYICU_PI_CODEX_SESSION_SHA256": coordinates.binding_sha256,
        }
    )
    return environment


def _runtime_for(coordinates: CodexSessionCoordinates) -> _ManagedRuntime:
    with _RUNTIMES_LOCK:
        managed = _RUNTIMES.get(coordinates.binding_sha256)
        if managed is None:
            managed = _ManagedRuntime(
                runtime=CodexAppServerRuntime(
                    environment=environment_for_coordinates(coordinates),
                    cwd=coordinates.runtime_cwd,
                    request_timeout=30.0,
                    experimental_api=True,
                )
            )
            _RUNTIMES[coordinates.binding_sha256] = managed
        return managed


def _discard_runtime(
    binding_sha256: str,
    managed: _ManagedRuntime,
) -> None:
    with _RUNTIMES_LOCK:
        if _RUNTIMES.get(binding_sha256) is managed:
            _RUNTIMES.pop(binding_sha256, None)
        managed.retired.set()
    managed.close()


def _masked_email(value: object) -> str | None:
    text = str(value or "").strip()
    if "@" not in text:
        return None
    local, domain = text.rsplit("@", 1)
    if not local or not domain:
        return None
    return f"{local[:1]}***@{domain}"


def _base_status(*, session_present: bool) -> dict[str, Any]:
    return {
        "schema_version": "easyicu.codex-user-auth-status/1",
        "provider": "codex",
        "provider_identity": "codex-app-server",
        "authentication_mode": "chatgpt_account",
        "session_present": bool(session_present),
        "authentication_verified": False,
        "account_session_present": False,
        "account_session_status": "codex_auth_login_required",
        "plan_type": None,
        "account_label": None,
        "secrets_returned": False,
    }


@_timed("status_ms")
def status(request: Request) -> dict[str, Any]:
    """Read sanitized account state for this browser only."""

    try:
        coordinates = _coordinates(_request_token(request), create=False)
    except CodexAccountSessionError:
        return _base_status(session_present=False)
    managed = _runtime_for(coordinates)
    with managed.lock:
        return _status_with_model(coordinates, managed, interactive=True)


def _recommendation_for(
    coordinates: CodexSessionCoordinates, managed: _ManagedRuntime
) -> ModelRecommendation:
    selection = _read_model_selection(coordinates)
    if managed.catalog is None and managed.catalog_failure:
        return ModelRecommendation(selection, reason=RecommendationReason.CATALOG_UNAVAILABLE)
    recommendation = managed.last_recommendation
    if recommendation is not None and recommendation.selection == selection:
        return recommendation
    return ModelRecommendation(selection)


def _status_with_model(
    coordinates: CodexSessionCoordinates, managed: _ManagedRuntime, *, interactive: bool = False,
) -> dict[str, Any]:
    current = _status_for_managed(managed, interactive=interactive)
    if current["authentication_verified"]:
        with managed.model_lock:
            _schedule_catalog_refresh(coordinates, managed)
            try:
                current.update(_recommendation_for(coordinates, managed).public_fields())
            except CodexAccountSessionError as exc:
                current["recommendation_reason_code"] = exc.code
    return current


def _invalidate_catalog(managed: _ManagedRuntime) -> None:
    with managed.model_lock:
        managed.catalog = None
        managed.catalog_failure = ""
        managed.catalog_checked_at = float("-inf")
        managed.catalog_update = None
        managed.recommendation_update = None
        managed.last_recommendation = None


def _invalidate_account(managed: _ManagedRuntime) -> None:
    managed.account_status = managed.account_update = None
    managed.account_refreshed_at = float("-inf")
    _invalidate_catalog(managed)


def _check_account_notifications(managed: _ManagedRuntime) -> None:
    cursor = managed.runtime.notification_count
    events = managed.runtime.notifications_since(managed.account_notification_cursor)
    managed.account_notification_cursor = cursor
    if any(event.get("method") == "account/updated" for event in events):
        _invalidate_account(managed)


def _read_account(managed: _ManagedRuntime, *, refresh_token: bool = False) -> dict[str, Any] | str:
    try:
        return managed.request(
            "account/read",
            {"refreshToken": refresh_token},
            timeout=30.0 if refresh_token else 15.0,
        )
    except CodexAppServerError as exc:
        return exc.code


def _apply_account_read(
    managed: _ManagedRuntime, result: dict[str, Any] | str, *, refresh_token: bool = False,
) -> dict[str, Any]:
    public = _base_status(session_present=True)
    if isinstance(result, str):
        _invalidate_account(managed)
        public["account_session_status"] = result
        return public
    account = result.get("account")
    if isinstance(account, Mapping) and account.get("type") == "chatgpt":
        identity = (str(account.get("email") or ""), str(account.get("planType") or ""))
        if managed.account_identity != identity:
            _invalidate_catalog(managed)
            managed.account_identity = identity
        public.update(
            {
                "authentication_verified": True,
                "account_session_present": True,
                "account_session_status": "codex_auth_ready",
                "plan_type": str(account.get("planType") or "unknown"),
                "account_label": _masked_email(account.get("email")),
            }
        )
        managed.login_id = ""
        managed.login_flow = ""
        managed.auth_url = ""
        managed.verification_url = ""
        managed.user_code = ""
        managed.account_status = dict(public)
        managed.account_checked_at = time.monotonic()
        if refresh_token:
            managed.account_refreshed_at = managed.account_checked_at
        return public
    managed.account_identity = None
    _invalidate_account(managed)
    if managed.login_id:
        failure = next(
            (
                item
                for item in reversed(managed.runtime.notifications_since())
                if item.get("method") == "account/login/completed"
                and (item.get("params") or {}).get("loginId") == managed.login_id
                and not bool((item.get("params") or {}).get("success"))
            ),
            None,
        )
        if failure is not None:
            managed.login_id = ""
            managed.login_flow = ""
            managed.auth_url = ""
            managed.verification_url = ""
            managed.user_code = ""
            public["account_session_status"] = "codex_auth_login_failed"
        else:
            public["account_session_status"] = "codex_auth_login_pending"
    return public


def _refresh_account(managed: _ManagedRuntime, update: object) -> None:
    result = _read_account(managed)
    with managed.lock:
        _check_account_notifications(managed)
        if managed.retired.is_set() or managed.account_update is not update:
            return
        managed.account_update = None
        _apply_account_read(managed, result)


def _status_for_managed(
    managed: _ManagedRuntime, *, refresh_token: bool = False, interactive: bool = False,
) -> dict[str, Any]:
    _check_account_notifications(managed)
    if managed.retired.is_set():
        return _base_status(session_present=True)
    now = time.monotonic()
    checked_at = managed.account_refreshed_at if refresh_token else managed.account_checked_at
    age = now - checked_at
    if managed.account_status is not None:
        if (refresh_token or not interactive) and age < _ACCOUNT_TTL_SECONDS:
            return dict(managed.account_status)
        # Refresh ahead of expiry while the interactive paths use the verified
        # snapshot. Bound the grace period for a slow App Server.
        if interactive and not refresh_token and age < 2 * _ACCOUNT_TTL_SECONDS:
            if age >= _ACCOUNT_TTL_SECONDS / 2 and managed.account_update is None:
                update = managed.account_update = object()
                threading.Thread(target=_refresh_account, args=(managed, update), daemon=True).start()
            return dict(managed.account_status)
    managed.account_update = None
    return _apply_account_read(managed, _read_account(managed, refresh_token=refresh_token), refresh_token=refresh_token)


def _validated_openai_url(value: object, *, device_code: bool) -> str:
    # D-P1-3: assert the returned domain (https + host allowlist, no userinfo).
    # The allowlist is exactly auth.openai.com; a suffix match would admit
    # attacker-controlled subdomains, so keep the exact comparison and also
    # reject explicit ports, userinfo, and fragments.
    text = str(value or "").strip()
    parsed = urlsplit(text)
    if (
        parsed.scheme != "https"
        or (parsed.hostname or "").lower() != "auth.openai.com"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port is not None
        or (device_code and parsed.path.rstrip("/") != "/codex/device")
        or (not device_code and not parsed.path.startswith("/"))
        or parsed.fragment
    ):
        raise CodexAccountSessionError("codex_auth_url_invalid")
    return text


# The desktop webview drops window.open and target=_blank, so the sign-in page
# would never appear. On the desktop the backend opens the one URL it holds,
# already validated as an OpenAI authorization address; never a client URL.
_BROWSER_OPENER = webbrowser.open


def _open_in_system_browser(url: str) -> bool:
    if not url or deployment_kind() != "desktop":
        return False
    try:
        return bool(_BROWSER_OPENER(url))
    except Exception:
        return False


def start_login(
    request: Request,
    response: Response,
    *,
    flow: str = "browser",
) -> dict[str, Any]:
    """Start Codex-managed browser OAuth, with device code as fallback."""

    coordinates = _ensure_session(request, response)
    managed = _runtime_for(coordinates)
    selected_flow = "device_code" if flow == "device_code" else "browser"
    with managed.lock:
        current = _status_with_model(coordinates, managed)
        if current["authentication_verified"]:
            return {"ok": True, "auth": current, "login_started": False}
        if managed.login_id and managed.login_flow == selected_flow:
            # Clicking again re-opens the same sign-in page.
            opened = _open_in_system_browser(managed.auth_url or managed.verification_url)
            return {
                "ok": True,
                "auth": current,
                "login_started": True,
                "browser_opened": opened,
                "flow": managed.login_flow,
                **({"auth_url": managed.auth_url} if managed.auth_url else {}),
                **(
                    {
                        "verification_url": managed.verification_url,
                        "user_code": managed.user_code,
                    }
                    if managed.verification_url and managed.user_code
                    else {}
                ),
            }
        if managed.login_id:
            try:
                managed.request(
                    "account/login/cancel",
                    {"loginId": managed.login_id},
                    timeout=15.0,
                )
            except CodexAppServerError as exc:
                raise CodexAccountSessionError(exc.code) from exc
        try:
            result = managed.request(
                "account/login/start",
                (
                    {"type": "chatgptDeviceCode"}
                    if selected_flow == "device_code"
                    else {"type": "chatgpt", "codexStreamlinedLogin": True}
                ),
                timeout=30.0,
            )
        except CodexAppServerError as exc:
            raise CodexAccountSessionError(exc.code) from exc
        login_id = str(result.get("loginId") or "").strip()
        if not login_id:
            raise CodexAccountSessionError("codex_auth_login_response_invalid")
        if selected_flow == "browser":
            auth_url = _validated_openai_url(
                result.get("authUrl"),
                device_code=False,
            )
            verification_url = ""
            user_code = ""
        else:
            auth_url = ""
            verification_url = _validated_openai_url(
                result.get("verificationUrl"),
                device_code=True,
            )
            user_code = str(result.get("userCode") or "").strip()
            if _USER_CODE_RE.fullmatch(user_code) is None:
                raise CodexAccountSessionError("codex_auth_device_code_invalid")
        managed.login_id = login_id
        managed.login_flow = selected_flow
        managed.auth_url = auth_url
        managed.verification_url = verification_url
        managed.user_code = user_code
        opened = _open_in_system_browser(auth_url or verification_url)
        return {
            "ok": True,
            "auth": _status_with_model(coordinates, managed),
            "login_started": True,
            "browser_opened": opened,
            "flow": selected_flow,
            **({"auth_url": managed.auth_url} if managed.auth_url else {}),
            **(
                {
                    "verification_url": managed.verification_url,
                    "user_code": managed.user_code,
                }
                if managed.verification_url and managed.user_code
                else {}
            ),
        }


def _model_rows(managed: _ManagedRuntime) -> tuple[list[dict[str, Any]], str]:
    rows: dict[str, dict[str, Any]] = {}
    params: dict[str, Any] = {"includeHidden": False, "limit": 100}
    cursors: set[str] = set()
    while True:
        try:
            result = managed.request("model/list", params, timeout=20.0)
        except CodexAppServerError as exc:
            return [], exc.code
        data = result.get("data") if isinstance(result, Mapping) else None
        if not isinstance(data, list):
            return [], "codex_auth_model_catalog_invalid"
        for raw in data:
            if not isinstance(raw, Mapping) or raw.get("hidden"):
                continue
            canonical = raw.get("model")
            model = canonical if "model" in raw else raw.get("id")
            if not isinstance(model, str):
                continue
            model = model.strip()
            if not _MODEL_RE.fullmatch(model) or (model.isalpha() and not canonical):
                continue
            rows.setdefault(model, {
                "id": model,
                "label": str(raw.get("displayName") or model).strip()[:160],
                "description": str(raw.get("description") or "").strip()[:400],
                "catalog_source": "codex_app_server",
                "conversation_supported": True,
            })
        cursor = result.get("nextCursor")
        if cursor is None:
            return [rows[model] for model in newest_models(rows)], ""
        if not isinstance(cursor, str) or not cursor.strip() or cursor in cursors:
            return [], "codex_auth_model_catalog_invalid"
        cursors.add(cursor)
        params = {**params, "cursor": cursor}


def _schedule_catalog_refresh(
    coordinates: CodexSessionCoordinates, managed: _ManagedRuntime, *, recommend: bool = True,
) -> Future[None] | None:
    if managed.account_status is None or managed.retired.is_set():
        return None
    if managed.catalog_update is not None:
        return managed.catalog_update
    if time.monotonic() - managed.catalog_checked_at < _MODEL_CATALOG_TTL_SECONDS:
        if recommend and managed.catalog is not None and managed.last_recommendation is None:
            _schedule_model_recommendation(coordinates, managed, managed.catalog)
        return None
    update: Future[None] = Future()
    managed.catalog_update = update
    threading.Thread(target=_refresh_catalog, args=(coordinates, managed, update, recommend), daemon=True).start()
    return update


def _schedule_model_recommendation(
    coordinates: CodexSessionCoordinates, managed: _ManagedRuntime, rows: list[dict[str, Any]],
) -> None:
    if managed.recommendation_update and managed.recommendation_update.is_alive():
        return
    managed.recommendation_update = threading.Thread(
        target=_refresh_model_selection, args=(coordinates, managed, rows), daemon=True,
    )
    managed.recommendation_update.start()


def _refresh_catalog(
    coordinates: CodexSessionCoordinates, managed: _ManagedRuntime, update: Future[None], recommend: bool,
) -> None:
    try:
        rows, failure = _model_rows(managed)
        with managed.model_lock:
            if managed.catalog_update is update:
                if failure:
                    if managed.catalog is None:
                        managed.catalog_failure = failure
                else:
                    managed.catalog_failure = ""
                    managed.catalog_checked_at = time.monotonic()
                    if managed.catalog != rows:
                        managed.catalog = rows
                        managed.last_recommendation = None
                        managed.recommendation_update = None
                    if recommend:
                        _schedule_model_recommendation(coordinates, managed, managed.catalog)
    except Exception as exc:
        update.set_exception(exc)
        return
    finally:
        with managed.model_lock:
            if managed.catalog_update is update:
                managed.catalog_update = None
    update.set_result(None)


def _catalog_for(
    coordinates: CodexSessionCoordinates, managed: _ManagedRuntime, *, recommend: bool = True,
) -> tuple[list[dict[str, Any]], str]:
    with managed.model_lock:
        if managed.account_status is None or managed.retired.is_set():
            raise CodexAccountSessionError("codex_auth_login_required")
        update = _schedule_catalog_refresh(coordinates, managed, recommend=recommend)
        if managed.catalog is not None:
            return managed.catalog, ""
    if update is not None:
        update.result()
    with managed.model_lock:
        if managed.account_status is None or managed.retired.is_set():
            raise CodexAccountSessionError("codex_auth_login_required")
        if recommend and managed.catalog is not None and managed.last_recommendation is None:
            _schedule_model_recommendation(coordinates, managed, managed.catalog)
        return managed.catalog or [], managed.catalog_failure


def _validated_model(model: str, catalog: tuple[list[dict[str, Any]], str]) -> str:
    rows, failure = catalog
    if failure:
        raise CodexAccountSessionError(failure)
    requested = model.strip() if isinstance(model, str) else ""
    if not any(row["id"] == requested for row in rows):
        raise CodexAccountSessionError("codex_auth_model_unavailable")
    return requested


def _read_model_selection(coordinates: CodexSessionCoordinates) -> ModelSelection:
    path = coordinates.root / "model-selection.json"
    try:
        metadata = path.lstat()
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1 or metadata.st_size > 1024:
            raise ValueError("invalid selection file")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(path, flags), encoding="utf-8") as handle:
            opened = os.fstat(handle.fileno())
            if not os.path.samestat(metadata, opened) or opened.st_nlink != 1:
                raise ValueError("selection file changed")
            value = json.loads(handle.read(1025))
        model, source = value["model"], value["source"]
        if not isinstance(model, str) or not _MODEL_RE.fullmatch(model) or source not in ("user", "recommended"):
            raise ValueError("invalid selection")
        return ModelSelection(model, source)
    except FileNotFoundError:
        environment = environment_for_coordinates(coordinates)
        model = str(environment.get("EASYICU_CODEX_MODEL") or environment.get("CODEX_MODEL") or "").strip()
        return ModelSelection(model, "user") if _MODEL_RE.fullmatch(model) else ModelSelection()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise CodexAccountSessionError("codex_auth_model_selection_invalid") from exc


def _save_model_selection(
    coordinates: CodexSessionCoordinates, selection: ModelSelection, *, expected: ModelSelection | None = None,
) -> ModelSelection:
    from .pi_copilot.contracts import PiCopilotError
    from .pi_copilot.locking import exclusive_file_lock

    target = coordinates.root / "model-selection.json"
    scratch = None
    try:
        with exclusive_file_lock(target.with_suffix(".lock"), code="codex_auth_model_selection_write_failed"):
            if expected is not None:
                latest = _read_model_selection(coordinates)
                if latest != expected:
                    return latest
            with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, encoding="utf-8", delete=False) as handle:
                scratch = Path(handle.name)
                json.dump({"model": selection.model, "source": selection.source}, handle)
            os.replace(scratch, target)
        return selection
    except (OSError, PiCopilotError) as exc:
        raise CodexAccountSessionError("codex_auth_model_selection_write_failed") from exc
    finally:
        if scratch is not None:
            scratch.unlink(missing_ok=True)


def _probe_account_model(managed: _ManagedRuntime, cwd: Path, model: str) -> bool:
    runtime = managed.runtime
    deadline = time.monotonic() + PROBE_TIMEOUT_SECONDS

    def remaining() -> float:
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise CodexAppServerError("codex_auth_model_probe_timeout")
        return seconds

    thread_id = turn_id = None
    try:
        started = managed.request("thread/start", {
            "cwd": str(cwd), "model": model, "ephemeral": True,
            "approvalPolicy": "never", "sandbox": "read-only", "dynamicTools": [],
            "environments": [], "runtimeWorkspaceRoots": [str(cwd)],
            "developerInstructions": "Answer briefly without inspecting files, running commands, or using tools.",
        }, timeout=remaining())
        thread = started.get("thread") or {}
        thread_id = thread.get("id") if isinstance(thread, Mapping) else None
        if not thread_id or started.get("model") != model:
            return False
        after = runtime.notification_count
        started_turn = managed.request("turn/start", {
            "threadId": thread_id, "input": [{"type": "text", "text": PROBE_PROMPT}],
            "approvalPolicy": "never", "sandboxPolicy": {"type": "readOnly", "networkAccess": False},
            "environments": [], "runtimeWorkspaceRoots": [str(cwd)],
        }, timeout=remaining())
        turn = started_turn.get("turn")
        turn_id = turn.get("id") if isinstance(turn, Mapping) else None
        if not turn_id:
            return False
        completed = runtime.wait_for_notification(
            lambda event: event.get("method") == "turn/completed"
            and (event.get("params") or {}).get("threadId") == thread_id
            and ((event.get("params") or {}).get("turn") or {}).get("id") == turn_id,
            after=after, timeout=remaining(),
        )
        ended = completed["params"]["turn"]
        notifications = runtime.notifications_since(after)
        actual_model = codex_executed_model(started.get("model"), notifications, thread_id=thread_id, turn_id=turn_id)
        has_message = any(
            isinstance(item, Mapping) and item.get("type") == "agentMessage" and str(item.get("text") or "").strip()
            for item in ended.get("items") or []
        ) or any(
            item.get("method") == "item/agentMessage/delta"
            and (item.get("params") or {}).get("turnId") == turn_id
            and str((item.get("params") or {}).get("delta") or "").strip()
            for item in notifications
        )
        turn_id = None
        return ended.get("status") == "completed" and actual_model == model and has_message
    except CodexAppServerError:
        return False
    finally:
        if turn_id:
            try:
                managed.request("turn/interrupt", {"threadId": thread_id, "turnId": turn_id}, timeout=0.25)
            except CodexAppServerError:
                pass


def _refresh_model_selection(
    coordinates: CodexSessionCoordinates, managed: _ManagedRuntime,
    rows: list[dict[str, Any]],
) -> None:
    try:
        with managed.model_lock:
            if managed.catalog is not rows:
                return
            previous = _read_model_selection(coordinates)
        result = recommend_model(
            previous,
            (row["id"] for row in rows),
            lambda model: _probe_account_model(managed, coordinates.runtime_cwd, model),
        )
        with managed.model_lock:
            if managed.catalog is not rows:
                return
            current = _read_model_selection(coordinates)
            if current != previous:
                return
            if result.selection != previous:
                current = _save_model_selection(coordinates, result.selection, expected=previous)
                if current != result.selection:
                    return
            managed.last_recommendation = result
    except CodexAccountSessionError:
        return  # Interactive reads report the typed selection error.


def _require_account(managed: _ManagedRuntime, *, interactive: bool = True) -> None:
    with managed.lock:
        if not _status_for_managed(managed, interactive=interactive)["authentication_verified"]:
            raise CodexAccountSessionError("codex_auth_login_required")


@_timed("model_catalog_ms")
def models(request: Request) -> dict[str, Any]:
    coordinates = _coordinates(_request_token(request), create=False)
    managed = _runtime_for(coordinates)
    _require_account(managed)
    rows, failure = _catalog_for(coordinates, managed)
    with managed.model_lock:
        recommendation = _recommendation_for(coordinates, managed)
    return {
        "schema_version": "easyicu.codex-user-model-catalog/1",
        "provider": "codex",
        "catalog_authority": _SUBSCRIPTION_MODEL_CATALOG_AUTHORITY,
        "catalog_status": (
            "app_server_unavailable"
            if failure
            else "app_server_verified"
        ),
        **(
            {"catalog_failure_reason_code": failure}
            if failure
            else {}
        ),
        "models": [{**row, "is_default": row["id"] == recommendation.recommended} for row in rows],
        **recommendation.public_fields(),
        "secrets_returned": False,
    }


@_timed("model_catalog_ms")
def discovered_models_for_binding(binding_sha256: str) -> list[str]:
    """Read only this saved account's discovered models (no browser fallback)."""
    coordinates = _coordinates_from_binding(binding_sha256)
    managed = _runtime_for(coordinates)
    _require_account(managed)
    rows, failure = _catalog_for(coordinates, managed)
    if failure:
        raise CodexAccountSessionError(failure)
    return [row["id"] for row in rows]


@_timed("model_select_ms")
def validated_model_for_request(
    request: Request, model: str, *, source: Literal["recommended", "user"] | None = None,
) -> str:
    """Compile a browser selection against the signed-in account catalog."""
    explicit = source == "user" or (model and source != "recommended")
    if explicit and (not isinstance(model, str) or not _MODEL_RE.fullmatch(model.strip())):
        raise CodexAccountSessionError("codex_auth_model_unavailable")
    coordinates = _coordinates(_request_token(request), create=False)
    managed = _runtime_for(coordinates)
    _require_account(managed)
    catalog = _catalog_for(coordinates, managed, recommend=not explicit)
    with managed.model_lock:
        if managed.account_status is None or managed.retired.is_set():
            raise CodexAccountSessionError("codex_auth_login_required")
        if managed.catalog is not None:
            catalog = managed.catalog, managed.catalog_failure
        recommendation = _recommendation_for(coordinates, managed)
        if explicit:
            selected = _validated_model(model, catalog)
            if source == "user" or selected != recommendation.selection.model:
                choice = ModelSelection(selected, "user")
                _save_model_selection(coordinates, choice)
                managed.last_recommendation = ModelRecommendation(choice)
            return selected
        if catalog[1]:
            raise CodexAccountSessionError(catalog[1])
        if recommendation.reason:
            raise CodexAccountSessionError(recommendation.reason.value)
        if recommendation.selection.model is None:
            raise CodexAccountSessionError("codex_auth_model_recommendation_pending")
        return _validated_model(recommendation.selection.model, catalog)


def verify_selected_model(request: Request, model: str) -> None:
    if not isinstance(model, str) or not _MODEL_RE.fullmatch(model.strip()):
        raise CodexAccountSessionError("codex_auth_model_unavailable")
    coordinates = _coordinates(_request_token(request), create=False)
    managed = _runtime_for(coordinates)
    _require_account(managed, interactive=False)
    catalog = _catalog_for(coordinates, managed)
    selected = _validated_model(model, catalog)
    if not _probe_account_model(managed, coordinates.runtime_cwd, selected):
        raise CodexAccountSessionError("codex_auth_model_probe_failed")


def status_for_coordinates(coordinates: CodexSessionCoordinates) -> dict[str, Any]:
    """Internal status variant used after the response cookie is created."""

    managed = _runtime_for(coordinates)
    with managed.lock:
        return _status_for_managed(managed)


def cancel_login(request: Request) -> dict[str, Any]:
    coordinates = _coordinates(_request_token(request), create=False)
    managed = _runtime_for(coordinates)
    failure: CodexAccountSessionError | None = None
    with managed.lock:
        if managed.login_id:
            try:
                managed.request(
                    "account/login/cancel",
                    {"loginId": managed.login_id},
                    timeout=15.0,
                )
            except CodexAppServerError as exc:
                failure = CodexAccountSessionError(exc.code)
        managed.login_id = ""
        managed.login_flow = ""
        managed.auth_url = ""
        managed.verification_url = ""
        managed.user_code = ""
    # Codex keeps the loopback callback listener alive after cancellation.
    # Closing only this browser-owned child releases the fixed callback port.
    _discard_runtime(coordinates.binding_sha256, managed)
    if failure is not None:
        raise failure
    return {"ok": True, "auth": _base_status(session_present=True)}


def logout(request: Request) -> dict[str, Any]:
    coordinates = _coordinates(_request_token(request), create=False)
    managed = _runtime_for(coordinates)
    with managed.lock:
        try:
            managed.request(
                "account/logout",
                {},
                timeout=15.0,
            )
        except CodexAppServerError as exc:
            raise CodexAccountSessionError(exc.code) from exc
        managed.login_id = ""
        managed.login_flow = ""
        managed.auth_url = ""
        managed.verification_url = ""
        managed.user_code = ""
        managed.account_identity = None
        _invalidate_account(managed)
        return {"ok": True, "auth": _status_for_managed(managed)}


def shutdown_all() -> None:
    """Stop only App Server children owned by this EasyICU process."""

    with _RUNTIMES_LOCK:
        managed = list(_RUNTIMES.values())
        _RUNTIMES.clear()
        for entry in managed:
            entry.retired.set()
    for entry in managed:
        entry.close()


__all__ = [
    "COOKIE_NAME",
    "CodexAccountSessionError",
    "CodexSessionCoordinates",
    "binding_for_request",
    "cancel_login",
    "environment_for_binding",
    "environment_for_coordinates",
    "environment_for_request",
    "logout",
    "models",
    "pi_conversation_environment_for_binding",
    "shutdown_all",
    "start_login",
    "status",
    "validated_model_for_request",
]
