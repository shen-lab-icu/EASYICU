"""Minimal stdio client for the official Codex App Server protocol.

This module owns JSON-RPC process transport only. Browser cookies and the
filesystem location of each user's managed ChatGPT login belong to the Web
session owner; Research Agent policy and evidence authority remain unchanged.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from io import BufferedReader
from pathlib import Path
from typing import Any

from ...state_paths import state_root
from ..authority.secret_redaction import redact_text_secrets
from .subprocess_env import CODEX_APP_SERVER_EXECUTABLE_ENV
from .subprocess_env import build_provider_subprocess_env


_CHATGPT_APP_CODEX = Path("/Applications/ChatGPT.app/Contents/Resources/codex")
_CHATGPT_APP_CODEX_CLI = Path(
    "/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex"
)
_CODEX_NAME = "codex.exe" if os.name == "nt" else "codex"
_LOGIN_SHELL_TIMEOUT_SECONDS = 5.0
_SETTING_INVALID = "codex_auth_executable_setting_invalid"
_VERSION = re.compile(rb"codex(?:-cli)? ([0-9]+\.[0-9]+\.[0-9]+)(?=\s|$)")


def bundled_codex_executable() -> Path | None:
    """The pinned Codex CLI the desktop installer ships beside the backend.

    The frozen backend lives at ``resources/backend/<backend>``; the build
    (``desktop/scripts/build_common.stage_codex``) places Codex at
    ``resources/codex/<codex>``. A source checkout has no bundled copy.
    """

    if not getattr(sys, "frozen", False):
        return None
    return Path(sys.executable).resolve().parent.parent / "codex" / _CODEX_NAME


def _account_home() -> Path | None:
    # The App Server environment carries an isolated HOME; installed tools
    # live under the operating-system account's real home directory.
    try:
        import pwd

        return Path(pwd.getpwuid(os.getuid()).pw_dir)
    except (ImportError, KeyError, OSError):
        home = os.environ.get("USERPROFILE") or os.environ.get("HOME")
        return Path(home) if home else None


def _installed_codex_candidates() -> list[Path]:
    """Usual install locations that a Finder- or Start-menu-launched app's PATH omits."""

    home = _account_home()
    candidates: list[Path] = []
    if home is not None:
        candidates += [
            home / ".local" / "bin" / _CODEX_NAME,
            home / ".codex" / "packages" / "standalone" / "current" / "bin" / _CODEX_NAME,
            home / ".npm-global" / "bin" / _CODEX_NAME,
            home / ".volta" / "bin" / _CODEX_NAME,
        ]
        nvm = home / ".nvm" / "versions" / "node"
        try:
            versions = sorted(nvm.glob("*/bin"), key=lambda item: item.parent.name, reverse=True)
        except OSError:
            versions = []
        candidates += [directory / _CODEX_NAME for directory in versions]
    if os.name == "nt":
        appdata = os.environ.get("APPDATA")
        if appdata:
            candidates.append(Path(appdata) / "npm" / "codex.cmd")
    else:
        candidates += [Path("/opt/homebrew/bin/codex"), Path("/usr/local/bin/codex")]
    return candidates


def _login_shell_codex() -> Path | None:
    """Ask the account's login shell, which loads the user's own PATH setup."""

    if os.name == "nt":
        return None
    shell = ""
    try:
        import pwd

        shell = pwd.getpwuid(os.getuid()).pw_shell
    except (ImportError, KeyError, OSError):
        shell = os.environ.get("SHELL", "")
    if not shell or not Path(shell).is_absolute():
        return None
    home = _account_home()
    environment = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin"}
    if home is not None:
        environment["HOME"] = str(home)
    try:
        result = subprocess.run(
            [shell, "-lc", "command -v codex"],
            capture_output=True,
            text=True,
            timeout=_LOGIN_SHELL_TIMEOUT_SECONDS,
            env=environment,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if result.returncode != 0 or not lines:
        return None
    found = Path(lines[-1])
    return found if found.is_absolute() else None


def _usable(path: Path | None) -> bool:
    if path is None:
        return False
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return False
    return resolved.is_file() and os.access(resolved, os.X_OK)


class CodexAppServerError(RuntimeError):
    """Typed App Server boundary failure with a stable reason code."""

    def __init__(self, code: str, message: str = "") -> None:
        raw_code = str(code or "").strip()
        self.code = (
            raw_code
            if re.fullmatch(r"[a-z][a-z0-9_]{2,79}", raw_code)
            else "codex_app_server_error"
        )
        self.reason_code = self.code
        self.easyicu_safe_diagnostic = {
            "owner": "easyicu.providers.codex_app_server_v1",
            "reason_code": self.reason_code,
        }
        super().__init__(message or self.code)


#: Codex ``codexErrorInfo`` kinds that name a model-service or network fault,
#: not a request the service rejected; the same ephemeral turn may be retried.
_CODEX_TRANSIENT_TURN_KINDS = frozenset(
    {
        "httpConnectionFailed",
        "internalServerError",
        "responseStreamConnectionFailed",
        "responseStreamDisconnected",
        "serverOverloaded",
    }
)
#: App Server boundary failures that recur on a fresh process when the account
#: service or the network is briefly unavailable.
_CODEX_TRANSIENT_REASONS = frozenset(
    {"codex_auth_app_server_exited", "codex_auth_app_server_request_failed"}
)
CODEX_TRANSIENT_BACKOFF_SECONDS = (2.0, 6.0)
_SAFE_CODEX_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")


def codex_executed_model(
    started_model: object,
    notifications: Iterable[Mapping[str, Any]],
    *,
    thread_id: str,
    turn_id: str,
) -> str | None:
    """Resolve the model reported for this turn, including any provider reroute."""
    model = started_model
    for event in notifications:
        params = event.get("params")
        if (
            event.get("method") == "model/rerouted"
            and isinstance(params, Mapping)
            and params.get("threadId") == thread_id
            and params.get("turnId") == turn_id
        ):
            model = params.get("toModel")
    if isinstance(model, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", model):
        return model if redact_text_secrets(model) == model else None
    return None


def codex_turn_failure(error: Any, status: str) -> Exception:
    """Type one failed turn with its closed kind, never its free text."""

    info = error.get("codexErrorInfo") if isinstance(error, Mapping) else None
    kind_meta: Any = None
    if isinstance(info, Mapping) and len(info) == 1:
        info, kind_meta = next(iter(info.items()))
    kind = str(info or status or "unknown")
    diagnostic: dict[str, Any] = {
        "error_kind": kind if _SAFE_CODEX_TOKEN_RE.fullmatch(kind) else "unknown"
    }
    wire_status = kind_meta.get("httpStatusCode") if isinstance(kind_meta, Mapping) else None
    if type(wire_status) is int and 100 <= wire_status <= 599:
        diagnostic["http_status"] = wire_status
    message = error.get("message") if isinstance(error, Mapping) else None
    try:
        body = json.loads(message) if isinstance(message, str) else None
    except ValueError:
        body = None
    if isinstance(body, Mapping):
        provider_error = body.get("error")
        code = provider_error.get("code") if isinstance(provider_error, Mapping) else None
        if isinstance(code, str) and _SAFE_CODEX_TOKEN_RE.fullmatch(code):
            diagnostic["provider_error_code"] = code
        http_status = body.get("status")
        if type(http_status) is int and 100 <= http_status <= 599:
            diagnostic["http_status"] = http_status
    failure = CodexAppServerError(
        "codex_app_server_turn_failed",
        "codex_app_server_turn_failed:" + diagnostic["error_kind"],
    )
    failure.easyicu_safe_diagnostic.update(diagnostic)
    return failure


def codex_diagnostic_is_transient(diagnostic: Mapping[str, Any]) -> bool:
    """Whether a typed App Server diagnostic names a retryable service fault."""

    reason = diagnostic.get("reason_code")
    if reason in _CODEX_TRANSIENT_REASONS:
        return True
    if reason != "codex_app_server_turn_failed":
        return False
    http_status = diagnostic.get("http_status")
    if type(http_status) is int:
        # The service's own status outranks the transport kind: a rejected
        # request (4xx other than a timeout) recurs, a 5xx may not.
        if 500 <= http_status <= 599 or http_status == 408:
            return True
        if 400 <= http_status <= 499:
            return False
    return diagnostic.get("error_kind") in _CODEX_TRANSIENT_TURN_KINDS


def codex_failure_is_transient(exc: BaseException) -> bool:
    diagnostic = getattr(exc, "easyicu_safe_diagnostic", None)
    return isinstance(diagnostic, Mapping) and codex_diagnostic_is_transient(diagnostic)


def selected_codex_path(raw: str) -> Path:
    text = re.sub(r"""^(["'])(.*)\1$""", r"\2", raw.strip())
    path = Path(text).expanduser()
    if not path.is_absolute() or not path.exists():
        raise CodexAppServerError("not_found")
    if not _usable(path) or (os.name == "nt" and path.suffix.lower() != ".exe"):
        raise CodexAppServerError("not_executable")
    return path


def probe_codex_version(path: Path, timeout: float = 5) -> str:
    windows = os.name == "nt"
    env = build_provider_subprocess_env("codex", required_keys=("SYSTEMROOT",))
    env["PATH"] = codex_child_path(str(path), env)
    process = subprocess.Popen(
        [str(path), "--version"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=not windows,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if windows else 0,
    )
    data = bytearray()

    def read() -> None:
        with BufferedReader(process.stdout.raw, 1) as stream:
            data.extend(stream.read(4096))
        if len(data) < 4096:
            process.wait()

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    reader.join(timeout)
    timed_out = reader.is_alive()
    if timed_out or len(data) == 4096:
        with suppress(OSError, subprocess.TimeoutExpired):
            if windows:
                taskkill = Path(env["SYSTEMROOT"]) / "System32" / "taskkill.exe"
                command = [str(taskkill), "/F", "/T", "/PID", str(process.pid)]
                quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
                subprocess.run(command, timeout=1, **quiet)
            else:
                os.killpg(process.pid, signal.SIGKILL)
        process.kill()
        process.wait()
        raise CodexAppServerError("timeout" if timed_out else "no_version")
    if process.returncode == 0 and (match := _VERSION.match(data)):
        return match[1].decode("ascii")
    raise CodexAppServerError("no_version")


def _resolved_executable(path: Path, *, error_code: str) -> str:
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise CodexAppServerError(error_code) from exc
    if not resolved.is_file() or not os.access(resolved, os.X_OK):
        raise CodexAppServerError(error_code)
    return str(resolved)


def resolve_codex_app_server_executable(
    environment: Mapping[str, str],
    *,
    configured: str = "codex",
) -> str:
    """Resolve one reviewed App Server binary without mutating global tools."""

    override = str(environment.get(CODEX_APP_SERVER_EXECUTABLE_ENV) or "").strip()
    if override:
        candidate = Path(override)
        if not candidate.is_absolute():
            raise CodexAppServerError("codex_auth_executable_override_invalid")
        return _resolved_executable(
            candidate,
            error_code="codex_auth_executable_override_invalid",
        )

    configured_text = str(configured or "codex").strip() or "codex"
    configured_path = Path(configured_text)
    if configured_path.is_absolute():
        return _resolved_executable(
            configured_path,
            error_code="codex_auth_executable_missing",
        )
    if configured_path.name != configured_text:
        raise CodexAppServerError("codex_auth_executable_missing")

    if configured_text == "codex":
        if os.environ.get("EASYICU_HOSTED") != "1":
            mod = sys.modules.get("easyicu.webserver.settings")
            try:
                default = state_root() / "webserver_settings.json"
                file = getattr(mod, "_CONFIG_PATH", default)
                text = file.read_text("utf-8").lstrip()
                data, _ = json.JSONDecoder().raw_decode(text)
                if (raw := data.get("codex_executable_path")) is not None:
                    return str(selected_codex_path(raw))
            except FileNotFoundError:
                pass
            except (AttributeError, OSError, ValueError, CodexAppServerError):
                raise CodexAppServerError(_SETTING_INVALID) from None
        bundled = bundled_codex_executable()
        if _usable(bundled):
            return str(bundled.resolve())

    for chatgpt_codex in (_CHATGPT_APP_CODEX, _CHATGPT_APP_CODEX_CLI):
        if chatgpt_codex.is_file() and os.access(chatgpt_codex, os.X_OK):
            return str(chatgpt_codex.resolve())

    executable = shutil.which(
        configured_text,
        path=environment.get("PATH"),
    )
    if executable is not None:
        return str(Path(executable).resolve())
    if configured_text != "codex":
        raise CodexAppServerError("codex_auth_executable_missing")
    # An app opened from Finder or the Start menu inherits a minimal PATH.
    # These are absolute, unresolved locations: a launcher script there
    # (npm, nvm) finds its interpreter beside it (see codex_child_path).
    for candidate in _installed_codex_candidates():
        if _usable(candidate):
            return str(candidate)
    found = _login_shell_codex()
    if _usable(found):
        return str(found)
    raise CodexAppServerError("codex_auth_executable_missing")


def codex_child_path(executable: str, environment: Mapping[str, str]) -> str:
    """PATH for the App Server child: the executable's own directory first.

    An npm/nvm ``codex`` is a ``#!/usr/bin/env node`` launcher whose ``node``
    sits in the same directory; a Finder-launched app's PATH lacks it.
    """

    current = str(environment.get("PATH") or "")
    directory = str(Path(executable).parent)
    parts = [part for part in current.split(os.pathsep) if part]
    if directory in parts:
        return current
    return os.pathsep.join([directory, *parts])


class CodexAppServerRuntime:
    """One initialized Codex App Server stdio process."""

    def __init__(
        self,
        *,
        environment: Mapping[str, str],
        cwd: Path,
        executable: str = "codex",
        request_timeout: float = 30.0,
        experimental_api: bool = False,
    ) -> None:
        self._environment = {str(key): str(value) for key, value in environment.items()}
        self._cwd = Path(cwd).resolve()
        self._executable = str(executable or "codex")
        self._request_timeout = max(0.1, float(request_timeout))
        self._experimental_api = bool(experimental_api)
        self._process: subprocess.Popen[str] | None = None
        self._request_id = 0
        self._pending: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._notifications: list[dict[str, Any]] = []
        self._notification_offset = 0
        self._stderr: list[str] = []
        self._lifecycle_lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._state = threading.Condition(threading.RLock())
        self._reader: threading.Thread | None = None
        self._stderr_reader: threading.Thread | None = None

    @property
    def notification_count(self) -> int:
        with self._state:
            return self._notification_offset + len(self._notifications)

    def start(self) -> None:
        """Spawn, initialize, and prove the exact isolated ``CODEX_HOME``."""

        with self._lifecycle_lock:
            if self._process is not None and self._process.poll() is None:
                return
            codex_home_raw = str(self._environment.get("CODEX_HOME") or "").strip()
            home_raw = str(self._environment.get("HOME") or "").strip()
            if not codex_home_raw or not home_raw:
                raise CodexAppServerError("codex_auth_isolated_home_required")
            codex_home = Path(codex_home_raw).resolve()
            home = Path(home_raw).resolve()
            if not codex_home.is_absolute() or not home.is_absolute():
                raise CodexAppServerError("codex_auth_isolated_home_invalid")
            self._cwd.mkdir(parents=True, exist_ok=True, mode=0o700)
            home.mkdir(parents=True, exist_ok=True, mode=0o700)
            codex_home.mkdir(parents=True, exist_ok=True, mode=0o700)
            executable = resolve_codex_app_server_executable(
                self._environment,
                configured=self._executable,
            )
            try:
                process = subprocess.Popen(
                    # App Server uses stdio by default. Recent Codex versions
                    # reject the older, undocumented --stdio argument.
                    [executable, "app-server"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                    cwd=self._cwd,
                    env={
                        **self._environment,
                        "PATH": codex_child_path(executable, self._environment),
                    },
                )
            except OSError as exc:
                raise CodexAppServerError(
                    "codex_auth_app_server_start_failed",
                    type(exc).__name__,
                ) from exc
            self._process = process
            self._reader = threading.Thread(
                target=self._read_stdout,
                name="easyicu-codex-app-server-stdout",
                daemon=True,
            )
            self._stderr_reader = threading.Thread(
                target=self._read_stderr,
                name="easyicu-codex-app-server-stderr",
                daemon=True,
            )
            self._reader.start()
            self._stderr_reader.start()
            try:
                initialized = self._request_started(
                    "initialize",
                    {
                        "clientInfo": {
                            "name": "easyicu-research-agent",
                            "version": "1",
                        },
                        "capabilities": {"experimentalApi": self._experimental_api},
                    },
                    timeout=self._request_timeout,
                )
                observed_home = Path(
                    str(initialized.get("codexHome") or "")
                ).resolve()
                if observed_home != codex_home:
                    raise CodexAppServerError("codex_auth_home_mismatch")
                self.notify("initialized")
            except Exception:
                self.close()
                raise

    def request(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        self.start()
        return self._request_started(
            method,
            params,
            timeout=self._request_timeout if timeout is None else float(timeout),
        )

    def _request_started(
        self,
        method: str,
        params: Mapping[str, Any] | None,
        *,
        timeout: float,
    ) -> dict[str, Any]:
        with self._state:
            self._request_id += 1
            request_id = self._request_id
            mailbox: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
            self._pending[request_id] = mailbox
        payload: dict[str, Any] = {"id": request_id, "method": str(method)}
        if params is not None:
            payload["params"] = dict(params)
        try:
            self._write(payload)
            try:
                response = mailbox.get(timeout=max(0.1, float(timeout)))
            except queue.Empty as exc:
                raise CodexAppServerError(
                    "codex_auth_app_server_timeout",
                    f"App Server request timed out: {method}",
                ) from exc
        finally:
            with self._state:
                self._pending.pop(request_id, None)
        if response.get("_transport_exited") is True:
            raise CodexAppServerError("codex_auth_app_server_exited", self._safe_stderr())
        error = response.get("error")
        if error is not None:
            code = "codex_auth_app_server_request_failed"
            if isinstance(error, Mapping) and int(error.get("code") or 0) == -32601:
                code = "codex_auth_app_server_method_unsupported"
            raise CodexAppServerError(code, f"App Server request failed: {method}")
        result = response.get("result")
        if result is None:
            return {}
        if not isinstance(result, Mapping):
            raise CodexAppServerError("codex_auth_app_server_result_invalid")
        return dict(result)

    def notify(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {"method": str(method)}
        if params is not None:
            payload["params"] = dict(params)
        self._write(payload)

    def wait_for_notification(
        self,
        predicate: Callable[[dict[str, Any]], bool],
        *,
        after: int = 0,
        timeout: float,
        hard_timeout: float | None = None,
        progress_predicate: Callable[[dict[str, Any]], bool] | None = None,
    ) -> dict[str, Any]:
        if progress_predicate is not None and hard_timeout is None:
            raise ValueError("progress-aware notification wait requires hard_timeout")
        started = time.monotonic()
        idle_timeout = max(0.1, float(timeout))
        idle_deadline = started + idle_timeout
        hard_deadline = started + max(
            0.1,
            float(timeout if hard_timeout is None else hard_timeout),
        )
        index = max(0, int(after))
        with self._state:
            while True:
                start = max(0, index - self._notification_offset)
                for notification in self._notifications[start:]:
                    if predicate(notification):
                        return dict(notification)
                    if progress_predicate is not None and progress_predicate(
                        notification
                    ):
                        idle_deadline = time.monotonic() + idle_timeout
                index = self._notification_offset + len(self._notifications)
                now = time.monotonic()
                if now >= hard_deadline:
                    raise CodexAppServerError("codex_auth_notification_hard_timeout")
                remaining = min(idle_deadline, hard_deadline) - now
                if remaining <= 0:
                    raise CodexAppServerError("codex_auth_notification_timeout")
                process = self._process
                if process is None or process.poll() is not None:
                    raise CodexAppServerError(
                        "codex_auth_app_server_exited",
                        self._safe_stderr(),
                    )
                self._state.wait(timeout=remaining)

    def notifications_since(self, index: int = 0) -> list[dict[str, Any]]:
        with self._state:
            start = max(0, int(index) - self._notification_offset)
            return [dict(item) for item in self._notifications[start:]]

    def close(self) -> None:
        with self._lifecycle_lock:
            process = self._process
            self._process = None
            if process is None:
                return
            with self._state:
                self._wake_pending_after_exit()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3.0)
            with self._state:
                self._state.notify_all()

    def _write(self, payload: Mapping[str, Any]) -> None:
        process = self._process
        if process is None or process.poll() is not None or process.stdin is None:
            raise CodexAppServerError(
                "codex_auth_app_server_exited",
                self._safe_stderr(),
            )
        encoded = json.dumps(
            dict(payload),
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        try:
            with self._write_lock:
                process.stdin.write(encoded + "\n")
                process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise CodexAppServerError("codex_auth_app_server_write_failed") from exc

    def _read_stdout(self) -> None:
        process = self._process
        stream = process.stdout if process is not None else None
        if stream is None:
            return
        for raw_line in stream:
            try:
                message = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if not isinstance(message, dict):
                continue
            request_id = message.get("id")
            if isinstance(request_id, int) and (
                "result" in message or "error" in message
            ):
                with self._state:
                    mailbox = self._pending.get(request_id)
                if mailbox is not None:
                    try:
                        mailbox.put_nowait(message)
                    except queue.Full:
                        pass
                continue
            if "method" in message and "id" not in message:
                with self._state:
                    self._notifications.append(message)
                    if len(self._notifications) > 1_024:
                        del self._notifications[:512]
                        self._notification_offset += 512
                    self._state.notify_all()
        with self._state:
            # Ignore a delayed EOF from an earlier process after a restart.
            if self._process is process:
                self._wake_pending_after_exit()

    def _wake_pending_after_exit(self) -> None:
        """Wake callers while holding ``_state`` when this process exits."""
        for mailbox in self._pending.values():
            try:
                mailbox.put_nowait({"_transport_exited": True})
            except queue.Full:
                pass
        self._state.notify_all()

    def _read_stderr(self) -> None:
        process = self._process
        stream = process.stderr if process is not None else None
        if stream is None:
            return
        for raw_line in stream:
            line = redact_text_secrets(raw_line.strip())[:500]
            if not line:
                continue
            with self._state:
                self._stderr.append(line)
                if len(self._stderr) > 20:
                    del self._stderr[:-20]

    def _safe_stderr(self) -> str:
        with self._state:
            return " | ".join(self._stderr[-3:])[:1_000]

    def __enter__(self) -> "CodexAppServerRuntime":
        self.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


__all__ = [
    "CodexAppServerError",
    "CodexAppServerRuntime",
    "bundled_codex_executable",
    "codex_child_path",
    "resolve_codex_app_server_executable",
]
