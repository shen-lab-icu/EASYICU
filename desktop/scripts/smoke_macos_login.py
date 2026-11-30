#!/usr/bin/env python3
"""Verify that the packaged desktop backend opens its copyable sign-in URL."""

import argparse
from contextlib import suppress
import http.client
import json
import os
from pathlib import Path
import secrets
import shlex
import signal
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit

from smoke_macos import _free_port, _ready, backend_command

FIXTURE_URL = "https://auth.openai.com/oauth/authorize?state=desktop%20smoke&scope=openid"
LOGIN_PATH = "/api/agent-runs/codex-auth/login"
OPENER_OBSERVATION_SECONDS = 2


class SmokeFailure(Exception):
    pass


def _python_executable(path: Path, source: str) -> None:
    path.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -X utf8 -c {shlex.quote(source)} "$@"\n',
        encoding="utf-8",
    )
    path.chmod(0o700)


def _fixtures(bin_dir: Path, calls: Path) -> None:
    # webbrowser's default macOS controller sends one AppleScript command on stdin.
    _python_executable(bin_dir / "osascript", f"""
import json, re, sys
command = sys.stdin.read()
match = re.fullmatch(r'open location "([^"\\r\\n]+)"\\n?', command) if not sys.argv[1:] else None
with open({str(calls)!r}, 'a', encoding='utf-8') as log:
    log.write(json.dumps(match[1] if match else None) + '\\n')
sys.exit(0 if match else 1)
""")
    _python_executable(bin_dir / "codex", f"""
import json, os, sys
if sys.argv[1:] != ['app-server']:
    sys.exit(2)
results = {{
    'initialize': {{'codexHome': os.environ['CODEX_HOME']}},
    'account/read': {{'account': None, 'requiresOpenaiAuth': True}},
    'account/login/start': {{'type': 'chatgpt', 'loginId': 'desktop-smoke', 'authUrl': {FIXTURE_URL!r}}},
}}
for line in sys.stdin:
    request = json.loads(line)
    if 'id' in request:
        method = request['method']
        if method == 'account/login/start' and request['params']['type'] != 'chatgpt':
            sys.exit(2)
        result = results[method]
        print(json.dumps({{'id': request['id'], 'result': result}}), flush=True)
""")


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise SmokeFailure("login response has duplicate JSON fields")
    return fields


def _start_login(port: int, token: str) -> str:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        connection.request("POST", LOGIN_PATH, body="{}", headers={
            "X-EasyICU-Desktop-Token": token,
            "Content-Type": "application/json",
        })
        response = connection.getresponse()
        if response.status != 200:
            raise SmokeFailure(f"login start returned HTTP {response.status}")
        reply = json.loads(response.read(), object_pairs_hook=_unique_fields)
    finally:
        connection.close()
    auth_url = reply.get("auth_url") if isinstance(reply, dict) else None
    if not isinstance(auth_url, str) or not auth_url.strip():
        raise SmokeFailure("login response is missing a copyable auth_url")
    if reply.get("login_started") is not True or reply.get("browser_opened") is not True:
        raise SmokeFailure("backend did not report a started login and successful browser launch")
    return auth_url


def _check_opener(calls: Path, auth_url: str) -> None:
    raw = calls.read_bytes() if calls.exists() else b""
    lines = raw.splitlines()
    if len(lines) != 1:
        raise SmokeFailure(f"expected exactly one opener call, recorded {len(lines)}")
    if not raw.endswith(b"\n"):
        raise SmokeFailure("opener record is incomplete")
    url = json.loads(lines[0])
    if not isinstance(url, str):
        raise SmokeFailure("expected one open location URL on osascript stdin without arguments")
    opened = urlsplit(url)
    if opened.scheme != "https" or opened.netloc.lower() != "auth.openai.com":
        raise SmokeFailure("opener did not receive an HTTPS URL at auth.openai.com")
    if url != auth_url:
        raise SmokeFailure("copyable auth_url differs from the URL sent to osascript")
    if auth_url != FIXTURE_URL:
        raise SmokeFailure("sign-in did not use the offline Codex fixture URL")


def _stop(process: subprocess.Popen) -> None:
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def _smoke(app: Path, profile: Path) -> None:
    home, state, runtime, bin_dir = (profile / name for name in ("home", "state", "runtime", "bin"))
    for directory in (home, state, runtime, bin_dir):
        directory.mkdir()
    calls = profile / "opener.jsonl"
    _fixtures(bin_dir, calls)
    port, token = _free_port(), secrets.token_hex(32)
    command = backend_command(app, port=port, state=state, runtime=runtime, parent_pid=os.getpid())
    # Popen replaces the whole environment. Only system tools and the fixtures
    # are on PATH, with the bundled Node directory added by the backend itself.
    env = {
        "HOME": str(home),
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "TMPDIR": str(profile),
        "EASYICU_CODEX_EXECUTABLE": str(bin_dir / "codex"),
        "EASYICU_DESKTOP_SESSION_TOKEN": token,
        "EASYICU_DISABLE_PROVIDER_ENV_FILE": "1",
    }
    process = subprocess.Popen(
        command, env=env, cwd=profile, start_new_session=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        failure = _ready(process, port, token)
        if failure:
            raise SmokeFailure(failure)
        if calls.exists():
            raise SmokeFailure("opener was called before login start")
        auth_url = _start_login(port, token)
        # Keep the backend alive through the window for opener work deferred past the response.
        try:
            process.wait(timeout=OPENER_OBSERVATION_SECONDS)
        except subprocess.TimeoutExpired:
            _check_opener(calls, auth_url)
        else:
            raise SmokeFailure("backend exited during opener observation")
    finally:
        _stop(process)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, required=True, help="Path to the installed EasyICU.app")
    args = parser.parse_args()
    try:
        with tempfile.TemporaryDirectory(prefix="easyicu-login-smoke-") as profile:
            _smoke(args.app.resolve(), Path(profile).resolve())
    except SmokeFailure as exc:
        print(f"macOS login smoke failed: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, http.client.HTTPException) as exc:
        # Report the failure type without echoing a response, URL or environment.
        print(f"macOS login smoke failed: {type(exc).__name__}", file=sys.stderr)
        return 1
    print("macOS login smoke passed: one opener call matched the copyable sign-in URL")
    return 0


if __name__ == "__main__":
    sys.exit(main())
