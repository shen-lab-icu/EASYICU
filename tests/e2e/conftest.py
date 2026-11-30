"""Loopback dependencies for the opt-in release browser gate."""

import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pytest

AUTH_URL = "https://auth.openai.com/authorize?state=easyicu-e2e"
DEVICE_URL = "https://auth.openai.com/codex/device"
DEVICE_CODE = "TEST-1234"
MODEL = "gpt-5-easyicu-e2e"
UPDATE_VERSION = "99.0.1"
UPDATE_URL = f"https://example.invalid/releases/v{UPDATE_VERSION}"
READY_TIMEOUT_S = 30.0
ROOT = Path(__file__).resolve().parents[2]
SERIAL_L2_ERROR = "tests/e2e must run serially (-n 0); pytest-xdist is disabled for L2"
MISSING_CODEX = """import os, runpy
from easyicu.research_agent.providers.codex_app_server import (
    CodexAppServerError, resolve_codex_app_server_executable,
)
try:
    resolve_codex_app_server_executable(os.environ)
except CodexAppServerError as error:
    assert error.code == "codex_auth_executable_missing"
else:
    raise SystemExit("A real Codex is discoverable on this host")
runpy.run_module("uvicorn", run_name="__main__")
"""


def pytest_addoption(parser):
    parser.addoption("--release-v018-artifacts", type=Path)


def pytest_configure(config):
    workers = getattr(config.option, "numprocesses", None)
    if workers not in (None, 0, "0") or hasattr(config, "workerinput"):
        raise pytest.UsageError(SERIAL_L2_ERROR)


def ensure_serial_l2(env=None):
    source = os.environ if env is None else env
    if source.get("PYTEST_XDIST_WORKER"):
        raise RuntimeError(SERIAL_L2_ERROR)


def _valid_hashseed(value):
    if not isinstance(value, str):
        return ""
    if value == "random":
        return value
    if not value.isascii() or not value.isdecimal():
        return ""
    try:
        return value if int(value.lstrip("0") or "0") <= 4294967295 else ""
    except ValueError:
        return ""


def build_web_env(home, tmp_dir, *, strip_path=False, base_env=None):
    """Build a minimal Finder-like env; strip PATH only for the codex-missing case."""
    source = os.environ if base_env is None else base_env
    inherited = ("RUN_WW3_GUARD", "READ_GUARD_LOG", "PLAYWRIGHT_BROWSERS_PATH")
    env = {key: source[key] for key in inherited if source.get(key)}
    hashseed = _valid_hashseed(source.get("PYTHONHASHSEED"))
    if hashseed:
        env["PYTHONHASHSEED"] = hashseed
    py_parts = [str(ROOT / "src")]
    if env.get("RUN_WW3_GUARD"):
        py_parts.append(env["RUN_WW3_GUARD"])
    if source.get("PYTHONPATH"):
        py_parts.append(source["PYTHONPATH"])
    base_path = (
        "/usr/bin:/bin" if strip_path else (source.get("PATH") or "/usr/bin:/bin")
    )
    env.update(
        HOME=str(home),
        EASYICU_HOME=str(home),
        XDG_CACHE_HOME=str(home / ".cache"),
        XDG_CONFIG_HOME=str(home / ".config"),
        XDG_DATA_HOME=str(home / ".local" / "share"),
        TMPDIR=str(tmp_dir),
        LANG=str(source.get("LANG") or "").strip() or "C.UTF-8",
        PATH=base_path,
        OPENBLAS_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=":".join(py_parts),
    )
    return env


@pytest.fixture
def artifacts(request):
    path = request.config.getoption("--release-v018-artifacts")
    if path is None:
        pytest.skip("Opt in with --release-v018-artifacts")
    try:
        ensure_serial_l2()
    except RuntimeError as exc:
        pytest.fail(str(exc))
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


class ModelHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def reply(self, status, body, *, stream=False):
        data = json.dumps(body)
        payload = (f"data: {data}\n\ndata: [DONE]\n\n" if stream else data).encode()
        self.send_response(status)
        self.send_header(
            "Content-Type", "text/event-stream" if stream else "application/json"
        )
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/releases":
            release = {
                "tag_name": f"v{UPDATE_VERSION}",
                "html_url": UPDATE_URL,
                "draft": False,
                "body": "- Synthetic release note",
            }
            self.reply(200, [release])
            return
        if self.path != "/v1/models":
            self.reply(404, {})
            return
        self.reply(200, {"object": "list", "data": [{"id": MODEL, "object": "model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/chat/completions" or body.get("model") != MODEL:
            self.reply(404, {})
            return
        prompt = json.dumps(body.get("messages", []), ensure_ascii=False)
        answer = "OK"
        if "Describe an ICU stay without analyzing" in prompt:
            answer = "An ICU stay is one episode of ICU care."
        elif body.get("tools") and "MIMIC-IV demo" in prompt:
            if "How many ICU stays and unique patients" in prompt:
                answer = "Synthetic demo totals: 30 ICU stays and 20 unique patients."
            else:
                answer = "The synthetic demo has no first-day lactate measurements."
        message = {"role": "assistant", "content": answer}
        if not body.get("stream"):
            self.reply(200, {"choices": [{"message": message}]})
            return
        choice = {"index": 0, "delta": message, "finish_reason": "stop"}
        chunk = {
            "id": "synthetic-turn",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": MODEL,
            "choices": [choice],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        }
        self.reply(200, chunk, stream=True)


@pytest.fixture(scope="session")
def model_server():
    with ThreadingHTTPServer(("127.0.0.1", 0), ModelHandler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1"
        finally:
            server.shutdown()
            worker.join()


def write_codex(directory):
    """Stub both CLI login and the App Server login over stdio."""
    directory.mkdir()
    executable = directory / "codex"
    executable.write_text(
        f"""#!{sys.executable}
import json, os, sys

if sys.argv[1:2] == ["login"]:
    print({AUTH_URL!r}, {DEVICE_CODE!r}, sep="\\n", flush=True)
    sys.stdin.read()
elif sys.argv[1:] == ["app-server"]:
    for line in sys.stdin:
        request = json.loads(line)
        if "id" not in request:
            continue
        method = request["method"]
        params = request.get("params", {{}})
        if method == "initialize":
            result = {{"codexHome": os.environ["CODEX_HOME"]}}
        elif method == "account/read":
            result = {{"account": None, "requiresOpenaiAuth": True}}
        elif method == "account/login/start":
            result = {{"loginId": "release-e2e", "type": params["type"]}}
            if params["type"] == "chatgptDeviceCode":
                result.update(verificationUrl={DEVICE_URL!r}, userCode={DEVICE_CODE!r})
            else:
                result.update(authUrl={AUTH_URL!r})
        elif method == "account/login/cancel":
            result = {{"status": "canceled"}}
        else:
            print(json.dumps({{"id": request["id"], "error": {{"code": -32601, "message": "Not scripted"}}}}), flush=True)
            continue
        print(json.dumps({{"id": request["id"], "result": result}}), flush=True)
else:
    raise SystemExit(1)
""",
        encoding="utf-8",
    )
    executable.chmod(0o700)


@pytest.fixture(params=["en", "zh"])
def locale(request):
    return request.param


@pytest.fixture
def web_launch():
    """Per-flow server environment and optional setup script."""
    return {}, None


@pytest.fixture
def web(artifacts, request, tmp_path, web_launch):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    missing_codex = request.node.originalname == "test_a4_missing_codex"
    env = build_web_env(home, tmp_path, strip_path=missing_codex)
    overrides, setup = web_launch
    env.update(overrides)
    env.setdefault("BROWSER", "/bin/true")
    command = [sys.executable, "-m", "uvicorn"]
    if setup:
        command = [sys.executable, str(setup)]
    if not missing_codex:
        write_codex(tmp_path / "bin")
        env["PATH"] = f"{tmp_path / 'bin'}:{env['PATH']}"
    else:
        # Give OS-level Codex discovery the same fresh home as the app.
        passwd = tmp_path / "passwd"
        uid, gid = os.getuid(), os.getgid()
        passwd.write_text(f"easyicu:x:{uid}:{gid}::{home}:/usr/sbin/nologin\n")
        prefix = ["bwrap", "--die-with-parent", "--unshare-user"]
        prefix.extend(("--ro-bind", "/", "/", "--dev", "/dev"))
        prefix.extend(("--bind", str(tmp_path), str(tmp_path)))
        prefix.extend(("--ro-bind", str(passwd), "/etc/passwd", "--"))
        command = prefix + [sys.executable, "-c", MISSING_CODEX]
        env["READ_GUARD_LOG"] = str(tmp_path / "guard.log")
    output = artifacts / f"{request.node.name}.server.log"
    with socket.socket() as listener, output.open("w") as log:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        command.append("easyicu.webserver.app:app")
        command.extend(("--fd", str(listener.fileno()), "--no-access-log"))
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            pass_fds=(listener.fileno(),),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            print(f"Webserver PID {process.pid}", flush=True)
            deadline = time.monotonic() + READY_TIMEOUT_S
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(f"{url}/api/health", timeout=0.5):
                        break
                except (URLError, TimeoutError):
                    time.sleep(0.1)
            else:
                pytest.fail(
                    f"Uvicorn readiness failed for recorded PID {process.pid}; see {output}"
                )
            yield url, env
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
