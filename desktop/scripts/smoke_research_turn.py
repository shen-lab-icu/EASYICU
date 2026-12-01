#!/usr/bin/env python3
"""Exercise research mode on a running desktop backend with disposable state."""

import argparse
import http.client
import json
import math
import socket
import threading
import time
import uuid
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote, urlencode

HOST = "127.0.0.1"
MODEL = "release-gate-stub"
REPLY = "Stub reply for the release gate."
API = "/api/copilot/pi"
TITLE = "Research turn release gate"


class GateError(Exception):
    """A diagnostic safe to include in the gate result."""


class ModelHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def send_body(self, status, body, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, data):
        self.send_body(status, json.dumps(data).encode())

    def do_GET(self):
        if self.path == "/v1/models":
            model = {"id": MODEL, "object": "model"}
            self.send_json(200, {"object": "list", "data": [model]})
        else:
            self.send_json(404, {"error": "unknown model route"})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_json(404, {"error": "unknown model route"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8 * 1024 * 1024:
                raise ValueError
            request = json.loads(self.rfile.read(size))
        except (ValueError, UnicodeError):
            self.send_json(400, {"error": "invalid model request"})
            return
        if (
            not isinstance(request, dict)
            or request.get("model") != MODEL
            or not request.get("messages")
        ):
            self.send_json(400, {"error": "expected stub model and messages"})
            return

        response = {
            "id": "chatcmpl-release-gate",
            "created": int(time.time()),
            "model": MODEL,
        }
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        if request.get("stream") is not True:
            message = {"role": "assistant", "content": "OK"}
            choice = {"index": 0, "message": message, "finish_reason": "stop"}
            response.update(object="chat.completion", choices=[choice], usage=usage)
            self.send_json(200, response)
            return

        response["object"] = "chat.completion.chunk"
        events = []
        for delta, reason in (
            ({"role": "assistant", "content": REPLY}, None),
            ({}, "stop"),
        ):
            choice = {"index": 0, "delta": delta, "finish_reason": reason}
            events.append({**response, "choices": [choice]})
        if (request.get("stream_options") or {}).get("include_usage"):
            events.append({**response, "choices": [], "usage": usage})
        stream = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        self.send_body(200, (stream + "data: [DONE]\n\n").encode(), "text/event-stream")


class ModelServer(ThreadingHTTPServer):
    def handle_error(self, _request, _address):
        # A dropped or malformed HTTP connection must not emit a traceback.
        pass


@contextmanager
def model_stub():
    with ModelServer((HOST, 0), ModelHandler) as server:
        worker = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}
        )
        worker.start()
        try:
            yield f"http://{HOST}:{server.server_port}/v1"
        finally:
            server.shutdown()
            worker.join()


class Backend:
    def __init__(self, port, token, deadline):
        self.port = port
        self.deadline = deadline
        self.headers = {
            "X-EasyICU-Desktop-Token": token,
            "Content-Type": "application/json",
        }

    def remaining(self, stage):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise GateError(f"{stage}: timed out")
        return remaining

    def request(self, stage, path, payload=None):
        conn = http.client.HTTPConnection(HOST, self.port)
        timer = None
        try:
            method = "GET" if payload is None else "POST"
            body = None if payload is None else json.dumps(payload).encode()
            conn.timeout = self.remaining(stage)
            conn.connect()
            sock = conn.sock  # getresponse() can detach the socket.

            def interrupt_request():
                with suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)

            # A socket timeout only bounds one operation. Shutdown also wakes
            # buffered header and body reads when the shared deadline expires.
            timer = threading.Timer(self.remaining(stage), interrupt_request)
            timer.daemon = True
            timer.start()
            self.remaining(stage)
            conn.request(method, path, body, self.headers)
            with conn.getresponse() as response:
                self.remaining(stage)
                if response.status != 200:
                    raise GateError(f"{stage}: HTTP {response.status}")
                result = json.load(response)
            self.remaining(stage)
            if not isinstance(result, dict):
                raise GateError(f"{stage}: expected a JSON object")
            return result
        except TimeoutError:
            raise GateError(f"{stage}: timed out") from None
        except (OSError, http.client.HTTPException, ValueError) as exc:
            self.remaining(stage)
            raise GateError(f"{stage}: {type(exc).__name__}") from None
        finally:
            if timer is not None:
                timer.cancel()
            conn.close()


@contextmanager
def timed(seconds, name):
    start = time.monotonic()
    try:
        yield
    finally:
        seconds[name] = round(time.monotonic() - start, 3)


def configure_provider(backend, model_url, seconds):
    provider = API + "/provider-config"
    connection = {
        "provider": "custom-openai",
        "api_key": "sk-release-gate-stub",
        "base_url": model_url,
        "model": MODEL,
        "api_transport": "openai-completions",
        "enable_ai": True,
        "remember_key": False,
    }

    def verify():
        result = backend.request("provider verification", provider, connection)
        config = result.get("configuration") or {}
        verified = ("connection_verified", "inference_verified")
        if not all(config.get(flag) is True for flag in verified):
            raise GateError(
                "provider verification: connection_verified and inference_verified required"
            )

    with timed(seconds, "provider_verify"):
        verify()
        declaration = provider + "/declaration"
        state = backend.request("provider declaration", declaration)
        claim = {
            field: state[field]
            for field in ("connection", "notice_key", "notice_version")
        }
        claim.update(value="on_device", channel="settings_ui")
        saved = backend.request("provider declaration", declaration, claim)
        if saved.get("value") != "on_device":
            raise GateError("provider declaration: on_device was not saved")
        # The declaration changes the fingerprint covered by verification.
        verify()


def assistant_replied(session):
    for entry in session.get("transcript", []):
        if entry.get("role") != "assistant":
            continue
        content = entry.get("content", [])
        if isinstance(content, list):
            content = "".join(
                block.get("text", "")
                for block in content
                if block.get("type") == "text"
            )
        if isinstance(content, str) and REPLY in content:
            return True
    return False


def run_gate(backend, model_url, seconds):
    configure_provider(backend, model_url, seconds)
    project_id = f"release-gate-{uuid.uuid4().hex}"
    project = {"project_id": project_id, "title": TITLE}
    initialization = {**project, "confirm_initialization": True}
    backend.request(
        "project initialization", API + "/projects/initialize", initialization
    )
    session_options = {
        **project,
        "agent_mode": "research",
        "research_provider": "api",
        "thinking_level": "off",
        "external_llm_opt_in": True,
    }
    with timed(seconds, "session_create"):
        result = backend.request("session create", API + "/sessions", session_options)
        session_id = (result.get("session") or {}).get("session_id")
        if not isinstance(session_id, str) or not session_id:
            raise GateError("session create: missing session ID")

    with timed(seconds, "first_turn"):
        session_path = API + "/sessions/" + quote(session_id, safe="")
        message = {"project_id": project_id, "message": "Reply with a short greeting."}
        result = backend.request(
            "first turn submit", session_path + "/message", message
        )
        if not result.get("job_id"):
            raise GateError("first turn submit: missing job ID")
        status_path = session_path + "?" + urlencode({"project_id": project_id})
        while True:
            result = backend.request("first turn poll", status_path)
            session = result.get("session") or {}
            status = session.get("last_turn_status")
            if status in ("failed", "interrupted", "cancelled"):
                raise GateError(f"first turn: {status}")
            if status == "done":
                if not assistant_replied(session):
                    raise GateError("first turn: completed without the stub reply")
                return
            time.sleep(min(0.25, backend.remaining("first turn")))


class GateParser(argparse.ArgumentParser):
    def error(self, _message):
        raise GateError("invalid arguments; use --help for usage")


def main(argv=None):
    parser = GateParser(description=__doc__)
    parser.add_argument("--backend-port", type=int, required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--timeout", type=float, default=300)
    seconds = dict.fromkeys(("provider_verify", "session_create", "first_turn"))
    failure = None
    try:
        args = parser.parse_args(argv)
        if not 0 < args.backend_port <= 65535 or not args.token.strip():
            raise GateError("a valid backend port and desktop token are required")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise GateError("timeout must be a positive finite number of seconds")
        with model_stub() as url:
            backend = Backend(
                args.backend_port, args.token, time.monotonic() + args.timeout
            )
            run_gate(backend, url, seconds)
    except GateError as exc:
        failure = str(exc)
    except KeyboardInterrupt:
        failure = "interrupted"
    except Exception as exc:
        failure = f"unexpected error: {type(exc).__name__}"
    outcome = {
        "gate": "research_turn",
        "ok": failure is None,
        "failure": failure,
        "seconds": seconds,
    }
    print(json.dumps(outcome))
    return int(failure is not None)


if __name__ == "__main__":
    raise SystemExit(main())
