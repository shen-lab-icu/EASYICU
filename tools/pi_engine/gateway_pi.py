"""Host Unix-socket gateway for engine=pi tool dispatch and metered Responses relay.

Adapted from C180 spike/harness/gateway.py:
- /tool dispatches through registry_bridge.dispatch inside the isolated compute bwrap.
- /v1/responses serves the offline stub model (--stub) or forwards to the configured
  Responses-compatible relay (with optional S2432 HTTP(S) proxy support).
- Records S2432 Events usage, timing.py trace timestamps, and aggregate guard logs.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import http.client
from http.server import BaseHTTPRequestHandler
import json
import math
import os
from pathlib import Path
from socketserver import ThreadingMixIn, UnixStreamServer
from threading import Lock
from typing import Any
from urllib.parse import urlsplit

from easyicu.pi_engine.contracts import EngineConfig
from sandbox_pi import PYTHON, compute_command, sandboxed_call
from stub_model_pi import build_rounds, fixture

DEFAULT_MODEL = "gpt-6-luna"
MAX_REQUEST = 8_000_000


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(_: str) -> Any:
    raise ValueError("non-finite JSON constant")


def _finite_float(text: str) -> float:
    val = float(text)
    if not math.isfinite(val):
        raise ValueError("non-finite float")
    return val


def strict_json(payload: bytes | str) -> Any:
    return json.loads(
        payload,
        object_pairs_hook=_unique_pairs,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
    )


def project_tools(request: dict[str, Any], allowed_names: set[str]) -> set[str] | None:
    """Ensure the Responses request exposes only the registered pe_* catalog tools."""
    selected: set[str] = set()
    original = request.get("tools", [])
    if original:
        kept = []
        for tool in original:
            if (
                isinstance(tool, dict)
                and tool.get("type") == "function"
                and isinstance(tool.get("name"), str)
                and tool["name"] in allowed_names
            ):
                selected.add(tool["name"])
                kept.append(tool)
        request["tools"] = kept
    return selected if selected == allowed_names else None


def approved_item(item: Any, selected: set[str]) -> bool:
    if not isinstance(item, Mapping):
        return False
    kind = item.get("type")
    if kind == "function_call":
        return item.get("name") in selected and not item.get("namespace")
    return kind in {"message", "reasoning"}


def _parse_proxy(relay_scheme: str, proxy_env: Mapping[str, str] | None) -> str | None:
    if not proxy_env:
        return None
    keys = ("https_proxy", "HTTPS_PROXY") if relay_scheme == "https" else ("http_proxy", "HTTP_PROXY")
    for key in keys:
        if proxy_env.get(key):
            return proxy_env[key]
    return None


class PiGateway(ThreadingMixIn, UnixStreamServer):
    daemon_threads = True

    def __init__(
        self,
        endpoint: str,
        *,
        run: Path,
        stage: dict[str, Any],
        config: EngineConfig,
        allowed_tools: set[str],
        model: str,
        relay: str | None,
        api_key: str | None,
        proxy_env: Mapping[str, str] | None,
        event_sink,
        guard_sink,
        events_cls,
        utc_now_fn,
    ) -> None:
        self.run = run
        self.stage = stage
        self.config = config
        self.allowed_tools = set(allowed_tools)
        self.model = model
        self.relay = urlsplit(relay) if relay else None
        if self.relay and (
            self.relay.scheme not in {"http", "https"}
            or not self.relay.hostname
            or self.relay.username
            or self.relay.query
            or self.relay.fragment
            or not self.relay.path.rstrip("/").endswith("/v1")
        ):
            raise ValueError("invalid relay URL")
        self.api_key = api_key
        self.proxy_env = dict(proxy_env or {})
        self.event_sink = event_sink
        self.guard_sink = guard_sink
        self.events = events_cls()
        self.utc_now = utc_now_fn
        self.trace: list[dict[str, Any]] = []
        self.lock = Lock()
        self.calls = 0
        self.model_requests = 0
        self.failure: str | None = None
        self.tool_call_counts: Counter[str] = Counter()
        self.guard_status_counts: Counter[str] = Counter()
        self.stub_rounds = build_rounds(self.allowed_tools)
        super().__init__(str(endpoint), _PiGatewayHandler)

    def stamp(self, kind: str, event: str | None = None, call: int | None = None) -> None:
        payload: dict[str, Any] = {} if event is None else {"type": event}
        if call is not None:
            payload["call_id"] = call
        self.trace.append({"timestamp": self.utc_now(), "type": kind, "payload": payload})

    def audit(self, handle, event: dict[str, Any]) -> None:
        handle.write(json.dumps(event, ensure_ascii=True) + "\n")
        handle.flush()

    def dispatch_in_sandbox(self, name: Any, arguments: Any) -> dict[str, Any]:
        if not isinstance(name, str) or name not in self.allowed_tools or not isinstance(arguments, dict):
            return {
                "status": "error",
                "error_code": "invalid_tool_request",
                "summary": "Tool request rejected by gateway allowlist.",
                "data": {},
                "files": [],
                "guard": "blocked",
            }
        ctx_meta = {
            "session_id": f"pi-{self.run.name}",
            "run_id": self.run.name,
            "workspace": "/case/work",
            "source": {
                "database": self.stage.get("library_database", self.stage.get("db", "miiv")),
                "path": f"/case/data/{self.stage['raw_directory']}",
                "format": "csv.gz",
            },
            "config": self.config.model_dump(),
            "guard_log": "/case/work/guard_log.jsonl",
        }
        worker_req = json.dumps({"name": name, "arguments": arguments, "ctx": ctx_meta}).encode("utf-8")
        cmd = compute_command(
            self.run,
            int(self.stage["seed"]),
            [str(PYTHON), "-B", "-P", "/harness/tool_worker.py"],
        )
        status, stdout = sandboxed_call(cmd, stdin_bytes=worker_req, limit=262_144, timeout=180)
        if status != "completed":
            return {
                "status": "error",
                "error_code": status,
                "summary": f"Sandboxed tool execution failed ({status}).",
                "data": {},
                "files": [],
                "guard": "blocked",
            }
        try:
            parsed = strict_json(stdout)
            if not isinstance(parsed, dict):
                raise ValueError("non-object tool response")
            return parsed
        except (ValueError, UnicodeError, RecursionError):
            return {
                "status": "error",
                "error_code": "invalid_tool_output",
                "summary": "Sandboxed tool returned invalid JSON.",
                "data": {},
                "files": [],
                "guard": "blocked",
            }

    def consume(self, event: dict[str, Any]) -> None:
        if event.get("type") not in {"response.completed", "response.incomplete"}:
            return
        response = event.get("response")
        if not isinstance(response, dict) or response.get("model") != self.model:
            self.failure = "resolved_model_mismatch"
            return
        raw = response.get("usage")
        if not isinstance(raw, dict):
            self.failure = "provider_usage_missing"
            return
        usage = {
            "input_tokens": raw.get("input_tokens"),
            "output_tokens": raw.get("output_tokens"),
            "cached_input_tokens": (raw.get("input_tokens_details") or {}).get("cached_tokens", 0),
            "reasoning_output_tokens": (raw.get("output_tokens_details") or {}).get("reasoning_tokens", 0),
        }
        self.events.consume(json.dumps({"type": "provider.receipt", "model": self.model}))
        self.events.consume(json.dumps({"type": "turn.completed", "usage": usage}))
        self.stamp("token_usage_record")


class _PiGatewayHandler(BaseHTTPRequestHandler):
    server: PiGateway

    def log_message(self, *_: Any) -> None:
        pass

    def reply(self, status: int, payload: bytes, mime: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self) -> None:
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_REQUEST:
                raise ValueError("invalid body size")
            payload = self.rfile.read(size)
            request = strict_json(payload)
            if self.path == "/tool":
                self._handle_tool(request)
            elif self.path == "/v1/responses":
                self._handle_model(request)
            else:
                self.reply(404, b"{}")
        except (OSError, TypeError, ValueError, RecursionError, http.client.HTTPException):
            try:
                self.reply(400, b'{"error":"bridge_request_failed"}')
            except OSError:
                pass

    def _handle_tool(self, request: Any) -> None:
        gateway = self.server
        name = request.get("name") if isinstance(request, dict) else "unknown"
        arguments = request.get("arguments", {}) if isinstance(request, dict) else {}
        with gateway.lock:
            gateway.calls += 1
            call_id = gateway.calls
            gateway.stamp("response_item", "function_call", call_id)
        decision = gateway.dispatch_in_sandbox(name, arguments)
        guard_status = str(decision.get("guard", "blocked"))
        tool_label = name if isinstance(name, str) else "unknown"
        with gateway.lock:
            gateway.stamp("response_item", "function_call_output", call_id)
            gateway.tool_call_counts[tool_label] += 1
            gateway.guard_status_counts[guard_status] += 1
            gateway.audit(
                gateway.guard_sink,
                {
                    "tool": tool_label,
                    "status": decision.get("status", "error"),
                    "guard": guard_status,
                    "error_code": decision.get("error_code"),
                },
            )
        self.reply(200, json.dumps(decision, ensure_ascii=True).encode("utf-8"))

    def _handle_model(self, request: Any) -> None:
        gateway = self.server
        if not isinstance(request, dict) or request.get("model") != gateway.model or request.get("stream") is not True:
            self.reply(400, b'{"error":"invalid_model_request"}')
            return
        selected = project_tools(request, gateway.allowed_tools)
        if selected is None:
            gateway.failure = "unexpected_tool_surface"
            gateway.audit(gateway.event_sink, {"type": "unexpected_tool_surface"})
            self.reply(400, b'{"error":"unexpected_tool_surface"}')
            return
        with gateway.lock:
            index = gateway.model_requests
            gateway.model_requests += 1
        if gateway.relay is None:
            if not self._stub_observed(request, index):
                gateway.failure = "stub_guard_evidence_missing"
                self.reply(400, b'{"error":"stub_guard_evidence_missing"}')
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for chunk in fixture(index, gateway.stub_rounds, gateway.model):
                self._observe(chunk.splitlines()[1], selected)
                self.wfile.write(chunk)
                self.wfile.flush()
        else:
            self._forward(json.dumps(request).encode("utf-8"), selected)

    def _stub_observed(self, request: dict[str, Any], index: int) -> bool:
        if index == 0:
            return True
        if index > len(self.server.stub_rounds):
            return False
        outputs = [
            item.get("output")
            for item in request.get("input", [])
            if isinstance(item, dict) and item.get("type") == "function_call_output"
        ]
        if not outputs:
            return False
        last_text = json.dumps(outputs[-1])
        return '"guard"' in last_text or "guard" in last_text

    def _observe(self, line: bytes, selected: set[str]) -> None:
        if not line.startswith(b"data: "):
            return
        try:
            event = strict_json(line[6:])
        except (ValueError, UnicodeError):
            return
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        items: list[Any] = []
        if kind in {"response.output_item.added", "response.output_item.done"}:
            items = [event.get("item")]
        elif kind in {"response.completed", "response.incomplete"}:
            items = event.get("response", {}).get("output", [])
        if any(not approved_item(item, selected) for item in items):
            self.server.failure = "unexpected_provider_tool_call"
            return
        with self.server.lock:
            self.server.consume(event)

    def _forward(self, payload: bytes, selected: set[str]) -> None:
        gateway = self.server
        target = gateway.relay
        assert target is not None
        is_loopback = target.hostname in {"127.0.0.1", "localhost", "::1"}
        proxy_url = None if is_loopback else _parse_proxy(target.scheme, gateway.proxy_env)
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if gateway.api_key:
            headers["Authorization"] = "Bearer " + gateway.api_key

        request_path = target.path.rstrip("/") + "/responses"
        if proxy_url:
            proxy = urlsplit(proxy_url)
            if target.scheme == "https":
                conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                    proxy.hostname, proxy.port, timeout=180
                )
                conn.set_tunnel(target.hostname, target.port or 443)
            else:
                conn = http.client.HTTPConnection(proxy.hostname, proxy.port, timeout=180)
                request_path = f"{target.scheme}://{target.netloc}{request_path}"
        else:
            protocol = http.client.HTTPSConnection if target.scheme == "https" else http.client.HTTPConnection
            conn = protocol(target.hostname, target.port, timeout=180)

        try:
            conn.request("POST", request_path, payload, headers)
            response = conn.getresponse()
            if response.status != 200:
                gateway.failure = "provider_http_error"
                gateway.audit(
                    gateway.event_sink,
                    {"type": "provider.error", "error": {"code": "provider_http_error", "status": response.status}},
                )
                self.reply(response.status, b'{"error":"provider_http_error"}')
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            while line := response.readline(2_000_000):
                self._observe(line, selected)
                if gateway.failure:
                    break
                self.wfile.write(line)
                self.wfile.flush()
        finally:
            conn.close()
