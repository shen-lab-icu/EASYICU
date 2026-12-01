"""Synthetic tests for subagent clearance and the run-wide provider token budget."""

from __future__ import annotations

from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest
from tests.support.node import run_node

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_PI_DIR = REPO_ROOT / "tools/pi_engine"
SUBAGENT_EXT = REPO_ROOT / "src/easyicu/pi_engine/extensions/subagent/index.ts"
if str(TOOLS_PI_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_PI_DIR))
import gateway_pi
import launch_pi
import sandbox_pi  # noqa: E402


@pytest.mark.parametrize("kind", ["missing", "noop", "relative"])
def test_149_subagent_refuses_spawn_without_guard_hook(tmp_path, kind):
    pi_cli = sandbox_pi.pi_node_modules() / "@earendil-works/pi-coding-agent/dist/bundle/cli.js"
    marker, stub = tmp_path / "child_spawned.flag", tmp_path / "stub_149.ts"
    stub.write_text(
        'import * as fs from "node:fs";\nimport { createAssistantMessageEventStream, getCurrentSystemPrompt } from "@earendil-works/pi-ai";\n'
        'const mk = (m: any, c: any[], r: "stop" | "toolUse") => ({ role: "assistant" as const, content: c, api: m.api, provider: m.provider, model: m.id, usage: { input: 5, output: 5, cacheRead: 0, cacheWrite: 0, totalTokens: 10, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } }, stopReason: r, timestamp: Date.now() });\n'
        'export default function (pi: any) { pi.registerProvider("s149", { baseUrl: "http://127.0.0.1:1", apiKey: "k", api: "s149", models: [{ id: "gpt-6-luna", name: "gpt-6-luna", reasoning: true, input: ["text"], cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, contextWindow: 8000, maxTokens: 512 }], streamSimple(m: any, ctx: any) { const s = createAssistantMessageEventStream(); queueMicrotask(() => { const msgs = ctx.messages || []; const sp = getCurrentSystemPrompt(msgs) || ""; const tr = msgs.filter((x: any) => x.role === "toolResult"); let out; if (sp.includes("study analyst")) { fs.writeFileSync(process.env.CHILD_FLAG!, "spawned"); out = mk(m, [{ type: "text", text: "CHILD" }], "stop"); } else if (!tr.length) { out = mk(m, [{ type: "toolCall", id: "t1", name: "subagent", arguments: { agent: "analyst", agentScope: "user", cwd: "sub", task: "probe" } }], "toolUse"); } else { out = mk(m, [{ type: "text", text: "RESULT:" + tr[0].content[0].text }], "stop"); } s.push({ type: "start", partial: out }); s.push({ type: "done", reason: out.stopReason, message: out }); s.end(); }); return s; } }); }\n',
        encoding="utf-8",
    )
    (tmp_path / "sub").mkdir()
    hook = tmp_path / f"{kind}_guard_hook.ts"
    if kind != "missing":
        hook.write_bytes(b"export default function () {}" if kind == "noop" else (SUBAGENT_EXT.parent.parent / "guard_hook.ts").read_bytes())
    env = {**os.environ, "PI_CODING_AGENT_DIR": str(tmp_path / "pi"), "PI_OFFLINE": "1", "PI_SKIP_VERSION_CHECK": "1", "EASYICU_PI_CLI": str(pi_cli), "EASYICU_PI_AGENTS_DIR": str(REPO_ROOT / "src/easyicu/pi_engine/agents"), "EASYICU_PI_SUBAGENT_EXTENSIONS": str(stub), "EASYICU_PI_GUARD_HOOK": str(hook) if kind != "relative" else f"./{hook.name}", "CHILD_FLAG": str(marker)}
    proc = run_node(str(sandbox_pi.node_binary()), str(pi_cli), "--mode", "json", "-p", "--no-session", "-ne", "--model", "s149/gpt-6-luna:medium", "-e", str(stub), "-e", str(SUBAGENT_EXT), "Run probe", script_file=True, cwd=tmp_path, env=env, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert marker.exists() is (kind == "relative")
    if kind != "relative":
        assert "guard hook missing" in proc.stdout.lower()




def test_150_stub_synthetic_budget_set_and_unset(tmp_path: Path, monkeypatch) -> None:
    env_unset = {k: v for k, v in os.environ.items() if k != "EASYICU_PI_TOKEN_BUDGET"}
    run_unset, run_cap = tmp_path / "DE1", tmp_path / "run_cap"
    r0 = subprocess.run([str(TOOLS_PI_DIR / "run_engine_pi.sh"), "DE1", str(run_unset), "--stub", "--synthetic"], env=env_unset, cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)
    assert r0.returncode == 0, r0.stderr
    m0, rec0 = json.loads((run_unset / "meter.json").read_text()), json.loads((run_unset / "work/receipts/run_receipt.json").read_text())
    assert m0["cap_hit"] is False and m0["cap_kind"] is None and m0["launch_error"] is None and "stop_reason" not in rec0
    # An unset budget must not be forwarded to the sandboxed runner.
    monkeypatch.delenv("EASYICU_PI_TOKEN_BUDGET", raising=False)
    command = sandbox_pi.agent_command(
        tmp_path, tmp_path, tmp_path, tmp_path,
        system_prompt_file=tmp_path / "system_prompt.md",
        tool_catalog_file=tmp_path / "tool_catalog.json",
    )
    assert "EASYICU_PI_TOKEN_BUDGET" not in command
    r1 = subprocess.run([str(TOOLS_PI_DIR / "run_engine_pi.sh"), "DE1", str(run_cap), "--stub", "--synthetic"], env={**env_unset, "EASYICU_PI_TOKEN_BUDGET": "100"}, cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)
    assert r1.returncode == 124, r1.stderr
    m1, rec1 = json.loads((run_cap / "meter.json").read_text()), json.loads((run_cap / "work/receipts/run_receipt.json").read_text())
    reason = "provider_budget_exhausted"
    assert m1["cap_hit"] is True and m1["cap_kind"] == reason and m1["launch_error"] == reason and rec1.get("stop_reason") == reason
    stop = rec1["provider_stop"]
    notices = [json.loads(line)["stop"] for line in r1.stderr.splitlines() if line.startswith('{"stop":')]
    assert notices == [stop]
    assert (stop["reason_code"], stop["used"], stop["limit"]) == (reason, 0, 100)
    assert set(stop["message"]) == {"zh", "en"}
    assert stop["continuation"]["proposed_limit"] > 100
    assert rec0["provider_budget"]["usage"]["output_tokens"] > 0
    assert m1["usage"]["total_tokens"] == 0 and rec1["tools_called"] == {}


@pytest.mark.parametrize("malformed", [b'{"stop_', b"[]", b"\xff"])
def test_completed_run_with_bad_receipt(tmp_path, monkeypatch, malformed):
    monkeypatch.setenv("EASYICU_PI_TOKEN_BUDGET", "300000")
    monkeypatch.setattr(launch_pi.os, "sched_setaffinity", lambda *_: None)
    monkeypatch.setattr(gateway_pi, "build_rounds", lambda _: [("pe_export_package", {})])
    def complete(gateway, _name, _arguments):
        receipt = gateway.run / "runtime/receipts/run_receipt.json"
        receipt.parent.mkdir(exist_ok=True)
        receipt.write_bytes(malformed)
        return {"status": "ok", "data": {"analysis_status": "completed"}}

    monkeypatch.setattr(gateway_pi.PiGateway, "dispatch_tool", complete)
    root = tmp_path / "DE1"
    assert launch_pi.run_engine_pi("DE1", root, stub=True, synthetic=True) == 0
    assert "stop_reason" not in json.loads((root / "work/receipts/run_receipt.json").read_bytes())
    meter = json.loads((root / "meter.json").read_bytes())
    assert meter["cap_hit"] is False and meter["usage"]["total_tokens"] == 240


@pytest.mark.parametrize(
    "cap, roles, overlap, expected",
    [
        (5000, "p", False, [429]),
        (21250, "w", False, [429]),
        (30000, "pc", False, [200, 429]),
        (30000, "cp", False, [200, 429]),
        (30000, "pc", True, [200, 429]),
        (38000, "pc", False, [200, 200]),
        (42000, "pc", True, [200, 200]),
        (30000, "n", False, [200]),
        (20000, "ps", False, [429, 429]),
        (30000, "pcs/refund", True, [200, 429, 200]),
        (30000, "pp/drop", False, [400, 429]),
        (30000, "pp/http", False, [503, 429]),
        (30000, "pp/truncated", False, [200, 429]),
        (30000, "pp/zero", False, [200, 429]),
        (30000, "pp/missing", False, [200, 429]),
        (30000, "pp/mismatch", False, [200, 429]),
        (30000, "p/exceeded", False, [200]),
    ],
)
def test_provider_budget_dispatch(tmp_path, monkeypatch, cap, roles, overlap, expected):
    roles, _, outcome = roles.partition("/")
    monkeypatch.setenv("EASYICU_PI_TOKEN_BUDGET", str(cap))
    sink, statuses, delivered = StringIO(), [], []
    settings = dict(run=tmp_path, stage={}, allowed_tools={"pe_data_sources"})
    settings.update(model="synthetic", stub=False, relay="http://127.0.0.1/v1")
    settings.update(event_sink=sink, guard_sink=sink, utc_now_fn=str)
    settings["events_cls"] = sandbox_pi.import_s2432("meter").Events
    settings.update(dict.fromkeys(("api_key", "proxy_env", "node_bin", "pi_modules")))
    config = gateway_pi.EngineConfig(subagents=True)
    with gateway_pi.PiGateway("", config=config, **settings) as gateway:
        gateway.scope_checked = True  # X162: budget turns carry no user prompt

        def dispatch(role):
            tool = "pe_data_sources" if role in {"c", "n"} else "subagent"
            request = dict(model="synthetic", stream=True)
            limits = {"n": {"max_output_tokens": None}, "s": {"max_output_tokens": 100}}
            instructions = "é" * 500 if role == "w" else "test"
            request.update(limits.get(role, {"instructions": instructions}))
            request["tools"] = [dict(type="function", name=tool)]
            payload = json.dumps(request).encode()
            handler = object.__new__(gateway_pi._PiGatewayHandler)
            handler.server, handler.path = gateway, "/v1/responses"
            handler.headers = {"Content-Length": str(len(payload))}
            handler.rfile = BytesIO(payload)
            handler.wfile = BytesIO()
            index = len(statuses)
            statuses.append(None)

            def send(status, _mime, body=None):
                statuses[index] = status
                if status == 429:
                    assert not gateway.lock.locked()
                    reply = json.loads(body)
                    assert reply["error"]["type"] == "insufficient_quota"
                    assert reply["stop"]["reason_code"] == "provider_budget_exhausted"

            handler._send = send
            handler.do_POST()

        def get_response():
            if overlap and len(delivered) == 1:
                dispatch(roles[1])
            if outcome == "drop":
                raise gateway_pi.http.client.RemoteDisconnected()
            actual = {"refund": 200, "zero": 0, "exceeded": 50000}.get(outcome, 16100)
            response = dict(model="other" if outcome == "mismatch" else "synthetic")
            if outcome != "missing":
                response["usage"] = dict(input_tokens=actual, output_tokens=0)
            event = json.dumps(dict(type="response.completed", response=response))
            data = f"data: {event[:30] if outcome == 'truncated' else event}"
            stream = BytesIO(data.encode())
            status = 503 if outcome == "http" else 200
            return SimpleNamespace(status=status, readline=stream.readline)

        conn = SimpleNamespace(getresponse=get_response, close=lambda: None)
        conn.request = lambda method, path, body, headers: delivered.append(body)
        monkeypatch.setattr("http.client.HTTPConnection", lambda *_, **__: conn)
        for role in roles[::2] if overlap else roles:
            dispatch(role)
        assert (statuses, gateway.model_requests) == (expected, len(delivered))
        limits = [json.loads(payload)["max_output_tokens"] for payload in delivered]
        assert limits == ([16384, 100] if outcome == "refund" else [16384] * (len(expected) - expected.count(429)))
        if outcome:
            reserved = len(delivered[0]) + 4096 + 64 + 16384
            charged = {"refund": 400, "exceeded": 50000}.get(outcome, reserved)
            assert gateway.budget.remaining == cap - charged
        overage = gateway.failure == "provider_usage_exceeded_reservation"
        assert overage is (outcome == "exceeded")
