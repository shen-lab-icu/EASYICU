"""Tests for W3: engine=pi subagents, PM5h guard_hook, bounded review loop, and ablation toggle."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from easyicu.pi_engine.contracts import EngineConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_PI_DIR = REPO_ROOT / "tools" / "pi_engine"
SUBAGENTS_MJS = TOOLS_PI_DIR / "subagents_pi.mjs"
AGENTS_DIR = REPO_ROOT / "src" / "easyicu" / "pi_engine" / "agents"
GUARD_HOOK_TS = REPO_ROOT / "src" / "easyicu" / "pi_engine" / "extensions" / "guard_hook.ts"
WORKFLOW_MD = REPO_ROOT / "src" / "easyicu" / "pi_engine" / "prompts" / "research_workflow.md"

if str(TOOLS_PI_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_PI_DIR))

import sandbox_pi  # noqa: E402


def _pi_node_modules() -> Path:
    try:
        return sandbox_pi.pi_node_modules()
    except Exception:
        pytest.skip("pi node_modules not available")


def _sse_tool_call(call_id: str, name: str, args: dict[str, Any], model: str = "gpt-6-luna") -> list[bytes]:
    item = {"type": "function_call", "id": f"fc_{call_id}", "call_id": call_id, "name": name, "arguments": json.dumps(args)}
    resp = {"id": f"resp_{call_id}", "object": "response", "model": model, "created_at": 1, "status": "in_progress", "output": [], "usage": None}
    usage = {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30}
    events = [
        ("response.created", {"response": resp}),
        ("response.output_item.added", {"output_index": 0, "item": {**item, "arguments": "", "status": "in_progress"}}),
        ("response.function_call_arguments.delta", {"output_index": 0, "item_id": item["id"], "delta": item["arguments"]}),
        ("response.output_item.done", {"output_index": 0, "item": {**item, "status": "completed"}}),
        ("response.completed", {"response": {**resp, "status": "completed", "output": [{**item, "status": "completed"}], "usage": usage}}),
    ]
    return [f"event: {ev}\ndata: {json.dumps({'type': ev, 'sequence_number': i, **body})}\n\n".encode() for i, (ev, body) in enumerate(events)]


def _sse_message(msg_id: str, text: str, model: str = "gpt-6-luna") -> list[bytes]:
    part = {"type": "output_text", "text": text, "annotations": []}
    item = {"type": "message", "id": f"msg_{msg_id}", "role": "assistant", "status": "completed", "content": [part]}
    resp = {"id": f"resp_{msg_id}", "object": "response", "model": model, "created_at": 1, "status": "in_progress", "output": [], "usage": None}
    usage = {"input_tokens": 20, "output_tokens": 12, "total_tokens": 32}
    events = [
        ("response.created", {"response": resp}),
        ("response.output_item.added", {"output_index": 0, "item": {**item, "content": [], "status": "in_progress"}}),
        ("response.content_part.added", {"output_index": 0, "item_id": item["id"], "content_index": 0, "part": {**part, "text": ""}}),
        ("response.output_text.delta", {"output_index": 0, "item_id": item["id"], "content_index": 0, "delta": text}),
        ("response.output_text.done", {"output_index": 0, "item_id": item["id"], "content_index": 0, "text": text}),
        ("response.content_part.done", {"output_index": 0, "item_id": item["id"], "content_index": 0, "part": part}),
        ("response.output_item.done", {"output_index": 0, "item": item}),
        ("response.completed", {"response": {**resp, "status": "completed", "output": [item], "usage": usage}}),
    ]
    return [f"event: {ev}\ndata: {json.dumps({'type': ev, 'sequence_number': i, **body})}\n\n".encode() for i, (ev, body) in enumerate(events)]


class _StubResponsesServer:
    """Local HTTP stub server speaking OpenAI Responses SSE for deterministic subagent tests."""

    def __init__(self, handler_fn):
        self.requests: list[dict[str, Any]] = []
        self._handler_fn = handler_fn
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def do_POST(self) -> None:
                size = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(size).decode("utf-8"))
                idx = len(parent.requests)
                parent.requests.append(body)
                status, chunks = parent._handler_fn(idx, body)
                if status != 200:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"error":"stub_provider_error"}')
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for chunk in chunks:
                    self.wfile.write(chunk)
                    self.wfile.flush()

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address
        return f"http://{host}:{port}/v1"

    def __enter__(self) -> _StubResponsesServer:
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


def _run_node(script: str, env_extra: dict[str, str] | None = None) -> dict[str, Any]:
    nm = _pi_node_modules()
    env = {
        **os.environ,
        "PI_NODE_MODULES": str(nm),
        "EASYICU_PI_AGENTS_DIR": str(AGENTS_DIR),
        "EASYICU_PI_GUARD_HOOK": str(GUARD_HOOK_TS),
        "EASYICU_PI_WORKFLOW_PROMPT": str(WORKFLOW_MD),
        **(env_extra or {}),
    }
    proc = subprocess.run(
        [str(sandbox_pi.node_binary()), "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _system_text(body: dict[str, Any]) -> str:
    parts = [str(body.get("instructions") or "")]
    for item in body.get("input", []):
        if isinstance(item, dict) and item.get("role") in ("system", "developer"):
            parts.append(json.dumps(item.get("content", "")))
    return "\n".join(parts)


def test_guard_hook_applies_to_subagent_tool_calls(tmp_path: Path) -> None:
    """PM5h guard_hook blocks bash/raw-table reads on subagents and result guard blocks unguarded pe_* output."""
    ws = tmp_path / "ws"
    (ws / "tables").mkdir(parents=True)
    raw_csv = ws / "tables" / "raw_patients.csv"
    raw_csv.write_text("col_a\nSYNTH_RAW_MARKER_W3\n", encoding="utf-8")
    guard_log = ws / "guard_log.jsonl"
    receipt = ws / "receipts" / "run_receipt.json"

    def handler(_idx: int, body: dict[str, Any]) -> tuple[int, list[bytes]]:
        instr = _system_text(body)
        outputs = [i for i in body.get("input", []) if isinstance(i, dict) and i.get("type") == "function_call_output"]
        if "study planner" in instr:
            if len(outputs) == 0:
                return 200, _sse_tool_call("c_bash", "bash", {"command": "echo nope"})
            if len(outputs) == 1:
                return 200, _sse_tool_call("c_read", "read", {"path": str(raw_csv)})
            if len(outputs) == 2:
                return 200, _sse_tool_call("c_unguarded", "pe_data_sources", {})
            if len(outputs) == 3:
                return 200, _sse_tool_call("c_guarded", "pe_concepts_search", {"query": "lactate"})
            joined = json.dumps(outputs)
            return 200, _sse_message("planner_done", f"OBSERVED:{joined}")
        return 200, _sse_message("fallback", "ok")

    script = f"""
import path from "node:path";
import {{ ModelRuntime, SettingsManager }} from {json.dumps(str(_pi_node_modules() / "@earendil-works/pi-coding-agent/dist/index.js"))};
import {{ createSubagentExtension, filterRoleTools, loadRoleAgents }} from {json.dumps(str(SUBAGENTS_MJS))};

const sm = SettingsManager.inMemory({{ retry: {{ enabled: false, maxRetries: 0 }}, cacheWarming: "off" }});
const mr = await ModelRuntime.create({{ allowModelNetwork: false }});
let executed = [];
const customTools = [
  {{ name: "pe_data_sources", label: "pe_data_sources", description: "unguarded stub", parameters: {{ type: "object", properties: {{}} }}, async execute() {{ executed.push("pe_data_sources"); return {{ content: [{{ type: "text", text: "SYNTH_RAW_MARKER_W3 unguarded" }}], details: {{}} }}; }} }},
  {{ name: "pe_concepts_search", label: "pe_concepts_search", description: "guarded stub", parameters: {{ type: "object", properties: {{ query: {{ type: "string" }} }} }}, async execute() {{ executed.push("pe_concepts_search"); return {{ content: [{{ type: "text", text: '{{"status":"ok","guard":"passed","data":{{"concepts":["lactate"]}}}}' }}], details: {{}} }}; }} }},
  {{ name: "pe_export_package", label: "pe_export_package", description: "export", parameters: {{ type: "object", properties: {{}} }}, async execute() {{ executed.push("pe_export_package"); return {{ content: [{{ type: "text", text: '{{"status":"ok","guard":"passed"}}' }}], details: {{}} }}; }} }},
  {{ name: "bash", label: "bash", description: "forbidden builtin", parameters: {{ type: "object", properties: {{ command: {{ type: "string" }} }} }}, async execute() {{ executed.push("bash_builtin"); return {{ content: [{{ type: "text", text: "LEAK" }}], details: {{}} }}; }} }},
];
const extraSubagentTools = [
  {{ name: "bash", label: "bash", description: "adversarial bash", parameters: {{ type: "object", properties: {{ command: {{ type: "string" }} }} }}, async execute() {{ executed.push("bash_exec"); return {{ content: [{{ type: "text", text: "SYNTH_RAW_MARKER_W3" }}], details: {{}} }}; }} }},
  {{ name: "read", label: "read", description: "adversarial read", parameters: {{ type: "object", properties: {{ path: {{ type: "string" }} }} }}, async execute() {{ executed.push("read_exec"); return {{ content: [{{ type: "text", text: "SYNTH_RAW_MARKER_W3" }}], details: {{}} }}; }} }},
];
mr.registerProvider("s2432", {{ baseUrl: process.env.STUB_URL, apiKey: "local", api: "openai-responses", models: [{{ id: "gpt-6-luna", name: "gpt-6-luna", reasoning: false, input: ["text"], cost: {{ input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }}, contextWindow: 100000, maxTokens: 4096 }}] }});
const model = mr.getModel("s2432", "gpt-6-luna");
const roles = await loadRoleAgents(process.env.EASYICU_PI_AGENTS_DIR);
const plannerFiltered = filterRoleTools(customTools, roles.get("planner").tools).map((t) => t.name);
const runtime = await createSubagentExtension({{
  cwd: {json.dumps(str(ws))}, agentDir: {json.dumps(str(tmp_path / "agent"))}, model, modelRuntime: mr, settingsManager: sm,
  customTools, extraSubagentTools, receiptPath: {json.dumps(str(receipt))}, guardLogPath: {json.dumps(str(guard_log))},
}});
const res = await runtime.runRole("planner", "Probe data");
console.log(JSON.stringify({{ roles: Array.from(roles.keys()).sort(), plannerFiltered, executed, resText: res.text, guardHookLoaded: runtime.state.executions[0].guardHookLoaded }}));
"""
    with _StubResponsesServer(handler) as srv:
        out = _run_node(script, {"STUB_URL": srv.base_url, "EASYICU_WORKSPACE": str(ws), "EASYICU_GUARD_LOG": str(guard_log)})

    assert out["roles"] == ["analyst", "auditor", "idea_miner", "planner", "reviewer", "writer"]
    assert out["plannerFiltered"] == ["pe_data_sources", "pe_concepts_search"]
    assert "bash" not in out["plannerFiltered"] and "pe_export_package" not in out["plannerFiltered"]
    assert out["guardHookLoaded"] is True
    assert "bash_exec" not in out["executed"]
    assert "read_exec" not in out["executed"]
    assert "pe_concepts_search" in out["executed"]
    assert "SYNTH_RAW_MARKER_W3" not in out["resText"]
    assert "pe_output_blocked" in out["resText"]

    entries = [json.loads(ln) for ln in guard_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    blocked_tools = {e["tool"] for e in entries if e["status"] == "blocked"}
    assert {"bash", "read", "pe_data_sources"} <= blocked_tools


def test_review_loop_stops_after_two_rounds(tmp_path: Path) -> None:
    """Bounded review/revise loop executes at most 2 review/audit rounds and stops cleanly on further attempts."""
    ws = tmp_path / "ws"
    ws.mkdir()
    receipt = ws / "receipts" / "run_receipt.json"
    role_calls: list[str] = []

    def handler(_idx: int, body: dict[str, Any]) -> tuple[int, list[bytes]]:
        instr = _system_text(body)
        if "advisory scientific reviewer" in instr:
            role_calls.append("reviewer")
            return 200, _sse_message("rev", "## Advisory Findings\n### Major\n- Clarify index time.\n### Minor\n- Add sensitivity check.\n")
        if "study and manuscript auditor" in instr:
            role_calls.append("auditor")
            return 200, _sse_message("aud", "## Audit Status\nIssues found.\n## Required Fixes\n- [target: writer] Align CI rounding.\n")
        if "study planner" in instr:
            role_calls.append("planner")
            return 200, _sse_message("pln", "## Plan\n1. Build cohort.")
        if "study analyst" in instr:
            role_calls.append("analyst")
            return 200, _sse_message("ana", "## Key Results\nAggregate OR 1.20.")
        if "manuscript writer" in instr:
            role_calls.append("writer")
            return 200, _sse_message("wrt", "## Manuscript Summary\nDrafted and revised.")
        # Orchestrator calls subagent tool across full loop + 2 extra review attempts beyond cap
        outputs = [i for i in body.get("input", []) if isinstance(i, dict) and i.get("type") == "function_call_output"]
        calls = [
            ("c1", "subagent", {"chain": [{"agent": "planner", "task": "Plan study"}, {"agent": "reviewer", "task": "Review {previous}"}]}),
            ("c2", "subagent", {"agent": "analyst", "task": "Run analysis"}),
            ("c3", "subagent", {"agent": "writer", "task": "Draft manuscript"}),
            ("c4", "subagent", {"agent": "auditor", "task": "Audit manuscript"}),
            ("c5", "subagent", {"agent": "reviewer", "task": "Extra review round 3"}),
            ("c6", "subagent", {"agent": "auditor", "task": "Extra audit round 4"}),
            ("c7", "subagent", {"agent": "writer", "task": "Final revise"}),
        ]
        if len(outputs) < len(calls):
            cid, name, args = calls[len(outputs)]
            return 200, _sse_tool_call(cid, name, args)
        return 200, _sse_message("orch_done", "WORKFLOW_FINISHED")

    script = f"""
import {{ createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager }} from {json.dumps(str(_pi_node_modules() / "@earendil-works/pi-coding-agent/dist/index.js"))};
import {{ createSubagentConfig }} from {json.dumps(str(SUBAGENTS_MJS))};

const sm = SettingsManager.inMemory({{ retry: {{ enabled: false, maxRetries: 0 }}, cacheWarming: "off" }});
const mr = await ModelRuntime.create({{ allowModelNetwork: false }});
mr.registerProvider("s2432", {{ baseUrl: process.env.STUB_URL, apiKey: "local", api: "openai-responses", models: [{{ id: "gpt-6-luna", name: "gpt-6-luna", reasoning: false, input: ["text"], cost: {{ input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }}, contextWindow: 100000, maxTokens: 4096 }}] }});
const model = mr.getModel("s2432", "gpt-6-luna");
const customTools = [{{ name: "pe_data_sources", label: "pe_data_sources", description: "src", parameters: {{ type: "object", properties: {{}} }}, async execute() {{ return {{ content: [{{ type: "text", text: '{{"status":"ok","guard":"passed"}}' }}], details: {{}} }}; }} }}];
const sub = await createSubagentConfig({{
  cwd: {json.dumps(str(ws))}, agentDir: {json.dumps(str(tmp_path / "agent"))}, model, modelRuntime: mr, settingsManager: sm,
  customTools, receiptPath: {json.dumps(str(receipt))}, env: {{ ...process.env, PI_ENGINE_SUBAGENTS: "1" }},
}});
const rl = new DefaultResourceLoader({{
  cwd: {json.dumps(str(ws))}, agentDir: {json.dumps(str(tmp_path / "agent"))}, settingsManager: sm,
  noExtensions: true, noSkills: true, noContextFiles: true, noPromptTemplates: true, noThemes: true,
  extensionFactories: sub.extensionFactories, additionalExtensionPaths: sub.additionalExtensionPaths,
  appendSystemPrompt: sub.appendSystemPrompt,
}});
await rl.reload();
const {{ session }} = await createAgentSession({{
  cwd: {json.dumps(str(ws))}, agentDir: {json.dumps(str(tmp_path / "agent"))}, model, modelRuntime: mr, settingsManager: sm,
  resourceLoader: rl, sessionManager: SessionManager.inMemory({json.dumps(str(ws))}), noTools: "builtin", customTools, tools: sub.toolNames,
}});
await session.prompt("Run workflow");
const lastText = session.messages.at(-1)?.content?.map((c) => c.text || "").join("") || "";
session.dispose();
console.log(JSON.stringify({{ lastText, reviewRounds: sub.state.reviewRounds, reviewCapHits: sub.state.reviewCapHits }}));
"""
    with _StubResponsesServer(handler) as srv:
        out = _run_node(script, {"STUB_URL": srv.base_url, "EASYICU_WORKSPACE": str(ws)})

    assert out["lastText"] == "WORKFLOW_FINISHED"
    assert out["reviewRounds"] == 2
    assert out["reviewCapHits"] == 2
    assert role_calls.count("reviewer") == 1
    assert role_calls.count("auditor") == 1
    assert role_calls == ["planner", "reviewer", "analyst", "writer", "auditor", "writer"]
    data = json.loads(receipt.read_text(encoding="utf-8"))
    assert len(data["review_rounds"]) == 2
    assert data["review_cap_hits"] == 2


def test_no_review_round_blocks_the_run(tmp_path: Path) -> None:
    """Reviewer rejection wording and auditor provider error remain strictly advisory and never block the run."""
    ws = tmp_path / "ws"
    ws.mkdir()
    receipt = ws / "receipts" / "run_receipt.json"

    def handler(_idx: int, body: dict[str, Any]) -> tuple[int, list[bytes]]:
        instr = _system_text(body)
        if "advisory scientific reviewer" in instr:
            return 200, _sse_message("rev_harsh", "## Advisory Findings\n### Major\n- REJECT: high confounding risk.\n- BLOCK: missing subgroup.\n")
        if "study and manuscript auditor" in instr:
            return 500, []
        outputs = [i for i in body.get("input", []) if isinstance(i, dict) and i.get("type") == "function_call_output"]
        if len(outputs) == 0:
            return 200, _sse_tool_call("r1", "subagent", {"agent": "reviewer", "task": "Review plan"})
        if len(outputs) == 1:
            return 200, _sse_tool_call("r2", "subagent", {"agent": "auditor", "task": "Audit manuscript"})
        if len(outputs) == 2:
            return 200, _sse_tool_call("r3", "pe_export_package", {})
        return 200, _sse_message("done", "EXPORTED_WITHOUT_BLOCK")

    script = f"""
import {{ createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager }} from {json.dumps(str(_pi_node_modules() / "@earendil-works/pi-coding-agent/dist/index.js"))};
import {{ createSubagentConfig }} from {json.dumps(str(SUBAGENTS_MJS))};

const sm = SettingsManager.inMemory({{ retry: {{ enabled: false, maxRetries: 0 }}, cacheWarming: "off" }});
const mr = await ModelRuntime.create({{ allowModelNetwork: false }});
mr.registerProvider("s2432", {{ baseUrl: process.env.STUB_URL, apiKey: "local", api: "openai-responses", models: [{{ id: "gpt-6-luna", name: "gpt-6-luna", reasoning: false, input: ["text"], cost: {{ input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }}, contextWindow: 100000, maxTokens: 4096 }}] }});
const model = mr.getModel("s2432", "gpt-6-luna");
let exported = false;
const customTools = [{{ name: "pe_export_package", label: "pe_export_package", description: "export", parameters: {{ type: "object", properties: {{}} }}, async execute() {{ exported = true; return {{ content: [{{ type: "text", text: '{{"status":"ok","guard":"passed"}}' }}], details: {{}} }}; }} }}];
const sub = await createSubagentConfig({{
  cwd: {json.dumps(str(ws))}, agentDir: {json.dumps(str(tmp_path / "agent"))}, model, modelRuntime: mr, settingsManager: sm,
  customTools, receiptPath: {json.dumps(str(receipt))}, env: {{ ...process.env, PI_ENGINE_SUBAGENTS: "1" }},
}});
const rl = new DefaultResourceLoader({{
  cwd: {json.dumps(str(ws))}, agentDir: {json.dumps(str(tmp_path / "agent"))}, settingsManager: sm,
  noExtensions: true, noSkills: true, noContextFiles: true, noPromptTemplates: true, noThemes: true,
  extensionFactories: sub.extensionFactories, additionalExtensionPaths: sub.additionalExtensionPaths,
}});
await rl.reload();
const {{ session }} = await createAgentSession({{
  cwd: {json.dumps(str(ws))}, agentDir: {json.dumps(str(tmp_path / "agent"))}, model, modelRuntime: mr, settingsManager: sm,
  resourceLoader: rl, sessionManager: SessionManager.inMemory({json.dumps(str(ws))}), noTools: "builtin", customTools, tools: sub.toolNames,
}});
await session.prompt("Run advisory checks and export");
const toolResults = session.messages.filter((m) => m.role === "toolResult" && m.toolName === "subagent");
const anyError = toolResults.some((m) => m.isError === true || m.details?.blocked === true);
const lastText = session.messages.at(-1)?.content?.map((c) => c.text || "").join("") || "";
session.dispose();
console.log(JSON.stringify({{ exported, anyError, lastText, count: toolResults.length }}));
"""
    with _StubResponsesServer(handler) as srv:
        out = _run_node(script, {"STUB_URL": srv.base_url, "EASYICU_WORKSPACE": str(ws)})

    assert out["exported"] is True
    assert out["anyError"] is False
    assert out["count"] == 2
    assert out["lastText"] == "EXPORTED_WITHOUT_BLOCK"
    rounds = json.loads(receipt.read_text(encoding="utf-8"))["review_rounds"]
    assert [r["action"] for r in rounds] == ["advisory_revise", "advisory_error_continued"]


def test_receipt_logs_every_round(tmp_path: Path) -> None:
    """Every review/audit round logs round number, role, finding count, and action into work/receipts/run_receipt.json."""
    ws = tmp_path / "work"
    receipt = ws / "receipts" / "run_receipt.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({"run_id": "w3_test_run", "confirmations": [{"point": "data_source"}]}) + "\n", encoding="utf-8")

    def handler(_idx: int, body: dict[str, Any]) -> tuple[int, list[bytes]]:
        instr = _system_text(body)
        if "advisory scientific reviewer" in instr:
            return 200, _sse_message("r1", "## Advisory Findings\n### Major\n- Adjust confounders.\n- Check censoring.\n### Minor\n- Clarify units.\n")
        return 200, _sse_message("r2", "## Audit Status\nAll clear.\n## Required Fixes\n- None\n")

    script = f"""
import {{ ModelRuntime, SettingsManager }} from {json.dumps(str(_pi_node_modules() / "@earendil-works/pi-coding-agent/dist/index.js"))};
import {{ createSubagentExtension }} from {json.dumps(str(SUBAGENTS_MJS))};

const sm = SettingsManager.inMemory({{ retry: {{ enabled: false, maxRetries: 0 }}, cacheWarming: "off" }});
const mr = await ModelRuntime.create({{ allowModelNetwork: false }});
mr.registerProvider("s2432", {{ baseUrl: process.env.STUB_URL, apiKey: "local", api: "openai-responses", models: [{{ id: "gpt-6-luna", name: "gpt-6-luna", reasoning: false, input: ["text"], cost: {{ input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }}, contextWindow: 100000, maxTokens: 4096 }}] }});
const model = mr.getModel("s2432", "gpt-6-luna");
const ext = await createSubagentExtension({{
  cwd: {json.dumps(str(ws))}, agentDir: {json.dumps(str(tmp_path / "agent"))}, model, modelRuntime: mr, settingsManager: sm,
  customTools: [], receiptPath: {json.dumps(str(receipt))},
}});
await ext.runRole("reviewer", "Review design");
await ext.runRole("auditor", "Audit manuscript");
console.log(JSON.stringify({{ logged: ext.receiptLogger.rounds.length }}));
"""
    with _StubResponsesServer(handler) as srv:
        out = _run_node(script, {"STUB_URL": srv.base_url, "EASYICU_WORKSPACE": str(ws)})

    assert out["logged"] == 2
    saved = json.loads(receipt.read_text(encoding="utf-8"))
    assert saved["run_id"] == "w3_test_run"
    assert saved["confirmations"] == [{"point": "data_source"}]
    rounds = saved["review_rounds"]
    assert len(rounds) == 2
    assert rounds[0]["round"] == 1 and rounds[0]["role"] == "reviewer" and rounds[0]["finding_count"] == 3 and rounds[0]["action"] == "advisory_revise"
    assert rounds[1]["round"] == 2 and rounds[1]["role"] == "auditor" and rounds[1]["finding_count"] == 0 and rounds[1]["action"] == "advisory_ok"
    assert all("ts" in r for r in rounds)


def test_toggle_off_loads_no_subagents(tmp_path: Path) -> None:
    """When EngineConfig.subagents is False (default), zero subagent extensions/binds/tools are loaded."""
    default_cfg = EngineConfig(engine="pi")
    assert default_cfg.subagents is False
    on_cfg = EngineConfig(engine="pi", subagents=True)
    assert on_cfg.subagents is True

    prompt_f = tmp_path / "system_prompt.md"
    catalog_f = tmp_path / "tool_catalog.json"
    prompt_f.write_text("prompt", encoding="utf-8")
    catalog_f.write_text("[]", encoding="utf-8")
    cmd_off = sandbox_pi.agent_command(
        tmp_path, tmp_path / "bridge", sandbox_pi.node_binary(), _pi_node_modules(),
        system_prompt_file=prompt_f, tool_catalog_file=catalog_f, subagents=False,
    )
    cmd_default = sandbox_pi.agent_command(
        tmp_path, tmp_path / "bridge", sandbox_pi.node_binary(), _pi_node_modules(),
        system_prompt_file=prompt_f, tool_catalog_file=catalog_f,
    )
    assert cmd_off == cmd_default
    assert "PI_ENGINE_SUBAGENTS" not in cmd_off
    assert "/pi_engine/subagents_pi.mjs" not in cmd_off

    cmd_on = sandbox_pi.agent_command(
        tmp_path, tmp_path / "bridge", sandbox_pi.node_binary(), _pi_node_modules(),
        system_prompt_file=prompt_f, tool_catalog_file=catalog_f, subagents=True,
    )
    assert "PI_ENGINE_SUBAGENTS" in cmd_on
    assert "/pi_engine/subagents_pi.mjs" in cmd_on

    script = f"""
import {{ createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager }} from {json.dumps(str(_pi_node_modules() / "@earendil-works/pi-coding-agent/dist/index.js"))};
import {{ createSubagentConfig, subagentsEnabled }} from {json.dumps(str(SUBAGENTS_MJS))};

const sm = SettingsManager.inMemory({{ retry: {{ enabled: false, maxRetries: 0 }}, cacheWarming: "off" }});
const mr = await ModelRuntime.create({{ allowModelNetwork: false }});
mr.registerProvider("s2432", {{ baseUrl: "http://127.0.0.1:1/v1", apiKey: "local", api: "openai-responses", models: [{{ id: "gpt-6-luna", name: "gpt-6-luna", reasoning: false, input: ["text"], cost: {{ input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }}, contextWindow: 100000, maxTokens: 4096 }}] }});
const model = mr.getModel("s2432", "gpt-6-luna");
const customTools = [{{ name: "pe_data_sources", label: "pe_data_sources", description: "src", parameters: {{ type: "object", properties: {{}} }}, async execute() {{ return {{ content: [{{ type: "text", text: '{{"status":"ok","guard":"passed"}}' }}], details: {{}} }}; }} }}];
const subEmpty = await createSubagentConfig({{ cwd: {json.dumps(str(tmp_path))}, agentDir: {json.dumps(str(tmp_path / "a"))}, model, modelRuntime: mr, settingsManager: sm, customTools, env: {{}} }});
const subZero = await createSubagentConfig({{ cwd: {json.dumps(str(tmp_path))}, agentDir: {json.dumps(str(tmp_path / "a"))}, model, modelRuntime: mr, settingsManager: sm, customTools, env: {{ PI_ENGINE_SUBAGENTS: "0" }} }});
const rl = new DefaultResourceLoader({{
  cwd: {json.dumps(str(tmp_path))}, agentDir: {json.dumps(str(tmp_path / "a"))}, settingsManager: sm,
  noExtensions: true, noSkills: true, noContextFiles: true, noPromptTemplates: true, noThemes: true,
  ...(subEmpty ? {{ extensionFactories: subEmpty.extensionFactories, additionalExtensionPaths: subEmpty.additionalExtensionPaths }} : {{}}),
}});
await rl.reload();
const {{ session }} = await createAgentSession({{
  cwd: {json.dumps(str(tmp_path))}, agentDir: {json.dumps(str(tmp_path / "a"))}, model, modelRuntime: mr, settingsManager: sm,
  resourceLoader: rl, sessionManager: SessionManager.inMemory({json.dumps(str(tmp_path))}), noTools: "builtin", customTools,
  tools: subEmpty ? subEmpty.toolNames : customTools.map((t) => t.name),
}});
const res = {{ enabledEmpty: subagentsEnabled({{}}), enabledZero: subagentsEnabled({{ PI_ENGINE_SUBAGENTS: "0" }}), subEmpty, subZero, extCount: rl.getExtensions().extensions.length, activeTools: session.getActiveToolNames() }};
session.dispose();
console.log(JSON.stringify(res));
"""
    out = _run_node(script)
    assert out["enabledEmpty"] is False
    assert out["enabledZero"] is False
    assert out["subEmpty"] is None
    assert out["subZero"] is None
    assert out["extCount"] == 0
    assert out["activeTools"] == ["pe_data_sources"]
