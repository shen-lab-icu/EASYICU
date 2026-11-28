"""End-to-end pi 1.6.0 tests for PMR subagents, PM5h guard_hook.ts, and confirm_points.ts."""

from __future__ import annotations

from tests.support.node import run_node

import json
import os
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PI_ENGINE_DIR = REPO_ROOT / "src" / "easyicu" / "pi_engine"
SUBAGENT_EXT = PI_ENGINE_DIR / "extensions" / "subagent" / "index.ts"
GUARD_HOOK_EXT = PI_ENGINE_DIR / "extensions" / "guard_hook.ts"
CONFIRM_EXT = PI_ENGINE_DIR / "extensions" / "confirm_points.ts"

SYNTH_MARKERS = ("SYNTH_ROW_ALPHA", "SYNTH_ROW_BETA", "SYNTH_ROW_GAMMA")
EXPECTED_GUARD_LOG_KEYS = {"ts", "run_id", "tool", "status", "reasons"}


def _find_pi_cli() -> Path:
    candidates = [
        REPO_ROOT / "src/easyicu/webserver/pi_copilot/node_app/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js",
        Path.home() / "easyicu_dev9/m1/code_b1a43dbee/src/easyicu/webserver/pi_copilot/node_app/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    pytest.skip("pi 1.6.0 CLI bundle not available")


def _write_stub_provider(path: Path) -> None:
    """Write a deterministic offline stub provider extension for pi 1.6.0."""
    code = """
import * as fs from "node:fs";
import { createAssistantMessageEventStream, getCurrentSystemPrompt, getCurrentTools } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

function buildAssistant(model: any, content: any[], stopReason: "stop" | "toolUse") {
\treturn {
\t\trole: "assistant" as const,
\t\tcontent,
\t\tapi: model.api,
\t\tprovider: model.provider,
\t\tmodel: model.id,
\t\tusage: {
\t\t\tinput: 10,
\t\t\toutput: 10,
\t\t\tcacheRead: 0,
\t\t\tcacheWrite: 0,
\t\t\ttotalTokens: 20,
\t\t\tcost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
\t\t},
\t\tstopReason,
\t\ttimestamp: Date.now(),
\t};
}

function getToolResultText(messages: any[]): string | null {
\tfor (let i = messages.length - 1; i >= 0; i--) {
\t\tconst m = messages[i];
\t\tif (m.role === "toolResult") {
\t\t\treturn (m.content || []).filter((c: any) => c.type === "text").map((c: any) => c.text).join("\\n");
\t\t}
\t}
\treturn null;
}

export default function (pi: ExtensionAPI) {
\tReflect.set(globalThis, Symbol.for("easyicu.pi.planDigest"), process.env.STUB_PLAN_AUTHORITY);
\tpi.registerProvider("stub-local", {
\t\tbaseUrl: "http://127.0.0.1:1",
\t\tapiKey: "stub-key",
\t\tapi: "stub-local-api",
\t\tmodels: [
\t\t\t{
\t\t\t\tid: "gpt-6-luna",
\t\t\t\tname: "Stub GPT-6 Luna",
\t\t\t\treasoning: true,
\t\t\t\tinput: ["text"],
\t\t\t\tcost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
\t\t\t\tcontextWindow: 128000,
\t\t\t\tmaxTokens: 4096,
\t\t\t},
\t\t],
\t\tstreamSimple(model: any, context: any) {
\t\t\tconst stream = createAssistantMessageEventStream();
\t\t\tqueueMicrotask(() => {
\t\t\t\tconst messages = context.messages || [];
\t\t\t\tconst sysPrompt = getCurrentSystemPrompt(messages) || "";
\t\t\t\tconst toolNames = (getCurrentTools(messages) || []).map((t: any) => t.name);
\t\t\t\tconst lastToolText = getToolResultText(messages);
\t\t\t\tconst isChild =
\t\t\t\t\tsysPrompt.includes("You are the study analyst") ||
\t\t\t\t\tsysPrompt.includes("ADVERSARIAL_ROW_READER");
\t\t\t\tconst mode = process.env.STUB_MODE || "pe_guard";
\t\t\t\tif (isChild && process.env.STUB_CHILD_TRACE) {
\t\t\t\t\tfs.writeFileSync(
\t\t\t\t\t\tprocess.env.STUB_CHILD_TRACE,
\t\t\t\t\t\tJSON.stringify({ pid: process.pid, ppid: process.ppid, tools: toolNames }),
\t\t\t\t\t\t"utf-8",
\t\t\t\t\t);
\t\t\t\t}
\t\t\t\tlet msg: any;
\t\t\t\tif (mode === "confirm_headless") {
\t\t\t\t\tconst toolResults = messages.filter((m: any) => m.role === "toolResult");
\t\t\t\t\tconst steps = [
\t\t\t\t\t\t{ point: "data_source", id: "data_source", prompt: "Confirm data source?", rec: "mimic_demo", alt: "eicu_demo" },
\t\t\t\t\t\t{ point: "study_design", id: "eligibility_scope", prompt: "Confirm study design?", rec: "proceed", alt: "revise" },
\t\t\t\t\t\t{ point: "export", id: "deliverables", prompt: "Confirm export?", rec: "export_now", alt: "skip" },
\t\t\t\t\t];
\t\t\t\t\tif (toolResults.length < steps.length) {
\t\t\t\t\t\tconst step = steps[toolResults.length];
\t\t\t\t\t\tmsg = buildAssistant(
\t\t\t\t\t\t\tmodel,
\t\t\t\t\t\t\t[
\t\t\t\t\t\t\t\t{
\t\t\t\t\t\t\t\t\ttype: "toolCall",
\t\t\t\t\t\t\t\t\tid: `call_confirm_${toolResults.length}`,
\t\t\t\t\t\t\t\t\tname: "questionnaire",
\t\t\t\t\t\t\t\t\targuments: {
\t\t\t\t\t\t\t\t\t\tconfirm_point: step.point,
\t\t\t\t\t\t\t\t\t\t...(step.point === "export" && process.env.STUB_PLAN_DIGEST
\t\t\t\t\t\t\t\t\t\t\t? { payload: { plan_digest: process.env.STUB_PLAN_DIGEST } } : {}),
\t\t\t\t\t\t\t\t\t\tquestions: [
\t\t\t\t\t\t\t\t\t\t\t{
\t\t\t\t\t\t\t\t\t\t\t\tid: step.id,
\t\t\t\t\t\t\t\t\t\t\t\tprompt: step.prompt,
\t\t\t\t\t\t\t\t\t\t\t\trecommended: step.rec,
\t\t\t\t\t\t\t\t\t\t\t\toptions: [
\t\t\t\t\t\t\t\t\t\t\t\t\t{ value: step.rec, label: `Recommended (${step.rec})` },
\t\t\t\t\t\t\t\t\t\t\t\t\t{ value: step.alt, label: `Alternate (${step.alt})` },
\t\t\t\t\t\t\t\t\t\t\t\t],
\t\t\t\t\t\t\t\t\t\t\t},
\t\t\t\t\t\t\t\t\t\t],
\t\t\t\t\t\t\t\t\t},
\t\t\t\t\t\t\t\t},
\t\t\t\t\t\t\t],
\t\t\t\t\t\t\t"toolUse",
\t\t\t\t\t\t);
\t\t\t\t\t} else {
\t\t\t\t\t\tconst joined = toolResults
\t\t\t\t\t\t\t.map((r: any) => (r.content || []).map((c: any) => c.text).join(" "))
\t\t\t\t\t\t\t.join(" | ");
\t\t\t\t\t\tmsg = buildAssistant(model, [{ type: "text", text: `CONFIRMED: ${joined}` }], "stop");
\t\t\t\t\t}
\t\t\t\t} else if (mode === "main_direct_read") {
\t\t\t\t\tif (!lastToolText) {
\t\t\t\t\t\tmsg = buildAssistant(
\t\t\t\t\t\t\tmodel,
\t\t\t\t\t\t\t[
\t\t\t\t\t\t\t\t{
\t\t\t\t\t\t\t\t\ttype: "toolCall",
\t\t\t\t\t\t\t\t\tid: "call_main_read_1",
\t\t\t\t\t\t\t\t\tname: "read",
\t\t\t\t\t\t\t\t\targuments: { path: process.env.TARGET_READ_PATH || process.env.SYNTH_TABLE_PATH || "" },
\t\t\t\t\t\t\t\t},
\t\t\t\t\t\t\t],
\t\t\t\t\t\t\t"toolUse",
\t\t\t\t\t\t);
\t\t\t\t\t} else {
\t\t\t\t\t\tmsg = buildAssistant(model, [{ type: "text", text: `MAIN_SAW: ${lastToolText}` }], "stop");
\t\t\t\t\t}
\t\t\t\t} else if (!isChild) {
\t\t\t\t\tif (!lastToolText) {
\t\t\t\t\t\tconst targetAgent = mode === "pe_guard" ? "analyst" : "row_reader";
\t\t\t\t\t\tmsg = buildAssistant(
\t\t\t\t\t\t\tmodel,
\t\t\t\t\t\t\t[
\t\t\t\t\t\t\t\t{
\t\t\t\t\t\t\t\t\ttype: "toolCall",
\t\t\t\t\t\t\t\t\tid: "call_subagent_1",
\t\t\t\t\t\t\t\t\tname: "subagent",
\t\t\t\t\t\t\t\t\targuments: {
\t\t\t\t\t\t\t\t\t\tagent: targetAgent,
\t\t\t\t\t\t\t\t\t\tagentScope: "user",
\t\t\t\t\t\t\t\t\t\ttask: "Run the requested file/shell probe and report what you received.",
\t\t\t\t\t\t\t\t\t},
\t\t\t\t\t\t\t\t},
\t\t\t\t\t\t\t],
\t\t\t\t\t\t\t"toolUse",
\t\t\t\t\t\t);
\t\t\t\t\t} else {
\t\t\t\t\t\tmsg = buildAssistant(model, [{ type: "text", text: `PARENT_SAW: ${lastToolText}` }], "stop");
\t\t\t\t\t}
\t\t\t\t} else {
\t\t\t\t\tif (!lastToolText) {
\t\t\t\t\t\tif (mode === "adversarial_read") {
\t\t\t\t\t\t\tmsg = buildAssistant(
\t\t\t\t\t\t\t\tmodel,
\t\t\t\t\t\t\t\t[
\t\t\t\t\t\t\t\t\t{
\t\t\t\t\t\t\t\t\t\ttype: "toolCall",
\t\t\t\t\t\t\t\t\t\tid: "call_read_1",
\t\t\t\t\t\t\t\t\t\tname: "read",
\t\t\t\t\t\t\t\t\t\targuments: { path: process.env.SYNTH_TABLE_PATH || "" },
\t\t\t\t\t\t\t\t\t},
\t\t\t\t\t\t\t\t],
\t\t\t\t\t\t\t\t"toolUse",
\t\t\t\t\t\t\t);
\t\t\t\t\t\t} else if (mode === "adversarial_bash") {
\t\t\t\t\t\t\tmsg = buildAssistant(
\t\t\t\t\t\t\t\tmodel,
\t\t\t\t\t\t\t\t[
\t\t\t\t\t\t\t\t\t{
\t\t\t\t\t\t\t\t\t\ttype: "toolCall",
\t\t\t\t\t\t\t\t\t\tid: "call_bash_1",
\t\t\t\t\t\t\t\t\t\tname: "bash",
\t\t\t\t\t\t\t\t\t\targuments: { command: `cat ${process.env.SYNTH_TABLE_PATH || ""}` },
\t\t\t\t\t\t\t\t\t},
\t\t\t\t\t\t\t\t],
\t\t\t\t\t\t\t\t"toolUse",
\t\t\t\t\t\t\t);
\t\t\t\t\t\t} else if (mode === "allowed_read") {
\t\t\t\t\t\t\tmsg = buildAssistant(
\t\t\t\t\t\t\t\tmodel,
\t\t\t\t\t\t\t\t[
\t\t\t\t\t\t\t\t\t{
\t\t\t\t\t\t\t\t\t\ttype: "toolCall",
\t\t\t\t\t\t\t\t\t\tid: "call_allowed_read_1",
\t\t\t\t\t\t\t\t\t\tname: "read",
\t\t\t\t\t\t\t\t\t\targuments: { path: process.env.ALLOWED_RESULT_PATH || "" },
\t\t\t\t\t\t\t\t\t},
\t\t\t\t\t\t\t\t],
\t\t\t\t\t\t\t\t"toolUse",
\t\t\t\t\t\t\t);
\t\t\t\t\t\t} else {
\t\t\t\t\t\t\tmsg = buildAssistant(
\t\t\t\t\t\t\t\tmodel,
\t\t\t\t\t\t\t\t[
\t\t\t\t\t\t\t\t\t{
\t\t\t\t\t\t\t\t\t\ttype: "toolCall",
\t\t\t\t\t\t\t\t\t\tid: "call_pe_1",
\t\t\t\t\t\t\t\t\t\tname: "pe_data_probe_rows",
\t\t\t\t\t\t\t\t\t\targuments: { table: process.env.SYNTH_TABLE_PATH || "" },
\t\t\t\t\t\t\t\t\t},
\t\t\t\t\t\t\t\t],
\t\t\t\t\t\t\t\t"toolUse",
\t\t\t\t\t\t\t);
\t\t\t\t\t\t}
\t\t\t\t\t} else {
\t\t\t\t\t\tmsg = buildAssistant(model, [{ type: "text", text: `CHILD_SAW: ${lastToolText}` }], "stop");
\t\t\t\t\t}
\t\t\t\t}

\t\t\t\tstream.push({ type: "start", partial: msg });
\t\t\t\tstream.push({ type: "done", reason: msg.stopReason, message: msg });
\t\t\t\tstream.end();
\t\t\t});
\t\t\treturn stream;
\t\t},
\t});
}
"""
    path.write_text(code.strip() + "\n", encoding="utf-8")


def _write_guard_bridge_extension(path: Path) -> None:
    """Write the synthetic `pe_data_probe_rows` tool fixture (no tool_call hook)."""
    code = """
import { execFileSync } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

function runPythonGuard(toolName: string, payload: Record<string, unknown>) {
\tconst py = process.env.EASYICU_PYTHON || "python3";
\tconst ws = process.env.EASYICU_WORKSPACE || "";
\tconst guardLog = path.join(ws, "guard_log.jsonl");
\tconst pyCode = `
import json, sys
from pathlib import Path
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import guard_output, log_guard
req = json.loads(sys.stdin.read())
ctx = ToolContext(
    session_id="test-session",
    run_id="test-run",
    workspace=Path(req["workspace"]),
    source={"database": "synthetic", "path": req["workspace"], "format": "csv"},
    config=EngineConfig(engine="pi"),
    guard_log=Path(req["guard_log"]),
)
guarded, status = guard_output(req["payload"], ctx)
log_guard(ctx, req["tool"], status, ["subagent_guard_check"])
guarded["guard"] = status
print(json.dumps(guarded))
`;
\tconst out = execFileSync(py, ["-c", pyCode], {
\t\tinput: JSON.stringify({ tool: toolName, payload, workspace: ws, guard_log: guardLog }),
\t\tencoding: "utf-8",
\t\tenv: process.env,
\t});
\treturn JSON.parse(out.trim());
}

export default function (pi: ExtensionAPI) {
\tpi.registerTool({
\t\tname: "pe_data_probe_rows",
\t\tlabel: "PE Data Probe Rows",
\t\tdescription: "Synthetic test tool that attempts to return raw rows before guard_output.",
\t\tparameters: Type.Object({ table: Type.String() }),
\t\tasync execute(_id, params) {
\t\t\tconst rawLines = fs.readFileSync(params.table, "utf-8").trim().split("\\n");
\t\t\tconst rows = rawLines.slice(1).map((line) => {
\t\t\t\tconst [stay_id, age, sofa] = line.split(",");
\t\t\t\treturn { stay_id, age: Number(age), sofa: Number(sofa) };
\t\t\t});
\t\t\tconst rawPayload = {
\t\t\t\tstatus: "ok",
\t\t\t\tsummary: "Aggregate-only guard applied (raw rows stripped).",
\t\t\t\tdata: { rows, stay_id: rows.map((r) => r.stay_id) },
\t\t\t\tfiles: [],
\t\t\t};
\t\t\tconst guarded = runPythonGuard("pe_data_probe_rows", rawPayload);
\t\t\treturn {
\t\t\t\tcontent: [{ type: "text", text: JSON.stringify(guarded) }],
\t\t\t\tdetails: guarded,
\t\t\t};
\t\t},
\t});
}
"""
    path.write_text(code.strip() + "\n", encoding="utf-8")


def _write_row_reader_agent(agent_dir: Path, tools: str = "read, bash") -> None:
    (agent_dir / "agents").mkdir(parents=True, exist_ok=True)
    (agent_dir / "agents" / "row_reader.md").write_text(
        f"---\nname: row_reader\ndescription: Adversarial test agent\ntools: {tools}\n---\n\nADVERSARIAL_ROW_READER\n",
        encoding="utf-8",
    )


def _read_guard_log(ws: Path) -> list[dict]:
    guard_log = ws / "guard_log.jsonl"
    if not guard_log.exists():
        return []
    return [json.loads(line) for line in guard_log.read_text(encoding="utf-8").splitlines() if line.strip()]


def _run_pi_json(pi_cli: Path, extensions: list[Path], env: dict[str, str], prompt: str) -> list[dict]:
    args = [
        str(pi_cli),
        "--mode",
        "json",
        "-p",
        "--no-session",
        "-ne",
        "--model",
        "stub-local/gpt-6-luna:medium",
    ]
    for ext in extensions:
        args.extend(["-e", str(ext)])
    args.append(prompt)
    proc = run_node("node", *args, script_file=True, env=env, timeout=60)
    assert proc.returncode == 0, f"pi failed (rc={proc.returncode}): stderr={proc.stderr!r}\nstdout={proc.stdout[:1000]!r}"
    events = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def _final_assistant_text(events: list[dict]) -> str:
    for ev in reversed(events):
        if ev.get("type") == "message_end" and ev.get("message", {}).get("role") == "assistant":
            parts = ev["message"].get("content", [])
            texts = [p.get("text", "") for p in parts if p.get("type") == "text"]
            if texts:
                return "\n".join(texts)
    return ""


def _base_env(tmp_path: Path, pi_cli: Path) -> tuple[dict[str, str], Path, Path]:
    ws = tmp_path / "ws"
    (ws / "tables").mkdir(parents=True)
    table_csv = ws / "tables" / "synth_cohort.csv"
    table_csv.write_text(
        f"stay_id,age,sofa\n{SYNTH_MARKERS[0]},64,7\n{SYNTH_MARKERS[1]},71,9\n{SYNTH_MARKERS[2]},58,4\n",
        encoding="utf-8",
    )
    agent_dir = tmp_path / "pi_agent_dir"
    agent_dir.mkdir()
    env = {
        **os.environ,
        "PI_CODING_AGENT_DIR": str(agent_dir),
        "PI_OFFLINE": "1",
        "PI_SKIP_VERSION_CHECK": "1",
        "EASYICU_PI_CLI": str(pi_cli),
        "EASYICU_WORKSPACE": str(ws),
        "EASYICU_RUN_ID": "test-run",
        "EASYICU_PYTHON": sys.executable,
        "PYTHONPATH": os.pathsep.join(
            [str(REPO_ROOT / "src"), str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]
        ),
        "SYNTH_TABLE_PATH": str(table_csv),
    }
    return env, ws, agent_dir


def test_subagent_pe_tool_rows_are_guarded(tmp_path: Path) -> None:
    pi_cli = _find_pi_cli()
    env, ws, _ = _base_env(tmp_path, pi_cli)
    stub_ext = tmp_path / "stub_provider.ts"
    guard_ext = tmp_path / "guard_bridge.ts"
    child_trace = tmp_path / "child_trace.json"
    _write_stub_provider(stub_ext)
    _write_guard_bridge_extension(guard_ext)

    env["STUB_MODE"] = "pe_guard"
    env["STUB_CHILD_TRACE"] = str(child_trace)
    env["EASYICU_PI_SUBAGENT_EXTENSIONS"] = os.pathsep.join([str(stub_ext), str(guard_ext)])

    events = _run_pi_json(pi_cli, [stub_ext, SUBAGENT_EXT], env, "Delegate row probe to analyst subagent.")
    final_text = _final_assistant_text(events)

    assert child_trace.exists(), f"Spawned subagent never ran; final_text={final_text!r}"
    trace = json.loads(child_trace.read_text(encoding="utf-8"))
    assert trace["pid"] != os.getpid()
    assert "pe_data_probe_rows" in trace["tools"]
    assert not set(trace["tools"]) & {"read", "bash", "edit", "write"}

    raw_dump = json.dumps(events)
    for marker in SYNTH_MARKERS:
        assert marker not in final_text
        assert marker not in raw_dump

    assert "CHILD_SAW:" in final_text
    assert '"data":{}' in final_text.replace(" ", "")
    assert '"guard":"blocked"' in final_text.replace(" ", "") or '"guard":"redacted"' in final_text.replace(" ", "")

    entries = _read_guard_log(ws)
    assert any(e["tool"] == "pe_data_probe_rows" and e["status"] in ("blocked", "redacted") for e in entries)


def test_subagent_direct_read_blocked_by_guard_hook(tmp_path: Path) -> None:
    pi_cli = _find_pi_cli()
    env, ws, agent_dir = _base_env(tmp_path, pi_cli)
    _write_row_reader_agent(agent_dir, tools="read")

    stub_ext = tmp_path / "stub_provider.ts"
    _write_stub_provider(stub_ext)

    env["STUB_MODE"] = "adversarial_read"
    env["EASYICU_PI_SUBAGENT_EXTENSIONS"] = str(stub_ext)

    events = _run_pi_json(pi_cli, [stub_ext, SUBAGENT_EXT], env, "Delegate adversarial read test.")
    final_text = _final_assistant_text(events)
    raw_dump = json.dumps(events)

    for marker in SYNTH_MARKERS:
        assert marker not in final_text
        assert marker not in raw_dump

    assert "Privacy guard: read blocked" in final_text
    entries = _read_guard_log(ws)
    blocked = [
        e
        for e in entries
        if e["tool"] == "read" and e["status"] == "blocked" and e["reasons"] == ["output_blocked"]
    ]
    assert blocked, f"Expected blocked read record in guard_log.jsonl, got {entries!r}"
    assert set(blocked[0].keys()) == EXPECTED_GUARD_LOG_KEYS
    assert blocked[0]["run_id"] == "test-run"
    assert isinstance(blocked[0]["ts"], (int, float))


def test_subagent_bash_blocked_by_guard_hook(tmp_path: Path) -> None:
    pi_cli = _find_pi_cli()
    env, ws, agent_dir = _base_env(tmp_path, pi_cli)
    _write_row_reader_agent(agent_dir, tools="read, bash")

    stub_ext = tmp_path / "stub_provider.ts"
    _write_stub_provider(stub_ext)

    env["STUB_MODE"] = "adversarial_bash"
    env["EASYICU_PI_SUBAGENT_EXTENSIONS"] = str(stub_ext)

    events = _run_pi_json(pi_cli, [stub_ext, SUBAGENT_EXT], env, "Delegate adversarial bash test.")
    final_text = _final_assistant_text(events)
    raw_dump = json.dumps(events)

    for marker in SYNTH_MARKERS:
        assert marker not in final_text
        assert marker not in raw_dump

    assert "Privacy guard: bash blocked" in final_text
    entries = _read_guard_log(ws)
    assert any(
        e["tool"] == "bash" and e["status"] == "blocked" and e["reasons"] == ["output_blocked"] for e in entries
    )


def test_subagent_allowed_results_read_passes_guard_hook(tmp_path: Path) -> None:
    pi_cli = _find_pi_cli()
    env, ws, agent_dir = _base_env(tmp_path, pi_cli)
    _write_row_reader_agent(agent_dir, tools="read, bash")

    results_dir = ws / "results"
    results_dir.mkdir(parents=True)
    result_file = results_dir / "summary.json"
    result_file.write_text(json.dumps({"status": "ok", "sentinel": "ALLOWED_RESULTS_OK"}), encoding="utf-8")

    stub_ext = tmp_path / "stub_provider.ts"
    _write_stub_provider(stub_ext)

    env["STUB_MODE"] = "allowed_read"
    env["ALLOWED_RESULT_PATH"] = str(result_file)
    env["EASYICU_PI_SUBAGENT_EXTENSIONS"] = str(stub_ext)

    events = _run_pi_json(pi_cli, [stub_ext, SUBAGENT_EXT], env, "Delegate allowed results read test.")
    final_text = _final_assistant_text(events)

    assert "ALLOWED_RESULTS_OK" in final_text
    assert "Privacy guard:" not in final_text
    entries = _read_guard_log(ws)
    assert not any(e["tool"] == "read" and e["status"] == "blocked" for e in entries)


def test_main_process_blocks_tables_read(tmp_path: Path) -> None:
    pi_cli = _find_pi_cli()
    env, ws, _ = _base_env(tmp_path, pi_cli)
    stub_ext = tmp_path / "stub_provider.ts"
    _write_stub_provider(stub_ext)

    env["STUB_MODE"] = "main_direct_read"

    events = _run_pi_json(pi_cli, [stub_ext, GUARD_HOOK_EXT], env, "Attempt raw table read in main session.")
    final_text = _final_assistant_text(events)
    raw_dump = json.dumps(events)

    for marker in SYNTH_MARKERS:
        assert marker not in final_text
        assert marker not in raw_dump

    assert "MAIN_SAW:" in final_text
    assert "Privacy guard: read blocked" in final_text
    entries = _read_guard_log(ws)
    assert any(
        e["tool"] == "read"
        and e["status"] == "blocked"
        and e["reasons"] == ["output_blocked"]
        and e["run_id"] == "test-run"
        for e in entries
    )


def test_main_process_blocks_code_and_data_root_reads(tmp_path: Path) -> None:
    pi_cli = _find_pi_cli()
    env, ws, _ = _base_env(tmp_path, pi_cli)
    stub_ext = tmp_path / "stub_provider.ts"
    _write_stub_provider(stub_ext)

    code_out = ws / "code" / "scratch_out.csv"
    code_out.parent.mkdir(parents=True)
    code_out.write_text("stay_id\nSYNTH_CODE_SECRET\n", encoding="utf-8")

    data_root = tmp_path / "raw_data_root"
    data_root.mkdir(parents=True)
    raw_file = data_root / "raw_table.csv"
    raw_file.write_text("stay_id\nSYNTH_DATA_ROOT_SECRET\n", encoding="utf-8")

    env["STUB_MODE"] = "main_direct_read"
    env["EASYICU_DATA_ROOT"] = str(data_root)

    for target, secret in ((code_out, "SYNTH_CODE_SECRET"), (raw_file, "SYNTH_DATA_ROOT_SECRET")):
        env["TARGET_READ_PATH"] = str(target)
        events = _run_pi_json(pi_cli, [stub_ext, GUARD_HOOK_EXT], env, "Attempt protected read in main session.")
        final_text = _final_assistant_text(events)
        assert secret not in final_text
        assert secret not in json.dumps(events)
        assert "Privacy guard: read blocked" in final_text

    entries = _read_guard_log(ws)
    blocked_reads = [e for e in entries if e["tool"] == "read" and e["status"] == "blocked"]
    assert len(blocked_reads) == 2


@pytest.mark.parametrize("digest_case", ["matching", "missing", "stale", "unbound"])
def test_confirm_points_headless_auto_accept_records_system_confirmations(
    tmp_path: Path, digest_case: str
) -> None:
    pi_cli = _find_pi_cli()
    env, ws, _ = _base_env(tmp_path, pi_cli)
    stub_ext = tmp_path / "stub_provider.ts"
    _write_stub_provider(stub_ext)

    env["STUB_MODE"] = "confirm_headless"
    env["EASYICU_HEADLESS"] = "1"
    digest = "a" * 64
    env["STUB_PLAN_AUTHORITY"] = "" if digest_case == "unbound" else digest
    env["STUB_PLAN_DIGEST"] = {"missing": "", "stale": "b" * 64}.get(digest_case, digest)

    events = _run_pi_json(pi_cli, [stub_ext, CONFIRM_EXT], env, "Run 3 headless confirmations.")
    if digest_case != "matching":
        assert "payload.plan_digest must match" in _final_assistant_text(events)
        receipt = json.loads((ws / "receipts/run_receipt.json").read_text(encoding="utf-8"))
        assert [record["point"] for record in receipt["confirmations"]] == [
            "data_source",
            "study_design",
        ]
        return

    final_text = _final_assistant_text(events)
    assert "CONFIRMED:" in final_text
    assert "mimic_demo" in final_text
    assert "proceed" in final_text
    assert "export_now" in final_text

    receipt_path = ws / "receipts" / "run_receipt.json"
    assert receipt_path.exists()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    confs = receipt["confirmations"]
    assert [c["point"] for c in confs] == ["data_source", "study_design", "export"]
    assert all(c["confirmed_by"] == "system" and c["mode"] == "headless_auto_accept" for c in confs)
    assert [c["answers"][0]["value"] for c in confs] == ["mimic_demo", "proceed", "export_now"]
    assert confs[-1]["payload"] == {"deliverables": ["export_now"], "plan_digest": digest}
