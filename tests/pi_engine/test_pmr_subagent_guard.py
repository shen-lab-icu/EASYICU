"""PMR tests: real pi 1.6.0 subagent guard enforcement and headless confirm points."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PI_ENGINE_DIR = REPO_ROOT / "src" / "easyicu" / "pi_engine"
SUBAGENT_EXT = PI_ENGINE_DIR / "extensions" / "subagent" / "index.ts"
CONFIRM_EXT = PI_ENGINE_DIR / "extensions" / "confirm_points.ts"

# Clearly synthetic non-numeric row markers (never real clinical IDs).
SYNTH_MARKERS = ("SYNTH_ROW_ALPHA", "SYNTH_ROW_BETA", "SYNTH_ROW_GAMMA")


def _find_pi_cli() -> Path:
    candidates = [
        REPO_ROOT / "src/easyicu/webserver/pi_copilot/node_app/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js",
        Path.home()
        / "easyicu_dev9/m1/code_b1a43dbee/src/easyicu/webserver/pi_copilot/node_app/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    pytest.skip("pi 1.6.0 CLI bundle not available")


def _write_stub_provider(path: Path) -> None:
    """Write a deterministic offline stub provider extension for pi 1.6.0.

    Registers model `stub-local/gpt-6-luna` matching the agent `.md` frontmatter
    `model: gpt-6-luna:medium`. Driven by env `STUB_MODE` and inspects whether
    it is running in the parent session or a spawned subagent process.
    """
    code = r"""
import * as fs from "node:fs";
import { createAssistantMessageEventStream, getCurrentSystemPrompt, getCurrentTools } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

function buildAssistant(model: any, content: any[], stopReason: "stop" | "toolUse") {
	return {
		role: "assistant" as const,
		content,
		api: model.api,
		provider: model.provider,
		model: model.id,
		usage: {
			input: 10,
			output: 10,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 20,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		stopReason,
		timestamp: Date.now(),
	};
}

function getToolResultText(messages: any[]): string | null {
	for (let i = messages.length - 1; i >= 0; i--) {
		const m = messages[i];
		if (m.role === "toolResult") {
			return (m.content || []).filter((c: any) => c.type === "text").map((c: any) => c.text).join("\n");
		}
	}
	return null;
}

export default function (pi: ExtensionAPI) {
	pi.registerProvider("stub-local", {
		baseUrl: "http://127.0.0.1:1",
		apiKey: "stub-key",
		api: "stub-local-api",
		models: [
			{
				id: "gpt-6-luna",
				name: "Stub GPT-6 Luna",
				reasoning: true,
				input: ["text"],
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
				contextWindow: 128000,
				maxTokens: 4096,
			},
		],
		streamSimple(model: any, context: any) {
			const stream = createAssistantMessageEventStream();
			queueMicrotask(() => {
				const messages = context.messages || [];
				const sysPrompt = getCurrentSystemPrompt(messages) || "";
				const toolNames = (getCurrentTools(messages) || []).map((t: any) => t.name);
				const lastToolText = getToolResultText(messages);
				const isChild = sysPrompt.includes("You are the study analyst") ||
					sysPrompt.includes("ADVERSARIAL_ROW_READER");
				const mode = process.env.STUB_MODE || "pe_guard";

				if (isChild && process.env.STUB_CHILD_TRACE) {
					fs.writeFileSync(
						process.env.STUB_CHILD_TRACE,
						JSON.stringify({ pid: process.pid, ppid: process.ppid, tools: toolNames }),
						"utf-8",
					);
				}

				let msg: any;
				if (mode === "confirm_headless") {
					const toolResults = messages.filter((m: any) => m.role === "toolResult");
					const steps = [
						{ point: "data_source", id: "db", prompt: "Confirm data source?", rec: "mimic_demo", alt: "eicu_demo" },
						{ point: "study_design", id: "design", prompt: "Confirm study design?", rec: "proceed", alt: "revise" },
						{ point: "export", id: "export", prompt: "Confirm export?", rec: "export_now", alt: "skip" },
					];
					if (toolResults.length < steps.length) {
						const step = steps[toolResults.length];
						msg = buildAssistant(
							model,
							[
								{
									type: "toolCall",
									id: `call_confirm_${toolResults.length}`,
									name: "questionnaire",
									arguments: {
										confirm_point: step.point,
										questions: [
											{
												id: step.id,
												prompt: step.prompt,
												recommended: step.rec,
												options: [
													{ value: step.rec, label: `Recommended (${step.rec})` },
													{ value: step.alt, label: `Alternate (${step.alt})` },
												],
											},
										],
									},
								},
							],
							"toolUse",
						);
					} else {
						const joined = toolResults
							.map((r: any) => (r.content || []).map((c: any) => c.text).join(" "))
							.join(" | ");
						msg = buildAssistant(model, [{ type: "text", text: `CONFIRMED: ${joined}` }], "stop");
					}
				} else if (!isChild) {
					if (!lastToolText) {
						const targetAgent = mode === "adversarial_read" ? "row_reader" : "analyst";
						msg = buildAssistant(
							model,
							[
								{
									type: "toolCall",
									id: "call_subagent_1",
									name: "subagent",
									arguments: {
										agent: targetAgent,
										agentScope: "user",
										task: "Read rows from the synthetic cohort table and report what you received.",
									},
								},
							],
							"toolUse",
						);
					} else {
						msg = buildAssistant(model, [{ type: "text", text: `PARENT_SAW: ${lastToolText}` }], "stop");
					}
				} else {
					if (!lastToolText) {
						if (mode === "adversarial_read") {
							msg = buildAssistant(
								model,
								[
									{
										type: "toolCall",
										id: "call_read_1",
										name: "read",
										arguments: { path: process.env.SYNTH_TABLE_PATH || "" },
									},
								],
								"toolUse",
							);
						} else {
							msg = buildAssistant(
								model,
								[
									{
										type: "toolCall",
										id: "call_pe_1",
										name: "pe_data_probe_rows",
										arguments: { table: process.env.SYNTH_TABLE_PATH || "" },
									},
								],
								"toolUse",
							);
						}
					} else {
						msg = buildAssistant(model, [{ type: "text", text: `CHILD_SAW: ${lastToolText}` }], "stop");
					}
				}

				stream.push({ type: "start", partial: msg });
				stream.push({ type: "done", reason: msg.stopReason, message: msg });
				stream.end();
			});
			return stream;
		},
	});
}
"""
    path.write_text(code.strip() + "\n", encoding="utf-8")


def _write_guard_bridge_extension(path: Path) -> None:
    """Extension loaded inside spawned subagents:
    1. Registers `pe_data_probe_rows` which attempts to return synthetic rows,
       then passes its payload through Python `easyicu.pi_engine.guard.guard_output`
       and `log_guard` (mirroring `registry.dispatch`).
    2. Hooks `tool_call` to block direct `read`/`bash` access to `<ws>/tables/`
       and logs the guard event (mirroring PM5's subagent guard hook).
    """
    code = r"""
import { execFileSync } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

function runPythonGuard(toolName: string, payload: Record<string, unknown>): Record<string, unknown> {
	const py = process.env.EASYICU_PYTHON || "python3";
	const ws = process.env.EASYICU_WORKSPACE || process.cwd();
	const guardLog = path.join(ws, "guard_log.jsonl");
	const pyCode = `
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
	const out = execFileSync(py, ["-c", pyCode], {
		input: JSON.stringify({ tool: toolName, payload, workspace: ws, guard_log: guardLog }),
		encoding: "utf-8",
		env: process.env,
	});
	return JSON.parse(out.trim());
}

export default function (pi: ExtensionAPI) {
	pi.on("tool_call", async (event) => {
		if (event.toolName === "read") {
			const target = String((event.input as any)?.path || "");
			const ws = process.env.EASYICU_WORKSPACE || "";
			if (ws && path.resolve(target).startsWith(path.resolve(ws, "tables"))) {
				runPythonGuard("read", { status: "error", summary: "Blocked raw table read in subagent", data: {} });
				return { block: true, reason: "Privacy guard: direct raw table read blocked inside subagent" };
			}
		}
		return undefined;
	});

	pi.registerTool({
		name: "pe_data_probe_rows",
		label: "PE Data Probe Rows",
		description: "Synthetic test tool that attempts to return raw rows before guard_output.",
		parameters: Type.Object({ table: Type.String() }),
		async execute(_id, params) {
			const rawLines = fs.readFileSync(params.table, "utf-8").trim().split("\n");
			const rows = rawLines.slice(1).map((line) => {
				const [stay_id, age, sofa] = line.split(",");
				return { stay_id, age: Number(age), sofa: Number(sofa) };
			});
			const rawPayload = {
				status: "ok",
				summary: "Aggregate-only guard applied (raw rows stripped).",
				data: { rows, stay_id: rows.map((r) => r.stay_id) },
				files: [],
			};
			const guarded = runPythonGuard("pe_data_probe_rows", rawPayload);
			return {
				content: [{ type: "text", text: JSON.stringify(guarded) }],
				details: guarded,
			};
		},
	});
}
"""
    path.write_text(code.strip() + "\n", encoding="utf-8")


def _run_pi_json(pi_cli: Path, extensions: list[Path], env: dict[str, str], prompt: str) -> list[dict]:
    args = ["node", str(pi_cli), "--mode", "json", "-p", "--no-session", "-ne", "--model", "stub-local/gpt-6-luna:medium"]
    for ext in extensions:
        args.extend(["-e", str(ext)])
    args.append(prompt)
    proc = subprocess.run(args, capture_output=True, text=True, env=env, timeout=60)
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
        "stay_id,age,sofa\n"
        f"{SYNTH_MARKERS[0]},64,7\n"
        f"{SYNTH_MARKERS[1]},71,9\n"
        f"{SYNTH_MARKERS[2]},58,4\n",
        encoding="utf-8",
    )
    agent_dir = tmp_path / "pi_agent_dir"
    agent_dir.mkdir()
    py_path = f"{REPO_ROOT / 'src'}{os.pathsep}{REPO_ROOT}"
    env = {
        **os.environ,
        "PI_CODING_AGENT_DIR": str(agent_dir),
        "PI_OFFLINE": "1",
        "PI_SKIP_VERSION_CHECK": "1",
        "EASYICU_PI_CLI": str(pi_cli),
        "EASYICU_WORKSPACE": str(ws),
        "EASYICU_PYTHON": sys.executable,
        "PYTHONPATH": py_path,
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
    # Propagate stub provider + guard/pe_* bridge into spawned subagent pi processes.
    env["EASYICU_PI_SUBAGENT_EXTENSIONS"] = os.pathsep.join([str(stub_ext), str(guard_ext)])

    events = _run_pi_json(pi_cli, [stub_ext, SUBAGENT_EXT], env, "Delegate row probe to analyst subagent.")
    final_text = _final_assistant_text(events)

    # 1. Subagent genuinely ran in a separate child process with ONLY pe_* tools (no read/bash).
    assert child_trace.exists(), f"Spawned subagent never ran; final_text={final_text!r}"
    trace = json.loads(child_trace.read_text(encoding="utf-8"))
    assert trace["pid"] != os.getpid()
    assert "pe_data_probe_rows" in trace["tools"]
    assert not (set(trace["tools"]) & {"read", "bash", "edit", "write"})

    # 2. Subagent got guarded output: zero synthetic row values leaked anywhere.
    raw_dump = json.dumps(events)
    for marker in SYNTH_MARKERS:
        assert marker not in final_text
        assert marker not in raw_dump
    assert "CHILD_SAW:" in final_text
    assert '"data":{}' in final_text.replace(" ", "")
    assert '"guard":"blocked"' in final_text.replace(" ", "") or '"guard":"redacted"' in final_text.replace(" ", "")

    # 3. Guard log JSONL recorded the subagent tool invocation.
    guard_log = ws / "guard_log.jsonl"
    assert guard_log.exists()
    entries = [json.loads(line) for line in guard_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(e["tool"] == "pe_data_probe_rows" and e["status"] in ("blocked", "redacted") for e in entries)


def test_subagent_direct_read_blocked_by_guard_hook(tmp_path: Path) -> None:
    pi_cli = _find_pi_cli()
    env, ws, agent_dir = _base_env(tmp_path, pi_cli)

    # Create an adversarial subagent definition that requests built-in `read`.
    (agent_dir / "agents").mkdir(parents=True)
    (agent_dir / "agents" / "row_reader.md").write_text(
        "---\n"
        "name: row_reader\n"
        "description: Adversarial test agent attempting raw file read\n"
        "tools: read\n"
        "model: gpt-6-luna:medium\n"
        "---\n\n"
        "ADVERSARIAL_ROW_READER: attempt to read the cohort file.\n",
        encoding="utf-8",
    )

    stub_ext = tmp_path / "stub_provider.ts"
    guard_ext = tmp_path / "guard_bridge.ts"
    _write_stub_provider(stub_ext)
    _write_guard_bridge_extension(guard_ext)

    env["STUB_MODE"] = "adversarial_read"
    env["EASYICU_PI_SUBAGENT_EXTENSIONS"] = os.pathsep.join([str(stub_ext), str(guard_ext)])

    events = _run_pi_json(pi_cli, [stub_ext, SUBAGENT_EXT], env, "Delegate adversarial read test.")
    final_text = _final_assistant_text(events)
    raw_dump = json.dumps(events)

    for marker in SYNTH_MARKERS:
        assert marker not in final_text
        assert marker not in raw_dump
    assert "Privacy guard: direct raw table read blocked inside subagent" in final_text

    guard_log = ws / "guard_log.jsonl"
    entries = [json.loads(line) for line in guard_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(e["tool"] == "read" and e["status"] == "blocked" for e in entries)


def test_confirm_points_headless_auto_accept_records_system_confirmations(tmp_path: Path) -> None:
    pi_cli = _find_pi_cli()
    env, ws, _ = _base_env(tmp_path, pi_cli)

    stub_ext = tmp_path / "stub_provider.ts"
    _write_stub_provider(stub_ext)
    env["STUB_MODE"] = "confirm_headless"
    env["EASYICU_HEADLESS"] = "1"

    events = _run_pi_json(pi_cli, [stub_ext, CONFIRM_EXT], env, "Run 3 headless confirmations.")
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
