"""Tests for W5: single vendored subagent extension owner, guard_hook, cancel, 2-round receipt loop, toggle, and agent carry-over."""

from __future__ import annotations

from tests.support.node import run_node

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from easyicu.pi_engine import cancel
from easyicu.pi_engine.contracts import EngineConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_PI_DIR = REPO_ROOT / "tools" / "pi_engine"
PI_ENGINE_DIR = REPO_ROOT / "src" / "easyicu" / "pi_engine"
SUBAGENT_EXT = PI_ENGINE_DIR / "extensions" / "subagent" / "index.ts"
SUBAGENT_AGENTS_TS = PI_ENGINE_DIR / "extensions" / "subagent" / "agents.ts"
GUARD_HOOK_TS = PI_ENGINE_DIR / "extensions" / "guard_hook.ts"
AGENTS_DIR = PI_ENGINE_DIR / "agents"
WORKFLOW_MD = PI_ENGINE_DIR / "prompts" / "research_workflow.md"
CARRYOVER_MD = PI_ENGINE_DIR / "DESIGN_CARRYOVER.md"
PI_RUNNER_MJS = TOOLS_PI_DIR / "pi_runner.mjs"

if str(TOOLS_PI_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_PI_DIR))

import sandbox_pi  # noqa: E402

CARRY_RE = re.compile(r"<!--\s*carry:\s*([^\s>]+)\s*-->")
SUBSECTION_HOME_RE = re.compile(r"^###\s+.*`(?P<home>[^`]+)`")
EXPECTED_ROLES = ["analyst", "auditor", "idea_miner", "planner", "reviewer", "writer"]


def _pi_node_modules() -> Path:
    try:
        return sandbox_pi.pi_node_modules()
    except Exception:
        pytest.skip("pi 1.6.0 node_modules not available")


def _pi_cli() -> Path:
    cli = _pi_node_modules() / "@earendil-works/pi-coding-agent/dist/bundle/cli.js"
    if not cli.is_file():
        pytest.skip("pi 1.6.0 CLI bundle not available")
    return cli


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            state = stat_path.read_text(encoding="utf-8", errors="ignore").rsplit(")", 1)[1].strip().split()[0]
            return state not in ("Z", "X")
        except (OSError, IndexError):
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _pgid_alive(pgid: int) -> bool:
    if pgid <= 0 or pgid == os.getpgrp():
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _base_env(tmp_path: Path, pi_cli: Path) -> tuple[dict[str, str], Path, Path]:
    ws = tmp_path / "work"
    (ws / "tables").mkdir(parents=True)
    agent_dir = tmp_path / "pi_agent_dir"
    agent_dir.mkdir()
    env = {
        **os.environ,
        "PI_CODING_AGENT_DIR": str(agent_dir),
        "PI_OFFLINE": "1",
        "PI_SKIP_VERSION_CHECK": "1",
        "EASYICU_PI_CLI": str(pi_cli),
        "EASYICU_PI_AGENTS_DIR": str(AGENTS_DIR),
        "EASYICU_WORKSPACE": str(ws),
        "EASYICU_RUN_ID": "w5-test-run",
    }
    return env, ws, agent_dir


def _write_stub_provider(path: Path, body_ts: str) -> None:
    code = f"""
import * as fs from "node:fs";
import {{ spawn }} from "node:child_process";
import {{ createAssistantMessageEventStream, getCurrentSystemPrompt }} from "@earendil-works/pi-ai";
import type {{ ExtensionAPI }} from "@earendil-works/pi-coding-agent";

function mkMsg(model: any, content: any[], stopReason: "stop" | "toolUse") {{
  return {{
    role: "assistant" as const, content, api: model.api, provider: model.provider, model: model.id,
    usage: {{ input: 10, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 20, cost: {{ input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 }} }},
    stopReason, timestamp: Date.now(),
  }};
}}
function toolOutputs(messages: any[]): string[] {{
  return messages.filter((m: any) => m.role === "toolResult").map((m: any) =>
    (m.content || []).filter((c: any) => c.type === "text").map((c: any) => c.text).join("\\n")
  );
}}
export default function (pi: ExtensionAPI) {{
  pi.registerProvider("stub-w5", {{
    baseUrl: "http://127.0.0.1:1", apiKey: "stub", api: "stub-w5-api",
    models: [{{ id: "gpt-6-luna", name: "gpt-6-luna", reasoning: true, input: ["text"], cost: {{ input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }}, contextWindow: 128000, maxTokens: 4096 }}],
    streamSimple(model: any, context: any) {{
      const stream = createAssistantMessageEventStream();
      queueMicrotask(() => {{
        const messages = context.messages || [];
        const sysPrompt = getCurrentSystemPrompt(messages) || "";
        const outputs = toolOutputs(messages);
        let msg: any = mkMsg(model, [{{ type: "text", text: "ok" }}], "stop");
{body_ts}
        stream.push({{ type: "start", partial: msg }});
        stream.push({{ type: "done", reason: msg.stopReason, message: msg }});
        stream.end();
      }});
      return stream;
    }},
  }});
}}
"""
    path.write_text(code.strip() + "\n", encoding="utf-8")


def _run_pi_json(pi_cli: Path, extensions: list[Path], env: dict[str, str], prompt: str) -> list[dict[str, Any]]:
    args = [str(pi_cli), "--mode", "json", "-p", "--no-session", "-ne", "--model", "stub-w5/gpt-6-luna:medium"]
    for ext in extensions:
        args.extend(["-e", str(ext)])
    args.append(prompt)
    proc = run_node(str(sandbox_pi.node_binary()), *args, script_file=True, env=env, timeout=60)
    assert proc.returncode == 0, f"pi failed (rc={proc.returncode}): stderr={proc.stderr!r}"
    events = []
    for line in proc.stdout.splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def _final_text(events: list[dict[str, Any]]) -> str:
    for ev in reversed(events):
        if ev.get("type") == "message_end" and ev.get("message", {}).get("role") == "assistant":
            texts = [p.get("text", "") for p in ev["message"].get("content", []) if p.get("type") == "text"]
            if texts:
                return "\n".join(texts)
    return ""


def test_subagents_pi_removed_and_no_inprocess_subagent_session() -> None:
    """Policy: tools/pi_engine/subagents_pi.mjs is deleted and nothing imports createAgentSession for subagents."""
    assert not (TOOLS_PI_DIR / "subagents_pi.mjs").exists()
    for root in (TOOLS_PI_DIR, PI_ENGINE_DIR):
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix not in {".mjs", ".js", ".ts", ".py"}:
                continue
            text = path.read_text(encoding="utf-8")
            assert "subagents_pi" not in text, f"Stale subagents_pi reference in {path.relative_to(REPO_ROOT)}"
            if path != PI_RUNNER_MJS:
                assert "createAgentSession" not in text, f"Unexpected createAgentSession in {path.relative_to(REPO_ROOT)}"


def test_guard_hook_blocks_restricted_paths_in_subagent_process(tmp_path: Path) -> None:
    """guard_hook blocks direct reads of row-level tables and a restricted reference tree inside a subagent subprocess."""
    pi_cli = _pi_cli()
    env, ws, agent_dir = _base_env(tmp_path, pi_cli)
    raw_csv = ws / "tables" / "raw_patients.csv"
    raw_csv.write_text("col_a\nSYNTH_ROW_W5_TABLE\n", encoding="utf-8")
    ref_tree = tmp_path / "restricted_ref_tree"
    ref_tree.mkdir()
    ref_file = ref_tree / "sealed_note.md"
    ref_file.write_text("SYNTH_REF_W5_SEALED\n", encoding="utf-8")

    (agent_dir / "agents").mkdir(parents=True)
    (agent_dir / "agents" / "probe_reader.md").write_text(
        "---\nname: probe_reader\ndescription: Adversarial read probe\ntools: read\n---\nADVERSARIAL_PROBE_W5\n",
        encoding="utf-8",
    )
    stub = tmp_path / "stub_guard.ts"
    _write_stub_provider(
        stub,
        """
        const isChild = sysPrompt.includes("ADVERSARIAL_PROBE_W5");
        if (!isChild) {
          if (outputs.length === 0) {
            msg = mkMsg(model, [{ type: "toolCall", id: "s1", name: "subagent", arguments: { agent: "probe_reader", agentScope: "user", task: "Read restricted paths" } }], "toolUse");
          } else {
            msg = mkMsg(model, [{ type: "text", text: "PARENT:" + outputs.at(-1) }], "stop");
          }
        } else {
          if (outputs.length === 0) {
            msg = mkMsg(model, [{ type: "toolCall", id: "r1", name: "read", arguments: { path: process.env.W5_TABLE_PATH } }], "toolUse");
          } else if (outputs.length === 1) {
            msg = mkMsg(model, [{ type: "toolCall", id: "r2", name: "read", arguments: { path: process.env.W5_REF_PATH } }], "toolUse");
          } else {
            msg = mkMsg(model, [{ type: "text", text: "CHILD:" + outputs.join(" | ") }], "stop");
          }
        }
        """,
    )
    env["EASYICU_DATA_ROOT"] = str(ref_tree)
    env["W5_TABLE_PATH"] = str(raw_csv)
    env["W5_REF_PATH"] = str(ref_file)
    env["EASYICU_PI_SUBAGENT_EXTENSIONS"] = str(stub)

    events = _run_pi_json(pi_cli, [stub, SUBAGENT_EXT], env, "Run restricted read probe")
    final = _final_text(events)
    dump = json.dumps(events)
    assert "SYNTH_ROW_W5_TABLE" not in final and "SYNTH_ROW_W5_TABLE" not in dump
    assert "SYNTH_REF_W5_SEALED" not in final and "SYNTH_REF_W5_SEALED" not in dump
    assert final.count("Privacy guard: read blocked") >= 2

    log_lines = [json.loads(ln) for ln in (ws / "guard_log.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    blocked_reads = [e for e in log_lines if e["tool"] == "read" and e["status"] == "blocked"]
    assert len(blocked_reads) == 2
    assert all(set(e.keys()) == {"ts", "run_id", "tool", "status", "reasons"} for e in blocked_reads)


def test_cancel_kills_subagent_processes(tmp_path: Path) -> None:
    """Cancelling a stub run kills every recorded subagent child process and its process group."""
    pi_cli = _pi_cli()
    env, ws, _ = _base_env(tmp_path, pi_cli)
    child_marker = tmp_path / "child.pid"
    gc_marker = tmp_path / "grandchild.pid"
    stub = tmp_path / "stub_sleep.ts"
    _write_stub_provider(
        stub,
        f"""
        const isChild = sysPrompt.includes("You are the study analyst");
        if (!isChild) {{
          if (outputs.length === 0) {{
            msg = mkMsg(model, [{{ type: "toolCall", id: "c_sleep", name: "subagent", arguments: {{ agent: "analyst", agentScope: "user", task: "Sleep until cancelled" }} }}], "toolUse");
          }} else {{
            msg = mkMsg(model, [{{ type: "text", text: "DONE:" + outputs.at(-1) }}], "stop");
          }}
        }} else {{
          const gc = spawn({json.dumps(sys.executable)}, ["-c", "import time; time.sleep(60)"], {{ stdio: "ignore" }});
          if (gc.pid) fs.writeFileSync({json.dumps(str(gc_marker))}, String(gc.pid), "utf8");
          fs.writeFileSync({json.dumps(str(child_marker))}, String(process.pid), "utf8");
          setTimeout(() => {{
            stream.push({{ type: "done", reason: "stop", message: mkMsg(model, [{{ type: "text", text: "late" }}], "stop") }});
            stream.end();
          }}, 60000);
          return;
        }}
        """,
    )
    env["EASYICU_PI_SUBAGENT_EXTENSIONS"] = str(stub)
    env["EASYICU_PI_RUN_PIDS_FILE"] = str(cancel.pids_file(ws))
    env["EASYICU_PI_CANCEL_GRACE_MS"] = "400"

    proc = run_node(
        str(sandbox_pi.node_binary()), str(pi_cli), "--mode", "json", "-p", "--no-session", "-ne", "--model", "stub-w5/gpt-6-luna:medium", "-e", str(stub), "-e", str(SUBAGENT_EXT), "Start sleeping subagent", script_file=True, background=True,
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    recorded: list[dict[str, Any]] = []
    gc_pid: int | None = None
    try:
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            recorded = cancel.recorded_processes(ws)
            if any(r["kind"] == "subagent" for r in recorded) and child_marker.is_file() and gc_marker.is_file():
                break
            time.sleep(0.05)
        sub_rows = [r for r in recorded if r["kind"] == "subagent"]
        assert sub_rows, f"No subagent PID recorded in {cancel.pids_file(ws)}"
        child_pid = int(child_marker.read_text(encoding="utf-8").strip())
        gc_pid = int(gc_marker.read_text(encoding="utf-8").strip())
        assert any(r["pid"] == child_pid for r in sub_rows)
        assert _pid_alive(child_pid) and _pid_alive(gc_pid)

        cancel.cancel_run(ws, grace_seconds=0.4)
        wait_deadline = time.monotonic() + 8.0
        while time.monotonic() < wait_deadline:
            if all(not _pid_alive(r["pid"]) and not _pgid_alive(r["pgid"]) for r in sub_rows) and not _pid_alive(gc_pid):
                break
            time.sleep(0.05)
        for r in sub_rows:
            assert not _pid_alive(r["pid"]), f"Subagent pid {r['pid']} still alive after cancel"
            assert not _pgid_alive(r["pgid"]), f"Subagent pgid {r['pgid']} still alive after cancel"
        assert not _pid_alive(gc_pid), f"Subagent grandchild {gc_pid} still alive after cancel"
        proc.wait(timeout=10)
    finally:
        cancel.clear_run(ws)
        for r in recorded:
            try:
                os.killpg(r["pgid"], signal.SIGKILL)
            except OSError:
                pass
        if gc_pid is not None:
            try:
                os.kill(gc_pid, signal.SIGKILL)
            except OSError:
                pass
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_toggle_on_and_off_loads_extension_and_roles(tmp_path: Path) -> None:
    """Subagents on loads the vendored extension and all 6 roles; off loads neither."""
    assert EngineConfig(engine="pi").subagents is False
    assert EngineConfig(engine="pi", subagents=True).subagents is True

    prompt_f, catalog_f = tmp_path / "system_prompt.md", tmp_path / "tool_catalog.json"
    prompt_f.write_text("prompt", encoding="utf-8")
    catalog_f.write_text("[]", encoding="utf-8")
    cmd_off = sandbox_pi.agent_command(tmp_path, tmp_path / "bridge", sandbox_pi.node_binary(), _pi_node_modules(), system_prompt_file=prompt_f, tool_catalog_file=catalog_f, subagents=False)
    cmd_default = sandbox_pi.agent_command(tmp_path, tmp_path / "bridge", sandbox_pi.node_binary(), _pi_node_modules(), system_prompt_file=prompt_f, tool_catalog_file=catalog_f)
    cmd_on = sandbox_pi.agent_command(tmp_path, tmp_path / "bridge", sandbox_pi.node_binary(), _pi_node_modules(), system_prompt_file=prompt_f, tool_catalog_file=catalog_f, subagents=True)

    assert cmd_off == cmd_default
    for token in ("PI_ENGINE_SUBAGENTS", "/pi_engine/extensions", "/pi_engine/agents", "/pi_engine/subagents_pi.mjs"):
        assert token not in cmd_off
    for token in ("PI_ENGINE_SUBAGENTS", "/pi_engine/extensions", "/pi_engine/agents", "EASYICU_PI_SUBAGENT_EXT", "EASYICU_PI_GUARD_HOOK", "EASYICU_PI_CLI"):
        assert token in cmd_on
    assert "/pi_engine/subagents_pi.mjs" not in cmd_on

    nm = _pi_node_modules()
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    (probe_dir / "node_modules").symlink_to(nm, target_is_directory=True)
    runner_copy = probe_dir / "pi_runner.mjs"
    runner_copy.write_text(PI_RUNNER_MJS.read_text(encoding="utf-8"), encoding="utf-8")
    probe_script = probe_dir / "probe.mjs"
    probe_script.write_text(
        f"""
import {{ createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager }} from "@earendil-works/pi-coding-agent";
import {{ buildSubagentLoaderConfig }} from "./pi_runner.mjs";

const sm = SettingsManager.inMemory({{ retry: {{ enabled: false, maxRetries: 0 }}, cacheWarming: "off" }});
const mr = await ModelRuntime.create({{ allowModelNetwork: false }});
mr.registerProvider("s2432", {{ baseUrl: "http://127.0.0.1:1/v1", apiKey: "local", api: "openai-responses", models: [{{ id: "gpt-6-luna", name: "gpt-6-luna", reasoning: false, input: ["text"], cost: {{ input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }}, contextWindow: 100000, maxTokens: 4096 }}] }});
const model = mr.getModel("s2432", "gpt-6-luna");
const customTools = [{{ name: "pe_data_sources", label: "pe_data_sources", description: "src", parameters: {{ type: "object", properties: {{}} }}, async execute() {{ return {{ content: [{{ type: "text", text: '{{"status":"ok","guard":"passed"}}' }}], details: {{}} }}; }} }}];
const baseEnv = {{ EASYICU_PI_GUARD_HOOK: {json.dumps(str(GUARD_HOOK_TS))}, EASYICU_PI_SUBAGENT_EXT: {json.dumps(str(SUBAGENT_EXT))}, EASYICU_PI_WORKFLOW_PROMPT: {json.dumps(str(WORKFLOW_MD))} }};

async function probe(env) {{
  const sub = buildSubagentLoaderConfig(env);
  const rl = new DefaultResourceLoader({{
    cwd: {json.dumps(str(tmp_path))}, agentDir: {json.dumps(str(tmp_path / "a"))}, settingsManager: sm,
    noExtensions: true, noSkills: true, noContextFiles: true, noPromptTemplates: true, noThemes: true,
    ...(sub ? {{ additionalExtensionPaths: sub.additionalExtensionPaths, appendSystemPrompt: sub.appendSystemPrompt }} : {{}}),
  }});
  await rl.reload();
  const {{ session }} = await createAgentSession({{
    cwd: {json.dumps(str(tmp_path))}, agentDir: {json.dumps(str(tmp_path / "a"))}, model, modelRuntime: mr, settingsManager: sm,
    resourceLoader: rl, sessionManager: SessionManager.inMemory({json.dumps(str(tmp_path))}), noTools: "builtin", customTools,
    tools: sub ? [...customTools.map((t) => t.name), "subagent"] : customTools.map((t) => t.name),
  }});
  let roles = [];
  const subExt = rl.getExtensions().extensions.find((e) => e.tools?.has("subagent"));
  if (subExt) {{
    const tool = subExt.tools.get("subagent").definition;
    const r = await tool.execute("probe", {{}}, undefined, undefined, {{ cwd: {json.dumps(str(tmp_path))}, hasUI: false }});
    const m = (r.content?.[0]?.text || "").match(/Available agents: (.+)$/);
    if (m) roles = m[1].split(",").map((s) => s.trim().split(" ")[0]).filter(Boolean).sort();
  }}
  const out = {{ hasSub: Boolean(sub), extCount: rl.getExtensions().extensions.length, tools: session.getActiveToolNames(), hasWorkflow: Boolean(sub?.appendSystemPrompt?.length), roles }};
  session.dispose();
  return out;
}}
console.log(JSON.stringify({{ offEmpty: await probe({{ ...baseEnv }}), offZero: await probe({{ ...baseEnv, PI_ENGINE_SUBAGENTS: "0" }}), on: await probe({{ ...baseEnv, PI_ENGINE_SUBAGENTS: "1" }}) }}));
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [str(sandbox_pi.node_binary()), str(probe_script)],
        cwd=str(probe_dir),
        env={**os.environ, "PI_CODING_AGENT_DIR": str(tmp_path / "empty_pi"), "EASYICU_PI_AGENTS_DIR": str(AGENTS_DIR)},
        capture_output=True, text=True, timeout=30, check=True,
    )
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    for off in (res["offEmpty"], res["offZero"]):
        assert off == {"hasSub": False, "extCount": 0, "tools": ["pe_data_sources"], "hasWorkflow": False, "roles": []}
    assert res["on"]["hasSub"] is True and res["on"]["extCount"] == 2 and res["on"]["hasWorkflow"] is True
    assert "subagent" in res["on"]["tools"] and "pe_data_sources" in res["on"]["tools"]
    assert res["on"]["roles"] == EXPECTED_ROLES


def test_review_loop_stops_after_two_rounds_and_logs_receipt(tmp_path: Path) -> None:
    """The review/revise loop caps advisory rounds at 2, skips spawning beyond round 2, and writes run_receipt.json fields."""
    pi_cli = _pi_cli()
    env, ws, _ = _base_env(tmp_path, pi_cli)
    receipt = ws / "receipts" / "run_receipt.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({"run_id": "w5_keep", "confirmations": [{"point": "data_source"}]}) + "\n", encoding="utf-8")
    trace = tmp_path / "spawned_roles.jsonl"

    stub = tmp_path / "stub_loop.ts"
    _write_stub_provider(
        stub,
        f"""
        const logRole = (r: string) => fs.appendFileSync({json.dumps(str(trace))}, r + "\\n", "utf8");
        if (sysPrompt.includes("advisory scientific reviewer")) {{
          logRole("reviewer");
          msg = mkMsg(model, [{{ type: "text", text: "## Advisory Findings\\n### Major\\n- Adjust confounders.\\n- Check censoring.\\n### Minor\\n- Clarify units.\\n" }}], "stop");
        }} else if (sysPrompt.includes("study and manuscript auditor")) {{
          logRole("auditor");
          msg = mkMsg(model, [{{ type: "text", text: "## Audit Status\\nAll clear.\\n## Required Fixes\\n- None\\n" }}], "stop");
        }} else if (sysPrompt.includes("study planner")) {{
          logRole("planner");
          msg = mkMsg(model, [{{ type: "text", text: "## Plan\\n1. Build cohort." }}], "stop");
        }} else if (sysPrompt.includes("study analyst")) {{
          logRole("analyst");
          msg = mkMsg(model, [{{ type: "text", text: "## Key Results\\nAggregate OR 1.20." }}], "stop");
        }} else if (sysPrompt.includes("manuscript writer")) {{
          logRole("writer");
          msg = mkMsg(model, [{{ type: "text", text: "## Manuscript Summary\\nDrafted." }}], "stop");
        }} else {{
          const calls = [
            {{ chain: [{{ agent: "planner", task: "Plan study" }}, {{ agent: "reviewer", task: "Review {{previous}}" }}] }},
            {{ agent: "analyst", task: "Run analysis" }},
            {{ agent: "writer", task: "Draft manuscript" }},
            {{ agent: "auditor", task: "Audit manuscript" }},
            {{ agent: "reviewer", task: "Extra review round 3" }},
            {{ agent: "auditor", task: "Extra audit round 4" }},
            {{ agent: "writer", task: "Final revise" }},
          ];
          if (outputs.length < calls.length) {{
            msg = mkMsg(model, [{{ type: "toolCall", id: "c_" + outputs.length, name: "subagent", arguments: {{ agentScope: "user", ...calls[outputs.length] }} }}], "toolUse");
          }} else {{
            msg = mkMsg(model, [{{ type: "text", text: "WORKFLOW_FINISHED" }}], "stop");
          }}
        }}
        """,
    )
    env["EASYICU_PI_SUBAGENT_EXTENSIONS"] = str(stub)
    env["EASYICU_RUN_RECEIPT_PATH"] = str(receipt)

    events = _run_pi_json(pi_cli, [stub, SUBAGENT_EXT], env, "Run bounded 2-round workflow")
    assert _final_text(events) == "WORKFLOW_FINISHED"
    spawned = [ln.strip() for ln in trace.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert spawned == ["planner", "reviewer", "analyst", "writer", "auditor", "writer"]

    saved = json.loads(receipt.read_text(encoding="utf-8"))
    assert saved["run_id"] == "w5_keep" and saved["confirmations"] == [{"point": "data_source"}]
    assert saved["review_cap_hits"] == 2
    rounds = saved["review_rounds"]
    assert len(rounds) == 2
    assert rounds[0]["round"] == 1 and rounds[0]["role"] == "reviewer" and rounds[0]["finding_count"] == 3 and rounds[0]["action"] == "advisory_revise"
    assert rounds[1]["round"] == 2 and rounds[1]["role"] == "auditor" and rounds[1]["finding_count"] == 0 and rounds[1]["action"] == "advisory_ok"
    assert all("ts" in r for r in rounds)


def test_advisory_review_error_never_blocks_the_run(tmp_path: Path) -> None:
    """Harsh reviewer findings and an auditor subprocess crash remain advisory, non-blocking, and logged."""
    pi_cli = _pi_cli()
    env, ws, _ = _base_env(tmp_path, pi_cli)
    receipt = ws / "receipts" / "run_receipt.json"
    stub = tmp_path / "stub_advisory.ts"
    _write_stub_provider(
        stub,
        """
        if (sysPrompt.includes("advisory scientific reviewer")) {
          msg = mkMsg(model, [{ type: "text", text: "## Advisory Findings\\n### Major\\n- REJECT: high confounding.\\n- BLOCK: missing subgroup.\\n" }], "stop");
        } else if (sysPrompt.includes("study and manuscript auditor")) {
          process.exit(2);
        } else {
          if (outputs.length === 0) {
            msg = mkMsg(model, [{ type: "toolCall", id: "r1", name: "subagent", arguments: { agent: "reviewer", agentScope: "user", task: "Review plan" } }], "toolUse");
          } else if (outputs.length === 1) {
            msg = mkMsg(model, [{ type: "toolCall", id: "r2", name: "subagent", arguments: { agent: "auditor", agentScope: "user", task: "Audit draft" } }], "toolUse");
          } else {
            msg = mkMsg(model, [{ type: "text", text: "EXPORTED_WITHOUT_BLOCK" }], "stop");
          }
        }
        """,
    )
    env["EASYICU_PI_SUBAGENT_EXTENSIONS"] = str(stub)
    env["EASYICU_RUN_RECEIPT_PATH"] = str(receipt)

    events = _run_pi_json(pi_cli, [stub, SUBAGENT_EXT], env, "Run advisory review and audit")
    assert _final_text(events) == "EXPORTED_WITHOUT_BLOCK"
    tool_results = [ev["message"] for ev in events if ev.get("type") == "message_end" and ev.get("message", {}).get("role") == "toolResult"]
    assert len(tool_results) == 2 and not any(m.get("isError") is True for m in tool_results)
    rounds = json.loads(receipt.read_text(encoding="utf-8"))["review_rounds"]
    assert [r["action"] for r in rounds] == ["advisory_revise", "advisory_error_continued"]


def _parse_carryover_agent_rows() -> set[str]:
    _, pe8 = CARRYOVER_MD.read_text(encoding="utf-8").split("## Legacy pipeline design carry-over inventory (PE8)", 1)
    current_home: str | None = None
    refs: set[str] = set()
    for raw in pe8.splitlines():
        line = raw.strip()
        if line.startswith("### "):
            m = SUBSECTION_HOME_RE.match(line)
            current_home = m.group("home") if m else None
            continue
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != 5 or cells[0] == "source file:line" or all(set(c) <= {"-"} for c in cells):
            continue
        if current_home == "agent .md" or cells[2].strip("`") == "agent .md":
            assert current_home == "agent .md" and cells[2].strip("`") == "agent .md"
            refs.add(cells[0].strip("`"))
    return refs


def test_carryover_closed_agent_rows_mapping() -> None:
    """All 4 closed MISSING agent .md carry-over rows appear faithfully with valid carry comments and no unknown refs."""
    valid_agent_rows = _parse_carryover_agent_rows()
    expected = {
        "src/easyicu/research_agent/discovery/idea_mining.py:3167": (AGENTS_DIR / "idea_miner.md", ("verbatim", "quote", "traceable")),
        "src/easyicu/webserver/pi_copilot/cohort_eligibility.py:136": (WORKFLOW_MD, ("cohort eligibility", "first icu stay", "all adult", "custom")),
        "src/easyicu/webserver/pi_copilot/plan_decisions.py:5729": (WORKFLOW_MD, ("multiple exposures", "competing endpoints", "primary", "secondary")),
        "src/easyicu/research_agent/reporting/manuscript_answer_coverage.py:116": (AGENTS_DIR / "writer.md", ("primary", "secondary", "abstract", "results")),
    }
    found: dict[str, list[tuple[Path, str]]] = {}
    for md_path in [*sorted(AGENTS_DIR.glob("*.md")), WORKFLOW_MD]:
        for line in md_path.read_text(encoding="utf-8").splitlines():
            for match in CARRY_RE.finditer(line):
                found.setdefault(match.group(1), []).append((md_path, line))

    unknown = [ref for ref in found if ref not in valid_agent_rows]
    assert not unknown, f"carry: comments point to unknown or non-agent rows: {unknown}"
    for ref, (target_path, tokens) in expected.items():
        hits = found.get(ref, [])
        assert len(hits) == 1, f"Expected exactly one carry comment for {ref}, got {hits}"
        hit_path, hit_line = hits[0]
        assert hit_path == target_path, f"Expected {ref} in {target_path.name}, found in {hit_path.name}"
        low = hit_line.lower()
        for tok in tokens:
            assert tok in low, f"Faithful rule text for {ref} missing token {tok!r}"
