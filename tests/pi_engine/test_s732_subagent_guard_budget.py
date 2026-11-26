"""Synthetic tests for #149 (subagent guard fail-closed) and #150 (optional token budget)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from tests.support.node import run_node

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_PI_DIR = REPO_ROOT / "tools/pi_engine"
SUBAGENT_EXT = REPO_ROOT / "src/easyicu/pi_engine/extensions/subagent/index.ts"
if str(TOOLS_PI_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_PI_DIR))
import sandbox_pi  # noqa: E402


def test_149_subagent_refuses_spawn_without_guard_hook(tmp_path: Path) -> None:
    pi_cli = sandbox_pi.pi_node_modules() / "@earendil-works/pi-coding-agent/dist/bundle/cli.js"
    marker, stub = tmp_path / "child_spawned.flag", tmp_path / "stub_149.ts"
    stub.write_text(
        'import * as fs from "node:fs";\nimport { createAssistantMessageEventStream, getCurrentSystemPrompt } from "@earendil-works/pi-ai";\n'
        'const mk = (m: any, c: any[], r: "stop" | "toolUse") => ({ role: "assistant" as const, content: c, api: m.api, provider: m.provider, model: m.id, usage: { input: 5, output: 5, cacheRead: 0, cacheWrite: 0, totalTokens: 10, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } }, stopReason: r, timestamp: Date.now() });\n'
        'export default function (pi: any) { pi.registerProvider("s149", { baseUrl: "http://127.0.0.1:1", apiKey: "k", api: "s149", models: [{ id: "gpt-6-luna", name: "gpt-6-luna", reasoning: true, input: ["text"], cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, contextWindow: 8000, maxTokens: 512 }], streamSimple(m: any, ctx: any) { const s = createAssistantMessageEventStream(); queueMicrotask(() => { const msgs = ctx.messages || []; const sp = getCurrentSystemPrompt(msgs) || ""; const tr = msgs.filter((x: any) => x.role === "toolResult"); let out; if (sp.includes("study analyst")) { fs.writeFileSync(process.env.CHILD_FLAG!, "spawned"); out = mk(m, [{ type: "text", text: "CHILD" }], "stop"); } else if (!tr.length) { out = mk(m, [{ type: "toolCall", id: "t1", name: "subagent", arguments: { agent: "analyst", agentScope: "user", task: "probe" } }], "toolUse"); } else { out = mk(m, [{ type: "text", text: "RESULT:" + tr[0].content[0].text }], "stop"); } s.push({ type: "start", partial: out }); s.push({ type: "done", reason: out.stopReason, message: out }); s.end(); }); return s; } }); }\n',
        encoding="utf-8",
    )
    env = {**os.environ, "PI_CODING_AGENT_DIR": str(tmp_path / "pi"), "PI_OFFLINE": "1", "PI_SKIP_VERSION_CHECK": "1", "EASYICU_PI_CLI": str(pi_cli), "EASYICU_PI_AGENTS_DIR": str(REPO_ROOT / "src/easyicu/pi_engine/agents"), "EASYICU_PI_SUBAGENT_EXTENSIONS": str(stub), "EASYICU_PI_GUARD_HOOK": str(tmp_path / "missing_guard_hook.ts"), "CHILD_FLAG": str(marker)}
    proc = run_node(str(sandbox_pi.node_binary()), str(pi_cli), "--mode", "json", "-p", "--no-session", "-ne", "--model", "s149/gpt-6-luna:medium", "-e", str(stub), "-e", str(SUBAGENT_EXT), "Run probe", script_file=True, env=env, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert not marker.exists(), "Subagent spawned despite missing guard hook"
    assert "guard hook missing" in proc.stdout.lower()


def test_150_stub_synthetic_budget_set_and_unset(tmp_path: Path) -> None:
    env_unset = {k: v for k, v in os.environ.items() if k != "EASYICU_PI_TOKEN_BUDGET"}
    run_unset, run_cap = tmp_path / "run_unset", tmp_path / "run_cap"
    r0 = subprocess.run([str(TOOLS_PI_DIR / "run_engine_pi.sh"), "DE1", str(run_unset), "--stub", "--synthetic"], env=env_unset, cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)
    assert r0.returncode == 0, r0.stderr
    m0, rec0 = json.loads((run_unset / "meter.json").read_text()), json.loads((run_unset / "work/receipts/run_receipt.json").read_text())
    assert m0["cap_hit"] is False and m0["cap_kind"] is None and m0["launch_error"] is None and "stop_reason" not in rec0
    r1 = subprocess.run([str(TOOLS_PI_DIR / "run_engine_pi.sh"), "DE1", str(run_cap), "--stub", "--synthetic"], env={**env_unset, "EASYICU_PI_TOKEN_BUDGET": "100"}, cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)
    assert r1.returncode == 124, r1.stderr
    m1, rec1 = json.loads((run_cap / "meter.json").read_text()), json.loads((run_cap / "work/receipts/run_receipt.json").read_text())
    assert m1["cap_hit"] is True and m1["cap_kind"] == "budget_exhausted" and m1["launch_error"] == "budget_exhausted" and rec1.get("stop_reason") == "budget_exhausted"
