"""Synthetic tests for #149 (subagent guard fail-closed) and #150 (optional token budget)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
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


def _unset_artifact_digest(root):
    payload = [(root / "work/deliverables" / name).read_bytes() for name in ("result_tables.json", "lineage.jsonl")]
    payload += [re.sub(rb"\b[0-9a-f]{64}\b", b"<script-hash>", (root / "work/deliverables" / name).read_bytes()) for name in ("run.log", "analysis.py")]
    meter = json.loads((root / "meter.json").read_bytes())
    assert meter.pop("binary_sha256") == hashlib.sha256(Path(sandbox_pi.node_binary()).read_bytes()).hexdigest()
    receipt = json.loads((root / "work/receipts/run_receipt.json").read_bytes())
    built = launch_pi.engine_identity(REPO_ROOT)
    for key in ("commit", "pi_engine_tree_sha256", "engine_tree_files", "engine_tree_dirty", "source_tree_dirty"):
        assert receipt["engine_identity"].pop(key) == built[key]
    for obj, fields in ((meter, ("cpus", "start_utc", "end_utc", "elapsed_seconds")), (receipt, ("elapsed_seconds",)), (receipt["timing"], ("model_latency_s", "tool_latency_s", "turn_wall_s", "split_s", "split_share"))):
        for field in fields:
            del obj[field]
    return hashlib.sha256(b"\0".join(payload + [json.dumps([meter, receipt], sort_keys=True).encode()])).hexdigest()


def test_150_stub_synthetic_budget_set_and_unset(tmp_path: Path) -> None:
    env_unset = {k: v for k, v in os.environ.items() if k != "EASYICU_PI_TOKEN_BUDGET"}
    run_unset, run_cap = tmp_path / "DE1", tmp_path / "run_cap"
    r0 = subprocess.run([str(TOOLS_PI_DIR / "run_engine_pi.sh"), "DE1", str(run_unset), "--stub", "--synthetic"], env=env_unset, cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)
    assert r0.returncode == 0, r0.stderr
    m0, rec0 = json.loads((run_unset / "meter.json").read_text()), json.loads((run_unset / "work/receipts/run_receipt.json").read_text())
    assert m0["cap_hit"] is False and m0["cap_kind"] is None and m0["launch_error"] is None and "stop_reason" not in rec0
    assert _unset_artifact_digest(run_unset) == "856bf0feff5616587ba9932246955348c4ddbca02b814affc7dae69d82983e4d"
    r1 = subprocess.run([str(TOOLS_PI_DIR / "run_engine_pi.sh"), "DE1", str(run_cap), "--stub", "--synthetic"], env={**env_unset, "EASYICU_PI_TOKEN_BUDGET": "100"}, cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)
    assert r1.returncode == 124, r1.stderr
    m1, rec1 = json.loads((run_cap / "meter.json").read_text()), json.loads((run_cap / "work/receipts/run_receipt.json").read_text())
    assert m1["cap_hit"] is True and m1["cap_kind"] == "budget_exhausted" and m1["launch_error"] == "budget_exhausted" and rec1.get("stop_reason") == "budget_exhausted"
    assert m1["usage"]["total_tokens"] == 120 and rec1["tools_called"] == {"pe_idea_register": 1}


@pytest.mark.parametrize("malformed", [b'{"stop_', b"[]", b"\xff"])
def test_completed_first_turn_at_budget_with_bad_receipt(tmp_path, monkeypatch, malformed):
    monkeypatch.setenv("EASYICU_PI_TOKEN_BUDGET", "100")
    monkeypatch.setattr(launch_pi.os, "sched_setaffinity", lambda *_: None)
    monkeypatch.setattr(gateway_pi, "build_rounds", lambda _: [("pe_export_package", {})])
    def complete(gateway, _name, _arguments):
        gateway.stub_rounds.clear()  # The synthetic export is the terminal response.
        receipt = gateway.run / "runtime/receipts/run_receipt.json"
        receipt.parent.mkdir(exist_ok=True)
        receipt.write_bytes(malformed)
        return {"status": "ok", "data": {"analysis_status": "completed"}}

    monkeypatch.setattr(gateway_pi.PiGateway, "dispatch_tool", complete)
    root = tmp_path / "DE1"
    assert launch_pi.run_engine_pi("DE1", root, stub=True, synthetic=True) == 0
    assert "stop_reason" not in json.loads((root / "work/receipts/run_receipt.json").read_bytes())
    meter = json.loads((root / "meter.json").read_bytes())
    assert meter["cap_hit"] is False and meter["usage"]["total_tokens"] == 120
