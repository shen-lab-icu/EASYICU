import pytest

from tests.pi_engine import test_w3_subagents as w3


@pytest.mark.parametrize("kind", "exit error timeout abort spawn corrupt".split())
def test_subagent_tool_text(tmp_path, kind):
    env, _, _ = w3._base_env(tmp_path, tmp_path / "child.mjs")
    env["EASYICU_PI_RUN_PIDS_FILE"] = str(tmp_path / "pids.jsonl")
    args = [str(w3._pi_node_modules()), str(w3.SUBAGENT_EXT), str(tmp_path), kind]
    program = r"""
import assert from "node:assert/strict";
import { writeFileSync } from "node:fs";
const [mods, ext, cwd, kind] = process.argv.slice(1);
const { loadExtensions } = await import(mods + "/@earendil-works/pi-coding-agent/dist/core/extensions/loader.js");
const marker = "SaffronDiagnosticError row_val=42.781943 path=/private/mimic/stay_998877.parquet";
const message = { role: "assistant", content: [{ type: "text", text: marker }],
  usage: { cost: { total: 0 } }, stopReason: kind === "error" ? "error" : "stop", errorMessage: marker };
const line = JSON.stringify({ type: "message_end", message }) + (kind === "corrupt" ? "\n{" : "");
const waiting = kind === "timeout" || kind === "abort";
writeFileSync(process.env.EASYICU_PI_CLI, `console.error(${JSON.stringify(marker)}); console.log(${JSON.stringify(line)});
  ${waiting ? "setInterval(() => {}, 1000)" : kind === "exit" ? "process.exitCode = 1" : ""}`);
const { extensions: [extension] } = await loadExtensions([ext], cwd);
const controller = new AbortController(), tool = extension.tools.get("subagent").definition;
const result = await tool.execute("probe", { agent: "analyst", task: "probe", cwd: kind === "spawn" ? "missing" : cwd },
  controller.signal, (update) => { if (waiting && update.details.results[0].messages.length) AbortSignal.timeout(1).addEventListener("abort",
    ({ target }) => controller.abort(kind === "timeout" ? target.reason : undefined), { once: true }); }, { cwd, hasUI: false });
const codes = { timeout: "timeout", abort: "aborted", spawn: "spawn_failed", corrupt: "malformed_output" };
assert.equal(result.content[0].text, `[subagent_${codes[kind] ?? "failed"}] Subagent ${waiting ? "aborted" : "failed"}`);
assert.ok(result.details.isError);
"""
    node = str(w3.sandbox_pi.node_binary())
    w3.run_node(node, program, *args, module=True, env=env, timeout=30, check=True)
