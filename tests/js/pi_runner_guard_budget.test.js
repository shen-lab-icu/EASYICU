const assert = require("node:assert/strict");
const { spawnSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const RUNNER = path.resolve(__dirname, "../../tools/pi_engine/pi_runner.mjs");
const GUARD_HOOK = path.resolve(__dirname, "../../src/easyicu/pi_engine/extensions/guard_hook.ts");
const TMP_BASE = process.env.TMPDIR || path.resolve(__dirname, "../../.tmp_test");

const fakeSession = `
  export class DefaultResourceLoader { constructor(options) { this.paths = options.additionalExtensionPaths ?? []; } async reload() {} getExtensions() { return { extensions: this.paths.map(resolvedPath => ({ resolvedPath, handlers: new Map([["tool_call", []]]), tools: new Map() })) }; } }
  export const SettingsManager = { inMemory: () => ({}) };
  export const SessionManager = { inMemory: () => ({}) };
  export const ModelRuntime = { create: async () => ({ registerProvider() {}, getModel: () => ({}) }) };
  export async function createAgentSession() {
    const messages = []; let prompts = 0;
    return { session: {
      messages,
    agent: { streamFunction() {} },
      getSessionStats() { return { tokens: { total: prompts * 120 } }; },
      async prompt() { prompts += 1; messages.push(process.env.EASYICU_PI_TOKEN_BUDGET === "200" && prompts === 2 ? { role: "assistant", stopReason: "error", errorMessage: "429 budget_exhausted" } : { role: "assistant", stopReason: "stop", usage: { input: 100, output: 20, totalTokens: 120 } }); },
      dispose() { process.stdout.write(String(prompts)); },
    } };
  }`;
const fakeFs = `
  import fs from "node:fs";
  export default { ...fs, readFileSync(t, ...o) {
    if (t === "/pi_engine/tool_catalog.json") return JSON.stringify([{ name: "pe_data_sources", parameters: {} }]);
    if (t === "/pi_engine/system_prompt.md") return "Synthetic session.";
    return fs.readFileSync(t, ...o);
  } };`;
const HOOK = "data:text/javascript," + encodeURIComponent(`import { registerHooks } from "node:module";
  const s = ${JSON.stringify({ "@earendil-works/pi-coding-agent": fakeSession, "node:fs": fakeFs })};
  registerHooks({ resolve(id, ctx, next) {
    if (ctx.parentURL?.endsWith("/pi_runner.mjs") && s[id]) return { url: "data:text/javascript," + encodeURIComponent(s[id]), shortCircuit: true };
    return next(id, ctx);
  } });`);

function runRunner(extraEnv) {
  const env = { ...process.env, EASYICU_PI_SUBAGENT_EXTENSIONS: "", EASYICU_PI_TOOL_CATALOG: "/pi_engine/tool_catalog.json", PI_ENGINE_MAX_NUDGES: "4", ...extraEnv };
  if (extraEnv.EASYICU_PI_TOKEN_BUDGET === undefined) delete env.EASYICU_PI_TOKEN_BUDGET;
  return spawnSync(process.execPath, ["--import", HOOK, RUNNER], { encoding: "utf8", input: "Synthetic session.", env });
}

test("#149 subagent config without guard hook fails closed and with guard hook passes", () => {
  const code = `import assert from "node:assert/strict";
    import { buildSubagentLoaderConfig } from ${JSON.stringify("file://" + RUNNER)};
    assert.equal(buildSubagentLoaderConfig({ PI_ENGINE_SUBAGENTS: "0" }), null);
    assert.throws(() => buildSubagentLoaderConfig({ PI_ENGINE_SUBAGENTS: "1" }), /guard_hook/i);
    assert.throws(() => buildSubagentLoaderConfig({ PI_ENGINE_SUBAGENTS: "1", EASYICU_PI_GUARD_HOOK: "" }), /guard_hook/i);
    assert.throws(() => buildSubagentLoaderConfig({ PI_ENGINE_SUBAGENTS: "1", EASYICU_PI_GUARD_HOOK: "/nonexistent/guard_hook.ts" }), /guard_hook/i);
    const ok = buildSubagentLoaderConfig({ PI_ENGINE_SUBAGENTS: "1", EASYICU_PI_GUARD_HOOK: ${JSON.stringify(GUARD_HOOK)} });
    assert.equal(ok.additionalExtensionPaths[0], ${JSON.stringify(GUARD_HOOK)});`;
  const res = spawnSync(process.execPath, ["--import", HOOK, "--input-type=module", "-e", code], { encoding: "utf8" });
  assert.equal(res.status, 0, res.stderr || res.stdout);
});

test("#150 token budget stops loop and records budget_exhausted; unset is unchanged", () => {
  const dir = fs.mkdtempSync(path.join(TMP_BASE, "pi_budget_"));
  try {
    const rUnset = path.join(dir, "unset_receipt.json");
    const unset = runRunner({ EASYICU_RUN_RECEIPT_PATH: rUnset });
    assert.equal(unset.status, 0, unset.stderr);
    assert.equal(unset.stdout, "5");
    assert.equal(unset.stderr, "");
    assert.equal(fs.existsSync(rUnset), false);
    for (const value of ["1e6", "100k", "100,000", ""]) {
      const bad = runRunner({ EASYICU_PI_TOKEN_BUDGET: value });
      assert.ok(bad.status && /Invalid EASYICU_PI_TOKEN_BUDGET/.test(bad.stderr));
    }
    const rCap = path.join(dir, "cap_receipt.json");
    const capped = runRunner({ EASYICU_PI_TOKEN_BUDGET: "200", EASYICU_RUN_RECEIPT_PATH: rCap });
    assert.equal(capped.status, 0, capped.stderr);
    assert.equal(capped.stdout, "2");
    assert.equal(JSON.parse(fs.readFileSync(rCap, "utf8")).stop_reason, "budget_exhausted");
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});
test("Codex --respond enforces the output bound with provider retries disabled", () => {
  const bridge = path.resolve(__dirname, "../../tools/pi_engine/codex_bridge.mjs");
  const env = { ...process.env, PI_ENGINE_NODE_MODULES: __dirname, HTTPS_PROXY: "", https_proxy: "", HTTP_PROXY: "", http_proxy: "" };
  const runtime = `export const ModelRuntime = { create: async () => ({
    getAvailable: async () => [{ id: "synthetic", compat: { supportsMaxOutputTokens: false }, ...JSON.parse(process.env.BRIDGE_MODEL) }],
    completeSimple: async (_, __, options) => ({ usage: { input: options.maxTokens, output: options.maxRetries, cacheRead: 3, cacheWrite: 2 }, stopReason: options.transport === "sse" ? "stop" : "error" })
  }) };`;
  const hook = `import { registerHooks } from "node:module"; registerHooks({ resolve(id, ctx, next) {
    return id.endsWith("/pi-coding-agent/dist/index.js") ? { url: ${JSON.stringify("data:text/javascript," + encodeURIComponent(runtime))}, shortCircuit: true } : next(id, ctx); } });`;
  for (const [model, status] of [[{ maxTokens: 512 }, 0], [{ maxTokens: 513 }, 2], [{}, 2], [{ maxTokens: null }, 2]]) {
    const result = spawnSync(process.execPath, ["--import", "data:text/javascript," + encodeURIComponent(hook), bridge, "--respond", "synthetic"], { env: { ...env, BRIDGE_MODEL: JSON.stringify(model) }, input: '{"max_output_tokens":512}', encoding: "utf8" });
    assert.equal(result.status, status, result.stderr);
    if (status === 0) {
      const completed = result.stdout.split("\n")
        .filter(line => line.startsWith("data: "))
        .map(line => JSON.parse(line.slice(6)))
        .find(event => event.type === "response.completed");
      assert.deepEqual(completed.response.usage, {
        input_tokens: 517,
        input_tokens_details: { uncached_tokens: 512, cached_tokens: 3, cache_write_tokens: 2 },
        output_tokens: 0,
        output_tokens_details: { reasoning_tokens: 0 },
      });
    }
  }
});
