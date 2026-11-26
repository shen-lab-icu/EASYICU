import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager } from "@earendil-works/pi-coding-agent";

const HERE_FILE = fileURLToPath(import.meta.url);
const modelId = process.env.PI_ENGINE_MODEL || "gpt-6-luna", thinkingLevel = process.env.PI_ENGINE_EFFORT || "medium";
const cwd = process.cwd(), agentDir = "/runtime/home/pi";
const BRIDGE_ERR = '{"status":"error","summary":"bridge_unavailable","data":{},"files":[],"guard":"blocked"}';
const callToolBridge = (name, args) => new Promise((resolve) => {
  const payload = JSON.stringify({ name, arguments: args ?? {} });
  const req = http.request({ socketPath: process.env.EASYICU_PI_GATEWAY_SOCK || "/bridge/gateway.sock", path: "/tool", method: "POST", headers: { "content-type": "application/json", "content-length": Buffer.byteLength(payload) } }, (res) => {
    const chunks = [];
    res.on("data", (c) => chunks.push(c));
    res.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    res.on("error", () => resolve(BRIDGE_ERR));
  });
  req.on("error", () => resolve(BRIDGE_ERR));
  req.end(payload);
});
function collectSkillPrompts(rootDir) {
  const sections = [];
  if (!fs.existsSync(rootDir)) return sections;
  const walk = (dir) => {
    for (const e of fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
      const full = path.join(dir, e.name);
      if (e.isDirectory()) walk(full);
      else if (e.isFile() && e.name.endsWith(".md")) {
        const body = fs.readFileSync(full, "utf8").replace(/^---\r?\n(?:.*\r?\n)*?---(?:\r?\n|$)/, "").trim();
        if (body) sections.push(`# Skill: ${path.relative(rootDir, full)}\n\n${body}`);
      }
    }
  };
  walk(rootDir);
  return sections;
}
function matchRoleTools(entries, rawPatterns) {
  if (!rawPatterns) return entries;
  const rx = rawPatterns.split(",").map((p) => p.trim()).filter((p) => p.startsWith("pe_")).map((p) => new RegExp(`^${p.replace(/[.+^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*")}$`));
  return rx.length ? entries.filter((e) => rx.some((r) => r.test(e.name))) : [];
}
export function resolveGuardHookPath(env = process.env, fallback = "/pi_engine/extensions/guard_hook.ts") {
  const explicit = Object.prototype.hasOwnProperty.call(env, "EASYICU_PI_GUARD_HOOK");
  const guardPath = explicit ? String(env.EASYICU_PI_GUARD_HOOK ?? "").trim() : fallback;
  if (!guardPath || !fs.existsSync(guardPath) || !fs.statSync(guardPath).isFile()) {
    throw new Error(`subagent_guard_hook_missing: ${guardPath || "EASYICU_PI_GUARD_HOOK unset"}`);
  }
  return guardPath;
}
export function buildSubagentLoaderConfig(env = process.env) {
  if (!/^(1|true)$/i.test(String(env.PI_ENGINE_SUBAGENTS ?? "").trim())) return null;
  const guardPath = resolveGuardHookPath(env);
  const workflowPath = env.EASYICU_PI_WORKFLOW_PROMPT || "/pi_engine/prompts/research_workflow.md";
  const workflowText = fs.existsSync(workflowPath) ? fs.readFileSync(workflowPath, "utf8").trim() : "";
  return {
    additionalExtensionPaths: [guardPath, env.EASYICU_PI_SUBAGENT_EXT || "/pi_engine/extensions/subagent/index.ts", ...(fs.existsSync(env.EASYICU_PI_CONFIRM_EXT || "/pi_engine/extensions/confirm_points.ts") ? [env.EASYICU_PI_CONFIRM_EXT || "/pi_engine/extensions/confirm_points.ts"] : [])],
    appendSystemPrompt: workflowText ? [`# Workflow\n\n${workflowText}`] : [],
  };
}
const providerModelSpec = () => ({ id: modelId, name: modelId, reasoning: true, input: ["text"], cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, contextWindow: 200_000, maxTokens: 16_384 });
// Extension entrypoint for spawned subagent pi CLI processes inside the sandbox.
export default function registerBridgeExtension(pi) {
  if (process.env.PI_ENGINE_BASE_URL) {
    pi.registerProvider("s2432", { baseUrl: process.env.PI_ENGINE_BASE_URL, apiKey: "local-bridge", api: "openai-responses", models: [providerModelSpec()] });
  }
  const catalogPath = process.env.EASYICU_PI_TOOL_CATALOG || "/pi_engine/tool_catalog.json";
  if (!fs.existsSync(catalogPath)) return;
  for (const e of matchRoleTools(JSON.parse(fs.readFileSync(catalogPath, "utf8")), process.env.EASYICU_PI_SUBAGENT_TOOLS)) {
    pi.registerTool({
      name: e.name, label: e.name, description: e.description || e.name,
      parameters: e.parameters ?? e.inputSchema ?? e.input_schema ?? e.schema ?? { type: "object", properties: {} },
      async execute(_callId, args) { return { content: [{ type: "text", text: await callToolBridge(e.name, args) }], details: {} }; },
    });
  }
}
// Thin equivalent of ShellBudgetGuard token budget (src/easyicu/webserver/pi_copilot/node_app/src/shell-budget.mjs:44,:66,:226; main.mjs:38,:1510).
export function parseTokenBudget(env = process.env) {
  const parsed = Number.parseInt(String(env.EASYICU_PI_TOKEN_BUDGET ?? "").trim(), 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : null;
}
export function sessionConsumedTokens(session) {
  const total = session?.getSessionStats?.()?.tokens?.total;
  if (Number.isFinite(total) && total >= 0) return total;
  return (session?.messages ?? []).reduce((s, m) => s + (m?.role === "assistant" && Number.isFinite(m.usage?.totalTokens) ? m.usage.totalTokens : 0), 0);
}
function recordStopReason(reason, env = process.env) {
  const p = env.EASYICU_RUN_RECEIPT_PATH || (fs.existsSync("/runtime") ? "/runtime/receipts/run_receipt.json" : "");
  if (!p) return;
  fs.mkdirSync(path.dirname(p), { recursive: true });
  let data = {};
  try { data = JSON.parse(fs.readFileSync(p, "utf8")) || {}; } catch {}
  const tmp = `${p}.tmp.${process.pid}`;
  fs.writeFileSync(tmp, `${JSON.stringify({ ...data, stop_reason: reason }, null, 2)}\n`, "utf8");
  fs.renameSync(tmp, p);
}
// A text-only turn ends pi's prompt(); the study is finished only once pe_export_package succeeds
// with a completed analysis. An export marked not completed is honest, but while budget remains it is not an end.
let exported = false;
let incomplete = false;
const MAX_NUDGES = Number(process.env.PI_ENGINE_MAX_NUDGES || 8);
const deadline = Date.now() + Number(process.env.PI_ENGINE_WALL_S || 1800) * 1000;
const NUDGE = "The study is not finished: pe_export_package has not succeeded yet. Continue with the pe_* tools now. "
  + "A failed or privacy-blocked tool result is feedback: change the request and carry on. "
  + "Finish with pe_results_record, pe_results_write_manuscript and pe_export_package.";
const INCOMPLETE_NUDGE = "The exported package records the analysis as not completed. Time remains, so recover now: "
  + "read the error data of the failed tool results, correct the request, or compute the estimate with pe_sandbox_run_python. "
  + "If the bibliography is empty, find supporting sources with pe_literature_search and record their citation_keys. "
  + "Then record the result, rewrite the manuscript and export again. For each id in endpoints.open or endpoints.substituted, estimate it or record it not_estimable with a reason code.";
if (process.argv[1] && path.resolve(process.argv[1]) === HERE_FILE) {
  const customTools = JSON.parse(fs.readFileSync(process.env.EASYICU_PI_TOOL_CATALOG || "/pi_engine/tool_catalog.json", "utf8")).map((e) => ({
    name: e.name, label: e.name, description: e.description || e.name,
    parameters: e.parameters ?? e.inputSchema ?? e.input_schema ?? e.schema ?? { type: "object", properties: {} },
    async execute(_callId, args) {
      const text = await callToolBridge(e.name, args);
    if (e.name === "pe_export_package") {
      let result;
      try {
        result = JSON.parse(text);
      } catch {
        result = {};
      }
      if (result?.status === "ok") {
        exported = ["completed", "completed_not_estimable"].includes(result.data?.analysis_status);
        incomplete = !exported;
      }
    }
      return { content: [{ type: "text", text }], details: {} };
    },
  }));
  const settingsManager = SettingsManager.inMemory({ retry: { enabled: false, maxRetries: 0 }, cacheWarming: "off", compaction: { enabled: true } });
  const modelRuntime = await ModelRuntime.create({ allowModelNetwork: false });
  modelRuntime.registerProvider("s2432", { baseUrl: process.argv[2], apiKey: "local-bridge", api: "openai-responses", models: [providerModelSpec()] });
  const model = modelRuntime.getModel("s2432", modelId);
  if (!model) process.exit(78);
  const sub = buildSubagentLoaderConfig();
  if (sub) {
    process.env.PI_ENGINE_BASE_URL = process.argv[2];
    const exts = (process.env.EASYICU_PI_SUBAGENT_EXTENSIONS || "").split(path.delimiter).filter(Boolean);
    for (const ext of [sub.additionalExtensionPaths[0], HERE_FILE]) if (!exts.includes(ext)) exts.push(ext);
    process.env.EASYICU_PI_SUBAGENT_EXTENSIONS = exts.join(path.delimiter);
  }
  const questionnaireEnabled = customTools.some(t => t.name === "questionnaire");
  const extPaths = [...new Set([...(sub?.additionalExtensionPaths ?? []), ...(questionnaireEnabled && fs.existsSync(process.env.EASYICU_PI_CONFIRM_EXT || "/pi_engine/extensions/confirm_points.ts") ? [process.env.EASYICU_PI_CONFIRM_EXT || "/pi_engine/extensions/confirm_points.ts"] : [])])];
  const resourceLoader = new DefaultResourceLoader({ cwd, agentDir, settingsManager, noExtensions: true, noSkills: true, noContextFiles: true, noPromptTemplates: true, noThemes: true, systemPrompt: fs.readFileSync("/pi_engine/system_prompt.md", "utf8"), appendSystemPrompt: [...collectSkillPrompts("/pi_engine/pi_skills"), ...(sub?.appendSystemPrompt ?? [])], ...(extPaths.length ? { additionalExtensionPaths: extPaths } : {}) });
  await resourceLoader.reload();
  const extTools = resourceLoader.getExtensions().extensions.flatMap((e) => [...(e.tools?.keys() ?? [])]);
  const { session } = await createAgentSession({ cwd, agentDir, model, modelRuntime, settingsManager, resourceLoader, sessionManager: SessionManager.inMemory(cwd), thinkingLevel, noTools: "builtin", customTools: customTools.filter((t) => !extTools.includes(t.name)), tools: [...new Set([...customTools.map((t) => t.name), ...extTools])] });
  try {
    const tokenBudget = parseTokenBudget();
    let input = fs.readFileSync(0, "utf8");
    for (let nudges = 0; ; nudges++) {
      await session.prompt(input);
      const last = session.messages.at(-1);
      if (last?.role !== "assistant" || ["error", "aborted"].includes(last.stopReason)) { process.exitCode = 1; break; }
      if (tokenBudget !== null && sessionConsumedTokens(session) > tokenBudget) { recordStopReason("budget_exhausted"); break; }
      if (exported || nudges >= MAX_NUDGES || Date.now() > deadline) { if (Date.now() > deadline) recordStopReason("wall_clock"); break; }
      input = incomplete ? INCOMPLETE_NUDGE : NUDGE;
    }
  } finally { session.dispose(); }
}
