import { createHash } from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager } from "@earendil-works/pi-coding-agent";

const HERE_FILE = fileURLToPath(import.meta.url);
const modelId = process.env.PI_ENGINE_MODEL || "gpt-6-luna", thinkingLevel = process.env.PI_ENGINE_EFFORT || "medium";
const cwd = process.cwd(), agentDir = "/runtime/home/pi";
const BRIDGE_ERR = '{"status":"error","summary":"bridge_unavailable","data":{},"files":[],"guard":"blocked"}';
delete process.env.EASYICU_PI_PLAN_DIGEST;
const planAuthority = Symbol.for("easyicu.pi.planDigest"), frozenPlans = new Set();
function bindFrozenPlan(text) {
  let result;
  try { result = JSON.parse(text); } catch { return text; }
  const { sha256: frozen, plan_binding: binding } = result?.data ?? {};
  if (!binding) return text;
  delete result.data.plan_binding;
  const sources = binding[1];
  const hasDatabase = Array.isArray(sources) && sources.some(row => Array.isArray(row) && row[0] === "database" && typeof row[1] === "string" && row[1].trim());
  if (result?.status !== "ok" || !["passed", "redacted"].includes(result.guard) || !binding[0] || !hasDatabase || typeof frozen !== "string" || !/^[0-9a-f]{64}$/.test(frozen)) return JSON.stringify(result);
  const digest = createHash("sha256").update(JSON.stringify([binding[0], sources, frozen])).digest("hex");
  // Retrying an older immutable freeze must leave the current plan in force.
  if (!frozenPlans.has(digest)) Reflect.set(globalThis, planAuthority, digest);
  frozenPlans.add(digest);
  if (digest === Reflect.get(globalThis, planAuthority)) result.data.plan_digest = digest;
  return JSON.stringify(result);
}
// X213: the runner maps the user's request to deliverable keys host-side; only {include, exclude} keys reach confirm_points.ts.
const DELIVERABLE_WORDS = [
  ["article_preview", /\b(?:manuscript|paper|markdown)\b|论文|手稿|稿件/i],
  ["manuscript_pdf", /(?<![a-z])pdf(?![a-z])/i],
  ["result_tables", /\btables?\b|表格|结果表/i],
  ["figures", /\b(?:figures?|plots?|charts?)\b|(?<![意试企地构])图/i],
  ["references", /\breferences\b|\breference list\b|\bbibliography\b|\bbib(?:tex)?\b|参考文献|文献列表/i],
];
const DELIVERY_CUE = /\b(?:write|draft|prepare|produce|provide|deliver(?:ables?)?|generate|give|export|include|output|want|need|render|create|make)\b|撰写|写成|写一篇|提供|生成|给出|给我|输出|导出|交付|包括|包含|需要|想要|只要|请|制作|绘制/i;
// A negation excludes an item only when the words between them are verbs, articles, connectors or other items.
const GAP = String.raw`(?:\s|[、/&]|\b(?:a|an|the|any|me|to|want|need|include|provide|generate|give|export|deliver|produce|make|write|or|and|nor|pdf|tables?|figures?|plots?|charts?|manuscript|paper|markdown|references|bibtex|bibliography)\b|提供|生成|输出|给我?|导出|交付|包括|包含|制作|做|写|要|和|或|及|与|表格|图|论文|手稿|参考文献)*`;
const NEGATED = new RegExp(String.raw`(?:\b(?:no|not|without|except|exclude|excluding|skip|omit)\b|n't|不要|不需要|无需|不用|不必|别|勿|不含|不包括)${GAP}$`, "i");
export function requestedDeliverables(text) {
  const include = new Set(), exclude = new Set();
  for (const sentence of String(text ?? "").split("\n\nEngine=pi workspace rules:")[0].split(/[;；。!?！？\n]+|\.(?=\s|$)/)) {
    for (const [key, words] of DELIVERABLE_WORDS) {
      const hit = words.exec(sentence);
      if (hit && NEGATED.test(sentence.slice(0, hit.index))) exclude.add(key);
      else if (hit && DELIVERY_CUE.test(sentence)) include.add(key);
    }
  }
  for (const key of exclude) include.delete(key);
  return include.size || exclude.size ? Object.freeze({ include: [...include], exclude: [...exclude] }) : undefined;
}
const callToolBridge = (name, args) => new Promise((resolve) => {
  const payload = JSON.stringify({ name, arguments: args ?? {} });
  const req = http.request({ socketPath: process.env.EASYICU_PI_GATEWAY_SOCK || "/bridge/gateway.sock", path: "/tool", method: "POST", headers: { "content-type": "application/json", "content-length": Buffer.byteLength(payload) } }, (res) => {
    const chunks = [];
    res.on("data", (c) => chunks.push(c));
    res.on("end", () => {
      const text = Buffer.concat(chunks).toString("utf8");
      resolve(name === "pe_spec_freeze" ? bindFrozenPlan(text) : text);
    });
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
function resolveGuardHookPath(env) {
  const guardPath = path.resolve(env.EASYICU_PI_GUARD_HOOK?.trim() ?? "/pi_engine/extensions/guard_hook.ts");
  try {
    if (fs.statSync(guardPath).isFile() && createHash("sha256").update(fs.readFileSync(guardPath)).digest("hex") === "6c1881d5d6168db319e7aec0277950e1de4bdefcd6fa01d7ab0f92e36764c2d6") return guardPath;
  } catch { /* Unreadable hooks cannot authorize dispatch. */ }
  throw new Error("Subagent guard_hook missing or unverified");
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
    // Freeze authority belongs to the research session that performs confirmation.
    if (e.name === "pe_spec_freeze") continue;
    pi.registerTool({
      name: e.name, label: e.name, description: e.description || e.name,
      parameters: e.parameters ?? e.inputSchema ?? e.input_schema ?? e.schema ?? { type: "object", properties: {} },
      async execute(_callId, args) { return { content: [{ type: "text", text: await callToolBridge(e.name, args) }], details: {} }; },
    });
  }
}
function parseTokenBudget() {
  const raw = process.env.EASYICU_PI_TOKEN_BUDGET;
  if (raw === undefined) return null;
  const budget = Number(raw);
  if (/\D/.test(raw) || !Number.isSafeInteger(budget) || budget <= 0) throw new Error("Invalid EASYICU_PI_TOKEN_BUDGET");
  return budget;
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
  const tokenBudget = parseTokenBudget();
  let freezing = Promise.resolve();
  const customTools = JSON.parse(fs.readFileSync(process.env.EASYICU_PI_TOOL_CATALOG || "/pi_engine/tool_catalog.json", "utf8")).map((e) => ({
    name: e.name, label: e.name, description: e.description || e.name,
    parameters: e.parameters ?? e.inputSchema ?? e.input_schema ?? e.schema ?? { type: "object", properties: {} },
    async execute(_callId, args) {
      const invoke = () => callToolBridge(e.name, args);
      const text = await (e.name === "pe_spec_freeze" ? (freezing = freezing.then(invoke, invoke)) : invoke());
    if (e.name === "pe_export_package") {
      let result;
      try {
        result = JSON.parse(text);
      } catch {
        result = {};
      }
      if (result?.status === "ok") {
        exported ||= ["completed", "completed_not_estimable"].includes(result.data?.analysis_status);
        incomplete = !exported;
      }
    }
      return { content: [{ type: "text", text }], details: {} };
    },
  }));
  const settingsManager = SettingsManager.inMemory({ retry: { enabled: false, maxRetries: 0 }, cacheWarming: "off", compaction: { enabled: tokenBudget === null } });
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
  if (sub && !resourceLoader.getExtensions().extensions.some((ext) => ext.resolvedPath === sub.additionalExtensionPaths[0] && ext.handlers.has("tool_call"))) throw new Error("Subagent guard hook did not register");
  const extTools = resourceLoader.getExtensions().extensions.flatMap((e) => [...(e.tools?.keys() ?? [])]);
  const { session } = await createAgentSession({ cwd, agentDir, model, modelRuntime, settingsManager, resourceLoader, sessionManager: SessionManager.inMemory(cwd), thinkingLevel, noTools: "builtin", customTools: customTools.filter((t) => !extTools.includes(t.name)), tools: [...new Set([...customTools.map((t) => t.name), ...extTools])] });
  try {
    let input = fs.readFileSync(0, "utf8");
    Reflect.set(globalThis, Symbol.for("easyicu.pi.requestedDeliverables"), requestedDeliverables(input));
    for (let nudges = 0; ; nudges++) {
      await session.prompt(input);
      if (exported) break;
      const last = session.messages.at(-1);
      if (last?.stopReason === "error" && /\bbudget_exhausted\b/.test(last.errorMessage ?? "")) { recordStopReason("budget_exhausted"); break; }
      if (last?.role !== "assistant" || ["error", "aborted"].includes(last.stopReason)) { process.exitCode = 1; break; }
      if (nudges >= MAX_NUDGES || Date.now() > deadline) { if (Date.now() > deadline) recordStopReason("wall_clock"); break; }
      input = incomplete ? INCOMPLETE_NUDGE : NUDGE;
    }
  } finally { session.dispose(); }
}
