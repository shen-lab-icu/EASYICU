import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager } from "@earendil-works/pi-coding-agent";

const modelId = process.env.PI_ENGINE_MODEL || "gpt-6-luna", thinkingLevel = process.env.PI_ENGINE_EFFORT || "medium";
const cwd = process.cwd(), agentDir = "/runtime/home/pi";
const BRIDGE_ERR = '{"status":"error","summary":"bridge_unavailable","data":{},"files":[],"guard":"blocked"}';
const callToolBridge = (name, args) => new Promise((resolve) => {
  const payload = JSON.stringify({ name, arguments: args ?? {} });
  const req = http.request({ socketPath: "/bridge/gateway.sock", path: "/tool", method: "POST", headers: { "content-type": "application/json", "content-length": Buffer.byteLength(payload) } }, (res) => {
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
        const body = fs.readFileSync(full, "utf8").trim();
        if (body) sections.push(`# Skill: ${path.relative(rootDir, full)}\n\n${body}`);
      }
    }
  };
  walk(rootDir);
  return sections;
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
  + "Then record the result, rewrite the manuscript and export again.";
const customTools = JSON.parse(fs.readFileSync("/pi_engine/tool_catalog.json", "utf8")).map((e) => ({
  name: e.name, label: e.name, description: e.description || e.name,
  parameters: e.parameters ?? e.inputSchema ?? e.input_schema ?? e.schema ?? { type: "object", properties: {} },
  async execute(_callId, args) {
    const text = await callToolBridge(e.name, args);
    if (e.name === "pe_export_package" && /"status"\s*:\s*"ok"/.test(text)) {
      incomplete = /"analysis_status"\s*:\s*"not_completed"/.test(text);
      exported = !incomplete;
    }
    return { content: [{ type: "text", text }], details: {} };
  },
}));
const settingsManager = SettingsManager.inMemory({ retry: { enabled: false, maxRetries: 0 }, cacheWarming: "off", compaction: { enabled: true } });
const modelRuntime = await ModelRuntime.create({ allowModelNetwork: false });
modelRuntime.registerProvider("s2432", { baseUrl: process.argv[2], apiKey: "local-bridge", api: "openai-responses", models: [{ id: modelId, name: modelId, reasoning: true, input: ["text"], cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, contextWindow: 200_000, maxTokens: 16_384 }] });
const model = modelRuntime.getModel("s2432", modelId);
if (!model) process.exit(78);
const sub = process.env.PI_ENGINE_SUBAGENTS === "1" ? await (await import("./subagents_pi.mjs")).createSubagentConfig({ cwd, agentDir, model, modelRuntime, settingsManager, thinkingLevel, customTools }) : null;
const resourceLoader = new DefaultResourceLoader({ cwd, agentDir, settingsManager, noExtensions: true, noSkills: true, noContextFiles: true, noPromptTemplates: true, noThemes: true, systemPrompt: fs.readFileSync("/pi_engine/system_prompt.md", "utf8"), appendSystemPrompt: [...collectSkillPrompts("/pi_engine/pi_skills"), ...(sub?.appendSystemPrompt ?? [])], ...(sub ? { extensionFactories: sub.extensionFactories, additionalExtensionPaths: sub.additionalExtensionPaths } : {}) });
await resourceLoader.reload();
const { session } = await createAgentSession({ cwd, agentDir, model, modelRuntime, settingsManager, resourceLoader, sessionManager: SessionManager.inMemory(cwd), thinkingLevel, noTools: "builtin", customTools, tools: sub ? sub.toolNames : customTools.map((t) => t.name) });
try {
  let input = fs.readFileSync(0, "utf8");
  for (let nudges = 0; ; nudges++) {
    await session.prompt(input);
    const last = session.messages.at(-1);
    if (last?.role !== "assistant" || ["error", "aborted"].includes(last.stopReason)) { process.exitCode = 1; break; }
    if (exported || nudges >= MAX_NUDGES || Date.now() > deadline) break;
    input = incomplete ? INCOMPLETE_NUDGE : NUDGE;
  }
} finally { session.dispose(); }
