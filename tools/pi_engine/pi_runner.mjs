import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import {
  createAgentSession,
  DefaultResourceLoader,
  ModelRuntime,
  SessionManager,
  SettingsManager,
} from "@earendil-works/pi-coding-agent";

const modelId = process.env.PI_ENGINE_MODEL || "gpt-6-luna";
const thinkingLevel = process.env.PI_ENGINE_EFFORT || "medium";
const cwd = process.cwd();
const agentDir = "/runtime/home/pi";

function callToolBridge(name, args) {
  return new Promise((resolve) => {
    const payload = JSON.stringify({ name, arguments: args ?? {} });
    const request = http.request(
      {
        socketPath: "/bridge/gateway.sock",
        path: "/tool",
        method: "POST",
        headers: {
          "content-type": "application/json",
          "content-length": Buffer.byteLength(payload),
        },
      },
      (response) => {
        const chunks = [];
        response.on("data", (chunk) => chunks.push(chunk));
        response.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
        response.on("error", () =>
          resolve('{"status":"error","summary":"bridge_unavailable","data":{},"files":[],"guard":"blocked"}'),
        );
      },
    );
    request.on("error", () =>
      resolve('{"status":"error","summary":"bridge_unavailable","data":{},"files":[],"guard":"blocked"}'),
    );
    request.end(payload);
  });
}

function collectSkillPrompts(rootDir) {
  const sections = [];
  if (!fs.existsSync(rootDir)) {
    return sections;
  }
  function walk(dir) {
    const entries = fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
    for (const entry of entries) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full);
      } else if (entry.isFile() && entry.name.endsWith(".md")) {
        const rel = path.relative(rootDir, full);
        const body = fs.readFileSync(full, "utf8").trim();
        if (body) {
          sections.push(`# Skill: ${rel}\n\n${body}`);
        }
      }
    }
  }
  walk(rootDir);
  return sections;
}

const catalog = JSON.parse(fs.readFileSync("/pi_engine/tool_catalog.json", "utf8"));
const customTools = catalog.map((entry) => {
  const schema =
    entry.parameters ?? entry.inputSchema ?? entry.input_schema ?? entry.schema ?? { type: "object", properties: {} };
  return {
    name: entry.name,
    label: entry.name,
    description: entry.description || entry.name,
    parameters: schema,
    async execute(_callId, args) {
      return {
        content: [{ type: "text", text: await callToolBridge(entry.name, args) }],
        details: {},
      };
    },
  };
});

const systemPrompt = fs.readFileSync("/pi_engine/system_prompt.md", "utf8");
const appendSystemPrompt = collectSkillPrompts("/pi_engine/pi_skills");

const settingsManager = SettingsManager.inMemory({
  retry: { enabled: false, maxRetries: 0 },
  cacheWarming: "off",
  compaction: { enabled: true },
});

const resourceLoader = new DefaultResourceLoader({
  cwd,
  agentDir,
  settingsManager,
  noExtensions: true,
  noSkills: true,
  noContextFiles: true,
  noPromptTemplates: true,
  noThemes: true,
  systemPrompt,
  appendSystemPrompt,
});
await resourceLoader.reload();

const modelRuntime = await ModelRuntime.create({ allowModelNetwork: false });
modelRuntime.registerProvider("s2432", {
  baseUrl: process.argv[2],
  apiKey: "local-bridge",
  api: "openai-responses",
  models: [
    {
      id: modelId,
      name: modelId,
      reasoning: true,
      input: ["text"],
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow: 200_000,
      maxTokens: 16_384,
    },
  ],
});

const model = modelRuntime.getModel("s2432", modelId);
if (!model) {
  process.exit(78);
}

const { session } = await createAgentSession({
  cwd,
  agentDir,
  model,
  modelRuntime,
  settingsManager,
  resourceLoader,
  sessionManager: SessionManager.inMemory(cwd),
  thinkingLevel,
  noTools: "builtin",
  customTools,
  tools: customTools.map((tool) => tool.name),
});

try {
  await session.prompt(fs.readFileSync(0, "utf8"));
  const last = session.messages.at(-1);
  if (last?.role !== "assistant" || ["error", "aborted"].includes(last.stopReason)) {
    process.exitCode = 1;
  }
} finally {
  session.dispose();
}
