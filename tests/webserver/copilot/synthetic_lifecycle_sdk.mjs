// Substitute only SDK imports. The sidecar and its stdin transport run unchanged.
import { randomUUID } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { register } from "node:module";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
if (process.env.POLICY_TEST_SDK_PRELOAD === "1") {
  delete process.env.POLICY_TEST_SDK_PRELOAD;
  const clock = join(process.env.EASYICU_PI_SESSION_DIR, "lease-clock");
  const now = performance.now.bind(performance);
  Object.defineProperty(performance, "now", { value: () => now() + (existsSync(clock) ? Number(readFileSync(clock, "utf8")) : 0) });
  register(import.meta.url);
}
const extensionLoader = new URL("./core/extensions/loader.js", import.meta.url).href;
export function resolve(specifier, context, next) {
  if (specifier === extensionLoader || ["@earendil-works/pi-ai", "@earendil-works/pi-coding-agent", "typebox", "typebox/value"].includes(specifier)) {
    return { shortCircuit: true, url: import.meta.url };
  }
  return next(specifier, context);
}
export const loadExtensions = async () => ({ extensions: [] });
export class InMemoryCredentialStore {}
const unused = () => {};
export const Type = new Proxy({ Unsafe: schema => schema }, { get: (target, name) => target[name] ?? unused });
export const Check = () => true;
export const defineTool = tool => tool;
export { unused as createExtensionRuntime, unused as discoverAndLoadExtensions,
  unused as lazyStream, unused as createAssistantMessageEventStream };
export const SettingsManager = { inMemory: () => ({}) };
export const sessionEntryToContextMessages = entry => [entry.message];
export const SessionManager = { open: file => {
  const rows = readFileSync(file, "utf8").trim().split("\n").filter(Boolean).map(line => JSON.parse(line));
  const header = rows.shift() ?? { type: "session", id: randomUUID() };
  const messages = rows.map(row => row.message);
  const entries = () => messages.map((message, index) => ({
    type: "message", id: String(index), parentId: index ? String(index - 1) : null, message,
  }));
  const persist = () => writeFileSync(file, [header, ...entries()].map(row => JSON.stringify(row)).join("\n") + "\n");
  if (!rows.length) persist();
  return { file, sessionId: header.id, messages, persist, buildContextEntries: entries, getBranch: entries, getEntries: entries, appendCustomEntry() {} };
} };
export const ModelRuntime = { create: async () => ({
  getModel: (provider, id) => ({ provider, id }), setRuntimeApiKey() {},
}) };
export async function createAgentSession({ model, sessionManager: manager, tools, customTools }) {
  let emit;
  const signal = name => join(process.env.EASYICU_PI_SESSION_DIR, name);
  if (model.id === "delayed") {
    writeFileSync(signal("sdk-entered"), "");
    for (let attempt = 0; !existsSync(signal("sdk-release")) && attempt < 500; attempt++) await delay(10);
  }
  return { session: {
    model, sessionId: manager.sessionId, messages: manager.messages, sessionFile: manager.file, agent: {},
    getSessionStats: () => ({ tokens: { total: 0 }, assistantMessages: 0 }),
    getActiveToolNames: () => tools, setActiveToolsByName() {},
    subscribe: callback => { emit = callback; return () => {}; }, dispose() {},
    async prompt(text) {
      if (model.id.startsWith("opaque-")) {
        const tool = customTools.find(tool => tool.name === "easyicu_inspect_context");
        const calls = [...model.id.slice("opaque-".length)].map(suffix => ({
          toolCallId: "x".repeat(160) + suffix, toolName: tool.name,
        }));
        for (const event of calls) emit({ type: "tool_execution_start", ...event });
        for (const event of calls.reverse()) {
          emit({ type: "tool_execution_update", ...event });
          const result = await tool.execute(event.toolCallId, {});
          if (result.isError) throw new Error(result.details.code);
          emit({ type: "tool_execution_end", ...event, result });
          this.messages.push({ role: "toolResult", ...event, ...result });
        }
      }
      if (model.id === "delayed") {
        const tool = customTools.find(tool => tool.name === "easyicu_inspect_context");
        emit({ type: "tool_execution_start", toolCallId: "sdk-call", toolName: tool.name });
        const result = await tool.execute("sdk-call", {});
        if (result.isError) throw new Error(result.details.code);
      }
      if (text.includes("Hold")) {
        writeFileSync(signal("sdk-entered"), "");
        for (let attempt = 0; !existsSync(signal("sdk-release")) && attempt < 500; attempt++) await delay(10);
      }
      this.messages.push({ role: "user", content: text }, {
        role: "assistant", stopReason: "stop", content: [{ type: "text", text: "Ready." }],
      });
      manager.persist();
    },
  } };
}
