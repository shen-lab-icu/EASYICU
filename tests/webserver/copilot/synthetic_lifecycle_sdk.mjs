// Substitute only SDK imports. The sidecar and its stdin transport run unchanged.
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
export function resolve(specifier, context, next) {
  if (["@earendil-works/pi-ai", "@earendil-works/pi-coding-agent", "typebox", "typebox/value"].includes(specifier)) {
    return { shortCircuit: true, url: import.meta.url };
  }
  return next(specifier, context);
}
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
  const messages = JSON.parse(readFileSync(file, "utf8") || "[]");
  const entries = () => messages.map((message, index) => ({ type: "message", id: String(index), message }));
  return { file, messages, buildContextEntries: entries, getBranch: entries, getEntries: entries, appendCustomEntry() {} };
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
    model, messages: manager.messages, sessionFile: manager.file, agent: {},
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
      writeFileSync(manager.file, JSON.stringify(this.messages));
    },
  } };
}
