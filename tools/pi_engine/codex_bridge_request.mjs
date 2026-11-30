// Translate a Responses API request from pi-coding-agent into a pi-ai completion context.
// pi-coding-agent sends its system prompt (system_prompt.md plus appended skills) as an input item with
// role "developer" and no instructions, so developer/system items must become the system prompt.

import path from "node:path"; import { fileURLToPath } from "node:url";

const USAGE = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } };

export const textOf = (c) => typeof c === "string" ? c : Array.isArray(c) ? c.map((p) => p?.text ?? "").join("") : "";

export function responseUsage(usage = {}) {
  const { input, cacheRead = 0, cacheWrite = 0, output, totalTokens, reasoning = 0 } = usage;
  return {
    input_tokens: input === undefined ? null : input + cacheRead + cacheWrite,
    input_tokens_details: { uncached_tokens: input, cached_tokens: cacheRead, cache_write_tokens: cacheWrite },
    output_tokens: output,
    total_tokens: totalTokens,
    output_tokens_details: { reasoning_tokens: reasoning },
  };
}

export function translate(req, model, now = Date.now()) {
  const callNames = new Map(), messages = [], system = [];
  if (typeof req.instructions === "string" && req.instructions) system.push(req.instructions);
  const origin = { api: model.api, provider: model.provider, model: model.id };
  for (const item of req.input || []) {
    if (!item || typeof item !== "object") continue;
    if (item.role === "developer" || item.role === "system") system.push(textOf(item.content));
    else if (item.role === "user") messages.push({ role: "user", content: textOf(item.content), timestamp: now });
    else if (item.role === "assistant") messages.push({ role: "assistant", content: [{ type: "text", text: textOf(item.content) }], ...origin, usage: USAGE, stopReason: "stop", timestamp: now });
    else if (item.type === "function_call") {
      callNames.set(item.call_id, item.name);
      let parsed = {};
      try { parsed = JSON.parse(item.arguments || "{}"); } catch {}
      messages.push({ role: "assistant", content: [{ type: "toolCall", id: item.call_id, name: item.name, arguments: parsed }], ...origin, usage: USAGE, stopReason: "toolUse", timestamp: now });
    } else if (item.type === "function_call_output") {
      messages.push({ role: "toolResult", toolCallId: item.call_id, toolName: callNames.get(item.call_id) || "tool", content: [{ type: "text", text: typeof item.output === "string" ? item.output : JSON.stringify(item.output ?? "") }], isError: false, timestamp: now });
    }
  }
  const tools = (req.tools || []).filter((t) => t?.type === "function" && t.name).map((t) => ({ name: t.name, description: t.description || t.name, parameters: t.parameters || { type: "object", properties: {} } }));
  const systemPrompt = system.filter(Boolean).join("\n\n");
  return { systemPrompt: systemPrompt || undefined, messages, tools };
}
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url) && process.argv[2] === "--system-metadata") {
  const { createHash } = await import("node:crypto");
  const { systemPrompt } = translate(await (await import("node:stream/consumers")).json(process.stdin), {});
  process.stdout.write(JSON.stringify(systemPrompt === undefined ? [null, null] : [createHash("sha256").update(systemPrompt).digest("hex"), Buffer.byteLength(systemPrompt)]));
}
