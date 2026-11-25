import path from "node:path";
import { pathToFileURL } from "node:url";

const [mode, modelId = "gpt-6-luna", effort = "medium"] = process.argv.slice(2);
const modDir = process.env.PI_ENGINE_NODE_MODULES;
if (!modDir) { process.stderr.write("missing_node_modules\n"); process.exit(2); }
if (["HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"].some((k) => process.env[k])) {
  // Node fetch ignores *_PROXY env; route pi-ai calls through the host proxy the gateway passes in.
  const { createRequire } = await import("node:module");
  const { setGlobalDispatcher, EnvHttpProxyAgent } = createRequire(path.join(modDir, "/"))("undici");
  setGlobalDispatcher(new EnvHttpProxyAgent());
}
const { ModelRuntime } = await import(pathToFileURL(path.join(modDir, "@earendil-works/pi-coding-agent/dist/index.js")).href);
const rtOpts = { allowModelNetwork: mode !== "--check-offline", ...(process.env.PI_ENGINE_AUTH_PATH ? { authPath: process.env.PI_ENGINE_AUTH_PATH } : {}) };
const rt = await ModelRuntime.create(rtOpts);
const avail = await rt.getAvailable("openai-codex"), ids = avail.map((m) => m.id), model = avail.find((m) => m.id === modelId);
if (mode === "--check" || mode === "--check-offline") { process.stdout.write(JSON.stringify({ ok: Boolean(model), available: ids }) + "\n"); process.exit(model ? 0 : 2); }
if (!model) { process.stderr.write(`model_unavailable available=${JSON.stringify(ids)}\n`); process.exit(2); }
if (mode === "--smoke") {
  const msg = await rt.completeSimple(model, { messages: [{ role: "user", content: "Reply with OK.", timestamp: Date.now() }] }, { reasoning: effort });
  if (msg.stopReason === "error" || msg.stopReason === "aborted") { process.stderr.write(`smoke_failed stop_reason=${msg.stopReason}\n`); process.exit(1); }
  process.stdout.write(`available_models=${ids.join(",")}\nok model=${msg.responseModel || msg.model || model.id} usage=${msg.usage?.input ?? 0}/${msg.usage?.output ?? 0}\n`);
  process.exit(0);
}
if (mode !== "--respond") process.exit(2);

const chunks = [];
for await (const chunk of process.stdin) chunks.push(chunk);  // readFileSync(0) hits EAGAIN on large piped input
const req = JSON.parse(Buffer.concat(chunks).toString("utf8"));
const callNames = new Map(), messages = [], now = Date.now();
const textOf = (c) => typeof c === "string" ? c : Array.isArray(c) ? c.map((p) => p?.text ?? "").join("") : "";
for (const item of req.input || []) {
  if (!item || typeof item !== "object") continue;
  if (item.role === "user") messages.push({ role: "user", content: textOf(item.content), timestamp: now });
  else if (item.role === "assistant") messages.push({ role: "assistant", content: [{ type: "text", text: textOf(item.content) }], api: model.api, provider: model.provider, model: model.id, usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } }, stopReason: "stop", timestamp: now });
  else if (item.type === "function_call") {
    callNames.set(item.call_id, item.name);
    let parsed = {};
    try { parsed = JSON.parse(item.arguments || "{}"); } catch {}
    messages.push({ role: "assistant", content: [{ type: "toolCall", id: item.call_id, name: item.name, arguments: parsed }], api: model.api, provider: model.provider, model: model.id, usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } }, stopReason: "toolUse", timestamp: now });
  } else if (item.type === "function_call_output") {
    messages.push({ role: "toolResult", toolCallId: item.call_id, toolName: callNames.get(item.call_id) || "tool", content: [{ type: "text", text: typeof item.output === "string" ? item.output : JSON.stringify(item.output ?? "") }], isError: false, timestamp: now });
  }
}
const tools = (req.tools || []).filter((t) => t?.type === "function" && t.name).map((t) => ({ name: t.name, description: t.description || t.name, parameters: t.parameters || { type: "object", properties: {} } }));
const msg = await rt.completeSimple(model, { systemPrompt: req.instructions || undefined, messages, tools }, { reasoning: req.reasoning?.effort || effort });
const output = [], events = [];
let idx = 0;
for (const block of msg.content || []) {
  if (block.type === "toolCall") {
    const argsStr = JSON.stringify(block.arguments ?? {}), item = { type: "function_call", id: `fc_${idx}`, call_id: block.id || `call_${idx}`, name: block.name, arguments: argsStr, status: "completed" };
    output.push(item);
    events.push(["response.output_item.added", { output_index: idx, item: { ...item, arguments: "", status: "in_progress" } }], ["response.function_call_arguments.delta", { output_index: idx, item_id: item.id, delta: argsStr }], ["response.function_call_arguments.done", { output_index: idx, item_id: item.id, name: item.name, arguments: argsStr }], ["response.output_item.done", { output_index: idx, item }]);
    idx++;
  } else if (block.type === "text" && block.text) {
    const part = { type: "output_text", text: block.text, annotations: [] }, item = { type: "message", id: `msg_${idx}`, role: "assistant", status: "completed", content: [part] };
    output.push(item);
    events.push(["response.output_item.added", { output_index: idx, item: { ...item, content: [], status: "in_progress" } }], ["response.content_part.added", { output_index: idx, item_id: item.id, content_index: 0, part: { ...part, text: "" } }], ["response.output_text.delta", { output_index: idx, item_id: item.id, content_index: 0, delta: block.text, logprobs: [] }], ["response.output_text.done", { output_index: idx, item_id: item.id, content_index: 0, text: block.text, logprobs: [] }], ["response.content_part.done", { output_index: idx, item_id: item.id, content_index: 0, part }], ["response.output_item.done", { output_index: idx, item }]);
    idx++;
  }
}
const u = msg.usage || {};
const resp = { id: msg.responseId || `resp_${Date.now()}`, object: "response", model: msg.responseModel || msg.model || model.id, created_at: Math.floor(Date.now() / 1000), status: msg.stopReason === "length" ? "incomplete" : "completed", output, error: null, incomplete_details: null, usage: { input_tokens: u.input ?? 0, output_tokens: u.output ?? 0, total_tokens: u.totalTokens ?? ((u.input ?? 0) + (u.output ?? 0)), input_tokens_details: { cached_tokens: u.cacheRead ?? 0 }, output_tokens_details: { reasoning_tokens: u.reasoning ?? 0 } } };
const all = [["response.created", { response: { ...resp, output: [], status: "in_progress", usage: null } }], ...events, ["response.completed", { response: resp }]];
all.forEach(([type, body], seq) => process.stdout.write(`event: ${type}\ndata: ${JSON.stringify({ type, sequence_number: seq, ...body })}\n\n`));
