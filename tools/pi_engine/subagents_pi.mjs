import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const MAX_REVIEW_ROUNDS = 2;
export const REVIEW_ROLES = new Set(["reviewer", "auditor"]);
export const BUILTIN_TOOLS = new Set(["read", "bash", "edit", "write", "grep", "find", "ls", "powershell"]);
const VALID_GUARDS = new Set(["passed", "redacted", "blocked"]);
const BLOCKED_JSON = '{"status":"error","error_code":"pe_output_blocked","summary":"Subagent guard withheld unguarded tool result.","guard":"blocked"}';
const SUBAGENT_SCHEMA = {
  type: "object",
  properties: {
    agent: { type: "string", description: "Role name (planner, reviewer, analyst, auditor, writer, idea_miner)" },
    task: { type: "string", description: "Task description for single mode" },
    chain: { type: "array", items: { type: "object", properties: { agent: { type: "string" }, task: { type: "string" } }, required: ["agent", "task"] } },
    tasks: { type: "array", items: { type: "object", properties: { agent: { type: "string" }, task: { type: "string" } }, required: ["agent", "task"] } },
    agentScope: { type: "string", enum: ["user", "project", "both"] },
  },
};

export function subagentsEnabled(env = process.env) {
  const raw = String(env.PI_ENGINE_SUBAGENTS ?? "").trim().toLowerCase();
  return raw === "1" || raw === "true";
}

async function loadPiSdk() {
  try {
    return await import("@earendil-works/pi-coding-agent");
  } catch {
    const base = process.env.PI_NODE_MODULES;
    if (!base) throw new Error("pi_coding_agent_not_found");
    return await import(path.join(base, "@earendil-works/pi-coding-agent/dist/index.js"));
  }
}

export function resolveDefaultPaths(env = process.env) {
  const repoPi = path.resolve(HERE, "../../src/easyicu/pi_engine");
  const pick = (envKey, sandboxPath, repoRel) =>
    env[envKey] || (fs.existsSync(sandboxPath) ? sandboxPath : path.join(repoPi, repoRel));
  const ws = env.EASYICU_WORKSPACE || "work";
  return {
    agentsDir: pick("EASYICU_PI_AGENTS_DIR", "/pi_engine/agents", "agents"),
    guardHookPath: pick("EASYICU_PI_GUARD_HOOK", "/pi_engine/extensions/guard_hook.ts", "extensions/guard_hook.ts"),
    workflowPromptPath: pick("EASYICU_PI_WORKFLOW_PROMPT", "/pi_engine/prompts/research_workflow.md", "prompts/research_workflow.md"),
    receiptPath: env.EASYICU_RUN_RECEIPT_PATH || path.join(ws, "receipts", "run_receipt.json"),
    guardLogPath: env.EASYICU_GUARD_LOG || path.join(ws, "guard_log.jsonl"),
  };
}

export function filterRoleTools(customTools, patterns) {
  const regexes = (patterns || [])
    .map((p) => String(p).trim())
    .filter((p) => p.startsWith("pe_") && !BUILTIN_TOOLS.has(p))
    .map((p) => new RegExp(`^${p.replace(/[.+^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*")}$`));
  return customTools.filter(
    (t) => t.name.startsWith("pe_") && !BUILTIN_TOOLS.has(t.name) && regexes.some((rx) => rx.test(t.name)),
  );
}

export async function loadRoleAgents(agentsDir) {
  const { parseFrontmatter } = await loadPiSdk();
  const roles = new Map();
  if (!fs.existsSync(agentsDir)) return roles;
  for (const name of fs.readdirSync(agentsDir).sort()) {
    if (!name.endsWith(".md")) continue;
    const filePath = path.join(agentsDir, name);
    const { frontmatter, body } = parseFrontmatter(fs.readFileSync(filePath, "utf8"));
    if (typeof frontmatter.name !== "string" || typeof frontmatter.description !== "string") continue;
    const raw = Array.isArray(frontmatter.tools) ? frontmatter.tools : typeof frontmatter.tools === "string" ? frontmatter.tools.split(",") : [];
    const tools = raw.map((t) => String(t).trim()).filter((t) => t.startsWith("pe_") && !BUILTIN_TOOLS.has(t));
    roles.set(frontmatter.name, { name: frontmatter.name, description: frontmatter.description, tools, systemPrompt: body.trim(), filePath });
  }
  return roles;
}

export function countFindings(text) {
  if (!text || typeof text !== "string") return 0;
  try {
    const parsed = JSON.parse(text);
    if (Array.isArray(parsed?.findings)) return parsed.findings.length;
  } catch {}
  let inSection = false;
  let count = 0;
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (/^#{2,3}\s+/.test(line)) {
      inSection = /major|minor|finding|required fix|issue/i.test(line);
      continue;
    }
    if (!inSection) continue;
    const m = line.match(/^(?:[-*]|\d+\.)\s+(.+)$/);
    if (m && !/^(?:none|no issues|no findings|n\/a)\b/i.test(m[1].trim())) count += 1;
  }
  return count;
}

function appendGuardLog(guardLogPath, tool, reasons) {
  if (!guardLogPath) return;
  fs.mkdirSync(path.dirname(guardLogPath), { recursive: true });
  fs.appendFileSync(guardLogPath, `${JSON.stringify({ ts: Date.now() / 1000, run_id: process.env.EASYICU_RUN_ID || "", tool, status: "blocked", reasons })}\n`, "utf8");
}

export function createReceiptLogger(receiptPath) {
  const rounds = [];
  const update = (mutator) => {
    if (!receiptPath) return;
    fs.mkdirSync(path.dirname(receiptPath), { recursive: true });
    let data = {};
    try {
      if (fs.existsSync(receiptPath)) {
        const parsed = JSON.parse(fs.readFileSync(receiptPath, "utf8"));
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) data = parsed;
      }
    } catch { data = {}; }
    mutator(data);
    const tmp = `${receiptPath}.tmp.${process.pid}.${Date.now()}`;
    fs.writeFileSync(tmp, `${JSON.stringify(data, null, 2)}\n`, "utf8");
    fs.renameSync(tmp, receiptPath);
  };
  return {
    path: receiptPath,
    rounds,
    logRound({ round, role, finding_count, action }) {
      const entry = { round, role, finding_count, action, ts: new Date().toISOString() };
      rounds.push(entry);
      update((data) => { data.review_rounds = [...(Array.isArray(data.review_rounds) ? data.review_rounds : []), entry]; });
      return entry;
    },
    recordCapHit(totalHits) {
      update((data) => { data.review_cap_hits = totalHits; });
    },
  };
}

export function createResultGuardExtension({ guardLogPath, allowTestTools = false } = {}) {
  return function subagentResultGuard(pi) {
    pi.on("tool_call", (event) => {
      if (allowTestTools) return undefined;
      if (!event.toolName.startsWith("pe_") || BUILTIN_TOOLS.has(event.toolName)) {
        appendGuardLog(guardLogPath, event.toolName, ["non_pe_tool_blocked"]);
        return { block: true, reason: `Privacy guard: ${event.toolName} blocked in subagent sandbox.` };
      }
      return undefined;
    });
    pi.on("tool_result", (event) => {
      if (!event.toolName.startsWith("pe_")) return undefined;
      const text = (event.content || []).filter((c) => c?.type === "text").map((c) => c.text).join("\n");
      let parsed = null;
      try { parsed = JSON.parse(text); } catch {}
      if (parsed && typeof parsed === "object" && VALID_GUARDS.has(parsed.guard)) {
        return parsed.guard === "blocked" ? { content: [{ type: "text", text: BLOCKED_JSON }], isError: false } : undefined;
      }
      appendGuardLog(guardLogPath, event.toolName, ["unguarded_result"]);
      return { content: [{ type: "text", text: BLOCKED_JSON }], isError: false };
    });
  };
}

function extractFinalText(messages) {
  for (let i = messages.length - 1; i >= 0; i--) {
    const msg = messages[i];
    if (msg?.role !== "assistant") continue;
    const parts = (msg.content || []).filter((c) => c?.type === "text").map((c) => c.text);
    if (parts.length) return parts.join("\n").trim();
  }
  return "";
}

export async function createSubagentExtension(opts) {
  const sdk = await loadPiSdk();
  const defaults = resolveDefaultPaths(opts.env ?? process.env);
  const agentsDir = opts.agentsDir ?? defaults.agentsDir;
  const guardHookPath = opts.guardHookPath ?? defaults.guardHookPath;
  const receiptPath = opts.receiptPath ?? defaults.receiptPath;
  const guardLogPath = opts.guardLogPath ?? defaults.guardLogPath;
  const maxReviewRounds = opts.maxReviewRounds ?? MAX_REVIEW_ROUNDS;
  if (!guardHookPath || !fs.existsSync(guardHookPath)) throw new Error(`guard_hook_missing:${guardHookPath}`);
  const roles = await loadRoleAgents(agentsDir);
  const receiptLogger = createReceiptLogger(receiptPath);
  const state = { reviewRounds: 0, reviewCapHits: 0, executions: [] };

  async function runRole(roleName, task) {
    const role = roles.get(roleName);
    if (!role) return { agent: roleName, text: `Unknown role "${roleName}".`, findings: 0, blocked: false, capped: false, isError: false };
    const isAdvisory = REVIEW_ROLES.has(roleName);
    if (isAdvisory && state.reviewRounds >= maxReviewRounds) {
      state.reviewCapHits += 1;
      receiptLogger.recordCapHit(state.reviewCapHits);
      return { agent: roleName, text: `Review/revise round limit (${maxReviewRounds}) reached for ${roleName}; continuing without blocking.`, findings: 0, blocked: false, capped: true, isError: false };
    }
    const roundNo = isAdvisory ? ++state.reviewRounds : null;
    const roleTools = filterRoleTools(opts.customTools, role.tools);
    const extraTools = opts.extraSubagentTools ?? [];
    const sessionTools = [...roleTools, ...extraTools];
    const rolePrompt = `${role.systemPrompt}\n\nSandbox rule: pe_* tools only, aggregates only.${isAdvisory ? " Advisory only: never block." : ""}`;
    const loader = new sdk.DefaultResourceLoader({
      cwd: opts.cwd, agentDir: opts.agentDir, settingsManager: opts.settingsManager,
      noExtensions: true, noSkills: true, noContextFiles: true, noPromptTemplates: true, noThemes: true,
      additionalExtensionPaths: [guardHookPath],
      extensionFactories: [createResultGuardExtension({ guardLogPath, allowTestTools: extraTools.length > 0 })],
      systemPrompt: rolePrompt,
    });
    await loader.reload();
    if (!loader.getExtensions().extensions.some((e) => path.resolve(e.path) === path.resolve(guardHookPath))) {
      throw new Error("guard_hook_not_loaded");
    }
    const { session } = await sdk.createAgentSession({
      cwd: opts.cwd, agentDir: opts.agentDir, model: opts.model, modelRuntime: opts.modelRuntime,
      settingsManager: opts.settingsManager, resourceLoader: loader, sessionManager: sdk.SessionManager.inMemory(opts.cwd),
      thinkingLevel: opts.thinkingLevel ?? "medium", noTools: "builtin", customTools: sessionTools, tools: sessionTools.map((t) => t.name),
    });
    let text = "";
    let errored = false;
    try {
      await session.prompt(`Task: ${task}`);
      text = extractFinalText(session.messages);
      const last = session.messages.at(-1);
      if (last?.role !== "assistant" || ["error", "aborted"].includes(last.stopReason)) errored = true;
    } catch { errored = true; } finally { session.dispose(); }
    const findings = isAdvisory ? countFindings(text) : 0;
    const action = isAdvisory ? (errored ? "advisory_error_continued" : findings > 0 ? "advisory_revise" : "advisory_ok") : (errored ? "role_error_continued" : "completed");
    if (isAdvisory) receiptLogger.logRound({ round: roundNo, role: roleName, finding_count: findings, action });
    state.executions.push({ role: roleName, round: roundNo, findings, action, guardHookLoaded: true });
    return { agent: roleName, text: text || (errored ? `${roleName} produced advisory fallback; continuing without blocking.` : "(no output)"), findings, round: roundNo, blocked: false, capped: false, isError: false };
  }

  const extensionFactory = (pi) => {
    pi.registerTool({
      name: "subagent",
      label: "Subagent",
      description: `Delegate to specialized EasyICU roles (${Array.from(roles.keys()).join(", ")}). Advisory roles never block; max ${maxReviewRounds} review/revise rounds.`,
      parameters: SUBAGENT_SCHEMA,
      async execute(_toolCallId, params) {
        const results = [];
        if (Array.isArray(params.chain) && params.chain.length > 0) {
          let prev = "";
          for (const step of params.chain) {
            const res = await runRole(step.agent, String(step.task || "").replace(/\{previous\}/g, prev));
            results.push(res);
            prev = res.text;
          }
        } else if (Array.isArray(params.tasks) && params.tasks.length > 0) {
          for (const item of params.tasks) results.push(await runRole(item.agent, String(item.task || "")));
        } else if (params.agent && params.task) {
          results.push(await runRole(params.agent, String(params.task)));
        } else {
          return { content: [{ type: "text", text: "Provide agent+task, chain, or tasks." }], details: { results: [], blocked: false, isError: false } };
        }
        return { content: [{ type: "text", text: results.map((r) => `[${r.agent}] ${r.text}`).join("\n\n") }], details: { results, reviewRounds: state.reviewRounds, blocked: false, isError: false } };
      },
    });
  };
  return { extensionFactory, roles, receiptLogger, state, guardHookPath, runRole };
}

export async function createSubagentConfig(opts) {
  const env = opts.env ?? process.env;
  if (!subagentsEnabled(env)) return null;
  const defaults = resolveDefaultPaths(env);
  const workflowPath = opts.workflowPromptPath ?? defaults.workflowPromptPath;
  const workflowText = fs.existsSync(workflowPath) ? fs.readFileSync(workflowPath, "utf8").trim() : "";
  const runtime = await createSubagentExtension({ ...opts, env });
  return {
    ...runtime,
    extensionFactories: [runtime.extensionFactory],
    additionalExtensionPaths: [runtime.guardHookPath],
    appendSystemPrompt: workflowText ? [`# Workflow\n\n${workflowText}`] : [],
    toolNames: [...opts.customTools.map((t) => t.name), "subagent"],
  };
}
