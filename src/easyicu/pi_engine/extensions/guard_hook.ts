import * as fs from "node:fs";
import * as path from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const SHELL_TOOLS = new Set(["bash", "powershell"]);
const FILE_TOOLS = new Set(["read", "write", "edit", "ls", "grep", "find"]);
const OPTIONAL_PATH_TOOLS = new Set(["ls", "grep", "find"]);
const RECURSIVE_TOOLS = new Set(["grep", "find"]);

function canonicalize(targetPath: string): string {
	let cur = path.resolve(targetPath);
	const tail: string[] = [];
	while (true) {
		try {
			const real = fs.realpathSync(cur);
			return tail.length ? path.join(real, ...tail.reverse()) : real;
		} catch {
			const parent = path.dirname(cur);
			if (parent === cur) return path.resolve(targetPath);
			tail.push(path.basename(cur));
			cur = parent;
		}
	}
}

function isWithin(candidate: string, root: string): boolean {
	const rel = path.relative(root, candidate);
	return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

function blockedRoots(ws: string): string[] {
	const roots: string[] = [];
	if (ws) roots.push(path.join(ws, "tables"), path.join(ws, "code"));
	for (const entry of (process.env.EASYICU_DATA_ROOT ?? "").split(path.delimiter)) {
		const trimmed = entry.trim();
		if (trimmed) roots.push(trimmed);
	}
	return roots.map(canonicalize);
}

function isBlockedPath(targetPath: string, toolName: string, roots: string[]): boolean {
	const resolved = canonicalize(targetPath);
	return roots.some(
		(root) => isWithin(resolved, root) || (RECURSIVE_TOOLS.has(toolName) && isWithin(root, resolved)),
	);
}

function appendGuardLog(ws: string, tool: string): void {
	const logPath = process.env.EASYICU_GUARD_LOG || (ws ? path.join(ws, "guard_log.jsonl") : "");
	if (!logPath) return;
	fs.mkdirSync(path.dirname(logPath), { recursive: true });
	const record = {
		ts: Date.now() / 1000,
		run_id: process.env.EASYICU_RUN_ID || "",
		tool,
		status: "blocked",
		reasons: ["output_blocked"],
	};
	fs.appendFileSync(logPath, `${JSON.stringify(record)}\n`, "utf-8");
}

export default function guardHookExtension(pi: ExtensionAPI): void {
	pi.on("tool_call", (event, ctx) => {
		const ws = process.env.EASYICU_WORKSPACE || process.env.EASYICU_SANDBOX_WORKSPACE || "";
		if (SHELL_TOOLS.has(event.toolName)) {
			appendGuardLog(ws, event.toolName);
			return { block: true, reason: `Privacy guard: ${event.toolName} blocked; use pe_sandbox_* for computation.` };
		}
		if (!FILE_TOOLS.has(event.toolName)) return undefined;
		const input = (event.input ?? {}) as Record<string, unknown>;
		const rawPath = typeof input.path === "string" ? input.path.trim() : "";
		const base = ctx.cwd || process.cwd();
		const target = rawPath ? path.resolve(base, rawPath) : OPTIONAL_PATH_TOOLS.has(event.toolName) ? path.resolve(base) : "";
		if (!target) return undefined;
		const roots = blockedRoots(ws);
		if (roots.length > 0 && isBlockedPath(target, event.toolName, roots)) {
			appendGuardLog(ws, event.toolName);
			return { block: true, reason: `Privacy guard: ${event.toolName} blocked on protected raw-data path.` };
		}
		return undefined;
	});
}
