/**
 * Research confirmation points extension (data_source, study_design, export).
 *
 * Thin adaptation of pi 1.6.0's questionnaire & plan-mode confirmation pattern:
 * - Interactive (TUI / RPC): prompts via ctx.ui.select (at most 3 confirm points).
 * - Headless / eval (!ctx.hasUI or EASYICU_HEADLESS=1 / EASYICU_EVAL_MODE=1):
 *   auto-accepts the recommended choice and records a system confirmation in
 *   the session log and run_receipt.json.
 */

import * as fs from "node:fs";
import * as path from "node:path";
import { StringEnum } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { type Static, Type } from "typebox";

const CONFIRM_POINTS = ["data_source", "study_design", "export"] as const;
type ConfirmPoint = (typeof CONFIRM_POINTS)[number];

const OptionSchema = Type.Object({
	value: Type.String(),
	label: Type.String(),
	description: Type.Optional(Type.String()),
});

const QuestionSchema = Type.Object({
	id: Type.String(),
	label: Type.Optional(Type.String()),
	prompt: Type.String(),
	options: Type.Array(OptionSchema, { minItems: 1, description: "Recommended first" }),
	recommended: Type.Optional(Type.String({ description: "Default: options[0].value" })),
});

const PayloadSchema = Type.Object({
	databases: Type.Optional(Type.Array(Type.String(), { description: "data_source IDs" })),
	eligibility_scope: Type.Optional(Type.String({ description: "study_design scope" })),
	eligibility_options: Type.Optional(Type.Array(Type.String())),
	deliverables: Type.Optional(Type.Array(Type.String(), { description: "export deliverables" })),
}, { description: "Typed checkpoint payload" });

const QuestionnaireParams = Type.Object({
	confirm_point: Type.Optional(StringEnum(CONFIRM_POINTS, { description: "Checkpoint (max 3)" })),
	questions: Type.Array(QuestionSchema, { minItems: 1 }),
	payload: Type.Optional(PayloadSchema),
});

type QuestionnaireInput = Static<typeof QuestionnaireParams>;
type ConfirmPayload =
	| { databases: string[] }
	| { eligibility_scope: string | null; eligibility_options: string[] }
	| { deliverables: string[] };

interface ConfirmationRecord {
	point: ConfirmPoint | "custom";
	confirmed_by: "user" | "system";
	auto_accepted: boolean;
	mode: string;
	ts: number;
	answers: Array<{ id: string; value: string; label: string }>;
	payload?: ConfirmPayload;
}

const cleanList = (items?: readonly string[]): string[] => (items ?? []).map((s) => s.trim()).filter(Boolean);
const splitValues = (raw?: string): string[] => (raw ? cleanList(raw.split(",")) : []);

function resolveListField(
	questions: QuestionnaireInput["questions"], answers: Array<{ id: string; value: string }>,
	ids: string[], explicit?: string[],
): string[] {
	const q = questions.find((item) => ids.includes(item.id));
	const ans = q ? answers.find((a) => a.id === q.id) : undefined;
	const clean = explicit !== undefined ? cleanList(explicit) : undefined;
	const matched = !!(q && clean?.length && q.options.some((o) => splitValues(o.value).join("\0") === clean.join("\0")));
	return clean !== undefined && !matched ? clean : splitValues(ans?.value);
}

function buildTypedPayload(
	point: ConfirmPoint | "custom", params: QuestionnaireInput, answers: Array<{ id: string; value: string }>,
): ConfirmPayload | undefined {
	const p = params.payload;
	if (point === "data_source") return { databases: resolveListField(params.questions, answers, ["databases", "data_source"], p?.databases) };
	if (point === "study_design") {
		const q = params.questions.find((item) => item.id === "eligibility_scope");
		const ans = q ? answers.find((a) => a.id === q.id) : undefined;
		const eligibility_options = q ? cleanList(q.options.map((o) => o.value)) : cleanList(p?.eligibility_options);
		const explicit = p?.eligibility_scope?.trim() || null;
		const eligibility_scope = ans && (!explicit || eligibility_options.includes(explicit)) ? ans.value.trim() || null : explicit;
		return { eligibility_scope, eligibility_options };
	}
	if (point === "export") return { deliverables: resolveListField(params.questions, answers, ["deliverables"], p?.deliverables) };
	return undefined;
}

function isHeadless(hasUI: boolean): boolean {
	return !hasUI || process.env.EASYICU_HEADLESS === "1" || process.env.EASYICU_EVAL_MODE === "1";
}

function resolveReceiptPath(): string | null {
	if (process.env.EASYICU_RUN_RECEIPT_PATH) return process.env.EASYICU_RUN_RECEIPT_PATH;
	if (process.env.EASYICU_WORKSPACE) {
		return path.join(process.env.EASYICU_WORKSPACE, "receipts", "run_receipt.json");
	}
	return null;
}

function recordInRunReceipt(entry: ConfirmationRecord): void {
	const receiptPath = resolveReceiptPath();
	if (!receiptPath) return;
	fs.mkdirSync(path.dirname(receiptPath), { recursive: true });
	let data: Record<string, unknown> = {};
	try {
		if (fs.existsSync(receiptPath)) {
			const parsed = JSON.parse(fs.readFileSync(receiptPath, "utf-8"));
			if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) data = parsed;
		}
	} catch {
		data = {};
	}
	const existing = Array.isArray(data.confirmations) ? data.confirmations : [];
	data.confirmations = [...existing, entry];
	fs.writeFileSync(receiptPath, `${JSON.stringify(data, null, 2)}\n`, "utf-8");
}

export default function confirmPointsExtension(pi: ExtensionAPI): void {
	const seenPoints = new Set<ConfirmPoint>();

	pi.registerTool({
		name: "questionnaire",
		label: "Questionnaire",
		description:
			"Confirm up to 3 checkpoints (data_source, study_design, export); headless auto-accepts recommended.",
		parameters: QuestionnaireParams,

		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const point: ConfirmPoint | "custom" = params.confirm_point ?? "custom";
			if (params.confirm_point && !seenPoints.has(params.confirm_point) && seenPoints.size >= 3) {
				return {
					content: [{ type: "text", text: "Confirmation limit reached (at most 3 confirm points per run)." }],
					details: { point, cancelled: true, answers: [] },
				};
			}

			const headless = isHeadless(ctx.hasUI);
			const answers: Array<{ id: string; value: string; label: string }> = [];

			for (const q of params.questions) {
				const rec = (q.recommended ? q.options.find((o) => o.value === q.recommended) : undefined) ?? q.options[0];
				if (headless) {
					answers.push({ id: q.id, value: rec.value, label: rec.label });
					continue;
				}
				const labels = q.options.map((o) => (o.description ? `${o.label} — ${o.description}` : o.label));
				const picked = await ctx.ui.select(q.prompt, labels);
				if (!picked) {
					return {
						content: [{ type: "text", text: `User cancelled confirmation (${point}).` }],
						details: { point, cancelled: true, answers },
					};
				}
				const idx = labels.indexOf(picked);
				const opt = idx >= 0 ? q.options[idx] : rec;
				answers.push({ id: q.id, value: opt.value, label: opt.label });
			}

			if (params.confirm_point) seenPoints.add(params.confirm_point);
			const payload = buildTypedPayload(point, params, answers);
			const record: ConfirmationRecord = {
				point,
				confirmed_by: headless ? "system" : "user",
				auto_accepted: headless,
				mode: headless ? "headless_auto_accept" : ctx.mode,
				ts: Date.now() / 1000,
				answers,
				...(payload ? { payload } : {}),
			};
			pi.appendEntry("research-confirm", record);
			recordInRunReceipt(record);

			const tag = headless ? "system auto-accepted (recommended)" : "user confirmed";
			const lines = answers.map((a) => `${a.id}: ${tag}: ${a.label} (${a.value})`);
			return {
				content: [{ type: "text", text: lines.join("\n") }],
				details: { ...record, cancelled: false },
			};
		},
	});
}
