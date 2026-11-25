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
import { Type } from "typebox";

const CONFIRM_POINTS = ["data_source", "study_design", "export"] as const;
type ConfirmPoint = (typeof CONFIRM_POINTS)[number];

const OptionSchema = Type.Object({
	value: Type.String({ description: "Value returned when selected" }),
	label: Type.String({ description: "Display label for the option" }),
	description: Type.Optional(Type.String({ description: "Optional short explanation" })),
});

const QuestionSchema = Type.Object({
	id: Type.String({ description: "Question identifier" }),
	label: Type.Optional(Type.String({ description: "Short label" })),
	prompt: Type.String({ description: "Question text shown to the user" }),
	options: Type.Array(OptionSchema, { minItems: 1, description: "Choices; put recommended choice first" }),
	recommended: Type.Optional(Type.String({ description: "Recommended option value (defaults to options[0].value)" })),
});

const QuestionnaireParams = Type.Object({
	confirm_point: Type.Optional(
		StringEnum(CONFIRM_POINTS, { description: "Optional workflow confirmation point (max 3 per run)" }),
	),
	questions: Type.Array(QuestionSchema, { minItems: 1, description: "Questions to confirm" }),
});

interface ConfirmationRecord {
	point: ConfirmPoint | "custom";
	confirmed_by: "user" | "system";
	mode: string;
	ts: number;
	answers: Array<{ id: string; value: string; label: string }>;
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
			"Ask the user to confirm at most 3 workflow checkpoints (data_source, study_design, export). Auto-accepts the recommended choice in headless/eval mode.",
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
			const record: ConfirmationRecord = {
				point,
				confirmed_by: headless ? "system" : "user",
				mode: headless ? "headless_auto_accept" : ctx.mode,
				ts: Date.now() / 1000,
				answers,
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
