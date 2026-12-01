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

const QuestionSchema = Type.Object({ id: Type.String(), prompt: Type.String(), options: Type.Array(Type.Object({ value: Type.String(), label: Type.String() })), recommended: Type.Optional(Type.String()) });
const QuestionnaireParams = Type.Object({ confirm_point: Type.Optional(StringEnum(CONFIRM_POINTS)), questions: Type.Array(QuestionSchema), payload: Type.Optional(Type.Object({})) });

type QuestionnaireInput = Static<typeof QuestionnaireParams> & { questions: Array<{ id: string; prompt: string; options: Array<{ value: string; label: string; description?: string }>; recommended?: string }>; payload?: Record<string, unknown> };
type MethodPin = { attachments: unknown[]; methods: string[] };
type ConfirmPayload =
	| { databases: string[] }
	| { eligibility_scope: string | null; eligibility_options: string[]; summary?: DesignSummary; method_pin?: { attachments: unknown[]; method_tool: string }; open_choices?: Record<string, { value: string | null; options: string[] }> }
	| { deliverables: string[]; plan_digest: string };

interface ConfirmationRecord {
	point: ConfirmPoint | "custom";
	confirmed_by: "user" | "system";
	auto_accepted?: boolean;
	mode: string;
	ts: number;
	answers: Array<{ id: string; value: string; label: string }>;
	payload?: ConfirmPayload;
}

const cleanList = (v: unknown): string[] | null => (Array.isArray(v) && v.every((s) => typeof s === "string" && s.trim()) ? [...new Set(v.map((s) => s.trim()))] : null);
const splitValues = (raw?: string): string[] => (raw ? [...new Set(raw.split(",").map((s) => s.trim()).filter(Boolean))] : []);
// X216/X214: optional typed CP2 design summary (short strings <=200 chars, lists <=12 items) and open plan-choice question ids.
const DESIGN_FIELDS = ["time_zero", "grace_period", "treatment_strategies", "eligibility", "confounders", "limitations"], LIST_FIELDS = ["treatment_strategies", "confounders", "limitations"];
const OPEN_CHOICES = ["definition_scope", "sensitivity_pair", "phenotyping_scope"];
type DesignSummary = Record<string, string | string[]>;
// Control/format/line-separator characters could fake a prompt line; a visible character is required.
const UNSAFE = /[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/u, VISIBLE = /[\p{L}\p{N}\p{P}\p{S}]/u;
const BLANKISH = /[\u115f\u1160\u2800\u3164\uffa0\ufffc]/gu;
const shortStr = (v: unknown): string | null => (typeof v === "string" && v.trim().length <= 200 && !UNSAFE.test(v) && VISIBLE.test(v.replace(BLANKISH, "")) ? v.trim() : null);
function cleanSummary(v: unknown): DesignSummary | null {
	if (!v || typeof v !== "object" || Array.isArray(v) || !Object.keys(v).length || Object.keys(v).some((k) => !DESIGN_FIELDS.includes(k))) return null;
	const out: DesignSummary = {};
	for (const k of DESIGN_FIELDS.filter((f) => f in v)) {
		const raw: unknown = Reflect.get(v, k), list = Array.isArray(raw) && raw.length && raw.length <= 12 ? raw.map(shortStr) : null;
		const val = LIST_FIELDS.includes(k) ? (list?.every(Boolean) ? [...new Set(list as string[])] : null) : shortStr(raw);
		if (!val) return null;
		out[k] = val;
	}
	return out;
}
const summaryText = (s?: DesignSummary): string => (s ? `Design summary:\n${Object.entries(s).map(([k, v]) => `- ${k.replace(/_/g, " ")}: ${Array.isArray(v) ? v.join("; ") : v}`).join("\n")}\n\n` : "");
// X213b: deliverable keys the host derived from the user's request (soft lower bound: every include, no exclude); never a refusal.
function requestFits(): ((o: string[]) => boolean) | undefined {
	const r = Object(Reflect.get(globalThis, Symbol.for("easyicu.pi.requestedDeliverables"))), inc = cleanList(r.include), exc = cleanList(r.exclude);
	return inc && exc && inc.length + exc.length ? (o) => inc.every((k) => o.includes(k)) && !o.some((k) => exc.includes(k)) : undefined;
}
const errRes = (point: ConfirmPoint | "custom", error: string) => ({ content: [{ type: "text" as const, text: `Invalid questionnaire (${point}): ${error}. Expected: data_source={databases:string[]}, study_design={eligibility_scope:string,eligibility_options?:string[],summary?:{time_zero|grace_period|eligibility:string<=200,treatment_strategies|confounders|limitations:string[]<=12}} with optional definition_scope|sensitivity_pair|phenotyping_scope questions answered from their options, export={deliverables?:string[],plan_digest:string}.` }], details: { point, error, cancelled: true, answers: [] }, isError: true });

function buildTypedPayload(
	point: ConfirmPoint | "custom", params: QuestionnaireInput, answers?: Array<{ id: string; value: string }>, pin?: MethodPin,
): { payload?: ConfirmPayload; error?: string } {
	const p = params?.payload;
  if (params?.confirm_point !== undefined && !CONFIRM_POINTS.includes(params.confirm_point)) {
    return { error: "unknown confirmation point" };
  }
	if (!params || typeof params !== "object" || !Array.isArray(params.questions) || !params.questions.length || params.questions.some((q) => !q || typeof q.id !== "string" || !q.id.trim() || typeof q.prompt !== "string" || !Array.isArray(q.options) || !q.options.length || q.options.some((o) => !o || typeof o.value !== "string" || !o.value.trim() || typeof o.label !== "string")) || (p !== undefined && (typeof p !== "object" || p === null || Array.isArray(p)))) return { error: "invalid input" };
  const keys = Object.keys(p ?? {});
  if (p !== undefined && !keys.length) return { error: "empty checkpoint payload" };
	if (point === "data_source" || point === "export") {
		const isDb = point === "data_source", q = params.questions.find((i) => (isDb ? ["databases", "data_source"] : ["deliverables"]).includes(i.id)), offered = q ? q.options.map((o) => splitValues(o.value)) : [], bound = isDb ? splitValues(process.env.EASYICU_BOUND_DATABASES || process.env.EASYICU_SOURCE_DB) : [];
    const key = isDb ? "databases" : "deliverables";
    if (keys.some(k => k !== key && (isDb || k !== "plan_digest"))) return { error: `unknown ${key} payload key` };
    const planDigest = typeof p?.plan_digest === "string" ? p.plan_digest : "";
    if (!isDb && (!/^[0-9a-f]{64}$/.test(planDigest) || planDigest !== Reflect.get(globalThis, Symbol.for("easyicu.pi.planDigest")))) {
      return { error: "payload.plan_digest must match the current frozen plan" };
    }
		const raw = isDb ? p?.databases : p?.deliverables, explicit = raw === undefined ? undefined : cleanList(raw), vals = q ? splitValues(answers?.find((a) => a.id === q.id)?.value) : (explicit ?? []);
		if (raw !== undefined && (!explicit?.length || (q && !offered.some((o) => o.length === explicit.length && o.every((x) => explicit.includes(x)))) || (isDb && (bound.length ? !explicit.every((d) => bound.includes(d)) : !q && !explicit.every((d) => ["miiv", "mimic", "eicu", "hirid", "aumc", "sic", "miiv_demo", "mimic_demo", "eicu_demo", "sic_demo"].includes(d)))))) return { error: `invalid ${isDb ? "databases" : "deliverables"}` };
    if (answers && !vals.length) return { error: `missing ${key}` };
			return isDb && answers && bound.length && vals.some((d) => !bound.includes(d)) ? { error: "unbound database" } : { payload: isDb ? { databases: vals } : { deliverables: vals, plan_digest: planDigest } };
	}
	if (point === "study_design") {
    if (keys.some(k => k !== "eligibility_scope" && k !== "eligibility_options" && k !== "summary")) {
      return { error: "unknown study design payload key" };
    }
		const q = params.questions.find((item) => item.id === "eligibility_scope"), offered = q ? (cleanList(q.options.map((o) => o.value)) ?? []) : [], expOpts = p?.eligibility_options === undefined ? undefined : cleanList(p.eligibility_options), eligibility_options = q ? offered : (expOpts ?? []), rawScope = p?.eligibility_scope, expScope = typeof rawScope === "string" ? rawScope.trim() : null;
		if ((p?.eligibility_options !== undefined && (!expOpts?.length || (q && !expOpts.every((x) => offered.includes(x))))) || (rawScope !== undefined && (!expScope || !eligibility_options.includes(expScope)))) return { error: "invalid eligibility payload" };
		const summary = p?.summary === undefined ? undefined : cleanSummary(p.summary), oq = params.questions.filter((i) => OPEN_CHOICES.includes(i.id));
		if (summary === null) return { error: "invalid design summary" };
		const open_choices: Record<string, { value: string | null; options: string[] }> = {};
		for (const oc of oq) {
			const options = oc.options.map((o) => o.value), value = answers ? (answers.find((a) => a.id === oc.id)?.value ?? "") : null;
			if (oc.id in open_choices || new Set(options).size !== options.length || options.some((o) => o !== o.trim()) || (oc.recommended !== undefined && !options.includes(oc.recommended)) || (value !== null && !options.includes(value))) return { error: `open choice ${oc.id} must be answered from its offered options` };
			open_choices[oc.id] = { value, options };
		}
    const scope = q ? (answers?.find(a => a.id === q.id)?.value.trim() || null) : expScope;
    if (answers && (!scope || !eligibility_options.length)) {
      return { error: "eligibility scope and options are required" };
    }
    const methodQuestions = params.questions.filter(({ id }) => id === "method_tool");
    const selected = answers?.find(({ id }) => id === "method_tool")?.value;
    if (pin && (methodQuestions.length !== 1 || methodQuestions[0].options.some(o => !pin.methods.includes(o.value)) ||
        new Set(methodQuestions[0].options.map(o => o.value)).size !== methodQuestions[0].options.length ||
        (answers && !methodQuestions[0].options.some(o => o.value === selected)))) {
      return { error: "confirm a method_tool from the attached method pin" };
    }
    const method_pin = pin && selected ? { attachments: pin.attachments, method_tool: selected } : undefined;
    return { payload: { eligibility_scope: scope, eligibility_options, ...(method_pin ? { method_pin } : {}), ...(summary ? { summary } : {}), ...(oq.length ? { open_choices } : {}) } };
	}
  return keys.length ? { error: "unexpected questionnaire payload" } : {};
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
		description: "Confirm data_source, study_design, or export checkpoint.",
		parameters: QuestionnaireParams,

		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const point: ConfirmPoint | "custom" = params?.confirm_point ?? "custom";
			const pin = Reflect.get(globalThis, Symbol.for("easyicu.pi.methodPin")) as MethodPin | undefined;
			const pre = buildTypedPayload(point, params as QuestionnaireInput, undefined, pin); if (pre.error) return errRes(point, pre.error);
			const intro = summaryText(pre.payload && "summary" in pre.payload ? pre.payload.summary : undefined); // X216: shown once, at the first prompt
			if (params.confirm_point && !seenPoints.has(params.confirm_point) && seenPoints.size >= 3) {
				return {
					content: [{ type: "text", text: "Confirmation limit reached (at most 3 confirm points per run)." }],
					details: { point, cancelled: true, answers: [] },
				};
			}

			const headless = isHeadless(ctx.hasUI);
			const answers: Array<{ id: string; value: string; label: string }> = [];

			for (const q of params.questions) {
				const first = (q.recommended ? q.options.find((o) => o.value === q.recommended) : undefined) ?? q.options[0];
				// X213b: keep the recommendation if it fits the request, else the first offered option that does, else unchanged; the UI user sees all options.
				const fits = point === "export" && q.id === "deliverables" ? requestFits() : undefined;
				const rec = (fits && [first, ...q.options].find((o) => fits(splitValues(o.value)))) || first;
				if (headless) {
					answers.push({ id: q.id, value: rec.value, label: rec.label });
					continue;
				}
				const labels = q.options.map((o) => (o.description ? `${o.label} — ${o.description}` : o.label));
				// The selector returns a display string, so number the choices if their labels collide.
				const choices = new Set(labels).size === labels.length ? labels : labels.map((label, i) => `${i + 1}. ${label}`);
				const picked = await ctx.ui.select(answers.length ? q.prompt : intro + q.prompt, choices);
				if (!picked) {
					return {
						content: [{ type: "text", text: `User cancelled confirmation (${point}).` }],
						details: { point, cancelled: true, answers },
					};
				}
				const idx = choices.indexOf(picked);
				const opt = idx >= 0 ? q.options[idx] : rec;
				answers.push({ id: q.id, value: opt.value, label: opt.label });
			}

			const { payload, error } = buildTypedPayload(point, params as QuestionnaireInput, answers, pin); if (error) return errRes(point, error);
			if (params.confirm_point) seenPoints.add(params.confirm_point);
			const record: ConfirmationRecord = {
				point,
				confirmed_by: headless ? "system" : "user",
				mode: headless ? "headless_auto_accept" : ctx.mode,
				ts: Date.now() / 1000,
				answers,
				...(payload ? { auto_accepted: headless, payload } : {}),
			};
			pi.appendEntry("research-confirm", record);
			recordInRunReceipt(record);

			const tag = headless ? "system auto-accepted (recommended)" : "user confirmed";
			const lines = [...answers.map((a) => `${a.id}: ${tag}: ${a.label} (${a.value})`), ...(payload ? [`status: confirmed (${point})`] : [])];
			return {
				content: [{ type: "text", text: lines.join("\n") }],
				details: { ...record, cancelled: false },
			};
		},
	});
}
