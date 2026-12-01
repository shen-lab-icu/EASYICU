import * as fs from "node:fs";
import * as path from "node:path";

export function writerGuidance(sessionId: string | undefined) {
	const lookup = (globalThis as any).__easyicuRunReceiptPath;
	const receipt = lookup ? lookup(sessionId) : process.env.EASYICU_RUN_RECEIPT_PATH || path.join(process.env.EASYICU_WORKSPACE ?? "", "receipts", "run_receipt.json");
	if (!receipt || !path.isAbsolute(receipt)) return;
	try {
		if (!fs.lstatSync(receipt).isFile()) return;
		const { run_id, publication_skills } = JSON.parse(fs.readFileSync(receipt, "utf8"));
		if (run_id !== path.basename(path.dirname(path.dirname(receipt)))) return;
		const guidance = publication_skills?.guidance;
		if (!guidance || typeof guidance !== "object" || Array.isArray(guidance)) return;
		const parts = Object.entries(guidance).flatMap(([id, text]) =>
			typeof text === "string" && text.trim() ? [`\n\n[Publication skill: ${id}]\n${text.slice(0, 6000)}`] : []);
		if (!parts.length) return;
		const marker = path.join(path.dirname(receipt), `.writer-guidance-${run_id}`);
		return { prompt: parts.join(""), acknowledge: () => {
			try { fs.mkdirSync(marker, { mode: 0o700 }); } catch { /* Already recorded or unavailable. */ }
		} };
	} catch { return; }
}
