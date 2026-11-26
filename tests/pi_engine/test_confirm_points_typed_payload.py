"""Typed confirmation-point payload tests (rows #105, #103, #104)."""

from __future__ import annotations

import json
import os
from pathlib import Path

from tests.support.node import run_node
from tools.pi_engine.sandbox_pi import pi_node_modules

_ROOT = Path(__file__).resolve().parents[2]
_EXT = _ROOT / "src" / "easyicu" / "pi_engine" / "extensions" / "confirm_points.ts"
_BASE_TOOL_BYTES = 1283

_HARNESS = r"""
import { registerHooks } from "node:module";
import * as fs from "node:fs";
import * as path from "node:path";
import { pathToFileURL } from "node:url";

const nm = process.env.EASYICU_PI_NODE_MODULES;
registerHooks({
  resolve(spec, ctx, next) {
    if (!spec.startsWith(".") && !spec.startsWith("/") && !spec.startsWith("node:") && !spec.startsWith("file:")) {
      return next(spec, { ...ctx, parentURL: pathToFileURL(path.join(nm, "_probe.mjs")).href });
    }
    return next(spec, ctx);
  },
});

const { default: ext } = await import(pathToFileURL(process.argv[1]).href);
const req = JSON.parse(fs.readFileSync(0, "utf8"));
let tool;
ext({ registerTool(t) { tool = t; }, appendEntry() {} });
if (req.mode === "schema_bytes") {
  const pub = { name: tool.name, label: tool.label, description: tool.description, parameters: tool.parameters };
  console.log(JSON.stringify({ bytes: Buffer.byteLength(JSON.stringify(pub)) }));
} else {
  let idx = 0;
  const ctx = {
    hasUI: Boolean(req.hasUI), mode: req.hasUI ? "tui" : "json",
    ui: { async select(_p, labels) { return labels[(req.picks || [])[idx++] ?? 0]; } },
  };
  const res = await tool.execute("tc1", req.params, undefined, undefined, ctx);
  console.log(JSON.stringify(res.details));
}
"""


def _invoke(tmp_path: Path, params: dict, *, has_ui: bool = False, picks: list[int] | None = None) -> tuple[dict, dict]:
    receipt = tmp_path / "receipts" / "run_receipt.json"
    env = {**os.environ, "EASYICU_PI_NODE_MODULES": str(pi_node_modules()),
           "EASYICU_RUN_RECEIPT_PATH": str(receipt), "EASYICU_HEADLESS": "0" if has_ui else "1", "EASYICU_EVAL_MODE": "0"}
    proc = run_node("node", _HARNESS, str(_EXT), module=True, check=True, env=env,
                    stdin_data=json.dumps({"params": params, "hasUI": has_ui, "picks": picks or []}))
    details = json.loads(proc.stdout.strip().splitlines()[-1])
    return details, json.loads(receipt.read_text(encoding="utf-8"))["confirmations"][-1]


def test_row105_data_source_typed_payload(tmp_path: Path) -> None:
    q = [{"id": "data_source", "prompt": "DB?", "recommended": "synth_a",
          "options": [{"value": "synth_a", "label": "A"}, {"value": "synth_b", "label": "B"}]}]
    _, rec_h = _invoke(tmp_path / "h", {"confirm_point": "data_source", "questions": q,
                                        "payload": {"databases": ["synth_a", "synth_b"]}})
    assert rec_h["auto_accepted"] is True and rec_h["payload"] == {"databases": ["synth_a", "synth_b"]}

    _, rec_u = _invoke(tmp_path / "u", {"confirm_point": "data_source", "questions": q}, has_ui=True, picks=[1])
    assert rec_u["auto_accepted"] is False and rec_u["payload"] == {"databases": ["synth_b"]}

    q_untyped = [{"id": "db", "prompt": "DB?", "options": [{"value": "synth_a", "label": "A"}]}]
    _, rec_m = _invoke(tmp_path / "m", {"confirm_point": "data_source", "questions": q_untyped})
    assert rec_m["auto_accepted"] is True and rec_m["payload"] == {"databases": []}


def test_row103_study_design_eligibility_scope_payload(tmp_path: Path) -> None:
    opts = [{"value": "adult_first_stay", "label": "First"}, {"value": "adult_all_stays", "label": "All"}]
    q = [{"id": "eligibility_scope", "prompt": "Scope?", "recommended": "adult_first_stay", "options": opts}]
    _, rec_h = _invoke(tmp_path / "h", {"confirm_point": "study_design", "questions": q})
    assert rec_h["auto_accepted"] is True
    assert rec_h["payload"] == {"eligibility_scope": "adult_first_stay",
                                "eligibility_options": ["adult_first_stay", "adult_all_stays"]}

    _, rec_u = _invoke(tmp_path / "u", {"confirm_point": "study_design", "questions": q}, has_ui=True, picks=[1])
    assert rec_u["auto_accepted"] is False
    assert rec_u["payload"]["eligibility_scope"] == "adult_all_stays"

    q_untyped = [{"id": "design", "prompt": "Proceed?", "options": [{"value": "proceed", "label": "Go"}]}]
    _, rec_m = _invoke(tmp_path / "m", {"confirm_point": "study_design", "questions": q_untyped})
    assert rec_m["payload"] == {"eligibility_scope": None, "eligibility_options": []}


def test_row104_export_deliverables_payload(tmp_path: Path) -> None:
    q = [{"id": "deliverables", "prompt": "Files?", "recommended": "report.md,tables.json",
          "options": [{"value": "report.md,tables.json", "label": "All"}, {"value": "report.md", "label": "Report"}]}]
    _, rec_h = _invoke(tmp_path / "h", {"confirm_point": "export", "questions": q,
                                        "payload": {"deliverables": ["report.md", "tables.json"]}})
    assert rec_h["auto_accepted"] is True and rec_h["payload"] == {"deliverables": ["report.md", "tables.json"]}

    _, rec_u = _invoke(tmp_path / "u", {"confirm_point": "export", "questions": q}, has_ui=True, picks=[1])
    assert rec_u["auto_accepted"] is False and rec_u["payload"] == {"deliverables": ["report.md"]}

    q_untyped = [{"id": "export", "prompt": "Export?", "options": [{"value": "export_now", "label": "Now"}]}]
    _, rec_m = _invoke(tmp_path / "m", {"confirm_point": "export", "questions": q_untyped})
    assert rec_m["auto_accepted"] is True and rec_m["payload"] == {"deliverables": []}


def test_questionnaire_tool_schema_byte_budget() -> None:
    env = {**os.environ, "EASYICU_PI_NODE_MODULES": str(pi_node_modules())}
    proc = run_node("node", _HARNESS, str(_EXT), module=True, check=True, env=env,
                    stdin_data=json.dumps({"mode": "schema_bytes"}))
    assert json.loads(proc.stdout.strip().splitlines()[-1])["bytes"] <= _BASE_TOOL_BYTES
