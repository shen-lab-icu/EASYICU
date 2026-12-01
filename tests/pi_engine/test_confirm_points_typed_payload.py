"""Typed confirmation-point payload tests (rows #105, #103, #104 + cvncp fixes)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import pytest

from tests.support.node import run_node
from tests.support.pi_launch import private_pi_tmp_path as private_pi_tmp_path
from tools.pi_engine.sandbox_pi import pi_node_modules

_ROOT = Path(__file__).resolve().parents[2]
_TOOLS = _ROOT / "tools" / "pi_engine"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))
import deliverables_bridge  # noqa: E402
import gateway_pi  # noqa: E402
import launch_pi  # noqa: E402
import stage_pi  # noqa: E402

_EXT = _ROOT / "src" / "easyicu" / "pi_engine" / "extensions" / "confirm_points.ts"
_TURN1_TOOL_CAP = 700
_PLAN_DIGEST = "a" * 64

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
Reflect.set(globalThis, Symbol.for("easyicu.pi.planDigest"), req.planDigest);
Reflect.set(globalThis, Symbol.for("easyicu.pi.requestedDeliverables"), req.requested);
ext({ registerTool(t) { tool = t; }, appendEntry() {} });
if (req.mode === "schema_bytes") {
  const pub = { name: tool.name, description: tool.description, parameters: tool.parameters };
  console.log(JSON.stringify({ bytes: Buffer.byteLength(JSON.stringify(pub)), pub }));
} else {
  let idx = 0; const prompts = [];
  const ctx = {
    hasUI: Boolean(req.hasUI), mode: req.hasUI ? "tui" : "json",
    ui: { async select(p, labels) { prompts.push(p); return labels[(req.picks || [])[idx++] ?? 0]; } },
  };
  const res = await tool.execute("tc1", req.params, undefined, undefined, ctx);
  console.log(JSON.stringify({ details: res.details, isError: Boolean(res.isError), text: res.content?.[0]?.text || "", prompts }));
}
"""


def _exec_node(tmp_path: Path, params: dict, *, has_ui: bool = False, picks: list[int] | None = None, extra_env: dict[str, str] | None = None, requested: object = None) -> tuple[dict, Path]:
    receipt = tmp_path / "receipts" / "run_receipt.json"
    env = {**os.environ, "EASYICU_PI_NODE_MODULES": str(pi_node_modules()),
           "EASYICU_RUN_RECEIPT_PATH": str(receipt), "EASYICU_HEADLESS": "0" if has_ui else "1",
           "EASYICU_EVAL_MODE": "0", **(extra_env or {})}
    proc = run_node("node", _HARNESS, str(_EXT), module=True, check=True, env=env,
                    stdin_data=json.dumps({"params": params, "hasUI": has_ui, "picks": picks or [], "planDigest": _PLAN_DIGEST, "requested": requested}))
    return json.loads(proc.stdout.strip().splitlines()[-1]), receipt


def _invoke(tmp_path: Path, params: dict, *, has_ui: bool = False, picks: list[int] | None = None, extra_env: dict[str, str] | None = None) -> tuple[dict, dict]:
    out, receipt = _exec_node(tmp_path, params, has_ui=has_ui, picks=picks, extra_env=extra_env)
    return out["details"], json.loads(receipt.read_text(encoding="utf-8"))["confirmations"][-1]


def test_row105_data_source_typed_payload(tmp_path: Path) -> None:
    q = [{"id": "data_source", "prompt": "DB?", "recommended": "synth_a,synth_b",
          "options": [{"value": "synth_a,synth_b", "label": "A+B"}, {"value": "synth_b", "label": "B"}]}]
    _, rec_h = _invoke(tmp_path / "h", {"confirm_point": "data_source", "questions": q,
                                        "payload": {"databases": ["synth_a", "synth_b"]}})
    assert rec_h["auto_accepted"] is True and rec_h["payload"] == {"databases": ["synth_a", "synth_b"]}

    _, rec_u = _invoke(tmp_path / "u", {"confirm_point": "data_source", "questions": q}, has_ui=True, picks=[1])
    assert rec_u["auto_accepted"] is False and rec_u["payload"] == {"databases": ["synth_b"]}

    q_untyped = [{"id": "db", "prompt": "DB?", "options": [{"value": "synth_a", "label": "A"}]}]
    err, receipt = _exec_node(tmp_path / "m", {"confirm_point": "data_source", "questions": q_untyped})
    assert err["isError"] is True and not receipt.exists()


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
    err, receipt = _exec_node(tmp_path / "m", {"confirm_point": "study_design", "questions": q_untyped})
    assert err["isError"] is True and not receipt.exists()


def test_row104_export_deliverables_payload(tmp_path: Path) -> None:
    binding = {"plan_digest": _PLAN_DIGEST}
    q = [{"id": "deliverables", "prompt": "Files?", "recommended": "report.md,tables.json",
          "options": [{"value": "report.md,tables.json", "label": "All"}, {"value": "report.md", "label": "Report"}]}]
    _, rec_h = _invoke(tmp_path / "h", {"confirm_point": "export", "questions": q,
                                        "payload": {**binding, "deliverables": ["report.md", "tables.json"]}})
    assert rec_h["auto_accepted"] is True and rec_h["payload"] == {**binding, "deliverables": ["report.md", "tables.json"]}

    _, rec_u = _invoke(tmp_path / "u", {"confirm_point": "export", "questions": q, "payload": binding}, has_ui=True, picks=[1])
    assert rec_u["auto_accepted"] is False and rec_u["payload"] == {**binding, "deliverables": ["report.md"]}

    q_untyped = [{"id": "export", "prompt": "Export?", "options": [{"value": "export_now", "label": "Now"}]}]
    err, receipt = _exec_node(tmp_path / "m", {"confirm_point": "export", "questions": q_untyped, "payload": binding})
    assert err["isError"] is True and not receipt.exists()


def test_selector_wins_and_unoffered_payload_rejected(tmp_path: Path) -> None:
    q_db = [{"id": "data_source", "prompt": "DB?", "recommended": "synth_a",
             "options": [{"value": "synth_a", "label": "A"}, {"value": "synth_b", "label": "B"}]}]
    _, rec_h = _invoke(tmp_path / "sel_h", {"confirm_point": "data_source", "questions": q_db,
                                            "payload": {"databases": ["synth_b"]}})
    assert rec_h["payload"] == {"databases": ["synth_a"]} and rec_h["auto_accepted"] is True

    _, rec_u = _invoke(tmp_path / "sel_u", {"confirm_point": "data_source", "questions": q_db,
                                            "payload": {"databases": ["synth_a"]}}, has_ui=True, picks=[1])
    assert rec_u["payload"] == {"databases": ["synth_b"]} and rec_u["auto_accepted"] is False

    q_scope = [{"id": "eligibility_scope", "prompt": "Scope?", "recommended": "adult_first_stay",
                "options": [{"value": "adult_first_stay", "label": "First"}, {"value": "adult_all_stays", "label": "All"}]}]
    q_exp = [{"id": "deliverables", "prompt": "Files?", "recommended": "report.md",
              "options": [{"value": "report.md", "label": "Report"}]}]
    for name, params in [
        ("db_unoffered", {"confirm_point": "data_source", "questions": q_db, "payload": {"databases": ["unoffered"]}}),
        ("db_empty", {"confirm_point": "data_source", "questions": q_db, "payload": {"databases": []}}),
        ("scope_unoffered", {"confirm_point": "study_design", "questions": q_scope, "payload": {"eligibility_scope": "pediatric"}}),
        ("exp_unoffered", {"confirm_point": "export", "questions": q_exp, "payload": {"deliverables": ["raw.csv"], "plan_digest": _PLAN_DIGEST}}),
    ]:
        out, receipt = _exec_node(tmp_path / name, params)
        assert out["isError"] is True and out["details"]["cancelled"] is True
        assert "auto_accepted" not in out["details"] and not receipt.exists()


@pytest.mark.parametrize("case,params,extra_env", [
    ("scalar_db", {"confirm_point": "data_source", "questions": [{"id": "data_source", "prompt": "DB?", "options": [{"value": "synth_a", "label": "A"}]}], "payload": {"databases": "synth_a"}}, None),
    ("bool_scope", {"confirm_point": "study_design", "questions": [{"id": "eligibility_scope", "prompt": "S?", "options": [{"value": "adult_first_stay", "label": "F"}]}], "payload": {"eligibility_scope": True}}, None),
    ("mixed_deliv", {"confirm_point": "export", "questions": [{"id": "deliverables", "prompt": "D?", "options": [{"value": "report.md", "label": "R"}]}], "payload": {"deliverables": ["report.md", 123], "plan_digest": _PLAN_DIGEST}}, None),
    ("unknown_db", {"confirm_point": "data_source", "questions": [{"id": "db", "prompt": "DB?", "options": [{"value": "miiv", "label": "M"}]}], "payload": {"databases": ["unknown_db"]}}, None),
    ("unbound_db", {"confirm_point": "data_source", "questions": [{"id": "data_source", "prompt": "DB?", "options": [{"value": "eicu", "label": "E"}]}]}, {"EASYICU_BOUND_DATABASES": "miiv"}),
])
def test_runtime_type_and_db_validation_no_typeerror(tmp_path: Path, case: str, params: dict, extra_env: dict[str, str] | None) -> None:
    out, receipt = _exec_node(tmp_path / case, params, extra_env=extra_env)
    assert out["isError"] is True and out["details"]["cancelled"] is True
    assert "Expected:" in out["text"] and not receipt.exists()


@pytest.mark.parametrize(("point", "key", "value", "payload"), [
    ("data_sources", "data_source", "miiv", {}),
    ("data_source", "databases", ",,,", {}),
    ("data_source", "data_source", "miiv", {"payload": {"database": ["eicu"]}}),
    ("study_design", "eligibility_scope", "all", {"payload": {"eligibility_options": []}}),
])
def test_invalid_confirmation_never_persists(tmp_path, point, key, value, payload):
    params = {"confirm_point": point, "questions": [
        {"id": key, "prompt": "Choose", "options": [{"value": value, "label": "Choice"}]},
    ], **payload}
    out, receipt = _exec_node(tmp_path, params, extra_env={"EASYICU_BOUND_DATABASES": "miiv"})
    assert out["isError"] is True and not receipt.exists()


def test_database_list_deduplication_and_custom_questionnaire_unchanged(tmp_path: Path) -> None:
    q_dup = [{"id": "data_source", "prompt": "DB?", "recommended": "synth_a,synth_a",
              "options": [{"value": "synth_a,synth_a", "label": "A"}]}]
    _, rec = _invoke(tmp_path / "dup", {"confirm_point": "data_source", "questions": q_dup,
                                        "payload": {"databases": ["synth_a", "synth_a"]}})
    assert rec["payload"] == {"databases": ["synth_a"]}

    q_custom = [{"id": "note", "prompt": "Proceed?", "options": [{"value": "yes", "label": "Yes"}]}]
    _, custom = _invoke(tmp_path / "custom", {"questions": q_custom})
    assert list(custom.keys()) == ["point", "confirmed_by", "mode", "ts", "answers"]
    assert "auto_accepted" not in custom and "payload" not in custom
    assert custom["point"] == "custom" and custom["answers"] == [{"id": "note", "value": "yes", "label": "Yes"}]


def test_questionnaire_tool_schema_byte_budget() -> None:
    env = {**os.environ, "EASYICU_PI_NODE_MODULES": str(pi_node_modules())}
    proc = run_node("node", _HARNESS, str(_EXT), module=True, check=True, env=env,
                    stdin_data=json.dumps({"mode": "schema_bytes"}))
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res["bytes"] <= _TURN1_TOOL_CAP
    res["pub"]["parameters"]["properties"]["confirm_point"].pop("~optional", None)
    assert res["pub"] == json.loads(launch_pi._QUESTIONNAIRE_TOOL)


def test_finalizer_preserves_seeded_confirmations(tmp_path: Path) -> None:
    seeded = [{"point": "data_source", "confirmed_by": "system", "auto_accepted": True,
               "mode": "headless_auto_accept", "ts": 1.0, "answers": [{"id": "data_source", "value": "miiv", "label": "M"}],
               "payload": {"databases": ["miiv"]}}]
    dest = tmp_path / "work/receipts/run_receipt.json"
    dest.parent.mkdir(parents=True)
    dest.write_text(json.dumps({"confirmations": seeded}) + "\n", encoding="utf-8")
    deliverables_bridge.write_run_receipt(tmp_path, {"engine": "pi", "status": "done"})
    saved = json.loads(dest.read_text(encoding="utf-8"))
    assert saved["status"] == "done" and saved["confirmations"] == seeded


@pytest.mark.parametrize("source_mode", ["default", "disabled", "library", "unset"])
def test_default_route_launched_catalog_and_e2e_headless_typed_receipt(private_pi_tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source_mode) -> None:
    disabled = source_mode == "disabled"
    run_dir = private_pi_tmp_path / "e2e_default_route"
    meter = launch_pi.import_s2432("meter")
    verify = meter.verify_stage
    def verify_stage(root, stage):
        verify(root, stage)
        for key in {"library": ("db",), "unset": ("db", "library_database")}.get(source_mode, ()):
            stage.pop(key)
    monkeypatch.setattr(meter, "verify_stage", verify_stage)
    seen_tools: list[list[str]] = []
    mounted = []
    orig_command = launch_pi.agent_command

    def spy_command(*args, **kwargs):
        command = orig_command(*args, **kwargs)
        pos = command.index("--")
        command[pos:pos] = ["--setenv", "EASYICU_PI_PLAN_DIGEST", "e" * 64]
        mounted.append("/pi_engine/extensions/confirm_points.ts" in command)
        return command

    monkeypatch.setattr(launch_pi, "agent_command", spy_command)
    orig_handle = gateway_pi._PiGatewayHandler._handle_model
    export_payload, freezes = {}, []
    question = {"id": "deliverables", "prompt": "Files?", "options": [{"value": "report.md", "label": "Report"}]}

    def export(digest):
        return "questionnaire", {"confirm_point": "export", "questions": [question],
                                 "payload": {"plan_digest": digest}}

    def spy_handle(handler, request):
        if not seen_tools and isinstance(request, dict) and isinstance(request.get("tools"), list):
            seen_tools.append([t["name"] for t in request["tools"] if isinstance(t, dict) and "name" in t])
        outputs = [item["output"] for item in request.get("input", []) if item.get("type") == "function_call_output"]
        index = handler.server.model_requests
        if not disabled and index == 1:
            assert not (run_dir / "runtime/receipts/run_receipt.json").exists()
        if outputs and "payload.plan_digest must match" in outputs[-1]:
            next(i for i in reversed(request["input"]) if i["type"] == "function_call_output")["output"] += " status: rejected"
        if not disabled and outputs and "Saved the immutable discovery spec" in outputs[-1]:
            freezes.append(json.loads(outputs[-1])["data"].get("plan_digest"))
            if len(freezes) == 4 and source_mode != "unset":
                export_payload["plan_digest"] = freezes[1]
                handler.server.stub_rounds[index:index] = [export(freezes[0]), export(freezes[1])]
        return orig_handle(handler, request)

    orig_rounds = gateway_pi.build_rounds
    def rounds_with_confirm(available_tools: set[str]):
        q_call = ("questionnaire", {
            "confirm_point": "data_source",
            "questions": [{"id": "data_source", "prompt": "DB?", "recommended": "miiv",
                           "options": [{"value": "miiv", "label": "MIMIC-IV"}]}],
        })
        rounds = orig_rounds(available_tools)
        if disabled:
            return rounds
        i, first = next((i, args) for i, (tool, args) in enumerate(rounds) if tool == "pe_spec_freeze")
        retries = [first | {"idea_id": "synthetic_second"}, first, first | {"idea_id": "blocked"}]
        rounds[i + 1:i + 1] = [("pe_spec_freeze", spec) for spec in retries]
        return [export("e" * 64), q_call] + rounds

    from easyicu.pi_engine import receipts
    dispatch = receipts.dispatch_recorded
    def blocked_freeze(name, args, ctx):
        result = dispatch(name, args, ctx)
        return result | {"guard": "blocked", "data": {"sha256": "5" * 64}} if args.get("idea_id") == "blocked" else result
    monkeypatch.setattr(receipts, "dispatch_recorded", blocked_freeze)

    monkeypatch.setattr(gateway_pi._PiGatewayHandler, "_handle_model", spy_handle)
    monkeypatch.setattr(gateway_pi, "build_rounds", rounds_with_confirm)
    affinity = os.sched_getaffinity(0)
    try:
        rc = launch_pi.run_engine_pi("DE1", run_dir, stub=True, synthetic=True, skip_collect=True,
                config_json=json.dumps({"disabled_tools": ["questionnaire"]}) if disabled else None,
            )
    finally:
        os.sched_setaffinity(0, affinity)
    assert rc == 0
    assert mounted == [not disabled]
    dumped = json.loads((run_dir / "pi_config/tool_catalog.json").read_text(encoding="utf-8"))
    questionnaire = [t for t in dumped if t.get("name") == "questionnaire"]
    assert bool(questionnaire) is not disabled
    assert seen_tools and ("questionnaire" in seen_tools[0]) is not disabled
    receipt = json.loads((run_dir / "work/receipts/run_receipt.json").read_text(encoding="utf-8"))
    if disabled:
        assert not receipt.get("confirmations")
        return
    assert receipt["confirmations"][0]["point"] == "data_source"
    assert receipt["confirmations"][0]["auto_accepted"] is True
    assert receipt["confirmations"][0]["payload"] == {"databases": ["miiv"]}
    if source_mode == "unset":
        assert freezes == [None] * 4 and len(receipt["confirmations"]) == 1
        return
    assert freezes[0] != freezes[1] and freezes[2:] == [None, None]
    assert len(receipt["confirmations"]) == 2
    spec = (run_dir / "work/results/specs/synthetic_second.json").read_bytes()
    sources = receipt["engine_identity"]["plan_sources"]
    binding = [receipt["run_id"], sorted(sources.items()), hashlib.sha256(spec).hexdigest()]
    encoded = json.dumps(binding, ensure_ascii=False, separators=(",", ":")).encode()
    assert export_payload["plan_digest"] == hashlib.sha256(encoded).hexdigest()
    assert len(export_payload["plan_digest"]) == 64
    assert receipt["confirmations"][-1]["payload"] == {**export_payload, "deliverables": ["report.md"]}


# X216 / X214: typed CP2 design summary and consolidated open plan choices.
_SCOPE_Q = {"id": "eligibility_scope", "prompt": "Scope?", "recommended": "adult_first_stay",
            "options": [{"value": "adult_first_stay", "label": "First"}, {"value": "adult_all_stays", "label": "All"}]}
_BASE_PAYLOAD = '{"eligibility_scope":"adult_first_stay","eligibility_options":["adult_first_stay","adult_all_stays"]}'
_SUMMARY = {"time_zero": "ICU admission", "grace_period": "x" * 200, "treatment_strategies": ["early", "late"],
            "eligibility": "adults, first ICU stay", "confounders": [f"c{i}" for i in range(12)], "limitations": ["residual confounding"]}


def _choice(qid: str, rec: str | None = "b", values: tuple[str, ...] = ("a", "b")) -> dict:
    return {"id": qid, "prompt": qid, **({"recommended": rec} if rec else {}),
            "options": [{"value": v, "label": v.upper()} for v in values]}


def test_x216_design_summary_recorded_headless_and_shown_in_ui(tmp_path: Path) -> None:
    shuffled = {"limitations": [" residual confounding "], **{k: v for k, v in _SUMMARY.items() if k != "limitations"}}
    params = {"confirm_point": "study_design", "questions": [_SCOPE_Q], "payload": {"summary": shuffled}}
    out, receipt = _exec_node(tmp_path / "h", params)
    rec = json.loads(receipt.read_text(encoding="utf-8"))["confirmations"][-1]
    assert rec["auto_accepted"] is True and rec["payload"]["summary"] == _SUMMARY
    assert list(rec["payload"]["summary"]) == list(_SUMMARY) and out["prompts"] == []
    out_u, receipt_u = _exec_node(tmp_path / "u", params, has_ui=True, picks=[1])
    assert out_u["prompts"][0].startswith("Design summary:\n- time zero: ICU admission\n") and out_u["prompts"][0].endswith("\n\nScope?")
    assert "- confounders: c0; c1" in out_u["prompts"][0]
    rec_u = json.loads(receipt_u.read_text(encoding="utf-8"))["confirmations"][-1]
    assert rec_u["auto_accepted"] is False and rec_u["payload"]["eligibility_scope"] == "adult_all_stays"


@pytest.mark.parametrize("case,payload", [
    ("too_long", {"summary": {"time_zero": "x" * 201}}),
    ("unknown_field", {"summary": {"time_zero": "ICU admission", "protocol": "x"}}),
    ("too_many_items", {"summary": {"confounders": [f"c{i}" for i in range(13)]}}),
    ("blank_item", {"summary": {"limitations": ["ok", " "]}}),
    ("empty_list", {"summary": {"limitations": []}}),
    ("string_for_list", {"summary": {"treatment_strategies": "early"}}),
    ("list_for_string", {"summary": {"time_zero": ["ICU admission"]}}),
    ("null_field", {"summary": {"time_zero": None}}),
    ("empty_summary", {"summary": {}}),
    ("not_object", {"summary": "time zero at admission"}),
    ("unknown_payload_key", {"summary": {"time_zero": "ICU admission"}, "open_choices": {"sensitivity_pair": "a"}}),
    ("newline", {"summary": {"time_zero": "ICU admission\nApproved: yes"}}),
    ("control", {"summary": {"eligibility": "adults\u0007"}}),
    ("zero_width", {"summary": {"time_zero": "\u200b"}}),
    ("bidi_item", {"summary": {"confounders": ["age\u202e"]}}),
    ("mongolian_vs", {"summary": {"time_zero": "ICU\u180eadmission"}}),
    ("soft_hyphen", {"summary": {"time_zero": "ad\u00admission"}}),
    ("tag_char", {"summary": {"time_zero": "ICU\U000e0041"}}),
    ("marks_only", {"summary": {"time_zero": "\u0301\ufe0f"}}),
    ("hangul_initial_filler", {"summary": {"time_zero": "\u115f"}}),
    ("hangul_medial_filler", {"summary": {"time_zero": "\u1160"}}),
    ("braille_blank", {"summary": {"time_zero": "\u2800"}}),
    ("hangul_filler", {"summary": {"time_zero": "\u3164"}}),
    ("halfwidth_hangul_filler", {"summary": {"time_zero": "\uffa0"}}),
    ("object_replacement", {"summary": {"time_zero": "\ufffc"}}),
])
def test_x216_invalid_design_summary_refused(tmp_path: Path, case: str, payload: dict) -> None:
    out, receipt = _exec_node(tmp_path / case, {"confirm_point": "study_design", "questions": [_SCOPE_Q], "payload": payload})
    assert out["isError"] is True and out["details"]["cancelled"] is True
    assert "Expected:" in out["text"] and out["prompts"] == [] and not receipt.exists()


def test_x216c_blank_looking_list_item_refused_before_ui(tmp_path: Path) -> None:
    summary = {"limitations": ["Residual confounding", "\u115f \u2800\ufffc"]}
    params = {"confirm_point": "study_design", "questions": [_SCOPE_Q], "payload": {"summary": summary}}
    out, receipt = _exec_node(tmp_path, params, has_ui=True)
    assert out["isError"] is True and out["details"]["error"] == "invalid design summary"
    assert out["prompts"] == [] and not receipt.exists()


def test_x216b_summary_accepts_ordinary_unicode(tmp_path: Path) -> None:
    summary = {"eligibility": "\u226518 y, \u9996\u6b21ICU", "confounders": ["SOFA \u2265 2", "café\u2800au lait"]}
    params = {"confirm_point": "study_design", "questions": [_SCOPE_Q], "payload": {"summary": summary}}
    _, receipt = _exec_node(tmp_path / "u8", params)
    assert json.loads(receipt.read_text(encoding="utf-8"))["confirmations"][-1]["payload"]["summary"] == summary


def test_x216_summary_never_confirms_by_itself(tmp_path: Path) -> None:
    summary = {"summary": {"time_zero": "ICU admission"}}
    untyped = [{"id": "design", "prompt": "Proceed?", "options": [{"value": "proceed", "label": "Go"}]}]
    out, receipt = _exec_node(tmp_path / "untyped", {"confirm_point": "study_design", "questions": untyped, "payload": summary})
    assert out["isError"] is True and not receipt.exists()
    out, receipt = _exec_node(tmp_path / "cancel", {"confirm_point": "study_design", "questions": [_SCOPE_Q], "payload": summary},
                              has_ui=True, picks=[9])
    assert out["details"]["cancelled"] is True and not receipt.exists()


def test_x214_open_choices_consolidated_headless_recommended_and_ui(tmp_path: Path) -> None:
    qs = [_SCOPE_Q, _choice("sensitivity_pair"), _choice("definition_scope", rec=None), _choice("phenotyping_scope", rec="a")]
    out, receipt = _exec_node(tmp_path / "h", {"confirm_point": "study_design", "questions": qs})
    rec = json.loads(receipt.read_text(encoding="utf-8"))["confirmations"][-1]
    assert rec["auto_accepted"] is True and len(json.loads(receipt.read_text(encoding="utf-8"))["confirmations"]) == 1
    assert rec["payload"]["open_choices"] == {"sensitivity_pair": {"value": "b", "options": ["a", "b"]},
                                              "definition_scope": {"value": "a", "options": ["a", "b"]},
                                              "phenotyping_scope": {"value": "a", "options": ["a", "b"]}}
    assert "sensitivity_pair: system auto-accepted (recommended): B (b)" in out["text"]
    _, rec_u = _invoke(tmp_path / "u", {"confirm_point": "study_design", "questions": qs}, has_ui=True, picks=[0, 0, 1, 1])
    assert rec_u["auto_accepted"] is False
    assert {k: v["value"] for k, v in rec_u["payload"]["open_choices"].items()} == {
        "sensitivity_pair": "a", "definition_scope": "b", "phenotyping_scope": "b"}


@pytest.mark.parametrize(("pick", "value", "label"), [(1, "b", "Same"), (2, "c", "2. Same")])
def test_x216c_duplicate_labels_select_original_option(tmp_path: Path, pick: int, value: str, label: str) -> None:
    choice = _choice("sensitivity_pair", rec="a", values=("a", "b", "c"))
    for option, display in zip(choice["options"], ("Same", "Same", "2. Same")):
        option["label"] = display
    params = {"confirm_point": "study_design", "questions": [_SCOPE_Q, choice]}
    details, record = _invoke(tmp_path, params, has_ui=True, picks=[0, pick])
    assert details["answers"][-1] == record["answers"][-1] == {"id": "sensitivity_pair", "value": value, "label": label}
    assert record["payload"]["open_choices"]["sensitivity_pair"] == {"value": value, "options": ["a", "b", "c"]}


@pytest.mark.parametrize("case,choice", [
    ("recommended_off_list", _choice("sensitivity_pair", rec="c")),
    ("duplicate_option", _choice("phenotyping_scope", values=("a", "a"))),
    ("untrimmed_option", _choice("definition_scope", values=("a ", "b"))),
])
def test_x214_open_choice_off_list_refused(tmp_path: Path, case: str, choice: dict) -> None:
    out, receipt = _exec_node(tmp_path / case, {"confirm_point": "study_design", "questions": [_SCOPE_Q, choice]})
    assert out["isError"] is True and "offered options" in out["text"] and not receipt.exists()
    dup, receipt = _exec_node(tmp_path / f"{case}_dup", {"confirm_point": "study_design",
                                                          "questions": [_SCOPE_Q, _choice("sensitivity_pair"), _choice("sensitivity_pair")]})
    assert dup["isError"] is True and not receipt.exists()


def test_x214_no_choices_payload_byte_identical(tmp_path: Path) -> None:
    out, receipt = _exec_node(tmp_path / "h", {"confirm_point": "study_design", "questions": [_SCOPE_Q]})
    rec = json.loads(receipt.read_text(encoding="utf-8"))["confirmations"][-1]
    assert json.dumps(rec["payload"], separators=(",", ":")) == _BASE_PAYLOAD
    assert out["text"] == "eligibility_scope: system auto-accepted (recommended): First (adult_first_stay)\nstatus: confirmed (study_design)"
    out_u, _ = _exec_node(tmp_path / "u", {"confirm_point": "study_design", "questions": [_SCOPE_Q]}, has_ui=True)
    assert out_u["prompts"] == ["Scope?"]



_FULL, _NO_PDF = "article_preview,manuscript_pdf,references,result_tables,figures", "article_preview,references,result_tables"


def _load(tmp_path: Path, *files: Path) -> list:
    """The runner's loader on host-written files (pi_runner.mjs, as staged under /pi_engine)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "node_modules").symlink_to(pi_node_modules(), target_is_directory=True)
    (tmp_path / "pi_runner.mjs").write_bytes((_TOOLS / "pi_runner.mjs").read_bytes())
    (tmp_path / "load.mjs").write_text('import { loadRequestedDeliverables as l } from "./pi_runner.mjs";\n'
                                       "console.log(JSON.stringify(process.argv.slice(2).map((f) => { const r = l(f); return r && [Object.isFrozen(r), r]; })));\n", encoding="utf-8")
    return json.loads(run_node("node", str(tmp_path / "load.mjs"), *map(str, files), script_file=True, check=True).stdout.strip().splitlines()[-1])


def test_x213b_host_keys_from_delivery_requests(tmp_path: Path) -> None:
    cases = {"Write a paper on early norepinephrine and mortality.": None, "Replicate the analysis from a 2019 paper.": None,
             "Include stays from the icustays table only.": None, "Use chart review style variables.": None, "需要心电图相关变量": None,
             "请参考某论文的方法进行分析": None, "No need for a PDF.": None, "A PDF is not required.": None, "请给我结果，图和表都不要。": None,
             "Q?" + stage_pi.PI_ENGINE_PROMPT_APPENDIX: None, "Write a manuscript without a PDF.": {"include": [], "exclude": ["manuscript_pdf"]},
             "Provide a PDF. CANARY-x213b" + stage_pi.PI_ENGINE_PROMPT_APPENDIX: {"include": ["manuscript_pdf"], "exclude": []},
             "请撰写论文并给出参考文献。": {"include": ["references"], "exclude": []}}
    files = []
    for i, text in enumerate(cases):
        (root := tmp_path / f"r{i}").mkdir()
        stage_pi.write_requested_deliverables(root, text)
        files.append(root / stage_pi.REQUESTED_DELIVERABLES_FILE)
    assert [f.exists() for f in files] == [v is not None for v in cases.values()]
    assert files[11].read_text(encoding="utf-8") == '{"include": ["manuscript_pdf"], "exclude": []}' and files[11].stat().st_mode & 0o777 == 0o400
    assert _load(tmp_path / "n", *files) == [v and [True, v] for v in cases.values()]


def test_x213b_bad_keys_file_is_ignored_whole(tmp_path: Path) -> None:
    bad = ["not json", "null", "[]", '{"include":[],"exclude":[]}', '{"include":["figures"],"exclude":[]}', '{"include":["manuscript_pdf"]}',
           '{"include":["manuscript_pdf"],"exclude":[],"text":"Provide a PDF."}', '{"include":["manuscript_pdf"],"exclude":["manuscript_pdf"]}', '{"include":"manuscript_pdf","exclude":[]}']
    for i, text in enumerate(bad):
        (tmp_path / f"{i}.json").write_text(text, encoding="utf-8")
    assert _load(tmp_path, tmp_path / "absent.json", *(tmp_path / f"{i}.json" for i in range(len(bad)))) == [None] * (len(bad) + 1)
    seen = [_export(tmp_path / f"e{i}", [_FULL, _NO_PDF], r)[1] for i, r in enumerate([None, {"include": "references"}, ["manuscript_pdf"]])]
    assert all({k: v for k, v in s.items() if k != "ts"} == {k: v for k, v in seen[0].items() if k != "ts"} for s in seen)


def test_x213b_keys_file_bound_read_only_beside_prompt(tmp_path: Path) -> None:
    cmd = lambda: launch_pi.agent_command(tmp_path, tmp_path, tmp_path, tmp_path, system_prompt_file=tmp_path, tool_catalog_file=tmp_path)  # noqa: E731
    assert "/pi_engine/requested_deliverables.json" not in cmd()
    stage_pi.write_requested_deliverables(tmp_path, "Provide a PDF.")
    c = cmd()
    assert c[c.index("/pi_engine/requested_deliverables.json") - 2:][:2] == ["--ro-bind", str(tmp_path / "requested_deliverables.json")]


def _export(tmp_path: Path, options: list[str], requested: object, qid: str = "deliverables", extra: dict | None = None, **kw) -> tuple[dict, dict | None]:
    q = {"id": qid, "prompt": "Files?", "options": [{"value": v, "label": v} for v in options], "recommended": options[0]}
    out, receipt = _exec_node(tmp_path, {"confirm_point": "export", "questions": [q], "payload": {"plan_digest": _PLAN_DIGEST, **(extra or {})}}, requested=requested, **kw)
    return out, (json.loads(receipt.read_text(encoding="utf-8"))["confirmations"][-1] if receipt.exists() else None)


@pytest.mark.parametrize(("options", "requested", "picked"), [
    ([_FULL, "article_preview"], {"include": ["article_preview"], "exclude": []}, _FULL),  # lower bound: never narrows a fitting recommendation
    (["article_preview", "article_preview,manuscript_pdf"], {"include": ["manuscript_pdf"], "exclude": []}, "article_preview,manuscript_pdf"),
    ([_FULL, _NO_PDF], {"include": [], "exclude": ["manuscript_pdf"]}, _NO_PDF),  # excluded PDF never forced in
    (["full_package", "manuscript_only"], {"include": ["references"], "exclude": []}, "full_package"),  # model vocabulary: no fit, no refusal
    ([_FULL, "article_preview"], {"include": ["references"], "exclude": ["manuscript_pdf"]}, _FULL),  # no option fits: recommendation unchanged
])
def test_x213b_request_keys_are_a_soft_default(tmp_path: Path, options: list[str], requested: dict, picked: str) -> None:
    out, rec = _export(tmp_path, options, requested)
    assert not out["isError"] and rec["auto_accepted"] is True and rec["answers"][0]["value"] == picked


def test_x213b_ui_sees_all_options_and_explicit_payload_not_refused(tmp_path: Path) -> None:
    req = {"include": ["manuscript_pdf"], "exclude": ["references"]}
    out, rec = _export(tmp_path / "ui", ["references", _FULL], req, has_ui=True, picks=[0])
    assert out["prompts"] == ["Files?"] and rec["confirmed_by"] == "user" and rec["payload"]["deliverables"] == ["references"]
    out, rec = _export(tmp_path / "explicit", ["zip"], req, qid="format", extra={"deliverables": ["references"]})
    assert not out["isError"] and rec["payload"]["deliverables"] == ["references"]
