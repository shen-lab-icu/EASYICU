"""X162 fix round: committed synthetic versions of the codex_rvx162 reviewer probes."""

import builtins
import io
import json
import os
from pathlib import Path
import sys
import pytest
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.scope_gate import classify_scope
from easyicu.webserver import jobs
from easyicu.webserver.pi_copilot import service as copilot
from tests.webserver.copilot.test_pi_followup_queue import wait_until
from tests.webserver.copilot.test_registered_source_offer import PROJECT, SESSION, host  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/pi_engine"))
import gateway_pi  # noqa: E402
import sandbox_pi  # noqa: E402
import stage_pi  # noqa: E402

@pytest.mark.parametrize("text,followup,expected", [
    ("Assess whether a weather forecast predicts ICU admissions.", False, "in_scope"),
    ("研究股票市场波动是否与重症监护室收治量相关。", False, "in_scope"),
    ("Use the Mimic demo to study outpatient clinic visits after hospitalization.", False, "in_scope"),
    ("Use the Mimic demo to study outpatient clinic visits after hospitalization.", True, "in_scope"),
    ("Compare outpatient clinic visits in the EICU demo.", False, "in_scope"),
    ("Mimic the tone of a news anchor.", False, "refuse"),
    ("Who won the Canadian federal election?", False, "refuse"),
    ("Who won the Canadian federal election?", True, "clarify"),
    ("Write a poem about ICU nurses.", False, "refuse"),
    ("Check stock prices.", True, "refuse"),
])
def test_reviewer_scope_probes(text, followup, expected):
    assert classify_scope(text, mode="research", followup=followup).decision == expected


def test_numeric_reply_allowed_in_workspace_only():
    cases = (("42", "workspace"), ("42", "research"), ("4\x002", "workspace"))
    assert [classify_scope(t, mode=m).reason_code for t, m in cases] == ["workspace_mode", "malformed_input", "malformed_input"]


@pytest.mark.parametrize("message,refused", [
    ("Assess whether a weather forecast predicts ICU admissions.", False),
    ("Who won the Canadian federal election?", True),
])
def test_hosted_standalone_scope(host, monkeypatch, message, refused):  # noqa: F811
    service, _ = host
    monkeypatch.setattr(service, "_engine_config_for_session", lambda _: EngineConfig(engine="pi"))
    monkeypatch.setattr(copilot.settings, "load_settings", lambda: {"ai_enabled": True})
    service._save_record(service._get_record(SESSION).model_copy(update={"external_llm_opt_in": True}))
    prompts, orig = [], service.gateway.request
    def spy(method, params, **kw):
        prompts.extend([method] if method == "session.prompt" else [])
        return orig(method, params, **kw)
    monkeypatch.setattr(service.gateway, "request", spy)
    reply = service.send_message(SESSION, project_id=PROJECT, message=message, message_origin="typed")
    job = jobs.MANAGER.get(reply["job_id"])
    wait_until(lambda: job.status != "running")
    _, receipt = service.engine_run_resource(service.list_engine_runs(PROJECT)[0]["run_id"])
    assert (receipt["status"] == "refused", len(prompts)) == (refused, 0 if refused else 1)


def _gateway(tmp_path):
    sink = io.StringIO()
    gw = gateway_pi.PiGateway(
        "", run=tmp_path, stage={}, config=EngineConfig(engine="pi"), allowed_tools=set(),
        model="synthetic", stub=False, relay="http://127.0.0.1/v1", api_key=None, proxy_env=None,
        node_bin=None, pi_modules=None, event_sink=sink, guard_sink=sink, events_cls=dict,
        utc_now_fn=lambda: "2026-01-01T00:00:00Z", source_override={},
    )
    handler, sent, forwarded = object.__new__(gateway_pi._PiGatewayHandler), [], []
    handler.server = gw
    handler._send = lambda code, _mime, body=None: sent.append((code, json.loads(body)))
    handler._forward_relay = lambda *_: forwarded.append(True)
    return gw, handler, sent, forwarded


@pytest.mark.parametrize("turns", [
    [[]],
    [[{"role": "developer", "content": "Use plain text."}], [{"role": "user", "content": "Check stock prices."}]],
    [[{"role": "user", "content": "Who won the Canadian federal election?"}]],
])
def test_fresh_gateway_requires_valid_user_prompt(tmp_path, turns):
    gw, handler, sent, forwarded = _gateway(tmp_path)
    with gw:
        for items in turns:
            handler._handle_model({"model": "synthetic", "stream": True, "input": items})
    assert gw.model_requests == 0 and not forwarded and gw.failure == "scope_refused"
    assert [(code, body["error"]) for code, body in sent] == [(400, "scope_refused")] * len(turns)


def test_gateway_tool_turn_proceeds_after_checked_prompt(tmp_path):
    gw, handler, sent, forwarded = _gateway(tmp_path)
    tool_turn = [{"type": "function_call_output", "call_id": "c1", "output": "{}"}]
    with gw:
        for items in ([{"role": "user", "content": "Sepsis lactate in MIMIC-IV."}], tool_turn):
            handler._handle_model({"model": "synthetic", "stream": True, "input": items})
    assert gw.model_requests == 2 and len(forwarded) == 2 and not sent and gw.failure is None


@pytest.mark.parametrize("body", [b"", b'{"x":', b'{"x": 1, "x": 2}', b'{"x": NaN}', b'"\xff"'])
def test_gateway_rejects_invalid_json(body):
    with pytest.raises(ValueError):
        gateway_pi.strict_json(body)


def test_synthetic_stage_never_opens_evaluation_bank(tmp_path, monkeypatch):
    monkeypatch.delenv("S2432_HARNESS_DIR", raising=False)
    monkeypatch.setenv("TMPDIR", str(tmp_path))  # staging rebinds TMPDIR; restore it afterwards
    monkeypatch.setattr(stage_pi, "private_root", lambda root: root.is_relative_to(tmp_path))  # pytest root may be /var/tmp
    bank, real_read = sandbox_pi.s2432_harness_dir() / "questions_baseline_demo.json", Path.read_text
    def spy(path, *args, **kwargs):
        assert path.absolute() != bank, "evaluation bank opened"
        return real_read(path, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", spy)
    meta = stage_pi.stage_synthetic_run("DE1", 1, tmp_path / "run", scratch_parent=tmp_path)
    assert stage_pi.SYNTHETIC_QUESTIONS["DE1"] in real_read(tmp_path / "run/PROMPT.md")
    assert meta["qid"] == "DE1" and classify_scope(stage_pi.SYNTHETIC_QUESTIONS["DE1"]).decision == "in_scope"
    with pytest.raises(ValueError, match="unknown question ID"):
        stage_pi.stage_synthetic_run("ZZ9", 1, tmp_path / "run2", scratch_parent=tmp_path)


@pytest.mark.parametrize("rel", ["harness/questions_baseline_demo.json", "harness/notes.md", "x/../harness/notes.md", "eval_design_s2432/q.json", "x/baseline_s2432/build_ref_v2/r.md", "alias.json"])
def test_synthetic_stage_guard_refuses_eval_paths_before_open(tmp_path, monkeypatch, rel):
    harness, stage, calls = tmp_path / "harness", type("Stage", (), dict(sha256=str, HERE=0, PROJECT=0, SOURCES=0)), []
    for name in (*stage_pi.STAGE_FILES, "questions_baseline_demo.json", "notes.md", "../eval_design_s2432/q.json", "../x/baseline_s2432/build_ref_v2/r.md"):
        (harness / name).parent.mkdir(parents=True, exist_ok=True)
        (harness / name).write_text(name, encoding="utf-8")
    (tmp_path / "alias.json").symlink_to(harness / "questions_baseline_demo.json")
    def fake_stage_pi_run(qid, seed, root, arm):  # every open route is refused before the spied underlying opener runs
        for route in (open, Path.read_text, Path.read_bytes, lambda p: os.open(p, os.O_RDONLY), lambda p: open(os.fsencode(p), "rb")):
            with pytest.raises(ValueError, match="synthetic_stage_eval_path"):
                route(tmp_path / rel)
        return {n: (stage.HERE / n).read_text(encoding="utf-8") for n in stage_pi.STAGE_FILES}  # STAGE_FILES copied
    for mod, name, value in ((stage_pi, "s2432_harness_dir", lambda: harness), (stage_pi, "import_s2432", lambda n: stage), (stage_pi, "stage_pi_run", fake_stage_pi_run), *((m, "open", lambda f, *a, _real=m.open, **k: calls.append(f) or _real(f, *a, **k)) for m in (builtins, io, os))):
        monkeypatch.setattr(mod, name, value)
    assert stage_pi.stage_synthetic_run("DE1", 1, tmp_path / "run", scratch_parent=tmp_path) == {n: n for n in stage_pi.STAGE_FILES}
    assert not any(str(tmp_path / rel) in str(c) for c in calls) and {type(m.open) for m in (builtins, io, os)} == {type(fake_stage_pi_run)}
