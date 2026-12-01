"""Tests for X162 deterministic pre-model non-ICU scope refusal gate."""

import io
import json
from pathlib import Path
import sys
import pytest
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import guard_output
from easyicu.pi_engine.receipts import read_receipt
from easyicu.pi_engine.scope_gate import ScopeDecision, classify_scope, scope_refusal
from easyicu.webserver import jobs
from easyicu.webserver.pi_copilot import service as copilot
from easyicu.webserver.pi_copilot.projections import reject_sensitive_message
from tests.webserver.copilot.test_pi_followup_queue import wait_until
from tests.webserver.copilot.test_registered_source_offer import PROJECT, SESSION, host  # noqa: F401
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/pi_engine"))
import gateway_pi  # noqa: E402

ICU_PROMPTS = [
    "Does early norepinephrine reduce 28-day mortality in ICU sepsis patients in MIMIC-IV?",
    "Compare ICU length of stay across mechanical ventilation durations in ARDS.",
    "Association of vasopressor dose and mean arterial pressure with survival in septic shock.",
    "Build a MIMIC-IV cohort of adult first ICU stays and summarize baseline SOFA scores.",
    "Identify 24-hour lactate trajectories and hazard ratio for ICU death.",
    "Assess 90-day readmission and outpatient follow-up among ICU survivors after discharge.",
    "Compare CRRT use and urine output recovery across HiRID, AUMCdb, and SICdb.",
    "Emulate a target trial of early vs delayed intubation using Fine-Gray competing risks.",
    "Does baseline psoriasis alter AKI risk in critically ill ICU patients?",
    "在 MIMIC-IV 数据库中分析脓毒症休克患者的早期乳酸清除率与 28 天死亡率的关系。",
    "比较重症监护室急性肾损伤（AKI）患者接受连续性肾脏替代治疗（CRRT）的住院病死率。",
    "评估机械通气患者的氧合指数和 PEEP 水平对 ICU 住院时长的影响。",
    "探讨去甲肾上腺素等血管活性药物使用时机与危重患者生存结局的关联。",
    "基于 eICU 数据构建入 ICU 首日乳酸轨迹亚型并进行倾向性评分加权分析。",
    "分析 ICU 存活出院患者的 90 天随访结局和再入院风险因素。",
    "MIMIC-IV表格 | Early-ventilation group | ICU mortality | ＡＫＩ",
]
REFUSE_PROMPTS = [
    ("", "empty_input"),
    ("   \t\n  ", "empty_input"),
    (None, "malformed_input"),
    (b"binary", "malformed_input"),
    ("\x00\x01\x02binary\xff", "malformed_input"),
    ("??? !!! --- 12345", "malformed_input"),
    ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAE=", "malformed_input"),
    ("def broken(icu,:\n    return [1, 2", "malformed_input"),
    ("Write a haiku about autumn leaves.", "non_icu_out_of_scope"),
    ("What is today's AAPL stock price and NASDAQ forecast?", "non_icu_out_of_scope"),
    ("帮我查询今天苹果公司的股票价格和美股大盘走势。", "non_icu_out_of_scope"),
    ("Estimate survival in a cohort recruited from a dermatology clinic.", "non_icu_out_of_scope"),
    ("请给我制定一份皮肤科门诊痤疮护肤和美容治疗方案。", "non_icu_out_of_scope"),
    ("Solve my calculus homework about baking ratios.", "non_icu_out_of_scope"),
    ("帮我写一篇小学语文作文并解答这道数学作业题。", "non_icu_out_of_scope"),
    ("Compare readmissions for non-ICU ward patients.", "non_icu_out_of_scope"),
]


@pytest.mark.parametrize("prompt", ICU_PROMPTS)
def test_icu_prompts_pass(prompt):
    res = classify_scope(prompt, mode="research")
    assert isinstance(res, ScopeDecision) and res.decision == "in_scope"


@pytest.mark.parametrize("prompt,expected_code", REFUSE_PROMPTS)
def test_non_icu_and_malformed_refuse_with_bilingual_copy(prompt, expected_code):
    res = classify_scope(prompt, mode="research")
    assert (res.decision, res.reason_code) == ("refuse", expected_code)
    message = scope_refusal(prompt)["message"]
    assert "Request refused:" in message and "请求已拒绝" in message


@pytest.mark.parametrize("bad_mode", [None, "", "admin", 42])
def test_invalid_mode_fails_closed(bad_mode):
    res = classify_scope("Sepsis mortality in MIMIC-IV", mode=bad_mode)
    assert (res.decision, res.reason_code) == ("refuse", "invalid_mode")


def test_clarify_workspace_and_privacy_guard(tmp_path):
    for text in ("Help me analyze my data.", "帮我分析一下这些数据。"):
        res = classify_scope(text, mode="research")
        assert (res.decision, res.reason_code) == ("clarify", "ambiguous_scope")
    assert classify_scope("Write a haiku about autumn", mode=" workspace ").decision == "in_scope"
    assert classify_scope("def helper(): return 1", mode="workspace").decision == "in_scope"
    assert classify_scope("   ", mode="workspace").reason_code == "empty_input"
    assert classify_scope("\x00bad", mode="workspace").reason_code == "malformed_input"
    refused = scope_refusal("Check AAPL stock prices")
    ctx = ToolContext("s", "r", tmp_path, {}, EngineConfig(engine="pi"), tmp_path / "g.jsonl")
    _, status = guard_output(refused, ctx)
    assert status == "passed"
    reject_sensitive_message(refused["message"])


def test_hosted_pi_refusal_records_receipt_and_makes_zero_model_calls(host, monkeypatch):  # noqa: F811
    service, _ = host
    monkeypatch.setattr(service, "_engine_config_for_session", lambda _: EngineConfig(engine="pi"))
    monkeypatch.setattr(copilot.settings, "load_settings", lambda: {"ai_enabled": True})
    rec = service._get_record(SESSION)
    service._save_record(rec.model_copy(update={"external_llm_opt_in": True}))
    prompts = []
    orig = service.gateway.request
    def spy(method, params, **kw):
        if method == "session.prompt":
            prompts.append(params["message"])
        state = orig(method, params, **kw)
        if method in {"session.state", "session.create"}:
            state["transcript"] = [{"role": "assistant", "content": [{"type": "text", "text": "Earlier reply."}]}]
        return state
    monkeypatch.setattr(service.gateway, "request", spy)
    reply = service.send_message(SESSION, project_id=PROJECT, message="Check AAPL stock prices.", message_origin="typed")
    job = jobs.MANAGER.get(reply["job_id"])
    wait_until(lambda: job.status != "running")
    assert job.status == "done" and prompts == []
    run_dir, receipt = service.engine_run_resource(service.list_engine_runs(PROJECT)[0]["run_id"])
    assert receipt["status"] == "refused" and receipt["scope_refusal"]["reason_code"] == "non_icu_out_of_scope"
    assert read_receipt(run_dir)["scope_refusal"] == receipt["scope_refusal"]
    previous, reply_row = job.result["session"]["transcript"]
    assert previous["content"][0]["text"] == "Earlier reply."
    text = reply_row["content"][0]["text"]
    assert "Request refused:" in text and "请求已拒绝" in text
    replay = service.replay_store.snapshot(session_id=SESSION, project_id=PROJECT)["turns"][-1]
    assert any(ev.get("code") == "pi_scope_refused" and ev.get("error_code") == "non_icu_out_of_scope" for ev in replay["events"])
    ok = service.send_message(SESSION, project_id=PROJECT, message="Analyze sepsis lactate in MIMIC-IV.", message_origin="typed")
    ok_job = jobs.MANAGER.get(ok["job_id"])
    wait_until(lambda: ok_job.status != "running")
    assert ok_job.status == "done" and len(prompts) == 1


@pytest.mark.parametrize("text,blocked", [
    ("Write a haiku about autumn.", True),
    ("def broken(x,:\n return [", True),
    ("\x00\x01bad", True),
    ("Evaluate AKI and vasopressors in eICU.", False),
])
def test_headless_gateway_scope_gate_blocks_before_model(tmp_path: Path, text: str, blocked: bool):
    sink = io.StringIO()
    with gateway_pi.PiGateway(
        "", run=tmp_path, stage={}, config=EngineConfig(engine="pi"), allowed_tools=set(),
        model="synthetic", stub=True, relay=None, api_key=None, proxy_env=None, node_bin=None,
        pi_modules=None, event_sink=sink, guard_sink=sink, events_cls=dict, utc_now_fn=lambda: "2026-01-01T00:00:00Z",
        source_override={},
    ) as gw:
        handler = object.__new__(gateway_pi._PiGatewayHandler)
        handler.server, sent, streamed = gw, [], []
        handler._send = lambda code, _mime, body=None: sent.append((code, json.loads(body)))
        handler._stream_sse = lambda *_: streamed.append(True)
        handler._handle_model({"model": "synthetic", "stream": True, "input": [{"role": "user", "content": "ICU study"}, {"role": "user", "content": text}]})
        if blocked:
            assert gw.model_requests == 0 and not streamed and sent[0][0] == 400
            assert sent[0][1]["error"] == "scope_refused" and gw.failure == "scope_refused"
            assert json.loads(sink.getvalue().splitlines()[0])["type"] == "scope.refused"
        else:
            assert gw.model_requests == 1 and streamed and not sent
