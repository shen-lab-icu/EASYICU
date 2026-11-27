import json
from unittest.mock import Mock
import pytest
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.receipts import RECEIPT_FILE, RunReceipt, read_receipt
from easyicu.pi_engine.workspace import EngineWorkspace
from easyicu.webserver.pi_copilot import service as copilot
from tests.webserver.copilot import test_pi_copilot_turn_authority as legacy
from tests.webserver.copilot.test_pi_followup_queue import wait_until
from tests.webserver.copilot.test_registered_source_offer import (
    PROJECT,
    SESSION,
    _use,
    host,
)  # noqa: F401

CONFIRMATIONS = (
    legacy.test_explicit_prepared_source_choice_is_recognized.pytestmark[0].args[1]
    + (
        legacy.test_prepared_source_confirmation_survives_unrelated_clause_negation.pytestmark[
            0
        ].args[1]
    )
)
GRANTS = legacy.test_explicit_extraction_confirmation_grants_one_turn.pytestmark[
    0
].args[1]
REPLAN = legacy.test_explicit_regenerate_research_plan_grants_provider_run.pytestmark[
    0
].args[1][0]
REPORT = "请修改报告中的结论。"


@pytest.mark.parametrize(
    "mode,message",
    [
        *(("prompt", s) for s in (*CONFIRMATIONS, GRANTS[0], REPLAN, REPORT)),
        ("busy", GRANTS[0]),
        ("regenerate", GRANTS[-1]),
        ("path", ""),
        ("question", "How does lactate predict mortality in eICU?"),
    ],
)
def test_pi_text_has_no_authority(host, monkeypatch, tmp_path, mode, message):  # noqa: F811
    service, registry = host
    monkeypatch.setattr(
        service, "_engine_config_for_session", lambda _: EngineConfig(engine="pi")
    )
    monkeypatch.setattr(copilot.settings, "load_settings", lambda: {"ai_enabled": True})
    infer, confirm = (
        Mock(wraps=copilot.infer_explicit_turn_actions),
        Mock(wraps=service._confirm_registered_source_selected_in_turn),
    )
    monkeypatch.setattr(copilot, "infer_explicit_turn_actions", infer)
    monkeypatch.setattr(service, "_confirm_registered_source_selected_in_turn", confirm)
    record = service._get_record(SESSION)
    if mode == "prompt":
        source = registry["sources"][0]
        source["path"] = str(tmp_path / "synth")
        context = copilot.study_contexts.upsert_context(
            {
                "id": record.binding.study_context_id,
                "data_source": {"path": source["path"], "database": source["database"]},
            },
        )
        record.binding = service._binding_for_context(context)
        assert service._registered_source_reference(context) is not None
    service._save_record(record.model_copy(update={"external_llm_opt_in": True}))
    options = {"queue_if_busy": mode == "busy", "message_origin": "typed"}
    if mode == "busy":
        service._busy_sessions.add(SESSION)
    if mode == "regenerate":
        monkeypatch.setattr(
            service, "_validated_regenerate_study_context_snapshot", Mock()
        )
        options.update(
            regenerate_user_entry_id="entry-user-1",
            regeneration_intent="replace_plan_response_preserve_study",
        )
    if mode == "path":
        message = registry["sources"][0]["path"] = str(tmp_path / "synth")
    reply = service.send_message(
        SESSION,
        project_id=PROJECT,
        message=message,
        allowed_actions=() if mode == "busy" else ("configure",),
        **options,
    )
    if mode != "busy":
        job = copilot.jobs.MANAGER.get(reply["job_id"])
        wait_until(lambda: job.status != "running")
        assert (
            job.status == "done"
            and not service.gateway.tool_contexts[-1].pi_engine_receipt.run.source
        )
    after = service._get_record(SESSION)
    assert (infer.call_count, confirm.call_count, after.last_turn_allowed_actions) == (
        0,
        0,
        [],
    )
    assert after.data_source_authorization == record.data_source_authorization
    assert (
        _use(service)["session"]["data_source_authorization"]["status"] == "confirmed"
    )


def test_mount_confirm_points():
    for disabled in ((), ("questionnaire",)):
        params = copilot.PiCopilotService._engine_session_params(
            EngineConfig(engine="pi", disabled_tools=disabled)
        )
        assert any(
            p.endswith("confirm_points.ts") for p in params["pi_engine"]["extensions"]
        ) == (not disabled)


def test_receipt_keeps_typed_confirmation(tmp_path):
    run = EngineWorkspace(tmp_path, "synth", "study").create_run(
        "session", "job", {}, EngineConfig(engine="pi")
    )
    receipt = RunReceipt(run, {}, {"pe_data_build_table"})
    cp = {"point": "export", "payload": {"deliverables": ["synth_fig"]}}
    (run.workspace / RECEIPT_FILE).write_text(json.dumps({"confirmations": [cp]}))
    receipt.record_tool("pe_data_build_table", {"status": "ok", "guard": "passed"})
    receipt.finish("done")
    saved = read_receipt(run.workspace)
    assert (saved["confirmations"], saved["status"], len(saved["tools_called"])) == (
        [cp],
        "done",
        1,
    )
