"""TA36: on the Pi engine only the host-issued source action binds run.source.

Synthetic registry metadata only; no export directory or patient rows.
"""

from easyicu.pi_engine.contracts import EngineConfig
from easyicu.webserver.pi_copilot import service as copilot
from tests.webserver.copilot.test_pi_followup_queue import wait_until
from tests.webserver.copilot.test_registered_source_offer import (  # noqa: F401
    PROJECT,
    SESSION,
    _use,
    host,
)

CONFIRM_TEXT = "确认使用 EasyICU 中已准备好的 eICU v2.0 数据导出"


def _turn_source(service, message):
    reply = service.send_message(
        SESSION, project_id=PROJECT, message=message, message_origin="typed"
    )
    job = copilot.jobs.MANAGER.get(reply["job_id"])
    wait_until(lambda: job.status != "running")
    assert job.status == "done"
    return dict(service.gateway.tool_contexts[-1].pi_engine_receipt.run.source)


def _pi(service, monkeypatch):
    monkeypatch.setattr(
        service, "_engine_config_for_session", lambda _: EngineConfig(engine="pi")
    )
    monkeypatch.setattr(copilot.settings, "load_settings", lambda: {"ai_enabled": True})
    record = service._get_record(SESSION)
    service._save_record(record.model_copy(update={"external_llm_opt_in": True}))


def test_typed_source_action_binds_the_pi_run_source(host, monkeypatch):  # noqa: F811
    service, _ = host
    _pi(service, monkeypatch)
    assert _use(service)["session"]["data_source_authorization"]["status"] == (
        "confirmed"
    )
    source = _turn_source(service, "Describe the cohort.")
    assert source == {
        "path": "/synthetic/private/src_best",
        "database": "eicu",
        "format": "auto",
    }


def test_confirmation_text_without_the_action_binds_nothing(host, monkeypatch):  # noqa: F811
    service, registry = host
    _pi(service, monkeypatch)
    # The study is already bound to the exact validated export, so only the
    # missing host action stands between this text and source authority.
    row = registry["sources"][0]
    record = service._get_record(SESSION)
    context = copilot.study_contexts.upsert_context(
        {
            "id": record.binding.study_context_id,
            "data_source": {"path": row["path"], "database": row["database"]},
        },
    )
    service._save_record(
        record.model_copy(update={"binding": service._binding_for_context(context)})
    )
    assert service._registered_source_reference(context) is not None
    assert _turn_source(service, CONFIRM_TEXT) == {}
    after = service._get_record(SESSION).data_source_authorization
    assert after.status == "pending" and after.confirmed_at is None
