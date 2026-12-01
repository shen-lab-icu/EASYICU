"""Explanation recovery keeps original failures, budget ownership and grants."""
from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from easyicu.webserver.pi_copilot import service as service_module
from easyicu.webserver.pi_copilot.contracts import PiCopilotError
from easyicu.webserver.pi_copilot.reply_continuation import project_recovery_state, public_state, retry_unstarted_reply, validation_context
from easyicu.webserver.pi_copilot.resource_lifecycle import WebMemoryAdmission
from easyicu.webserver.pi_copilot.service import PiCopilotService
from tests.webserver.copilot.pi_copilot_contract_fixtures import study_state as _study_state
from tests.support.pi_reply_continuation import ContinuationGateway, RetryGateway, setup_service

study_state = _study_state


@pytest.mark.parametrize(
    ("gateway_type", "recovery_method", "rpc"),
    [
        (ContinuationGateway, "continue_reply", "session.continue_reply"),
        (RetryGateway, "retry_unstarted_reply", "session.retry_failed_turn"),
    ],
)
def test_recovery_tool_events_share_the_session_handle(tmp_path, study_state, gateway_type, recovery_method, rpc):
    raw_call_id = "host_study_extraction_9b80fa4c2031"
    start = {"type": "tool_start", "tool_name": "easyicu_read_project_file", "tool_call_id": raw_call_id}
    progress = {**start, "type": "tool_progress"}
    end = {**start, "type": "tool_end", "status": "ok", "code": "ok"}

    class RecoveryEventGateway(gateway_type):
        def request(self, method, params, **kwargs):
            if method == rpc:
                for event in (start, progress, end):
                    kwargs["event_sink"](event)
            return super().request(method, params, **kwargs)

    service, _, session_id = setup_service(tmp_path, RecoveryEventGateway)
    scope = {"session_id": session_id, "project_id": "recovery-project"}
    record = service._get_record(session_id)
    record.last_turn_allowed_actions = ["workspace_write"]
    service._save_record(record)
    service.replay_store.append_event(**scope, job_id="original-failed-job", event=start)
    submitted = getattr(service, recovery_method)(**scope, source_error_entry_id="failed-entry")
    job = service_module.jobs.MANAGER.get(submitted["job_id"])
    deadline = time.monotonic() + 5
    while job.status == "running" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert job.status == "done", job.error

    live = [item["event"] for item in job.events if item.get("type") == "pi_event" and "tool_call_id" in item["event"]]
    original, recovery = service.replay_store.snapshot(**scope)["turns"]
    reopened = type(service.replay_store)(service.replay_store.root).snapshot(**scope)["turns"]
    assert reopened == [original, recovery]
    handle = original["events"][0]["tool_call_id"]
    assert handle.startswith("call-") and raw_call_id not in handle
    expected = [(event["type"], handle) for event in (start, progress, end)]
    for events in (live, recovery["events"]):
        assert [(event["type"], event["tool_call_id"]) for event in events if "tool_call_id" in event] == expected




def test_continuation_job_has_no_tool_context_and_keeps_original_failed_replay(tmp_path, study_state, monkeypatch):
    service, gateway, session_id = setup_service(tmp_path)
    monkeypatch.setattr(service, "memory_admission", WebMemoryAdmission())
    monkeypatch.setattr(service.memory_admission, "status", lambda **_: {"pressure": "soft"})
    maintenance = []
    gateway.maintain_sessions = lambda **kwargs: maintenance.append(kwargs)
    submitted = service.continue_reply(session_id, project_id="recovery-project", source_error_entry_id="failed-entry")
    assert maintenance == [{"exclude_session_id": session_id, "memory_pressure": "soft"}]
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = service_module.jobs.MANAGER.get(submitted["job_id"])
        if job.status != "running":
            break
        time.sleep(0.01)
    assert job.status == "done", job.error
    assert submitted["source_job_id"] == "original-failed-job"
    calls = [(method, params, context) for method, params, context in gateway.calls if method == "session.continue_reply"]
    assert len(calls) == 1
    assert calls[0][2] is None
    assert set(calls[0][1]) == {"session_id", "source_error_entry_id", "validation_context"}
    assert not any(method in {"session.prompt", "session.regenerate"} for method, _, _ in gateway.calls)
    record = service._get_record(session_id)
    assert record.last_turn_allowed_actions == []
    assert record.last_turn_status == "done"
    assert record.active_message_job_id is None
    replay = service.replay_store.snapshot(session_id=session_id, project_id="recovery-project")
    assert replay["turns"][0]["status"] == "failed"
    assert replay["turns"][0]["allowed_actions"] == ["workspace_write"]
    assert replay["turns"][1]["kind"] == "reply_continuation"
    assert replay["turns"][1]["source_job_id"] == "original-failed-job"
    assert replay["turns"][1]["status"] == "done"
    assert replay["turns"][1]["allowed_actions"] == []
    assert job.result["session"]["transcript"][0]["error_code"] == "pi_model_provider_unavailable"
    assert job.result["session"]["reply_continuation"]["available"] is False


@pytest.mark.parametrize("reason", ["pi_reply_continuation_tool_outcome_unknown", "pi_shell_message_provider_call_budget_exhausted"])
def test_unknown_or_exhausted_continuation_never_submits_a_job(tmp_path, study_state, reason):
    service, gateway, session_id = setup_service(tmp_path)
    gateway.blocked_reason = reason
    with pytest.raises(PiCopilotError) as caught:
        service.continue_reply(session_id, project_id="recovery-project", source_error_entry_id="failed-entry")
    assert caught.value.code == reason
    assert session_id not in service._busy_sessions
    assert not any(method == "session.continue_reply" for method, _, _ in gateway.calls)
    assert service._get_record(session_id).last_message_job_id == "original-failed-job"


def test_continuation_rejects_stale_target_and_project_mismatch(tmp_path, study_state):
    service, gateway, session_id = setup_service(tmp_path)
    for project_id, error_id in [("different-project", "failed-entry"), ("recovery-project", "old-entry")]:
        with pytest.raises(PiCopilotError):
            service.continue_reply(session_id, project_id=project_id, source_error_entry_id=error_id)
    assert not any(method == "session.continue_reply" for method, _, _ in gateway.calls)


def test_validation_context_uses_only_current_exact_sha_qa_and_retains_failure():
    calls = []
    class Workspace:
        changed = False
        def preview_file(self, project, file, *, checked_sha256):
            calls.append((project, file, checked_sha256))
            if self.changed:
                raise ValueError("stale hash")
    workspace = Workspace()
    service = SimpleNamespace(workspace=workspace, runtime_qa=SimpleNamespace(read=lambda *args: {"status": "failed"}))
    record = SimpleNamespace(project_id="project")
    state = {"completed_resources": [{"file": "brief.html", "sha256": "a" * 64}],
             "resources_complete": True, "completed_resource_total": 1}
    assert validation_context(service, record, state)["status"] == "failed"
    assert calls == [("project", "brief.html", "a" * 64)]
    workspace.changed = True
    assert validation_context(service, record, state)["status"] == "not_checked"


@pytest.mark.parametrize("resources_complete,total", [(False, 9), (True, 9), (False, 1)])
def test_incomplete_artifact_identity_or_truncated_coverage_cannot_be_called_passed(resources_complete, total):
    service = SimpleNamespace(workspace=SimpleNamespace(preview_file=lambda *args, **kwargs: {}),
                              runtime_qa=SimpleNamespace(read=lambda *args: {"status": "complete"}))
    state = {"completed_resources": [{"file": "brief.html", "sha256": "a" * 64}],
             "resources_complete": resources_complete, "completed_resource_total": total}
    assert validation_context(service, SimpleNamespace(project_id="project"), state)["status"] == "not_checked"


@pytest.mark.parametrize("failure", ["save", "finish_replay"])
def test_persistence_failure_still_releases_continuation_admission(tmp_path, study_state, monkeypatch, failure):
    service, gateway, session_id = setup_service(tmp_path)
    if failure == "save":
        save = service._save_record
        def fail_on_terminal(record):
            if record.last_turn_status == "done":
                raise RuntimeError("injected_terminal_save_failure")
            return save(record)
        monkeypatch.setattr(service, "_save_record", fail_on_terminal)
    else:
        monkeypatch.setattr(service.replay_store, "finish_turn", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("injected_replay_finish_failure")))
    submitted = service.continue_reply(session_id, project_id="recovery-project", source_error_entry_id="failed-entry")
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = service_module.jobs.MANAGER.get(submitted["job_id"])
        if job.status != "running":
            break
        time.sleep(0.01)
    assert job.status == "failed"
    assert "injected_" in job.error
    assert session_id not in service._busy_sessions
    assert session_id not in service._active_message_jobs


def test_workspace_first_turn_is_not_forced_through_research_clarification(tmp_path, study_state, monkeypatch):
    service, gateway, session_id = setup_service(tmp_path)
    gateway.ready = False
    monkeypatch.setattr(service_module, "build_project_workflow_projection", lambda **kwargs: SimpleNamespace(workflow=SimpleNamespace(current_stage="idea")))
    submitted = service.send_message(session_id, project_id="recovery-project", message="请保存一个HTML页面", allowed_actions=["workspace_write"])
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = service_module.jobs.MANAGER.get(submitted["job_id"])
        if job.status != "running":
            break
        time.sleep(0.01)
    prompt = next(params for method, params, _ in gateway.calls if method == "session.prompt")
    assert "intent" not in prompt


def test_continue_route_rejects_new_prompt_grants_or_browser_supplied_qa(monkeypatch):
    from easyicu.webserver.app import app
    from easyicu.webserver.routes import pi_copilot as routes
    received = []
    monkeypatch.setattr(routes, "get_pi_copilot_service", lambda: SimpleNamespace(continue_reply=lambda *args, **kwargs: received.append((args, kwargs)) or {"ok": True}))
    client = TestClient(app)
    url = "/api/copilot/pi/sessions/pi_test/continue-reply"
    base = {"project_id": "project", "source_error_entry_id": "failed"}
    for extra in [{"message": "redo original"}, {"allowed_actions": ["workspace_write"]}, {"validation_context": {"status": "passed"}}]:
        assert client.post(url, json={**base, **extra}).status_code == 422
    assert received == []
    assert client.post(url, json=base).status_code == 200
    assert received[0] == (("pi_test",), base)




def test_unstarted_retry_reuses_only_original_routine_workspace_permission_and_keeps_failed_attempt(tmp_path, study_state):
    service, gateway, session_id = setup_service(tmp_path, RetryGateway)
    record = service._get_record(session_id)
    record.last_turn_allowed_actions = ["workspace_write", "provider_run", "run", "mcp_read", "configure"]
    service._save_record(record)
    submitted = retry_unstarted_reply(service, session_id, project_id="recovery-project", source_error_entry_id="failed-entry")
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = service_module.jobs.MANAGER.get(submitted["job_id"])
        if job.status != "running":
            break
        time.sleep(0.01)
    assert job.status == "done", job.error
    retry_call = next((params, context) for method, params, context in gateway.calls if method == "session.retry_failed_turn")
    assert retry_call[1].allowed_actions == frozenset({"workspace_write"})
    assert not any(method in {"session.prompt", "session.regenerate"} for method, _, _ in gateway.calls)
    replay = service.replay_store.snapshot(session_id=session_id, project_id="recovery-project")
    assert [(t.get("kind"), t["status"]) for t in replay["turns"]] == [(None, "failed"), ("workspace_retry", "done")]
    assert replay["turns"][-1]["source_job_id"] == "original-failed-job"
    assert service._get_record(session_id).last_turn_allowed_actions == ["workspace_write"]
    assert [method for method, _, _ in gateway.calls[-2:]] == ["session.retry_failed_turn", "session.release"]


@pytest.mark.parametrize("drift", ["missing_source", "wrong_assistant", "connection", "cancelled"])
def test_retry_requires_pinned_connection_exact_failed_assistant_and_original_host_attempt(tmp_path, study_state, monkeypatch, drift):
    service, gateway, session_id = setup_service(tmp_path, RetryGateway)
    record = service._get_record(session_id)
    record.last_turn_allowed_actions = ["workspace_write"]
    if drift == "missing_source":
        record.last_message_job_id = "unrecorded-job"
    elif drift == "wrong_assistant":
        service.replay_store.finish_turn(session_id=session_id, project_id="recovery-project", job_id="original-failed-job", status="failed", assistant_entry_id="unrelated-assistant")
    elif drift == "connection":
        monkeypatch.setattr(service, "_conversation_connection_sha256", lambda _: "different-connection")
    else:
        record.last_turn_status = "cancelled"
    service._save_record(record)
    state = project_recovery_state(service, record, gateway.request("session.state", {"session_id": session_id}))
    assert state["available"] is False and state["recovery_kind"] == "blocked"
    with pytest.raises(PiCopilotError):
        retry_unstarted_reply(service, session_id, project_id="recovery-project", source_error_entry_id="failed-entry")
    assert not any(method == "session.retry_failed_turn" for method, _, _ in gateway.calls)
    assert session_id not in service._busy_sessions


def test_no_failed_sdk_reply_after_host_timeout_does_not_offer_a_new_operation(tmp_path, study_state):
    service, gateway, session_id = setup_service(tmp_path)
    record = service._get_record(session_id)
    state = project_recovery_state(service, record, {"reply_continuation": {
        "available": False, "recovery_kind": "none", "reason_code": "pi_reply_continuation_no_failed_reply"}})
    assert state["reason_code"] == "pi_workspace_recovery_terminal_state_unconfirmed"
    assert state["available"] is False


@pytest.mark.parametrize("kind,mutation,budget", [
    ("retry_unstarted", "completed", "available"),
    ("retry_unstarted", "not_started", "unverified"),
    ("continue_explanation", "unconfirmed", "available"),
    ("continue_explanation", "completed", "exhausted"),
])
def test_inconsistent_recovery_capabilities_fail_closed(kind, mutation, budget):
    state = public_state({"available": True, "recovery_kind": kind, "mutation_state": mutation, "budget_state": budget})
    assert not state["available"] and state["recovery_kind"] == "blocked"


def test_confirmed_read_failure_does_not_replace_completed_writes_or_spent_budget():
    state = public_state({"available": False, "recovery_kind": "blocked", "mutation_state": "completed",
        "budget_state": "exhausted", "reason_code": "pi_shell_message_provider_call_budget_exhausted", "read_error_count": 2})
    assert state["mutation_state"] == "completed"
    assert state["budget_state"] == "exhausted"
    assert state["reason_code"] == "pi_shell_message_provider_call_budget_exhausted"
    assert state["read_error_count"] == 2
    assert not state["available"]
