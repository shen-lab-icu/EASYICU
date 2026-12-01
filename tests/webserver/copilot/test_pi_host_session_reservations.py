"""Live host RPC coverage for overlapping opens and delayed prompt delivery."""

import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import pytest

from easyicu.webserver import jobs, settings
from easyicu.webserver.pi_copilot.contracts import PiCopilotError, PiSessionRecord, ToolExecutionContext
from easyicu.webserver.pi_copilot.gateway import PiGatewayClient
from easyicu.webserver.pi_copilot.service import PiCopilotService
from tests.support.wait import wait_until

APP = Path(__file__).resolve().parents[3] / "src/easyicu/webserver/pi_copilot/node_app"

@pytest.fixture
def gateway(tmp_path, monkeypatch):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is unavailable")
    client = PiGatewayClient(
        app_dir=APP, session_dir=tmp_path / "sessions", environ={
            "PATH": str(Path(node).parent), "TMPDIR": str(tmp_path),
            "EASYICU_PI_API_KEY": "synthetic", "EASYICU_PI_MODEL": "synthetic",
            "EASYICU_PI_MAX_OPEN_SESSIONS": "1",
        }, tool_executor=lambda *args: {"status": "ok", "details": {}},
    )
    status = "node_available node_version_supported entrypoint_available dependency_installed lockfile_present runtime_integrity_verified api_key_configured provider_connection_verified"
    monkeypatch.setattr(client, "installation_status", lambda: dict.fromkeys(status.split(), True))
    child_env = client._child_environment()
    sdk = Path(__file__).with_name("synthetic_lifecycle_sdk.mjs").as_uri()
    monkeypatch.setattr(client, "_child_environment", lambda: {
        **child_env, "NODE_OPTIONS": f"--import={sdk}", "POLICY_TEST_SDK_PRELOAD": "1",
    })
    try:
        yield client
    finally:
        client.close()


def test_pending_create_reserves_capacity_and_failure_releases_it(gateway):
    request, directory = gateway.request, gateway.session_dir
    with pytest.raises(PiCopilotError) as invalid:
        request("session.create", {"session_id": "invalid", "model": ""})
    assert invalid.value.code == "pi_session_model_unavailable"
    with ThreadPoolExecutor() as executor:
        pending = executor.submit(request, "session.create", {"session_id": "first", "model": "delayed"})
        try:
            wait_until((directory / "sdk-entered").is_file, timeout=5)
            with pytest.raises(PiCopilotError) as blocked:
                request("session.create", {"session_id": "second"})
            assert (blocked.value.code, blocked.value.status_code) == ("pi_shell_session_capacity", 429)
        finally:
            (directory / "sdk-release").touch()
        assert pending.result(timeout=5)["message_count"] == 0
    events = []
    state = request(
        "session.prompt", {"session_id": "first", "message": "Start"}, event_sink=events.append,
        tool_context=ToolExecutionContext(session=PiSessionRecord(session_id="first")),
    )
    assert [event["status"] for event in events if event["type"] == "tool_end"] == ["ok"]
    assert state["message_count"] == 2


@pytest.mark.parametrize("suffixes", ["a", "ab"], ids=["long-single", "shared-prefix"])
def test_opaque_sdk_call_ids(gateway, monkeypatch, suffixes):
    tool, events = "easyicu_inspect_context", []
    context = ToolExecutionContext(session=PiSessionRecord(session_id="opaque"))

    def review(_tool, call_id, _live, release):
        release({"status": "ok", "code": call_id[-1]})
        return True

    context.review_gate = review
    monkeypatch.setattr(gateway, "_tool_executor", lambda name, *_: (
        {"error_code": "pi_review_required"} if name == tool else {"status": "ok"}
    ))
    gateway.request("session.create", {"session_id": "opaque", "model": f"opaque-{suffixes}"})
    state = gateway.request("session.prompt", {"session_id": "opaque", "message": "Start"},
                            event_sink=events.append, tool_context=context)
    calls = [event for event in events if event.get("tool_name") == tool]
    ids = ["x" * 160 + suffix for suffix in suffixes]
    assert [event["tool_call_id"] for event in calls if event["type"] == "tool_start"] == ids
    assert [event["tool_call_id"] for event in calls if event["type"] == "tool_progress"] == ids[::-1]
    assert [(event["tool_call_id"], event["code"]) for event in calls if event["type"] == "tool_end"] == [
        (call_id, call_id[-1]) for call_id in ids[::-1]
    ]
    assert [row["content"][0]["tool_call_id"] for row in state["transcript"] if row["role"] == "tool"] == ids[::-1]


def test_service_admission_pins_until_prompt_delivery(gateway, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "load_settings", lambda: {"ai_enabled": True})
    service = PiCopilotService(store_path=tmp_path / "sessions.json", gateway=gateway)
    create = {"project_id": "project", "agent_mode": "workspace", "external_llm_opt_in": True}
    session_id = service.create_session(**create)["session"]["session_id"]
    waiting, deliver = threading.Event(), threading.Event()
    request = gateway.request

    def pause_prompt(method, params, **kwargs):
        if method == "session.prompt":
            waiting.set()
            assert deliver.wait(5)
        return request(method, params, **kwargs)

    monkeypatch.setattr(gateway, "request", pause_prompt)
    submitted = service.send_message(session_id, project_id="project", message="Start")
    try:
        assert waiting.wait(5)
        gateway.maintain_sessions(memory_pressure="soft")
        with pytest.raises(PiCopilotError) as blocked:
            service.create_session(**create)
        assert (blocked.value.code, blocked.value.status_code) == ("pi_shell_session_capacity", 429)
    finally:
        deliver.set()
    job = jobs.MANAGER.get(submitted["job_id"])
    wait_until(lambda: job.status != "running", timeout=5)
    assert job.status == "done", job.error
    service.create_session(**create)
    assert service._ensure_open(service._get_record(session_id))["message_count"] == 2


def test_release_timeout_does_not_strand_capacity(gateway, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "load_settings", lambda: {"ai_enabled": True})
    service = PiCopilotService(store_path=tmp_path / "sessions.json", gateway=gateway)
    create = {"project_id": "project", "agent_mode": "workspace", "external_llm_opt_in": True}
    session_id = service.create_session(**create)["session"]["session_id"]
    request, directory = gateway.request, gateway.session_dir
    clock = directory / "lease-clock"
    renewed, release_lost = threading.Event(), threading.Event()
    with pytest.raises(PiCopilotError, match="invalid turn reservation"):
        request("session.create", {"session_id": "second", "reservation": ""})
    assert request("session.state", {"session_id": session_id})["message_count"] == 0
    assert request("session.renew", {}) == {"renewed": False}

    def lose_release(method, params, **kwargs):
        if method == "session.release":
            release_lost.set()
            raise PiCopilotError("pi_gateway_timeout", "synthetic timeout", status_code=504)
        result = request(method, params, **kwargs)
        if method == "session.renew" and result["renewed"]:
            renewed.set()
        return result

    monkeypatch.setattr(gateway, "request", lose_release)
    sidecar_pid = request("runtime.memory")["pid"]
    with ExitStack() as reservation:
        service._ensure_open(service._get_record(session_id), reservation=reservation)
        clock.write_text("30000")
        assert renewed.wait(20)
        clock.write_text("65000")
    assert release_lost.is_set()
    with pytest.raises(PiCopilotError) as blocked:
        service.create_session(**create)
    assert (blocked.value.code, blocked.value.status_code) == ("pi_shell_session_capacity", 429)

    params = {"session_id": session_id, "message": "Hold",
              "intent": "report_host_study_extraction", "host_receipt": {}}
    with ThreadPoolExecutor() as executor:
        pending = executor.submit(request, "session.prompt", params)
        try:
            wait_until((directory / "sdk-entered").is_file, timeout=5)
            clock.write_text("130000")
            gateway.maintain_sessions(memory_pressure="soft")
            with pytest.raises(PiCopilotError) as active:
                service.create_session(**create)
            assert (active.value.code, active.value.status_code) == ("pi_shell_session_capacity", 429)
        finally:
            (directory / "sdk-release").touch()
        assert pending.result(timeout=5)["message_count"] == 2
    assert service.create_session(**create)["ok"]
    assert request("runtime.memory")["pid"] == sidecar_pid
