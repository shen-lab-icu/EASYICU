from __future__ import annotations

import json
from http.cookies import SimpleCookie
from types import SimpleNamespace

import pytest
from fastapi import Request, Response

from easyicu.webserver import codex_account_sessions as accounts
from easyicu.webserver.pi_copilot import provider_config, service


OLDER = "gpt-5.6-luna"
NEWER = "gpt-6-luna"
MANUAL = "synthetic-chat"
VARIANTS = [f"{NEWER}-{suffix}" for suffix in (
    "image", "review", "auto", "audio", "realtime", "embedding", "moderation", "preview",
)]


class CatalogRuntime:
    def __init__(self, **kwargs):
        self.logged_in = False
        self.catalog = []
        self.callable_models = set()
        self.probes = []
        self.notification_count = 0
        self.notifications = []
        self.expected_prompt = "Reply with READY."

    def request(self, method, params, *, timeout):
        if method == "account/read":
            return {"account": {"type": "chatgpt"} if self.logged_in else None}
        if method == "account/login/start":
            return {"loginId": "synthetic-login", "authUrl": "https://auth.openai.com/authorize"}
        if method == "model/list":
            return {"data": [{"id": model} for model in self.catalog]}
        if method == "thread/start":
            assert params["ephemeral"] is True
            self.probes.append(params["model"])
            if params["model"] not in self.callable_models:
                raise accounts.CodexAppServerError("synthetic_unavailable")
            return {"model": params["model"], "thread": {"id": "probe-thread"}}
        if method == "turn/start":
            assert params["input"] == [{"type": "text", "text": self.expected_prompt}]
            return {"turn": {"id": "probe-turn"}}
        if method == "turn/interrupt":
            return {}
        raise AssertionError(method)

    def wait_for_notification(self, predicate, **kwargs):
        item = {"method": "turn/completed", "params": {
            "threadId": "probe-thread", "turn": {"id": "probe-turn", "status": "completed", "items": [
                {"type": "agentMessage", "text": "READY"},
            ]},
        }}
        assert predicate(item)
        return item

    def notifications_since(self, after=0):
        return self.notifications[after:]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def close(self):
        pass


def browser_request(cookie=""):
    return Request({"type": "http", "scheme": "http", "path": "/", "server": ("localhost", 80),
                    "headers": [(b"cookie", cookie.encode())]})


@pytest.fixture
def account(monkeypatch, tmp_path):
    runtime = CatalogRuntime()
    monkeypatch.setattr(accounts, "_sessions_root", lambda: tmp_path)
    monkeypatch.setattr(accounts, "CodexAppServerRuntime", lambda **kwargs: runtime)
    response = Response()
    accounts.start_login(browser_request(), response)
    cookie = SimpleCookie(response.headers["set-cookie"])[accounts.COOKIE_NAME]
    runtime.logged_in = True
    yield browser_request(f"{cookie.key}={cookie.value}"), runtime
    accounts.shutdown_all()


@pytest.mark.parametrize("unavailable, expected", [(False, NEWER), (True, OLDER)], ids=["highest", "fallback"])
def test_relay_picker_probes_the_live_catalog(monkeypatch, unavailable, expected):
    requests = []

    def transport(method, url, headers, body, timeout):
        assert timeout > 0
        if method == "GET":
            assert url.endswith("/v1/models")
            return 200, {"data": [{"id": model} for model in [OLDER, NEWER, *VARIANTS]]}
        assert url.endswith("/v1/chat/completions")
        requests.append(body["model"])
        if unavailable and body["model"] == NEWER:
            return 404, {}
        return 200, {"choices": [{"message": {"content": "READY"}}]}

    monkeypatch.setattr(provider_config, "_default_verification_transport", transport)
    monkeypatch.setattr(service.settings, "update_settings", lambda *_: None)
    picker = object.__new__(service.PiCopilotService)
    picker.provider_store = SimpleNamespace(
        resolved_config=lambda: None,
        make_connection_config=provider_config.PiProviderConfigStore.make_config,
    )
    payload = picker.discover_provider_models(provider="easyicu-local", api_key="synthetic-key",
        base_url="http://127.0.0.1:8317/v1", api_transport="openai-completions", enable_ai=True)
    assert payload["recommended"] == expected
    assert requests == ([NEWER, OLDER] if unavailable else [NEWER])


def wait_for_recommendation(request):
    managed = accounts._runtime_for(accounts._coordinates(accounts._request_token(request), create=False))
    if managed.catalog_update:
        managed.catalog_update.result(timeout=2)
    worker = managed.recommendation_update
    assert worker is not None
    worker.join(timeout=2)
    assert not worker.is_alive()


def refresh_catalog(request, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(accounts, "_MODEL_CATALOG_TTL_SECONDS", 0)
        accounts.models(request)
        wait_for_recommendation(request)


def test_login_and_refresh_replace_only_an_untouched_default(account, monkeypatch):
    request, runtime = account
    runtime.catalog = [OLDER, *VARIANTS]
    runtime.callable_models = {OLDER, NEWER}
    assert accounts.status(request)["authentication_verified"] is True
    wait_for_recommendation(request)
    assert accounts.status(request)["model_selection"] == {"model": OLDER, "source": "recommended"}
    runtime.catalog.append(NEWER)
    refresh_catalog(request, monkeypatch)
    state = accounts.models(request)
    assert state["model_selection"] == {"model": NEWER, "source": "recommended"}
    assert next(row["id"] for row in state["models"] if row["is_default"]) == NEWER
    assert accounts.validated_model_for_request(request, "") == NEWER
    assert accounts.validated_model_for_request(request, OLDER, source="recommended") == NEWER


def test_manual_selection_survives_refresh_and_restart(account):
    request, runtime = account
    runtime.catalog = [OLDER, NEWER, MANUAL]
    runtime.callable_models = {NEWER}
    assert accounts.validated_model_for_request(request, MANUAL) == MANUAL
    accounts.shutdown_all()
    runtime.catalog.remove(MANUAL)
    state = accounts.models(request)
    assert state["model_selection"] == {"model": MANUAL, "source": "user"}
    assert runtime.probes == []
    with pytest.raises(accounts.CodexAccountSessionError, match="codex_auth_model_unavailable"):
        accounts.validated_model_for_request(request, "")


def test_failed_probes_leave_setting_unchanged_and_return_typed_reason(account, monkeypatch):
    request, runtime = account
    runtime.catalog = [OLDER, NEWER]
    runtime.callable_models = {OLDER}
    accounts.models(request)
    wait_for_recommendation(request)
    assert accounts.models(request)["model_selection"]["model"] == OLDER
    runtime.callable_models.clear()
    refresh_catalog(request, monkeypatch)
    state = accounts.models(request)
    assert state["model_selection"] == {"model": OLDER, "source": "recommended"}
    assert state["recommendation_reason_code"] == "model_recommendation_no_callable_candidate"
    assert state["recommended"] is None
    assert not any(row["is_default"] for row in state["models"])
    assert runtime.probes == [NEWER, OLDER, NEWER, OLDER]


def test_manual_route_can_pin_the_recommended_model(account):
    from easyicu.webserver.routes import pi_copilot as route

    request, runtime = account
    runtime.catalog = [OLDER, NEWER]
    runtime.callable_models = {OLDER}
    accounts.models(request)
    wait_for_recommendation(request)
    assert accounts.models(request)["recommended"] == OLDER
    route.post_pi_copilot_codex_model(route.PiProviderModelRequest(model=OLDER), request)
    runtime.callable_models.add(NEWER)
    assert accounts.models(request)["model_selection"] == {"model": OLDER, "source": "user"}


def test_saved_relay_default_refreshes_until_manually_changed(monkeypatch, tmp_path):
    catalog = [OLDER, MANUAL]
    callable_models = {OLDER, MANUAL}

    def transport(method, url, headers, body, timeout):
        if method == "GET":
            return 200, {"data": [{"id": model} for model in catalog]}
        if body["model"] not in callable_models:
            return 404, {}
        return 200, {"choices": [{"message": {"content": "READY"}}]}

    monkeypatch.setattr(provider_config, "_default_verification_transport", transport)
    monkeypatch.setattr(provider_config.ProviderCredentials, "is_desktop", staticmethod(lambda: False))
    config_path = tmp_path / "pi-provider.env"
    receipt_path = tmp_path / "pi-provider-verification.json"
    store = provider_config.PiProviderConfigStore(config_path=config_path, receipt_path=receipt_path)
    saved, status = store.verify_and_save(provider="easyicu-local", api_key="synthetic-key",
        base_url="http://127.0.0.1:8317/v1", model=None, api_transport="openai-completions", environ={})
    assert (status["model"], status["model_source"]) == (OLDER, "recommended")
    assert store.public_status(environ=saved.as_environment(), include_file=False)["model_source"] == "recommended"
    store = provider_config.PiProviderConfigStore(config_path=config_path, receipt_path=receipt_path)
    catalog.extend([NEWER, f"{NEWER}-2026-01-01"])
    _, result, config = store.refresh_model_catalog()
    assert result.recommended == OLDER and config is None
    callable_models.add(NEWER)
    _, result, config = store.refresh_model_catalog()
    assert result.recommended == config.model == NEWER
    callable_models.remove(NEWER)
    callable_models.remove(OLDER)
    _, result, config = store.refresh_model_catalog()
    assert result.reason.value == "model_recommendation_no_callable_candidate"
    assert result.selection.model == NEWER and config is None
    store.switch_model(MANUAL, environ={})
    callable_models.add(NEWER)
    _, result, config = store.refresh_model_catalog()
    assert (result.selection.model, result.selection.source) == (MANUAL, "user")
    assert config is None and store.public_status(environ={})["inference_verified"] is True


def test_order_is_numeric_and_snapshots_do_not_override_chat_aliases():
    from easyicu.webserver.model_recommendation import ordered_models

    stable = ["gpt-5.5-luna", "gpt-5.10-luna", OLDER, NEWER, "gpt-5.6-luna-2026-02-01",
              "gpt-5.6-luna-2026-10-01", "gpt-5.6-luna-20260201", "gpt-5.6-luna-2026"]
    assert ordered_models([*stable, *VARIANTS, "gpt-6-sol"]) == [
        NEWER, "gpt-5.10-luna", OLDER, "gpt-5.6-luna-2026-10-01", "gpt-5.6-luna-20260201",
        "gpt-5.6-luna-2026-02-01", "gpt-5.6-luna-2026", "gpt-5.5-luna",
    ]
    assert ordered_models([f"{NEWER}-preview"]) == [f"{NEWER}-preview"]


def test_receipt_and_methods_use_recorded_execution_identity(tmp_path):
    from easyicu.research_agent.authority.run_receipt import build_receipt, verify_receipt
    from easyicu.research_agent.replication.envelope import ReproEnvelope

    envelope = ReproEnvelope(run_id="synthetic-run", env_snapshot={})
    envelope.record(role="writer", client_name="synthetic-provider", model=NEWER,
        requested_model=OLDER, actual_model=NEWER, messages=[], response="synthetic response",
        temperature=0, max_tokens=8, requested_seed=None)
    summary = envelope.to_manifest_summary()
    (tmp_path / "manifest.json").write_text(json.dumps({"reproducibility": summary}))
    (tmp_path / "run_status.json").write_text('{"status": "complete"}')
    receipt = build_receipt(tmp_path)
    assert receipt["executed_models"] == [NEWER]
    assert verify_receipt(tmp_path, receipt) == []

    from easyicu.research_agent.reporting.manuscript_sections import disclose_executed_models

    methods = disclose_executed_models("## Methods\n\nSynthetic methods.\n\n## Results\n", envelope.executed_models())
    assert NEWER in methods.split("## Results")[0]
    assert OLDER not in methods


def test_codex_turn_reports_the_executed_model_to_the_envelope(monkeypatch, tmp_path):
    from easyicu.research_agent.providers import codex_app_server
    from easyicu.research_agent.providers.llm import CodexAppServerLLMClient
    from easyicu.research_agent.providers.protocol import LLMMessage
    from easyicu.research_agent.replication.envelope import ReproEnvelope, ReproRecordingClient

    runtime = CatalogRuntime()
    runtime.logged_in = True
    runtime.callable_models = {OLDER}
    runtime.expected_prompt = "User:\nReply with READY."
    runtime.notifications.append({"method": "model/rerouted", "params": {
        "threadId": "probe-thread", "turnId": "probe-turn", "toModel": NEWER,
    }})
    monkeypatch.setattr(codex_app_server, "CodexAppServerRuntime", lambda **kwargs: runtime)
    monkeypatch.setattr(CodexAppServerLLMClient, "_require_outbound_authorization", lambda self: None)
    client = CodexAppServerLLMClient(model=OLDER, environment={
        "HOME": str(tmp_path), "CODEX_HOME": str(tmp_path),
        "EASYICU_CODEX_SESSION_SHA256": "a" * 64,
    })
    envelope = ReproEnvelope(run_id="synthetic-run", env_snapshot={})
    recording = ReproRecordingClient(client, role="writer", envelope=envelope)
    assert recording.complete([LLMMessage(role="user", content="Reply with READY.")]) == "READY"
    assert envelope.calls[0].requested_model == OLDER
    assert envelope.calls[0].actual_model == NEWER
