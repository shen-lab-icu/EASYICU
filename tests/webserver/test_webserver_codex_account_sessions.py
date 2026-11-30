from __future__ import annotations

from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any

import pytest
from fastapi import Request, Response
from fastapi.testclient import TestClient

from easyicu.webserver import codex_account_sessions
from easyicu.webserver.app import app


def _request(cookie: str = "", *, scheme: str = "http") -> Request:
    headers = []
    if cookie:
        headers.append((b"cookie", cookie.encode("ascii")))
    return Request(
        {
            "type": "http",
            "http_version": "1.1",
            "method": "GET",
            "scheme": scheme,
            "path": "/api/agent-runs/codex-auth/status",
            "raw_path": b"/api/agent-runs/codex-auth/status",
            "query_string": b"",
            "headers": headers,
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8765),
        }
    )


def _cookie_from_response(response: Response) -> str:
    parsed = SimpleCookie()
    parsed.load(response.headers["set-cookie"])
    morsel = parsed[codex_account_sessions.COOKIE_NAME]
    return f"{codex_account_sessions.COOKIE_NAME}={morsel.value}"


class _FakeRuntime:
    instances: list["_FakeRuntime"] = []
    logged_in = False
    auth_url = "https://auth.openai.com/oauth/authorize?state=opaque"
    verification_url = "https://auth.openai.com/codex/device"
    model_rows: list[dict[str, Any]] = []
    model_list_error = ""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.closed = False
        self.__class__.instances.append(self)

    def request(
        self,
        method: str,
        params: dict[str, Any],
        **_kwargs: Any,
    ) -> dict[str, Any]:
        self.calls.append((method, params))
        if method == "account/read":
            return {
                "account": (
                    {
                        "type": "chatgpt",
                        "email": "researcher@example.org",
                        "planType": "plus",
                    }
                    if self.__class__.logged_in
                    else None
                ),
                "requiresOpenaiAuth": not self.__class__.logged_in,
            }
        if method == "account/login/start":
            if params.get("type") == "chatgpt":
                return {
                    "type": "chatgpt",
                    "loginId": "login-private",
                    "authUrl": self.__class__.auth_url,
                }
            return {
                "type": "chatgptDeviceCode",
                "loginId": "login-private",
                "verificationUrl": self.__class__.verification_url,
                "userCode": "ABCD-EFGH",
            }
        if method == "account/login/cancel":
            return {}
        if method == "account/logout":
            self.__class__.logged_in = False
            return {}
        if method == "model/list":
            if self.__class__.model_list_error:
                raise codex_account_sessions.CodexAppServerError(
                    self.__class__.model_list_error
                )
            return {"data": [dict(row) for row in self.__class__.model_rows]}
        raise AssertionError(method)

    def __enter__(self) -> "_FakeRuntime":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def notifications_since(self, _index: int = 0) -> list[dict[str, Any]]:
        return []

    def close(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def _isolated_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from easyicu.research_agent.providers import codex_app_server

    codex_account_sessions.shutdown_all()
    _FakeRuntime.instances.clear()
    _FakeRuntime.logged_in = False
    _FakeRuntime.auth_url = "https://auth.openai.com/oauth/authorize?state=opaque"
    _FakeRuntime.verification_url = "https://auth.openai.com/codex/device"
    _FakeRuntime.model_list_error = ""
    _FakeRuntime.model_rows = [
        {
            "model": "gpt-5.6-luna",
            "displayName": "GPT-5.6 Luna",
            "description": "Fast Codex model",
            "hidden": False,
            "isDefault": True,
        },
        {
            "model": "gpt-5.6-sol",
            "displayName": "GPT-5.6 Sol",
            "hidden": False,
            "isDefault": False,
        },
    ]
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path))
    monkeypatch.setenv("CODEX_HOME", "/private/operator/.codex")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-cross-account-boundary")
    monkeypatch.setattr(
        codex_account_sessions,
        "CodexAppServerRuntime",
        _FakeRuntime,
    )
    monkeypatch.setattr(
        codex_app_server,
        "CodexAppServerRuntime",
        _FakeRuntime,
    )
    # Unknown conversation registry: every listed account model stays usable.
    monkeypatch.setattr(codex_account_sessions, "_conversation_models", lambda: None)
    monkeypatch.setattr(codex_account_sessions, "_probe_account_model", lambda _runtime, _cwd, _model: True)
    yield
    codex_account_sessions.shutdown_all()


def test_browser_login_creates_http_only_isolated_user_session() -> None:
    response = Response()

    result = codex_account_sessions.start_login(_request(), response)

    assert result["login_started"] is True
    assert result["flow"] == "browser"
    assert result["auth_url"].startswith("https://auth.openai.com/")
    assert "user_code" not in result
    header = response.headers["set-cookie"]
    assert "HttpOnly" in header
    assert "SameSite=strict" in header
    runtime_environment = _FakeRuntime.instances[0].kwargs["environment"]
    assert runtime_environment["CODEX_HOME"] != "/private/operator/.codex"
    assert "codex-user-sessions" in runtime_environment["CODEX_HOME"]
    assert "OPENAI_API_KEY" not in runtime_environment
    assert (
        "account/login/start",
        {"type": "chatgpt", "codexStreamlinedLogin": True},
    ) in _FakeRuntime.instances[0].calls


def test_pi_conversation_projection_returns_only_private_auth_coordinate() -> None:
    response = Response()
    codex_account_sessions.start_login(_request(), response)
    cookie = _cookie_from_response(response)
    _FakeRuntime.logged_in = True
    request = _request(cookie)
    binding = codex_account_sessions.binding_for_request(request)
    codex_home = Path(_FakeRuntime.instances[0].kwargs["environment"]["CODEX_HOME"])
    auth_file = codex_home / "auth.json"
    auth_file.write_text('{"tokens":{"access_token":"not-returned"}}', encoding="utf-8")
    auth_file.chmod(0o600)

    environment = codex_account_sessions.pi_conversation_environment_for_binding(
        binding,
        model="gpt-5.6-luna",
    )

    assert environment["EASYICU_PI_PROVIDER"] == "openai-codex"
    assert environment["EASYICU_PI_API"] == "openai-codex-responses"
    assert environment["EASYICU_PI_MODEL"] == "gpt-5.6-luna"
    assert environment["EASYICU_PI_CODEX_AUTH_FILE"] == str(auth_file)
    assert environment["EASYICU_PI_CODEX_SESSION_SHA256"] == binding
    assert "not-returned" not in str(environment)
    assert (
        "account/read",
        {"refreshToken": True},
    ) in _FakeRuntime.instances[0].calls


def test_two_browser_sessions_never_share_codex_home() -> None:
    first_response = Response()
    second_response = Response()
    codex_account_sessions.start_login(_request(), first_response)
    codex_account_sessions.start_login(_request(), second_response)

    first_cookie = _cookie_from_response(first_response)
    second_cookie = _cookie_from_response(second_response)
    assert first_cookie != second_cookie
    _FakeRuntime.logged_in = True
    first_environment = codex_account_sessions.environment_for_request(
        _request(first_cookie)
    )
    second_environment = codex_account_sessions.environment_for_request(
        _request(second_cookie)
    )
    assert first_environment["CODEX_HOME"] != second_environment["CODEX_HOME"]
    assert (
        first_environment["EASYICU_CODEX_SESSION_SHA256"]
        != second_environment["EASYICU_CODEX_SESSION_SHA256"]
    )


def test_repeated_login_request_reuses_one_browser_ceremony() -> None:
    first_response = Response()
    codex_account_sessions.start_login(_request(), first_response)
    cookie = _cookie_from_response(first_response)

    repeated = codex_account_sessions.start_login(
        _request(cookie),
        Response(),
    )

    methods = [method for method, _params in _FakeRuntime.instances[0].calls]
    assert methods.count("account/login/start") == 1
    assert repeated["login_started"] is True
    assert repeated["auth_url"].startswith("https://auth.openai.com/")


def test_missing_or_forged_cookie_never_probes_operator_login() -> None:
    missing = codex_account_sessions.status(_request())
    forged = codex_account_sessions.status(
        _request(f"{codex_account_sessions.COOKIE_NAME}=forged")
    )

    assert missing["account_session_status"] == "codex_auth_login_required"
    assert forged["account_session_status"] == "codex_auth_login_required"
    assert missing["authentication_verified"] is False
    assert _FakeRuntime.instances == []


def test_session_codex_home_symlink_never_reaches_operator_login(
    tmp_path: Path,
) -> None:
    response = Response()
    codex_account_sessions.start_login(_request(), response)
    cookie = _cookie_from_response(response)
    _FakeRuntime.logged_in = True
    environment = codex_account_sessions.environment_for_request(_request(cookie))
    codex_home = Path(environment["CODEX_HOME"])
    operator_home = tmp_path / "operator-codex"
    operator_home.mkdir()
    codex_account_sessions.shutdown_all()
    codex_home.rmdir()
    codex_home.symlink_to(operator_home, target_is_directory=True)

    with pytest.raises(
        codex_account_sessions.CodexAccountSessionError,
        match="codex_auth_session_invalid",
    ):
        codex_account_sessions.environment_for_request(_request(cookie))

    assert str(operator_home) not in str(_FakeRuntime.instances[-1].kwargs)


def test_status_returns_only_masked_account_metadata_after_login() -> None:
    response = Response()
    codex_account_sessions.start_login(_request(), response)
    cookie = _cookie_from_response(response)
    _FakeRuntime.logged_in = True

    result = codex_account_sessions.status(_request(cookie))

    assert result["authentication_verified"] is True
    assert result["account_session_status"] == "codex_auth_ready"
    assert result["account_label"] == "r***@example.org"
    assert result["plan_type"] == "plus"
    assert "researcher@example.org" not in str(result)


def test_cancel_and_logout_are_bound_to_the_same_browser_session() -> None:
    response = Response()
    codex_account_sessions.start_login(_request(), response)
    cookie = _cookie_from_response(response)

    cancelled = codex_account_sessions.cancel_login(_request(cookie))
    assert _FakeRuntime.instances[0].closed is True
    _FakeRuntime.logged_in = True
    logged_out = codex_account_sessions.logout(_request(cookie))

    methods = [
        method
        for runtime in _FakeRuntime.instances
        for method, _params in runtime.calls
    ]
    assert "account/login/cancel" in methods
    assert "account/logout" in methods
    assert len(_FakeRuntime.instances) == 2
    assert cancelled["ok"] is True
    assert logged_out["auth"]["authentication_verified"] is False


def test_device_login_rejects_non_openai_verification_url() -> None:
    _FakeRuntime.verification_url = "https://attacker.example/codex/device"

    with pytest.raises(
        codex_account_sessions.CodexAccountSessionError,
        match="codex_auth_url_invalid",
    ):
        codex_account_sessions.start_login(
            _request(),
            Response(),
            flow="device_code",
        )


def test_device_code_remains_an_explicit_fallback() -> None:
    result = codex_account_sessions.start_login(
        _request(),
        Response(),
        flow="device_code",
    )

    assert result["flow"] == "device_code"
    assert result["verification_url"] == "https://auth.openai.com/codex/device"
    assert result["user_code"] == "ABCD-EFGH"
    assert (
        "account/login/start",
        {"type": "chatgptDeviceCode"},
    ) in _FakeRuntime.instances[0].calls


def test_model_catalog_and_immutable_binding_use_the_same_account_home() -> None:
    response = Response()
    codex_account_sessions.start_login(_request(), response)
    cookie = _cookie_from_response(response)
    request = _request(cookie)
    _FakeRuntime.logged_in = True

    catalog = codex_account_sessions.models(request)
    binding = codex_account_sessions.binding_for_request(request)
    environment = codex_account_sessions.environment_for_binding(
        binding,
        model="gpt-5.6-luna",
    )

    assert [row["id"] for row in catalog["models"]] == [
        "gpt-5.6-luna",
        "gpt-5.6-sol",
    ]
    assert catalog["catalog_authority"] == (
        "easyicu.codex-subscription-model-catalog/1"
    )
    assert catalog["models"][0]["catalog_source"] == "codex_app_server"
    assert catalog["model_selection"] == {"model": "gpt-5.6-luna", "source": "recommended"}
    assert environment["EASYICU_CODEX_MODEL"] == "gpt-5.6-luna"
    assert environment["EASYICU_CODEX_SESSION_SHA256"] == binding
    assert "OPENAI_API_KEY" not in environment


def test_older_catalog_has_no_invented_recommendation() -> None:
    _FakeRuntime.model_rows = [{"model": "gpt-5.5", "hidden": False}]
    response = Response()
    codex_account_sessions.start_login(_request(), response)
    request = _request(_cookie_from_response(response))
    _FakeRuntime.logged_in = True

    catalog = codex_account_sessions.models(request)
    assert [row["id"] for row in catalog["models"]] == ["gpt-5.5"]
    assert catalog["model_selection"] == {"model": None, "source": "unset"}
    assert catalog["recommended"] is None
    assert codex_account_sessions.validated_model_for_request(request, "gpt-5.5") == "gpt-5.5"


def test_catalog_failure_has_no_documented_fallback() -> None:
    _FakeRuntime.model_list_error = "codex_auth_app_server_request_failed"
    response = Response()
    codex_account_sessions.start_login(_request(), response)
    request = _request(_cookie_from_response(response))
    _FakeRuntime.logged_in = True

    catalog = codex_account_sessions.models(request)
    assert catalog["catalog_status"] == "app_server_unavailable"
    assert catalog["catalog_failure_reason_code"] == "codex_auth_app_server_request_failed"
    assert catalog["models"] == []
    assert catalog["model_selection"] == {"model": None, "source": "unset"}
    with pytest.raises(codex_account_sessions.CodexAccountSessionError) as caught:
        codex_account_sessions.validated_model_for_request(request, "gpt-5.6-luna")
    assert caught.value.code == "codex_auth_app_server_request_failed"


def test_http_routes_keep_auth_bound_to_the_browser_cookie(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from easyicu.webserver.routes import agent as agent_route

    monkeypatch.setattr(
        agent_route.settings_store,
        "load_settings",
        lambda: {"ai_enabled": True},
    )
    client = TestClient(app)

    missing = client.get("/api/agent-runs/codex-auth/status")
    assert missing.status_code == 200
    assert missing.json()["auth"]["authentication_verified"] is False
    assert _FakeRuntime.instances == []

    started = client.post("/api/agent-runs/codex-auth/login", json={})
    assert started.status_code == 200
    assert "HttpOnly" in started.headers["set-cookie"]
    assert started.json()["flow"] == "browser"
    assert started.json()["auth_url"].startswith("https://auth.openai.com/")

    _FakeRuntime.logged_in = True
    ready = client.get("/api/agent-runs/provider-status?provider=codex")
    assert ready.status_code == 200
    status = ready.json()["provider_status"]
    assert status["ready"] is True
    assert status["authentication_mode"] == "chatgpt_account"
    assert status["credential_source"] == "codex_user_auth"
    assert status["account_label"] == "r***@example.org"
    assert "researcher@example.org" not in ready.text

    copilot_status = client.get("/api/copilot/pi/research-provider/codex/status")
    models = client.get("/api/copilot/pi/research-provider/codex/models")
    assert copilot_status.status_code == 200
    assert copilot_status.json()["auth"]["authentication_verified"] is True
    assert models.status_code == 200
    assert models.json()["models"][0]["id"] == "gpt-5.6-luna"
    assert models.json()["catalog_authority"] == (
        "easyicu.codex-subscription-model-catalog/1"
    )
    assert models.json()["secrets_returned"] is False


def test_conversation_catalog_uses_saved_account_and_only_discovered_models() -> None:
    response = Response()
    codex_account_sessions.start_login(_request(), response)
    _FakeRuntime.logged_in = True
    binding = codex_account_sessions.binding_for_request(_request(_cookie_from_response(response)))
    _FakeRuntime.model_rows = [{"model": "synthetic-model", "hidden": False}]
    assert codex_account_sessions.discovered_models_for_binding(binding) == ["synthetic-model"]
    assert _FakeRuntime.instances[-1].kwargs["environment"]["EASYICU_CODEX_SESSION_SHA256"] == binding


def test_conversation_catalog_never_uses_documented_fallback_after_discovery_failure() -> None:
    response = Response()
    codex_account_sessions.start_login(_request(), response)
    _FakeRuntime.logged_in = True
    binding = codex_account_sessions.binding_for_request(_request(_cookie_from_response(response)))
    _FakeRuntime.model_list_error = "synthetic_discovery_failure"
    with pytest.raises(codex_account_sessions.CodexAccountSessionError) as caught:
        codex_account_sessions.discovered_models_for_binding(binding)
    assert caught.value.code == "synthetic_discovery_failure"


def test_conversation_catalog_requires_the_saved_account_to_remain_authenticated() -> None:
    response = Response()
    codex_account_sessions.start_login(_request(), response)
    _FakeRuntime.logged_in = True
    binding = codex_account_sessions.binding_for_request(_request(_cookie_from_response(response)))
    _FakeRuntime.logged_in = False
    with pytest.raises(codex_account_sessions.CodexAccountSessionError) as caught:
        codex_account_sessions.discovered_models_for_binding(binding)
    assert caught.value.code == "codex_auth_login_required"


def _signed_in_request_with_newer_default(monkeypatch: pytest.MonkeyPatch) -> Request:
    # The account catalog leads with a model the conversation runtime cannot load.
    _FakeRuntime.model_rows = [
        {"model": "gpt-9-synthetic", "hidden": False, "isDefault": True},
        {"model": "gpt-5.6-sol", "hidden": False, "isDefault": False},
    ]
    monkeypatch.setattr(
        codex_account_sessions,
        "_conversation_models",
        lambda: frozenset({"gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"}),
    )
    response = Response()
    codex_account_sessions.start_login(_request(), response)
    _FakeRuntime.logged_in = True
    return _request(_cookie_from_response(response))


def test_catalog_marks_account_models_the_conversation_cannot_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _signed_in_request_with_newer_default(monkeypatch)

    rows = {row["id"]: row for row in codex_account_sessions.models(request)["models"]}

    assert rows["gpt-9-synthetic"]["is_default"] is False
    assert rows["gpt-9-synthetic"]["conversation_supported"] is False
    assert rows["gpt-5.6-sol"]["conversation_supported"] is True
    # An explicit supported choice remains usable when no recommended tier is present.
    with pytest.raises(codex_account_sessions.CodexAccountSessionError) as caught:
        codex_account_sessions.validated_model_for_request(request, "")
    assert caught.value.code == "model_recommendation_no_callable_candidate"
    assert codex_account_sessions.validated_model_for_request(request, "gpt-5.6-sol") == "gpt-5.6-sol"


def test_starting_a_conversation_on_an_unloadable_model_names_the_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _signed_in_request_with_newer_default(monkeypatch)
    binding = codex_account_sessions.binding_for_request(request)

    with pytest.raises(codex_account_sessions.CodexAccountSessionError) as caught:
        codex_account_sessions.validated_model_for_request(request, "gpt-9-synthetic")
    assert caught.value.code == "codex_auth_model_conversation_unsupported"
    with pytest.raises(codex_account_sessions.CodexAccountSessionError) as caught:
        codex_account_sessions.pi_conversation_environment_for_binding(binding, model="gpt-9-synthetic")
    assert caught.value.code == "codex_auth_model_conversation_unsupported"
    assert codex_account_sessions.discovered_models_for_binding(binding) == ["gpt-5.6-sol"]


def test_conversation_registry_is_read_from_the_runtime_bundle(tmp_path: Path) -> None:
    from easyicu.webserver.pi_copilot import install

    assert install.codex_conversation_models(tmp_path) is None
    registry = tmp_path / install._PI_CODEX_MODEL_REGISTRY
    registry.parent.mkdir(parents=True)
    registry.write_text('{"openai-codex-responses": {"gpt-5.6-sol": {}, "gpt-5.5": {}}}')
    assert install.codex_conversation_models(tmp_path) == frozenset({"gpt-5.6-sol", "gpt-5.5"})


def test_first_run_model_check_requires_login_and_checks_only_the_selected_model(monkeypatch):
    client = TestClient(app)
    prefix = "/api/copilot/pi/research-provider/codex"
    selected = {"model": "gpt-5.6-sol"}
    probe_calls = []

    assert client.post(prefix + "/verify", json=selected).status_code == 400
    response = client.post(prefix + "/login", json={"flow": "browser"})
    assert response.status_code == 200
    _FakeRuntime.logged_in = True
    client.get(prefix + "/status")

    def answer(_runtime, _cwd, model):
        probe_calls.append(model)
        return len(probe_calls) > 1

    monkeypatch.setattr(codex_account_sessions, "_probe_account_model", answer)
    for body in ({}, {"model": ""}, {"model": None}, {"model": "missing"}, {**selected, "prompt": "Override"}):
        assert client.post(prefix + "/verify", json=body).status_code in {400, 422}
    assert not probe_calls
    failure = client.post(prefix + "/verify", json=selected)
    assert failure.status_code == 400
    assert failure.json()["detail"]["error"] == "codex_auth_model_probe_failed"
    assert client.post(prefix + "/verify", json=selected).json() == {"ok": True}
    assert probe_calls == ["gpt-5.6-sol", "gpt-5.6-sol"]


def test_desktop_opens_the_validated_sign_in_page_in_the_system_browser(monkeypatch) -> None:
    """S3057e: the desktop webview drops window.open, so the backend opens it."""
    opened: list[str] = []
    monkeypatch.setenv("EASYICU_DEPLOYMENT", "desktop")
    monkeypatch.setattr(codex_account_sessions, "_BROWSER_OPENER", lambda url: opened.append(url) or True)
    response = Response()
    result = codex_account_sessions.start_login(_request(), response)
    assert result["browser_opened"] is True
    assert opened == [result["auth_url"]] and opened[0].startswith("https://auth.openai.com/")
    # Clicking again re-opens the same page without a second ceremony.
    again = codex_account_sessions.start_login(_request(_cookie_from_response(response)), Response())
    assert again["browser_opened"] is True and opened == [result["auth_url"]] * 2


def test_desktop_device_code_opens_the_verification_page(monkeypatch) -> None:
    opened: list[str] = []
    monkeypatch.setenv("EASYICU_DEPLOYMENT", "desktop")
    monkeypatch.setattr(codex_account_sessions, "_BROWSER_OPENER", lambda url: opened.append(url) or True)
    result = codex_account_sessions.start_login(_request(), Response(), flow="device_code")
    assert opened == ["https://auth.openai.com/codex/device"] and result["browser_opened"] is True


@pytest.mark.parametrize("deployment", ["server", "hosted"])
def test_a_server_never_opens_a_browser_on_its_own_machine(monkeypatch, deployment) -> None:
    opened: list[str] = []
    monkeypatch.setenv("EASYICU_DEPLOYMENT", deployment)
    monkeypatch.setattr(codex_account_sessions, "_BROWSER_OPENER", lambda url: opened.append(url) or True)
    result = codex_account_sessions.start_login(_request(), Response())
    assert result["browser_opened"] is False and opened == []


def test_a_failing_browser_launch_keeps_the_copyable_address(monkeypatch) -> None:
    monkeypatch.setenv("EASYICU_DEPLOYMENT", "desktop")

    def broken(url):
        raise OSError("no browser")

    monkeypatch.setattr(codex_account_sessions, "_BROWSER_OPENER", broken)
    result = codex_account_sessions.start_login(_request(), Response())
    assert result["browser_opened"] is False
    assert result["auth_url"].startswith("https://auth.openai.com/")
