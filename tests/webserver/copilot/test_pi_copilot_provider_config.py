"""Private credential and first-use gate tests for Pi Copilot."""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any, Mapping

import pytest

from easyicu.webserver.pi_copilot.contracts import PiCopilotError
from easyicu.provider_auth import OPENAI_AUTH_HEADER_ENV
from easyicu.webserver.pi_copilot.provider_config import (
    DEFAULT_MODEL,
    PiProviderConfig,
    PiProviderConfigStore,
    recommend_provider_model,
)


def test_pi_provider_owner_uses_shared_url_security_not_scientific_adapter() -> None:
    source = (
        Path(__file__).resolve().parents[3]
        / "src/easyicu/webserver/pi_copilot/provider_config.py"
    ).read_text(encoding="utf-8")
    assert "provider_url_security" in source
    assert "provider_adapter" not in source


def test_cliproxyapi_recommends_a_callable_catalog_model_without_a_fixed_default() -> None:
    from easyicu.webserver.model_recommendation import ModelSelection

    assert DEFAULT_MODEL == ""
    config = PiProviderConfig(provider="easyicu-local", api_key="synthetic",
                              base_url="http://127.0.0.1:8317/v1", model="",
                              api_transport="openai-completions")
    catalog = ["gpt-8.2-luna", "gpt-8.1-luna"]
    calls = []

    def transport(method, url, headers, body, timeout):
        calls.append(body["model"])
        return 200, {"choices": [{"message": {"content": "READY"}}]}

    result = recommend_provider_model(config, catalog, transport=transport)
    assert result.recommended == catalog[0]
    assert calls == [catalog[0]]
    chosen = ModelSelection("explicit-choice", "user")
    assert recommend_provider_model(config, catalog, chosen, transport=transport).selection == chosen
    assert recommend_provider_model(config, [], transport=transport).selection == ModelSelection()


@pytest.mark.parametrize("handling", ["on_device", "zero_retention_declared", "user_accepted_external", "unspecified"])
def test_data_handling_declaration_survives_save_reload_and_model_switch(tmp_path, handling):
    store = PiProviderConfigStore(config_path=tmp_path / "fixture-config",
                                  receipt_path=tmp_path / "fixture-receipt.json")
    config, status = store.verify_and_save(
        provider="easyicu-local", api_key="test-private-key",
        base_url="http://127.0.0.1:8317/v1", model="gpt5.6 luna",
        api_transport="openai-completions", data_handling=handling, verifier=_models_ok,
    )
    assert config.data_handling.value == handling
    assert status["data_handling"] == handling
    assert status["data_handling_notice_key"] == "physionet_llm_data_handling_declaration"
    restored, _ = store.switch_model("gpt5.6 luna", verifier=_models_ok, environ={})
    assert restored.data_handling.value == handling
    env = store.research_agent_environment(external_llm_opt_in=True, environ={})
    assert env["EASYICU_PROVIDER_DATA_HANDLING"] == handling
    assert env["EASYICU_PROVIDER_INFERENCE_LOCATION"] == (
        "on_device" if handling == "on_device" else "unspecified"
    )


@pytest.mark.parametrize("provider,base_url", [
    ("openrouter", "https://openrouter.ai/api/v1"),
    ("openai-codex", "https://chatgpt.com/backend-api"),
    ("easyicu-local", "http://127.0.0.1:8317/v1"),
])
def test_provider_presets_never_declare_retention(provider, base_url):
    from easyicu.webserver.pi_copilot.provider_config import PiProviderConfig

    config = PiProviderConfig(provider=provider, api_key="fixture", base_url=base_url,
                              model="fixture", api_transport="openai-completions")
    assert config.data_handling.value == "unspecified"
    assert config.inference_location.value == "unspecified"


def test_gateway_restart_keeps_the_configured_declaration(tmp_path):
    from easyicu.webserver.pi_copilot.gateway import PiGatewayClient
    from easyicu.webserver.pi_copilot.provider_config import PiProviderConfig

    store = PiProviderConfigStore(config_path=tmp_path / "fixture-config",
                                  receipt_path=tmp_path / "fixture-receipt.json")
    config = PiProviderConfig(provider="fixture", api_key="synthetic",
                              base_url="http://127.0.0.1:8317/v1", model="fixture",
                              api_transport="openai-completions", data_handling="on_device")
    gateway = PiGatewayClient(app_dir=tmp_path, session_dir=tmp_path / "sessions",
                              cwd=tmp_path, environ=config.as_environment(), provider_store=store)
    try:
        assert gateway.environ["EASYICU_PI_DATA_HANDLING"] == "on_device"
        assert gateway.environ["EASYICU_PI_INFERENCE_LOCATION"] == "on_device"
    finally:
        gateway.close()


@pytest.mark.parametrize("field", ["data_handling", "inference_location"])
def test_provider_settings_api_rejects_untyped_declarations(field):
    from pydantic import ValidationError
    from easyicu.webserver.routes.pi_copilot import PiProviderConfigRequest

    with pytest.raises(ValidationError) as error:
        PiProviderConfigRequest(api_key="synthetic", base_url="https://provider.invalid/v1", **{field: "automatic"})
    assert error.value.errors()[0]["loc"] == (field,)


def _models_ok(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: Mapping[str, Any] | None,
    timeout: float,
) -> tuple[int, Any]:
    assert headers["x-api-key"] == "test-private-key"
    assert "Authorization" not in headers
    assert timeout > 0
    if url == "http://127.0.0.1:8317/v1/models":
        assert method == "GET"
        assert body is None
        return 200, {"data": [{"id": "gpt5.6 luna"}]}
    assert method == "POST"
    assert url == "http://127.0.0.1:8317/v1/chat/completions"
    assert body and body["model"] == "gpt5.6 luna"
    return 200, {"choices": [{"message": {"content": "READY"}}]}


@pytest.mark.parametrize("base_url", [None, "", " \t ", "file:///fixture"])
def test_incomplete_provider_config_does_not_select_a_proxy(tmp_path, base_url):
    store = PiProviderConfigStore(config_path=tmp_path / "provider.env")
    environ = {"EASYICU_PI_API_KEY": "synthetic", "EASYICU_PI_MODEL": "fixture"}
    if base_url is not None:
        environ["EASYICU_PI_BASE_URL"] = base_url
    assert store.resolved_config(environ=environ, include_file=False) is None
    status = store.public_status(environ=environ, include_file=False)
    assert status["credential_present"] is False
    assert status["connection_verified"] is False


def test_explicit_local_proxy_preset_can_be_saved_and_reloaded(tmp_path):
    store = PiProviderConfigStore(
        config_path=tmp_path / "provider.env", receipt_path=tmp_path / "receipt.json"
    )
    config, status = store.verify_and_save(
        provider="easyicu-local", api_key="test-private-key",
        base_url="http://127.0.0.1:8317/v1", model="gpt5.6 luna",
        api_transport="openai-completions", verifier=_models_ok, environ={},
    )
    assert status["connection_verified"] is True
    assert store.resolved_config(environ={}).base_url == config.base_url


def test_verified_provider_config_is_private_and_never_returns_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.webserver.copilot.pi_copilot_contract_fixtures import FakeCredentialBackend

    monkeypatch.delenv("EASYICU_HOSTED", raising=False)
    monkeypatch.setenv("EASYICU_DEPLOYMENT", "desktop")
    backend = FakeCredentialBackend()
    config_path = tmp_path / "pi-provider.env"
    receipt_path = tmp_path / "pi-provider-verification.json"
    store = PiProviderConfigStore(
        config_path=config_path,
        receipt_path=receipt_path,
        credential_backend=backend,
    )

    config, public = store.verify_and_save(
        provider="easyicu-local",
        api_key="test-private-key",
        base_url="http://127.0.0.1:8317/v1",
        model="gpt5.6 luna",
        api_transport="openai-completions",
        verifier=_models_ok,
    )

    assert config.api_key == "test-private-key"
    assert public["credential_present"] is True
    assert public["connection_verified"] is True
    assert public["model_available"] is True
    assert public["inference_verified"] is True
    assert public["secrets_returned"] is False
    assert "test-private-key" not in json.dumps(public)
    assert (config_path.stat().st_mode & 0o777) == 0o600
    assert (receipt_path.stat().st_mode & 0o777) == 0o600
    assert "test-private-key" not in config_path.read_text(encoding="utf-8")
    assert "test-private-key" not in receipt_path.read_text(encoding="utf-8")

    restored = PiProviderConfigStore(config_path=config_path, receipt_path=receipt_path,
                                     credential_backend=backend).public_status(environ={})
    assert restored["connection_verified"] is True
    assert restored["credential_present"] is True
    assert "test-private-key" not in json.dumps(restored)


def test_verified_provider_config_projects_to_research_memory_only_after_opt_in(
    tmp_path: Path,
) -> None:
    store = PiProviderConfigStore(
        config_path=tmp_path / "pi-provider.env",
        receipt_path=tmp_path / "pi-provider-verification.json",
    )
    store.verify_and_save(
        provider="easyicu-local",
        api_key="test-private-key",
        base_url="http://127.0.0.1:8317/v1",
        model="gpt5.6 luna",
        api_transport="openai-completions",
        verifier=_models_ok,
    )

    with pytest.raises(PiCopilotError) as rejected:
        store.research_agent_environment(external_llm_opt_in=False)
    assert rejected.value.code == "pi_provider_research_opt_in_required"

    environment = store.research_agent_environment(external_llm_opt_in=True)

    assert environment == {
        "OPENAI_API_KEY": "test-private-key",
        "OPENAI_BASE_URL": "http://127.0.0.1:8317/v1",
        "OPENAI_MODEL": "gpt5.6 luna",
        OPENAI_AUTH_HEADER_ENV: "x-api-key",
        "EASYICU_DISABLE_PROVIDER_ENV_FILE": "1",
        "EASYICU_PROVIDER_DATA_HANDLING": "unspecified",
        "EASYICU_PROVIDER_INFERENCE_LOCATION": "unspecified",
    }
    assert "test-private-key" not in json.dumps(store.public_status())


def test_unverified_provider_config_cannot_unlock_research_agent(
    tmp_path: Path,
) -> None:
    store = PiProviderConfigStore(
        config_path=tmp_path / "pi-provider.env",
        receipt_path=tmp_path / "pi-provider-verification.json",
    )

    with pytest.raises(PiCopilotError) as rejected:
        store.research_agent_environment(
            external_llm_opt_in=True,
            environ={
                "EASYICU_PI_PROVIDER": "easyicu-local",
                "EASYICU_PI_API_KEY": "unverified-private-key",
                "EASYICU_PI_BASE_URL": "http://127.0.0.1:8317/v1",
                "EASYICU_PI_MODEL": "gpt5.6 luna",
                "EASYICU_PI_API": "openai-completions",
            },
            include_file=False,
        )

    assert rejected.value.code == "pi_provider_research_configuration_unverified"
    assert "unverified-private-key" not in json.dumps(rejected.value.detail)


def test_failed_verification_does_not_persist_credentials(tmp_path: Path) -> None:
    store = PiProviderConfigStore(
        config_path=tmp_path / "pi-provider.env",
        receipt_path=tmp_path / "pi-provider-verification.json",
    )

    def rejected(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: Mapping[str, Any] | None,
        timeout: float,
    ) -> tuple[int, Any]:
        return 401, {"error": "invalid key"}

    with pytest.raises(PiCopilotError) as caught:
        store.verify_and_save(
            provider="easyicu-local",
            api_key="must-not-be-written",
            base_url="http://127.0.0.1:8317/v1",
            model="gpt5.6 luna",
            api_transport="openai-completions",
            verifier=rejected,
        )

    assert caught.value.code == "pi_provider_auth_failed"
    assert not store.config_path.exists()
    assert not store.receipt_path.exists()
    assert "must-not-be-written" not in json.dumps(caught.value.detail)


def test_model_must_be_reported_by_verified_endpoint(tmp_path: Path) -> None:
    store = PiProviderConfigStore(
        config_path=tmp_path / "pi-provider.env",
        receipt_path=tmp_path / "pi-provider-verification.json",
    )

    with pytest.raises(PiCopilotError) as caught:
        store.verify_and_save(
            provider="easyicu-local",
            api_key="must-not-be-written",
            base_url="http://127.0.0.1:8317/v1",
            model="missing-model",
            api_transport="openai-completions",
            verifier=lambda *_: (
                200,
                {
                    "data": [
                        {"id": "served-model"},
                        {"id": "reflected-must-not-be-written"},
                    ]
                },
            ),
        )

    assert caught.value.code == "pi_provider_model_unavailable"
    assert caught.value.details == {
        "available_models": ["served-model"],
        "models_reported": 1,
    }
    assert not store.config_path.exists()


@pytest.mark.parametrize(
    ("transport", "base_url", "payload", "model", "expected_headers"),
    [
        (
            "anthropic-messages",
            "https://api.anthropic.com/v1",
            {"data": [{"id": "claude-sonnet-4-6"}]},
            "claude-sonnet-4-6",
            {"x-api-key": "test-private-key", "anthropic-version": "2023-06-01"},
        ),
        (
            "google-generative-ai",
            "https://generativelanguage.googleapis.com/v1beta",
            {"models": [{"name": "models/gemini-3.5-flash"}]},
            "gemini-3.5-flash",
            {"x-goog-api-key": "test-private-key"},
        ),
    ],
)
def test_native_provider_protocols_use_their_own_auth_and_catalog_shape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transport: str,
    base_url: str,
    payload: dict[str, Any],
    model: str,
    expected_headers: dict[str, str],
) -> None:
    # The wire verifier is synthetic; keep URL security validation offline too.
    def public_dns(host, port, **kwargs):
        assert host in {"api.anthropic.com", "generativelanguage.googleapis.com"}
        return [
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "",
             ("93.184.216.34", port or 443))
        ]

    monkeypatch.setattr(socket, "getaddrinfo", public_dns)
    store = PiProviderConfigStore(
        config_path=tmp_path / "pi-provider.env",
        receipt_path=tmp_path / "receipt.json",
    )

    def verify(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: Mapping[str, Any] | None,
        timeout: float,
    ) -> tuple[int, Any]:
        assert method == "GET"
        assert url.endswith("/models")
        assert body is None
        assert timeout > 0
        assert "Authorization" not in headers
        for key, value in expected_headers.items():
            assert headers[key] == value
        return 200, payload

    _config, public = store.verify_and_save(
        provider="native-provider",
        api_key="test-private-key",
        base_url=base_url,
        model=model,
        api_transport=transport,
        verifier=verify,
    )

    assert public["connection_verified"] is True


def test_model_catalog_alone_cannot_unlock_research_inference(tmp_path: Path) -> None:
    store = PiProviderConfigStore(
        config_path=tmp_path / "pi-provider.env",
        receipt_path=tmp_path / "receipt.json",
    )
    calls: list[tuple[str, str]] = []

    def catalog_only(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: Mapping[str, Any] | None,
        timeout: float,
    ) -> tuple[int, Any]:
        calls.append((method, url))
        assert headers.get("x-api-key") == "test-private-key"
        if method == "GET":
            return 200, {"data": [{"id": "gpt5.6 luna"}]}
        return 401, {"error": "inference credential rejected"}

    with pytest.raises(PiCopilotError) as caught:
        store.verify_and_save(
            provider="easyicu-local",
            api_key="test-private-key",
            base_url="http://127.0.0.1:8317/v1",
            model="gpt5.6 luna",
            api_transport="openai-completions",
            verifier=catalog_only,
        )

    assert caught.value.code == "pi_provider_auth_failed"
    assert calls == [
        ("GET", "http://127.0.0.1:8317/v1/models"),
        ("POST", "http://127.0.0.1:8317/v1/chat/completions"),
    ]
    assert not store.config_path.exists()
    assert not store.receipt_path.exists()


def test_insecure_config_file_is_not_loaded(tmp_path: Path) -> None:
    config_path = tmp_path / "pi-provider.env"
    config_path.write_text("EASYICU_PI_API_KEY=exposed\n", encoding="utf-8")
    config_path.chmod(0o644)
    store = PiProviderConfigStore(
        config_path=config_path,
        receipt_path=tmp_path / "receipt.json",
    )

    status = store.public_status(environ={})

    assert status["credential_present"] is False
    assert status["config_file_status"] == "insecure_permissions"
    assert status["connection_verified"] is False


def test_verification_receipt_is_invalidated_when_configuration_changes(
    tmp_path: Path,
) -> None:
    store = PiProviderConfigStore(
        config_path=tmp_path / "pi-provider.env",
        receipt_path=tmp_path / "receipt.json",
    )
    store.verify_and_save(
        provider="easyicu-local",
        api_key="test-private-key",
        base_url="http://127.0.0.1:8317/v1",
        model="gpt5.6 luna",
        api_transport="openai-completions",
        verifier=_models_ok,
    )

    changed = store.public_status(
        environ={
            "EASYICU_PI_PROVIDER": "easyicu-local",
            "EASYICU_PI_API_KEY": "different-key",
            "EASYICU_PI_BASE_URL": "http://127.0.0.1:8317/v1",
            "EASYICU_PI_MODEL": "gpt5.6 luna",
            "EASYICU_PI_API": "openai-completions",
        },
        include_file=False,
    )

    assert changed["credential_present"] is True
    assert changed["connection_verified"] is False


def test_rejected_service_address_never_reaches_verifier(tmp_path: Path) -> None:
    store = PiProviderConfigStore(
        config_path=tmp_path / "pi-provider.env",
        receipt_path=tmp_path / "receipt.json",
    )
    calls: list[str] = []

    with pytest.raises(PiCopilotError) as caught:
        store.verify_and_save(
            provider="easyicu-local",
            api_key="must-not-be-written",
            base_url="file:///tmp/provider",
            model="gpt5.6 luna",
            api_transport="openai-completions",
            verifier=lambda _method, url, *_: (calls.append(url), (200, {}))[1],
        )

    assert caught.value.code == "pi_provider_base_url_rejected"
    assert calls == []
    assert not store.config_path.exists()


@pytest.mark.parametrize(
    ("base_url", "reason"),
    [
        ("https://example.com/v1", "example_placeholder_not_allowed"),
        ("https://api.example.com/v1", "example_placeholder_not_allowed"),
        ("https://EXAMPLE.ORG/models", "example_placeholder_not_allowed"),
        ("https://deep.example.net:8443/v1", "example_placeholder_not_allowed"),
        ("https://user:secret@example.edu/v1", "credentials_in_url"),
        ("https://example.com./v1", "example_placeholder_not_allowed"),
    ],
)
def test_example_placeholder_service_address_is_rejected_before_verify(
    tmp_path: Path, base_url: str, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-P2-4: the custom-openai preset placeholder must never take a key.

    DNS is pinned to public addresses so the test is independent of
    VPN/proxy rewriting; structural violations (credentials-in-URL) keep
    their specific reason ahead of the placeholder refusal.
    """

    import socket

    _PINNED = {
        "example.com": "93.184.216.34",
        "api.example.com": "93.184.216.34",
        "example.org": "93.184.216.34",
        "deep.example.net": "93.184.216.34",
        "example.edu": "93.184.216.34",
        "example.com.": "93.184.216.34",
    }

    def _getaddrinfo(host, port, *args, **kwargs):
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                (_PINNED[str(host).lower()], port or 443),
            )
        ]

    monkeypatch.setattr(socket, "getaddrinfo", _getaddrinfo)

    from easyicu.webserver.provider_url_security import (
        ProviderUrlSecurityError,
        validate_credential_endpoint,
    )

    with pytest.raises(ProviderUrlSecurityError) as url_caught:
        validate_credential_endpoint(base_url)
    assert url_caught.value.reason == reason

    store = PiProviderConfigStore(
        config_path=tmp_path / "pi-provider.env",
        receipt_path=tmp_path / "receipt.json",
    )
    calls: list[str] = []
    with pytest.raises(PiCopilotError) as caught:
        store.verify_and_save(
            provider="custom-openai",
            api_key="must-not-be-probed",
            base_url=base_url,
            model="some-model",
            api_transport="openai-completions",
            verifier=lambda _method, url, *_: (calls.append(url), (200, {}))[1],
        )

    assert caught.value.code == "pi_provider_base_url_rejected"
    assert caught.value.details["reason"] == reason
    assert calls == []
    assert not store.config_path.exists()
    assert not store.receipt_path.exists()


def test_custom_openai_preset_ships_no_submittable_address() -> None:
    """D-P2-4: the preset value is empty; example.* lives in placeholder only."""

    provider = (
        Path(__file__).resolve().parents[3]
        / "src/easyicu/webserver/static/js/screens-guided-pi-provider.js"
    ).read_text(encoding="utf-8")
    presets = provider.split("const PRESETS = Object.freeze({", 1)[1].split("});", 1)[0]
    assert "'custom-openai': { label: 'OpenAI-compatible gateway', provider: 'custom-openai', base_url: '', " in presets
    assert "https://example.com/v1" not in provider

    control = (
        Path(__file__).resolve().parents[3]
        / "src/easyicu/webserver/static/js/screens-guided-pi-provider-control.js"
    ).read_text(encoding="utf-8")
    assert "isExampleHostname(presetHostname(baseUrl))" in control

    assert 'placeholder="https://llm-gateway.example/v1"' in provider


def _catalog_transport(
    served: list[str],
    seen_keys: list[str],
):
    """Serve one catalog plus the inference probe, recording the wire key."""

    def transport(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: Mapping[str, Any] | None,
        timeout: float,
    ) -> tuple[int, Any]:
        # easyicu-local over openai-completions authenticates with x-api-key.
        seen_keys.append(str(headers.get("x-api-key") or ""))
        if url.endswith("/models"):
            assert method == "GET"
            return 200, {"data": [{"id": row} for row in served]}
        assert url.endswith("/chat/completions")
        return 200, {"choices": [{"message": {"content": "READY"}}]}

    return transport


def _tmp_store(tmp_path: Path) -> PiProviderConfigStore:
    return PiProviderConfigStore(
        config_path=tmp_path / "pi-provider.env",
        receipt_path=tmp_path / "pi-provider-verification.json",
    )


def test_model_catalog_is_readable_without_failing_a_save(tmp_path: Path) -> None:
    store = _tmp_store(tmp_path)
    keys: list[str] = []
    store.verify_and_save(
        provider="easyicu-local",
        api_key="stored-private-key",
        base_url="http://127.0.0.1:8317/v1",
        model="first-model",
        api_transport="openai-completions",
        verifier=_catalog_transport(["first-model", "second-model"], keys),
    )

    listed = store.discover_models(
        verifier=_catalog_transport(["first-model", "second-model"], keys),
    )

    assert listed == ["first-model", "second-model"]
    # Reading the catalog must not change what the connection is using.
    assert store.resolved_config().model == "first-model"


def test_switch_model_reuses_the_stored_credential(tmp_path: Path) -> None:
    store = _tmp_store(tmp_path)
    keys: list[str] = []
    store.verify_and_save(
        provider="easyicu-local",
        api_key="stored-private-key",
        base_url="http://127.0.0.1:8317/v1",
        model="first-model",
        api_transport="openai-completions",
        verifier=_catalog_transport(["first-model", "second-model"], keys),
    )
    keys.clear()

    config, _status = store.switch_model(
        "second-model",
        verifier=_catalog_transport(["first-model", "second-model"], keys),
    )

    assert config.model == "second-model"
    # The browser never holds the key, so the switch must reuse the stored one.
    assert set(keys) == {"stored-private-key"}
    assert store.resolved_config().model == "second-model"


def test_switch_model_keeps_the_previous_config_when_model_is_not_reported(
    tmp_path: Path,
) -> None:
    store = _tmp_store(tmp_path)
    keys: list[str] = []
    store.verify_and_save(
        provider="easyicu-local",
        api_key="stored-private-key",
        base_url="http://127.0.0.1:8317/v1",
        model="first-model",
        api_transport="openai-completions",
        verifier=_catalog_transport(["first-model", "second-model"], keys),
    )

    with pytest.raises(PiCopilotError) as caught:
        store.switch_model(
            "ghost-model",
            verifier=_catalog_transport(["first-model", "second-model"], keys),
        )

    assert caught.value.code == "pi_provider_model_unavailable"
    assert store.resolved_config().model == "first-model"


def test_model_discovery_requires_a_configured_connection(tmp_path: Path) -> None:
    store = _tmp_store(tmp_path)

    with pytest.raises(PiCopilotError) as caught:
        store.discover_models(verifier=_catalog_transport(["anything"], []))

    assert caught.value.code == "pi_provider_connection_not_configured"


def test_first_run_provider_http_responses_and_probe_keep_the_key_private(tmp_path, monkeypatch, caplog):
    from fastapi.testclient import TestClient

    from easyicu.webserver import settings
    from easyicu.webserver.app import app
    from easyicu.webserver.pi_copilot import provider_config
    from easyicu.webserver.pi_copilot.service import PiCopilotService
    from easyicu.webserver.routes import pi_copilot
    from tests.webserver.copilot.pi_copilot_contract_fixtures import FakeCredentialBackend, FakeGateway

    monkeypatch.setattr(settings, "_CONFIG_PATH", tmp_path / "settings.json")
    store = PiProviderConfigStore(
        config_path=tmp_path / "provider.env", receipt_path=tmp_path / "receipt.json",
        credential_backend=FakeCredentialBackend(),
    )
    service = PiCopilotService(
        store_path=tmp_path / "sessions.json", gateway=FakeGateway(), provider_store=store,
    )
    monkeypatch.setattr(pi_copilot, "get_pi_copilot_service", lambda: service)
    wire = []

    def verify(method, url, headers, body, timeout):
        if method == "POST":
            wire.append(body)
        return _models_ok(method, url, headers, body, timeout)

    monkeypatch.setattr(provider_config, "_default_verification_transport", verify)
    monkeypatch.setenv("EASYICU_OPENAI_AUTH_HEADER", "x-api-key")
    client = TestClient(app)
    url = "/api/copilot/pi/provider-config"
    secret = "test-private-key"
    fields = {
        "api_key": secret, "base_url": "http://127.0.0.1:8317/v1",
        "model": "gpt5.6 luna", "enable_ai": True,
    }

    for invalid in ({**fields, "extra": True}, {**fields, "enable_ai": False}):
        response = client.post(url, json=invalid)
        assert response.status_code >= 400
        assert secret not in response.text
    assert not wire
    saved = client.post(url, json=fields)
    assert saved.status_code == 200
    assert saved.json()["configuration"]["inference_verified"] is True
    assert wire == [{
        "model": "gpt5.6 luna", "messages": [{"role": "user", "content": provider_config.PROBE_PROMPT}],
        "max_tokens": 8, "stream": False,
    }]
    for text in (saved.text, client.get("/api/copilot/pi/status").text, caplog.text, store.receipt_path.read_text()):
        assert secret not in text
