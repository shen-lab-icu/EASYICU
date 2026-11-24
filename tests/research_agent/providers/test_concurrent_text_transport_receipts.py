"""A second response must never overwrite an in-flight call's receipt."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from easyicu.research_agent.providers.clients import (
    AnthropicMessagesClient,
    OpenAIClient,
    current_provider_call_receipt,
)
from easyicu.research_agent.providers.protocol import LLMMessage
from tests.support.provider_anthropic import _build_client, _install_fake_sdk, _response
from tests.support.provider_openai import _mock_transport_client


@pytest.mark.parametrize("adapter", ["openai", "anthropic"])
def test_text_transport_keeps_its_finish_reason_when_calls_complete_out_of_order(monkeypatch, adapter):
    first_has_finish_reason = Event()
    second_has_receipt = Event()

    def coordinate():
        first_has_finish_reason.set()
        assert second_has_receipt.wait(timeout=5)

    if adapter == "openai":
        class FirstMessage:
            content = "Partial."

            @property
            def refusal(self):
                coordinate()
                return None

        class Completions:
            def create(self, **kwargs):
                first = kwargs["messages"][0]["content"] == "first"
                message = FirstMessage() if first else SimpleNamespace(content="Complete.")
                return SimpleNamespace(choices=[
                    SimpleNamespace(message=message, finish_reason="length" if first else "stop"),
                ], usage=None)

        client = _mock_transport_client(monkeypatch, OpenAIClient, model="gpt-test", completions=Completions())
    else:
        pytest.importorskip("anthropic")

        class FirstBlock:
            text = "Partial."

            @property
            def type(self):
                coordinate()
                return "text"

        first = _response(stop_reason="max_tokens")
        first.content = [FirstBlock()]
        _install_fake_sdk(monkeypatch, [first, _response(text="Complete.")])
        client = _build_client()
        assert isinstance(client, AnthropicMessagesClient)

    def invoke(prompt):
        client.complete([LLMMessage(role="user", content=prompt)])
        return current_provider_call_receipt().finish_reason

    with ThreadPoolExecutor(max_workers=1) as pool:
        partial = pool.submit(invoke, "first")
        try:
            assert first_has_finish_reason.wait(timeout=5)
            assert invoke("second") == "stop"
        finally:
            second_has_receipt.set()
        assert partial.result() == "length"
