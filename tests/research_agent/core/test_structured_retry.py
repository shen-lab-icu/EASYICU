"""Tests for the structured-response retry wrapper.

This is the general fix for the planner-JSON-parse crash observed in
the 3-rep reproducibility experiment (rep3 vasopressor): on parse
failure, feed the error back to the LLM as a feedback message and let
it try again. The wrapper is role-agnostic so the same retry policy
applies to planner / replanner / writer / any future structured-output
agent.
"""

from __future__ import annotations

import json
from typing import Literal

import pytest
from pydantic import BaseModel

from easyicu.research_agent.providers.llm import LLMMessage
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.providers.structured_retry import (
    StructuredResponseFailure,
    call_llm_with_structured_retry,
)


def test_structured_retry_returns_first_success_without_retrying():
    client = ScriptedMockLLMClient(['{"value": 42}'])
    out = call_llm_with_structured_retry(
        client,
        [LLMMessage(role="user", content="give json")],
        parser=lambda raw: json.loads(raw),
        role="probe",
        max_retries=2,
    )
    assert out == {"value": 42}
    assert len(client.calls) == 1, "no retry should have happened"


@pytest.mark.parametrize("error_type", [TypeError, RuntimeError])
def test_a_caller_can_propagate_programming_errors_without_retrying(error_type):
    client = ScriptedMockLLMClient(['{"value": 42}'], repeat_last=True)
    error = error_type("synthetic parser bug")
    events = []

    def broken_parser(raw):
        raise error

    with pytest.raises(error_type) as stopped:
        call_llm_with_structured_retry(
            client, [], parser=broken_parser,
            retryable_parse_error=lambda exc: isinstance(exc, ValueError),
            progress_callback=events.append,
        )

    assert stopped.value is error
    assert len(client.calls) == 1
    assert [event.phase for event in events] == ["started"]


def test_structured_retry_forwards_one_immutable_schema_on_every_attempt():
    from easyicu.research_agent.providers.protocol import StructuredOutputRequest

    request = StructuredOutputRequest.from_schema(
        name="probe",
        schema={
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
            "additionalProperties": False,
        },
    )
    client = ScriptedMockLLMClient(["bad", '{"value": 7}'])

    result = call_llm_with_structured_retry(
        client,
        [LLMMessage(role="user", content="give json")],
        parser=json.loads,
        max_retries=1,
        structured_output=request,
    )

    assert result == {"value": 7}
    assert [call[1]["structured_output"] for call in client.calls] == [
        request,
        request,
    ]


def test_structured_retry_feeds_error_back_and_succeeds_on_second_attempt():
    bad = "{ not valid json"
    good = '{"value": 7}'
    client = ScriptedMockLLMClient([bad, good])

    out = call_llm_with_structured_retry(
        client,
        [LLMMessage(role="user", content="give json")],
        parser=lambda raw: json.loads(raw),
        role="planner",
        max_retries=2,
        format_reminder="The JSON must include the key 'value'.",
    )
    assert out == {"value": 7}
    # Two calls: the failed one and the retry that succeeded.
    assert len(client.calls) == 2
    # The retry conversation must include the original user message, the
    # failed assistant turn (verbatim), and a new user-feedback message.
    retry_msgs = client.calls[1][0]
    roles = [m.role for m in retry_msgs]
    assert roles[0] == "user"
    assert roles[-2] == "assistant"
    assert retry_msgs[-2].content == bad
    assert roles[-1] == "user"
    feedback_content = retry_msgs[-1].content
    assert "could not be parsed" in feedback_content
    assert "JSONDecodeError" in feedback_content
    # format_reminder must be included
    assert "must include the key 'value'" in feedback_content


def test_structured_retry_projects_safe_attempt_lifecycle_without_model_payload():
    events = []
    client = ScriptedMockLLMClient(["not-json", '{"value": 7}'])

    out = call_llm_with_structured_retry(
        client,
        [LLMMessage(role="user", content="give json")],
        parser=lambda raw: json.loads(raw),
        role="planner",
        max_retries=1,
        progress_callback=events.append,
    )

    assert out == {"value": 7}
    assert [event.phase for event in events] == [
        "started",
        "rejected",
        "started",
        "accepted",
    ]
    assert [(event.attempt, event.total_attempts) for event in events] == [
        (1, 2),
        (1, 2),
        (2, 2),
        (2, 2),
    ]
    assert events[1].error_class == "JSONDecodeError"
    assert all(not hasattr(event, "raw_response") for event in events)


def test_structured_retry_projects_bounded_validation_coordinates():
    class Probe(BaseModel):
        value: int

    events = []
    client = ScriptedMockLLMClient(['{"value": "invalid"}', '{"value": 7}'])

    out = call_llm_with_structured_retry(
        client,
        [LLMMessage(role="user", content="give json")],
        parser=Probe.model_validate_json,
        role="planner",
        max_retries=1,
        progress_callback=events.append,
    )

    assert out.value == 7
    rejected = events[1]
    assert rejected.validation_stage == "schema_validation"
    assert rejected.validation_issues
    assert rejected.violation_sha256
    assert "invalid" not in repr(rejected)


@pytest.mark.parametrize("phase", ["started", "rejected", "accepted"])
def test_typed_host_control_signal_stops_structured_attempts(phase):
    from easyicu.research_agent.orchestration.progress import ProgressControlSignal

    signal = ProgressControlSignal("host requested cancellation")
    client = ScriptedMockLLMClient(["not-json" if phase == "rejected" else "{}", "{}"])

    def callback(event):
        if event.phase == phase:
            raise signal

    with pytest.raises(ProgressControlSignal) as raised:
        call_llm_with_structured_retry(
            client, [LLMMessage(role="user", content="give json")],
            parser=json.loads, max_retries=1, progress_callback=callback,
        )

    assert raised.value is signal
    assert len(client.calls) == (0 if phase == "started" else 1)


def test_parser_host_control_signal_is_not_a_retriable_schema_error():
    from easyicu.research_agent.orchestration.progress import ProgressControlSignal

    signal = ProgressControlSignal("host requested cancellation")
    client = ScriptedMockLLMClient(["{}", "{}"])

    def parser(_raw):
        raise signal

    with pytest.raises(ProgressControlSignal) as raised:
        call_llm_with_structured_retry(
            client, [LLMMessage(role="user", content="give json")],
            parser=parser, max_retries=1,
        )

    assert raised.value is signal
    assert len(client.calls) == 1


def test_noncontrol_progress_observer_failure_remains_advisory():
    client = ScriptedMockLLMClient(["not-json", '{"value": 7}'])

    def broken_observer(_event):
        raise RuntimeError("optional observer disconnected")

    value = call_llm_with_structured_retry(
        client, [LLMMessage(role="user", content="give json")],
        parser=json.loads, max_retries=1, progress_callback=broken_observer,
    )

    assert value == {"value": 7}
    assert len(client.calls) == 2


def test_structured_retry_raises_after_exhausting_retries():
    client = ScriptedMockLLMClient(["bad-1", "bad-2", "bad-3"])
    with pytest.raises(StructuredResponseFailure) as ctx:
        call_llm_with_structured_retry(
            client,
            [LLMMessage(role="user", content="x")],
            parser=lambda raw: json.loads(raw),
            role="planner",
            max_retries=2,
        )
    err = ctx.value
    assert err.role == "planner"
    assert len(err.attempts) == 3, "should record every attempt"
    # All attempts should have error fields set.
    assert all(a.error_class == "JSONDecodeError" for a in err.attempts)
    # Three LLM calls
    assert len(client.calls) == 3


def test_structured_retry_max_retries_zero_means_single_call():
    client = ScriptedMockLLMClient(["nope"])
    with pytest.raises(StructuredResponseFailure):
        call_llm_with_structured_retry(
            client,
            [LLMMessage(role="user", content="x")],
            parser=lambda raw: json.loads(raw),
            role="solo",
            max_retries=0,
        )
    assert len(client.calls) == 1, "max_retries=0 should call exactly once"


def test_structured_retry_four_retries_means_five_total_attempts():
    client = ScriptedMockLLMClient(["bad-1", "bad-2", "bad-3", "bad-4", "bad-5"])
    with pytest.raises(StructuredResponseFailure):
        call_llm_with_structured_retry(
            client,
            [LLMMessage(role="user", content="x")],
            parser=lambda raw: json.loads(raw),
            role="planner",
            max_retries=4,
        )
    assert len(client.calls) == 5


def test_structured_retry_handles_value_error_from_parser():
    """Parser may raise any exception — wrapper catches them all and feeds back."""

    def picky_parser(raw: str) -> dict:
        data = json.loads(raw)  # may raise JSONDecodeError
        if "required_key" not in data:
            raise ValueError("missing required_key")
        return data

    client = ScriptedMockLLMClient(['{"other_key": 1}', '{"required_key": "ok"}'])
    out = call_llm_with_structured_retry(
        client,
        [LLMMessage(role="user", content="x")],
        parser=picky_parser,
        role="planner",
        max_retries=2,
    )
    assert out == {"required_key": "ok"}
    assert len(client.calls) == 2
    feedback = client.calls[1][0][-1].content
    assert "ValueError" in feedback
    assert "missing required_key" in feedback


def test_structured_retry_feedback_includes_validation_error_detail():
    """Retry feedback names the field and constraint without echoing the input."""

    class Payload(BaseModel):
        category: Literal["accepted_category"]

    client = ScriptedMockLLMClient(
        ['{"category": "rejected_category"}', '{"category": "accepted_category"}']
    )
    out = call_llm_with_structured_retry(
        client,
        [LLMMessage(role="user", content="give json")],
        parser=lambda raw: Payload.model_validate_json(raw),
        role="planner",
        max_retries=1,
    )
    assert out.category == "accepted_category"
    assert len(client.calls) == 2
    feedback = client.calls[1][0][-1].content
    assert "ValidationError" in feedback
    assert "category: Input should be 'accepted_category'" in feedback
    assert "rejected_category" not in feedback


def test_structured_retry_does_not_mutate_original_messages():
    """The caller's messages list must be untouched by the retry loop."""
    original = [LLMMessage(role="user", content="x")]
    client = ScriptedMockLLMClient(["bad", '{"ok": true}'])
    call_llm_with_structured_retry(
        client,
        original,
        parser=lambda raw: json.loads(raw),
        role="x",
        max_retries=1,
    )
    assert original == [LLMMessage(role="user", content="x")]
    assert len(original) == 1


def test_structured_retry_keeps_only_latest_failed_response() -> None:
    client = ScriptedMockLLMClient(["bad-1", "bad-2", '{"ok": true}'])

    result = call_llm_with_structured_retry(
        client,
        [LLMMessage(role="user", content="base")],
        parser=lambda raw: json.loads(raw),
        role="planner",
        max_retries=2,
    )

    assert result == {"ok": True}
    third_messages = client.calls[2][0]
    assert [message.role for message in third_messages] == [
        "user",
        "assistant",
        "user",
    ]
    assert third_messages[-2].content == "bad-2"
    assert all(message.content != "bad-1" for message in third_messages)


def test_structured_retry_can_regenerate_without_replaying_large_failed_response() -> None:
    failed = '{"large_payload":"' + ("x" * 20_000) + '"}'
    client = ScriptedMockLLMClient([failed, '{"ok": true}'])

    def require_ok(raw: str) -> dict:
        parsed = json.loads(raw)
        if "ok" not in parsed:
            raise ValueError("replace the invalid field")
        return parsed

    result = call_llm_with_structured_retry(
        client,
        [LLMMessage(role="user", content="immutable base")],
        parser=require_ok,
        role="planner",
        max_retries=1,
        include_failed_response_on_retry=False,
    )

    assert result == {"ok": True}
    retry_messages = client.calls[1][0]
    assert [message.role for message in retry_messages] == ["user", "user"]
    assert retry_messages[0].content == "immutable base"
    assert failed not in {message.content for message in retry_messages}
    assert "replace the invalid field" in retry_messages[-1].content


def test_structured_retry_can_project_failed_response_for_bounded_memory() -> None:
    failed = '{"large_prose":"' + ("x" * 20_000) + '","keep":"coordinate"}'
    client = ScriptedMockLLMClient([failed, '{"ok": true}'])

    def require_ok(raw: str) -> dict:
        parsed = json.loads(raw)
        if "ok" not in parsed:
            raise ValueError("repair the coordinate")
        return parsed

    result = call_llm_with_structured_retry(
        client,
        [LLMMessage(role="user", content="immutable base")],
        parser=require_ok,
        role="planner",
        max_retries=1,
        failed_response_transform=lambda _raw: '{"keep":"coordinate"}',
    )

    assert result == {"ok": True}
    retry_messages = client.calls[1][0]
    assert retry_messages[-2].content == '{"keep":"coordinate"}'
    assert failed not in {message.content for message in retry_messages}
