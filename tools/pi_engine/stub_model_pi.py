"""Deterministic Responses API SSE stub model for offline engine=pi dry runs.

Adapted from C180 spike/harness/stub_model.py. Never touches the network.
Drives the real pi 1.6.0 client through registered pe_* tools and verifies that
every follow-up request includes the guarded tool output.
"""

from __future__ import annotations

import json
from typing import Any, Iterator


def build_rounds(available_tools: set[str]) -> list[tuple[str, dict[str, Any]]]:
    """Select an ordered stub tool-call sequence based on the active pe_* catalog."""
    rounds: list[tuple[str, dict[str, Any]]] = []
    if "pe_data_describe" in available_tools:
        rounds.append(("pe_data_describe", {"include_docs": True}))
    if "pe_results_write" in available_tools:
        rounds.append(("pe_results_write", {"title": "Synthetic Aggregate Dry Run", "analysis_n": 30}))
    if "pe_validators_check" in available_tools:
        rounds.append(("pe_validators_check", {}))
    if not rounds and available_tools:
        first = sorted(available_tools)[0]
        rounds.append((first, {}))
    return rounds


def fixture(index: int, rounds: list[tuple[str, dict[str, Any]]], model: str) -> Iterator[bytes]:
    """Yield Responses API SSE chunks for turn `index`."""
    response_id = f"resp_pm7_stub_{index}"
    if index < len(rounds):
        tool_name, args = rounds[index]
        item = {
            "type": "function_call",
            "id": f"fc_pm7_stub_{index}",
            "call_id": f"call_pm7_stub_{index}",
            "name": tool_name,
            "arguments": json.dumps(args),
            "status": "completed",
        }
        added = {"output_index": 0, "item": {**item, "arguments": "", "status": "in_progress"}}
        middle = [
            (
                "response.function_call_arguments.delta",
                {"output_index": 0, "item_id": item["id"], "delta": item["arguments"]},
            ),
            (
                "response.function_call_arguments.done",
                {"output_index": 0, "item_id": item["id"], "name": tool_name, "arguments": item["arguments"]},
            ),
        ]
    else:
        item = {
            "type": "message",
            "id": f"msg_pm7_stub_{index}",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Offline engine=pi dry run complete.", "annotations": []}],
        }
        part = item["content"][0]
        added = {"output_index": 0, "item": {**item, "content": [], "status": "in_progress"}}
        fields = {"output_index": 0, "item_id": item["id"], "content_index": 0}
        middle = [
            ("response.content_part.added", {**fields, "part": {**part, "text": ""}}),
            ("response.output_text.delta", {**fields, "delta": part["text"], "logprobs": []}),
            ("response.output_text.done", {**fields, "text": part["text"], "logprobs": []}),
            ("response.content_part.done", {**fields, "part": part}),
        ]

    response = {
        "id": response_id,
        "object": "response",
        "model": model,
        "created_at": 1,
        "status": "completed",
        "output": [item],
        "error": None,
        "incomplete_details": None,
        "usage": {
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }
    events = [
        ("response.created", {"response": {**response, "output": [], "status": "in_progress", "usage": None}}),
        ("response.output_item.added", added),
        *middle,
        ("response.output_item.done", {"output_index": 0, "item": item}),
        ("response.completed", {"response": response}),
    ]
    for seq, (event_name, body) in enumerate(events):
        data = json.dumps({"type": event_name, "sequence_number": seq, **body})
        yield f"event: {event_name}\ndata: {data}\n\n".encode("utf-8")
