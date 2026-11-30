"""Deterministic offline Responses SSE stub model for engine=pi preflight."""
from __future__ import annotations
from collections.abc import Iterator
import json
from typing import Any


def build_rounds(available_tools: set[str]) -> list[tuple[str, dict[str, Any]]]:
    rounds: list[tuple[str, dict[str, Any]]] = []
    idea = "synthetic_dry_run"
    if "pe_idea_register" in available_tools:
        rounds.append(("pe_idea_register", {"idea_id": idea}))
    if "pe_spec_freeze" in available_tools and "pe_methods_logistic" in available_tools:
        from easyicu.pi_engine.discovery_safeguards import Spec
        from easyicu.research_agent.canonical_json import canonical_sha256

        # The synthetic source contains no verified table. Exercise the registered
        # method's failure and ledger path without reading any clinical dataset.
        method = {"table_path": f"tables/{idea}.parquet", "model": {"outcome": "death", "covariates": ["age"]}}
        spec = {"idea_id": idea, "discovery_db": "miiv", "population": {"adult": True}, "covariates": [],
                "exposure": {"key": "age"}, "outcome": {"key": "death"},
                "method": {"tool": "pe_methods_logistic", "arguments": method}}
        digest = canonical_sha256(Spec.model_validate(spec).model_dump(mode="json"))
        rounds.extend([
            ("pe_spec_freeze", spec),
            ("pe_methods_logistic", method | {"idea_id": idea, "spec_hash": digest}),
        ])
    if "pe_ledger_summary" in available_tools:
        rounds.append(("pe_ledger_summary", {}))
    if "pe_data_describe" in available_tools:
        rounds.append(("pe_data_describe", {"include_docs": True}))
    elif "pe_data_sources" in available_tools:
        rounds.append(("pe_data_sources", {}))
    if "pe_results_write" in available_tools:
        rounds.append(("pe_results_write", {"title": "Synthetic Aggregate Dry Run", "analysis_n": 30}))
    elif "pe_results_record" in available_tools:
        if "pe_sandbox_run_python" in available_tools:
            rounds.append(("pe_sandbox_run_python", {"code": "import json\nprint(json.dumps({'aggregates': {'cohort': {'n': 30}}}))\n"}))
        rounds.append(("pe_results_record", {"mode": "replace", "question": "Synthetic offline dry-run question placeholder.", "database": "miiv", "cohort_flow": [{"step": "eligible", "n": 40}, {"step": "analysis", "n": 30, "excluded": 10, "reason": "synthetic_exclusion"}], "definitions": [{"role": "population", "key": "age"}, {"role": "exposure", "key": "lact"}, {"role": "outcome", "key": "death"}], "estimates": [{"id": "primary", "label": "Synthetic RR", "measure": "RR", "estimate": 1.2, "ci_low": 0.95, "ci_high": 1.5, "p_value": 0.12, "n": 30, "events": 10, "method": "synthetic_stub"}], "limitations": ["Offline stub dry run; no clinical data analyzed."]}))
        if "pe_results_write_manuscript" in available_tools:
            rounds.append(
                (
                    "pe_results_write_manuscript",
                    {
                        "sections": {
                            "title": "Synthetic Aggregate Dry Run",
                            "abstract": (
                                "**Background:** The offline preflight checks aggregate reporting.\n\n"
                                "**Methods:** We submitted a synthetic cohort summary with a fixture estimate.\n\n"
                                "**Results:** The synthetic fixture reports a risk ratio with an interval.\n\n"
                                "**Conclusions:** The preflight exercises report delivery with generated aggregate values."
                            ),
                            "introduction": "Offline preflight check.",
                            "methods": "We recorded generated cohort counts and a fixture risk ratio with an interval. The offline runner then rendered these predefined aggregate inputs into a report.",
                            "results": "Primary RR 1.20 (95% CI 0.95 to 1.50, n = 30, events = 10). These predefined values exercise reporting of the effect estimate, uncertainty, cohort size, and event counts in the offline report.",
                            "discussion": "These generated aggregates exercise the reporting and delivery steps without analyzing clinical data.",
                            "limitations": "Offline stub fixture.",
                            "conclusion": "The synthetic report exercises the path from aggregate recording through package export.",
                        },
                        "citation_keys": ["johnson_mimiciv_2023"],
                    },
                )
            )
    if "pe_validators_check" in available_tools:
        rounds.append(("pe_validators_check", {}))
    elif "pe_validators_flow" in available_tools:
        rounds.append(("pe_validators_flow", {}))
    if "pe_export_package" in available_tools:
        rounds.append(("pe_export_package", {}))
    return rounds or ([(sorted(available_tools)[0], {})] if available_tools else [])


def fixture(index: int, rounds: list[tuple[str, dict[str, Any]]], model: str) -> Iterator[bytes]:
    if index < len(rounds):
        tool_name, args = rounds[index]
        item = {"type": "function_call", "id": f"fc_pm7_stub_{index}", "call_id": f"call_pm7_stub_{index}", "name": tool_name, "arguments": json.dumps(args), "status": "completed"}
        added = {"output_index": 0, "item": {**item, "arguments": "", "status": "in_progress"}}
        middle = [("response.function_call_arguments.delta", {"output_index": 0, "item_id": item["id"], "delta": item["arguments"]}), ("response.function_call_arguments.done", {"output_index": 0, "item_id": item["id"], "name": tool_name, "arguments": item["arguments"]})]
    else:
        item = {"type": "message", "id": f"msg_pm7_stub_{index}", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "Offline engine=pi dry run complete.", "annotations": []}]}
        part, f = item["content"][0], {"output_index": 0, "item_id": f"msg_pm7_stub_{index}", "content_index": 0}
        added = {"output_index": 0, "item": {**item, "content": [], "status": "in_progress"}}
        middle = [("response.content_part.added", {**f, "part": {**part, "text": ""}}), ("response.output_text.delta", {**f, "delta": part["text"], "logprobs": []}), ("response.output_text.done", {**f, "text": part["text"], "logprobs": []}), ("response.content_part.done", {**f, "part": part})]
    resp = {"id": f"resp_pm7_stub_{index}", "object": "response", "model": model, "created_at": 1, "status": "completed", "output": [item], "error": None, "incomplete_details": None, "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120, "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}}
    events = [("response.created", {"response": {**resp, "output": [], "status": "in_progress", "usage": None}}), ("response.output_item.added", added), *middle, ("response.output_item.done", {"output_index": 0, "item": item}), ("response.completed", {"response": resp})]
    for seq, (event_name, body) in enumerate(events):
        yield f"event: {event_name}\ndata: {json.dumps({'type': event_name, 'sequence_number': seq, **body})}\n\n".encode("utf-8")
