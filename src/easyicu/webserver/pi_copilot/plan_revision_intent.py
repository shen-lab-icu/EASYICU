"""Recognize a user's explicit request to revise the current candidate plan."""

from __future__ import annotations

import re
from typing import Any

from .plan_decisions import ROSTER_ARRANGEMENT_DECISION
from .turn_authority import infer_explicit_turn_actions

_REVISION_REQUEST = re.compile(
    r"(?:修订|修正|修改|调整|完善)[^。.!！?？;；,，]{0,24}(?:计划|方案)"
    r"|\b(?:revise|amend|modify|update)\s+(?:(?:the|this|current|complete|candidate|research|analysis)\s+)*plan\b",
    re.IGNORECASE,
)
_PLACEHOLDER_PREFIXES = (
    "Please revise the complete research plan using the following review comments, preserve the original question and data source, and explain the changes. Do not start analysis:",
    "请根据以下审阅意见修订整份研究计划，保留原始问题与数据来源，并说明修改依据。不要开始分析：",
)
_ANALYSE_BOTH_REPLY = re.compile(
    r"(?:please\s+)?analy[sz]e\s+both(?:\s+separately)?[.!]?|(?:请)?(?:两者都分析|两者都分别分析)[。！]?",
    re.IGNORECASE,
)


def is_analyse_both_reply(message: str) -> bool:
    """Recognize a direct choice without granting a general execution turn."""
    return bool(_ANALYSE_BOTH_REPLY.fullmatch(" ".join(message.split())))


def _has_amendment(message: str) -> bool:
    text = str(message or "").strip()
    for prefix in _PLACEHOLDER_PREFIXES:
        if text.lower().startswith(prefix.lower()):
            return bool(text[len(prefix):].strip(" \t\n:：,，.。!！"))
    # A bare "revise the plan" does not contain the amendment to bind.
    remainder = _REVISION_REQUEST.sub("", text)
    remainder = re.sub(
        r"(?:请|现在|谢谢|供审阅|仅供审阅|只供审阅|不执行分析|不提取数据|不要开始分析|"
        r"please|thank you|for review|do not (?:start|run) analysis)", "", remainder, flags=re.I,
    )
    return bool(re.search(r"[\w\u4e00-\u9fff]", remainder))


def requested_candidate_run(
    message: str, *, message_origin: str | None, projection: Any
) -> str:
    """Return only the authoritative, reviewable run for a typed amendment.

    This is not plan approval. The normal one-turn provider grant and replan
    owner remain responsible for disclosure, freshness and job admission.
    """
    if message_origin not in {"typed", "host_prompt"}:
        return ""
    workflow = projection.workflow
    review = workflow.plan_review_summary or {}
    direct_choice = message_origin == "typed" and exposure_arrangement_decision(
        message, projection=projection, source_run_id=str(review.get("run_id") or ""),
        message_origin=message_origin,
    )
    if not direct_choice and (
        "provider_run" not in infer_explicit_turn_actions(message)
        or not _REVISION_REQUEST.search(message)
        or not _has_amendment(message)
    ):
        return ""
    if message_origin == "host_prompt":
        arrangement = review.get("exposure_arrangement") or {}
        if not any(
            message in labels.values() for labels in (arrangement.get("options") or {}).values()
        ):
            return ""
    run_id = str(review.get("run_id") or "")
    latest = projection.latest_run or {}
    if not run_id or latest.get("run_id") != run_id or (projection.active_job or {}).get("present"):
        return ""
    candidates = [row for row in projection.runs if row.get("run_id") == run_id]
    if len(candidates) != 1:
        return ""
    row = candidates[0]
    if not row.get("authoritative") or row.get("run_status") != "human_review_pending":
        return ""
    if "agent_plan.json" not in (row.get("artifact_names") or []):
        return ""
    return run_id


def exposure_arrangement_decision(
    message: str, *, projection: Any, source_run_id: str, message_origin: str = "host_prompt",
) -> dict[str, Any] | None:
    """The researcher's choice on the plan card's exposure arrangement, as a typed decision (B29).

    Accept an exact host prompt or a direct researcher reply to a live offer.
    """

    if not source_run_id:
        return None
    review = projection.workflow.plan_review_summary or {}
    if str(review.get("run_id") or "") != source_run_id:
        return None
    arrangement = review.get("exposure_arrangement") or {}
    if message_origin == "typed" and is_analyse_both_reply(message):
        typed_offers = [
            item.get("decision_context") or {}
            for item in review.get("authorization_questions") or ()
            if item.get("code") == ROSTER_ARRANGEMENT_DECISION
        ]
        if typed_offers:
            if len(typed_offers) != 1 or typed_offers[0].get("role") != "exposure":
                return None
            card = typed_offers[0]
            if not any(
                option.get("option_id") == "analyse_both" and option.get("kind") == "decision"
                for option in card.get("options") or ()
            ):
                return None
            arrangement = {"primary": card.get("primary_column"), "additional": card.get("additional_columns")}
        elif "analyse_both" not in (arrangement.get("options") or {}):
            return None
        chosen = ["analyse_both"]
    elif message_origin == "host_prompt":
        options = arrangement.get("options") or {}
        chosen = [key for key, labels in options.items() if isinstance(labels, dict) and message in labels.values()]
    else:
        return None
    if len(chosen) != 1:
        return None
    from easyicu.research_agent.planning.question_requirements import ExposureArrangementDecision

    try:
        decision = ExposureArrangementDecision(
            option=chosen[0],
            primary=str(arrangement.get("primary") or ""),
            additional=tuple(str(value) for value in arrangement.get("additional") or ()),
            source_run_id=source_run_id,
        )
    except ValueError:
        return None
    return decision.model_dump(mode="json")

