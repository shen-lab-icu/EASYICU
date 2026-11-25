"""Bind the plan owner's deliverables recommendation to a live review card."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.contracts.product_files import HOST_DELIVERY_CLARIFICATION, PlanDeliverables
from easyicu.research_agent.planning.requirement_coverage import confirmed_deliverables_default, recommend_plan_deliverables
from easyicu.webserver.study_contexts import scientific_configuration_sha256

DECISION_CODE = "PLAN_DELIVERABLES_DEFAULT"
OPTION_ID = "confirm_deliverables_default"

_REASONS = {
    "stated_manuscript_requirement": {
        "en": "The plan's stated requirements call for a manuscript.",
        "zh": "方案记录的明确要求包含论文。",
    },
    "request_manuscript_intent": {
        "en": "The research request calls for a manuscript.",
        "zh": "研究请求提出撰写论文。",
    },
    "no_manuscript_intent": {
        "en": "The research request states no manuscript intent.",
        "zh": "研究请求未提出撰写论文。",
    },
}


def deliverables_default_card(
    study: Mapping[str, Any], run: Mapping[str, Any], authority: Mapping[str, Any],
) -> tuple[dict[str, Any], PlanDeliverables] | None:
    """Read one still-actionable card and the exact selection it authorizes."""
    digest = authority.get("plan_sha256")
    revision = study.get("revision")
    if (
        not isinstance(digest, str) or len(digest) != 64
        or not isinstance(revision, int) or revision < 1
        or not run.get("run_id") or run.get("run_id") != authority.get("run_id")
        or run.get("run_status") != "human_review_pending"
        or authority.get("resumable_here") is not True
        or authority.get("scientific_configuration_sha256") != scientific_configuration_sha256(study)
        or not any(
            row.get("reason_code") == HOST_DELIVERY_CLARIFICATION
            for row in authority.get("requests") or () if isinstance(row, Mapping)
        )
    ):
        return None
    raw = authority.get("deliverables")
    if not isinstance(raw, Mapping):
        return None
    try:
        selection = PlanDeliverables.model_validate(raw)
    except ValueError:
        return None
    if selection.confirmed:
        return None
    default = selection.recommended_default
    question = str(study.get("question") or "").strip()
    if default is None and selection.check and question:
        # Earlier reviewed plans already sealed the individual Yes/No facts.
        # Read the recommendation through the same owner without changing that plan.
        default = recommend_plan_deliverables(
            question, requested=selection.requested, excluded=selection.excluded,
        )
    if default is None:
        return None
    application = confirmed_deliverables_default(selection, default)
    card = {
        "study_revision": revision,
        "source_run_id": run["run_id"],
        "plan_sha256": digest,
        "recommended_option_id": OPTION_ID,
        "confirm_action": OPTION_ID,
        "confirmation_source": "system",
        "recommendation_reason": _REASONS[default.basis],
        "selection": application.model_dump(mode="json"),
        "options": [{
            "kind": "decision", "option_id": OPTION_ID, "recommended": True,
            "label_en": "Use recommended deliverables", "label_zh": "采用推荐交付物",
        }],
    }
    return {"code": DECISION_CODE, "decision_context": {**card, "card_sha256": canonical_sha256(card)}}, application
