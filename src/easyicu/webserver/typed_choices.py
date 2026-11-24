"""Common display fields for host-projected scientific clarification cards."""

from typing import Any


def confirm_choice(option_id: str, en: str, zh: str) -> dict[str, Any]:
    return {
        "recommended_option_id": option_id,
        "recommendation_reason": {"en": en, "zh": zh},
        "confirm_action": option_id,
    }


def revise_option(option_id: str, en: str, zh: str, draft_en: str, draft_zh: str) -> dict[str, str]:
    return {
        "option_id": option_id, "kind": "prefill",
        "label_en": en, "label_zh": zh,
        "effect_en": "Open a draft for you to review and send.",
        "effect_zh": "打开草稿，供你核对后发送。",
        "draft_en": draft_en, "draft_zh": draft_zh,
    }


def forward_choice(option: dict[str, str]) -> dict[str, Any]:
    return {"options": [option], "forward_action": option["option_id"]}
