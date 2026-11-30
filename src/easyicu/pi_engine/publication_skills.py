"""Run-bound publication guidance derived from the Settings skill registry."""

from pathlib import Path
from typing import Any, Mapping

from easyicu.research_agent.publication_skills import PUBLICATION_SKILLS

_MAX_GUIDANCE = 6000


def publication_snapshot(settings: Mapping[str, Any], selected_ids=None) -> dict:
    registry = {skill.skill_id: skill for skill in PUBLICATION_SKILLS}
    if selected_ids is None:
        selected_ids = [
            skill.skill_id
            for skill in PUBLICATION_SKILLS
            if settings.get("science_skills_enabled", True)
            and settings.get(skill.setting_key, skill.default_enabled)
        ]
    guidance, advisories = {}, []
    seen = set()
    for skill_id in selected_ids:
        if isinstance(skill_id, str) and skill_id in seen:
            continue
        if isinstance(skill_id, str):
            seen.add(skill_id)
        if (
            not isinstance(skill_id, str)
            or skill_id not in registry
            or skill_id not in {"nature-writing", "nature-figure"}
        ):
            advisories.append(
                {"code": "publication_skill_unknown", "severity": "advisory"}
            )
            continue
        skill = registry[skill_id]
        if skill_id == "nature-writing":
            path = (
                Path(__file__).parent.parent
                / "research_agent/providers/prompts/v1/nature_writing.txt"
            )
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                advisories.append(
                    {"code": "publication_guidance_unavailable", "severity": "advisory"}
                )
                continue
        else:
            text = skill.scope + "\n" + "\n".join(skill.invariants)
        guidance[skill_id] = text.strip()[:_MAX_GUIDANCE]
    return {"guidance": guidance, "applied_skill_ids": [], "advisories": advisories}


def bind_publication_skills(receipt, settings: Mapping[str, Any]) -> None:
    receipt._receipt["publication_skills"] = publication_snapshot(settings)
    receipt._write()
