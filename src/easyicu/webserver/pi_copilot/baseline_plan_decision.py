"""Review an inherited baseline roster that a signed suite cannot describe."""

from __future__ import annotations

import hmac
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field

from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.planning.baseline_requirements import AcceptedBaselineRequirements
from easyicu.research_agent.planning.family_spec.request import AcceptedBaselineSuiteConflict
from easyicu.webserver import state_paths, study_contexts

DECISION_CODE = "ACCEPTED_BASELINE_SUITE_CONFLICT"
OPTION_ID = "continue_with_suite_baseline"
_FAILURE_CODE = "research_pipeline_progressive_compile_failed"
_REASON_CODE = "progressive_family_spec_accepted_baseline_unsatisfiable"


class BaselineSuiteDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    decision_code: Literal["ACCEPTED_BASELINE_SUITE_CONFLICT"] = DECISION_CODE
    run_id: str = Field(min_length=1, max_length=160)
    scientific_configuration_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    roster_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    conflict: Literal["no_table", "outside_table"]
    card_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


def baseline_stop_decision(
    study: Mapping[str, Any], *, run_id: str, code: str, exc: BaseException,
) -> dict[str, Any] | None:
    conflict = exc.__cause__
    if (code != _FAILURE_CODE or getattr(exc, "reason_code", None) != _REASON_CODE
            or not isinstance(conflict, AcceptedBaselineSuiteConflict)):
        return None
    body = {
        "decision_code": DECISION_CODE,
        "run_id": run_id,
        "scientific_configuration_sha256": study_contexts.scientific_configuration_sha256(dict(study)),
        "roster_sha256": conflict.roster_sha256,
        "conflict": conflict.conflict,
    }
    return BaselineSuiteDecision(**body, card_sha256=canonical_sha256(body)).model_dump(mode="json")


def _decision(manifest: Any) -> BaselineSuiteDecision | None:
    if (not isinstance(manifest, Mapping) or manifest.get("status") != "plan_decision_pending"
            or manifest.get("failure_code") != _FAILURE_CODE or manifest.get("analysis_started") is not False):
        return None
    try:
        card = BaselineSuiteDecision.model_validate(manifest.get("plan_decision"))
    except ValueError:
        return None
    if card.run_id != manifest.get("run_id") or card.card_sha256 != canonical_sha256(
        card.model_dump(mode="json", exclude={"card_sha256"})
    ):
        return None
    return card


def baseline_stop_result(wrapper_dir: Path) -> dict[str, Any] | None:
    """Turn the persisted pre-analysis stop into a pending review result."""
    try:
        manifest = json.loads((wrapper_dir / "source_run_manifest.json").read_bytes())
        card = _decision(manifest)
        if card is None:
            return None
        gate = json.loads((wrapper_dir / "quality_gate.json").read_bytes())["gate"]
    except (OSError, ValueError, KeyError):
        return None
    return {
        "run_id": card.run_id, "project_dir": str(wrapper_dir), "status": "plan_decision_pending",
        "gate": gate, "human_review_pending": False, "analysis_started": False, "uploads": 0,
    }


def _receipt_path(study: Mapping[str, Any], configuration: str, roster: str) -> Path:
    key = canonical_sha256([study["id"], configuration, roster])
    return state_paths.state_root() / "baseline-review-choices" / f"{key}.json"


def _confirmed(study: Mapping[str, Any], configuration: str, roster: str) -> BaselineSuiteDecision | None:
    path = _receipt_path(study, configuration, roster)
    try:
        if path.stat().st_size > 4096:
            return None
        card = BaselineSuiteDecision.model_validate_json(path.read_bytes())
    except (OSError, ValueError):
        return None
    if (card.scientific_configuration_sha256 != configuration or card.roster_sha256 != roster
            or card.card_sha256 != canonical_sha256(card.model_dump(mode="json", exclude={"card_sha256"}))):
        return None
    return card


def baseline_after_confirmation(
    study: Mapping[str, Any], roster: AcceptedBaselineRequirements | None,
) -> AcceptedBaselineRequirements | None:
    """Waive only the exact inherited roster reviewed on the same study configuration."""
    if roster is not None and _confirmed(
        study, study_contexts.scientific_configuration_sha256(dict(study)),
        canonical_sha256(roster.model_dump(mode="json")),
    ):
        return None
    return roster


def _current_card(study: Mapping[str, Any], payloads: Mapping[str, Any]) -> BaselineSuiteDecision | None:
    card = _decision(payloads.get("source_run_manifest.json"))
    return card if card and card.scientific_configuration_sha256 == (
        study_contexts.scientific_configuration_sha256(dict(study))
    ) else None


def pending_baseline_question(
    study: Mapping[str, Any], payloads: Mapping[str, Any],
) -> dict[str, Any] | None:
    card = _current_card(study, payloads)
    if card is None or _confirmed(study, card.scientific_configuration_sha256, card.roster_sha256):
        return None
    no_table = card.conflict == "no_table"
    return {
        "code": DECISION_CODE,
        "requires_user_authorization": True,
        "decision_context": {
            "card_sha256": card.card_sha256,
            "options": [{
                "kind": "decision", "option_id": OPTION_ID,
                "label_en": "Confirm and regenerate the plan (recommended)",
                "label_zh": "确认并重新生成计划（推荐）",
                "effect_en": (
                    "The signed design has no baseline table. The new plan will use the signed design and omit "
                    "the carried-over baseline roster."
                    if no_table else
                    "The signed design's baseline table covers its prespecified adjustment columns. "
                    "The new plan will keep that table and omit the carried-over rows outside those columns."
                ),
                "effect_zh": (
                    "已签署设计没有基线表。新计划将采用已签署设计，并省略沿用的基线变量清单。"
                    if no_table else
                    "已签署设计的基线表覆盖预先指定的调整变量。新计划将保留该表，并省略清单中超出范围的变量。"
                ),
                "requirement_en": "You will review the new plan before analysis can start.",
                "requirement_zh": "分析开始前，您仍需审阅新计划。",
            }],
        },
    }


def baseline_choice_confirmed(study: Mapping[str, Any], payloads: Mapping[str, Any]) -> bool:
    card = _current_card(study, payloads)
    return bool(card and _confirmed(study, card.scientific_configuration_sha256, card.roster_sha256))


def confirm_baseline_choice(
    study: Mapping[str, Any], *, run: Mapping[str, Any], payloads: Mapping[str, Any],
    option_id: str, card_sha256: str | None,
) -> dict[str, Any]:
    from .plan_decisions import PlanDecisionError

    card = _current_card(study, payloads)
    if (card is None or card.run_id != run.get("run_id")
            or card.scientific_configuration_sha256 != run.get("scientific_configuration_sha256")
            or option_id != OPTION_ID or not hmac.compare_digest(card_sha256 or "", card.card_sha256)):
        raise PlanDecisionError(
            "plan_decision_source_superseded",
            "The baseline decision changed. Reload the current plan choice.",
        )
    path = _receipt_path(study, card.scientific_configuration_sha256, card.roster_sha256)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(card.model_dump_json())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {
        "ok": True, "status": "confirmed", "code": "plan_decision_confirmed",
        "decision_code": DECISION_CODE, "option_id": OPTION_ID, "next_action": "replan",
    }
