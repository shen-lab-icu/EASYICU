"""Read the typed population from the exact plan offered for human review.

This is a display projection, not a research execution authority.  Missing,
legacy, altered, or differently normalized evidence yields no projection.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping

from easyicu.research_agent.authority.plan_review import PlanReviewAuthority
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.contracts.frozen_payload import thaw_payload
from easyicu.research_agent.planning.population_compile import compile_population
from easyicu.research_agent.planning.cohort_contract import cohort_concept_id_scope, sealed_cohort_concept_ids
from easyicu.research_agent.planning.population_spec import (
    ConditionPresent,
    EventAbsent,
    Measurement,
    PopulationSpec,
    population_missing_policy_keys,
)
from easyicu.research_agent.planning.progressive_artifacts import ProgressivePlanningAuthority
from easyicu.research_agent.planning.progressive_contract import (
    ProgressivePlanCompileReceipt, ProgressivePlanSkeleton,
)
from easyicu.research_agent.planning.scientific_review import (
    plan_time_zero_hours, trajectory_representation_facts,
)
from easyicu.research_agent.research_context.typed import parse_research_context_json
from easyicu.research_agent.schema import AnalysisPlan

from easyicu.webserver.typed_choices import confirm_choice

_MAX_FILE = 16 * 1024 * 1024
_FILES = {
    "progressive_planning_authority": "progressive_planning_authority.json",
    "progressive_plan_skeleton": "progressive_plan_skeleton.json",
    "progressive_plan_compile_receipt": "progressive_plan_compile_receipt.json",
    "research_context": "research_context.json",
}
POPULATION_DECISION = "population_criterion_decision_unconfirmed"
_MISSING_POLICY_COPY = {
    "complete_case": (
        "Exclude stays with missing values (recommended default)", "排除数值缺失的记录（推荐默认）",
        "Exclude a stay when a listed criterion cannot be evaluated.",
        "所列条件无法判定时，排除该条记录。",
    ),
    "treat_as_not_met": (
        "Treat the condition as not met", "视为条件未满足",
        "Missing values fail inclusion conditions and do not trigger exclusion predicates.",
        "缺失值视为未满足纳入条件，也不会触发排除判定。",
    ),
    "stop": (
        "Stop if any value is missing", "数值缺失时停止",
        "Stop analysis if a listed criterion cannot be evaluated for a remaining stay.",
        "如剩余记录中有所列条件无法判定，停止分析。",
    ),
}


def population_missing_policy_question(
    projection: Any, *, study: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Offer one explicit policy for the unresolved criteria of this reviewed plan."""
    if not isinstance(projection, Mapping):
        return None
    plan_sha256 = projection.get("plan_sha256")
    raw_criteria = projection.get("criteria")
    if not isinstance(plan_sha256, str) or len(plan_sha256) != 64 or not isinstance(raw_criteria, list):
        return None
    try:
        spec = PopulationSpec.model_validate({"criteria": [row["criterion"] for row in raw_criteria]})
    except (KeyError, TypeError, ValueError):
        return None
    unresolved = [
        item for item in spec.criteria
        if isinstance(item, (ConditionPresent, EventAbsent, Measurement)) and item.missing_policy is None
    ]
    if not unresolved:
        return None
    question = str(study.get("question") or "")
    card = {
        "plan_sha256": plan_sha256,
        "study_revision": study.get("revision"),
        "confirmation_source": "system",
        "default_option": "complete_case",
        **confirm_choice(
            "complete_case",
            "The data leave these criteria unclassified when their inputs are missing. Exclusion keeps the eligibility definition consistent.",
            "这些条件的输入缺失时无法判定。排除相应记录可保持纳入标准一致。",
        ),
        "confirmation_keys": [population_missing_policy_keys(item, question) for item in unresolved],
        "options": [
            {
                "option_id": option, "kind": "decision", "recommended": option == "complete_case",
                "label_en": label_en, "label_zh": label_zh, "effect_en": effect_en, "effect_zh": effect_zh,
                "requirement_en": "Review the revised population and approve the new plan before analysis.",
                "requirement_zh": "分析前请核对修订后的人群并批准新计划。",
            }
            for option, (label_en, label_zh, effect_en, effect_zh) in _MISSING_POLICY_COPY.items()
        ],
    }
    return {
        "code": POPULATION_DECISION,
        "question": "Choose how to handle missing or indeterminate values for " + ", ".join(item.quote for item in unresolved),
        "question_zh": "请选择以下人群条件遇到缺失或无法判定的数值时如何处理：" + "、".join(item.quote for item in unresolved),
        "requires_user_authorization": True,
        "decision_context": {**card, "card_sha256": canonical_sha256(card)},
    }


def _bytes(path: Path, digest: str) -> bytes:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_FILE:
        raise ValueError("population review evidence unavailable")
    data = path.read_bytes()
    if len(data) > _MAX_FILE or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("population review evidence digest mismatch")
    return data


def _bound_skeleton(run_dir: Path, pending: Any) -> tuple[Any, Any, Any, dict[str, bytes]] | None:
    """The skeleton of the exact plan offered for review, with its authorities, or ``None``."""
    authorities = []
    for request in pending.requests:
        payload = request.payload if isinstance(request.payload, Mapping) else {}
        raw = payload.get("plan_review_authority")
        if raw is None:
            continue
        if not isinstance(raw, Mapping):
            return None
        authorities.append(PlanReviewAuthority.model_validate(raw))
    if not authorities or any(a != authorities[0] for a in authorities[1:]):
        return None
    review = authorities[0]
    content = {
        key: _bytes(Path(run_dir) / filename, review.evidence_sha256[key])
        for key, filename in _FILES.items()
    }
    authority = ProgressivePlanningAuthority.model_validate_json(content["progressive_planning_authority"])
    skeleton_json = json.loads(content["progressive_plan_skeleton"])
    skeleton = ProgressivePlanSkeleton.model_validate(skeleton_json)
    receipt = ProgressivePlanCompileReceipt.model_validate_json(content["progressive_plan_compile_receipt"])
    if (
        authority.normalized_plan_sha256 != review.plan_sha256
        or authority.skeleton_artifact_sha256 != review.evidence_sha256["progressive_plan_skeleton"]
        or authority.compile_receipt_artifact_sha256 != review.evidence_sha256["progressive_plan_compile_receipt"]
        or canonical_sha256(skeleton_json) != authority.compiled_skeleton_sha256
        or receipt.skeleton_sha256 != authority.compiled_skeleton_sha256
        or receipt.analysis_plan_sha256 != authority.compiled_analysis_plan_sha256
    ):
        return None
    return review, authority, skeleton, content


def host_stated_population(*, run_dir: Path, pending: Any) -> list[dict[str, Any]]:
    """The population conditions the host stated from the question for this exact plan (S1757).

    Display only: the plan card says the system added them from the question,
    with 修改人群 as the way to change them.  Unbound evidence shows nothing.
    """
    try:
        bound = _bound_skeleton(run_dir, pending)
        if bound is None:
            return []
        return [item.model_dump(mode="json") for item in bound[2].cohort.host_stated_population]
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        return []


def reviewed_population_spec(*, run_dir: Path, pending: Any,
                             study_context_id: str | None = None) -> dict[str, Any] | None:
    """Return only source criteria bound to this pending review's exact plan."""
    try:
        bound = _bound_skeleton(run_dir, pending)
        if bound is None:
            return None
        review, authority, skeleton, content = bound
        raw_spec = skeleton.cohort.population_spec
        if raw_spec is None:
            return None
        spec = PopulationSpec.model_validate(raw_spec)
        context = parse_research_context_json(content["research_context"].decode("utf-8"))
        with cohort_concept_id_scope(sealed_cohort_concept_ids(context)):
            plan = AnalysisPlan.model_validate(thaw_payload(review.plan_payload))
        if plan.cohort is None:
            return None
        if study_context_id is not None:
            from easyicu.webserver.first_observed_run_guard import host_first_observed_review_scope
            scope = host_first_observed_review_scope(study_context_id=study_context_id)
        else:
            scope = nullcontext()
        with scope:
            compiled = compile_population(
                spec, context,
                time_zero_hours=plan_time_zero_hours(context, trajectory_representation_facts(context, plan), None),
            )
        observed = compiled.cohort_definition().plan_dict()
        approved = plan.cohort.plan_dict()
        if {k: v for k, v in observed.items() if k != "name"} != {
            k: v for k, v in approved.items() if k != "name"
        }:
            return None
        return {
            "schema_version": "easyicu.reviewed_population_spec_projection/1",
            "plan_sha256": review.plan_sha256,
            "skeleton_sha256": authority.compiled_skeleton_sha256,
            "criteria": [
                {"criterion": item.criterion.model_dump(mode="json"), "disposition": item.disposition}
                for item in compiled.criteria
            ],
        }
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        return None
