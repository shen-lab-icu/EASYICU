"""The question-requirement records as the plan review card reads them.

The planning owner keeps two records of what the question asks of a plan
(``planning.question_requirements``): the planning record, judged on the plan
the Planner compiled, and the judgment of the plan a review request offers,
which is what an approval rests on.  The card reads the judgment of the plan
under review.  Only when there is none, or it judged another plan, does the
card read the planning record, and then it says the judgments may not hold
for the plan.  It lists only what a reviewer must look at, each with its
source: a requirement no step answers or the plan cannot carry out, a claim
the plan made that the host could not verify, and, on a route that lists no
requirements, each concept the question names.  Requirements the host verified
as answered are counted, so the list reads as complete.  A record that exists
but cannot be read is reported as unavailable, never dropped.
"""

from __future__ import annotations

import hmac
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.webserver.typed_choices import confirm_choice
from easyicu.research_agent.planning.progressive_contract import fit_explanatory_text
from easyicu.research_agent.planning.question_quote import QuestionQuoteMatcher
from easyicu.research_agent.planning.question_requirements import (
    INVALID_REQUIREMENT_CLAUSES,
    MAX_QUESTION_REQUIREMENTS,
    MAX_REQUIREMENT_CONCEPTS,
    QUESTION_REQUIREMENTS_FILENAME,
    QUESTION_REQUIREMENTS_REVIEW_FILENAME,
    QUESTION_REQUIREMENTS_REVIEW_SCHEMA_VERSION,
    QUESTION_REQUIREMENT_CAPABILITY_GAP_DECISION,
    QUESTION_REQUIREMENT_NOT_COVERED_DECISION,
    UNKNOWN_KIND_REASON,
    question_requirement_can_adopt_default,
    question_requirement_is_primary,
)

UNREADABLE_REASON = "question_requirements_record_unreadable"
_QUOTE_LIMIT = 240
_INLINE_REQUIREMENT_LIMIT = 120
_NOTE_LIMIT = 300
_SHOWN_DISPOSITIONS = (
    "not_covered",
    "capability_gap",
    "attested",
    "definition_only",
    "adopted_default_with_limitation",
    "covered_by_default_section",
)
_RECORD_FILES = (QUESTION_REQUIREMENTS_REVIEW_FILENAME, QUESTION_REQUIREMENTS_FILENAME)
REQUIREMENT_REVIEW_DECISION_CODES = frozenset({
    QUESTION_REQUIREMENT_CAPABILITY_GAP_DECISION,
    QUESTION_REQUIREMENT_NOT_COVERED_DECISION,
})


def _text(value: Any, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def _source(row: Mapping[str, Any]) -> str:
    """Who stands behind an item: the host's check, or the plan's own claim.

    The planning owner says which (``JudgedRequirement.verified_by_host``); a
    row that does not say so is the plan's claim.
    """

    return "host_verified" if row.get("verified_by_host") is True else "plan_declared"


def _item(row: Mapping[str, Any]) -> Dict[str, Any]:
    item: Dict[str, Any] = {
        "id": _text(row.get("id"), 8),
        "kind": _text(row.get("kind"), 40),
        "quote": _text(row.get("quote"), _QUOTE_LIMIT),
        "disposition": str(row.get("disposition")),
        "source": _source(row),
    }
    note = _text(row.get("note"), _NOTE_LIMIT)
    if note:
        item["note"] = note
    default_section = _text(row.get("default_section"), _NOTE_LIMIT)
    if default_section:
        item["default_section"] = default_section
    limitation = _text(row.get("limitation"), _NOTE_LIMIT)
    if limitation:
        item["limitation"] = limitation
    if row.get("omission_accepted") is True:
        item["omission_accepted"] = True
    if row.get("reason_code") == UNKNOWN_KIND_REASON:
        item["reason_code"] = UNKNOWN_KIND_REASON
    if isinstance(row.get("missing_exposure_owners"), list):
        item["missing_exposure_owners"] = [
            _text(value, 128) for value in row["missing_exposure_owners"][:MAX_REQUIREMENT_CONCEPTS]
        ]
    if isinstance(row.get("design_gap"), Mapping):
        item["reason_code"] = row["design_gap"].get("reason_code")
        item["design_gap"] = dict(row["design_gap"])
    if row.get("restored_by_host") is True:
        # The revised draft dropped it; the host put it back from the previous draft.
        item["restored_by_host"] = True
    plan_claim = row.get("plan_claim")
    if isinstance(plan_claim, Mapping):
        claim_disposition = _text(plan_claim.get("disposition"), 40)
        if claim_disposition:
            claim_view: Dict[str, Any] = {"disposition": claim_disposition}
            claim_note = _text(plan_claim.get("note"), _NOTE_LIMIT)
            if claim_note:
                claim_view["note"] = claim_note
            steps = [
                step for value in list(plan_claim.get("reading_step_ids") or ())[:8]
                if (step := _text(value, 80))
            ]
            if steps:
                claim_view["reading_step_ids"] = steps
            item["plan_claim"] = claim_view
    gap = row.get("gap")
    if isinstance(gap, Mapping):
        item["gap_requirement"] = _text(gap.get("requirement"), 80)
        item["gap_verification"] = _text(row.get("gap_verification"), 40)
    choice = row.get("exposure_choice")
    if isinstance(choice, Mapping):
        item["exposure_choice"] = {
            "primary_exposure": _text(choice.get("primary_exposure"), 128),
            "additional_exposures": [
                _text(value, 128)
                for value in list(choice.get("additional_exposures") or ())[:MAX_REQUIREMENT_CONCEPTS - 1]
            ],
        }
    return item


def _record_to_read(
    records: Mapping[str, Any],
) -> Tuple[Optional[str], Optional[Mapping[str, Any]], bool]:
    """The record the card reads, and whether it judged the plan under review."""

    def readable(name: str) -> Optional[Mapping[str, Any]]:
        record = records.get(name)
        return record if isinstance(record, Mapping) and record else None

    review = readable(QUESTION_REQUIREMENTS_REVIEW_FILENAME)
    planning = readable(QUESTION_REQUIREMENTS_FILENAME)
    if review is not None and review.get("judged_on_plan_under_review") is True:
        return QUESTION_REQUIREMENTS_REVIEW_FILENAME, review, True
    if planning is not None:
        return QUESTION_REQUIREMENTS_FILENAME, planning, False
    if review is not None:
        return QUESTION_REQUIREMENTS_REVIEW_FILENAME, review, False
    return None, None, False


def question_requirement_forward_decision(
    judged: Sequence[Mapping[str, Any]],
    *,
    judged_on_plan_under_review: bool,
    study: Mapping[str, Any] | None = None,
    analysis_type: str | None = None,
    question: str | None = None,
) -> Optional[Dict[str, Any]]:
    """Typed forward decision options for actionable uncovered or capability-gap rows.

    Open primary aims take priority and offer revision. Capability gaps come
    next with their own decision. Among the remaining uncovered rows, those
    requiring revision take priority over those eligible for default handling.
    """
    if not judged_on_plan_under_review:
        return None
    judged = [row for row in judged if row.get("omission_accepted") is not True]
    from .plan_decisions import decision_is_resolved, plan_decision_context

    primary = [
        row for row in judged if row.get("disposition") in {"not_covered", "capability_gap"}
        and question_requirement_is_primary(row.get("kind"), row.get("aim_role"), analysis_type)
    ]
    gaps = [row for row in judged if row.get("disposition") == "capability_gap"]
    uncovered = [row for row in judged if row.get("disposition") == "not_covered"]
    matcher = QuestionQuoteMatcher(question) if isinstance(question, str) and uncovered else None
    revision_required = [
        row for row in uncovered if not question_requirement_can_adopt_default(
            disposition=row.get("disposition"), kind=row.get("kind"), aim_role=row.get("aim_role"),
            analysis_type=analysis_type, reason_code=row.get("reason_code"),
            quote_span=row.get("quote_span") or row.get("parent_quote_span") or (
                matcher.find(str(row.get("parent_quote") or row.get("quote") or "")) if matcher else None
            ),
            exposure_choice=row.get("exposure_choice"), missing_exposure_owners=row.get("missing_exposure_owners"),
        )
    ]
    actionable = primary or gaps or revision_required or uncovered
    revision_only = bool(primary or (not gaps and revision_required))
    requirements = _card_requirements(actionable)
    if requirements:
        code = (
            QUESTION_REQUIREMENT_CAPABILITY_GAP_DECISION
            if gaps and not primary else QUESTION_REQUIREMENT_NOT_COVERED_DECISION
        )
        if not revision_only and study is not None and decision_is_resolved(study, code):
            return None
        context = plan_decision_context({}, code)
        alternatives = {
            alternative["design"]: alternative
            for item in requirements for gap in item.get("design_gaps", ())
            for alternative in gap.get("alternatives", ())
            if alternative.get("executable") is True
        }
        options = list(context.get("options", ()))
        if revision_only:
            options = [option for option in options if option.get("kind") == "prefill"]
        if alternatives or any(row.get("reason_code") == INVALID_REQUIREMENT_CLAUSES for row in actionable):
            options = [
                {**option,
                 "label_en": "Confirm as a partial answer",
                 "label_zh": "确认作为部分回答",
                 "display_label_en": "Confirm as a partial answer",
                 "display_label_zh": "确认作为部分回答",
                 "effect_en": "Keep the current design, record the unmet requirements and their limitations, and regenerate the plan for review.",
                 "effect_zh": "保留当前设计，记录未满足的要求及其局限，并重新生成计划供审阅。"}
                if option.get("kind") == "decision" else option for option in options
            ]
        for design, alternative in alternatives.items():
            label = alternative["label"]
            label_zh = {"time_varying_exposure": "时变暴露分析", "clone_censor_weight": "克隆-删失-加权目标试验模拟"}.get(design, label)
            options.append({
                "option_id": f"revise_to_{design}", "kind": "prefill", "design": design,
                "label_en": f"Revise the study design: {label}",
                "label_zh": f"修订研究设计：{label_zh}",
                "effect_en": alternative["qualification"],
                "effect_zh": "需要单独审阅并签署相应方案，且数据须满足其输入要求。",
                "requirement_en": "Review and edit the request before sending it.",
                "requirement_zh": "发送前请审阅并编辑请求。",
                "draft_en": f"Please revise the study design for review using {label}, addressing the requested exclusion of exposure before follow-up, if its required inputs and signed owner are available.",
                "draft_zh": f"如果所需输入和已签署的分析方案可用，请使用{label_zh}修订研究设计，处理题面要求的排除随访开始前暴露，并供审阅。",
            })
        return {
            "code": code,
            "item_ids": [item["id"] for item in requirements],
            "requirements": requirements,
            "decision_context": {**context, "options": options},
        }
    if any(row.get("disposition") in {"not_covered", "capability_gap"} for row in judged):
        context = plan_decision_context({}, QUESTION_REQUIREMENT_NOT_COVERED_DECISION)
        options = [option for option in context.get("options", ()) if option.get("kind") == "prefill"]
        if options:
            return {
                "code": QUESTION_REQUIREMENT_NOT_COVERED_DECISION,
                "item_ids": [],
                "decision_context": {**context, "options": options},
            }
    return None


def _card_requirements(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Keep each requirement's inline wording and its expandable question quote."""
    items = []
    for row in rows:
        item_id = _text(row.get("id"), 8)
        if not item_id:
            continue
        raw_quote = row.get("quote")
        quote, full_quote = (
            fit_explanatory_text(raw_quote, _INLINE_REQUIREMENT_LIMIT)
            if isinstance(raw_quote, str) else ("", None)
        )
        gaps = [dict(clause["design_gap"]) for clause in row.get("clauses", ())
                if isinstance(clause, Mapping) and clause.get("disposition") == "not_covered"
                and isinstance(clause.get("design_gap"), Mapping)]
        items.append({
            "id": item_id,
            "kind": _text(row.get("kind"), 40),
            "quote": quote,
            **({"full_quote": raw_quote} if full_quote else {}),
            **({"design_gap": gaps[0], "design_gaps": gaps} if gaps else {}),
        })
    return items[:MAX_QUESTION_REQUIREMENTS]


def _bound_review_rows(payloads: Mapping[str, Any]) -> list[Mapping[str, Any]] | None:
    manifest = payloads.get("source_run_manifest.json")
    if not isinstance(manifest, Mapping) or manifest.get("status") != "human_review_pending":
        return None
    plan = payloads.get("agent_plan.json")
    record = payloads.get(QUESTION_REQUIREMENTS_REVIEW_FILENAME)
    if not isinstance(plan, Mapping) or not plan or not isinstance(record, Mapping):
        return None
    rows = record.get("judged")
    if (
        record.get("schema_version") != QUESTION_REQUIREMENTS_REVIEW_SCHEMA_VERSION
        or not isinstance(rows, list)
        or not all(isinstance(row, Mapping) for row in rows)
    ):
        return None
    try:
        return rows if record.get("plan_sha256") == canonical_sha256(dict(plan)) else None
    except (TypeError, ValueError):
        return None


def reviewed_requirement_forward_decision(
    study: Mapping[str, Any], payloads: Mapping[str, Any]
) -> Optional[Dict[str, Any]]:
    """Read the typed offer from the requirement judgment bound to this plan."""
    rows = _bound_review_rows(payloads)
    if rows is None:
        return None
    plan = payloads["agent_plan.json"]
    record = payloads[QUESTION_REQUIREMENTS_REVIEW_FILENAME]
    return question_requirement_forward_decision(
        rows, judged_on_plan_under_review=True, study=study,
        analysis_type=plan.get("analysis_type") if isinstance(record.get("question"), str) and record["question"] else None,
        question=record.get("question"),
    )


PENDING_CHECK_PREFIX = "QUESTION_PLAN_CHECK_"


def _estimate_pair(row: Mapping[str, Any], plan: Mapping[str, Any]) -> bool:
    """Require a complete-case primary and a matching source-aware sensitivity."""
    concepts = set(row.get("concepts") or ())
    if not concepts:
        return False
    for step in plan.get("steps") or ():
        if not isinstance(step, Mapping):
            continue
        models = [
            model for model in step.get("model_requirements") or ()
            if isinstance(model, Mapping) and model.get("required_for_step_success") is True
            and isinstance(model.get("covariates"), list)
        ]
        for model in models:
            if (
                (model.get("analysis_role"), model.get("analysis_set")) != ("primary", "complete_case")
                or not all(model.get(field) for field in ("outcome", "exposure_source", "method_family"))
                or not concepts.intersection({model["outcome"], model["exposure_source"]})
                or not concepts <= {model["outcome"], model["exposure_source"], *model["covariates"]}
            ):
                continue
            required = {key: value for key, value in model.items()
                        if key not in {"analysis_role", "analysis_set", "requirement_id", "baseline_missing_handling"}}
            if any(
                (other.get("analysis_role"), other.get("analysis_set")) == ("sensitivity", "source_aware")
                and required == {key: value for key, value in other.items()
                                 if key not in {"analysis_role", "analysis_set", "requirement_id", "baseline_missing_handling"}}
                for other in models
            ):
                return True
    return False


def _pending_check_action(row: Mapping[str, Any], plan: Mapping[str, Any]) -> dict[str, Any]:
    kind = row.get("kind")
    if row.get("disposition") == "definition_only" and (
        kind == "definition" and row.get("claimed_coverage") == "definition_only"
        and _text(row.get("note"), _NOTE_LIMIT)
    ):
        option = "acknowledge_definition_only"
        label = ("Use the component only in the recorded definition", "按记录仅用该分项定义指标")
        reason = ("The plan assigns this component a definition-only role. This keeps that scope.",
                  "方案记录了该分项仅用于定义。确认后保留这一用途。")
    elif kind == "estimand" and row.get("disposition") == "attested" and _estimate_pair(row, plan):
        option = "acknowledge_estimate_roles"
        label = ("Report the complete-case primary and source-aware sensitivity estimates separately in Methods",
                 "在方法中分别说明完整病例主估计与按数据来源处理缺失的敏感性估计")
        reason = ("The plan registers the same model with distinct primary and sensitivity analysis sets.",
                  "计划已为同一模型登记了不同的主分析与敏感性分析样本。")
    else:
        field, values = {
            "definition": ("component_role", ["definition_only", "separate_analysis"]),
            "estimand": ("estimate_roles", ["complete_case_primary", "full_cohort_primary"]),
        }.get(kind, ("analysis_scope", ["bind_executable_analysis", "revise_study_question"]))
        return {"advisory": {
            "field": field, "allowed_values": values, "location": "plan_revision_conversation",
        }}
    return {"decision_context": {
        "options": [{"kind": "decision", "option_id": option, "recommended": True,
                     "label_en": label[0], "label_zh": label[1]}],
        "confirmation_source": "system",
        **confirm_choice(option, *reason),
    }}


def pending_plan_checks(
    study: Mapping[str, Any], run: Mapping[str, Any], payloads: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Project checks from the current typed record without changing its scientific judgment."""
    from .plan_review_progress import matching_progress

    revision = study.get("revision")
    run_id = run.get("run_id")
    rows = _bound_review_rows(payloads)
    if not rows or type(revision) is not int or revision < 1 or not run_id:
        return []
    progress = matching_progress(study, run)
    plan = payloads["agent_plan.json"]
    review_sha = canonical_sha256(payloads[QUESTION_REQUIREMENTS_REVIEW_FILENAME])
    checks = []
    for row in rows:
        item_id = str(row.get("id") or "")
        if row.get("disposition") not in {"definition_only", "attested"} or not re.fullmatch(r"r[1-9][0-9]*", item_id):
            continue
        code = f"{PENDING_CHECK_PREFIX}{item_id.upper()}_{review_sha}"
        action = _pending_check_action(row, plan)
        card = action.get("decision_context")
        if card is not None:
            if progress and progress.choices.get(code) == card["confirm_action"]:
                continue
            card.update(study_revision=revision, run_id=run_id, review_sha256=review_sha, check_code=code)
            card["card_sha256"] = canonical_sha256(card)
        quote = _text(row.get("quote"), _QUOTE_LIMIT)
        checks.append({"code": code, "item_id": item_id, "question": quote, **action})
    return checks


def confirm_pending_plan_check(
    study: Mapping[str, Any], run: Mapping[str, Any], payloads: Mapping[str, Any],
    code: str, option: str, digest: str | None, *, system: bool,
) -> dict[str, Any]:
    """Record acknowledgment of this plan's existing policy with review-choice provenance."""
    from .plan_decisions import PlanDecisionError
    from .plan_review_progress import record_choice

    card = next(
        (item.get("decision_context") for item in pending_plan_checks(study, run, payloads) if item["code"] == code),
        None,
    )
    if not card or option != card["confirm_action"] or not digest or not hmac.compare_digest(digest, card["card_sha256"]):
        raise PlanDecisionError("plan_decision_system_default_invalid", "Select the current recommended plan check.")
    source = "system" if system else "user"
    record_choice(before=study, after=study, run=run, decision_code=code, option_id=option,
                  confirmation_source=source)
    return {"ok": True, "code": "plan_decision_confirmed", "status": "confirmed",
            "confirmation_source": source, "next_action": "continue_review",
            "study_context_revision": study["revision"]}


def phenotyping_open_scope(payloads: Mapping[str, Any]) -> dict[str, Any] | None:
    """Describe partial phenotyping coverage without changing the approval judgment."""
    from easyicu.research_agent.planning.requirement_coverage import phenotyping_owner_steps
    from easyicu.research_agent.schema import AnalysisPlan

    rows = _bound_review_rows(payloads)
    if not rows or not any(
        row.get("kind") == "phenotyping" and row.get("disposition") == "not_covered" for row in rows
    ):
        return None
    try:
        has_subtypes = bool(phenotyping_owner_steps(AnalysisPlan.model_validate(payloads["agent_plan.json"])))
    except ValueError:
        return None
    return {
        "reason": {
            "en": "The review found no typed analysis covering the full scope of this requirement. Keep it open for plan revision.",
            "zh": "审阅未找到覆盖此要求完整范围的结构化分析。此项保留为待解决事项，留待修订方案。",
        },
        **({"covered_part": {
            "en": "The plan includes a typed subtype-identification step.",
            "zh": "计划包含结构化的亚型识别步骤。",
        }} if has_subtypes else {}),
    }


def has_requirement_records(payloads: Mapping[str, Any]) -> bool:
    """Tell modern requirement judgments apart from finding-only legacy reviews."""
    return any(name in payloads for name in _RECORD_FILES)


def project_question_requirement_notes(
    records: Optional[Mapping[str, Any]], *, recorded: Iterable[str] = ()
) -> Optional[Dict[str, Any]]:
    """The card's view of one plan's question-requirement records.

    ``records`` maps each record file to its content, as the run projects them
    (``agent_pipeline_runs._load_question_requirements``); ``recorded`` names
    the record files the run wrote, so a record that cannot be read is
    reported, not hidden.  ``None`` when the run wrote neither.
    """

    name, record, judged_on_plan_under_review = _record_to_read(
        records if isinstance(records, Mapping) else {}
    )
    if record is None:
        written = recorded if isinstance(recorded, (list, tuple, set, frozenset)) else ()
        if not {str(value) for value in written} & set(_RECORD_FILES):
            return None
        return {
            "status": "unavailable",
            "reason_code": UNREADABLE_REASON,
            "items": [],
            "covered_count": 0,
            "unstated": [],
        }
    judged = [row for row in record.get("judged") or () if isinstance(row, Mapping)]
    items: List[Dict[str, Any]] = []
    for row in judged:
        if row.get("disposition") not in _SHOWN_DISPOSITIONS:
            continue
        clauses = row.get("clauses")
        if row.get("disposition") == "not_covered" and isinstance(clauses, list) and clauses:
            items.extend(
                _item({**row, "quote": clause.get("quote"),
                       "design_gap": clause.get("design_gap")}) for clause in clauses
                if isinstance(clause, Mapping) and clause.get("disposition") == "not_covered"
            )
        else:
            items.append(_item(row))
    # The approval stops first, in the record's order, then the plan's claims.
    items.sort(key=lambda item: _SHOWN_DISPOSITIONS.index(item["disposition"]))
    unstated = [
        {
            "concepts": [
                _text(value, 128) for value in list(row.get("concepts") or ())[:4]
            ],
            "evidence": _text(row.get("evidence"), _QUOTE_LIMIT),
            "read": bool(row.get("reading_step_ids"))
            or bool(row.get("cohort_criterion")),
        }
        for row in record.get("unstated") or ()
        if isinstance(row, Mapping)
    ]
    forward = question_requirement_forward_decision(
        judged, judged_on_plan_under_review=judged_on_plan_under_review, question=record.get("question"),
    )
    projected: Dict[str, Any] = {
        "status": "shown",
        "reason_code": None,
        "record": name,
        "judged_on_plan_under_review": judged_on_plan_under_review,
        "route": _text(record.get("route"), 40),
        "items": items[:6],
        "covered_count": sum(
            1 for row in judged if row.get("disposition") == "covered"
        ),
        "unstated": unstated[:8],
    }
    if judged_on_plan_under_review and any(row.get("disposition") == "adopted_default_with_limitation" for row in judged):
        projected["partial_answer"] = True
    if forward is not None:
        projected["forward_decision"] = forward
    return projected


def exposure_arrangement_offer(workflow_code: str, review: Mapping[str, Any]) -> dict[str, Any] | None:
    """The current plan's unfulfilled exposure decision, with an explicit default."""
    if workflow_code != "question_requirement_not_covered":
        return None
    notes = review.get("question_requirements") or {}
    if (
        not review.get("run_id")
        or notes.get("judged_on_plan_under_review") is not True
        or notes.get("unstated")
    ):
        return None
    uncovered = [item for item in notes.get("items") or () if item.get("disposition") == "not_covered"]
    if len(uncovered) != 1:
        return None
    (item,) = uncovered
    choice = item.get("exposure_choice")
    if item.get("source") != "host_verified" or not isinstance(choice, Mapping):
        return None
    primary = choice.get("primary_exposure")
    others = choice.get("additional_exposures")
    if not isinstance(primary, str) or not isinstance(others, list) or not all(
        isinstance(concept, str) for concept in others
    ):
        return None
    if not others or len(set([primary, *others])) != len(others) + 1 or any(
        not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,127}", concept) for concept in [primary, *others]
    ):
        return None
    additional = ", ".join(others)
    arrangements = {
        "primary_and_secondary": (
            f"Keep {primary} as the primary exposure and analyse {additional} separately as secondary exposures.",
            f"保留 {primary} 为主要暴露，分别对 {additional} 进行次要暴露分析。",
        ),
        "analyse_both": (
            f"Analyse {primary} and {additional} as parallel exposure analyses and report separate results.",
            f"对 {primary} 和 {additional} 分别进行平行的暴露分析并报告各自结果。",
        ),
        "only_primary": (
            f"Change my exposure scope to analyse {primary} only. Drop the exposure analyses of {additional}.",
            f"将我的暴露分析范围缩小到 {primary}，将 {additional} 移出本研究的暴露范围。",
        ),
    }
    return {
        "primary": primary,
        "additional": others,
        "default_option": "analyse_both" if re.search(
            r"co[- ]?primary|equally primary|\b(?:assess|evaluate|analy[sz]e|study|examine)\s+both\b|共同主要|同等主要|同时评估|共同评估|两者都|同时分析",
            str(item.get("quote") or ""),
            re.I,
        ) else "primary_and_secondary",
        "options": {
            key: {
                "en": f"I approve this exposure arrangement. Please revise the research plan for review. {en}",
                "zh": f"我确认这项暴露安排。{zh} 请修订研究计划供我审阅。",
            }
            for key, (en, zh) in arrangements.items()
        },
    }


__all__ = [
    "UNREADABLE_REASON",
    "exposure_arrangement_offer",
    "project_question_requirement_notes",
    "question_requirement_forward_decision",
]
