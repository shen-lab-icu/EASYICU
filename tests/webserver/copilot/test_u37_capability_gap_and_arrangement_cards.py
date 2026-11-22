"""Synthetic regression tests for U37: typed forward action cards for unsealed
survival/trajectory blockers, verified question-requirement capability gaps,
and exposure-arrangement defaults.

All fixtures use synthetic variable names and study structures.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from easyicu.research_agent.planning.question_requirements import (
    DEFAULT_HANDLING_OPTION_ID,
    QUESTION_REQUIREMENTS_REVIEW_FILENAME,
    QUESTION_REQUIREMENT_APPROVAL_STOPS,
)
from easyicu.webserver.pi_copilot import plan_decisions
from easyicu.webserver.pi_copilot.question_requirement_notes import (
    exposure_arrangement_offer,
    project_question_requirement_notes,
)
from easyicu.webserver.routes import agent as agent_routes
from tests.support.node import run_node

STATIC = Path(agent_routes.__file__).resolve().parents[1] / "static"


def _review_payload(judged: list[dict]) -> dict:
    return {
        QUESTION_REQUIREMENTS_REVIEW_FILENAME: {
            "judged_on_plan_under_review": True,
            "route": "family_template",
            "judged": judged,
            "unstated": [],
        }
    }


def _render_question_requirements_html(notes: dict, *, lang: str = "en") -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable")
    summary = {"question_requirements": notes}
    script = f"""
      const path = require('node:path');
      const jsDir = {json.dumps(str(STATIC / "js"))};
      global.window = {{ EU_LANG: {json.dumps(lang)} }};
      require(path.join(jsDir, 'screens-guided-pi-modules.js'));
      require(path.join(jsDir, 'screens-guided-pi-plan-decisions.js'));
      require(path.join(jsDir, 'screens-guided-pi-question-requirements.js'));
      const qr = window.EasyICU.guidedPi.require('questionRequirements');
      const helpers = {{
        tr: (en, zh) => {json.dumps(lang)} === 'zh' ? zh : en,
        esc: v => String(v ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;'),
      }};
      process.stdout.write(qr.notesHtml({json.dumps(summary)}, helpers));
    """
    return run_node(node, script, check=True).stdout


@pytest.mark.parametrize(
    "blocker_code",
    [
        "SURVIVAL_LANDMARK_OWNER_NOT_SEALED",
        "TRAJECTORY_LONGITUDINAL_OWNER_NOT_SEALED",
    ],
)
def test_unsealed_survival_and_trajectory_blockers_emit_typed_non_waivable_forward_cards(
    blocker_code: str,
) -> None:
    """Unsealed survival/trajectory owners never dead-end and never allow waiving scientific gates."""
    plan = {"steps": [{"step_id": "primary", "method": "unsealed_draft"}]}
    study = {
        "id": "synth-study-u37",
        "revision": 1,
        "question": "Synthetic longitudinal or survival question.",
        "confirmations": {},
    }

    ctx = plan_decisions.plan_decision_context(plan, blocker_code, study)
    options = ctx.get("options") or []
    assert len(options) >= 2, f"{blocker_code} must expose at least two typed forward options"
    assert ctx.get("action_pattern"), f"{blocker_code} must expose a typed action_pattern"
    assert all(opt.get("kind") == "prefill" for opt in options)
    assert all(
        opt.get("label_en")
        and opt.get("label_zh")
        and opt.get("draft_en")
        and opt.get("draft_zh")
        for opt in options
    )

    item = plan_decisions.blocker_forward_action_item(
        {
            "code": blocker_code,
            "severity": "blocker",
            "remediation_route": "runtime_capability",
            "requires_user_authorization": False,
            "message": f"Synthetic unsealed runtime blocker for {blocker_code}.",
            "remediation": f"Seal coordinates or revise design for {blocker_code}.",
        },
        plan=plan,
        study=study,
    )
    assert item is not None, f"{blocker_code} must build a typed forward-action item"
    assert item["code"] == blocker_code
    assert item["decision_context"]["options"] == options
    assert item["forward_action_pattern"] == ctx["action_pattern"]

    if blocker_code == "TRAJECTORY_LONGITUDINAL_OWNER_NOT_SEALED":
        with pytest.raises(plan_decisions.PlanDecisionError) as exc_info:
            plan_decisions.compile_plan_decision(
                decision_code=blocker_code,
                option_id=options[0]["option_id"],
                study=study,
                agent_plan=plan,
            )
        assert exc_info.value.code == "plan_decision_requires_study_revision"


def test_capability_gap_requirement_projects_typed_forward_card_without_adopt_default() -> None:
    """A verified capability_gap row gets a typed capability confirmation / downgrade card, never adopt_default."""
    notes = project_question_requirement_notes(
        _review_payload(
            [
                {
                    "id": "r2",
                    "kind": "analysis",
                    "quote": "describe the association between trajectory classes and outcomes",
                    "concepts": ["sig_alpha"],
                    "disposition": "capability_gap",
                    "reason_code": QUESTION_REQUIREMENT_APPROVAL_STOPS["capability_gap"],
                    "verified_by_host": True,
                    "gap": {
                        "requirement": "estimand_unsupported",
                        "element": "outcome",
                        "detail": "No outcome-association step exists on this trajectory plan.",
                    },
                    "gap_verification": "verified",
                    "note": None,
                }
            ]
        ),
        recorded=[QUESTION_REQUIREMENTS_REVIEW_FILENAME],
    )
    assert notes is not None
    forward = notes.get("forward_decision")
    assert isinstance(forward, dict), "capability_gap must expose a typed forward_decision"
    assert forward["code"] == "QUESTION_REQUIREMENT_CAPABILITY_GAP"
    assert forward["item_ids"] == ["r2"]

    options = forward["decision_context"]["options"]
    option_ids = [opt["option_id"] for opt in options]
    assert DEFAULT_HANDLING_OPTION_ID not in option_ids
    assert "confirm_capability_gap_continue" in option_ids
    assert "downgrade_to_analysis_results_only" in option_ids
    assert "change_research_question" in option_ids

    # Confirming capability gap compiles a typed confirmation patch and resolves the decision.
    study = {"id": "synth-gap-study", "revision": 1, "confirmations": {}}
    assert not plan_decisions.decision_is_resolved(study, "QUESTION_REQUIREMENT_CAPABILITY_GAP")
    compiled_confirm = plan_decisions.compile_plan_decision(
        decision_code="QUESTION_REQUIREMENT_CAPABILITY_GAP",
        option_id="confirm_capability_gap_continue",
        study=study,
        agent_plan={"steps": []},
    )
    assert compiled_confirm.patch["confirmations"][plan_decisions.CAPABILITY_GAP_CONFIRMATION_KEY] is True
    assert compiled_confirm.next_action == "replan"
    assert plan_decisions.decision_is_resolved(
        {**study, **compiled_confirm.patch}, "QUESTION_REQUIREMENT_CAPABILITY_GAP"
    )

    # Downgrading to analysis-only compiles a typed downgrade patch and resolves the decision.
    compiled_downgrade = plan_decisions.compile_plan_decision(
        decision_code="QUESTION_REQUIREMENT_CAPABILITY_GAP",
        option_id="downgrade_to_analysis_results_only",
        study=study,
        agent_plan={"steps": []},
    )
    assert compiled_downgrade.patch["confirmations"]["plan_capability_analysis_only"] is True
    assert compiled_downgrade.next_action == "replan"
    assert plan_decisions.decision_is_resolved(
        {**study, **compiled_downgrade.patch}, "QUESTION_REQUIREMENT_CAPABILITY_GAP"
    )

    # Existing JS renders the typed capability-gap buttons with no JS edits.
    html = _render_question_requirements_html(notes, lang="en")
    assert 'data-gpi-plan-decision-code="QUESTION_REQUIREMENT_CAPABILITY_GAP"' in html
    assert 'data-gpi-plan-decision-option="confirm_capability_gap_continue"' in html
    assert 'data-gpi-plan-decision-option="downgrade_to_analysis_results_only"' in html
    assert f'data-gpi-plan-decision-option="{DEFAULT_HANDLING_OPTION_ID}"' not in html


@pytest.mark.parametrize(
    ("quote", "expected_default"),
    [
        ("Assess both sig_alpha and sig_beta with outcome_y.", "analyse_both"),
        ("同时评估 sig_alpha 与 sig_beta 与结局的关联", "analyse_both"),
        ("Study sig_alpha and sig_beta with the first as primary.", "primary_and_secondary"),
    ],
)
def test_exposure_arrangement_offer_honors_explicit_assess_both_default(
    quote: str, expected_default: str
) -> None:
    review = {
        "run_id": "synth-run-1",
        "question_requirements": {
            "judged_on_plan_under_review": True,
            "unstated": [],
            "items": [
                {
                    "id": "r1",
                    "kind": "analysis",
                    "quote": quote,
                    "disposition": "not_covered",
                    "source": "host_verified",
                    "exposure_choice": {
                        "primary_exposure": "sig_alpha",
                        "additional_exposures": ["sig_beta"],
                    },
                }
            ],
        },
    }
    offer = exposure_arrangement_offer("question_requirement_not_covered", review)
    assert offer is not None
    assert offer["default_option"] == expected_default
