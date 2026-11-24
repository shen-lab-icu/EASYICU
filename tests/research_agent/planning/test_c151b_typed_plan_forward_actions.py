"""Synthetic regressions for driver confirmation and unavailable primary methods."""

from types import SimpleNamespace

import pytest

from easyicu.webserver.pi_copilot.plan_decisions import (
    ROSTER_ARRANGEMENT_DECISION,
    PlanDecisionError,
    blocker_forward_action_item,
)
from tools.walk.conversations import ConversationWalk


@pytest.mark.parametrize("auto_confirm", [False, True])
def test_driver_confirms_only_the_bound_recommended_arrangement(auto_confirm):
    from easyicu.webserver.pi_copilot import plan_decisions

    decision = {
        "recommended_option_id": "primary_and_secondary",
        "confirm_action": "primary_and_secondary",
        "card_sha256": "a" * 64,
        "role": "exposure",
        "options": [{"option_id": "primary_and_secondary", "kind": "apply"}],
    }
    snapshot = {"workflow": {
        "next_action_code": "question_requirement_not_covered",
        "plan_review_summary": {"run_id": "run_synthetic", "authorization_questions": [
            {"code": ROSTER_ARRANGEMENT_DECISION, "decision_context": decision},
        ]},
    }}
    submitted = []

    class Driver(ConversationWalk):
        options = SimpleNamespace(approve_test_runs=auto_confirm)

        def _session(self, key):
            return {"binding": {"run_id": "run_synthetic", "study_revision": 1}}

        def _session_request(self, key, method, suffix, body):
            assert method == "POST" and suffix == "plan-decision-selection"
            assert body["confirm_recommended_default"] is True
            plan_decisions.system_roster_confirmation(
                body["decision_code"], body["option_id"], decision, body["card_sha256"],
            )
            submitted.append(body["option_id"])
            return {"status": "confirmed", "next_action": "replan"}

    if auto_confirm:
        assert Driver()._confirm_plan_forward_default("synthetic", snapshot)
        assert submitted == ["primary_and_secondary"]
    else:
        assert Driver()._confirm_plan_forward_default("synthetic", snapshot) is False
        assert submitted == []


def test_system_confirmation_rejects_a_nonrecommended_arrangement():
    from easyicu.webserver.pi_copilot.plan_decisions import system_roster_confirmation

    decision = {
        "role": "exposure", "card_sha256": "a" * 64,
        "recommended_option_id": "primary_and_secondary", "confirm_action": "primary_and_secondary",
        "options": [{"option_id": "analyse_both", "kind": "apply"}],
    }
    with pytest.raises(PlanDecisionError, match="current recommended"):
        system_roster_confirmation(ROSTER_ARRANGEMENT_DECISION, "analyse_both", decision, "a" * 64)


def test_unexecutable_primary_method_has_a_narrowing_default():
    finding = {
        "code": "TRAJECTORY_LONGITUDINAL_OWNER_NOT_SEALED",
        "severity": "blocker",
        "remediation": "A signed longitudinal owner is required.",
    }
    card = blocker_forward_action_item(finding, plan={"research_question": "Cluster specimen profiles over time."})
    decision = card["decision_context"]
    assert decision.get("recommended_option_id") == "narrow_research_question"
    [option] = [item for item in decision["options"] if item["option_id"] == decision["recommended_option_id"]]
    assert option["kind"] == "prefill"
    assert "executable" in option["draft_en"]


def test_verified_secondary_method_gap_needs_owned_primary(tmp_path):
    import json

    from easyicu.research_agent.orchestration.workflow import _exhausted_plan_items
    from easyicu.research_agent.schema import ValidationFinding

    plan_sha256 = "a" * 64
    reason = "question_requirement_capability_gap"
    row = {
        "aim_role": "secondary", "quote": "Also compare specimen batches with the reference method.",
        "gap": {"requirement": "design_element_unsupported", "element": "comparison"},
        "gap_verification": "verified", "gap_fact": "No registered comparison owner.",
        "reason_code": "question_comparison_step_unavailable",
    }
    finding = ValidationFinding(validator="question_requirements", severity="error", message=reason)
    reviewable = ((finding, reason, "scientific_stop", {"requirements": [row]}),)
    evidence = SimpleNamespace(root=tmp_path)
    primary = {
        "aim_role": "primary", "disposition": "covered", "verified_by_host": True,
        "owner_step_ids": ["synthetic_primary"],
    }
    review = tmp_path / "question_requirements_review.json"
    review.write_text(json.dumps({"plan_sha256": plan_sha256, "judged": [primary]}))
    kwargs = {"reviewable": reviewable, "restored": (), "evidence": evidence, "plan_sha256": plan_sha256}
    card = _exhausted_plan_items(**kwargs)
    assert card is not None and card.open_items[0].clause == row["quote"]
    review.write_text(json.dumps({"plan_sha256": plan_sha256, "judged": []}))
    assert _exhausted_plan_items(**kwargs) is None


def test_replanned_exposure_arrangement_keeps_system_provenance(monkeypatch):
    from easyicu.webserver import agent_pipeline_runs
    from easyicu.webserver.pi_copilot import plan_decisions, plan_review_progress

    option = "primary_and_secondary"
    run_id = "run_synthetic"
    run = {"run_id": run_id, "project_dir": "synthetic"}
    receipt = SimpleNamespace(
        run_id=run_id, study_id="study_synthetic",
        system_choices={ROSTER_ARRANGEMENT_DECISION: option},
    )
    monkeypatch.setattr(plan_review_progress, "_receipt", lambda study: receipt)
    monkeypatch.setattr(agent_pipeline_runs.agent_runs, "list_run_history", lambda **kwargs: {"runs": [run]})
    monkeypatch.setattr(agent_pipeline_runs.agent_runs, "read_run_record",
                        lambda path: SimpleNamespace(artifact_payloads={"bound": True}))
    monkeypatch.setattr(plan_decisions, "extract_roster_arrangement_pair",
                        lambda payloads: ("marker_alpha", ["marker_beta"]) if payloads else None)
    study = {"id": receipt.study_id}
    compiled = plan_decisions.compile_plan_decision(
        decision_code=ROSTER_ARRANGEMENT_DECISION, option_id=option, study=study, agent_plan={},
    )
    [decision] = agent_pipeline_runs._carried_exposure_decisions(
        study={**study, **compiled.patch}, project_root=None, change_request=None, source_run_id=run_id,
    )
    assert decision["source"] == "system"
    assert decision["option"] == option
