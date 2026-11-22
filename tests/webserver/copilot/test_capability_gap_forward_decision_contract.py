"""Exercise the same synthetic review through the workflow and HTTP decision route."""

from __future__ import annotations

from collections import Counter

import pytest
from fastapi.testclient import TestClient

from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.planning.question_requirements import (
    DEFAULT_HANDLING_OPTION_ID,
    QUESTION_REQUIREMENTS_REVIEW_FILENAME,
    QUESTION_REQUIREMENTS_REVIEW_SCHEMA_VERSION,
    QUESTION_REQUIREMENT_CAPABILITY_GAP_DECISION,
    QUESTION_REQUIREMENT_NOT_COVERED_DECISION,
)
from easyicu.webserver import study_contexts
from easyicu.webserver.app import app
from easyicu.webserver.pi_copilot import plan_decisions, service, workflow
from easyicu.webserver.pi_copilot.contracts import AuthorityBinding, PiSessionRecord
from easyicu.webserver.routes import pi_copilot

_LONG_QUOTE = (
    "Compare the marker across each prespecified observation window "
    "before and after intake while distinguishing planned measurements from measurements "
    "collected during unscheduled follow-up."
)


def _requirement(item_id, disposition, **overrides):
    return {
        "id": item_id,
        "kind": "analysis",
        "quote": _LONG_QUOTE.strip(),
        "disposition": disposition,
        "verified_by_host": True,
        **overrides,
    }


@pytest.fixture
def bound_review(tmp_path, monkeypatch):
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path))
    monkeypatch.setattr(study_contexts, "_CONFIG_PATH", tmp_path / "study_contexts.json")
    study = study_contexts.upsert_context(
        {"id": "study-synthetic", "question": "Compare a synthetic marker across settings."},
        lifecycle_write=False,
    )
    run = {
        "run_id": "run_synthetic",
        "project_dir": str(tmp_path),
        "scientific_configuration_sha256": study_contexts.scientific_configuration_sha256(study),
    }
    payloads = {"source_run_manifest.json": {"status": "human_review_pending"}}
    review = {"project_dir": str(tmp_path), "artifact_payloads": payloads}
    record = PiSessionRecord(
        session_id="synthetic-session",
        project_id=study["id"],
        binding=AuthorityBinding(
            study_context_id=study["id"], study_revision=study["revision"], run_id=run["run_id"],
        ),
    )
    owner = service.PiCopilotService.__new__(service.PiCopilotService)
    monkeypatch.setattr(owner, "_scoped_record", lambda *args, **kwargs: record)
    monkeypatch.setattr(owner, "_stale_details", lambda record: {})
    monkeypatch.setattr(owner, "_save_record", lambda record: None)
    monkeypatch.setattr(
        owner, "_binding_for_context",
        lambda updated, run_id: record.binding.model_copy(update={"study_revision": updated["revision"]}),
    )
    monkeypatch.setattr(service, "list_bound_run_history", lambda **kwargs: [run])
    monkeypatch.setattr(service.agent_runs, "read_run_review", lambda path: review)
    monkeypatch.setattr(pi_copilot, "get_pi_copilot_service", lambda: owner)
    client = TestClient(app)

    def post(code=None, option=None, card_sha256=None):
        binding = {
            "project_id": study["id"], "run_id": run["run_id"],
            "expected_revision": study_contexts.get_context(study["id"])["revision"],
        }
        if code is None:
            return client.post(
                f"/api/copilot/pi/sessions/{record.session_id}/agent-plan-configuration",
                json=binding,
            )
        return client.post(
            f"/api/copilot/pi/sessions/{record.session_id}/plan-decision-selection",
            json={
                **binding,
                "decision_code": code, "option_id": option, "card_sha256": card_sha256,
            },
        )

    def project(next_code, summary=None):
        snapshot = workflow.build_research_workflow_snapshot(
            study=study, active_export_present=False, active_job=None, latest_run=run,
        ).model_copy(update={"next_action_code": next_code, "plan_review_summary": summary})
        return workflow._enrich_plan_review(snapshot, study=study, review=review, run=run)

    return study, payloads, project, post


@pytest.mark.parametrize(
    "decision, expected",
    [
        (QUESTION_REQUIREMENT_NOT_COVERED_DECISION, DEFAULT_HANDLING_OPTION_ID),
        (QUESTION_REQUIREMENT_CAPABILITY_GAP_DECISION, "confirm_capability_gap_continue"),
        (QUESTION_REQUIREMENT_CAPABILITY_GAP_DECISION, "downgrade_to_analysis_results_only"),
    ],
)
def test_bound_requirement_offers_are_accepted_by_the_endpoint(bound_review, decision, expected):
    study, payloads, project, post = bound_review
    is_gap = decision == QUESTION_REQUIREMENT_CAPABILITY_GAP_DECISION
    disposition = "capability_gap" if is_gap else "not_covered"
    rows = [_requirement("r1", disposition)]
    if is_gap:
        rows += [_requirement("r2", "capability_gap", quote="Check the second synthetic requirement."),
                 _requirement("r3", "not_covered", quote="Explain the synthetic eligibility rule.")]
    plan = {"steps": []}
    record = {
        "schema_version": QUESTION_REQUIREMENTS_REVIEW_SCHEMA_VERSION,
        "plan_sha256": canonical_sha256(plan),
        "judged_on_plan_under_review": True,
        "judged": rows,
    }
    payloads.update({
        "agent_plan.json": plan,
        "scientific_plan_review.json": {
            "findings": [],
            "facts": {"unanswered_question_requirements": [
                {key: row[key] for key in ("id", "quote", "disposition")} for row in rows
            ]},
        },
        QUESTION_REQUIREMENTS_REVIEW_FILENAME: record,
    })
    notes = workflow.project_question_requirement_notes({QUESTION_REQUIREMENTS_REVIEW_FILENAME: record})
    snapshot = project(f"question_requirement_{disposition}", {"question_requirements": notes})
    forward = snapshot.plan_review_summary["question_requirements"]["forward_decision"]
    typed = {
        option["option_id"]: option
        for option in forward["decision_context"]["options"]
        if option["kind"] == "decision"
    }
    if is_gap:
        assert set(typed) == {"confirm_capability_gap_continue", "downgrade_to_analysis_results_only"}
        assert post(QUESTION_REQUIREMENT_NOT_COVERED_DECISION, DEFAULT_HANDLING_OPTION_ID).status_code == 409
    else:
        assert set(typed) == {DEFAULT_HANDLING_OPTION_ID}
    assert forward["code"] == decision
    response = post(forward["code"], typed[expected]["option_id"])
    assert response.status_code == 200, response.json().get("detail", {}).get("error")
    assert response.json()["code"] == "plan_decision_confirmed"
    assert response.json()["next_action"] == "replan"
    assert plan_decisions.decision_is_resolved(study_contexts.get_context(study["id"]), decision)
    requirements = forward["requirements"]
    assert Counter(row["id"] for row in requirements) == Counter(forward["item_ids"])
    assert requirements[0]["kind"] == "analysis"
    assert requirements[0]["quote"].endswith("…")
    assert requirements[0]["full_quote"] == _LONG_QUOTE.strip()


@pytest.mark.parametrize("state", ["covered", "stale", "unknown_kind", "resolved"])
def test_no_mutating_requirement_offer_when_nothing_is_pending(bound_review, state):
    study, payloads, project, post = bound_review
    plan = {"steps": []}
    row = _requirement("r1", "covered" if state == "covered" else "not_covered")
    if state == "unknown_kind":
        row["reason_code"] = "question_requirement_kind_unknown"
    if state == "resolved":
        updated = study_contexts.upsert_context(
            {"id": study["id"], "confirmations": {"plan_question_requirement_default_adopted": True}},
            lifecycle_write=False,
        )
        study.update(updated)
    record = {
        "schema_version": QUESTION_REQUIREMENTS_REVIEW_SCHEMA_VERSION,
        "plan_sha256": canonical_sha256({"steps": ["another plan"]} if state == "stale" else plan),
        "judged_on_plan_under_review": True,
        "judged": [row],
    }
    payloads.update({
        "agent_plan.json": plan,
        "scientific_plan_review.json": {
            "findings": [{
                "code": QUESTION_REQUIREMENT_NOT_COVERED_DECISION,
                "requires_user_authorization": True,
            }],
        },
        QUESTION_REQUIREMENTS_REVIEW_FILENAME: record,
    })
    notes = workflow.project_question_requirement_notes({QUESTION_REQUIREMENTS_REVIEW_FILENAME: record})
    snapshot = project(
        "plan_scientific_changes_required",
        {"question_requirements": notes, "authorization_questions": [
            {"code": QUESTION_REQUIREMENT_NOT_COVERED_DECISION},
        ]},
    )
    summary = snapshot.plan_review_summary
    forward = summary["question_requirements"].get("forward_decision") or {}
    items = [forward, *summary.get("authorization_questions", []), *summary.get("forward_actions", [])]
    assert not any(
        option["kind"] == "decision"
        for item in items
        for option in item.get("decision_context", {}).get("options", [])
    )
    response = post(QUESTION_REQUIREMENT_NOT_COVERED_DECISION, DEFAULT_HANDLING_OPTION_ID)
    assert response.status_code == 409
    assert response.json()["detail"]["error"] == "plan_decision_not_required_by_review"


def test_preplan_gap_names_the_typed_requirement_and_keeps_the_signed_choice(bound_review):
    study, payloads, project, post = bound_review
    failure = {
        "reason_code": "progressive_capability_gap_confirmation_required",
        "cause_code": "estimand_unsupported",
        "element": "comparison",
    }
    compile_failure = "research_pipeline_progressive_compile_failed"
    assert plan_decisions.capability_gap_stop_decision(
        study, code=compile_failure, typed_failure=failure,
    ) is None
    card = plan_decisions.capability_gap_stop_decision(
        study,
        code=compile_failure,
        typed_failure={**failure, "question_required": True},
    )
    assert card is not None
    payloads["source_run_manifest.json"] = {"status": "plan_decision_pending", "plan_decision": card}
    snapshot = project("failed_pipeline_requires_fresh_plan")
    summary = snapshot.plan_review_summary
    (question,) = summary["authorization_questions"]
    (requirement,) = question["requirements"]
    assert summary["requirements"] == [requirement]
    assert requirement["kind"] == "estimand_unsupported"
    assert "estimand" in requirement["label_en"].lower()
    assert requirement["label_zh"]
    assert requirement["element"] == "comparison"
    context = question["decision_context"]
    (option,) = [item for item in context["options"] if item["kind"] == "decision"]
    response = post(question["code"], option["option_id"], context["card_sha256"])
    assert response.status_code == 200, response.json().get("detail", {}).get("error")
    assert response.json()["code"] == "plan_decision_confirmed"


@pytest.mark.parametrize("published", [True, False])
def test_execution_settings_offer_uses_the_same_review_facts_as_the_endpoint(bound_review, monkeypatch, published):
    _study, payloads, project, post = bound_review
    runtime_code = "REPEATED_STAY_METHOD_NOT_DECLARED"
    payloads.update({
        "agent_plan.json": {"steps": []},
        "scientific_plan_review.json": {
            "facts": {"remediation_buckets": {"runtime_capability": [runtime_code] if published else []}},
        },
    })
    monkeypatch.setattr(service.source_identity_authority, "resolve_study_patient_grouping", lambda **kwargs: None)
    monkeypatch.setattr(service.source_identity_authority, "resolve_study_first_icu_stay", lambda **kwargs: object())
    snapshot = project("plan_scientific_changes_required", {
        "remediation_buckets": {"runtime_capability": [] if published else [runtime_code]},
    })
    offered = snapshot.next_action_code == "agent_plan_configuration_required"
    response = post()
    assert response.status_code == (200 if published else 409)
    assert offered == published
