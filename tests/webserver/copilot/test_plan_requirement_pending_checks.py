"""Plan-bound actions for scientific checks that were previously prose only."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.webserver import study_contexts
from easyicu.webserver.app import app
from easyicu.webserver.pi_copilot import plan_review_progress, question_requirement_notes as owner
from easyicu.webserver.pi_copilot.plan_decisions import PlanDecisionError
from easyicu.webserver.pi_copilot import service as service_module, workflow
from easyicu.webserver.routes import pi_copilot as routes


@pytest.fixture
def study_and_run(monkeypatch, tmp_path):
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path))
    study = {"id": "synthetic-study", "revision": 4}
    run = {"run_id": "run_20261125T040000_abcdef", "scientific_configuration_sha256":
           study_contexts.scientific_configuration_sha256(study)}
    return study, run


def _payload(row, plan=None):
    plan = plan or {"steps": []}
    return {
        "agent_plan.json": plan,
        "source_run_manifest.json": {"status": "human_review_pending"},
        owner.QUESTION_REQUIREMENTS_REVIEW_FILENAME: {
            "schema_version": owner.QUESTION_REQUIREMENTS_REVIEW_SCHEMA_VERSION,
            "plan_sha256": canonical_sha256(plan),
            "judged": [{"id": "r1", "quote": "A synthetic requirement", **row}],
        },
    }


@pytest.mark.parametrize("row, expected", [
    ({"kind": "definition", "disposition": "definition_only",
      "claimed_coverage": "definition_only", "concepts": ["synthetic_component"],
      "note": "A component of the bound definition."}, "acknowledge_definition_only"),
    ({"kind": "definition", "disposition": "definition_only"}, "advisory"),
    ({"kind": "estimand", "disposition": "attested"}, "advisory"),
    ({"kind": "analysis", "disposition": "attested"}, "advisory"),
])
def test_each_pending_family_has_a_typed_route(study_and_run, row, expected):
    study, run = study_and_run
    [check] = owner.pending_plan_checks(study, run, _payload(row))
    if expected == "advisory":
        assert check["advisory"]["field"]
        assert check["advisory"]["allowed_values"]
        assert check["advisory"]["location"] == "plan_revision_conversation"
        assert "decision_context" not in check
    else:
        card = check["decision_context"]
        assert card.pop("card_sha256") == canonical_sha256(card)
        assert card["study_revision"] == study["revision"]
        assert card["confirm_action"] == card["recommended_option_id"] == expected
        assert [option["option_id"] for option in card["options"] if option["recommended"]] == [expected]
        assert all(card["recommendation_reason"].values())


def test_estimate_roles_require_a_matching_typed_pair(study_and_run):
    study, run = study_and_run
    row = {"kind": "estimand", "disposition": "attested", "concepts": ["synthetic_exposure"]}
    model = {"required_for_step_success": True, "exposure_source": "synthetic_exposure",
             "outcome": "synthetic_outcome", "method_family": "logistic", "covariates": ["synthetic_adjustment"]}
    primary = {**model, "analysis_role": "primary", "analysis_set": "complete_case"}
    sensitivity = {**model, "analysis_role": "sensitivity", "analysis_set": "source_aware"}
    for matched in (True, False):
        candidate = sensitivity if matched else {**sensitivity, "outcome": "other_outcome"}
        plan = {"steps": [{"step_id": "model", "model_requirements": [primary, candidate]}]}
        [check] = owner.pending_plan_checks(study, run, _payload(row, plan))
        if matched:
            assert check["decision_context"]["confirm_action"] == "acknowledge_estimate_roles"
        else:
            assert check["advisory"]["field"] == "estimate_roles"


def test_bound_confirmation_records_system_provenance(study_and_run, monkeypatch, tmp_path):
    study, run = study_and_run
    payload = _payload({"kind": "definition", "disposition": "definition_only",
                        "claimed_coverage": "definition_only", "concepts": ["synthetic_component"],
                        "note": "A component of the bound definition."})
    [check] = owner.pending_plan_checks(study, run, payload)
    card = check["decision_context"]
    with pytest.raises(PlanDecisionError, match="current recommended"):
        owner.confirm_pending_plan_check(
            study, run, payload, check["code"], card["confirm_action"], "a" * 64, system=True,
        )
    service = service_module.PiCopilotService(store_path=tmp_path / "sessions.json")
    record = SimpleNamespace(session_id="synthetic-session", binding=SimpleNamespace(
        study_context_id=study["id"], run_id=run["run_id"],
    ))
    monkeypatch.setattr(service, "_scoped_record", lambda *args, **kwargs: record)
    monkeypatch.setattr(service, "_stale_details", lambda _: {})
    monkeypatch.setattr(study_contexts, "get_context", lambda _: study)
    monkeypatch.setattr(service_module, "list_bound_run_history", lambda **_: [
        {**run, "project_dir": str(tmp_path)},
    ])
    monkeypatch.setattr(service_module.agent_runs, "read_run_review", lambda _: {"artifact_payloads": payload})
    monkeypatch.setattr(routes, "get_pi_copilot_service", lambda: service)

    response = TestClient(app).post(f"/api/copilot/pi/sessions/{record.session_id}/plan-decision-selection", json={
        "project_id": "synthetic-project", "decision_code": check["code"], "option_id": card["confirm_action"],
        "run_id": run["run_id"], "expected_revision": study["revision"], "card_sha256": card["card_sha256"],
        "confirm_recommended_default": True,
    })
    assert response.status_code == 200
    assert response.json()["confirmation_source"] == "system"
    progress = plan_review_progress.matching_progress(study, run)
    assert progress.system_choices == {check["code"]: card["confirm_action"]}
    assert owner.pending_plan_checks(study, run, payload) == []
    assert "confirmations" not in study


def test_subtype_step_is_disclosed_beside_the_open_scope():
    from tests.support.phenotyping_fixtures import _primary_step

    plan = {"research_question": "Identify synthetic profiles and compare their outcomes.",
            "analysis_type": "trajectory_clustering", "rationale": "Synthetic plan.",
            "steps": [_primary_step().model_dump(mode="json")]}
    payload = _payload({"kind": "phenotyping", "disposition": "not_covered"}, plan)
    coverage = owner.phenotyping_open_scope(payload)
    assert coverage["covered_part"]["en"] == "The plan includes a typed subtype-identification step."
    assert "full scope" in coverage["reason"]["en"]
    payload["agent_plan.json"] = {**plan, "rationale": "A different plan."}
    assert owner.phenotyping_open_scope(payload) is None



def test_an_advisory_scientific_check_leaves_the_preparation_offer(study_and_run):
    study, run = study_and_run
    payload = _payload({"kind": "estimand", "disposition": "attested"})
    base = workflow.build_research_workflow_snapshot(
        study=study, active_export_present=True, active_job=None, latest_run=None,
    ).model_copy(update={"next_action_code": "plan_execution_upgrade_required", "plan_review_summary": {}})
    projected = workflow._enrich_plan_review(base, study=study, run=run, review={"artifact_payloads": payload})
    [check] = projected.plan_review_summary["pending_plan_checks"]
    assert check["advisory"]["field"] == "estimate_roles"
    assert workflow.host_decision_offers(
        projected, study=study, latest_run=run, plan_review_authority=None,
    ).plan_transition.next_action_code == "plan_execution_upgrade_required"


def test_delivery_authority_stop_points_to_exact_form_fields(study_and_run):
    study, run = study_and_run
    reason = "host_delivery_request_ambiguous"
    run.update(run_type="full", run_status="human_review_pending", gate_reason="human_plan_review_required",
               artifact_names=["agent_plan.json"], pending_review_reason_codes=[reason])
    authority = {
        **run, "resumable_here": True, "requests": [{"reason_code": reason, "approval_allowed": False}],
        "deliverables": {"check": ["manuscript_pdf", "references"], "requested": [], "confirmed": False},
    }
    state = workflow.build_research_workflow_snapshot(
        study=study, active_export_present=True, active_job=None, latest_run=run, plan_review_authority=authority,
    )
    assert state.next_action_code == reason
    assert state.plan_review_summary["delivery_clarification"] == {
        "type": "human_stop", "field": "plan_deliverables",
        "pending_fields": ["manuscript_pdf", "references"],
        "allowed_values": ["yes", "no"], "location": "plan_review_deliverables",
    }
    assert not state.plan_execution_ready
