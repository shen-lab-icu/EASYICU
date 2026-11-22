"""Primary outcome confirmation asks for and saves a source-supported scope."""

from fastapi.testclient import TestClient
import pytest

from easyicu.webserver import study_contexts
from easyicu.webserver.app import app
from easyicu.webserver.pi_copilot.contracts import (
    AuthorityBinding,
    PiSessionRecord,
    ToolExecutionContext,
)
from easyicu.webserver.pi_copilot.plan_decisions import endpoint_decision_options
from easyicu.webserver.pi_copilot.service import PiCopilotService
from easyicu.webserver.pi_copilot.study_context_update import update_study_context
from easyicu.webserver.pi_copilot.workflow import build_research_workflow_snapshot
from easyicu.webserver.routes import pi_copilot as route_module
from easyicu.webserver.study_intent import explicit_outcome_concepts


_CONFIRM = "study_primary_outcome_confirmation_required"
_SCOPE = "study_primary_outcome_scope_required"
_EDIT_SCOPE = "study_primary_outcome_scope_edit_required"


def _snapshot(study):
    return build_research_workflow_snapshot(
        study=study, active_export_present=False, active_job=None, latest_run=None,
    ).model_dump(mode="json")


def _study(database="miiv", *, outcome="死亡情况", question=None):
    return {
        "question": question or "Do marker Zeta trajectories identify subgroups with different mortality?",
        "data_source": {"database": database, "label": "Synthetic catalog exercise"},
        "unconfirmed_outcome": outcome,
    }


@pytest.mark.parametrize("database, has_followup", [("miiv", True), ("eicu", False)])
def test_generic_candidate_projects_database_scope_options(database, has_followup):
    workflow = _snapshot(_study(database))
    assert workflow["next_action_code"] == _SCOPE
    decision = workflow["outcome_confirmation"]
    options = {item["concept"]: item for item in decision["scope_options"]}
    assert {"death", "icu_death"} <= options.keys()
    assert ("mort_28d" in options) is has_followup
    assert not any("assumption_based" in concept for concept in options)
    if has_followup:
        assert options["mort_28d"]["time_origin"] == "icu_admission"
        assert options["mort_28d"]["horizon_days"] == 28
    assert decision["composer_prefill"]["zh"] == "主要结局："
    assert workflow["study_setup_receipt"]["configuration"].get("outcome", "") == ""


@pytest.fixture
def host(tmp_path, monkeypatch):
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(study_contexts, "_CONFIG_PATH", tmp_path / "studies.json")
    service = PiCopilotService(store_path=tmp_path / "sessions.json")
    monkeypatch.setattr(route_module, "get_pi_copilot_service", lambda: service)

    def bind(raw):
        study = study_contexts.upsert_context(raw, _server_question_wording_write=True)
        record = PiSessionRecord(
            session_id="pi-synthetic-outcome-scope", project_id="synthetic-outcome-scope",
            binding=AuthorityBinding(study_context_id=study["id"], study_revision=study["revision"]),
        )
        service.project_store.bind(record.project_id, study["id"])
        service._save_record(record)

        def post(**choice):
            return TestClient(app).post(
                f"/api/copilot/pi/sessions/{record.session_id}/outcome-confirmation",
                json={"project_id": record.project_id, "expected_revision": study["revision"], **choice},
            )

        return study, record, post

    return bind


@pytest.mark.parametrize("message", ["主要结局：死亡情况", "死亡情况"])
def test_old_confirm_button_gets_a_different_action_even_if_model_has_no_outcome(host, message):
    study, record, _ = host(_study())
    result = update_study_context(
        ToolExecutionContext(session=record, user_message=message, allowed_actions={"configure"}),
        {},
    )
    assert result["status"] == "blocked"
    assert result["code"] == _SCOPE
    assert result["details"]["outcome_confirmation"]["scope_options"]
    assert study_contexts.get_context(study["id"]) == study
    assert _snapshot(study_contexts.get_context(study["id"]))["next_action_code"] != _CONFIRM


def test_host_selection_is_typed_persisted_and_revision_bound(host):
    study, _, post = host(_study())
    stale_click = post(option_id="confirm")
    assert stale_click.status_code == 409
    assert stale_click.json()["detail"]["error"] == _SCOPE
    assert stale_click.json()["detail"]["details"]["outcome_confirmation"]["scope_options"]
    conflicting_origin = post(outcome_text="Primary outcome: 28-day mortality, measured from hospital discharge")
    assert conflicting_origin.json()["detail"]["error"] == _EDIT_SCOPE
    assert study_contexts.get_context(study["id"]) == study
    selected = post(option_id="mort_28d")
    assert selected.status_code == 200
    saved = study_contexts.get_context(study["id"])
    assert saved["execution_concepts"]["outcome"] == "mort_28d"
    assert "28" in saved["outcome"]
    assert not saved.get("unconfirmed_outcome")
    assert "outcome_confirmation" not in _snapshot(saved)["planning_prerequisites_missing"]
    assert [option["concept"] for option in endpoint_decision_options(saved)] == ["mort_28d"]
    assert explicit_outcome_concepts(
        saved["question"], confirmed_mortality_scope=saved["execution_concepts"]["outcome"],
    ) == ("mort_28d",)
    assert set(explicit_outcome_concepts(
        "Report mortality and in-hospital mortality separately.", confirmed_mortality_scope="mort_28d",
    )) == {"mort_28d", "death"}
    assert post(option_id="icu_death").status_code == 409
    assert study_contexts.get_context(study["id"]) == saved


def test_composer_scope_refuses_unavailable_and_persists_a_supported_definition(host):
    study, _, post = host(_study("eicu"))
    unavailable = post(outcome_text="主要结局：28天死亡率")
    assert unavailable.status_code == 409
    assert unavailable.json()["detail"]["error"] == _EDIT_SCOPE
    assert study_contexts.get_context(study["id"]) == study
    selected = post(outcome_text="主要结局：出院前死亡")
    assert selected.status_code == 200
    saved = study_contexts.get_context(study["id"])
    assert saved["outcome"] == "出院前死亡"
    assert saved["execution_concepts"]["outcome"] == "death"
    assert not saved.get("unconfirmed_outcome")


def test_scope_already_named_in_question_proceeds_to_plan_proposal(host):
    study, _, post = host(_study(question="Compare in-hospital mortality across marker Zeta clusters."))
    assert _snapshot(study)["next_action_code"] == _CONFIRM
    confirmed = post(option_id="confirm")
    assert confirmed.status_code == 200
    saved = study_contexts.get_context(study["id"])
    assert not saved.get("unconfirmed_outcome")
    assert not saved["execution_concepts"].get("outcome")
    assert "outcome_confirmation" not in _snapshot(saved)["planning_prerequisites_missing"]
    assert [option["concept"] for option in endpoint_decision_options(saved)] == ["death"]
