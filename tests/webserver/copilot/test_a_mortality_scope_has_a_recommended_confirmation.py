"""The host resolves ambiguity through explicit, source-bound endpoint confirmation."""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from easyicu.research_agent import concept_availability
from easyicu.research_agent.planning import endpoint_contract
from easyicu.research_agent.schema import AnalysisPlan, ResearchContext, UserPreferences
from easyicu.webserver import study_contexts
from easyicu.webserver.agent_pipeline_runs import _research_user_preferences
from easyicu.webserver.app import app
from easyicu.webserver.pi_copilot.contracts import AuthorityBinding, PiSessionRecord
from easyicu.webserver.pi_copilot.demo_planning_authority import resolve_choice
from easyicu.webserver.pi_copilot.demo_planning_source import resolve_demo_planning_source
from easyicu.webserver.pi_copilot.plan_decisions import endpoint_decision_options
from easyicu.webserver.pi_copilot.service import PiCopilotService
from easyicu.webserver.pi_copilot.study_context_update import save_primary_outcome_confirmation
from easyicu.webserver.pi_copilot.workflow import build_research_workflow_snapshot
from easyicu.webserver.research_launch_scientific import _metadata_only_planning_coordinates
from easyicu.webserver.routes import pi_copilot as route_module
from tests.support.official_demo_choice import choice as choice
from tests.support.official_demo_raw import official_raw as official_raw

_SCOPE = "study_primary_outcome_scope_required"
_PLAN = "provider_ready_to_generate_plan"


def _study(question="Does marker Zeta predict mortality?"):
    return {
        "question": question,
        "unconfirmed_outcome": "Mortality status",
        "data_source": {"database": "miiv", "label": "Synthetic capabilities"},
    }


def _workflow(study):
    return build_research_workflow_snapshot(
        study=study, active_export_present=False, active_job=None, latest_run=None,
    ).model_dump(mode="json")


@pytest.fixture
def host(tmp_path, monkeypatch):
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(study_contexts, "_CONFIG_PATH", tmp_path / "studies.json")
    service = PiCopilotService(store_path=tmp_path / "sessions.json")
    monkeypatch.setattr(route_module, "get_pi_copilot_service", lambda: service)
    study = study_contexts.upsert_context(_study(), _server_question_wording_write=True)
    record = PiSessionRecord(
        session_id="synthetic-outcome-session", project_id="synthetic-outcome-project",
        binding=AuthorityBinding(study_context_id=study["id"], study_revision=study["revision"]),
    )
    service.project_store.bind(record.project_id, study["id"])
    service._save_record(record)
    return study, record


def test_one_confirm_click_records_the_researchers_definition_and_basis(host):
    study, record = host
    workflow = _workflow(study)
    assert workflow["next_action_code"] == _SCOPE
    card = workflow["outcome_confirmation"]
    assert card.get("recommended_concept") == "death"
    assert card.get("forward_action") == "confirm_recommended_outcome"
    assert card["recommendation_reason"]["en"] == (
        "Recommended because the selected data records in-hospital death."
    )
    assert "icu_death" in {option["concept"] for option in card["scope_options"]}
    assert not study.get("confirmed_outcome_scope")

    with TestClient(app) as client:
        response = client.post(
            f"/api/copilot/pi/sessions/{record.session_id}/outcome-confirmation",
            json={
                "project_id": record.project_id,
                "expected_revision": study["revision"],
                "option_id": f"{card['forward_action']}:{card['recommended_concept']}",
            },
        )
    assert response.status_code == 200
    saved = study_contexts.get_context(study["id"])
    assert _workflow(saved)["next_action_code"] == _PLAN
    assert saved["execution_concepts"]["outcome"] == "death"
    preferences = _research_user_preferences(saved)
    receipt = json.loads(preferences["data_constraints"])["confirmed_outcome_scope"]
    assert receipt["confirmed_by"] == "researcher"
    assert receipt["basis"] == "recommended_from_source_capability"
    assert receipt["capability_record"] == "database_capability"
    assert receipt["concept"] == "death"

    coordinates = _metadata_only_planning_coordinates(
        question=saved["question"], database="miiv", configured_outcome=saved["execution_concepts"]["outcome"],
    )
    endpoint = coordinates["endpoint"]
    context = ResearchContext.model_construct(
        research_question=saved["question"], endpoint=endpoint,
        user_preferences=UserPreferences.model_validate(preferences),
    )
    candidate = AnalysisPlan(research_question=saved["question"], steps=[], rationale="Synthetic plan rationale.")
    plan = endpoint_contract.bind_confirmed_outcome(candidate, context=context)
    assert plan.endpoint == endpoint
    assert plan.rationale == (
        "The researcher confirmed in-hospital death as the primary outcome. "
        "Recommended because the selected data records in-hospital death.\n\nSynthetic plan rationale."
    )


def test_icu_death_is_recommended_when_hospital_death_is_unavailable(monkeypatch):
    explain = concept_availability.explain_concept_availability

    def without_hospital_death(**request):
        record = explain(**request)
        return record.model_copy(update={"available": False}) if request["concept"] == "death" else record

    monkeypatch.setattr(concept_availability, "explain_concept_availability", without_hospital_death)
    card = _workflow(_study())["outcome_confirmation"]
    assert card.get("recommended_concept") == "icu_death"
    assert card["forward_action"] == "confirm_recommended_outcome"
    assert card["recommendation_reason"]["en"] == "Recommended because the selected data records ICU death."
    assert "death" not in {option["concept"] for option in card["scope_options"]}


def test_question_with_explicit_time_bounded_mortality_needs_no_outcome_card():
    study = _study("Does marker Zeta predict 28-day mortality?")
    for label in ("Mortality status", "28-day mortality"):
        study["unconfirmed_outcome"] = label
        workflow = _workflow(study)
        assert workflow["outcome_confirmation"] is None
        assert workflow["next_action_code"] == _PLAN
    assert [option["concept"] for option in endpoint_decision_options(study)] == ["mort_28d"]


def test_source_without_a_supported_definition_offers_data_selection(monkeypatch):
    explain = concept_availability.explain_concept_availability

    def without_mortality(**request):
        return explain(**request).model_copy(update={"available": False})

    monkeypatch.setattr(concept_availability, "explain_concept_availability", without_mortality)
    card = _workflow(_study())["outcome_confirmation"]
    assert card.get("forward_action") == "begin_local_selection"
    assert card["recommended_concept"] is None
    assert card["scope_options"] == []


def test_bound_export_capability_overrides_the_database_default(tmp_path, monkeypatch):
    from easyicu.research_agent.acquisition import catalog
    from easyicu.webserver import raw_preparation_dependencies

    source = tmp_path / "synthetic-export"
    source.mkdir()
    monkeypatch.setattr(raw_preparation_dependencies, "native_planning_metadata", lambda **_: {
        "catalog": SimpleNamespace(concepts=[
            catalog.CatalogConcept(concept_id="icu_death", column_role="event_status"),
        ]),
    })
    monkeypatch.setattr(catalog, "build_available_catalog", lambda *_: pytest.fail("opened the data package"))
    study = _study()
    study["data_source"]["path"] = str(source)
    card = _workflow(study)["outcome_confirmation"]
    assert card.get("recommended_concept") == "icu_death"
    assert card["capability_record"] == "export_column_metadata"
    assert [item["concept"] for item in card["scope_options"]] == ["icu_death"]


def test_confirmed_scope_retains_the_selected_raw_demo(choice):
    study = study_contexts.upsert_context(
        {"id": choice.study["id"], "question": "Compare mortality across marker Zeta groups.",
         "unconfirmed_outcome": "Mortality status"},
        _server_question_wording_write=True,
    )
    choice.record.binding = choice.service._binding_for_context(study)
    offer = resolve_demo_planning_source(study)
    choice.service.authorize_data_source(choice.record.session_id, **{
        **choice.body, "expected_revision": study["revision"], "offer_sha256": offer.offer["offer_sha256"],
    })
    pending = study_contexts.get_context(study["id"])
    source_identity = resolve_choice(pending)
    assert source_identity is not None
    saved = save_primary_outcome_confirmation(pending, option_id="death")
    assert resolve_choice(saved) == source_identity
