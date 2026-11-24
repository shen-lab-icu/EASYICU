"""Opening questions resolve registered sources before Copilot proposes a plan."""

from __future__ import annotations

import json
from pathlib import Path
from shutil import which

import pytest

from easyicu.webserver import settings, sources, study_contexts
from easyicu.webserver.pi_copilot.contracts import PiSessionRecord, ToolExecutionContext
from easyicu.webserver.pi_copilot.service import PiCopilotService
from easyicu.webserver.pi_copilot.tools import execute_tool
from easyicu.webserver.pi_copilot.workflow import build_project_workflow_projection
from tests.support.node import run_node
from tests.support.quick_answer_conversation import ModelGateway, wait_for_message

PROJECT = "project-named-export"
SESSION = "pi_named_export"
STUDY = "study-named-export"
CONSENT_JS = (
    Path(__file__).resolve().parents[3]
    / "src/easyicu/webserver/static/js/screens-guided-pi-data-consent.js"
)


@pytest.fixture
def conversation(tmp_path, monkeypatch):
    registry = {"active_path": "/synthetic/lantern", "sources": [
        {
            "id": "src_lantern", "database": "hirid", "path": "/synthetic/lantern",
            "label": "Lantern Ward Export", "ok": True,
            "modules": ["demographics", "outcome"],
        },
    ]}
    discovered = {
        "id": "src_discovered", "database": "eicu", "path": "/synthetic/discovered",
        "label": "Discovered Ward Export", "ok": True,
    }
    monkeypatch.setattr(sources, "_read_raw", lambda: registry)
    monkeypatch.setattr(sources, "_autodiscovered_paths", lambda **kwargs: [discovered["path"]])
    monkeypatch.setattr(sources, "path_allowed", lambda *args, **kwargs: True)

    def describe(path, **kwargs):
        return next(row.copy() for row in [*registry["sources"], discovered] if row["path"] == path)

    monkeypatch.setattr(sources, "_source_from_path", describe)
    monkeypatch.setattr(study_contexts, "_CONFIG_PATH", tmp_path / "studies.json")
    monkeypatch.setattr(settings, "load_settings", lambda: {"ai_enabled": True, "language": "en"})
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path))
    gateway = ModelGateway()
    gateway.declines = True
    service = PiCopilotService(store_path=tmp_path / "sessions.json", gateway=gateway)
    study = study_contexts.upsert_context({"id": STUDY})
    service.project_store.bind(PROJECT, STUDY)
    service._save_record(PiSessionRecord(
        session_id=SESSION, project_id=PROJECT, external_llm_opt_in=True,
        credentialed_data_in_history=False, binding=service._binding_for_context(study),
        data_source_authorization=service._new_session_data_authorization(study, agent_mode="research"),
    ))
    yield service, gateway, registry
    service.close()


def _ask(conversation, question):
    service, _, _ = conversation
    wait_for_message(service.send_message(SESSION, project_id=PROJECT, message=question, message_origin="typed"))
    return service._public_session(service._get_record(SESSION))


def _render_source_card(session, *, client_database=None):
    node = which("node")
    assert node
    script = f"""
      global.window = global;
      let consent;
      window.EasyICU = {{ guidedPi: {{
        declare: (_, value) => {{ consent = value; }}, optional: () => null,
      }} }};
      eval({json.dumps(CONSENT_JS.read_text(encoding="utf-8"))});
      const session = {json.dumps(session)};
      const html = consent.requiresConfirmation(session) ? consent.render(session, {{
        tr: en => en, esc: value => String(value), icon: () => '',
        namedDatabase: {json.dumps(client_database)},
      }}) : '';
      process.stdout.write(html);
    """
    return run_node(node, script, check=True, timeout=15).stdout


@pytest.mark.requires_node
def test_named_registered_export_continues_to_planning(conversation):
    question = "In the lAnTeRn WaRd ExPoRt, is an early measurement associated with ICU mortality?"
    session = _ask(conversation, question)
    authorization = session["data_source_authorization"]
    assert authorization["confirmation_mode"] == "resolved_from_question"
    assert authorization["status"] == "confirmed"
    assert authorization["extraction_scope"] == "study_required"
    assert study_contexts.get_context(STUDY)["data_source"]["path"] == "/synthetic/lantern"
    assert study_contexts.get_context(STUDY)["question"] == question
    assert session["binding"]["study_revision"] == study_contexts.get_context(STUDY)["revision"]
    workflow = build_project_workflow_projection(study_context_id=STUDY).workflow
    assert workflow.next_action_code == "provider_ready_to_generate_plan"
    assert not _render_source_card(session)
    service, gateway, _ = conversation
    assert [params["intent"] for method, params, _ in gateway.calls if method == "session.prompt"] == [
        "advance_after_data_source_confirmation",
    ]
    wording = service.replay_store.question_wording_context(session_id=SESSION, project_id=PROJECT)
    assert wording["user_turns"][-1]["text"] == question


@pytest.mark.requires_node
def test_unregistered_name_keeps_draft(conversation):
    session = _ask(conversation, "In the eICU data, is an early measurement associated with ICU mortality?")
    authorization = session["data_source_authorization"]
    assert authorization.get("question_source_choices") == []
    assert authorization["status"] == "pending"
    assert not study_contexts.get_context(STUDY)["data_source"]
    html = _render_source_card(session, client_database={"key": "eicu", "label": "eICU"})
    assert "Continue the draft discussion" in html


@pytest.mark.requires_node
def test_unnamed_source_keeps_draft(conversation):
    session = _ask(conversation, "Is an early measurement associated with ICU mortality?")
    authorization = session["data_source_authorization"]
    assert authorization.get("question_source_choices") == []
    assert authorization["status"] == "pending"
    assert not study_contexts.get_context(STUDY)["data_source"]
    assert "Continue the draft discussion" in _render_source_card(session)


@pytest.mark.requires_node
def test_ambiguous_registered_family_offers_exact_typed_choices(conversation):
    service, _, registry = conversation
    registry["sources"].append({
        **registry["sources"][0], "id": "src_harbor", "path": "/synthetic/harbor",
        "label": "Harbor Ward Export", "modules": ["outcome"],
    })
    session = _ask(conversation, "用已登记的本地 hIrId 数据，评估早期指标与 ICU 死亡的关联。")
    authorization = session["data_source_authorization"]
    assert authorization["status"] == "pending"
    choices = authorization.get("question_source_choices") or []
    assert {(row["database"], row["source_id"]) for row in choices} == {
        ("hirid", "src_lantern"), ("hirid", "src_harbor"),
    }
    assert not study_contexts.get_context(STUDY)["data_source"]
    model_choice = execute_tool(
        "easyicu_update_study_context", {"bind_source_id": "src_lantern"},
        ToolExecutionContext(
            session=service._get_record(SESSION), allowed_actions={"configure"},
            data_handling="zero_retention_declared",
        ),
    )
    assert model_choice["code"] == "pi_session_data_source_confirmation_required"
    html = _render_source_card(session)
    assert "Continue the draft discussion" not in html
    assert 'data-gpi-data-source-id="src_harbor"' in html
    selected = service.authorize_data_source(
        SESSION, project_id=PROJECT, action="use_registered_source",
        database="hirid", source_id="src_harbor",
    )["session"]
    assert selected["data_source_authorization"]["status"] == "confirmed"
    assert study_contexts.get_context(STUDY)["data_source"]["path"] == "/synthetic/harbor"
