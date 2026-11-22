"""Synthetic zero-row checks of pre-planning selection recovery."""

import json

from easyicu.research_agent.acquisition.catalog import AvailableCatalog, CatalogConcept
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.webserver import agent_pipeline_runs as runs
from easyicu.webserver.pi_copilot.workflow import build_research_workflow_snapshot
from easyicu.webserver.stop_next_actions import project_stop_next_actions


_EMPTY = '{"selected_concepts": [], "rationale": "synthetic-private-provider-text"}'


def _acquire(tmp_path, monkeypatch, llm):
    monkeypatch.setattr(runs, "_metadata_only_planning_catalog", lambda **_: AvailableCatalog(
        source="synthetic", concepts=[CatalogConcept(concept_id="synthetic_feature")],
    ))
    return runs._metadata_only_planning_acquisition(
        database="miiv", question="Describe the synthetic feature.", llm=llm,
        output_dir=tmp_path / "inputs", required_concepts=("synthetic_feature",),
    )


def test_empty_selection_retries_before_using_required_concepts(tmp_path, monkeypatch):
    llm = ScriptedMockLLMClient([_EMPTY, '{"selected_concepts": ["synthetic_feature"]}'])
    result = _acquire(tmp_path, monkeypatch, llm)
    assert len(llm.calls) == 2
    assert not result.blocked


def test_exhausted_selection_writes_redacted_failure_receipt(tmp_path, monkeypatch):
    llm = ScriptedMockLLMClient([_EMPTY], repeat_last=True)
    result = _acquire(tmp_path, monkeypatch, llm)
    assert result.blocked and result.universe_path is None
    runs._write_projection(
        wrapper_dir=tmp_path, study={}, provider={}, acquisition=result,
        run_dir=None, blocked_reason="data_foundation_blocked",
    )
    manifest = json.loads((tmp_path / "source_run_manifest.json").read_text())
    receipt = tmp_path / "diagnostics/research_pipeline_failure.json"
    assert manifest["diagnostic_available"] and receipt.is_file()
    raw = receipt.read_text()
    assert "synthetic-private-provider-text" not in raw
    failure = json.loads(raw)["typed_failure"]
    assert failure == {
        "stage": "data_foundation",
        "reason_code": "concept_selection_failed",
        "attempt_count": 3,
        "provider_outcome": "concept_selection_empty",
    }


def test_selection_failure_offers_a_preparation_retry():
    gate = {
        "status": "blocked", "reason": "data_foundation_blocked",
        "detail": {"reason_code": "concept_selection_failed"},
    }
    actions = project_stop_next_actions(gate, execution_retry_available=True)
    assert actions[0]["kind"] == "retry"
    assert actions[0]["params"] == {
        "route": "retry", "stage": "planning", "operation": "prepare_data",
    }
    assert any(action["kind"] == "edit_plan" for action in actions)
    workflow = build_research_workflow_snapshot(
        study={"id": "synthetic_study"}, active_export_present=True, active_job=None,
        latest_run={
            "run_id": "synthetic_run", "run_type": "full",
            "engine": "easyicu.research_agent.pipeline", "run_status": "blocked",
            "gate_status": "blocked", "gate_reason": gate["reason"],
            "gate_detail": gate["detail"], "agent_plan_available": False,
            "artifact_names": ["source_run_manifest.json"],
        },
    )
    assert workflow.next_action_code == "failed_pipeline_requires_fresh_plan"
    assert workflow.next_actions[0].params.operation == "prepare_data"
