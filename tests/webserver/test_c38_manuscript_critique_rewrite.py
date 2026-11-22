"""A critique stop offers a writing-only action for the exact completed run."""

import pytest

from easyicu.webserver import agent_pipeline_runs, agent_runs, research_append_source, study_contexts
from easyicu.webserver.pi_copilot.workflow import build_research_workflow_snapshot
from easyicu.webserver.stop_next_actions import StopNextAction, project_stop_next_actions


STUDY = {
    "id": "synthetic_review",
    "revision": 1,
    "question": "Describe the synthetic measurements.",
    "data_source": {"database": "miiv"},
}
REASON = "manuscript_critique_blocked"


def _completed_run():
    return {
        "run_id": "synthetic_run", "run_type": "full", "engine": "easyicu.research_agent.pipeline",
        "run_status": "completed", "gate_status": "blocked", "gate_reason": REASON,
        "analysis_outcome": {"status": "completed"},
        "manuscript_outcome": {"status": "not_passed", "reason_code": REASON},
        "gate_checks": {"analysis_validated": True, "execution_complete": True},
        "scientific_configuration_sha256": study_contexts.scientific_configuration_sha256(STUDY),
        "artifact_names": ["agent_plan.json", "evidence_ledger.json", "result_tables.json", "source_run_manifest.json"],
    }


def test_critique_rewrite_action_is_typed_and_uses_the_existing_report_button():
    gate = {"status": "blocked", "reason": REASON}
    assert project_stop_next_actions(gate) == []
    actions = project_stop_next_actions(gate, report_rewrite_available=True)
    assert len(actions) == 1
    (raw_action,) = actions
    action = StopNextAction.model_validate(raw_action)
    assert action.kind == "regenerate_manuscript"
    assert action.label_key == "stop_next_actions.regenerate_manuscript"
    assert action.params.model_dump() == {"route": "report_only", "requires_explicit_choice": True}
    assert project_stop_next_actions({**gate, "next_actions": [raw_action]}) == [raw_action]

    def snapshot(run):
        return build_research_workflow_snapshot(
            study=STUDY, active_export_present=False, active_job=None, latest_run=run,
        )

    run = _completed_run()
    current = snapshot(run)
    assert current.next_actions == [action]
    assert current.report_rewrite_available is True
    assert current.analysis_validation_retry_available is False
    changed = snapshot({**run, "scientific_configuration_sha256": "0" * 64, "next_actions": [raw_action]})
    assert all(item.kind != action.kind for item in changed.next_actions)
    assert changed.report_rewrite_available is False


def test_critique_resume_requires_report_only_and_an_approved_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_runs, "list_run_history", lambda **kwargs: {
        "runs": [{**_completed_run(), "project_dir": str(tmp_path)}],
    })
    coordinates = {"study": STUDY, "project_root": str(tmp_path), "source_run_id": "synthetic_run"}
    with pytest.raises(agent_pipeline_runs.ResearchPipelineRunError) as writing:
        agent_pipeline_runs._resolve_execution_resume_wrapper(**coordinates, report_only=True)
    assert writing.value.code == "research_pipeline_execution_retry_checkpoint_missing"
    with pytest.raises(agent_pipeline_runs.ResearchPipelineRunError) as execution:
        agent_pipeline_runs._resolve_execution_resume_wrapper(**coordinates, report_only=False)
    assert execution.value.code == "research_pipeline_execution_retry_source_not_failed_execution"


def test_critique_keeps_the_approved_recovery_configuration(tmp_path, monkeypatch):
    removed = []
    monkeypatch.setattr(agent_pipeline_runs, "_remove_local_recovery", removed.append)
    monkeypatch.setattr(research_append_source, "retain_completed_append_source", lambda **kwargs: None)
    run = _completed_run()
    projection = {"gate": {"reason": REASON, "analysis_outcome": run["analysis_outcome"],
                           "manuscript_outcome": run["manuscript_outcome"]}}
    agent_pipeline_runs._cleanup_recovery_after_projection(wrapper_dir=tmp_path, projection=projection)
    assert removed == []
