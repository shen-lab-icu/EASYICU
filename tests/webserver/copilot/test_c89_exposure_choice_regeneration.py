"""A researcher choice submits a fresh candidate before the conversation reply."""

import time
from types import SimpleNamespace

import pytest

from easyicu.webserver.pi_copilot import plan_decisions, service as service_module, tools
from easyicu.webserver.pi_copilot.question_requirement_notes import question_requirement_forward_decision
from tests.webserver.copilot.pi_copilot_contract_fixtures import FakeGateway

pytest_plugins = ["tests.webserver.copilot.pi_copilot_contract_fixtures"]


@pytest.mark.parametrize("origin", ["typed", "host_prompt"])
def test_analyse_both_submits_the_bound_candidate_without_a_model_tool_call(
    tmp_path, study_state, monkeypatch, origin,
):
    options = plan_decisions.build_roster_arrangement_options(
        primary_column="first_signal", additional_columns=["second_signal"], role="exposure",
    )
    run = {
        "run_id": "synthetic_candidate", "study_id": study_state["id"], "authoritative": True,
        "run_status": "human_review_pending", "artifact_names": ["agent_plan.json"],
    }
    review = {
        "run_id": run["run_id"], "authorization_questions": [{
            "code": plan_decisions.ROSTER_ARRANGEMENT_DECISION,
            "decision_context": {
                "role": "exposure", "primary_column": "first_signal",
                "additional_columns": ["second_signal"], "options": options,
            },
        }],
    }
    projection = SimpleNamespace(
        workflow=SimpleNamespace(plan_review_summary=review),
        latest_run=run, active_job=None, runs=[run],
    )
    gateway = FakeGateway()
    service = service_module.PiCopilotService(store_path=tmp_path / "sessions.json", gateway=gateway)
    session_id = service.create_session(project_id="synthetic-project", external_llm_opt_in=True)["session"]["session_id"]
    monkeypatch.setattr(service_module, "build_project_workflow_projection", lambda **_: projection)
    monkeypatch.setattr(tools, "build_project_workflow_projection", lambda **_: projection)
    monkeypatch.setattr(service, "_watch_child_job_for_replay", lambda **_: None)
    monkeypatch.setattr(tools, "_select_run", lambda _: run)
    monkeypatch.setattr(tools, "_bound_context", lambda _: study_state)
    monkeypatch.setattr(tools, "_plan_change_references", lambda *_: ())
    monkeypatch.setattr(tools, "_account_environment_for_research_provider", lambda _: (None, None))
    monkeypatch.setattr(tools, "_workflow_snapshot", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(tools, "require_copilot_data_clearance", lambda *_: None)
    submitted = []

    def submit(request, *, authorize, **_):
        assert not any(call[0] == "session.prompt" for call in gateway.calls)
        authorize()
        submitted.append(request)
        return tools.research_run_submission.ResearchRunSubmissionReceipt(
            job_id="synthetic_plan_job", kind="agent-run", status="queued",
            study_context_id=study_state["id"], study_context_revision=study_state["revision"],
            budget_mode="full_reviewed", planner_start_mode="fresh",
        )

    monkeypatch.setattr(tools.research_run_submission, "submit_research_run", submit)
    choice = next(option for option in options if option["option_id"] == "analyse_both")
    accepted = service.send_message(
        session_id, project_id="synthetic-project", message_origin=origin,
        message="Analyse both separately" if origin == "typed" else choice["label_zh"],
        message_intent="confirm_exposure_arrangement" if origin == "host_prompt" else None,
    )
    job = service_module.jobs.MANAGER.get(accepted["job_id"])
    deadline = time.monotonic() + 5
    while job.status == "running" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert job.status == "done", job.error
    (request,) = submitted
    assert request.intent == "candidate_plan"
    decision = request.plan_change_request.exposure_decision
    assert (decision.option, decision.primary, decision.additional, decision.source_run_id) == (
        "analyse_both", "first_signal", ("second_signal",), run["run_id"],
    )
    (prompt,) = [params for method, params, _ in gateway.calls if method == "session.prompt"]
    receipt = prompt["host_receipt"]
    assert receipt["status"] == "ok"
    assert receipt["details"]["exposure_decision"] == decision.model_dump(mode="json")


def test_uncovered_explicit_requirement_offers_revision_without_default():
    quote = "Audit recording gaps for the synthetic sensor"
    forward = question_requirement_forward_decision([{
        "id": "r1", "kind": "measurement_audit", "quote": quote,
        "quote_span": {"start": 0, "end": len(quote)}, "disposition": "not_covered",
    }], judged_on_plan_under_review=True)
    assert [option["option_id"] for option in forward["decision_context"]["options"]] == ["regenerate_plan"]
    assert forward["requirements"][0]["quote"] == quote


def test_queued_exposure_choice_cannot_authorize_a_future_candidate(tmp_path, study_state):
    service = service_module.PiCopilotService(store_path=tmp_path / "sessions.json", gateway=FakeGateway())
    session_id = service.create_session(project_id="synthetic-project", external_llm_opt_in=True)["session"]["session_id"]
    service._busy_sessions.add(session_id)

    with pytest.raises(service_module.PiCopilotError) as refused:
        service.send_message(
            session_id, project_id="synthetic-project", message_origin="typed",
            message="Analyse both separately", queue_if_busy=True,
        )
    assert refused.value.code == "pi_followup_action_requires_idle"
