"""The guided plan offers a bound deliverables default before requiring any edits."""

import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.orchestration.config import PipelineConfig
from easyicu.research_agent.orchestration.run_entry import analysis_only_after_input_validation
from easyicu.research_agent.planning.approval_stops import DELIVERY_APPROVAL_STOPS, PLAN_APPROVAL_STOPS, delivery_approval_stop
from easyicu.research_agent.planning.question_requirements import QuestionRequirement, _judge_run_delivery
from easyicu.research_agent.planning.requirement_coverage import bind_run_deliverables
from easyicu.research_agent.reporting.completion import apply_host_delivery_completion
from easyicu.research_agent.reporting.host_delivery_receipt import write_host_delivery_receipt
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep
from easyicu.webserver import agent_pipeline_runs, study_contexts
from easyicu.webserver.pi_copilot import plan_review_progress, service, workflow
from easyicu.webserver.pi_copilot.contracts import AuthorityBinding, PiSessionRecord
from tools.walk.conversations import ConversationWalk


REASON = "host_delivery_request_ambiguous"
ANALYSIS = "Compare the two synthetic exposure groups."
PAPER = ANALYSIS + " Draft a manuscript."


def _plan(question, *, edit=None, stated=()):
    return bind_run_deliverables(
        AnalysisPlan(research_question=question, steps=[]), question=question, defaults=(),
        edit=edit, infer_default=True, stated_requirements=stated,
    )


def _review(study, plan, *, reason=REASON, resumable=True, digest=None, budget="full_reviewed"):
    run = {
        "run_id": "synthetic-run", "run_type": "full", "run_status": "human_review_pending",
        "gate_reason": "human_plan_review_required", "artifact_names": ["agent_plan.json"],
        "scientific_configuration_sha256": digest or study_contexts.scientific_configuration_sha256(study),
        "pending_review_reason_codes": [reason],
    }
    authority = {
        **run, "resumable_here": resumable, "plan_sha256": canonical_sha256(plan),
        "budget_mode": budget,
        "plan_approval_allowed": reason == "operator_plan_approval_required",
        "requests": [{"reason_code": reason, "approval_allowed": reason == "operator_plan_approval_required",
                      "review_id": "synthetic-review", "authority_sha256": "a" * 64}],
        "deliverables": plan.get("deliverables"),
    }
    snapshot = workflow.build_research_workflow_snapshot(
        study=study, active_export_present=True, active_job=None,
        latest_run=run, plan_review_authority=authority,
    )
    return snapshot, run, authority


@pytest.mark.parametrize(("question", "stated", "reason", "expected"), [
    (ANALYSIS, (), "no_manuscript_intent", ["result_tables", "figures", "methods_results_summary"]),
    (PAPER, (), "request_manuscript_intent", ["manuscript_pdf", "references", "figures", "result_tables"]),
    (PAPER, ({"kind": "delivery", "quote": "Draft a manuscript."},), "stated_manuscript_requirement",
     ["manuscript_pdf", "references", "figures", "result_tables"]),
])
def test_plan_projects_one_default_from_the_request(question, stated, reason, expected):
    study = {"id": "synthetic-study", "revision": 2, "question": question}
    plan = _plan(question, stated=stated)
    assert delivery_approval_stop(plan).detail["reason"] == REASON
    state, _, _ = _review(study, plan.model_dump(mode="json"))
    summary = state.plan_review_summary
    assert not state.plan_execution_ready
    assert "delivery_clarification" not in summary
    assert summary["deliverables"]["recommended_default"] == {"basis": reason, "outputs": expected}
    card = summary["deliverables_recommendation"]["decision_context"]
    assert card["study_revision"] == study["revision"]
    assert card["confirmation_source"] == "system"
    assert card["card_sha256"] == canonical_sha256({key: value for key, value in card.items() if key != "card_sha256"})
    [option] = card["options"]
    assert option["recommended"] is True
    assert option["option_id"] == card["confirm_action"] == card["recommended_option_id"]
    assert all(card["recommendation_reason"].values())


def test_a_bound_default_appears_in_run_and_document_receipts(tmp_path):
    study = {"id": "synthetic-study", "revision": 2, "question": PAPER}
    state, _, _ = _review(study, _plan(PAPER).model_dump(mode="json"))
    card = state.plan_review_summary["deliverables_recommendation"]["decision_context"]
    plan = _plan(PAPER, edit=card["selection"])
    gates = {"manuscript_requested": False}
    apply_host_delivery_completion(gates, plan=plan, run_dir=tmp_path)
    assert gates["deliverables_selection"] == card["selection"]
    write_host_delivery_receipt(
        tmp_path, plan_sha256=canonical_sha256(plan.model_dump(mode="json")),
        owners={}, deliveries={}, selection=plan.deliverables,
    )
    receipt = json.loads((tmp_path / "host_delivery_receipt.json").read_bytes())
    assert receipt["deliverables_selection"] == card["selection"]
    assert delivery_approval_stop(plan, article_allowed=False).detail["reason"] == "first_result_delivery_requires_article"
    assert delivery_approval_stop(plan) is None


def test_confirmed_analysis_default_skips_manuscript_production(tmp_path):
    for question, expected in [(ANALYSIS, True), (PAPER, False)]:
        study = {"id": "synthetic-study", "revision": 2, "question": question}
        state, _, _ = _review(study, _plan(question).model_dump(mode="json"))
        selection = state.plan_review_summary["deliverables_recommendation"]["decision_context"]["selection"]
        runtime = SimpleNamespace(_config=PipelineConfig(
            workdir=tmp_path, require_human_plan_review=True, bound_plan_deliverables=selection,
        ))
        assert analysis_only_after_input_validation(runtime, False, None) is expected


def test_confirming_both_result_products_resolves_the_delivery_choice():
    quote = "Deliver result tables or figures"
    question = f"{ANALYSIS} {quote}."
    study = {"id": "synthetic-study", "revision": 2, "question": question}
    state, _, _ = _review(study, _plan(question).model_dump(mode="json"))
    selection = state.plan_review_summary["deliverables_recommendation"]["decision_context"]["selection"]
    final = _plan(question, edit=selection).model_copy(update={"steps": [
        AnalysisStep(step_id="publish_results", intent="Present the comparison",
                     expected_outputs=["table:synthetic_result", "figure:synthetic_result"]),
    ]})
    requirement = QuestionRequirement.model_validate({
        "id": "r1", "kind": "delivery", "quote": quote, "coverage": "plan",
        "deliverable_kinds": ["result_tables", "figures"],
    })
    assert _judge_run_delivery(requirement, plan=final).disposition == "covered"
    assert _judge_run_delivery(
        requirement, plan=final.model_copy(update={"steps": []}),
    ).disposition == "not_covered"


def test_plan_workflow_states_project_a_current_control():
    study = {"id": "synthetic-study", "revision": 2, "question": ANALYSIS}
    proposed = _plan(ANALYSIS).model_dump(mode="json")
    accepted = _plan(ANALYSIS, edit={"requested": [], "confirmed": True, "source": "user_edit"}).model_dump(mode="json")
    states = [
        (REASON, proposed, {}, REASON, "deliverables_recommendation"),
        ("operator_plan_approval_required", accepted, {}, "operator_plan_approval_required", "plan_review"),
        ("operator_plan_approval_required", accepted, {"budget": "planner_canary"},
         "plan_execution_upgrade_required", "plan_transition"),
        ("operator_plan_approval_required", accepted, {"resumable": False}, "plan_review_not_resumable", "plan_transition"),
        ("operator_plan_approval_required", accepted, {"digest": "f" * 64}, "plan_configuration_superseded", "plan_transition"),
        ("plan_scientific_changes_required", accepted, {}, "plan_scientific_changes_required", "renderer"),
        ("agent_plan_revision_nonconvergent", accepted, {}, "agent_plan_revision_nonconvergent", "renderer"),
        ("scientific_plan_review_policy_stale", accepted, {}, "scientific_plan_review_policy_stale", "plan_transition"),
        ("plan_icd_source_unverified", accepted, {}, "plan_icd_source_unverified", "renderer"),
        *[(stop, accepted, {},
           stop, "deliverables" if stop in DELIVERY_APPROVAL_STOPS else "renderer")
          for stop in PLAN_APPROVAL_STOPS if stop != REASON],
    ]
    for reason, plan, overrides, projected, control in states:
        snapshot, run, authority = _review(study, plan, reason=reason, **overrides)
        assert snapshot.current_stage == "plan", reason
        assert snapshot.next_action_code == projected, reason
        offers = workflow.host_decision_offers(snapshot, study=study, latest_run=run, plan_review_authority=authority)
        if control == "renderer":
            # These holds are handled by the stopped-card actions in the JS matrix.
            assert not snapshot.plan_execution_ready and snapshot.plan_review_summary["run_id"], reason
            if reason in PLAN_APPROVAL_STOPS:
                assert snapshot.next_actions, reason
        elif control in {"plan_review", "plan_transition"}:
            assert getattr(offers, control) is not None, reason
        else:
            assert snapshot.plan_review_summary.get(control), reason


def test_driver_confirms_the_current_default_as_system_and_users_can_edit(monkeypatch, tmp_path):
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path))
    study = {"id": "synthetic-study", "revision": 2, "question": PAPER}
    plan = _plan(PAPER).model_dump(mode="json")
    snapshot, run, authority = _review(study, plan)
    recommendation = snapshot.plan_review_summary["deliverables_recommendation"]
    card = recommendation["decision_context"]
    record = PiSessionRecord(
        session_id="synthetic-session", project_id="synthetic-project",
        binding=AuthorityBinding(study_context_id=study["id"], study_revision=study["revision"], run_id=run["run_id"]),
    )
    handler = service.PiCopilotService(store_path=tmp_path / "sessions.json")
    monkeypatch.setattr(handler, "_scoped_record", lambda *args, **kwargs: record)
    monkeypatch.setattr(handler, "_stale_details", lambda *args: {})
    monkeypatch.setattr(handler, "_save_record", lambda *args: None)
    monkeypatch.setattr(study_contexts, "get_context", lambda *_: dict(study))
    monkeypatch.setattr(service, "list_bound_run_history", lambda **_: [run])
    monkeypatch.setattr(service.agent_runs, "read_run_review", lambda *_: {})
    monkeypatch.setattr(agent_pipeline_runs, "pending_review", lambda *_: authority)
    monkeypatch.setattr(handler, "_binding_for_context", lambda updated, run_id: AuthorityBinding(
        study_context_id=updated["id"], study_revision=updated["revision"], run_id=run_id,
    ))
    writes = []

    def update(patch, **kwargs):
        assert kwargs["expected_revision"] == study["revision"]
        updated = {**study, **patch, "revision": study["revision"] + 1}
        writes.append(updated)
        return updated

    monkeypatch.setattr(study_contexts, "upsert_context", update)

    def select(body):
        return handler.confirm_plan_decision(record.session_id, project_id=record.project_id, **body)

    class Driver(ConversationWalk):
        options = SimpleNamespace(approve_test_runs=True)

        def _session(self, _key):
            return {"binding": record.binding.model_dump()}

        def _session_request(self, _key, method, suffix, body):
            assert (method, suffix) == ("POST", "plan-decision-selection")
            assert body["confirm_recommended_default"] is True
            with pytest.raises(service.PiCopilotError) as raised:
                select({**body, "card_sha256": "f" * 64})
            assert raised.value.code == "plan_decision_card_mismatch"
            assert not writes
            result = select(body)
            assert result["confirmation_source"] == "system"
            return result

    assert Driver()._confirm_plan_forward_default("synthetic", {"workflow": snapshot.model_dump(mode="json")})
    [updated] = writes
    progress = plan_review_progress.matching_progress(updated, run)
    assert progress.system_choices[recommendation["code"]] == card["confirm_action"]
    assert updated["question"] == study["question"]
    final = _plan(PAPER, edit=updated["plan_deliverables"])
    assert final.deliverables.source == "system_default"
    assert set(final.deliverables.requested) == {"manuscript_pdf", "references"}
    edited = _plan(PAPER, edit={
        "requested": ["references"], "excluded": ["manuscript_pdf"], "confirmed": True, "source": "user_edit",
    })
    assert edited.deliverables.source == "user_edit"
    assert edited.deliverables.requested == ("references",)
    assert edited.deliverables.recommended_default is None
