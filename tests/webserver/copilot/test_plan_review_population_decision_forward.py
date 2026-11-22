"""A paused population decision gives the researcher a concrete way to revise it."""

import shutil
from pathlib import Path

import pytest

from easyicu.webserver import study_contexts
from easyicu.webserver.pi_copilot import workflow
from tests.support.node import run_node


POPULATION_STOP = "population_criterion_decision_unconfirmed"
STATIC = Path(workflow.__file__).resolve().parents[1] / "static" / "js"


def _review_snapshot(reason, *, approval_allowed):
    question = "Which profiles occur among stays with synthetic marker present?"
    study = {"id": "study-test", "question": question}
    run = {
        "run_id": "run-test",
        "run_type": "full",
        "engine": "easyicu.research_agent.pipeline",
        "gate_status": "blocked",
        "gate_reason": "human_plan_review_required",
        "run_status": "human_review_pending",
        "scientific_configuration_sha256": study_contexts.scientific_configuration_sha256(study),
        "pending_review_reason_codes": [reason],
        "artifact_names": ["agent_plan.json", "scientific_plan_review.json", "source_run_manifest.json"],
    }
    deliverables = {"check": [], "requested": [], "confirmed": True, "source": "detector_prefill"}
    scientific_review = {
        "status": "analysis_only",
        "approval_allowed": True,
        "findings": [{"code": "NOVELTY_NOT_ESTABLISHED", "severity": "major",
                      "remediation_route": "external_evidence", "requires_user_authorization": False}],
    }
    population = {"kind": "condition_present", "role": "include", "quote": "synthetic marker present",
                  "concept": "test_marker", "missing_policy": "exclude" if approval_allowed else None}
    authority = {
        **run,
        "resumable_here": True,
        "requests": [{"reason_code": reason, "approval_allowed": approval_allowed}],
        "plan_approval_allowed": approval_allowed,
        "scientific_plan_review": scientific_review,
        "deliverables": deliverables,
        "reviewed_population_spec": {
            "schema_version": "easyicu.reviewed_population_spec_projection/1",
            "criteria": [{"criterion": population, "disposition": "applied_by_plan"}],
        },
    }
    snapshot = workflow.build_research_workflow_snapshot(
        study=study, active_export_present=True, active_job=None, latest_run=run,
        plan_review_authority=authority,
    )
    return workflow._enrich_plan_review(snapshot, study=study, run=run, review={"artifact_payloads": {
        "agent_plan.json": {"research_question": question, "deliverables": deliverables, "steps": []},
        "scientific_plan_review.json": scientific_review,
        "source_run_manifest.json": {"status": run["run_status"], "pending_reviews": authority["requests"],
                                     "plan_approval_allowed": approval_allowed},
        "run_context.json": {"question": question},
    }})


def test_population_review_renders_a_typed_revision_button_and_requires_a_fresh_approval():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable")
    blocked = _review_snapshot(POPULATION_STOP, approval_allowed=False)
    assert blocked.plan_execution_ready is False
    assert blocked.plan_review_summary["deliverables"]["confirmed"] is True
    assert next(stage.reason_code for stage in blocked.stages if stage.id == "plan") == POPULATION_STOP

    result = run_node(node, r"""
const path = require('node:path');
global.window = { EU_LANG: 'en' };
for (const name of ['modules', 'confirmation-data', 'plan-decisions', 'confirmation']) {
  require(path.join(process.argv[1], `screens-guided-pi-${name}.js`));
}
const owner = window.EasyICU.guidedPi.require('confirmation').create({
  tr: en => en, esc: String, iconHtml: () => '', resourceButton: () => '',
  sessionIsStale: () => false, busy: () => false, session: () => ({}),
  workflow: () => JSON.parse(process.argv[2]),
});
const html = owner.workflowConfirmationHtml();
process.stdout.write(JSON.stringify({
  revision: /<button[^>]+data-gpi-plan-decision-prefill="specify_population_criteria"[^>]*>/.test(html),
  approval: html.includes('data-gpi-confirm-action'),
}));
""", str(STATIC), blocked.model_dump_json())
    assert result.returncode == 0, result.stderr
    assert result.stdout == '{"revision":true,"approval":false}'
    question = blocked.plan_review_summary["authorization_questions"][0]
    assert question["code"] == POPULATION_STOP
    option, = question["decision_context"]["options"]
    assert option["kind"] == "prefill"
    assert "missing" in option["draft_en"]
    assert "unit" in option["draft_en"]

    revised = _review_snapshot("operator_plan_approval_required", approval_allowed=True)
    assert revised.next_action_code == "operator_plan_approval_required"
    assert revised.plan_execution_ready is True
    assert revised.plan_review_summary["authorization_questions"] == []
