"""Synthetic planning failures still offer a reviewable way forward."""

import json

import pytest

from easyicu.research_agent.agents.progressive_planner import (
    FAMILY_SPEC_STRATEGY,
    ProgressivePlannerAgent,
)
from easyicu.research_agent.orchestration.progressive_planning import question_requirement_outcome
from easyicu.research_agent.orchestration.workflow import (
    _restore_omitted_rows,
    _row_to_observed,
    _unmatched_observed,
)
from easyicu.research_agent.planning.baseline_requirements import bind_baseline_requirements
from easyicu.research_agent.planning.family_spec.request import SEALED_TRAJECTORY_SUITE_MARKER
from easyicu.research_agent.planning.progressive_contract import ProgressivePlanCompileError
from easyicu.research_agent.planning.question_requirements import (
    DEFAULT_HANDLING_CONFIRMATION_KEY,
    INVALID_REQUIREMENT_CLAUSES,
    judge_question_requirements,
    QuestionRequirement,
)
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.providers.structured_retry import StructuredResponseFailure
from easyicu.research_agent.schema import AnalysisPlan
from easyicu.webserver.agent_pipeline_runs import _pipeline_failure_code, _receipt_typed_failure
from easyicu.webserver.pi_copilot.question_requirement_notes import question_requirement_forward_decision
from easyicu.webserver.stop_next_actions import next_actions_for_stop

from .family_spec_fixtures import _context, _phenotyping_context, _request, _run, _spec_payload


DESIGN = "Set a reference point, record its sampling rule, and audit completeness."
SIBLING = "Document the reproducible workflow."


def _question_context():
    context = _context()
    return context.model_copy(update={"research_question": f"{context.research_question}\n{DESIGN}\n{SIBLING}"})


def _response(context, *rows):
    return json.dumps(_spec_payload(_request(context), question_requirements=[
        {"coverage": "plan", **row} for row in rows
    ]))


def test_clause_retries_keep_the_omitted_sibling_when_its_id_is_reused(tmp_path):
    context = _question_context()
    sibling = {"id": "r1", "kind": "reproducibility", "quote": SIBLING}
    broken = {"id": "r2", "kind": "analysis", "quote": DESIGN, "clauses": ["Set a reference point"]}
    first = _response(context, sibling, broken)
    retry = _response(context, {**broken, "id": "r1"})
    llm, result = _run(context, [first, retry, retry])

    requirements = {row.quote: row for row in result.facts.question_requirements}
    assert requirements[SIBLING].id != requirements[DESIGN].id
    assert requirements[DESIGN].extraction_issue == INVALID_REQUIREMENT_CLAUSES
    assert "missing source text after the last clause" in llm.calls[1][0][-1].content
    findings = question_requirement_outcome(
        context=context, plan=result.output, facts=result.facts, run_dir=tmp_path,
    )
    blocking = next(finding for finding in findings if finding.detail.get("approval_allowed") is False)
    offer = question_requirement_forward_decision(blocking.detail["requirements"], judged_on_plan_under_review=True)
    assert offer["requirements"][0]["quote"] == DESIGN
    assert {option["kind"] for option in offer["decision_context"]["options"]} == {"decision", "prefill"}
    assert offer["decision_context"]["options"][0]["label_en"] == "Confirm as a partial answer"


def test_invalid_partial_candidate_routes_to_requirement_revision():
    context = _question_context()
    response = _response(
        context,
        {"id": "r1", "kind": "reproducibility", "quote": SIBLING},
        {"id": "r2", "kind": "analysis", "quote": DESIGN, "clauses": ["Set a reference point"],
         "concepts": ["unoffered_measurement"]},
    )
    with pytest.raises(StructuredResponseFailure) as stopped:
        _run(context, [response] * 3)
    code = _pipeline_failure_code(stopped.value)
    diagnostic = _receipt_typed_failure(stopped.value, code)
    assert code == "research_pipeline_progressive_compile_failed"
    assert diagnostic["reason_code"] == INVALID_REQUIREMENT_CLAUSES
    assert diagnostic["cause_code"] == "question_requirement_concept_unknown"
    assert [action.kind for action in next_actions_for_stop(code, diagnostic)] == ["edit_plan"]


def test_sealed_suite_baseline_conflict_offers_only_fresh_reviewed_edits():
    context = bind_baseline_requirements(_phenotyping_context(), {
        "source_plan_sha256": "a" * 64,
        "tables": [{"source_step_id": "prior_summary", "group_by": {"name": "phenotype_flag"},
                    "variables": [{"name": "score_first"}]}],
    })
    disclosure = SEALED_TRAJECTORY_SUITE_MARKER + json.dumps({
        "sealed_representation_owner": "signed_synthetic_profile",
        "sealed_candidate_owner": "synthetic_candidate_fit",
        "coordinate_concepts": ["hr_max", "lactate_max"],
        "window_hours": [0, 24], "grid_width_hours": 6,
        "candidate_cluster_counts": [2, 3], "representation_outputs": ["profile_manifest"],
    })
    llm = ScriptedMockLLMClient([])
    with pytest.raises(ProgressivePlanCompileError) as stopped:
        ProgressivePlannerAgent(llm).run_attempt(
            context, planner_strategy=FAMILY_SPEC_STRATEGY, enforce_article_contract=True,
            article_contract_context=context, planning_contract_context=disclosure,
            required_primary_cohort_selection_mode="all_input_rows",
        )
    assert not llm.calls
    code = _pipeline_failure_code(stopped.value)
    diagnostic = _receipt_typed_failure(stopped.value, code)
    assert diagnostic["reason_code"] == "progressive_family_spec_accepted_baseline_unsatisfiable"
    actions = next_actions_for_stop(code, diagnostic)
    assert [action.kind for action in actions] == ["rerun_without_element", "edit_plan"]
    assert all(action.params.element == "baseline_table" and action.params.requires_plan_approval for action in actions)


@pytest.mark.parametrize(("kind", "analysis_type", "role"), [
    ("phenotyping", "trajectory_clustering", None),
    ("measurement_audit", "descriptive_epidemiology", "primary"),
])
@pytest.mark.parametrize("secondary_quoted", [False, True], ids=["unquoted", "quoted"])
def test_primary_aim_stays_blocking_when_secondary_default_is_adopted(kind, analysis_type, role, secondary_quoted):
    primary = QuestionRequirement(id="r1", kind=kind, quote="Answer the main study aim.", coverage="plan")
    if role is not None:
        primary = primary.model_copy(update={"aim_role": role})
    secondary = QuestionRequirement(id="r2", kind="sensitivity_analysis", quote="Check a reduced sample.", coverage="plan")
    question = "Investigate a synthetic study."
    if secondary_quoted:
        question = f"{question} {secondary.quote}"
    plan = AnalysisPlan(research_question=question, analysis_type=analysis_type, steps=[])
    judged = judge_question_requirements(
        [primary, secondary], plan=plan, family_template=True, relatives=lambda column: frozenset({column}),
        check_gap=lambda gap: pytest.fail("No capability gap declared"), adopt_default_limitation=True,
        question=plan.research_question,
    )
    assert [entry.disposition for entry in judged] == [
        "not_covered", "not_covered" if secondary_quoted else "adopted_default_with_limitation",
    ]
    offer = question_requirement_forward_decision(
        [entry.row() for entry in judged], judged_on_plan_under_review=True,
        study={"confirmations": {DEFAULT_HANDLING_CONFIRMATION_KEY: True}},
    )
    assert offer["item_ids"] == [primary.id]
    assert [option["kind"] for option in offer["decision_context"]["options"]] == ["prefill"]
    if secondary_quoted:
        rows = [entry.row() for entry in judged]
        rows[0]["disposition"] = "covered"
        secondary_offer = question_requirement_forward_decision(
            rows, judged_on_plan_under_review=True,
            study={"confirmations": {DEFAULT_HANDLING_CONFIRMATION_KEY: True}},
        )
        assert secondary_offer["item_ids"] == [secondary.id]
        assert [option["kind"] for option in secondary_offer["decision_context"]["options"]] == ["prefill"]


def test_automatic_revision_preserves_an_unanswered_primary_aim(tmp_path):
    row = {"id": "r1", "kind": "analysis", "quote": "Estimate the unmeasured contrast.",
           "aim_role": "primary", "disposition": "not_covered", "verified_by_host": True}
    authority = {"plan_hashes": {}, "planning_record": {}, "planning_context": None}
    _, prior, _ = _row_to_observed(row, **authority)
    _, revised, _ = _row_to_observed({**row, "aim_role": "secondary"}, **authority)
    assert _unmatched_observed([prior], [revised]) == [prior]

    path = tmp_path / "review.json"
    _restore_omitted_rows(path, {"judged": []}, [prior.feedback])
    record = json.loads(path.read_text())
    assert record["judged"][0]["aim_role"] == "primary"
