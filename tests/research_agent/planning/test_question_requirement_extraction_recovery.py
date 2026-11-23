"""Synthetic family responses mirroring the archived failure coordinates."""

import json

import pytest

from easyicu.research_agent.agents.family_spec_planner import (
    family_spec_user_prompt,
    parse_family_plan_spec,
)
from easyicu.research_agent.orchestration.progressive_planning import question_requirement_outcome
from easyicu.research_agent.planning.family_spec import FamilySpecError
from easyicu.research_agent.planning.question_requirements import (
    QUESTION_REQUIREMENTS_FILENAME,
    judge_recorded_requirements,
)
from easyicu.research_agent.providers.structured_retry import StructuredResponseFailure
from easyicu.webserver.agent_pipeline_runs import _pipeline_failure_code, _receipt_typed_failure
from easyicu.webserver.stop_next_actions import next_actions_for_stop

from .family_spec_fixtures import _context, _request, _run, _spec_payload


DESIGN = "Specify eligibility, set a reference point, define sampling, and record the comparison."
AUDIT = "Audit measurement alignment for the selected comparison."
CHECK = "Assess the stability of the fitted model assumptions."


def _study(question=None):
    context = _context()
    question = question or f"{context.research_question}\n{DESIGN}\n{AUDIT}\n{CHECK}"
    return context.model_copy(update={"research_question": question})


def _row(item_id, quote, **fields):
    return {
        "analysis_exposures": [], "clauses": [], "concepts": [],
        "coverage": "plan", "deliverable_kinds": [], "gap": None, "id": item_id,
        "kind": "analysis", "note": None, "quote": quote, **fields,
    }


def _answer(context, *rows):
    return json.dumps(_spec_payload(_request(context), question_requirements=rows))


def test_family_retries_locate_both_schema_failures_and_keep_valid_rows():
    context = _study()
    valid = _row("r3", CHECK)
    bad = _row("r1", DESIGN, coverage="definition_only")
    clauses = _row("r2", AUDIT, clauses=["Audit"], kind="measurement_audit")
    repaired = _row("r2", AUDIT, kind="measurement_audit")
    llm, result = _run(context, [
        _answer(context, bad, clauses, valid),
        _answer(context, bad, repaired),
        _answer(context, _row("r1", DESIGN), repaired),
    ])
    first = llm.calls[1][0][-1].content
    second = llm.calls[2][0][-1].content
    assert "question_requirements.0.coverage" in first and "definition_only" in first
    assert "question_requirements.1.clauses" in first and "distinct verbatim parts" in first
    assert 'Example: {"kind":"analysis","quote":' in first
    assert "Copy one contiguous span" in first
    assert "question_requirements.0.coverage" in second
    assert any(row.quote == CHECK for row in result.facts.question_requirements)


def test_host_binds_a_paraphrased_design_to_the_offered_source_span(tmp_path):
    context = _study()
    request = _request(context)
    # Find the offered coordinate so the fixture is independent of the base question.
    prompt = family_spec_user_prompt(request, variable_descriptions={})
    anchor = next(line.split(" ", 1)[0] for line in prompt.splitlines()
                  if line.startswith("@q") and DESIGN in line)
    clauses = ["Specify eligibility", "set a reference point", "define sampling",
               "record the comparison"]
    _, result = _run(context, [_answer(
        context, _row("r1", f"{anchor}: Set the study design and contrast.", clauses=clauses),
        _row("r2", AUDIT), _row("r3", CHECK),
    )])
    question_requirement_outcome(
        context=context, plan=result.output, facts=result.facts, run_dir=tmp_path,
    )
    record = json.loads((tmp_path / QUESTION_REQUIREMENTS_FILENAME).read_text())
    source = record["judged"][0]
    assert source["quote"] == DESIGN
    assert context.research_question[source["quote_span"]["start"]:source["quote_span"]["end"]] == DESIGN


@pytest.mark.parametrize("quote", [AUDIT, "Unrelated model wording."])
def test_quote_that_cannot_identify_a_unique_span_is_refused(quote):
    context = _study(f"{AUDIT}\n{CHECK}\n{AUDIT}")
    with pytest.raises(FamilySpecError) as refused:
        parse_family_plan_spec(
            _answer(context, _row("r1", CHECK), _row("r2", quote)), _request(context),
        )
    assert refused.value.reason_code == "question_requirement_quote_not_in_question"
    assert refused.value.path == "question_requirements[1].quote"
    assert "unique" in str(refused.value)


def test_exhausted_grounded_clause_extraction_requires_partial_answer_confirmation(tmp_path):
    context = _study()
    good = _row("r1", CHECK, kind="reproducibility")
    bad = _row("r2", DESIGN, clauses=["Specify eligibility"])
    _, result = _run(context, [_answer(context, good, bad), *([_answer(context, good)] * 2)])
    findings = question_requirement_outcome(
        context=context, plan=result.output, facts=result.facts, run_dir=tmp_path,
    )
    record = json.loads((tmp_path / QUESTION_REQUIREMENTS_FILENAME).read_text())
    reviewed = judge_recorded_requirements(record, plan=result.output)
    assert [row.disposition for row in reviewed.judged] == ["covered_by_default_section", "not_covered"]
    assert reviewed.judged[1].reason_code == "question_requirement_clauses_invalid"
    assert any(f.detail.get("approval_allowed") is False for f in findings)
    confirmed = judge_recorded_requirements(record, plan=result.output, adopt_default_limitation=True)
    assert confirmed.judged[1].disposition == "adopted_default_with_limitation"
    assert DESIGN in confirmed.judged[1].limitation


def test_partial_extraction_with_unbound_quote_stops_with_an_edit_coordinate():
    context = _study()
    valid = _row("r1", CHECK)
    unbound = _row("r2", "Audit a different source.")
    with pytest.raises(StructuredResponseFailure) as stopped:
        _run(context, [_answer(context, valid, unbound), *([_answer(context, valid)] * 2)])
    assert stopped.value.__cause__.reason_code == "question_requirement_quote_not_in_question"
    assert stopped.value.__cause__.path == "question_requirements[1].quote"
    code = _pipeline_failure_code(stopped.value)
    assert code == "research_pipeline_progressive_compile_failed"
    diagnostic = _receipt_typed_failure(stopped.value, code)
    assert diagnostic["element"] == "question_requirements"
    assert [action.kind for action in next_actions_for_stop(code, diagnostic)] == ["edit_plan"]
