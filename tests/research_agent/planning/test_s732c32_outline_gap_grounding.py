"""A planner-only capability claim cannot become a researcher decision."""

import json

import pytest

from easyicu.research_agent.agents.progressive_planner import ProgressivePlannerAgent
from easyicu.research_agent.planning.progressive_contract import ProgressivePlanCompileError
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.providers.structured_retry import StructuredResponseFailure
from easyicu.research_agent.schema import ResearchContext
from easyicu.webserver.pi_copilot.plan_decisions import capability_gap_stop_decision


def _context(question):
    return ResearchContext(
        research_question=question,
        cohort={"cohort_name": "synthetic", "database": "synthetic", "n_stays": 0,
                "id_columns": ["syn_unit"], "outcome_columns": []},
        variables=[{"name": "syn_signal", "role": "lab", "dtype": "float64"}],
        user_preferences={"inferred_analysis_family": "descriptive_epidemiology"},
    )


def _claim(requirement="longitudinal_representation_unavailable", **source):
    return {
        "analysis_type": "descriptive_epidemiology",
        "cohort_objective": "Describe the synthetic cohort.",
        "steps": [],
        "rationale": "The analysis needs a representation the study does not have.",
        "capability_gap": requirement,
        **source,
    }


def _planner(*responses):
    client = ScriptedMockLLMClient([json.dumps(response) for response in responses])
    client.supports_strict_json_schema = True
    return ProgressivePlannerAgent(client), client


def test_gap_only_response_is_redrafted_and_the_discard_is_recorded(monkeypatch):
    redraft = {
        **_claim(),
        "capability_gap": None,
        "steps": [{"step_id": "describe", "module_id": "cohort_definition",
                   "planned_analysis_role": "auxiliary", "objective": "Describe the eligible cohort.",
                   "variable_names": ["syn_signal"], "depends_on": []}],
    }
    # Exercise the planner's real retry and checkpoint paths; downstream
    # scientific outline design validation is independent of gap grounding.
    monkeypatch.setattr(ProgressivePlannerAgent, "_validate_outline_authority", lambda *a, **kw: None)
    agent, client = _planner(_claim(), redraft)
    checkpoints = []
    agent.run(_context("Report how often syn_signal was present."), stop_after_outline=True,
              checkpoint_callback=checkpoints.append)
    assert checkpoints[-1].outline.capability_gap is None
    assert checkpoints[-1].prompt_metrics["discarded_capability_gaps"] == [{
        "requirement": "longitudinal_representation_unavailable",
        "reason_code": "progressive_capability_gap_ungrounded",
    }]
    assert "progressive_capability_gap_ungrounded" in client.calls[-1][0][-1].content


def test_repeated_ungrounded_claim_never_becomes_a_decision():
    for claim in (_claim(), _claim(capability_gap_quote="Report how often syn_signal was present")):
        agent, _ = _planner(claim, claim, claim, claim)
        with pytest.raises(StructuredResponseFailure) as caught:
            agent.run(_context("Report how often syn_signal was present."), stop_after_outline=True)
        cause = caught.value.__cause__
        assert cause.reason_code == "progressive_capability_gap_ungrounded"
        assert not hasattr(cause, "easyicu_capability_gap_confirmation_required")
    assert capability_gap_stop_decision(
        {"question": "Report how often syn_signal was present."},
        code="research_pipeline_progressive_compile_failed",
        typed_failure={"reason_code": "progressive_capability_gap_confirmation_required",
                       "cause_code": claim["capability_gap"]},
    ) is None


def test_grounded_gap_retains_the_matched_question_clause():
    clause = "Estimate an indirect effect through syn_signal"
    agent, _ = _planner(*[_claim("estimand_unsupported", capability_gap_quote=clause)] * 4)
    question = "Describe the cohort. " + clause + "."
    with pytest.raises(ProgressivePlanCompileError) as caught:
        agent.run(_context(question), stop_after_outline=True)
    assert caught.value.reason_code == "progressive_capability_gap_confirmation_required"
    source = caught.value.easyicu_planning_capability_gap.question_source
    assert question[source.start:source.end] == source.quote == clause
    assert capability_gap_stop_decision(
        {"question": question}, code="research_pipeline_progressive_compile_failed",
        typed_failure=caught.value.easyicu_safe_diagnostic,
    )["requirement"] == "estimand_unsupported"
