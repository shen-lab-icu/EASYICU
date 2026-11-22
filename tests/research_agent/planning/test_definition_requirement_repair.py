import json

import pytest

from easyicu.research_agent.agents.family_spec_planner import (
    family_spec_response_shape,
    family_spec_structured_output_request,
    parse_family_plan_spec,
)
from easyicu.research_agent.planning.family_spec.contract import (
    DESCRIPTIVE_FAMILY_ID,
    FamilySpecRequest,
)
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.providers.structured_retry import call_llm_with_structured_retry


_RULE = "For kind='definition', include at least one offered concept in concepts."
_FIRST_REQUIREMENTS = (
    ("design_rationale", "Explain the design choice."),
    ("data_description", "Describe the population."),
    ("reproducibility", "Record the software."),
    ("data_handling_statement", "Describe missing data handling."),
    ("data_source_statement", "Name the data source."),
)
_DEFINITION = "Marker alpha defines the grouping."
_PRIVATE = "Private synthetic prose"


def _request():
    return FamilySpecRequest(
        family_id=DESCRIPTIVE_FAMILY_ID,
        analysis_type="descriptive_epidemiology",
        research_question=" ".join([*(quote for _, quote in _FIRST_REQUIREMENTS), _DEFINITION]),
        cohort_name="synthetic_cohort",
        cohort_selection_mode="all_input_rows",
        identity_column="synthetic_key",
        primary_exposure="marker_alpha",
        exposure_levels=["low", "high"],
        reference_level_index=0,
        primary_contrast_level_index=1,
        exposure_is_ordered=False,
        outcome="event_beta",
        outcome_levels=["no", "yes"],
        event_level_index=1,
        adjustment_selection="exact",
        variable_roster=["marker_alpha", "event_beta"],
    )


def _payload(**definition_fields):
    rows = [
        {
            "id": f"r{index}",
            "kind": kind,
            "quote": quote,
            "concepts": [],
            "coverage": "plan",
            "gap": None,
            "note": None,
            "deliverable_kinds": [],
            "clauses": [],
            "analysis_exposures": [],
        }
        for index, (kind, quote) in enumerate(_FIRST_REQUIREMENTS, start=1)
    ]
    rows.append({
        **rows[-1],
        "id": "r6",
        "kind": "definition",
        "quote": _DEFINITION,
        "coverage": "definition_only",
        "note": _PRIVATE,
        **definition_fields,
    })
    return {
        "question_requirements": rows,
        "roster_decision_note": "Describe the observed distribution.",
        "distribution_missing_policies": {
            "denominator_policy": "all_declared_rows",
            "missing_exposure_policy": "fail_closed",
            "missing_outcome_policy": "fail_closed",
        },
    }


@pytest.mark.parametrize("compact", [False, True], ids=["regular", "compact"])
def test_empty_definition_retry_names_the_field_and_rule(compact):
    request = _request()
    model = ScriptedMockLLMClient([
        json.dumps(_payload()),
        json.dumps(_payload(concepts=["marker_alpha"])),
    ])
    progress = []
    result = call_llm_with_structured_retry(
        model, [], lambda raw: parse_family_plan_spec(raw, request),
        max_retries=1,
        include_failed_response_on_retry=False,
        progress_callback=progress.append,
        format_reminder="Follow the original response contract. " * 100 if compact else "",
        repair_prompt_byte_limit=1000 if compact else None,
    )
    feedback = model.calls[-1][0][-1].content
    assert feedback.startswith("Correct these validator findings") is compact
    assert "question_requirements.5.concepts" in feedback
    assert _RULE in feedback
    assert _PRIVATE not in feedback
    rejected = next(event for event in progress if event.phase == "rejected")
    issue = rejected.validation_issues[0]
    assert issue["location"] == ["question_requirements", 5, "concepts"]
    assert issue["issue_type"] == "value_error"
    assert issue["reason_code"] == "question_requirement_definition_concepts_required"
    assert result.question_requirements[-1].concepts == ["marker_alpha"]


def test_definition_rule_is_in_the_provider_schema_and_written_contract():
    request = _request()
    schema = json.loads(family_spec_structured_output_request(request).transport_schema_json)
    concepts = schema["properties"]["question_requirements"]["items"]["properties"]["concepts"]
    assert concepts.get("description") == _RULE
    assert _RULE in family_spec_response_shape(request)


def test_validation_retry_does_not_echo_a_short_rejected_value():
    request = _request()
    model = ScriptedMockLLMClient([
        json.dumps(_payload(coverage=_PRIVATE)),
        json.dumps(_payload(concepts=["marker_alpha"])),
    ])
    call_llm_with_structured_retry(
        model, [], lambda raw: parse_family_plan_spec(raw, request),
        max_retries=1, include_failed_response_on_retry=False,
    )
    feedback = model.calls[-1][0][-1].content
    assert "question_requirements.5.coverage" in feedback
    assert _PRIVATE not in feedback
