"""Synthetic regressions for the sealed survival reader-label roster."""

import json

import pytest

from easyicu.research_agent.agents.family_spec_planner import parse_family_plan_spec
from easyicu.research_agent.planning.family_spec import (
    FamilySpecError, build_family_spec_request, build_landmark_survival_skeleton,
)
from easyicu.research_agent.planning.family_spec.request import SEALED_SURVIVAL_SUITE_MARKER
from easyicu.research_agent.planning.progressive_compiler import validate_progressive_foundation
from easyicu.research_agent.schema import ConceptDescriptor, VariableRole
from tests.support.survival_proposal import survival_context, survival_spec


ONSET = "therapy_start_clock"


def _request(onset: ConceptDescriptor):
    context = survival_context(research_question="How does therapy relate to time to the endpoint?")
    context.variables.extend([
        onset,
        ConceptDescriptor(name="baseline_marker", dtype="float64", role=VariableRole.DEMOGRAPHIC),
    ])
    disclosure = {
        "sealed_primary_owner": "signed_landmark_survival_suite",
        "exposure_status_column": context.primary_exposure,
        "exposure_onset_column": onset.name,
        "event_column": context.target_outcome,
        "followup_time_column": "followup_days_90d",
        "landmark_hours": 24,
        "endpoint_horizon_days": 90,
        "adjustment_columns": ["baseline_marker"],
        "plan_outputs": ["table:synthetic_risk"],
    }
    request = build_family_spec_request(
        context,
        analysis_types=["survival"],
        variable_roster=[v.name for v in context.variables if v.name != onset.name],
        allowed_literature_citation_keys=[],
        planning_contract_context=SEALED_SURVIVAL_SUITE_MARKER + json.dumps(disclosure),
    )
    return context, request


def test_explicit_label_for_sealed_onset_survives_retrieval():
    _, request = _request(ConceptDescriptor(name=ONSET, dtype="float64", role=VariableRole.TIME))
    result = parse_family_plan_spec(json.dumps(survival_spec(request, [])), request)
    assert result.labels[ONSET] == f"Reader label for {ONSET}"


@pytest.mark.parametrize(
    ("description", "expected"),
    [("Time of first therapy", "Time of first therapy"), ("治疗开始时间", "Therapy start clock")],
    ids=["source", "humanized"],
)
def test_missing_survival_label_uses_the_source_label_owner(description, expected):
    context, request = _request(ConceptDescriptor(
        name=ONSET, dtype="float64", role=VariableRole.TIME, description=description,
    ))
    payload = survival_spec(request, [])
    payload["reader_display_labels"] = [
        entry for entry in payload["reader_display_labels"] if entry["key"] != ONSET
    ]
    result = parse_family_plan_spec(json.dumps(payload), request)
    assert result.labels[ONSET] == expected
    draft = build_landmark_survival_skeleton(request, result)
    validate_progressive_foundation(
        draft.foundation.foundation,
        context=context,
        analysis_type="survival",
        required_reader_display_label_keys=[ONSET],
    )


def test_unlabelled_unregistered_survival_column_is_named_in_the_stop():
    _, request = _request(ConceptDescriptor(name=ONSET, dtype="float64", role=VariableRole.TIME))
    payload = survival_spec(request, [])
    payload["reader_display_labels"] = [
        entry for entry in payload["reader_display_labels"] if entry["key"] != ONSET
    ]
    with pytest.raises(FamilySpecError) as caught:
        parse_family_plan_spec(json.dumps(payload), request)
    assert (caught.value.reason_code, caught.value.stated_variable) == (
        "family_spec_reader_label_missing", ONSET,
    )
