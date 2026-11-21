"""A restricted-cohort variant is a compilable robustness intent (0.1.5 P0, slice B).

The progressive compiler could replay only a complete-case intent, and a
complete-case refit on identical membership is a restatement of the primary, so
a paper-tier plan carried no independent variant. A variant that excludes rows
(for example very early deaths) is replayed by the existing cohort-axis owner.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from easyicu.research_agent.planning.cohort_contract import CohortDefinition
from easyicu.research_agent.planning.progressive_compiler import (
    _compile_robustness_intents,
    rebase_cohort_variants,
    validate_progressive_foundation,
)
from easyicu.research_agent.planning.progressive_contract import (
    ProgressivePlanCompileError,
    ProgressivePlanFoundation,
    ProgressiveRobustnessIntent,
)
from easyicu.research_agent.schema import AnalysisPlan

from .progressive_planner_fixtures import _context, _foundation_payload, _payload


def _predicate(concept="age_years", op="<", value=18):
    return {
        "concept_id": concept, "anchor": "icu_admission", "start_offset_hours": 0.0,
        "end_offset_hours": 24.0, "aggregation": "max", "op": op,
        "value": {"mode": "number", "number_value": float(value)},
    }


def _intent(**overrides):
    base = {
        "spec_id": "exclude_young", "axis": "cohort",
        "description": "Refit the declared model without the youngest patients.",
        "cohort_exclusion": [_predicate()],
    }
    return {**base, **overrides}


def test_a_cohort_exclusion_needs_the_cohort_axis_and_no_missing_strategy():
    for bad in ({"axis": "missing"}, {"missing_strategy": "complete_case",
                                       "complete_case_variables": ["age_years"]}):
        with pytest.raises(ValidationError):
            ProgressiveRobustnessIntent.model_validate(_intent(**bad))


def test_an_intent_without_exclusion_keeps_its_sealed_digest():
    intent = ProgressiveRobustnessIntent.model_validate(_payload()["robustness_intents"][0])

    assert "cohort_exclusion" not in intent.model_dump(mode="json")


def _foundation(*intents):
    payload = _foundation_payload()["foundation"]
    payload["robustness_intents"] = list(intents)
    return ProgressivePlanFoundation.model_validate(payload)


def test_a_restricted_cohort_variant_passes_the_foundation_check():
    validate_progressive_foundation(
        _foundation(_intent()), context=_context(), analysis_type="association",
    )


def test_a_variant_using_a_concept_outside_the_sealed_roster_is_refused():
    with pytest.raises(ProgressivePlanCompileError) as caught:
        validate_progressive_foundation(
            _foundation(_intent(cohort_exclusion=[_predicate(concept="not_a_column")])),
            context=_context(), analysis_type="association",
        )

    assert caught.value.reason_code == "progressive_cohort_variant_concept_unknown"


def test_the_variant_is_stated_on_the_plans_final_cohort():
    foundation = _foundation(_intent())
    skeleton = type("S", (), {"robustness_intents": foundation.robustness_intents, "steps": []})()
    specs = _compile_robustness_intents(skeleton, context=_context(), variables={})
    base = CohortDefinition(name="primary", selection_mode="all_input_rows")
    plan = AnalysisPlan.model_construct(cohort=base, robustness_specs=specs)

    rebased = rebase_cohort_variants(plan, skeleton, context=_context())

    variant = rebased.robustness_specs[0].cohort_override
    assert variant.selection_mode == "predicate_filtered"
    assert variant.name.startswith("primary__exclude_young")
    assert [item.concept_id for item in variant.exclusion] == ["age_years"]
    assert variant.inclusion == ()


def test_the_planner_never_sees_the_host_only_exclusion_field():
    """The variant menu is the host's; the Planner schema (12 KiB budget) stays unchanged."""
    from easyicu.research_agent.agents.progressive_payload import progressive_structured_output_request

    request = progressive_structured_output_request(
        analysis_types=["association"], variable_names=["exposure_flag", "outcome_flag"],
        scientific_action_ids=["adjusted_association.fit"],
    )

    assert "cohort_exclusion" not in request.schema_json


def test_neither_the_initial_nor_the_suffix_schema_offers_the_host_only_field():
    from easyicu.research_agent.agents.progressive_payload import progressive_structured_output_request

    for suffix in (False, True):
        request = progressive_structured_output_request(
            analysis_types=["association"], variable_names=["exposure_flag", "outcome_flag"],
            scientific_action_ids=["adjusted_association.fit"], suffix=suffix,
        )
        assert "cohort_exclusion" not in request.schema_json
