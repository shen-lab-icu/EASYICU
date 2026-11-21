"""The host fills in an independent robustness variant (0.1.5 P0, slice A).

A complete-case refit on data without missing values repeats the primary
analysis, so a plan whose only intent is that one carries no robustness
evidence. The host adds restricted-cohort and complete-case entries from its
own menu, in a fixed order, and says why an entry is unavailable.
"""

from __future__ import annotations

import pytest

from easyicu.research_agent.planning.robustness_variant_menu import (
    COMPLETE_CASE_SPEC_ID,
    EARLY_STAY_SPEC_ID,
    MAX_HOST_VARIANTS,
    build_variant_menu,
    fill_independent_variants,
    intent_is_independent,
)
from easyicu.research_agent.planning.progressive_contract import (
    ProgressivePlanFoundation,
    ProgressiveRobustnessIntent,
)
from easyicu.research_agent.schema import ConceptDescriptor, MissingnessProfile

from .progressive_planner_fixtures import _context, _foundation_payload

MODEL = ["exposure_flag", "outcome_flag", "age_years", "sex_code"]


def _with_stay_length(context, *, unit="hours", n_stays=None):
    variable = ConceptDescriptor(name="los_icu", dtype="float64", unit=unit)
    update = {"variables": [*context.variables, variable]}
    if n_stays is not None:
        update["cohort"] = context.cohort.model_copy(update={"n_stays": n_stays})
    return context.model_copy(update=update)


def _with_missing(context, name, n_missing):
    variables = [
        item.model_copy(update={"missingness": MissingnessProfile(
            fraction_missing=n_missing / 1000, n_missing=n_missing, n_total=1000)})
        if item.name == name else item
        for item in context.variables
    ]
    return context.model_copy(update={"variables": variables})


def _foundation(*intents):
    payload = _foundation_payload()["foundation"]
    payload["robustness_intents"] = [item.model_dump(mode="json") for item in intents]
    return ProgressivePlanFoundation.model_validate(payload)


def _complete_case(spec_id="complete_case"):
    return ProgressiveRobustnessIntent(
        spec_id=spec_id, axis="missing", description="Refit on complete observations.",
        missing_strategy="complete_case", complete_case_variables=MODEL,
    )


def test_a_complete_case_refit_without_missing_values_is_not_independent():
    context = _context()

    assert not intent_is_independent(_complete_case(), context, model_variables=MODEL)
    assert intent_is_independent(
        _complete_case(), _with_missing(context, "age_years", 12), model_variables=MODEL
    )


def test_the_host_adds_the_early_stay_variant_beside_a_restating_complete_case():
    context = _with_stay_length(_context(), n_stays=500)

    fill = fill_independent_variants(_foundation(_complete_case()), context, model_variables=MODEL)

    assert fill.added == (EARLY_STAY_SPEC_ID,)
    assert fill.has_independent_variant
    ids = [item.spec_id for item in fill.foundation.robustness_intents]
    assert ids == ["complete_case", EARLY_STAY_SPEC_ID]
    added = fill.foundation.robustness_intents[1]
    assert added.axis == "cohort" and added.missing_strategy == "none"
    (predicate,) = added.cohort_exclusion
    assert (predicate.concept_id, predicate.op) == ("los_icu", "<=")
    assert predicate.value.number_value == 24.0


def test_the_stay_bound_is_written_in_the_unit_the_roster_records():
    context = _with_stay_length(_context(), unit="days", n_stays=500)

    (predicate,) = _only_intent(context).cohort_exclusion

    assert predicate.value.number_value == 1.0


def _only_intent(context):
    (entry,) = [item for item in build_variant_menu(context, model_variables=MODEL)
                if item.spec_id == EARLY_STAY_SPEC_ID]
    return entry.intent


def test_a_planner_variant_that_can_differ_is_left_alone():
    context = _with_missing(_with_stay_length(_context(), n_stays=500), "age_years", 12)

    fill = fill_independent_variants(_foundation(_complete_case()), context, model_variables=MODEL)

    assert fill.added == () and fill.has_independent_variant
    assert [item.spec_id for item in fill.foundation.robustness_intents] == ["complete_case"]


def test_filling_twice_adds_nothing_more():
    context = _with_stay_length(_context(), n_stays=500)
    once = fill_independent_variants(_foundation(_complete_case()), context, model_variables=MODEL)

    again = fill_independent_variants(once.foundation, context, model_variables=MODEL)

    assert again.added == () and again.foundation == once.foundation


def test_an_empty_menu_names_what_is_missing_for_each_entry():
    context = _context()  # no los_icu, no missing values

    fill = fill_independent_variants(_foundation(_complete_case()), context, model_variables=MODEL)

    assert not fill.has_independent_variant and fill.added == ()
    reasons = {item.spec_id: item for item in fill.unavailable}
    assert "los_icu" in reasons[EARLY_STAY_SPEC_ID].unavailable_en
    assert "没有" in reasons[EARLY_STAY_SPEC_ID].unavailable_zh
    assert "repeat the primary" in reasons[COMPLETE_CASE_SPEC_ID].unavailable_en


def test_a_small_cohort_cannot_offer_a_restricted_cohort():
    context = _with_stay_length(_context(), n_stays=60)

    entry = [item for item in build_variant_menu(context, model_variables=MODEL)
             if item.spec_id == EARLY_STAY_SPEC_ID][0]

    assert not entry.available and "60" in entry.unavailable_en


def test_the_host_never_exceeds_its_variant_limit():
    context = _with_missing(_with_stay_length(_context(), n_stays=500), "age_years", 12)
    crowded = [_complete_case(f"planner_{index}").model_copy(update={"missing_strategy": "none",
               "complete_case_variables": [], "axis": "outcome"}) for index in range(MAX_HOST_VARIANTS)]

    fill = fill_independent_variants(_foundation(*crowded), context, model_variables=MODEL)

    assert fill.added == () and len(fill.foundation.robustness_intents) == MAX_HOST_VARIANTS
