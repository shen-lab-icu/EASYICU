"""Bounds of the sealed AnalysisStep clause for separate signed spline owners (reseal #2).

The supervisor-approved clause in ``research_agent/schema.py`` admits
``model_requirements`` on a ``signed_landmark_restricted_cubic_spline`` step only
for a secondary or sensitivity owner that has exactly one matching requirement and
a runtime outcome contract bound to the step's ICU rules. Breaking any one of those
conditions must re-raise the original rejection, unchanged.
"""

import pytest

from easyicu.research_agent.schema import AnalysisStep
from tests.webserver.test_s732c155_separate_landmark_exposure_owners import (  # noqa: F401
    _bind,
    _decision,
    _draft,
    _project,
    universe,
)

ORIGINAL_REJECTION = "model_requirements are currently supported only on"


def _separate_step_payload(universe_fixture):
    path, _ = universe_fixture
    _, plan = _bind(_project(path, (_decision("analyse_both"),)), _draft())
    separate = plan.steps[1]
    assert separate.method == "signed_landmark_restricted_cubic_spline"
    assert separate.planned_analysis_role == "secondary"
    return separate.model_dump(mode="json")


def test_the_qualifying_separate_owner_validates(universe):  # noqa: F811
    payload = _separate_step_payload(universe)
    assert AnalysisStep.model_validate(payload).model_requirements


def _break_method(payload):
    payload["method"] = "landmark_restricted_cubic_spline_unsigned"


def _break_runtime_contract(payload):
    payload["runtime_outcome_contract"] = None


def _break_rule_binding(payload):
    payload["icu_rule_refs"] = []


def _break_single_requirement(payload):
    extra = dict(payload["model_requirements"][0])
    extra["requirement_id"] = f"{extra['requirement_id']}_extra"
    payload["model_requirements"] = [*payload["model_requirements"], extra]


@pytest.mark.parametrize(
    "breaker",
    [
        _break_method,
        _break_runtime_contract,
        _break_rule_binding,
        _break_single_requirement,
    ],
    ids=["method", "runtime_contract", "rule_binding", "single_requirement"],
)
def test_each_broken_condition_reraises_the_original_rejection(universe, breaker):  # noqa: F811
    payload = _separate_step_payload(universe)
    breaker(payload)
    with pytest.raises(ValueError, match=ORIGINAL_REJECTION):
        AnalysisStep.model_validate(payload)
