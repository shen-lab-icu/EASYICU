"""A stated exclusion in Methods ("..., without X adjustment") is not an adjustment variable.

The host confounder menu records the candidates a plan did not adjust for, and the writer states
them next to the adjustment set.  Reading that tail as part of the set made Methods and Results
look like they reported different sets (MANUSCRIPT_ADJUSTMENT_SET_CONFLICT) and failed a delivered draft.
"""

from __future__ import annotations

import pytest

from easyicu.research_agent.reporting.manuscript_quality import _adjustment_sets


METHODS = (
    "The adjustment set was patient age, patient sex, and patient admission type, "
    "{tail}."
)
RESULTS = (
    "After adjustment for patient age, patient sex, and patient admission type, mortality was higher."
)


@pytest.mark.parametrize("tail", [
    "without Charlson Comorbidity Index adjustment",
    "excluding the comorbidity index",
    "but not the comorbidity index",
])
def test_an_exclusion_tail_does_not_join_the_methods_adjustment_set(tail):
    sections = {"Methods": METHODS.format(tail=tail), "Results": RESULTS}

    found = _adjustment_sets(sections)

    assert found["Methods"] == found["Results"]
    assert not any("charlson" in name.casefold() or "comorbidity" in name.casefold() for name in found["Methods"])


def test_a_genuinely_different_set_still_conflicts():
    sections = {
        "Methods": "The adjustment set was patient age and patient sex.",
        "Results": RESULTS,
    }

    found = _adjustment_sets(sections)

    assert found["Methods"] != found["Results"]
