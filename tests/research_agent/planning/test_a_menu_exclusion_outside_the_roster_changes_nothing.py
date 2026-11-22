"""A typed menu exclusion naming a variable the bound roster lacks is a no-op.

A planner that excludes every candidate it was offered may name one the host
already kept out of the exact roster (for example for its timing). That must
not stop planning: the exclusion removes nothing, and the planned covariates are
still checked against the roster.
"""

from __future__ import annotations

from types import SimpleNamespace

from easyicu.research_agent.planning.progressive_compiler import bound_roster_after_menu_exclusions


def _exclusion(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name, exclusion_reason_code="collinear_with_included_confounder")


def test_exclusion_of_a_variable_outside_the_roster_removes_nothing() -> None:
    roster = ["age", "sex", "baseline_severity"]
    assert bound_roster_after_menu_exclusions(roster, [_exclusion("peak_score")]) == roster


def test_exclusion_of_an_offered_candidate_is_removed_in_order() -> None:
    roster = ["age", "sex", "baseline_severity"]
    assert bound_roster_after_menu_exclusions(
        roster, [_exclusion("sex"), _exclusion("peak_score")]
    ) == ["age", "baseline_severity"]
