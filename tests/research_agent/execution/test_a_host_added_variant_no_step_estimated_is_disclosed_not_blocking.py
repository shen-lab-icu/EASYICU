"""A host-added robustness variant that no step estimated is disclosed, not a run failure.

The primary analysis is valid; the host menu added a cohort variant on its own;
nothing carried it out.  The panel records ``host_variant_not_executable`` for
it (a Limitations item) instead of an unexecuted-hole error.  A researcher's own
requested variant, or a run whose primary was not estimated, keeps the error.
"""

from __future__ import annotations

from easyicu.research_agent.robustness.panel import (
    RobustnessPanel,
    RobustnessPanelRow,
    disclose_unestimated_host_variants,
    not_estimable_locked_specs,
    unexecuted_locked_spec_ids,
)

IDENTITY = dict(effect_scale="odds_ratio", estimand_id="e", contrast_id="c", effect_unit="u")


def _row(spec_id, estimate=None, *, axis="cohort", converged=False):
    low = None if estimate is None else estimate * 0.8
    high = None if estimate is None else estimate * 1.25
    return RobustnessPanelRow(
        spec_id=spec_id, axis=axis, n=100, point_estimate=estimate, ci_low=low, ci_high=high,
        se=None if estimate is None else 0.1, evidence_id=f"ev_{spec_id}",
        converged=converged, independent_variant=True, **IDENTITY,
    )


def _panel(*variants, primary_estimate=1.5):
    primary = _row("primary", primary_estimate, axis="primary", converged=primary_estimate is not None)
    return RobustnessPanel.from_rows([primary, *variants])


def test_an_unestimated_host_variant_becomes_a_disclosed_limitation():
    panel = _panel(_row("host_exclude_stays_under_24h"))
    assert unexecuted_locked_spec_ids(panel) == ["host_exclude_stays_under_24h"]

    disclosed = disclose_unestimated_host_variants(panel, host_variant_ids=["host_exclude_stays_under_24h"])

    assert unexecuted_locked_spec_ids(disclosed) == []
    assert not_estimable_locked_specs(disclosed) == [
        ("host_exclude_stays_under_24h", "host_variant_not_executable")
    ]


def test_a_variant_the_researcher_asked_for_stays_an_unexecuted_hole():
    panel = _panel(_row("researcher_cohort_variant"))

    disclosed = disclose_unestimated_host_variants(panel, host_variant_ids=[])

    assert unexecuted_locked_spec_ids(disclosed) == ["researcher_cohort_variant"]


def test_nothing_is_excused_when_the_primary_was_not_estimated():
    panel = _panel(_row("host_exclude_stays_under_24h"), primary_estimate=None)

    disclosed = disclose_unestimated_host_variants(panel, host_variant_ids=["host_exclude_stays_under_24h"])

    assert unexecuted_locked_spec_ids(disclosed) == ["host_exclude_stays_under_24h"]


def test_an_estimated_variant_is_left_as_its_result():
    panel = _panel(_row("host_exclude_stays_under_24h", 1.3, converged=True))

    disclosed = disclose_unestimated_host_variants(panel, host_variant_ids=["host_exclude_stays_under_24h"])

    assert disclosed is panel
