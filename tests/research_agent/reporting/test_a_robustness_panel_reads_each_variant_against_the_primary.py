"""Each independent variant is placed in one of three fixed tiers (0.1.5 P0, slice D)."""

from __future__ import annotations

from easyicu.research_agent.reporting.robustness_consistency import robustness_consistency
from easyicu.research_agent.robustness.panel import RobustnessPanel, RobustnessPanelRow

IDENTITY = dict(effect_scale="odds_ratio", estimand_id="e", contrast_id="c", effect_unit="u")


def _row(spec_id, estimate, low, high, *, axis="cohort", independent=True, converged=True):
    return RobustnessPanelRow(
        spec_id=spec_id, axis=axis, n=100, point_estimate=estimate, ci_low=low, ci_high=high,
        se=0.1, evidence_id=f"ev_{spec_id}", converged=converged, independent_variant=independent,
        **IDENTITY,
    )


def _panel(*variants, primary=(1.5, 1.2, 1.9)):
    return RobustnessPanel.from_rows([_row("primary", *primary, axis="primary"), *variants])


def test_each_variant_lands_in_the_tier_its_estimate_decides():
    report = robustness_consistency(_panel(
        _row("inside", 1.4, 1.1, 1.8),
        _row("outside", 2.4, 1.9, 3.0),
        _row("opposite", 0.8, 0.6, 1.1),
    ))

    tiers = {item.spec_id: item.tier for item in report.variants}
    assert tiers == {
        "inside": "direction_and_magnitude_consistent",
        "outside": "direction_consistent_magnitude_differs",
        "opposite": "direction_opposite",
    }
    assert report.primary_ci_includes_null is False
    assert [item.ci_includes_null for item in report.variants] == [False, False, True]


def test_a_difference_scale_uses_zero_as_the_null():
    rows = [_row("diff", -0.1, -0.5, 0.2), _row("pos", 0.6, 0.3, 0.9)]
    panel = RobustnessPanel.from_rows([
        RobustnessPanelRow(spec_id="primary", axis="primary", n=100, point_estimate=0.3, ci_low=0.1,
                           ci_high=0.5, se=0.1, evidence_id="p", converged=True,
                           effect_scale="risk_difference", estimand_id="e", contrast_id="c", effect_unit="u"),
        *[RobustnessPanelRow(**{**row.__dict__, "effect_scale": "risk_difference"}) for row in rows],
    ])

    tiers = {item.spec_id: item.tier for item in robustness_consistency(panel).variants}

    assert tiers == {"diff": "direction_opposite", "pos": "direction_consistent_magnitude_differs"}


def test_a_variant_without_an_estimate_is_listed_never_dropped():
    report = robustness_consistency(_panel(
        _row("good", 1.4, 1.1, 1.8), _row("failed", None, None, None, converged=False),
    ))

    assert report.not_estimated == ("failed",)
    assert "could not be estimated" in report.text_en
    assert "无法估计" in report.text_zh


def test_a_restatement_of_the_primary_is_not_counted_as_support():
    report = robustness_consistency(_panel(
        _row("same", 1.5, 1.2, 1.9, independent=False), _row("real", 1.3, 1.0, 1.7),
    ))

    assert report.restatements == ("same",)
    assert [item.spec_id for item in report.variants] == ["real"]


def test_inconsistent_variants_are_stated_not_hidden():
    report = robustness_consistency(_panel(_row("a", 0.7, 0.5, 0.9), _row("b", 0.8, 0.6, 1.1)))

    assert report.count("direction_opposite") == 2
    assert "2 were on the other side" in report.text_en


def test_variants_on_another_scale_are_not_summarised():
    other = _row("other", 1.4, 1.1, 1.8)
    other = RobustnessPanelRow(**{**other.__dict__, "effect_scale": "risk_ratio"})

    report = robustness_consistency(_panel(other))

    assert not report.comparable and report.variants == ()


def test_the_writer_digest_states_every_variant_including_the_inconsistent_one():
    from easyicu.research_agent.reporting.robustness_consistency import writer_lines

    lines = writer_lines(robustness_consistency(_panel(
        _row("agrees", 1.4, 1.1, 1.8), _row("disagrees", 0.8, 0.6, 1.1),
    )))
    text = "\n".join(lines)

    assert "for EVERY independent variant" in text
    assert "spec_id=agrees is consistent with the primary analysis in direction and magnitude" in text
    assert "spec_id=disagrees is not consistent in direction" in text
    assert not any(number in text for number in ("1.4", "0.8", "1.1", "0.6"))  # estimates stay behind citations


def test_the_writer_gets_no_consistency_lines_without_a_comparable_variant():
    from easyicu.research_agent.reporting.robustness_consistency import writer_lines

    assert writer_lines(robustness_consistency(_panel())) == []
