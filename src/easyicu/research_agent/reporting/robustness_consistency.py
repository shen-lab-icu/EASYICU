"""How each independent sensitivity variant compares with the primary analysis.

A fixed three-way reading (supervisor ruling S1870), with no P value and no
choice among variants:

* ``direction_and_magnitude_consistent``: the variant's point estimate is on
  the same side of the null as the primary's and inside the primary's 95% CI;
* ``direction_consistent_magnitude_differs``: same side, outside that CI;
* ``direction_opposite``: on the other side of the null, or exactly at it.

Dependency note (module graph): this module imports
``execution.runners.effect_scale`` only for the no-effect value of a declared
effect scale (1 for ratios, 0 for differences).  It is the one edge from
``reporting`` into ``execution``, accepted for 0.1.5; the pure helper moves to
``contracts`` in 0.1.6 and an architecture test then forbids the edge.

Every independent, estimated variant is placed in one tier; a variant that
could not be estimated and a restatement of the primary are listed and never
counted as support.  Whether an interval includes the null is reported
separately for the primary and for each variant.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal, Mapping, Optional, Sequence

import pandas as pd

from ..contracts.effect_scale import describe_effect_scale
from ..figures.robustness import independent_sensitivity_rows
from ..robustness.panel import RobustnessPanel, RobustnessPanelRow, row_was_estimated

SENSITIVITY_COUNT_FIELD = "independent_sensitivity_variant_count"
SENSITIVITY_COUNT_UNAVAILABLE = (
    "The independent sensitivity count is unavailable because a registered row lacks an axis."
)
SENSITIVITY_COUNT_PHRASE = re.compile(
    r"(?<![\w.,+-])(?P<value>\d+)(?=\s+independent sensitivity variants?\b)", re.I,
)


_SENSITIVITY_COUNT_WORDS = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(20), strict=True,
))
_SENSITIVITY_COUNT_WORDS.update(zip(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10), strict=True,
))
_SMALL_COUNT_WORDS = "|".join(word for word, value in _SENSITIVITY_COUNT_WORDS.items() if value < 20)
_TENS_COUNT_WORDS = "|".join(word for word, value in _SENSITIVITY_COUNT_WORDS.items() if value >= 20)
_UNIT_COUNT_WORDS = "|".join(word for word, value in _SENSITIVITY_COUNT_WORDS.items() if 0 < value < 10)
_COUNT_PATTERN = (
    rf"\d+(?:,\d{{3}})*|{_SMALL_COUNT_WORDS}|"
    rf"(?:{_TENS_COUNT_WORDS})(?:[- ](?:{_UNIT_COUNT_WORDS}))?"
)
SENSITIVITY_COUNT_MENTION = re.compile(
    r"(?<![\w.,+-])(?<!figure )(?<!table )"
    rf"(?P<count>{_COUNT_PATTERN})"
    r"\s+(?:(?:(?:independent|pre[- ]?specified|registered|planned|specified)\s+)*"
    r"(?:sensitivity|robustness)\s+(?:analys(?:is|es)|variants?|specifications?)"
    r"|independent\s+variants?)\b",
    re.IGNORECASE,
)
_DESIGN_VERB = r"pre[- ]?specified|performed|conducted|planned|registered"
_TOTAL_BEFORE = re.compile(
    r"\b(?:a total of|in total|all|"
    rf"(?:we|(?:the )?investigators)\s+(?:{_DESIGN_VERB})|"
    r"(?:grid|panel|analysis plan)\s+(?:included|comprised|contained|consisted of))\s*$",
    re.IGNORECASE,
)
_DISPLAY_BEFORE = re.compile(
    r"\b(?:figure|table)\s+\w+\s+(?:show|display|present|report|summariz)(?:s|ed|es)?\s*$",
    re.IGNORECASE,
)
_TOTAL_AFTER = re.compile(
    rf"\s*(?:,\s*)?in total\b|\s+(?:was|were)\s+(?:{_DESIGN_VERB})\b"
    r"(?!\s+(?:for|on|within|among|only)\b)",
    re.IGNORECASE,
)
_SUBSET_QUALIFIER = re.compile(r"\s+(?:excluding|restricted to|that|which)\b", re.IGNORECASE)
_OF_PREFIX = re.compile(r"\bof\s*$", re.IGNORECASE)
_PARTITIVE_SUBSET = re.compile(rf"\s*,\s*(?:only\s+)?(?P<count>{_COUNT_PATTERN})(?=\s+[a-z])", re.IGNORECASE)


@dataclass(frozen=True)
class _SensitivityCount:
    value: int
    start: int
    end: int
    is_grid_total: bool


def _sensitivity_count_value(raw: str) -> int:
    raw = raw.casefold().replace(",", "")
    if raw.isdecimal():
        return int(raw)
    return sum(_SENSITIVITY_COUNT_WORDS[word] for word in raw.replace("-", " ").split())


def sensitivity_sentence_counts(
    sentence: str, *, registered_totals: Sequence[float] = (),
) -> tuple[_SensitivityCount, ...]:
    """Classify counts within a sentence, keeping the scope of a partitive clause."""
    matches = list(SENSITIVITY_COUNT_MENTION.finditer(sentence))
    if not matches:
        return ()
    counts = []
    partitive = False
    for index, match in enumerate(matches):
        start, end = match.span()
        value = _sensitivity_count_value(match["count"])
        before, after = sentence[:start], sentence[end:]
        if not partitive and _OF_PREFIX.search(before) and (subset := _PARTITIVE_SUBSET.match(after)):
            subset_value = _sensitivity_count_value(subset["count"])
            # Rebinding the canonical phrase must still detect an oversized subset.
            canonical = SENSITIVITY_COUNT_PHRASE.match(match[0])
            if subset_value < value or (canonical and value in registered_totals):
                partitive = True
                counts.append(_SensitivityCount(value, start, end, True))
                subset_start = end + subset.start("count")
                if index + 1 == len(matches) or matches[index + 1].start() != subset_start:
                    counts.append(_SensitivityCount(subset_value, subset_start, end + subset.end("count"), False))
                continue
        is_display_total = (
            re.search(r"\bindependent\b", match[0], re.I) is not None
            and _DISPLAY_BEFORE.search(before) is not None
            and (not registered_totals or value >= max(registered_totals))
        )
        is_grid_total = not partitive and not _SUBSET_QUALIFIER.match(after) and (
            is_display_total or _TOTAL_BEFORE.search(before) is not None or _TOTAL_AFTER.match(after) is not None
        )
        counts.append(_SensitivityCount(value, start, end, is_grid_total))
    return tuple(counts)


def independent_registered_rows(rows: Sequence[Mapping]) -> tuple[Mapping, ...]:
    """Read independence flags before reducing displays of the same fitted model."""
    roles = pd.DataFrame.from_records(rows, columns=["axis", "independent_variant"])
    seen = set()
    independent = []
    for row, keep in zip(rows, independent_sensitivity_rows(roles), strict=True):
        if not keep:
            continue
        model = row.get("model_id")
        if isinstance(model, str) and model.strip():
            if model in seen:
                continue
            seen.add(model)
        independent.append(row)
    return tuple(independent)


def independent_panel_rows(panel: RobustnessPanel) -> tuple[RobustnessPanelRow, ...] | None:
    if panel.n_variants is None:
        return None
    rows = tuple(row for row in panel.rows if row.spec_id != panel.primary_spec_id)
    roles = pd.DataFrame({"axis": [row.axis for row in rows],
                          "independent_variant": [row.independent_variant for row in rows]})
    return tuple(row for row, keep in zip(rows, independent_sensitivity_rows(roles), strict=True) if keep)


Tier = Literal[
    "direction_and_magnitude_consistent",
    "direction_consistent_magnitude_differs",
    "direction_opposite",
]
TIERS: tuple[Tier, ...] = (
    "direction_and_magnitude_consistent",
    "direction_consistent_magnitude_differs",
    "direction_opposite",
)


@dataclass(frozen=True)
class VariantConsistency:
    spec_id: str
    axis: str
    tier: Tier
    ci_includes_null: bool


@dataclass(frozen=True)
class ConsistencyReport:
    comparable: bool
    null_value: Optional[float]
    primary_ci_includes_null: Optional[bool]
    variants: tuple[VariantConsistency, ...]
    #: Locked variants with no estimate, and the variants that restate the primary.
    not_estimated: tuple[str, ...]
    restatements: tuple[str, ...]
    independent_count: int | None

    def count(self, tier: Tier) -> int:
        return sum(1 for item in self.variants if item.tier == tier)

    @property
    def text_en(self) -> str:
        total = self.independent_count
        if total is None:
            return SENSITIVITY_COUNT_UNAVAILABLE
        noun = "variant" if total == 1 else "variants"
        overview = f"The grid included {total} independent sensitivity {noun}. " if total else ""
        if not self.comparable:
            return (
                overview + "The sensitivity analyses are not on one common effect scale with the "
                "primary analysis, so their agreement with it is not summarised."
            )
        n = len(self.variants)
        if n == 0:
            return overview + "No independent sensitivity analysis produced an estimate."
        parts = [
            overview + f"Of {n} estimated {'variant' if n == 1 else 'variants'}, "
            f"{self.count('direction_and_magnitude_consistent')} had a point estimate on the "
            "same side of the null as the primary analysis and inside its 95% confidence "
            f"interval, {self.count('direction_consistent_magnitude_differs')} were on the same "
            "side but outside that interval, and "
            f"{self.count('direction_opposite')} were on the other side of the null or at it."
        ]
        crossing = sum(1 for item in self.variants if item.ci_includes_null)
        parts.append(
            f"The primary 95% confidence interval {'includes' if self.primary_ci_includes_null else 'excludes'} "
            f"the null value; {crossing} of {n} variant intervals include it."
        )
        if self.not_estimated:
            parts.append(
                f"{len(self.not_estimated)} specified sensitivity "
                f"{'analysis' if len(self.not_estimated) == 1 else 'analyses'} could not be estimated."
            )
        return " ".join(parts)

    @property
    def text_zh(self) -> str:
        total = self.independent_count
        if total is None:
            return "登记结果中有一行缺少分析维度，无法确定独立敏感性分析的数量。"
        overview = f"分析网格包括 {total} 项独立敏感性分析。" if total else ""
        if not self.comparable:
            return overview + "敏感性分析与主分析不在同一效应尺度上，因此不汇总它们与主分析的一致程度。"
        n = len(self.variants)
        if n == 0:
            return overview + "没有任何独立的敏感性分析得到估计值。"
        crossing = sum(1 for item in self.variants if item.ci_includes_null)
        text = (
            overview + f"{n} 项得到估计值的分析中，{self.count('direction_and_magnitude_consistent')} 项的点估计与主分析"
            f"位于无效值的同一侧且落在主分析 95% 置信区间内，{self.count('direction_consistent_magnitude_differs')} 项"
            f"方向一致但落在该区间外，{self.count('direction_opposite')} 项位于无效值另一侧或恰在无效值上。"
            f"主分析的 95% 置信区间{'包含' if self.primary_ci_includes_null else '不包含'}无效值；"
            f"{n} 项变体中有 {crossing} 项的区间包含无效值。"
        )
        if self.not_estimated:
            text += f"另有 {len(self.not_estimated)} 项预先设定的敏感性分析无法估计。"
        return text


def _estimated(row: RobustnessPanelRow) -> bool:
    return (
        row_was_estimated(row)
        and row.converged
        and all(
            value is not None and math.isfinite(float(value))
            for value in (row.point_estimate, row.ci_low, row.ci_high)
        )
    )


def _includes(low: float, high: float, value: float) -> bool:
    return min(low, high) <= value <= max(low, high)


def classify_variant(
    primary: RobustnessPanelRow, variant: RobustnessPanelRow, *, null_value: float
) -> Tier:
    """Place one estimated variant in its tier, by the primary's estimate and interval."""

    p, v = float(primary.point_estimate), float(variant.point_estimate)
    same_side = (p - null_value) * (v - null_value) > 0
    if not same_side:
        return "direction_opposite"
    if _includes(float(primary.ci_low), float(primary.ci_high), v):
        return "direction_and_magnitude_consistent"
    return "direction_consistent_magnitude_differs"


def robustness_consistency(panel: RobustnessPanel) -> ConsistencyReport:
    """Read the whole panel; no variant is dropped for its direction."""

    candidates = independent_panel_rows(panel)
    if candidates is None:
        return ConsistencyReport(False, None, None, (), (), (), None)
    primary = next((row for row in panel.rows if row.spec_id == panel.primary_spec_id), None)
    others = [row for row in panel.rows if row.spec_id != panel.primary_spec_id and row.axis != "primary"]
    restatements = tuple(row.spec_id for row in others if not row.independent_variant)
    not_estimated = tuple(row.spec_id for row in candidates if not _estimated(row))
    estimated = [row for row in candidates if _estimated(row)]
    if primary is None or not _estimated(primary):
        return ConsistencyReport(False, None, None, (), not_estimated, restatements, len(candidates))
    identities = {
        (row.effect_scale, row.estimand_id, row.contrast_id, row.effect_unit)
        for row in (primary, *estimated)
    }
    scale = describe_effect_scale(primary.effect_scale)
    if not scale.recognised or len(identities) != 1 or not all(next(iter(identities))):
        return ConsistencyReport(False, None, None, (), not_estimated, restatements, len(candidates))
    null = float(scale.null_value)
    variants = tuple(
        VariantConsistency(
            spec_id=row.spec_id,
            axis=row.axis,
            tier=classify_variant(primary, row, null_value=null),
            ci_includes_null=_includes(float(row.ci_low), float(row.ci_high), null),
        )
        for row in estimated
    )
    return ConsistencyReport(
        True, null,
        _includes(float(primary.ci_low), float(primary.ci_high), null),
        variants, not_estimated, restatements, len(candidates),
    )


_TIER_WORDS = {
    "direction_and_magnitude_consistent": (
        "consistent with the primary analysis in direction and magnitude (same side "
        "of the null, point estimate inside the primary 95% confidence interval)"
    ),
    "direction_consistent_magnitude_differs": (
        "consistent in direction but different in magnitude (same side of the null, "
        "point estimate outside the primary 95% confidence interval)"
    ),
    "direction_opposite": (
        "not consistent in direction (on the other side of the null, or at it)"
    ),
}


def writer_lines(report: ConsistencyReport) -> list[str]:
    """Digest lines that make the Writer state every variant's agreement.

    Words only, no new numbers: each variant's own numbers stay behind its
    evidence citation.  The lines carry the rule that no variant may be left out.
    """

    if not report.comparable or not report.variants:
        return []
    lines = [
        "consistency with the primary (fixed rule, no P value): state this for EVERY "
        "independent variant below, including any that is not consistent; never "
        "report only the variants that agree with the primary."
    ]
    for item in report.variants:
        lines.append(
            f"consistency: spec_id={item.spec_id} is {_TIER_WORDS[item.tier]}; "
            f"its 95% confidence interval {'includes' if item.ci_includes_null else 'excludes'} the null."
        )
    lines.append(
        f"consistency: the primary 95% confidence interval "
        f"{'includes' if report.primary_ci_includes_null else 'excludes'} the null."
    )
    return lines


__all__ = [
    "ConsistencyReport",
    "TIERS",
    "VariantConsistency",
    "classify_variant",
    "robustness_consistency",
    "writer_lines",
]
