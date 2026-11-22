"""Shared small helpers for deterministic execution runners (Owner: execution).

This module shares the tiny predicates and JSON
helpers that were copy-pasted across runner modules (``_method_head``,
``_figure_product``, ``_typed_product``, ``_report_product``,
``_is_safe_figure_product_id``, ``_read_json``, ``_write_json``).  Runners
import these names (usually aliased back to their historical private spelling)
instead of redefining them, so ownership-check semantics stay identical in one
place. Product and method identity helpers are re-exported from contracts for
consumers that must not depend on execution.

Unification notes (fail-closed direction only):

* ``method_head`` uses ``casefold`` (the strictest historical spelling;
  identical to ``lower`` for ASCII method names).
* ``figure_product`` enforces the bounded ``[a-z][a-z0-9_]{0,127}`` family
  already used at the render boundary.  Runners that previously accepted
  unbounded ids now fail closed at ownership for pathological >127-char ids
  instead of later at render.
* ``typed_product_value`` keeps the generic unbounded spelling for non-figure
  kinds (``table``/``statistic``/``report`` inputs); it is the single owner.
* ``write_json`` is canonical sorted-keys UTF-8 with ``default=str`` tolerance
  (union of the historical variants).

``gates/preflight.py`` is intentionally NOT split by this change.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

from ...contracts.product_identity import FIGURE_PRODUCT_ID, figure_product, method_head

#: Canonical ``kind:product`` token shape for generic inputs.
TYPED_KEY = re.compile(r"([a-z][a-z0-9_]*):([a-z][a-z0-9_]*)")


def typed_product_value(value: Any, expected_kind: str) -> str | None:
    """Return the product id for a ``<expected_kind>:<id>`` token, else ``None``."""

    kind, separator, product = str(value or "").strip().partition(":")
    if (
        kind != expected_kind
        or not separator
        or not re.fullmatch(r"[a-z][a-z0-9_]*", product)
    ):
        return None
    return product


def report_product(step: Any) -> str | None:
    """Return the single ``report:<id>`` product a reporting step declares."""

    if len(step.expected_outputs or ()) != 1:
        return None
    match = TYPED_KEY.fullmatch(str(step.expected_outputs[0] or "").strip())
    if match is None or match.group(1) != "report":
        return None
    return match.group(2)


def is_safe_figure_product_id(value: Any) -> bool:
    """Return whether ``value`` is a safe figure product id."""

    return bool(FIGURE_PRODUCT_ID.fullmatch(str(value or "")))


def read_json_object(path: Path) -> Dict[str, Any]:
    """Read a JSON object, returning ``{}`` when unreadable or not an object."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    """Write ``value`` as sorted-keys UTF-8 JSON (``default=str`` tolerant)."""

    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, default=str),
        encoding="utf-8",
    )


_RATIO_TICK_BASES = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)


def apply_data_driven_interval_xlim(
    ax: Any,
    *,
    estimates: Sequence[float],
    lows: Sequence[float],
    highs: Sequence[float],
    multiplicative: bool,
    null_value: float | None = None,
    extra_values: Sequence[float] = (),
    pad_ratio: float = 1.15,
    linear_pad_fraction: float = 0.12,
    max_ticks: int = 5,
) -> tuple[float, float]:
    """Set data-driven forest/risk x-limits and ticks covering every mark and CI.

    No hard-coded upper or lower range is used. On multiplicative (log-ratio)
    scales, ticks are generated dynamically across decades and always include a
    clean labelled tick at or above the highest plotted interval bound (and at
    or below the lowest), plus the null reference when finite and positive.
    """

    values: list[float] = []
    for seq in (estimates, lows, highs, extra_values):
        for raw in seq:
            if raw is None:
                continue
            val = float(raw)
            if math.isfinite(val):
                values.append(val)
    if null_value is not None and math.isfinite(float(null_value)):
        if not multiplicative or float(null_value) > 0.0:
            values.append(float(null_value))
    if not values:
        raise ValueError("interval axis requires at least one finite value")

    if not multiplicative:
        raw_low = min(values)
        raw_high = max(values)
        span = max(raw_high - raw_low, 0.25)
        pad = span * max(float(linear_pad_fraction), 0.05)
        lower_limit = raw_low - pad
        upper_limit = raw_high + pad
        ax.set_xlim(lower_limit, upper_limit)
        return (lower_limit, upper_limit)

    if any(v <= 0.0 for v in values):
        raise ValueError("multiplicative ratio axis bounds must be positive")

    raw_low = min(values)
    raw_high = max(values)
    min_exp = int(math.floor(math.log10(raw_low))) - 1
    max_exp = int(math.ceil(math.log10(raw_high))) + 1
    candidates = sorted(
        {
            round(base * (10.0 ** exp), 12)
            for exp in range(min_exp, max_exp + 1)
            for base in _RATIO_TICK_BASES
            if base * (10.0 ** exp) > 0.0
        }
    )
    upper_tick = next(c for c in candidates if c >= raw_high - 1e-12)
    lower_tick = next(c for c in reversed(candidates) if c <= raw_low + 1e-12)
    lower_limit = min(raw_low / max(float(pad_ratio), 1.05), lower_tick / 1.06)
    upper_limit = max(raw_high * max(float(pad_ratio), 1.05), upper_tick * 1.06)

    in_range = [c for c in candidates if lower_limit <= c <= upper_limit]
    anchors: set[float] = {lower_tick, upper_tick}
    if null_value is not None and lower_limit <= float(null_value) <= upper_limit:
        anchors.add(float(null_value))
    pool = sorted(set(in_range) | anchors)
    limit = max(3, int(max_ticks))
    if len(pool) <= limit:
        ticks = pool
    else:
        selected = set(anchors)
        while len(selected) < limit:
            ordered = sorted(selected)
            gaps = list(zip(ordered, ordered[1:]))
            if not gaps:
                break
            gap_lo, gap_hi = max(
                gaps, key=lambda pair: math.log(pair[1]) - math.log(pair[0])
            )
            inner = [c for c in pool if gap_lo < c < gap_hi]
            if not inner:
                break
            midpoint = 0.5 * (math.log(gap_lo) + math.log(gap_hi))
            selected.add(min(inner, key=lambda c: abs(math.log(c) - midpoint)))
        ticks = sorted(selected)

    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

    def _plain_ratio(val: float, _pos: int) -> str:
        if val >= 100 or (val >= 1 and math.isclose(val, round(val), abs_tol=1e-9)):
            return f"{round(val):g}"
        return f"{val:.3g}"

    ax.set_xscale("log")
    ax.set_xlim(lower_limit, upper_limit)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(_plain_ratio))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    return (lower_limit, upper_limit)


__all__ = [
    "FIGURE_PRODUCT_ID",
    "TYPED_KEY",
    "apply_data_driven_interval_xlim",
    "figure_product",
    "is_safe_figure_product_id",
    "method_head",
    "read_json_object",
    "report_product",
    "typed_product_value",
    "write_json",
]
