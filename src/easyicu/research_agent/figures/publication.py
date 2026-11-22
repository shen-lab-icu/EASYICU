"""Publication figure contracts and export helpers.

This module is EasyICU's default Nature-compatible figure path for the
research agent. It exposes a small, auditable figure-making surface
with the pieces that matter for EasyICU:

* every figure starts from a claim and a panel-level evidence chain;
* each panel must carry a distinct role in the argument;
* SVG is the primary export so text remains editable for journals;
* PDF/PNG/TIFF exports are produced from the same matplotlib figure;
* output QA checks for missing files, tiny files and non-editable SVG.

The plotting code itself remains ordinary matplotlib. The contract is
what prevents agent-generated figures from becoming decorative
dashboards with no reviewable scientific logic.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
import re
from pathlib import Path
import zipfile
from typing import Any, Callable, Dict, Iterable, List, Literal, Mapping, NamedTuple, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..schema import ValidationFinding
from .contracts import (
    ARTICLE_DISPLAY_PURPOSE_CONFLICT,
    ArticleDisplayPolicyError,
    ArticleDisplayPolicyRequest,
    decide_article_display,
)


# v7: a step bundle is promoted by the article strategy it satisfies, and a
# surface the plan placed in the supplement never becomes the main figure.
PUBLICATION_FIGURE_SKILL_POLICY_VERSION = "publication_figure_skill_policy_v7"

# Journal minimum readable annotation/tick font size (pt) enforced by
# apply_publication_style and bounded layout redraws.
JOURNAL_MIN_ANNOTATION_FONT_PT: float = 5.5
MAX_LAYOUT_REDRAWS: int = 2


@dataclass(frozen=True, slots=True)
class FigureLayoutHint:
    """Generic spacing/sizing hint passed to figure renderers on layout redraws.

    Layout hints never alter plotted values, denominators, or statistical
    estimates — only canvas dimensions, subplot gutters (wspace/hspace),
    export margin padding, and annotation font sizing down to the journal
    minimum.
    """

    attempt: int = 1
    layout_scale: float = 1.0
    wspace_scale: float = 1.0
    hspace_scale: float = 1.0
    annotation_font_scale: float = 1.0
    min_annotation_font_pt: float = JOURNAL_MIN_ANNOTATION_FONT_PT
    pad_inches: float = 0.04

    def scaled_figsize(self, width_in: float, height_in: float) -> tuple[float, float]:
        return (
            float(width_in) * float(self.layout_scale),
            float(height_in) * float(self.layout_scale),
        )

    def scaled_wspace(self, wspace: float) -> float:
        return float(wspace) * float(self.wspace_scale)

    def scaled_hspace(self, hspace: float) -> float:
        return float(hspace) * float(self.hspace_scale)

    def scaled_font(self, base_pt: float) -> float:
        return max(
            float(base_pt) * float(self.annotation_font_scale),
            float(self.min_annotation_font_pt),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attempt": int(self.attempt),
            "layout_scale": float(self.layout_scale),
            "wspace_scale": float(self.wspace_scale),
            "hspace_scale": float(self.hspace_scale),
            "annotation_font_scale": float(self.annotation_font_scale),
            "min_annotation_font_pt": float(self.min_annotation_font_pt),
            "pad_inches": float(self.pad_inches),
        }


LAYOUT_REDRAW_HINTS: tuple[FigureLayoutHint, ...] = (
    FigureLayoutHint(
        attempt=1,
        layout_scale=1.0,
        wspace_scale=1.0,
        hspace_scale=1.0,
        annotation_font_scale=1.0,
        min_annotation_font_pt=JOURNAL_MIN_ANNOTATION_FONT_PT,
        pad_inches=0.04,
    ),
    FigureLayoutHint(
        attempt=2,
        layout_scale=1.2,
        wspace_scale=1.25,
        hspace_scale=1.25,
        annotation_font_scale=0.90,
        min_annotation_font_pt=JOURNAL_MIN_ANNOTATION_FONT_PT,
        pad_inches=0.08,
    ),
    FigureLayoutHint(
        attempt=3,
        layout_scale=1.4,
        wspace_scale=1.50,
        hspace_scale=1.50,
        annotation_font_scale=0.80,
        min_annotation_font_pt=JOURNAL_MIN_ANNOTATION_FONT_PT,
        pad_inches=0.12,
    ),
)


def layout_hint_for_attempt(attempt: int) -> FigureLayoutHint:
    """Return the bounded layout hint for 1-indexed ``attempt`` (1..3)."""

    index = max(0, min(int(attempt) - 1, len(LAYOUT_REDRAW_HINTS) - 1))
    return LAYOUT_REDRAW_HINTS[index]


def coerce_layout_hint(
    *,
    layout_hint: Optional[FigureLayoutHint] = None,
    layout_scale: float = 1.0,
) -> FigureLayoutHint:
    """Resolve an explicit ``FigureLayoutHint`` or scalar ``layout_scale``."""

    if layout_hint is not None:
        return layout_hint
    scale = float(layout_scale)
    if scale <= 1.0:
        return LAYOUT_REDRAW_HINTS[0]
    if abs(scale - 1.2) < 1e-6:
        return LAYOUT_REDRAW_HINTS[1]
    if abs(scale - 1.4) < 1e-6:
        return LAYOUT_REDRAW_HINTS[2]
    spacing = 1.0 + (scale - 1.0) * 1.25
    font_scale = max(0.75, 1.0 - (scale - 1.0) * 0.5)
    return FigureLayoutHint(
        attempt=2,
        layout_scale=scale,
        wspace_scale=spacing,
        hspace_scale=spacing,
        annotation_font_scale=font_scale,
        min_annotation_font_pt=JOURNAL_MIN_ANNOTATION_FONT_PT,
        pad_inches=min(0.16, 0.04 * scale),
    )


def supports_layout_hint(func: Any) -> Optional[str]:
    """Return the accepted hint parameter name (``'layout_hint'`` or ``'layout_scale'``), or ``None``."""

    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return None
    params = sig.parameters
    if "layout_hint" in params:
        return "layout_hint"
    if "layout_scale" in params:
        return "layout_scale"
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return "layout_hint"
    return None


def apply_layout_hint_to_figure(fig: Any, hint: Optional[FigureLayoutHint]) -> None:
    """Apply canvas, subplot-gutter, and annotation font hints to a matplotlib Figure.

    Plotted coordinates, data marks, and numeric values are never modified.
    Guarded by ``fig._easyicu_layout_hint_applied`` so renderers that already
    sized their canvas from ``hint`` are not scaled twice on save.
    """

    if hint is None:
        return
    if (
        hint.layout_scale == 1.0
        and hint.wspace_scale == 1.0
        and hint.hspace_scale == 1.0
        and hint.annotation_font_scale == 1.0
    ):
        return
    if getattr(fig, "_easyicu_layout_hint_applied", None) == hint:
        return

    if hasattr(fig, "get_size_inches") and hasattr(fig, "set_size_inches"):
        width_in, height_in = fig.get_size_inches()
        fig.set_size_inches(
            float(width_in) * float(hint.layout_scale),
            float(height_in) * float(hint.layout_scale),
            forward=True,
        )

    use_constrained = False
    if hasattr(fig, "get_constrained_layout"):
        try:
            use_constrained = bool(fig.get_constrained_layout())
        except Exception:
            use_constrained = False

    if use_constrained and hasattr(fig, "get_layout_engine"):
        engine = fig.get_layout_engine()
        if engine is not None and hasattr(engine, "get") and hasattr(engine, "set"):
            try:
                params = engine.get() or {}
                w_pad = float(params.get("w_pad", 0.04167)) * float(hint.wspace_scale)
                h_pad = float(params.get("h_pad", 0.04167)) * float(hint.hspace_scale)
                wspace = float(params.get("wspace", 0.02)) * float(hint.wspace_scale)
                hspace = float(params.get("hspace", 0.02)) * float(hint.hspace_scale)
                engine.set(w_pad=w_pad, h_pad=h_pad, wspace=wspace, hspace=hspace)
            except Exception:
                pass
    else:
        seen_gridspecs: set[int] = set()
        for axis in getattr(fig, "axes", ()):
            if not hasattr(axis, "get_subplotspec"):
                continue
            try:
                spec = axis.get_subplotspec()
                gs = spec.get_gridspec() if spec is not None else None
            except Exception:
                gs = None
            if gs is None or id(gs) in seen_gridspecs:
                continue
            seen_gridspecs.add(id(gs))
            if hasattr(gs, "update"):
                updates: Dict[str, float] = {}
                cur_wspace = getattr(gs, "wspace", None)
                cur_hspace = getattr(gs, "hspace", None)
                if cur_wspace is not None:
                    updates["wspace"] = float(cur_wspace) * float(hint.wspace_scale)
                if cur_hspace is not None:
                    updates["hspace"] = float(cur_hspace) * float(hint.hspace_scale)
                if updates:
                    try:
                        gs.update(**updates)
                    except Exception:
                        pass
        if not seen_gridspecs and hasattr(fig, "subplotpars") and hasattr(fig, "subplots_adjust"):
            try:
                pars = fig.subplotpars
                fig.subplots_adjust(
                    wspace=float(pars.wspace) * float(hint.wspace_scale),
                    hspace=float(pars.hspace) * float(hint.hspace_scale),
                )
            except Exception:
                pass

    if hint.annotation_font_scale < 1.0:
        for axis in getattr(fig, "axes", ()):
            for text in getattr(axis, "texts", ()):
                if getattr(text, "get_gid", lambda: None)() == "publication-panel-label":
                    continue
                try:
                    current_pt = float(text.get_fontsize())
                    text.set_fontsize(hint.scaled_font(current_pt))
                except Exception:
                    pass
    try:
        fig._easyicu_layout_hint_applied = hint
    except Exception:
        pass


@dataclass(frozen=True)
class FigureRedrawOutcome:
    """Final result + audit receipt from :func:`run_figure_with_layout_redraw`."""

    output: Any
    findings: List[ValidationFinding]
    receipt: Dict[str, Any]


def run_figure_with_layout_redraw(
    render_fn: Callable[..., Any],
    *,
    audit_fn: Callable[[Any], Sequence[ValidationFinding]],
    figure_id: str = "publication_figure",
    deterministic: bool = True,
    max_redraws: int = MAX_LAYOUT_REDRAWS,
    hints: Sequence[FigureLayoutHint] = LAYOUT_REDRAW_HINTS,
) -> FigureRedrawOutcome:
    """Run figure rendering and visual QA with a bounded layout-only redraw loop.

    * On a clean pass: returns after attempt 1.
    * On a DATA-class, mixed (layout + data), or unknown-code failure: stops
      immediately on attempt 1 without redrawing.
    * On a LAYOUT-only failure:
      - If ``render_fn`` declares a ``layout_hint`` or ``layout_scale``
        parameter (or ``**kwargs``), redraws up to ``max_redraws`` more times
        (default 2, i.e., 3 attempts total at 1.0x -> 1.2x -> 1.4x).
      - If ``render_fn`` does NOT support a layout hint and ``deterministic``
        is True, skips redraws to avoid pointless looping.
      - If ``render_fn`` does NOT support a layout hint and ``deterministic``
        is False, re-runs at most once with the same inputs.
    * Only the last attempt's output and findings count; every attempt's
      hint and outcome are recorded in ``receipt``.
    """

    from ..gates.visual_qa_classes import (
        classify_visual_qa_finding,
        summarize_visual_qa_findings,
    )

    hint_param = supports_layout_hint(render_fn)
    hint_supported = hint_param is not None
    bounded_max_redraws = max(0, min(int(max_redraws), MAX_LAYOUT_REDRAWS))
    hint_ladder = tuple(hints) if hints else LAYOUT_REDRAW_HINTS

    if hint_supported:
        max_attempts = 1 + bounded_max_redraws
    elif not deterministic:
        max_attempts = 2 if bounded_max_redraws >= 1 else 1
    else:
        max_attempts = 1

    attempts: List[Dict[str, Any]] = []
    redraw_skipped_reason: Optional[str] = None
    last_output: Any = None
    last_findings: List[ValidationFinding] = []
    last_summary = None

    for attempt_index in range(1, max_attempts + 1):
        hint = (
            hint_ladder[min(attempt_index - 1, len(hint_ladder) - 1)]
            if hint_supported
            else None
        )
        if hint_param == "layout_hint":
            output = render_fn(layout_hint=hint)
        elif hint_param == "layout_scale":
            output = render_fn(layout_scale=hint.layout_scale if hint is not None else 1.0)
        else:
            output = render_fn()

        attempt_findings = list(audit_fn(output))
        summary = summarize_visual_qa_findings(attempt_findings)
        layout_codes = [
            classify_visual_qa_finding(f).code for f in summary.layout_errors
        ]
        data_codes = [
            classify_visual_qa_finding(f).code for f in summary.data_errors
        ]
        attempts.append(
            {
                "attempt": attempt_index,
                "hint": hint.to_dict() if hint is not None else None,
                "hint_supported": hint_supported,
                "outcome": summary.outcome,
                "layout_error_codes": layout_codes,
                "data_error_codes": data_codes,
                "error_count": len(summary.all_errors),
                "finding_count": len(attempt_findings),
            }
        )
        last_output = output
        last_findings = attempt_findings
        last_summary = summary

        if summary.outcome == "passed":
            break
        if summary.outcome in {"data_failed", "mixed_failed"}:
            redraw_skipped_reason = "data_class_failure"
            break
        # layout_failed
        if not hint_supported and deterministic:
            redraw_skipped_reason = "deterministic_renderer_no_layout_hint"
            break

    final_outcome = last_summary.outcome if last_summary is not None else "passed"
    receipt: Dict[str, Any] = {
        "schema_version": "easyicu.figure_visual_qa_receipt/1",
        "figure_id": str(figure_id),
        "attempt_count": len(attempts),
        "redraw_count": max(0, len(attempts) - 1),
        "max_redraws": bounded_max_redraws,
        "hint_supported": hint_supported,
        "deterministic": bool(deterministic),
        "redraw_skipped_reason": redraw_skipped_reason,
        "final_outcome": final_outcome,
        "passed": final_outcome == "passed",
        "layout_only_failure": final_outcome == "layout_failed",
        "attempts": attempts,
        "final_findings": [f.model_dump(mode="json") for f in last_findings],
    }
    return FigureRedrawOutcome(
        output=last_output,
        findings=last_findings,
        receipt=receipt,
    )


_RATIO_TICK_CANDIDATES = (
    0.1,
    0.125,
    0.2,
    0.25,
    0.33,
    0.5,
    0.67,
    0.8,
    0.9,
    1.0,
    1.1,
    1.25,
    1.5,
    2.0,
    2.5,
    3.0,
    4.0,
    5.0,
    8.0,
    10.0,
    20.0,
    50.0,
)


def configure_ratio_axis(
    axis: Any,
    *,
    lows: Sequence[float],
    highs: Sequence[float],
    null_value: float | None = 1.0,
) -> list[float]:
    """Configure a readable log-ratio axis and return its labelled ticks.

    Matplotlib's default log formatter expands clinically narrow ranges into
    overlapping scientific notation such as ``9 x 10^-1``. This shared figure
    owner instead labels a small set of plain, round multipliers and suppresses
    minor labels. The function deliberately refuses non-positive intervals.
    """

    finite_lows = [float(value) for value in lows]
    finite_highs = [float(value) for value in highs]
    if not finite_lows or not finite_highs or len(finite_lows) != len(finite_highs):
        raise ValueError("ratio axis requires paired lower and upper bounds")
    if any(value <= 0 for value in [*finite_lows, *finite_highs]):
        raise ValueError("ratio axis bounds must be positive")
    span_values = [*finite_lows, *finite_highs]
    if null_value is not None:
        if null_value <= 0:
            raise ValueError("ratio axis null must be positive")
        span_values.append(float(null_value))
    span_low = min(span_values)
    span_high = max(span_values)
    ticks = [
        value
        for value in _RATIO_TICK_CANDIDATES
        if span_low * 0.97 <= value <= span_high * 1.03
    ]
    if null_value is not None and float(null_value) not in ticks:
        ticks.append(float(null_value))
    if len(ticks) < 2:
        ticks = [round(span_low, 2), round(span_high, 2)]
    ticks = sorted(set(ticks))
    if len(ticks) > 4:
        selected = {ticks[0], ticks[-1]}
        if null_value is not None:
            selected.add(float(null_value))
        while len(selected) < 4:
            ordered = sorted(selected)
            gaps = list(zip(ordered, ordered[1:]))
            gap_low, gap_high = max(
                gaps,
                key=lambda bounds: math.log(bounds[1]) - math.log(bounds[0]),
            )
            candidates = [
                value for value in ticks if gap_low < value < gap_high
            ]
            if not candidates:
                break
            midpoint = (math.log(gap_low) + math.log(gap_high)) / 2.0
            selected.add(
                min(candidates, key=lambda value: abs(math.log(value) - midpoint))
            )
        ticks = sorted(selected)

    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    def plain_number(value: float, _position: int) -> str:
        return f"{value:.2f}".rstrip("0").rstrip(".") or "0"

    axis.set_xscale("log")
    axis.xaxis.set_major_locator(FixedLocator(ticks))
    axis.xaxis.set_major_formatter(FuncFormatter(plain_number))
    axis.xaxis.set_minor_locator(FixedLocator([]))
    axis.xaxis.set_minor_formatter(NullFormatter())
    return ticks


def exposure_distribution_bin_edges(
    values: Sequence[float], *, grid: Sequence[float],
) -> list[float]:
    """Choose display bins from recorded resolution, without moving the curve.

    Accept an observed spacing only if every distinct value aligns with it.
    Missing lattice levels can make the smallest observed gap a multiple of
    the step, so also try its subdivisions down to the narrowest existing
    bin. Finer, unobserved steps cannot cause structurally empty grid bins;
    inferring them would also rebin decimal-rounded continuous samples.
    A directly observed step is eligible at any resolution. Real gaps in
    observations remain visible; unresolved data retain the midpoint bins.
    """

    import numpy as np

    grid = np.asarray(grid, dtype=float)
    observed = np.unique(np.asarray(values, dtype=float))
    legacy_edges = np.concatenate(([grid[0]], (grid[:-1] + grid[1:]) / 2.0, [grid[-1]]))
    if len(observed) == 1:
        return [float(grid[0]), float(grid[-1])]
    smallest_gap = float(np.min(np.diff(observed)))
    max_divisor = max(1, math.floor(smallest_gap / np.min(np.diff(legacy_edges))))
    for divisor in range(1, max_divisor + 1):
        step = smallest_gap / divisor
        positions = (observed - observed[0]) / step
        if np.allclose(positions, np.round(positions), rtol=0.0, atol=1e-7):
            break
    else:
        return legacy_edges.tolist()
    levels = int(round(float(positions[-1]))) + 1
    multiple = math.ceil(levels / len(grid))
    bin_count = math.ceil(levels / multiple)
    edges = observed[0] - step / 2.0 + np.arange(bin_count + 1) * multiple * step
    return edges.tolist()


FigureArchetype = Literal[
    "quantitative_grid",
    "schematic_led_composite",
    "image_plate_plus_quant",
    "asymmetric_mixed_modality",
]

ExportFormat = Literal["svg", "pdf", "png", "tiff", "pptx"]

PanelRole = Literal[
    "overview",
    "deviation",
    "relationship",
    "validation",
    "robustness",
    "mechanism",
    "audit",
    "workflow",
    "cohort_accounting",
    "baseline_context",
    "data_quality",
    "descriptive_result",
    "primary_estimand",
    "heterogeneity",
    "model_performance",
    "calibration",
    "clinical_utility",
    "explainability",
    "temporal_absolute_risk",
    "survival_effect",
    "diagnostics",
    "phenotype_structure",
    "phenotype_profile",
    "stability",
    "downstream_characterization",
    "causal_protocol",
    "balance_positivity",
    "causal_contrast",
    "distribution",
    "transportability",
    "supplementary_provenance",
]


class PanelSpec(BaseModel):
    """A single panel's job in a publication figure."""

    model_config = ConfigDict(extra="forbid")

    panel_id: str = Field(..., description="Stable panel label, e.g. 'a' or 'b'.")
    title: str = Field(..., description="Short panel title.")
    role: PanelRole = Field(..., description="Panel's unique role in the evidence chain.")
    claim: str = Field(..., description="One sentence this panel supports.")
    evidence_ids: List[str] = Field(
        default_factory=list,
        description="EvidenceStore ids or aliases used to draw this panel.",
    )
    review_risk: Optional[str] = Field(
        default=None,
        description="What a reviewer might challenge about this panel.",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Compatibility bucket for legacy/generated extra panel fields.",
    )

    @model_validator(mode="before")
    @classmethod
    def _normalise_legacy_panel_fields(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        raw = dict(data)
        if "panel_id" not in raw and "panel" in raw:
            raw["panel_id"] = raw.pop("panel")
        if "evidence_ids" not in raw and "source_evidence" in raw:
            source = raw.pop("source_evidence")
            if isinstance(source, (list, tuple)):
                raw["evidence_ids"] = [str(item) for item in source]
            elif source in (None, ""):
                raw["evidence_ids"] = []
            else:
                raw["evidence_ids"] = [str(source)]
        raw["role"] = _canonical_panel_role(raw.get("role"), 0, raw)
        allowed = set(cls.model_fields)
        metadata = dict(raw.get("metadata") or {})
        for key in list(raw):
            if key not in allowed:
                metadata[key] = raw.pop(key)
        if metadata:
            raw["metadata"] = metadata
        return raw

    @field_validator("panel_id")
    @classmethod
    def _panel_id_nonempty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("panel_id must be non-empty")
        return value


class FigureContract(BaseModel):
    """Claim-first specification for a manuscript figure."""

    model_config = ConfigDict(extra="forbid")

    figure_id: str = Field(..., description="Stable figure id, e.g. 'Figure2'.")
    core_claim: str = Field(..., description="The one-sentence claim the figure defends.")
    archetype: FigureArchetype = "asymmetric_mixed_modality"
    panels: List[PanelSpec] = Field(default_factory=list)
    export_formats: List[ExportFormat] = Field(
        default_factory=lambda: ["svg", "pdf", "png", "tiff"],
    )
    width_mm: float = Field(default=183.0, gt=0)
    height_mm: float = Field(default=120.0, gt=0)
    source_data: List[str] = Field(default_factory=list)
    statistics_note: Optional[str] = None
    image_integrity_note: Optional[str] = None
    reader_caption: Optional[str] = Field(
        default=None, min_length=1, max_length=4000,
        exclude_if=lambda value: value is None,
        description="Source-bound plain-text legend, including panel marks and statistical limits.",
    )

    @field_validator("reader_caption")
    @classmethod
    def _reader_caption_plain_text(cls, value: Optional[str]) -> Optional[str]:
        if value is not None:
            value = value.strip()
            if not value or any(ord(character) < 32 for character in value):
                raise ValueError("reader_caption must be nonempty plain text without control characters")
        return value

    @model_validator(mode="before")
    @classmethod
    def _normalise_legacy_contract_fields(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        raw = dict(data)
        source_data = raw.get("source_data")
        if source_data is not None and not isinstance(source_data, (list, tuple)):
            raw["source_data"] = [str(source_data)]
        elif isinstance(source_data, (list, tuple)):
            raw["source_data"] = [str(item) for item in source_data]
        return raw

    @model_validator(mode="after")
    def _validate_panels(self) -> "FigureContract":
        panel_ids = [p.panel_id for p in self.panels]
        if len(panel_ids) != len(set(panel_ids)):
            raise ValueError("panel_id values must be unique within a figure")
        if len(self.export_formats) != len(set(self.export_formats)):
            raise ValueError("export_formats must not contain duplicates")
        return self

    def evidence_chain(self) -> Dict[str, List[str]]:
        """Return panel_id -> evidence ids for provenance rendering."""
        self._coerce_runtime_panels()
        return {p.panel_id: list(p.evidence_ids) for p in self.panels}

    # Compatibility helpers for agent-generated code that still uses a
    # light dict-like API on top of the Pydantic model.
    def _coerce_runtime_panels(self) -> None:
        self.panels = _normalise_panels(self.panels)

    def __getitem__(self, key: str) -> Any:
        if key in self.model_fields:
            return getattr(self, key)
        raise KeyError(key)

    def __setitem__(self, key: str, value: Any) -> None:
        if key not in self.model_fields:
            raise KeyError(key)
        if key == "panels":
            value = _normalise_panels(value)
        setattr(self, key, value)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.model_fields

    def to_dict(self) -> Dict[str, Any]:
        self._coerce_runtime_panels()
        return self.model_dump()

    def to_json(self, *, indent: int = 2) -> str:
        self._coerce_runtime_panels()
        return self.model_dump_json(indent=indent)


PALETTE_CLINICAL: Dict[str, str] = {
    "baseline": "#1F2328",
    "blue": "#0F4D92",
    "blue_soft": "#B4C0E4",
    "teal": "#42949E",
    # Every series colour carries a soft twin, because the figure rule the
    # Coder is told is "take fills from the _soft keys". Two soft entries out
    # of four series colours made that rule a trap: a generated four-panel
    # article figure followed it literally and died with
    # ``KeyError: 'orange_soft'`` at 1.7 s, which failed the step closed and
    # suppressed every deterministic renderer behind it (measured 2026-09-12).
    "teal_soft": "#C7DFE1",
    "orange": "#E28E2C",
    "orange_soft": "#F7DFC0",
    "red": "#B64342",
    "red_soft": "#F6CFCB",
    # Cool greys sit with the blue accent; ``neutral`` is also the colour of
    # a reference or absent group, so it stays mid-grey rather than faint.
    "neutral": "#8C929B",
    "neutral_light": "#E2E5E9",
    "band": "#EEF1F4",
    # Text and structure. Values and titles use ``baseline``; axis labels and
    # reference notes ``ink_2``; ticks, counts and secondary notes ``ink_3``;
    # spines and tick marks ``rule``; the empty part of a bar ``track``.
    "ink_2": "#4A4F57",
    "ink_3": "#6E747D",
    "rule": "#B9BEC6",
    "track": "#EEF0F3",
}

#: The colours a series may be drawn in. A fill twin is required for each.
SERIES_PALETTE_COLOURS: tuple[str, ...] = ("blue", "orange", "teal", "red")


class PublicationPalette(Dict[str, str]):
    """Palette whose unknown key names the choices it was rejecting.

    A bare ``KeyError: 'x'`` in a sandbox log tells the Coder only that
    something was wrong, so it guesses again; the key list is host-authored and
    costs nothing to show.
    """

    def __missing__(self, key: str) -> str:
        raise KeyError(
            f"{key!r} is not a publication palette key; use one of: "
            + ", ".join(sorted(self))
        )


def _normalise_statistics_note(
    note: Optional[str | Sequence[str]],
) -> Optional[str]:
    if note is None:
        return None
    if isinstance(note, str):
        text = note.strip()
        return text or None
    lines = [str(item).strip() for item in note if str(item).strip()]
    return "\n".join(lines) if lines else None


def _infer_panel_role(panel: Mapping[str, Any], index: int) -> PanelRole:
    title = str(panel.get("title", "")).lower()
    claim = str(panel.get("claim", "")).lower()
    joined = f"{title} {claim}"
    if any(token in joined for token in ("missing", "audit", "quality", "ascertainment")):
        return "audit"
    if any(token in joined for token in ("validation", "replication", "feasibility", "protocol")):
        return "validation"
    if any(token in joined for token in ("robust", "sensitivity")):
        return "robustness"
    if any(token in joined for token in ("association", "relationship", "odds ratio", "mortality by")):
        return "relationship"
    if any(token in joined for token in ("workflow", "pipeline")):
        return "workflow"
    default_roles: List[PanelRole] = [
        "overview",
        "relationship",
        "audit",
        "validation",
        "robustness",
        "mechanism",
    ]
    return default_roles[min(index, len(default_roles) - 1)]


def _canonical_panel_role(value: object, index: int, panel: Mapping[str, Any]) -> PanelRole:
    if isinstance(value, str):
        role = value.strip()
        if role in {
            "overview",
            "deviation",
            "relationship",
            "validation",
            "robustness",
            "mechanism",
            "audit",
            "workflow",
            "cohort_accounting",
            "baseline_context",
            "data_quality",
            "descriptive_result",
            "primary_estimand",
            "heterogeneity",
            "model_performance",
            "calibration",
            "clinical_utility",
            "explainability",
            "temporal_absolute_risk",
            "survival_effect",
            "diagnostics",
            "phenotype_structure",
            "phenotype_profile",
            "stability",
            "downstream_characterization",
            "causal_protocol",
            "balance_positivity",
            "causal_contrast",
            "distribution",
            "transportability",
            "supplementary_provenance",
        }:
            return role  # type: ignore[return-value]
        aliases = {
            "cohort_anchor": "overview",
            "ordinal_severity_gradient": "relationship",
            "distributional_context": "validation",
            "association_forest": "robustness",
            "quality_audit": "audit",
            "main": "overview",
            "forest_plot": "relationship",
            "missingness_summary": "audit",
            "cluster_distribution": "overview",
            "mortality_comparison": "relationship",
            "discrimination": "validation",
            "calibration": "validation",
            "absolute_risk": "descriptive_result",
            "prevalence": "descriptive_result",
            "event_rate": "descriptive_result",
            "effect_estimate": "primary_estimand",
            "primary_effect": "primary_estimand",
            "performance": "model_performance",
            "phenotype_embedding": "phenotype_structure",
            "cluster_profile": "phenotype_profile",
            "balance": "balance_positivity",
            "target_trial": "causal_protocol",
        }
        if role in aliases:
            return aliases[role]  # type: ignore[return-value]
    return _infer_panel_role(panel, index)


def _normalise_panels(
    panels: Sequence[PanelSpec | Mapping[str, object]],
) -> List[PanelSpec]:
    parsed: List[PanelSpec] = []
    for idx, panel in enumerate(panels):
        if isinstance(panel, PanelSpec):
            parsed.append(panel)
            continue
        raw = dict(panel)
        if "panel_id" not in raw and "panel" in raw:
            raw["panel_id"] = raw.pop("panel")
        if "evidence_ids" not in raw and "source_evidence" in raw:
            source = raw.pop("source_evidence")
            if isinstance(source, (list, tuple)):
                raw["evidence_ids"] = [str(item) for item in source]
            elif source in (None, ""):
                raw["evidence_ids"] = []
            else:
                raw["evidence_ids"] = [str(source)]
        raw["role"] = _canonical_panel_role(raw.get("role"), idx, raw)
        # Backfill a blank panel title from the panel's own declared role (or a
        # short claim snippet). A coder that leaves ``title=""`` otherwise trips
        # the ``figure_contract_quality`` gate ("panel(s) without titles") and
        # fail-closes the whole run — observed on the M3 clustering figure whose
        # A/B/C/D panels carried rich roles/claims but empty titles. The role is
        # the coder's own declaration, so this is normalisation, not fabrication.
        if not str(raw.get("title") or "").strip():
            role_title = str(raw.get("role") or "").replace("_", " ").strip()
            claim_snippet = str(raw.get("claim") or "").strip()
            if role_title:
                raw["title"] = role_title[:1].upper() + role_title[1:]
            elif claim_snippet:
                raw["title"] = claim_snippet[:60]
            else:
                raw["title"] = f"Panel {raw.get('panel_id') or idx + 1}"
        allowed = set(PanelSpec.model_fields)
        metadata = dict(raw.get("metadata") or {})
        for key in list(raw):
            if key not in allowed:
                metadata[key] = raw.pop(key)
        article_role = str(metadata.get("article_role") or raw.get("role") or "")
        requested_placement = metadata.get("placement")
        if requested_placement not in {"main", "supplementary"}:
            requested_placement = None
        decision = decide_article_display(
            ArticleDisplayPolicyRequest(
                article_role=article_role,
                requested_placement=requested_placement,
                analysis_type=str(metadata.get("analysis_type") or ""),
                scientific_status=str(
                    metadata.get("scientific_status") or "analysis_only"
                ),
                central_to_question=bool(metadata.get("central_to_question", False)),
                interpretation_critical=bool(
                    metadata.get("interpretation_critical", False)
                ),
                terminal_diagnostic=bool(metadata.get("terminal_diagnostic", False)),
            )
        )
        declared_purpose = metadata.get("display_purpose")
        if declared_purpose not in {None, "", decision.display_purpose}:
            raise ArticleDisplayPolicyError(
                ARTICLE_DISPLAY_PURPOSE_CONFLICT,
                "Declared display purpose conflicts with the typed article role.",
            )
        metadata["placement"] = decision.placement
        metadata["display_purpose"] = decision.display_purpose
        metadata["display_policy_reason_code"] = decision.reason_code
        if metadata:
            raw["metadata"] = metadata
        parsed.append(PanelSpec.model_validate(raw))
    return parsed


def make_figure_contract(
    payload: Optional[Mapping[str, Any] | str] = None,
    *legacy_args: object,
    figure_id: Optional[str] = None,
    core_claim: Optional[str] = None,
    panels: Optional[Sequence[PanelSpec | Mapping[str, object]]] = None,
    archetype: FigureArchetype = "asymmetric_mixed_modality",
    export_formats: Sequence[ExportFormat] = ("svg", "pdf", "png", "tiff"),
    width_mm: float = 183.0,
    height_mm: float = 120.0,
    source_data: Optional[Sequence[str]] = None,
    statistics_note: Optional[str | Sequence[str]] = None,
    image_integrity_note: Optional[str] = None,
    reader_caption: Optional[str] = None,
    title: Optional[str] = None,
    claim: Optional[str] = None,
    source_evidence: Optional[Sequence[str] | Mapping[str, str]] = None,
    statistical_notes: Optional[str | Sequence[str]] = None,
    target_outcome: Optional[str] = None,
    cohort: Optional[str] = None,
) -> FigureContract:
    """Build and validate a claim-first publication figure contract.

    Accepts both the native EasyICU schema and a small compatibility
    layer for agent-generated payloads that use aliases such as
    ``claim``/``core_claim`` or ``source_evidence``/``source_data``.
    Extra manuscript metadata such as ``title``, ``target_outcome`` and
    ``cohort`` is ignored here on purpose; it belongs in step summaries,
    not in the strict figure contract model.
    """
    if not isinstance(payload, Mapping) and payload is not None and legacy_args:
        # Legacy positional form such as:
        # make_figure_contract("fig_id", "Title", df, "x", "y")
        legacy_figure_id = str(payload)
        legacy_title = str(legacy_args[0]) if legacy_args else legacy_figure_id
        payload = {
            "figure_id": legacy_figure_id,
            "core_claim": legacy_title,
            "panels": [{
                "panel_id": "A",
                "title": legacy_title,
                "role": "overview",
                "claim": legacy_title,
                "evidence_ids": [],
            }],
        }
        if len(legacy_args) >= 2:
            payload["source_data"] = ["inline_source_data"]

    merged: Dict[str, Any] = dict(payload or {})
    explicit = {
        "figure_id": figure_id,
        "core_claim": core_claim,
        "panels": panels,
        "archetype": archetype,
        "export_formats": export_formats,
        "width_mm": width_mm,
        "height_mm": height_mm,
        "source_data": source_data,
        "statistics_note": statistics_note,
        "image_integrity_note": image_integrity_note,
        "reader_caption": reader_caption,
        "title": title,
        "claim": claim,
        "source_evidence": source_evidence,
        "statistical_notes": statistical_notes,
        "target_outcome": target_outcome,
        "cohort": cohort,
    }
    for key, value in explicit.items():
        if value is not None:
            merged[key] = value

    figure_id_value = str(merged.get("figure_id") or merged.get("title") or "").strip()
    core_claim_value = str(merged.get("core_claim") or merged.get("claim") or "").strip()
    if not figure_id_value:
        raise ValueError("figure_id is required")
    if not core_claim_value:
        raise ValueError("core_claim is required")
    raw_panels = merged.get("panels") or []

    if merged.get("source_data") is not None:
        raw_source = merged["source_data"]
        if isinstance(raw_source, (str, bytes, Path)):
            raw_source_data = [raw_source]
        else:
            raw_source_data = list(raw_source)
        source_data_value = []
        for item in raw_source_data:
            if isinstance(item, Mapping):
                path = item.get("path")
                evidence_id = item.get("evidence_id")
                if path not in (None, ""):
                    source_data_value.append(str(path))
                elif evidence_id not in (None, ""):
                    source_data_value.append(str(evidence_id))
            else:
                source_data_value.append(str(item))
    elif isinstance(merged.get("source_evidence"), Mapping):
        source_data_value = [str(v) for v in merged["source_evidence"].values()]
    elif merged.get("source_evidence") is not None:
        source_data_value = [str(v) for v in merged["source_evidence"]]
    else:
        source_data_value = []

    stats_note_value = _normalise_statistics_note(
        merged.get("statistics_note", merged.get("statistical_notes"))
    )
    parsed_panels = _normalise_panels(raw_panels)
    return FigureContract(
        figure_id=figure_id_value,
        core_claim=core_claim_value,
        archetype=merged.get("archetype", archetype),
        panels=parsed_panels,
        export_formats=list(merged.get("export_formats", export_formats)),
        width_mm=float(merged.get("width_mm", width_mm)),
        height_mm=float(merged.get("height_mm", height_mm)),
        source_data=source_data_value,
        statistics_note=stats_note_value,
        image_integrity_note=merged.get("image_integrity_note", image_integrity_note),
        reader_caption=merged.get("reader_caption"),
    )


def audit_figure_contract(contract: FigureContract) -> List[ValidationFinding]:
    """Check whether a contract is strong enough for manuscript use."""
    contract._coerce_runtime_panels()
    findings: List[ValidationFinding] = []
    if not contract.core_claim.strip():
        findings.append(ValidationFinding(
            validator="publication_figure_contract",
            severity="error",
            message=f"{contract.figure_id} has no core claim.",
            detail={"reason": "contract_missing_core_claim"},
        ))
    if len(contract.panels) == 0:
        findings.append(ValidationFinding(
            validator="publication_figure_contract",
            severity="error",
            message=f"{contract.figure_id} has no panels.",
            detail={"reason": "contract_missing_panels"},
        ))
        return findings
    roles = [p.role for p in contract.panels]
    duplicate_roles = sorted({r for r in roles if roles.count(r) > 1})
    if duplicate_roles:
        findings.append(ValidationFinding(
            validator="publication_figure_contract",
            severity="warning",
            message=(
                f"{contract.figure_id} repeats panel role(s): "
                + ", ".join(duplicate_roles)
                + ". Confirm the panels are not redundant."
            ),
            detail={"reason": "contract_duplicate_panel_roles", "duplicate_roles": duplicate_roles},
        ))
    no_evidence = [p.panel_id for p in contract.panels if not p.evidence_ids]
    if no_evidence:
        findings.append(ValidationFinding(
            validator="publication_figure_contract",
            severity="warning",
            message=(
                f"{contract.figure_id} has panel(s) without evidence ids: "
                + ", ".join(no_evidence)
            ),
            detail={"reason": "contract_missing_panel_evidence", "panel_ids": no_evidence},
        ))
    if "svg" not in contract.export_formats:
        findings.append(ValidationFinding(
            validator="publication_figure_contract",
            severity="warning",
            message=f"{contract.figure_id} does not request SVG as a primary editable export.",
            detail={"reason": "contract_missing_svg_export"},
        ))
    return findings


def apply_publication_style(
    fig: Optional[object] = None,
    *,
    font_size: float = 7.5,
    axes_linewidth: float = 0.8,
    palette: Optional[Mapping[str, str]] = None,
    layout_hint: Optional[FigureLayoutHint] = None,
    layout_scale: float = 1.0,
) -> Mapping[str, str]:
    """Apply Nature-style matplotlib rcParams and return the palette.

    Imports matplotlib lazily so the research-agent package remains cheap
    to import in non-plotting contexts.
    """
    import matplotlib.pyplot as plt

    resolved_hint = coerce_layout_hint(layout_hint=layout_hint, layout_scale=layout_scale)
    effective_font_size = (
        resolved_hint.scaled_font(font_size)
        if resolved_hint.annotation_font_scale != 1.0
        else float(font_size)
    )
    colours = PublicationPalette(palette or PALETTE_CLINICAL)
    ink = colours.get("baseline", PALETTE_CLINICAL["baseline"])
    ink_2 = colours.get("ink_2", PALETTE_CLINICAL["ink_2"])
    rule = colours.get("rule", PALETTE_CLINICAL["rule"])
    plt.rcParams.update({
        # An explicit family list lets matplotlib fall back glyph by glyph:
        # Latin text sets in the journal sans while a Planner-owned Chinese
        # label still finds a CJK face instead of rasterising as tofu boxes.
        "font.family": _installed_font_families(),
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": effective_font_size,
        "text.color": ink,
        "axes.labelsize": effective_font_size,
        "axes.labelcolor": ink_2,
        "axes.titlesize": effective_font_size + 0.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 5.0,
        "axes.titlecolor": ink,
        "xtick.labelsize": max(effective_font_size - 0.5, JOURNAL_MIN_ANNOTATION_FONT_PT),
        "ytick.labelsize": max(effective_font_size - 0.5, JOURNAL_MIN_ANNOTATION_FONT_PT),
        "xtick.color": rule,
        "ytick.color": rule,
        "xtick.labelcolor": ink_2,
        "ytick.labelcolor": ink,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": min(axes_linewidth, 0.6),
        "ytick.major.width": min(axes_linewidth, 0.6),
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "axes.linewidth": min(axes_linewidth, 0.6),
        "axes.edgecolor": rule,
        "axes.spines.top": False,
        "axes.spines.right": False,
        # A grid a renderer asks for sits behind its data, never over a bar.
        "axes.axisbelow": True,
        "grid.color": colours.get("neutral_light", PALETTE_CLINICAL["neutral_light"]),
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.2,
        "lines.markersize": 4.0,
        "patch.linewidth": 0.0,
        "errorbar.capsize": 0.0,
        "legend.frameon": False,
        "legend.fontsize": effective_font_size,
        "legend.handlelength": 1.4,
        "legend.borderaxespad": 0.3,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })
    if fig is not None:
        apply_layout_hint_to_figure(fig, resolved_hint)
    return colours


#: Journal sans faces first, then CJK faces for glyph-by-glyph fallback.
_FONT_PREFERENCE: tuple[str, ...] = (
    "Arial",
    "Helvetica",
    "Liberation Sans",
    "Noto Sans",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "Arial Unicode MS",
    "PingFang SC",
    "Hiragino Sans GB",
    "Heiti SC",
    "Microsoft YaHei",
    "SimHei",
    "DejaVu Sans",
)


def _installed_font_families() -> list[str]:
    """The installed preferred families, with stable ties between font files."""

    from matplotlib import font_manager

    # Font discovery is unordered; duplicate family versions can otherwise
    # win equal match scores differently in independent runner caches.
    font_manager.fontManager.ttflist.sort(key=lambda entry: entry.fname)
    # A lookup made before styling must not retain the previous order's winner.
    font_manager.fontManager._findfont_cached.cache_clear()
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    families = [name for name in _FONT_PREFERENCE if name in installed]
    return families or ["sans-serif"]


def add_panel_label(
    ax: object,
    label: str,
    *,
    x: float = -0.03,
    y: float = 1.02,
    fontsize: float = 9.0,
    color: str = PALETTE_CLINICAL["baseline"],
) -> None:
    """Add a compact Nature-style panel label to a matplotlib Axes."""
    ax.text(  # type: ignore[attr-defined]
        x, y, label,
        transform=ax.transAxes,  # type: ignore[attr-defined]
        ha="left",
        va="bottom",
        fontsize=fontsize,
        fontweight="bold",
        color=color,
        gid="publication-panel-label",
    )


#: Shared mark geometry for intervals and curves, in points.
INTERVAL_MARKER_SIZE = 4.0
INTERVAL_WHISKER_WIDTH = 0.9
REFERENCE_LINE_WIDTH = 0.6
CURVE_LINE_WIDTH = 1.2
VALUE_COLUMN_FONT_SIZE = 6.5


class IntervalRows(NamedTuple):
    """The artists :func:`draw_interval_rows` drew, for tests and legends."""

    container: Any
    null_line: Any


def _palette_colour(palette: Mapping[str, str], key: str | None, default: str) -> str:
    """A palette key's colour, or ``key`` itself when it is already a colour."""

    if key is None:
        key = default
    if key in palette:
        return palette[key]
    if key in PALETTE_CLINICAL:
        return PALETTE_CLINICAL[key]
    return key


def draw_interval_rows(
    ax: Any,
    estimates: Sequence[float],
    lows: Sequence[float],
    highs: Sequence[float],
    positions: Sequence[float],
    *,
    palette: Mapping[str, str],
    color: str | None = None,
    null: float | None = None,
    log: bool = False,
    marker: str = "s",
    orientation: Literal["horizontal", "vertical"] = "horizontal",
    label: str | None = None,
    zorder: float = 3.0,
    clip_rounding: bool = False,
) -> IntervalRows:
    """Draw point estimates with their intervals in the house interval style.

    ``horizontal`` rows put the estimate on x at each y ``position`` (a forest
    plot); ``vertical`` rows put it on y at each x ``position``. The interval
    always runs from ``lows`` to ``highs``: a square marker in the series
    colour over an ``ink_2`` whisker without caps. ``null`` adds one dashed
    ``ink_3`` reference line beneath the marks. The values are drawn exactly as
    given; this function owns only how they look. ``clip_rounding`` keeps a
    caller's existing rule that a bound a few ulps inside its estimate draws
    as a zero-length whisker.
    """

    import numpy as np

    estimate_values = np.asarray(estimates, dtype=float)
    low_values = np.asarray(lows, dtype=float)
    high_values = np.asarray(highs, dtype=float)
    position_values = np.asarray(positions, dtype=float)
    shapes = {
        estimate_values.shape, low_values.shape, high_values.shape, position_values.shape,
    }
    if len(shapes) != 1:
        raise ValueError("interval rows need one estimate, bound pair and position per row")
    if orientation not in {"horizontal", "vertical"}:
        raise ValueError(f"unknown interval orientation {orientation!r}")
    horizontal = orientation == "horizontal"
    series = _palette_colour(palette, color, "blue")
    if log:
        (ax.set_xscale if horizontal else ax.set_yscale)("log")
    null_line = None
    if null is not None:
        null_line = (ax.axvline if horizontal else ax.axhline)(
            float(null),
            color=_palette_colour(palette, "ink_3", "ink_3"),
            linewidth=REFERENCE_LINE_WIDTH,
            linestyle=(0, (3.0, 2.0)),
            zorder=zorder - 1.5,
        )
    errors = np.vstack([estimate_values - low_values, high_values - estimate_values])
    if clip_rounding:
        errors = np.maximum(errors, 0.0)
    coordinates = (
        (estimate_values, position_values) if horizontal
        else (position_values, estimate_values)
    )
    container = ax.errorbar(
        *coordinates,
        **{"xerr" if horizontal else "yerr": errors},
        fmt=marker,
        color=series,
        markerfacecolor=series,
        markeredgewidth=0.0,
        markersize=INTERVAL_MARKER_SIZE,
        ecolor=_palette_colour(palette, "ink_2", "ink_2"),
        elinewidth=INTERVAL_WHISKER_WIDTH,
        capsize=0.0,
        zorder=zorder,
        label=label,
    )
    return IntervalRows(container=container, null_line=null_line)


def style_category_axis(ax: Any, *, axis: Literal["x", "y"] = "y") -> None:
    """A category axis keeps its labels but loses its spine, ticks and grid."""

    ax.spines["left" if axis == "y" else "bottom"].set_visible(False)
    ax.tick_params(axis=axis, length=0)
    ax.grid(False, axis=axis)


def style_value_axis(
    ax: Any,
    *,
    axis: Literal["x", "y"] = "x",
    grid: bool = False,
    palette: Mapping[str, str] | None = None,
) -> None:
    """A value axis, optionally with a light grid behind the data on it alone."""

    other = "y" if axis == "x" else "x"
    ax.grid(False, axis=other)
    if grid:
        ax.set_axisbelow(True)
        ax.grid(
            True, axis=axis,
            color=_palette_colour(palette or PALETTE_CLINICAL, "neutral_light", "neutral_light"),
            linewidth=0.5,
        )
    else:
        ax.grid(False, axis=axis)


def style_count_axis(ax: Any, *, axis: Literal["x", "y"] = "x") -> None:
    """Label a count axis in whole numbers with thousands separators."""

    from matplotlib.ticker import FuncFormatter

    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_formatter(FuncFormatter(lambda value, _position: f"{value:,.0f}"))


def legend_below(ax: Any, *, offset: float | None = None, **kwargs: Any) -> Any:
    """Place ``ax``'s legend under its x-axis label, clear of the title and data.

    Call it once the x label is final. ``offset`` is the drop below the axes'
    bottom edge in points; by default it is measured from the drawn tick
    labels and axis label, plus a 4 pt gap.
    """

    from matplotlib.transforms import ScaledTranslation

    if offset is None:
        figure = ax.figure
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        below = ax.xaxis.get_tightbbox(renderer)
        drop = 0.0 if below is None else ax.get_window_extent(renderer).y0 - below.y0
        offset = max(drop, 0.0) * 72.0 / figure.dpi + 4.0
    kwargs.setdefault("loc", "upper left")
    kwargs.setdefault("frameon", False)
    return ax.legend(
        bbox_to_anchor=(0.0, 0.0),
        bbox_transform=ax.transAxes + ScaledTranslation(
            0.0, -offset / 72.0, ax.figure.dpi_scale_trans
        ),
        **kwargs,
    )

def curve_kwargs(palette: Mapping[str, str], key: str) -> Dict[str, Any]:
    """Line keywords for one series curve: 1.2 pt in its colour, butt caps."""

    return {
        "color": _palette_colour(palette, key, key),
        "linewidth": CURVE_LINE_WIDTH,
        "solid_capstyle": "butt",
    }


def interval_text(estimate: float, low: float, high: float, *, ratio: bool = True) -> str:
    """The value-column text for one interval row, e.g. ``1.84 (1.61–2.10)``.

    Ratios print two decimals with an en dash; other scales print three
    significant digits with "to", since a negative bound beside a dash reads
    as a range sign.
    """

    if ratio:
        return f"{estimate:.2f} ({low:.2f}–{high:.2f})"
    return f"{estimate:.3g} ({low:.3g} to {high:.3g})"


def label_rows(
    ax: Any,
    texts: Sequence[str],
    positions: Sequence[float],
    *,
    x: float = 1.0,
    palette: Mapping[str, str] | None = None,
    offset: float = 4.0,
    axis: Literal["x", "y"] = "y",
) -> list[Any]:
    """Write a value column beside the axes, one text per row position.

    The column starts ``offset`` points outside the axes edge at ``x`` (axes
    fraction), so it never sits on the data. Row positions are data
    coordinates on the category ``axis``.
    """

    texts = list(texts)
    positions = list(positions)
    if len(texts) != len(positions):
        raise ValueError("label_rows needs one text per row position")
    colour = _palette_colour(palette or PALETTE_CLINICAL, "ink_2", "ink_2")
    drawn = []
    for text, position in zip(texts, positions):
        if axis == "y":
            xy, coords = (x, position), ("axes fraction", "data")
            xytext, ha, va = (offset, 0.0), "left", "center"
        else:
            xy, coords = (position, x), ("data", "axes fraction")
            xytext, ha, va = (0.0, offset), "center", "bottom"
        drawn.append(ax.annotate(
            str(text), xy=xy, xycoords=coords, xytext=xytext,
            textcoords="offset points", ha=ha, va=va,
            fontsize=VALUE_COLUMN_FONT_SIZE, color=colour,
            annotation_clip=False, gid="publication-value-column",
        ))
    return drawn


def km_risk_times(ax: Any, horizon: float, *, start: float = 0.0) -> list[float]:
    """Set round Kaplan-Meier time ticks on ``ax`` and return them.

    The number-at-risk columns use exactly these times, so every count sits
    under a labelled tick instead of at a quarter of the horizon.
    """

    from matplotlib.ticker import MaxNLocator

    span = float(horizon) - float(start)
    tolerance = 1e-9 * max(abs(span), 1.0)
    ticks = [
        float(value)
        for value in MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(start, horizon)
        if float(start) - tolerance <= value <= float(horizon) + tolerance
    ]
    if not ticks:
        ticks = [float(start), float(horizon)]
    ax.set_xticks(ticks, [f"{value:g}" for value in ticks])
    return ticks


def draw_number_at_risk(
    ax: Any,
    times: Sequence[float],
    rows: Sequence[Sequence[str]],
    labels: Sequence[str],
    *,
    colors: Sequence[str] | None = None,
    palette: Mapping[str, str] | None = None,
    heading: str = "Number at risk",
    fontsize: float = 6.0,
) -> None:
    """Write number-at-risk rows under a Kaplan-Meier axis that shares ``ax``'s x.

    Each count sits at its time in data coordinates; group names and the
    heading sit in a column left of the axes, so neither covers a count.
    """

    colours = palette or PALETTE_CLINICAL
    ink_2 = _palette_colour(colours, "ink_2", "ink_2")
    if len(rows) != len(labels):
        raise ValueError("number-at-risk rows need one label each")
    ax.axis("off")
    ax.set_ylim(0.0, 1.0)
    count = len(rows)
    first_column = []
    for index, row in enumerate(rows):
        if len(row) != len(times):
            raise ValueError("each number-at-risk row needs one count per time")
        y = 0.72 * (count - index - 0.5) / count
        for column, (time, value) in enumerate(zip(times, row)):
            text = ax.text(
                float(time), y, str(value), transform=ax.get_xaxis_transform(),
                ha="center", va="center", fontsize=fontsize, color=ink_2,
            )
            if column == 0:
                first_column.append(text)
    # The label column clears half the widest first count, which is centred
    # on the axis start and so reaches left of it.
    renderer = ax.figure.canvas.get_renderer()
    half_width = max(
        (text.get_window_extent(renderer).width for text in first_column), default=0.0,
    ) * 36.0 / ax.figure.dpi
    offset = -(4.0 + half_width)
    ax.annotate(
        heading, xy=(0.0, 1.0), xycoords="axes fraction", xytext=(offset, 0.0),
        textcoords="offset points", ha="right", va="top", fontsize=fontsize + 0.2,
        fontweight="bold", color=_palette_colour(colours, "baseline", "baseline"),
        annotation_clip=False,
    )
    for index, label in enumerate(labels):
        ax.annotate(
            str(label), xy=(0.0, 0.72 * (count - index - 0.5) / count),
            xycoords="axes fraction", xytext=(offset, 0.0), textcoords="offset points",
            ha="right", va="center", fontsize=fontsize,
            color=colors[index] if colors else ink_2, annotation_clip=False,
        )

def _visible_axis_text(axis: Any) -> list[tuple[Any, str]]:
    """Return only text that the axes will draw at its current limits."""
    artists = [(axis._left_title, "title"), (axis.title, "title"), (axis._right_title, "title")]
    if axis.axison:
        for dimension, kind in ((axis.xaxis, "x"), (axis.yaxis, "y")):
            if dimension.get_visible():
                artists.extend(((dimension.label, kind + " label"), (dimension.offsetText, kind + " tick")))
                artists.extend(
                    (label, kind + " tick")
                    for tick in dimension._update_ticks()
                    for label in (tick.label1, tick.label2)
                )
    return [(artist, kind) for artist, kind in artists if artist.get_visible() and artist.get_text()]


def _fit_category_ticks(dimension: Any, renderer: Any, gap: float, originals: dict[Any, Any]) -> None:
    """Fit categorical ticks to their measured slots or the side gutter."""
    from matplotlib.category import StrCategoryLocator
    from matplotlib.ticker import FixedLocator, FuncFormatter

    axis = dimension.axes
    if not axis.axison or not dimension.get_visible():
        return
    if not isinstance(dimension.get_major_locator(), (FixedLocator, StrCategoryLocator)):
        return
    locations = dimension.get_majorticklocs()
    if not len(locations):
        return
    formatter = originals.setdefault(dimension, dimension.get_major_formatter())
    labels = formatter.format_ticks(locations)
    if not any(re.search(r"[^\W\d_]", label) and "$" not in label for label in labels):
        return
    example = dimension.get_major_ticks(len(locations))[0].label1
    if example.get_rotation() not in {0, 360}:
        return
    if dimension is axis.xaxis:
        transform = axis.get_xaxis_transform()
        centers = sorted({transform.transform((position, 0))[0] for position in locations})
        distances = [right - left for left, right in zip(centers, centers[1:])]
        room = min(distances, default=axis.bbox.width)
    else:
        figure = axis.get_figure()
        room = (
            figure.bbox.x1 - axis.bbox.x1
            if dimension.get_ticks_position() == "right"
            else axis.bbox.x0 - figure.bbox.x0
        )
        # Leave room for tick padding and any y-axis label beside the ticks.
        room -= renderer.points_to_pixels(16 if dimension.label.get_text() else 8)
    width = max(room - 2 * gap, gap)
    font = example.get_fontproperties()
    wrapped = [
        wrap_figure_label(label, renderer=renderer, font=font, width=width)
        if "$" not in label else label for label in labels
    ]
    if wrapped != dimension.get_major_formatter().format_ticks(locations):
        def formatted(_value, position):
            return wrapped[position] if position is not None and 0 <= position < len(wrapped) else ""

        dimension.set_major_formatter(FuncFormatter(formatted))


def _fit_axis_text(fig: Any, renderer: Any, originals: dict[Any, str], gap: float) -> None:
    """Wrap labels to measured panel dimensions while keeping words intact."""
    for axis in fig.axes:
        panel = axis.get_window_extent(renderer)
        for artist, kind in _visible_axis_text(axis):
            if kind.endswith("tick"):
                continue
            source = originals.setdefault(artist, artist.get_text())
            font = artist.get_fontproperties()
            short_label = (
                kind.endswith("label") and "\n" not in source
                and renderer.get_text_width_height_descent(source, font, False)[0]
                <= renderer.points_to_pixels(40)
            )
            if short_label:
                continue
            length = panel.height if kind == "y label" else panel.width
            artist.set_text(wrap_figure_label(
                source, renderer=renderer, font=font,
                width=max(length - 2 * gap, gap),
            ))


def _axis_text_scale(fig: Any, renderer: Any, gap: float) -> tuple[float, float]:
    """Size the canvas for labels that exceed their gutters after wrapping."""
    width_scale = height_scale = 1.0
    placed: list[tuple[Any, str, Any]] = []
    for axis in fig.axes:
        panel = axis.get_window_extent(renderer)
        for artist, kind in _visible_axis_text(axis):
            box = artist.get_window_extent(renderer)
            if box.x0 < fig.bbox.x0 - 0.5 or box.x1 > fig.bbox.x1 + 0.5:
                width_scale = max(width_scale, 1.15)
            if box.y0 < fig.bbox.y0 - 0.5 or box.y1 > fig.bbox.y1 + 0.5:
                height_scale = max(height_scale, 1.15)
            if kind in {"x label", "title"} and box.width > panel.width:
                width_scale = max(width_scale, (box.width + gap) / panel.width)
            if kind == "y label" and box.height > panel.height:
                height_scale = max(height_scale, (box.height + gap) / panel.height)
            for other_axis, other_kind, other in placed:
                if not box.padded(-0.5).overlaps(other.padded(-0.5)):
                    continue
                if ((axis is other_axis and kind == other_kind == "y tick")
                    or (axis is not other_axis and abs(panel.y0 - other_axis.bbox.y0) > gap)
                    or (axis is other_axis and {kind, other_kind} <= {"title", "y label"})):
                    height_scale = max(height_scale, 1.15)
                else:
                    width_scale = max(width_scale, 1.15)
            placed.append((axis, kind, box))
    return width_scale, height_scale


def finish_publication_layout(fig: Any) -> list[Any]:
    """Measure titles and reserve an external gutter for interval legends.

    The gutter sits below *all* axes and their labels, including in multirow
    figures. Excluding these legends from constrained layout avoids shrinking
    data axes to accommodate another row's legend. The export owner includes
    the returned artists explicitly in its tight bounding box.
    """
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.container import ErrorbarContainer

    legends = [
        (axis, axis.get_legend()) for axis in fig.axes
        if axis.get_legend() is not None and (
            any(isinstance(item, ErrorbarContainer) for item in axis.containers)
            or any(isinstance(item, (LineCollection, PolyCollection)) for item in axis.collections)
        )
    ]
    for _, legend in legends:
        legend.set_in_layout(False)

    # Constrained layout can change the available width after the first wrap.
    # Keep each artist's original text so it can reflow as room becomes available.
    originals: dict[Any, str] = {}
    original_ticks: dict[Any, Any] = {}
    initial_width, initial_height = fig.get_size_inches()
    for _ in range(4):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        gap = renderer.points_to_pixels(3)
        _fit_axis_text(fig, renderer, originals, gap)
        for axis in fig.axes:
            _fit_category_ticks(axis.xaxis, renderer, gap, original_ticks)
            _fit_category_ticks(axis.yaxis, renderer, gap, original_ticks)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        width_scale, height_scale = _axis_text_scale(fig, renderer, gap)
        width, height = fig.get_size_inches()
        size = (
            min(width * width_scale, initial_width * 1.65),
            min(height * height_scale, initial_height * 1.65),
        )
        if size == (width, height):
            break
        fig.set_size_inches(size, forward=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    _fit_axis_text(fig, renderer, originals, gap)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for axis in fig.axes:
        titles = [axis._left_title, axis.title, axis._right_title]
        # One letter style: the panel letter shares the baseline of the
        # title's first line, just outside the panel's left edge.
        shown = [title for title in titles if title.get_visible() and title.get_text()]
        top_title = max(shown, key=lambda title: title.get_window_extent(renderer).y1,
                        default=None)
        if top_title is None:
            baseline, alignment = axis.get_window_extent(renderer).y1, "bottom"
        else:
            font = top_title.get_fontproperties()
            first = top_title.get_text().split("\n")[0] or "lp"
            _, line_h, line_d = renderer.get_text_width_height_descent(first, font, False)
            _, lp_h, lp_d = renderer.get_text_width_height_descent("lp", font, False)
            baseline = top_title.get_window_extent(renderer).y1 - (
                max(line_h, lp_h) - max(line_d, lp_d)
            )
            alignment = "baseline"
        for letter in axis.texts:
            if letter.get_gid() == "publication-panel-label":
                left = axis.get_window_extent(renderer).x0
                letter.set_verticalalignment(alignment)
                letter_width = letter.get_window_extent(renderer).width
                letter.set_position(axis.transAxes.inverted().transform(
                    (left - letter_width - gap, baseline)
                ))
                # A top y tick label (or the y label) can reach up to the
                # title line; the letter then steps left of it rather
                # than sit on it.
                box = letter.get_window_extent(renderer)
                blocking = [
                    label.get_window_extent(renderer)
                    for label in [*axis.get_yticklabels(), axis.yaxis.label]
                    if label.get_visible() and label.get_text()
                ]
                blocking = [other for other in blocking if box.overlaps(other)]
                if blocking:
                    left = min(other.x0 for other in blocking)
                    letter.set_position(axis.transAxes.inverted().transform(
                        (left - letter_width - gap, baseline)
                    ))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [axis.get_tightbbox(renderer) for axis in fig.axes if axis.get_visible()]
    boxes.extend(text.get_window_extent(renderer) for text in [*fig.texts, *fig.legends]
                 if text.get_visible())
    bottom = min((box.y0 for box in boxes if box is not None), default=fig.bbox.y0) - gap
    placed = []
    for axis, legend in legends:
        legend.set_loc("upper center")
        x = axis.get_window_extent(renderer).x0 + axis.get_window_extent(renderer).width / 2
        y = bottom
        while True:
            legend.set_bbox_to_anchor(fig.transFigure.inverted().transform((x, y)),
                                      transform=fig.transFigure)
            box = legend.get_window_extent(renderer)
            collisions = [other for other in placed if box.padded(gap).overlaps(other)]
            if not collisions:
                break
            y = min(other.y0 for other in collisions) - gap
        placed.append(box)
    return [legend for _, legend in legends]


def wrap_figure_label(label: str, *, renderer: Any, font: Any, width: float) -> str:
    """Fit full labels by rendered width, including unspaced Unicode text."""

    lines: list[str] = []
    line = ""
    # A run of non-space Latin text is one token, so punctuation stays with
    # its word ("(arterial)", "availability:"). Each CJK character remains
    # its own token because unspaced CJK text may break between characters.
    tokens = re.findall(
        r"\$[^$\n]+\$|[^\s$぀-ヿ㐀-鿿가-힯豈-﫿]+|[^\S\n]+|\n|.",
        label,
    )
    for token in tokens:
        if token == "\n":
            lines.append(line.rstrip())
            line = ""
            continue
        if not line and token.isspace():
            continue
        candidate = line + token
        measured, _, _ = renderer.get_text_width_height_descent(candidate.rstrip(), font, False)
        if line.strip() and not token.isspace() and measured > width:
            lines.append(line.rstrip())
            line = token
        else:
            line = candidate
    lines.append(line.rstrip())
    return "\n".join(lines)


def save_publication_figure(
    fig: object,
    output_stem: Optional[str | Path | FigureContract | Mapping[str, Any]] = None,
    *legacy_args: object,
    contract: Optional[FigureContract] = None,
    figure_contract: Optional[FigureContract] = None,
    output_dir: Optional[str | Path] = None,
    out_dir: Optional[str | Path] = None,
    stem: Optional[str] = None,
    filename: Optional[str] = None,
    basename: Optional[str] = None,
    formats: Optional[Sequence[ExportFormat]] = None,
    dpi: int = 300,
    pad_inches: float = 0.04,
    layout_hint: Optional[FigureLayoutHint] = None,
    layout_scale: float = 1.0,
    output_path: Optional[str | Path] = None,
    step_out_dir: Optional[str | Path] = None,
    **legacy_kwargs: object,
) -> Dict[str, Path]:
    """Save a matplotlib figure in journal-friendly formats.

    Parameters
    ----------
    fig:
        Matplotlib Figure instance.
    output_stem:
        Path without suffix, or a path whose suffix will be ignored.
    contract:
        Optional :class:`FigureContract`. If supplied and ``formats`` is
        omitted, ``contract.export_formats`` decides the outputs.
    formats:
        Explicit format override.
    dpi:
        Raster DPI for PNG exports. TIFF exports are capped to a
        journal-reasonable 300 DPI and compressed with LZW so agent
        reruns do not silently produce 100MB+ artefacts.
    pad_inches:
        Outer export gutter added after tight bounding-box calculation.
        Renderers with long, declared category labels may request more than
        the compact default without changing the plot or QA thresholds.
    """
    stem_path: Path
    resolved_contract = figure_contract or contract

    # Older generated code sometimes passes the contract in place of the
    # figure and expects this helper to merely write contract/export
    # metadata into an output directory. Support that contract-only mode.
    contract_only = isinstance(fig, (FigureContract, Mapping))
    if contract_only:
        resolved_contract = (
            fig
            if isinstance(fig, FigureContract)
            else FigureContract.model_validate(fig)
        )

    legacy_name_keys = (
        "png_name",
        "svg_name",
        "pdf_name",
        "tiff_name",
        "tif_name",
        "pptx_name",
    )
    legacy_stem = next(
        (
            Path(str(legacy_kwargs[key])).stem
            for key in legacy_name_keys
            if legacy_kwargs.get(key)
        ),
        None,
    )
    if legacy_stem and stem is None and filename is None and basename is None:
        stem = legacy_stem

    if output_path is not None and output_dir is None and out_dir is None:
        path_value = Path(output_path)
        output_dir = path_value.parent
        if stem is None and filename is None and basename is None:
            stem = path_value.stem

    if step_out_dir is not None and output_dir is None and out_dir is None:
        out_dir = step_out_dir

    if (
        not contract_only
        and output_stem is not None
        and isinstance(output_stem, (str, Path))
        and legacy_args
        and not any(v is not None for v in (output_dir, out_dir))
    ):
        maybe_contract = next(
            (
                arg for arg in legacy_args
                if isinstance(arg, (FigureContract, Mapping))
            ),
            None,
        )
        output_path_candidate = Path(output_stem)
        output_token = str(output_stem)
        output_stem_is_dir = (
            (output_path_candidate.exists() and output_path_candidate.is_dir())
            or output_token.endswith(("figures", "figure", "output", "outputs"))
        )
        if maybe_contract is not None and (legacy_stem or output_stem_is_dir):
            out_dir = output_path_candidate
            output_stem = None
            if resolved_contract is None:
                resolved_contract = (
                    maybe_contract
                    if isinstance(maybe_contract, FigureContract)
                    else FigureContract.model_validate(maybe_contract)
                )

    if (
        not contract_only
        and output_stem is not None
        and isinstance(output_stem, (str, Path))
        and legacy_args
        and not any(v is not None for v in (output_dir, out_dir, stem, filename, basename))
    ):
        figure_suffixes = {".svg", ".pdf", ".png", ".tiff", ".tif", ".pptx"}
        maybe_dir = None
        maybe_contract = None
        for arg in legacy_args:
            if isinstance(arg, (FigureContract, Mapping)):
                maybe_contract = arg
            elif isinstance(arg, (str, Path)):
                arg_path = Path(arg)
                token = str(arg)
                if arg_path.suffix.lower() in figure_suffixes:
                    continue
                if "/" in token or "\\" in token or token.endswith(("figures", "figure", "output", "outputs")):
                    maybe_dir = arg
        if maybe_dir is not None:
            out_dir = maybe_dir
        if maybe_contract is not None and resolved_contract is None:
            resolved_contract = (
                maybe_contract
                if isinstance(maybe_contract, FigureContract)
                else FigureContract.model_validate(maybe_contract)
            )

    if output_dir is not None or out_dir is not None or stem is not None or filename is not None or basename is not None:
        if isinstance(output_stem, (FigureContract, Mapping)):
            resolved_contract = (
                output_stem
                if isinstance(output_stem, FigureContract)
                else FigureContract.model_validate(output_stem)
            )
            directory = Path(output_dir or out_dir or ".")
            stem_name = stem or filename or basename or (
                resolved_contract.figure_id if isinstance(resolved_contract, FigureContract) else "publication_figure"
            )
            stem_path = directory / stem_name
        else:
            base_path = Path(output_stem) if output_stem is not None else Path(".")
            directory = Path(output_dir or out_dir or base_path.parent)
            stem_name = (
                stem
                or filename
                or basename
                or (
                    resolved_contract.figure_id
                    if isinstance(resolved_contract, FigureContract)
                    else None
                )
                or (
                    resolved_contract.figure_id
                    if contract_only and isinstance(resolved_contract, FigureContract)
                    else None
                )
                or base_path.stem
                or "publication_figure"
            )
            stem_path = directory / stem_name
    elif isinstance(output_stem, (FigureContract, Mapping)):
        resolved_contract = (
            output_stem
            if isinstance(output_stem, FigureContract)
            else FigureContract.model_validate(output_stem)
        )
        if not legacy_args:
            raise TypeError("legacy save_publication_figure requires an output directory or output stem")
        directory = Path(legacy_args[0])
        if len(legacy_args) >= 2:
            stem_name = str(legacy_args[1])
        elif isinstance(resolved_contract, FigureContract):
            stem_name = resolved_contract.figure_id
        else:
            stem_name = "publication_figure"
        stem_path = directory / stem_name
    else:
        stem_path = Path(output_stem)

    if stem_path.suffix:
        stem_path = stem_path.with_suffix("")
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    requested = list(formats or (resolved_contract.export_formats if resolved_contract else ["svg", "pdf", "png"]))
    saved: Dict[str, Path] = {}

    if contract_only:
        base_dir = stem_path if stem_path.exists() and stem_path.is_dir() else stem_path.parent
        base_name = (
            resolved_contract.figure_id
            if resolved_contract is not None
            else (stem_path.stem or "publication_figure")
        )
        for suffix in (".svg", ".pdf", ".png", ".tiff", ".tif", ".pptx"):
            candidate = base_dir / f"{base_name}{suffix}"
            if not candidate.exists():
                fallback = base_dir / f"{stem_path.stem or stem_path.name}{suffix}"
                candidate = fallback
            if candidate.exists():
                key = "tiff" if suffix == ".tif" else suffix.lstrip(".")
                saved[key] = candidate
        if resolved_contract is not None:
            resolved_contract._coerce_runtime_panels()
            contract_path = base_dir / f"{base_name}.figure_contract.json"
            contract_path.write_text(
                resolved_contract.model_dump_json(indent=2),
                encoding="utf-8",
            )
            saved["contract"] = contract_path
        return saved

    resolved_hint = coerce_layout_hint(layout_hint=layout_hint, layout_scale=layout_scale)
    apply_layout_hint_to_figure(fig, resolved_hint)
    # Only an active redraw hint (an explicit hint or a scale above 1) widens the export gutter;
    # a caller that asked for a tighter gutter (e.g. a fixed journal-width canvas) keeps it.
    redraw_active = layout_hint is not None or float(layout_scale) > 1.0
    effective_pad_inches = (
        max(float(pad_inches), float(resolved_hint.pad_inches)) if redraw_active else float(pad_inches)
    )
    layout_artists = finish_publication_layout(fig)
    if layout_artists:
        layout_artists = [*fig.get_default_bbox_extra_artists(), *layout_artists]
    for fmt in requested:
        path = stem_path.with_suffix(f".{fmt}")
        if fmt == "pptx":
            png_path = saved.get("png")
            cleanup_png = False
            if png_path is None:
                png_path = stem_path.with_suffix(".pptx_source.png")
                fig.savefig(png_path, dpi=dpi, bbox_inches="tight", bbox_extra_artists=layout_artists)  # type: ignore[attr-defined]
                cleanup_png = True
            _write_single_image_pptx(
                image_path=png_path,
                pptx_path=path,
                title=resolved_contract.figure_id if resolved_contract else stem_path.name,
            )
            if cleanup_png:
                try:
                    png_path.unlink()
                except Exception:
                    pass
            saved[fmt] = path
            continue
        kwargs = {"bbox_inches": "tight", "pad_inches": effective_pad_inches}
        if layout_artists:
            kwargs["bbox_extra_artists"] = layout_artists
        if fmt == "png":
            kwargs["dpi"] = dpi
        elif fmt == "tiff":
            kwargs["dpi"] = min(int(dpi), 300)
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(path, **kwargs)  # type: ignore[attr-defined]
        saved[fmt] = path
    if resolved_contract is not None:
        resolved_contract._coerce_runtime_panels()
        contract_path = stem_path.with_suffix(".figure_contract.json")
        contract_path.write_text(
            resolved_contract.model_dump_json(indent=2),
            encoding="utf-8",
        )
        saved["contract"] = contract_path
    return saved


def _write_single_image_pptx(*, image_path: Path, pptx_path: Path, title: str) -> None:
    """Write a minimal one-slide PPTX with ``image_path`` centred.

    This avoids adding ``python-pptx`` as a hard dependency while still
    giving clinical collaborators an editable PowerPoint container.
    """
    pptx_path.parent.mkdir(parents=True, exist_ok=True)
    image_bytes = image_path.read_bytes()
    slide_w = 12192000
    slide_h = 6858000
    margin = 457200
    img_w = slide_w - margin * 2
    img_h = slide_h - margin * 2
    image_name = "image1.png"
    with zipfile.ZipFile(pptx_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", _pptx_content_types())
        z.writestr("_rels/.rels", _pptx_root_rels())
        z.writestr("ppt/presentation.xml", _pptx_presentation(slide_w, slide_h))
        z.writestr("ppt/_rels/presentation.xml.rels", _pptx_presentation_rels())
        z.writestr("ppt/slides/slide1.xml", _pptx_slide(title, margin, margin, img_w, img_h))
        z.writestr("ppt/slides/_rels/slide1.xml.rels", _pptx_slide_rels(image_name))
        z.writestr(f"ppt/media/{image_name}", image_bytes)


def _pptx_content_types() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  <Override PartName="/ppt/slides/slide1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>
</Types>"""


def _pptx_root_rels() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
</Relationships>"""


def _pptx_presentation(slide_w: int, slide_h: int) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>
  <p:sldSz cx="{slide_w}" cy="{slide_h}" type="wide"/>
  <p:notesSz cx="6858000" cy="9144000"/>
</p:presentation>"""


def _pptx_presentation_rels() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide1.xml"/>
</Relationships>"""


def _pptx_slide(title: str, x: int, y: int, cx: int, cy: int) -> str:
    safe_title = _xml_escape(title)
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
      <p:pic>
        <p:nvPicPr><p:cNvPr id="2" name="{safe_title}"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>
        <p:blipFill><a:blip r:embed="rId1"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>
        <p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr>
      </p:pic>
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>"""


def _pptx_slide_rels(image_name: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{image_name}"/>
</Relationships>"""


def _xml_escape(text: str) -> str:
    return (
        (text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def audit_publication_exports(
    paths: Mapping[str, Path] | Iterable[Path] | str | Path,
    *,
    min_bytes: int = 1024,
    require_svg_text: bool = True,
) -> List[ValidationFinding]:
    """Audit exported figure files for basic journal-readiness."""
    figure_suffixes = {".svg", ".pdf", ".png", ".tiff", ".tif", ".pptx"}
    if isinstance(paths, (str, Path)):
        base = Path(paths)
        if base.is_dir():
            path_list = [
                p for p in sorted(base.iterdir())
                if p.suffix.lower() in figure_suffixes
            ]
        else:
            path_list = [base]
    elif isinstance(paths, Mapping):
        path_list = [
            Path(p) for p in paths.values()
            if Path(p).suffix.lower() in figure_suffixes
        ]
    else:
        path_list = [
            Path(p) for p in paths
            if Path(p).suffix.lower() in figure_suffixes
        ]

    findings: List[ValidationFinding] = []
    for path in path_list:
        if not path.exists():
            findings.append(ValidationFinding(
                validator="publication_figure_export",
                severity="error",
                message=f"Figure export missing: {path}",
                detail={"reason": "export_file_missing", "path": str(path)},
            ))
            continue
        size = path.stat().st_size
        if size < min_bytes:
            findings.append(ValidationFinding(
                validator="publication_figure_export",
                severity="warning",
                message=f"Figure export '{path.name}' is suspiciously small ({size} bytes).",
                detail={"reason": "export_file_too_small", "path": str(path), "bytes": size},
            ))
        if require_svg_text and path.suffix.lower() == ".svg":
            text = path.read_text(encoding="utf-8", errors="ignore")
            if "<text" not in text:
                findings.append(ValidationFinding(
                    validator="publication_figure_export",
                    severity="warning",
                    message=(
                        f"SVG export '{path.name}' does not contain editable <text> nodes. "
                        "Set matplotlib rcParams['svg.fonttype'] = 'none'."
                    ),
                    detail={"reason": "svg_non_editable_text", "path": str(path)},
                ))
            else:
                from ..gates.visual_qa import audit_svg_text_layout

                findings.extend(audit_svg_text_layout(
                    path,
                    validator="publication_figure_export",
                ))
    return findings


def audit_publication_exports_json(
    paths: Mapping[str, Path] | Iterable[Path] | str | Path,
    *,
    min_bytes: int = 1024,
    require_svg_text: bool = True,
) -> List[Dict[str, Any]]:
    """JSON-primitive form of :func:`audit_publication_exports`.

    The Coder prompt routes publication export-QA findings straight into
    ``step_summary.json`` under a serialization contract that says JSON values
    must be Python primitives, but the typed audit returns ``ValidationFinding``
    models: five host call sites in ``figures/skill.py`` merge them into the
    typed findings pipeline, so that return type is load-bearing and cannot
    become plain dicts.  Publishing the converted form is what closes the gap.
    Without it the Coder has to invent a ``json.dump(default=...)`` for a host
    type the prompt never described, and on the 2026-07-30 run two Coders
    invented it differently and both were wrong -- one returned the object it
    was handed (circular reference), the other raised on it.

    This is also the single owner of that conversion: the same
    ``model_dump(mode="json")`` was already spelled out five times in
    ``figures/skill.py`` and a sixth time as a private helper inside the mock
    provider, which is how the host proved it knew the conversion was required
    while never telling the Coder about it.
    """
    return [
        finding.model_dump(mode="json")
        for finding in audit_publication_exports(
            paths,
            min_bytes=min_bytes,
            require_svg_text=require_svg_text,
        )
    ]


__all__ = [
    "FigureArchetype",
    "ExportFormat",
    "PanelRole",
    "PanelSpec",
    "FigureContract",
    "FigureLayoutHint",
    "FigureRedrawOutcome",
    "JOURNAL_MIN_ANNOTATION_FONT_PT",
    "LAYOUT_REDRAW_HINTS",
    "MAX_LAYOUT_REDRAWS",
    "PALETTE_CLINICAL",
    "make_figure_contract",
    "audit_figure_contract",
    "apply_layout_hint_to_figure",
    "apply_publication_style",
    "coerce_layout_hint",
    "configure_ratio_axis",
    "exposure_distribution_bin_edges",
    "add_panel_label",
    "layout_hint_for_attempt",
    "run_figure_with_layout_redraw",
    "save_publication_figure",
    "supports_layout_hint",
    "audit_publication_exports",
    "audit_publication_exports_json",
]
