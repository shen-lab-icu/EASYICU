"""Deterministic renderer for a closed four-table descriptive figure.

The owner is deliberately narrow: it consumes the canonical cohort-flow,
exposure/outcome-distribution, measurement-missingness, and
measurement-process tables under all-row contracts.  It may derive display
coordinates from values already present in those tables, but it never scans a
run, filters rows, changes a denominator, or fits a model.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import textwrap
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ...contracts.figure_plan import (
    ABSOLUTE_RISK_ASSOCIATION_COMPOSITE_INPUTS,
    BALANCE_ASSOCIATION_COMPOSITE_INPUTS,
    COHORT_BALANCE_ASSOCIATION_COMPOSITE_INPUTS,
    DESCRIPTIVE_COHORT_DISTRIBUTION_COMPOSITE_INPUTS,
)
from ...figures.publication import (
    add_panel_label,
    apply_publication_style,
    draw_interval_rows,
    make_figure_contract,
    save_publication_figure,
    style_category_axis,
    wrap_figure_label,
)
from ...schema import AnalysisStep
from ...figures.display_labels import figure_language_labels, label_lookup
from .bound_variable_display import load_bound_variable_descriptions
from .cohort_flow_figure_executor import render_cohort_flow_axis
from .figure_input_capability import TypedInputCapability
from .typed_input_binding import BoundTypedInput, TypedInputBindingError, load_typed_input, sha256_file
from ._shared import figure_product as _figure_product, method_head as _method_head

COMPOSITE_DESCRIPTIVE_FIGURE_INPUTS = (
    "table:cohort_flow",
    "table:exposure_outcome_distribution",
    "table:missingness_measurement_audit",
    "table:measurement_process_audit",
)
#: The two-table profile: the cohort ledger beside the exposure/outcome
#: distribution, for a descriptive plan whose audit tables are named otherwise.
COMPOSITE_DESCRIPTIVE_COHORT_DISTRIBUTION_FIGURE_INPUTS = (
    DESCRIPTIVE_COHORT_DISTRIBUTION_COMPOSITE_INPUTS
)
COMPOSITE_DESCRIPTIVE_ROBUSTNESS_FIGURE_INPUTS = (
    "table:cohort_flow",
    "table:exposure_outcome_distribution",
    "table:missingness_measurement_audit",
    "table:robustness_summary",
)
COMPOSITE_ASSOCIATION_PUBLICATION_FIGURE_INPUTS = (
    "table:exposure_outcome_distribution",
    "table:adjusted_association_estimates",
    "table:robustness_matrix",
    "table:measurement_missingness",
)
COMPOSITE_ASSOCIATION_SUMMARY_PUBLICATION_FIGURE_INPUTS = (
    "table:exposure_outcome_distribution",
    "table:adjusted_association_estimates",
    "table:robustness_summary",
    "table:measurement_missingness",
)
COMPOSITE_ASSOCIATION_MEASUREMENT_PUBLICATION_FIGURE_INPUTS = (
    "table:exposure_outcome_distribution",
    "table:adjusted_association_estimates",
    "table:missingness_measurement_audit",
    "table:exposure_component_completeness_audit",
)
COMPOSITE_ASSOCIATION_ROBUSTNESS_PUBLICATION_FIGURE_INPUTS = (
    "table:exposure_outcome_distribution",
    "table:adjusted_association_estimates",
    "table:robustness_matrix",
    "table:robustness_summary",
)
COMPOSITE_SOURCE_AWARE_ASSOCIATION_FIGURE_INPUTS = (
    "table:adjusted_association_estimates",
    "table:absolute_risk_context",
    "table:robustness_summary",
    "table:measurement_process_audit",
)
_ASSOCIATION_SENSITIVITY_FIXED_INPUTS = frozenset(
    {
        "table:exposure_outcome_distribution",
        "table:adjusted_association_estimates",
        "table:exposure_component_completeness_audit",
    }
)
_SCIENTIFIC_SENSITIVITY_REQUIRED_COLUMNS = frozenset(
    {
        "analysis_id",
        "is_reference",
        "n_stays",
        "n_events",
        "estimate",
        "ci_low",
        "ci_high",
        "effect_measure",
        "converged",
    }
)

_REQUIRED_COLUMNS = {
    "table:cohort_flow": frozenset({"n_remaining"}),
    "table:table_one": frozenset(
        {
            "variable",
            "group",
            "absolute_standardized_mean_difference",
            "standardized_difference_status",
        }
    ),
    "table:balance_positivity_context": frozenset(
        {
            "variable",
            "absolute_standardized_mean_difference",
            "standardized_difference_status",
        }
    ),
    "table:exposure_outcome_distribution": frozenset(
        {
            "row_role",
            "exposure_level",
            "n_rows",
            "exposure_denominator",
            "exposure_pct",
            "outcome_events",
            "outcome_denominator",
            "outcome_rate_pct",
        }
    ),
    "table:missingness_measurement_audit": frozenset(
        {"variable", "n_total", "missing_n", "missing_pct"}
    ),
    "table:measurement_process_audit": frozenset(
        {"concept", "n_total", "measured_one_n", "eligible_n"}
    ),
    "table:robustness_summary": frozenset(
        {
            "axis",
            "total_specs",
            "converged_specs",
            "non_independent_specs",
            "range_low",
            "range_high",
        }
    ),
    "table:adjusted_association_estimates": frozenset(
        {"fit_status", "estimate", "ci_low", "ci_high", "effect_scale", "model_id"}
    ),
    "table:absolute_risk_context": frozenset(
        {
            "estimate_type",
            "label",
            "n",
            "event_n",
            "estimate",
            "ci_low",
            "ci_high",
        }
    ),
    "table:robustness_matrix": frozenset(
        {"spec_id", "point_estimate", "ci_low", "ci_high", "effect_scale", "converged"}
    ),
    "table:measurement_missingness": frozenset(
        {"variable", "n_total", "missing_n", "missing_pct"}
    ),
    "table:exposure_component_completeness_audit": frozenset(
        {
            "concept",
            "exposure_category",
            "row_role",
            "n_stratum",
            "measured_n",
            "measured_pct",
        }
    ),
}

_COMPOSITE_DESCRIPTIVE_FIGURE_PROFILES = (
    COMPOSITE_DESCRIPTIVE_FIGURE_INPUTS,
    COMPOSITE_DESCRIPTIVE_ROBUSTNESS_FIGURE_INPUTS,
    COMPOSITE_DESCRIPTIVE_COHORT_DISTRIBUTION_FIGURE_INPUTS,
    COMPOSITE_ASSOCIATION_PUBLICATION_FIGURE_INPUTS,
    COMPOSITE_ASSOCIATION_SUMMARY_PUBLICATION_FIGURE_INPUTS,
    COMPOSITE_ASSOCIATION_MEASUREMENT_PUBLICATION_FIGURE_INPUTS,
    COMPOSITE_ASSOCIATION_ROBUSTNESS_PUBLICATION_FIGURE_INPUTS,
    COMPOSITE_SOURCE_AWARE_ASSOCIATION_FIGURE_INPUTS,
    COHORT_BALANCE_ASSOCIATION_COMPOSITE_INPUTS,
    BALANCE_ASSOCIATION_COMPOSITE_INPUTS,
    ABSOLUTE_RISK_ASSOCIATION_COMPOSITE_INPUTS,
)
_COMPOSITE_DESCRIPTIVE_FIGURE_CAPABILITIES = tuple(
    TypedInputCapability(required=frozenset(profile))
    for profile in _COMPOSITE_DESCRIPTIVE_FIGURE_PROFILES
)


def _binding_carries_required_columns(binding: Any, input_key: str) -> bool:
    if not isinstance(binding, Mapping):
        return False
    contract = binding.get("product_contract")
    columns = contract.get("columns") if isinstance(contract, Mapping) else None
    return bool(
        isinstance(columns, list)
        and all(isinstance(column, str) for column in columns)
        and _REQUIRED_COLUMNS[input_key] <= set(columns)
    )


def _association_sensitivity_input(inputs: tuple[str, ...]) -> str | None:
    values = tuple(str(value) for value in inputs)
    extra = [
        value for value in values if value not in _ASSOCIATION_SENSITIVITY_FIXED_INPUTS
    ]
    if (
        len(values) == 4
        and len(values) == len(set(values))
        and _ASSOCIATION_SENSITIVITY_FIXED_INPUTS <= set(values)
        and len(extra) == 1
        and extra[0].startswith("table:")
        and extra[0] not in _REQUIRED_COLUMNS
    ):
        return extra[0]
    return None


def composite_descriptive_figure_executor_owns_step(
    step: AnalysisStep,
    *,
    resolved_bindings: Mapping[str, Any] | None = None,
) -> bool:
    """Own only the exact typed four-table, one-figure contract."""

    products = [_figure_product(value) for value in step.expected_outputs]
    profile = next(
        (
            candidate
            for candidate, capability in zip(
                _COMPOSITE_DESCRIPTIVE_FIGURE_PROFILES,
                _COMPOSITE_DESCRIPTIVE_FIGURE_CAPABILITIES,
            )
            if capability.admits_step(step)
        ),
        None,
    )
    dynamic_sensitivity_input = _association_sensitivity_input(tuple(step.inputs))
    if not (
        step.planned_analysis_role == "auxiliary"
        and _method_head(step.method) == "visualization"
        and (profile is not None or dynamic_sensitivity_input is not None)
        and len(products) == 1
        and products[0] is not None
        and step.trajectory_stability_spec is None
        and isinstance(resolved_bindings, Mapping)
        and set(resolved_bindings) == set(profile or tuple(step.inputs))
    ):
        return False
    if dynamic_sensitivity_input is not None:
        for key in _ASSOCIATION_SENSITIVITY_FIXED_INPUTS:
            if not _binding_carries_required_columns(resolved_bindings.get(key), key):
                return False
        binding = resolved_bindings.get(dynamic_sensitivity_input)
        contract = (
            binding.get("product_contract") if isinstance(binding, Mapping) else None
        )
        columns = contract.get("columns") if isinstance(contract, Mapping) else None
        return bool(
            isinstance(columns, list)
            and _SCIENTIFIC_SENSITIVITY_REQUIRED_COLUMNS <= set(columns)
        )
    assert profile is not None
    return all(
        _binding_carries_required_columns(resolved_bindings.get(key), key)
        for key in profile
    )


def composite_descriptive_figure_consumed_input_keys(
    step: AnalysisStep,
) -> tuple[str, ...]:
    for profile, capability in zip(
        _COMPOSITE_DESCRIPTIVE_FIGURE_PROFILES,
        _COMPOSITE_DESCRIPTIVE_FIGURE_CAPABILITIES,
    ):
        if capability.admits_step(step):
            return profile
    if _association_sensitivity_input(tuple(step.inputs)) is not None:
        return tuple(str(value) for value in step.inputs)
    return ()


def composite_descriptive_figure_executor_code(
    step: AnalysisStep,
    *,
    display_labels: Mapping[str, str] | None = None,
) -> str:
    product = (
        _figure_product(step.expected_outputs[0]) if step.expected_outputs else None
    )
    if product is None:
        raise ValueError("composite descriptive figure has no safe figure product")
    return textwrap.dedent(
        f"""
        import os
        from pathlib import Path

        from easyicu.research_agent.execution.runners.composite_descriptive_figure_executor import (
            run_composite_descriptive_figure,
        )

        run_composite_descriptive_figure(
            out_dir=Path(os.environ["STEP_OUT_DIR"]),
            run_dir=Path(os.environ["EASYICU_RUN_DIR"]),
            resolved_inputs=Path(os.environ["EASYICU_RESOLVED_INPUTS_JSON"]),
            step_id={step.step_id!r},
            figure_product={product!r},
            input_keys={composite_descriptive_figure_consumed_input_keys(step)!r},
            display_labels={dict(display_labels or {})!r},
            panel_placements={{{", ".join(f"{panel.panel_id!r}: {panel.placement!r}" for panel in step.figure_panels)}}},
        )
        """
    ).strip()


def _load_inputs(
    *,
    run_dir: Path,
    resolved_inputs: Path | Mapping[str, Any],
    step_id: str,
    input_keys: tuple[str, ...],
) -> dict[str, BoundTypedInput]:
    bound = {
        key: load_typed_input(
            input_key=key,
            run_dir=run_dir,
            resolved_inputs=resolved_inputs,
            step_id=step_id,
            expected_declared_kind="table",
            expected_evidence_kind="table",
            require_consumption_contract=True,
            minimum_row_count=1,
            text_columns=("exposure_level",) if key == "table:exposure_outcome_distribution" else (),
        )
        for key in input_keys
    }
    distribution = bound.get("table:exposure_outcome_distribution")
    if distribution is not None:
        frame = distribution.frame
        if "exposure_column" in frame and frame["exposure_column"].nunique(dropna=False) > 1:
            raise TypedInputBindingError(
                "product_identity_mismatch",
                "exposure_column must agree across all exposure/outcome distribution rows",
            )
    return bound


def _finite_series(frame: pd.DataFrame, column: str) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"{column!r} must contain only finite numeric values")
    return values.astype(float)


def _integer_series(frame: pd.DataFrame, column: str) -> pd.Series:
    values = _finite_series(frame, column)
    if not np.isclose(values, np.rint(values), rtol=0.0, atol=1e-9).all():
        raise ValueError(f"{column!r} must contain only integer-like values")
    return values.astype("int64")


def _assert_percentage(
    *,
    reported: pd.Series,
    numerator: pd.Series,
    denominator: pd.Series,
    label: str,
) -> None:
    if (
        (denominator <= 0).any()
        or (numerator < 0).any()
        or (numerator > denominator).any()
    ):
        raise ValueError(f"{label} counts do not nest within positive denominators")
    expected = 100.0 * numerator.astype(float) / denominator.astype(float)
    # Source tables may persist percentages rounded to six decimal places.
    if not np.isclose(reported, expected, rtol=0.0, atol=5e-6).all():
        raise ValueError(f"{label} does not reconcile to its counts and denominators")


def _reader_label(value: Any) -> str:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return "Variable"
    return re.sub(r"[_\s]+", " ", str(value).strip()) or "Variable"


def _exposure_labels(levels: pd.DataFrame, display_labels: Mapping[str, str]) -> list[str]:
    """Preserve raw identities and apply the distribution's missing-token convention.

    Nulls and blank/NA/N/A/NaN/null/<NA>/unknown tokens denote missingness.
    ``None`` is a known category (for example, no drug); producers must encode
    dictionary-declared missing categories as nulls or these explicit tokens.
    """

    column = str(levels.iloc[0].get("exposure_column") or "exposure")
    numeric = (pd.api.types.is_numeric_dtype(levels["exposure_level"])
               and not pd.api.types.is_bool_dtype(levels["exposure_level"]))
    labels = []
    for value in levels["exposure_level"]:
        if (pd.isna(value) or str(value).strip().casefold() in
                {"", "na", "n/a", "nan", "null", "<na>", "unknown"}
                or (numeric and not np.isfinite(value))):
            raise ValueError("missing or unknown exposure level cannot be drawn as a known group")
        level = str(value)
        # CSV preserves text while parquet retains numeric dtypes. Offer the
        # same integer display alias for 10.0 on either path, after the raw key;
        # leading-zero and scientific-notation identities stay literal.
        integer = re.fullmatch(r"(-?(?:0|[1-9][0-9]*))\.0+", level)
        alias = str(int(integer[1])) if integer else level
        labels.append(display_labels.get(
            f"{column}={level}",
            display_labels.get(f"{column}={alias}", _reader_label(level)),
        ))
    if len(set(labels)) != len(labels):
        raise ValueError("exposure labels must be unique for distinct source rows")
    return labels


def _write_exact_source(bound: BoundTypedInput, *, out_dir: Path) -> str:
    source = bound.frame.copy()
    source.insert(0, "source_row_index", source.index.astype(int))
    source.insert(1, "source_table", bound.path.name)
    name = f"{bound.product}_source_data.csv"
    source.to_csv(out_dir / name, index=False)
    return name


def _validated_levels(
    distribution: pd.DataFrame, display_labels: Mapping[str, str]
) -> tuple[pd.DataFrame, list[str]]:
    """Exposure-level rows with integer counts and reconciled percentages."""

    levels = distribution.loc[
        distribution["row_role"].astype(str).eq("exposure_level")
    ].copy()
    if levels.empty:
        raise ValueError("exposure/outcome distribution has no exposure-level rows")
    labels = _exposure_labels(levels, dict(display_labels or {}))
    levels["n_rows"] = _integer_series(levels, "n_rows")
    levels["exposure_denominator"] = _integer_series(levels, "exposure_denominator")
    levels["outcome_events"] = _integer_series(levels, "outcome_events")
    levels["outcome_denominator"] = _integer_series(levels, "outcome_denominator")
    levels["exposure_pct"] = _finite_series(levels, "exposure_pct")
    levels["outcome_rate_pct"] = _finite_series(levels, "outcome_rate_pct")
    _assert_percentage(
        reported=levels["exposure_pct"],
        numerator=levels["n_rows"],
        denominator=levels["exposure_denominator"],
        label="exposure percentage",
    )
    _assert_percentage(
        reported=levels["outcome_rate_pct"],
        numerator=levels["outcome_events"],
        denominator=levels["outcome_denominator"],
        label="outcome percentage",
    )
    return levels, labels


def _cohort_flow_labels(flow: pd.DataFrame, display_labels: Mapping[str, str]) -> list[str]:
    labels = []
    for index, row in flow.iterrows():
        concept = row.get("concept_id")
        predicate = row.get("predicate_kind")
        if concept is not None and not pd.isna(concept):
            labels.append(label_lookup(concept, display_labels) or _reader_label(concept))
        elif predicate is not None and not pd.isna(predicate):
            labels.append(_reader_label(predicate))
        else:
            labels.append(f"Cohort step {index + 1}")
    return labels


def _qa_line_width_pt(text: str, font_size: float) -> float:
    """Conservative SVG text-width estimate aligned with visual_qa."""
    width = 0.0
    for ch in text:
        if ch.isspace():
            width += 0.32
        elif ord(ch) > 127:
            width += 0.95
        elif ch in ".,:;|!ilI[]()'`":
            width += 0.28
        elif ch in "MW@%#":
            width += 0.82
        else:
            width += 0.56
    return max(width * font_size, font_size * 0.5)


def _effective_line_px(text: str, *, renderer: Any, font: Any, dpi: float) -> float:
    measured, _, _ = renderer.get_text_width_height_descent(text, font, False)
    qa_px = _qa_line_width_pt(text, float(font.get_size_in_points())) * dpi / 72.0
    return max(float(measured), qa_px)


def _wrap_label_pixel_width(
    text: str,
    *,
    renderer: Any,
    font: Any,
    max_px: float,
    dpi: float,
) -> str:
    """Wrap ``text`` by rendered/QA pixel width; return short text untouched."""
    if not text or max_px <= 0:
        return text
    if "\n" not in text and _effective_line_px(text, renderer=renderer, font=font, dpi=dpi) <= max_px:
        return text
    target = max(max_px, 16.0)
    wrapped = wrap_figure_label(text, renderer=renderer, font=font, width=target)
    for factor in (0.90, 0.82, 0.74):
        if all(
            _effective_line_px(line, renderer=renderer, font=font, dpi=dpi) <= max_px
            for line in wrapped.splitlines()
        ):
            return wrapped
        wrapped = wrap_figure_label(
            text, renderer=renderer, font=font, width=max(target * factor, 16.0)
        )
    return wrapped


def _has_midword_split(original: str, wrapped: str) -> bool:
    orig_words = [token for token in original.split() if len(token) <= 22]
    wrapped_words = set(wrapped.split())
    return any(token not in wrapped_words for token in orig_words)


def _fit_horizontal_category_labels(
    *,
    fig: Any,
    axes_list: list[Any],
    raw_labels: list[str],
    annotation_texts: list[str],
    grid: Any | None = None,
    left_in: float | None = None,
    base_tick_fs: float = 6.5,
    min_tick_fs: float = 5.5,
    base_ann_fs: float = 5.8,
    min_ann_fs: float = 5.0,
    max_lines: int = 3,
) -> tuple[list[str], float, float]:
    """Fit horizontal category ticks & bar annotations via pixel-wrap, shrink, then widen."""
    from matplotlib.font_manager import FontProperties

    n_levels = max(len(raw_labels), 1)
    tick_fs = base_tick_fs
    ann_fs = base_ann_fs
    wrapped = list(raw_labels)

    for _attempt in range(5):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        dpi = float(fig.dpi)
        ax_w_px = min(float(ax.get_window_extent(renderer).width) for ax in axes_list)
        # Axes span (-0.55, n_levels - 0.45) => data span is n_levels + 0.10.
        pitch_px = ax_w_px / max(n_levels + 0.10, 1.0)
        # Keep >=20% inter-slot whitespace so even conservative SVG QA estimates never overlap.
        slot_px = pitch_px * 0.80

        ann_fs = base_ann_fs
        ann_fits = True
        if annotation_texts:
            while True:
                ann_font = FontProperties(size=ann_fs)
                max_ann_px = max(
                    _effective_line_px(t, renderer=renderer, font=ann_font, dpi=dpi)
                    for t in annotation_texts
                )
                if max_ann_px <= slot_px:
                    ann_fits = True
                    break
                if ann_fs - 0.2 >= min_ann_fs - 1e-6:
                    ann_fs = round(ann_fs - 0.2, 2)
                else:
                    ann_fits = False
                    break

        tick_fs = base_tick_fs
        tick_fits = False
        while True:
            tick_font = FontProperties(size=tick_fs)
            candidate = [
                _wrap_label_pixel_width(
                    lbl, renderer=renderer, font=tick_font, max_px=slot_px, dpi=dpi
                )
                for lbl in raw_labels
            ]
            too_tall = any(len(c.splitlines()) > max_lines for c in candidate)
            split_word = any(
                _has_midword_split(orig, c) for orig, c in zip(raw_labels, candidate)
            )
            wide_line = any(
                _effective_line_px(line, renderer=renderer, font=tick_font, dpi=dpi)
                > pitch_px * 0.86
                for c in candidate
                for line in c.splitlines()
            )
            wrapped = candidate
            if not too_tall and not split_word and not wide_line:
                tick_fits = True
                break
            if tick_fs - 0.25 >= min_tick_fs - 1e-6:
                tick_fs = round(tick_fs - 0.25, 2)
            else:
                break

        if ann_fits and tick_fits:
            break

        # Worst-case guard: widen the figure (and right column when grid is given).
        cur_w, cur_h = fig.get_size_inches()
        needed_slot_px = slot_px * 1.28
        if annotation_texts and not ann_fits:
            ann_font = FontProperties(size=min_ann_fs)
            max_ann_px = max(
                _effective_line_px(t, renderer=renderer, font=ann_font, dpi=dpi)
                for t in annotation_texts
            )
            needed_slot_px = max(needed_slot_px, max_ann_px * 1.08)
        if not tick_fits:
            tick_font = FontProperties(size=min_tick_fs)
            max_word_px = max(
                (
                    _effective_line_px(w, renderer=renderer, font=tick_font, dpi=dpi)
                    for lbl in raw_labels
                    for w in lbl.split()
                    if len(w) <= 22
                ),
                default=0.0,
            )
            max_lbl_px = max(
                _effective_line_px(lbl, renderer=renderer, font=tick_font, dpi=dpi)
                for lbl in raw_labels
            )
            needed_slot_px = max(
                needed_slot_px,
                max_word_px * 1.08,
                (max_lbl_px / max(max_lines - 0.25, 1.0)) * 1.08,
            )
        extra_ax_in = max(
            0.65,
            ((needed_slot_px / 0.80) * (n_levels + 0.10) - ax_w_px) / dpi,
        )
        new_w = min(cur_w + extra_ax_in, 14.5)
        if new_w <= cur_w + 1e-3:
            break
        fig.set_size_inches(new_w, cur_h, forward=False)
        if grid is not None and left_in is not None:
            right_in = max(new_w - left_in, 3.0)
            grid.set_width_ratios([left_in, right_in])

    for ax in axes_list:
        ax.set_xticks(np.arange(len(wrapped)), wrapped, fontsize=tick_fs)
    return wrapped, tick_fs, ann_fs


def _wrap_y_axis_labels(ax: Any, *, max_px: float, fontsize: float = 5.8) -> int:
    """Wrap horizontal-bar y-tick labels by pixel width; returns max line count."""
    from matplotlib.font_manager import FontProperties

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi = float(fig.dpi)
    font = FontProperties(size=fontsize)
    ticks = [tick.get_text() for tick in ax.get_yticklabels()]
    wrapped = [
        _wrap_label_pixel_width(lbl, renderer=renderer, font=font, max_px=max_px, dpi=dpi)
        for lbl in ticks
    ]
    ax.set_yticks(ax.get_yticks(), wrapped, fontsize=fontsize)
    return max((len(lbl.splitlines()) for lbl in wrapped), default=1)


def _render_cohort_distribution_figure(
    *,
    bound: Mapping[str, BoundTypedInput],
    out_dir: Path,
    step_id: str,
    figure_product: str,
    input_keys: tuple[str, ...],
    display_labels: Mapping[str, str],
) -> dict[str, Any]:
    """One descriptive main figure: cohort ledger plus exposure and outcome.

    Panel A is the bound cohort ledger; panel B the share of the cohort in each
    exposure level; panel C the observed, unadjusted outcome proportion in that
    level with its bound numerator and denominator.  Every shown value is a
    bound estimate or the arithmetic ratio of a shown numerator and denominator.
    """

    import matplotlib.pyplot as plt

    flow = bound["table:cohort_flow"].frame.copy()
    levels, labels = _validated_levels(
        bound["table:exposure_outcome_distribution"].frame.copy(), display_labels
    )
    remaining = _integer_series(flow, "n_remaining")
    if (remaining < 0).any():
        raise ValueError("cohort-flow counts must be non-negative")

    source_files = [
        _write_exact_source(bound[key], out_dir=out_dir) for key in input_keys
    ]
    evidence = {key: str(item.evidence_id or "") for key, item in bound.items()}

    flow_labels = _cohort_flow_labels(flow, display_labels)
    n_levels = len(levels)
    max_label_chars = max((len(lbl) for lbl in labels), default=0)
    max_flow_chars = max((len(lbl) for lbl in flow_labels), default=0)
    exp_ann_texts = [f"n={int(count)}" for count in levels["n_rows"]]
    out_ann_texts = [
        f"{int(events)}/{int(total)}"
        for events, total in zip(levels["outcome_events"], levels["outcome_denominator"])
    ]

    # Dynamic figure dimensions and panel ratios from label lengths, level count,
    # and cohort-ledger length rather than fixed dimensions.
    if n_levels <= 2 and max_label_chars <= 18 and max_flow_chars <= 30:
        left_in = 3.85
        right_in = 3.35
        fig_w = 7.2
        fig_h = 4.6
    else:
        left_in = 3.45 if max_flow_chars <= 36 else 3.70
        slot_target_in = max(
            0.88,
            min(1.65, 0.036 * max_label_chars + 0.35),
        )
        right_in = max(3.65, min(6.6, n_levels * slot_target_in + 0.72))
        fig_w = max(7.2, left_in + right_in)
        extra_lines_est = 1 if max_label_chars > 18 or n_levels >= 3 else 0
        if max_label_chars > 30 or n_levels >= 4:
            extra_lines_est = 2
        fig_h = max(4.8, 4.4 + 0.45 * extra_lines_est + max(0, len(flow) - 4) * 0.25)

    palette = apply_publication_style(font_size=7.0)
    fig = plt.figure(figsize=(fig_w, fig_h), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=[left_in, right_in])

    ax_flow = fig.add_subplot(grid[:, 0])
    ax_flow.set_axis_off()
    ax_flow.set_title("Cohort accounting", loc="left", pad=12)
    add_panel_label(ax_flow, "A", x=-0.12, y=1.04)

    positions = np.arange(n_levels)
    ax_b = fig.add_subplot(grid[0, 1])
    ax_b.bar(positions, levels["exposure_pct"], 0.6, color=palette["blue"])
    ax_b.set_xlim(-0.55, n_levels - 0.45)
    ax_b.set_xticks(positions, labels)
    max_exp_pct = float(levels["exposure_pct"].max())
    exp_ylim = max(114.0, min(max_exp_pct * 1.18, 122.0))
    ax_b.set_ylim(0, exp_ylim)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_ylabel("Cohort share (%)")
    ax_b.set_title("Exposure distribution", loc="left", pad=12)
    add_panel_label(ax_b, "B", x=-0.2, y=1.04)

    ax_c = fig.add_subplot(grid[1, 1])
    ax_c.bar(positions, levels["outcome_rate_pct"], 0.6, color=palette["orange"])
    ax_c.set_xlim(-0.55, n_levels - 0.45)
    ax_c.set_xticks(positions, labels)
    max_out_pct = float(levels["outcome_rate_pct"].max())
    ceiling = max(max_out_pct * 1.35, 6.0)
    if max_out_pct > 80.0:
        ceiling = max(ceiling, max_out_pct * 1.18)
    out_ylim = min(ceiling, 122.0)
    ax_c.set_ylim(0, out_ylim)
    if out_ylim > 100.0:
        ax_c.set_yticks([t for t in ax_c.get_yticks() if 0.0 <= t <= 100.0])
    ax_c.set_ylabel("Observed outcome (%)")
    ax_c.set_title("Observed outcome by exposure", loc="left", pad=12)
    add_panel_label(ax_c, "C", x=-0.2, y=1.04)

    wrapped_labels, _tick_fs, ann_fs = _fit_horizontal_category_labels(
        fig=fig,
        axes_list=[ax_b, ax_c],
        raw_labels=labels,
        annotation_texts=[*exp_ann_texts, *out_ann_texts],
        grid=grid,
        left_in=left_in,
    )
    max_wrapped_lines = max((len(lbl.splitlines()) for lbl in wrapped_labels), default=1)
    if max_wrapped_lines >= 2:
        cur_w, cur_h = fig.get_size_inches()
        min_h = 4.6 + 0.38 * (max_wrapped_lines - 1)
        if cur_h < min_h:
            fig.set_size_inches(cur_w, min_h, forward=False)

    # Place bar annotations strictly outside bars with a minimum point offset.
    for x, pct, text in zip(positions, levels["exposure_pct"], exp_ann_texts):
        ax_b.annotate(
            text,
            xy=(float(x), float(pct)),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=ann_fs,
            annotation_clip=False,
        )
    for x, pct, text in zip(positions, levels["outcome_rate_pct"], out_ann_texts):
        ax_c.annotate(
            text,
            xy=(float(x), float(pct)),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=ann_fs,
            annotation_clip=False,
        )

    # Settle constrained_layout before drawing cohort flow so Panel A measures
    # its true post-layout box dimensions.
    fig.canvas.draw()
    render_cohort_flow_axis(ax_flow, flow, flow_labels, compact=True)

    flow_key, distribution_key = input_keys
    panel_specs = [
        (
            "cohort_accounting",
            "Cohort accounting",
            "cohort_accounting",
            "cohort_accounting",
            "cohort_flow",
            flow_key,
            "This panel renders every recorded eligibility step of the bound cohort ledger.",
        ),
        (
            "exposure_prevalence",
            "Exposure distribution",
            "distribution",
            "distribution",
            "prevalence_panel",
            distribution_key,
            "This panel renders the cohort share in every exposure level from the bound distribution table.",
        ),
        (
            "outcome_absolute_risk",
            "Observed outcome by exposure",
            "descriptive_result",
            "descriptive_result",
            "point_absolute_risk",
            distribution_key,
            "This panel renders the observed outcome proportion in every exposure level from the bound distribution table.",
        ),
    ]
    contract = make_figure_contract(
        figure_id=f"figure:{figure_product}",
        core_claim=(
            "The bound cohort ledger and the exposure/outcome distribution "
            "state who was analysed, how the cohort divides by exposure, and "
            "the observed outcome in each exposure level."
        ),
        archetype="quantitative_grid",
        width_mm=float(fig.get_figwidth()) * 25.4,
        height_mm=float(fig.get_figheight()) * 25.4,
        panels=[
            {
                "panel_id": panel_id,
                "title": title,
                "role": role,
                "article_role": article_role,
                "chart_type": chart_type,
                "claim": claim,
                "evidence_ids": [eid for eid in (evidence[source],) if eid],
                "metadata": {
                    "source_products": [source],
                    "source_data": [f"{source.partition(':')[2]}_source_data.csv"],
                },
            }
            for panel_id, title, role, article_role, chart_type, source, claim in panel_specs
        ],
        source_data=source_files,
        statistics_note=(
            "All source rows and original value columns are preserved. "
            "Displayed percentages are bound estimates or arithmetic ratios of "
            "the shown bound numerator and denominator; no model is fit."
        ),
        reader_caption=(
            "(A) Cohort accounting: records remaining after each recorded "
            "eligibility step of the bound cohort ledger. (B) Exposure "
            "distribution: the share of the cohort in each exposure level, "
            "with the number of records. (C) Observed outcome by exposure: "
            "events over records in each exposure level, unadjusted. Values "
            "are read from the registered tables; the figure fits no model "
            "and applies no further selection."
        ),
    )
    outputs = save_publication_figure(
        fig,
        out_dir / figure_product,
        contract=contract,
        formats=("png", "svg", "pdf", "tiff"),
        dpi=300,
        pad_inches=0.12,
    )
    plt.close(fig)

    for item in bound.values():
        if sha256_file(item.path) != item.sha256:
            raise ValueError(f"typed input changed while rendering: {item.input_key}")
    figure_files = [path.name for key, path in outputs.items() if key != "contract"]
    summary = {
        "step_id": step_id,
        "status": "ok",
        "analysis_status": "ok",
        "method": "deterministic_composite_descriptive_figure",
        "analysis_family": "descriptive",
        "deterministic_standard_analysis": "composite_descriptive_figure",
        "rendering_only": True,
        "source_inputs": list(input_keys),
        "input_bindings": [
            {
                "input_key": key,
                "evidence_id": item.evidence_id,
                "sha256": item.sha256,
                "loaded": True,
                "row_count": item.row_count,
            }
            for key, item in bound.items()
        ],
        "source_data_files": source_files,
        "figure_files": figure_files,
        "figure_path": f"{figure_product}.png",
        "figure_contract": f"{figure_product}.figure_contract.json",
        "contract_files": [f"{figure_product}.figure_contract.json"],
        "output_files": {f"figure:{figure_product}": f"{figure_product}.png"},
    }
    (out_dir / "step_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def run_composite_descriptive_figure(
    *,
    out_dir: Path,
    run_dir: Path,
    resolved_inputs: Path | Mapping[str, Any],
    step_id: str,
    figure_product: str,
    input_keys: tuple[str, ...] = COMPOSITE_DESCRIPTIVE_FIGURE_INPUTS,
    display_labels: Mapping[str, str] | None = None,
    panel_placements: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Render four source-bound descriptive panels without model-authored code."""

    if _figure_product(f"figure:{figure_product}") is None:
        raise ValueError("unsafe or malformed figure product id")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bound = _load_inputs(
        run_dir=Path(run_dir),
        resolved_inputs=resolved_inputs,
        step_id=step_id,
        input_keys=input_keys,
    )
    descriptions = load_bound_variable_descriptions(run_dir=Path(run_dir), resolved_inputs=resolved_inputs)
    display_labels = figure_language_labels({**descriptions, **(display_labels or {})}, descriptions)
    sensitivity_key = _association_sensitivity_input(tuple(input_keys))
    for key, item in bound.items():
        required = (
            _SCIENTIFIC_SENSITIVITY_REQUIRED_COLUMNS
            if key == sensitivity_key
            else _REQUIRED_COLUMNS[key]
        )
        missing = required - set(item.frame.columns)
        if missing:
            raise ValueError(f"{key} is missing required columns: {sorted(missing)!r}")

    if (
        tuple(input_keys)
        in {
            COMPOSITE_ASSOCIATION_PUBLICATION_FIGURE_INPUTS,
            COMPOSITE_ASSOCIATION_SUMMARY_PUBLICATION_FIGURE_INPUTS,
            COMPOSITE_ASSOCIATION_MEASUREMENT_PUBLICATION_FIGURE_INPUTS,
            COMPOSITE_ASSOCIATION_ROBUSTNESS_PUBLICATION_FIGURE_INPUTS,
            COMPOSITE_SOURCE_AWARE_ASSOCIATION_FIGURE_INPUTS,
            COHORT_BALANCE_ASSOCIATION_COMPOSITE_INPUTS,
            BALANCE_ASSOCIATION_COMPOSITE_INPUTS,
            ABSOLUTE_RISK_ASSOCIATION_COMPOSITE_INPUTS,
        }
        or sensitivity_key is not None
    ):
        from .association_publication_figure_renderer import (
            render_association_publication_figure,
        )

        return render_association_publication_figure(
            bound=bound,
            out_dir=out_dir,
            step_id=step_id,
            figure_product=figure_product,
            input_keys=input_keys,
            display_labels=display_labels,
            panel_placements=panel_placements,
        )

    if tuple(input_keys) == COMPOSITE_DESCRIPTIVE_COHORT_DISTRIBUTION_FIGURE_INPUTS:
        return _render_cohort_distribution_figure(
            bound=bound,
            out_dir=out_dir,
            step_id=step_id,
            figure_product=figure_product,
            input_keys=tuple(input_keys),
            display_labels=display_labels,
        )

    flow = bound["table:cohort_flow"].frame.copy()
    distribution = bound["table:exposure_outcome_distribution"].frame.copy()
    missingness = bound["table:missingness_measurement_audit"].frame.copy()
    process = (
        bound["table:measurement_process_audit"].frame.copy()
        if "table:measurement_process_audit" in bound
        else None
    )
    robustness = (
        bound["table:robustness_summary"].frame.copy()
        if "table:robustness_summary" in bound
        else None
    )

    levels, labels = _validated_levels(distribution, dict(display_labels or {}))
    missingness["n_total"] = _integer_series(missingness, "n_total")
    missingness["missing_n"] = _integer_series(missingness, "missing_n")
    missingness["missing_pct"] = _finite_series(missingness, "missing_pct")
    _assert_percentage(
        reported=missingness["missing_pct"],
        numerator=missingness["missing_n"],
        denominator=missingness["n_total"],
        label="missingness percentage",
    )
    process_display_pct = None
    if process is not None:
        process["n_total"] = _integer_series(process, "n_total")
        process["measured_one_n"] = _integer_series(process, "measured_one_n")
        if (process["n_total"] <= 0).any() or (
            process["measured_one_n"] > process["n_total"]
        ).any():
            raise ValueError(
                "measurement-process counts do not nest within denominators"
            )
        process_display_pct = 100.0 * process["measured_one_n"] / process["n_total"]
    if robustness is not None:
        for column in ("total_specs", "converged_specs", "non_independent_specs"):
            robustness[column] = _integer_series(robustness, column)
        robustness["range_low"] = _finite_series(robustness, "range_low")
        robustness["range_high"] = _finite_series(robustness, "range_high")
        if (
            (robustness["total_specs"] <= 0).any()
            or (robustness["converged_specs"] < 0).any()
            or (robustness["converged_specs"] > robustness["total_specs"]).any()
            or (robustness["non_independent_specs"] < 0).any()
            or (robustness["non_independent_specs"] > robustness["total_specs"]).any()
            or (robustness["range_low"] > robustness["range_high"]).any()
        ):
            raise ValueError("robustness summary counts or ranges are inconsistent")

    source_files = [
        _write_exact_source(bound[key], out_dir=out_dir) for key in input_keys
    ]
    evidence = {key: str(item.evidence_id or "") for key, item in bound.items()}

    palette = apply_publication_style(font_size=7.0)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.0), constrained_layout=True)

    ax_flow = axes[0, 0]
    remaining = _integer_series(flow, "n_remaining")
    if (remaining < 0).any():
        raise ValueError("cohort-flow counts must be non-negative")
    flow_labels = _cohort_flow_labels(flow, display_labels)
    ax_flow.set_axis_off()
    ax_flow.set_title("Cohort accounting", loc="left", pad=12)
    add_panel_label(ax_flow, "A", x=-0.12, y=1.04)

    ax_b = axes[0, 1]
    positions = np.arange(len(levels))
    width = 0.36
    ax_b.bar(
        positions - width / 2,
        levels["exposure_pct"],
        width,
        label="Cohort share",
        color=palette["blue"],
    )
    ax_b.bar(
        positions + width / 2,
        levels["outcome_rate_pct"],
        width,
        label="Outcome rate",
        color=palette["orange"],
    )
    ax_b.set_xlim(-0.55, len(levels) - 0.45)
    ax_b.set_xticks(positions, labels)
    max_bar = max(
        float(levels["exposure_pct"].max()),
        float(levels["outcome_rate_pct"].max()),
    )
    ax_b.set_ylim(0, min(max(max_bar * 1.28, 15.0), 122.0))
    if ax_b.get_ylim()[1] > 100.0:
        ax_b.set_yticks([t for t in ax_b.get_yticks() if 0.0 <= t <= 100.0])
    ax_b.set_ylabel("Percent")
    ax_b.set_title("Exposure and observed outcome", loc="left", pad=12)
    ax_b.legend(frameon=False, fontsize=6.2)
    add_panel_label(ax_b, "B", x=-0.12, y=1.04)

    missing_order = missingness.sort_values("missing_pct", ascending=True)
    missing_label_column = "label" if "label" in missing_order.columns else "variable"
    ax_c = axes[1, 0]
    positions = np.arange(len(missing_order))
    ax_c.barh(positions, missing_order["missing_pct"], color=palette["orange"])
    ax_c.set_yticks(
        positions,
        [_reader_label(value) for value in missing_order[missing_label_column]],
        fontsize=5.8,
    )
    ax_c.set_xlim(0, 100)
    ax_c.set_xlabel("Missing (%)")
    ax_c.set_title("Measurement missingness", loc="left", pad=12)
    add_panel_label(ax_c, "C", x=-0.12, y=1.04)

    ax_d = axes[1, 1]
    if process is not None and process_display_pct is not None:
        process_order = process.assign(_display_pct=process_display_pct).sort_values(
            "_display_pct", ascending=True
        )
        positions = np.arange(len(process_order))
        ax_d.barh(positions, process_order["_display_pct"], color=palette["blue_soft"])
        ax_d.set_yticks(
            positions,
            [_reader_label(value) for value in process_order["concept"]],
            fontsize=5.8,
        )
        ax_d.set_xlim(0, 100)
        ax_d.set_xlabel("Measured at least once (%)")
        panel_d_title = "Measurement process"
        panel_d_role = "data_quality"
        panel_d_input = "table:measurement_process_audit"
    elif robustness is not None:
        positions = np.arange(len(robustness))
        centres = (robustness["range_low"] + robustness["range_high"]) / 2.0
        draw_interval_rows(
            ax_d, centres, robustness["range_low"], robustness["range_high"], positions,
            palette=palette, color="blue",
        )
        style_category_axis(ax_d)
        ax_d.set_yticks(
            positions,
            [
                f"{_reader_label(row.axis)} ({int(row.converged_specs)}/{int(row.total_specs)})"
                for row in robustness.itertuples(index=False)
            ],
            fontsize=5.8,
        )
        ax_d.set_xlabel("Estimate range")
        panel_d_title = "Robustness range"
        panel_d_role = "robustness"
        panel_d_input = "table:robustness_summary"
    else:  # pragma: no cover - guarded by the typed profile
        raise ValueError("unsupported composite descriptive input profile")
    ax_d.set_title(panel_d_title, loc="left", pad=12)
    add_panel_label(ax_d, "D", x=-0.12, y=1.04)

    # Wrap long horizontal-bar y-labels before fitting Panel B x-ticks so
    # sibling columns do not crush Panel A or Panel B.
    max_y_px = min(float(fig.bbox.width) * 0.19, float(fig.dpi) * 1.40)
    c_lines = _wrap_y_axis_labels(ax_c, max_px=max_y_px, fontsize=5.8)
    d_lines = _wrap_y_axis_labels(ax_d, max_px=max_y_px, fontsize=5.8)
    _fit_horizontal_category_labels(
        fig=fig,
        axes_list=[ax_b],
        raw_labels=labels,
        annotation_texts=[],
    )
    if max(c_lines, d_lines) > 1:
        cur_w, cur_h = fig.get_size_inches()
        row_count = max(len(missing_order), len(ax_d.get_yticks()))
        min_bottom_h = 3.5 + 0.16 * row_count * max(c_lines, d_lines)
        if cur_h < 3.5 + min_bottom_h:
            fig.set_size_inches(cur_w, 3.5 + min_bottom_h, forward=False)

    fig.canvas.draw()
    render_cohort_flow_axis(ax_flow, flow, flow_labels, compact=True)

    panel_specs = [
        (
            "A",
            "Cohort accounting",
            "cohort_accounting",
            [COMPOSITE_DESCRIPTIVE_FIGURE_INPUTS[0]],
        ),
        (
            "B",
            "Exposure and observed outcome",
            "descriptive_result",
            [COMPOSITE_DESCRIPTIVE_FIGURE_INPUTS[1]],
        ),
        (
            "C",
            "Measurement missingness",
            "data_quality",
            [COMPOSITE_DESCRIPTIVE_FIGURE_INPUTS[2]],
        ),
        ("D", panel_d_title, panel_d_role, [panel_d_input]),
    ]
    contract = make_figure_contract(
        figure_id=f"figure:{figure_product}",
        core_claim=(
            "The bound cohort accounting, descriptive exposure/outcome, and "
            "measurement-quality tables provide a traceable overview of the "
            "analysed population and its observability."
        ),
        archetype="quantitative_grid",
        width_mm=float(fig.get_figwidth()) * 25.4,
        height_mm=float(fig.get_figheight()) * 25.4,
        panels=[
            {
                "panel_id": panel_id,
                "title": title,
                "role": role,
                "claim": f"This panel renders every row of {sources[0]}.",
                "evidence_ids": [evidence[sources[0]]],
                "metadata": {
                    "source_products": sources,
                    "source_data": [f"{sources[0].partition(':')[2]}_source_data.csv"],
                },
            }
            for panel_id, title, role, sources in panel_specs
        ],
        source_data=source_files,
        statistics_note=(
            "All source rows and original value columns are preserved. "
            "Displayed percentages are either bound estimates or arithmetic "
            "ratios of the shown bound numerator and denominator; no model is fit."
        ),
        # The promoted publication figure carries this legend into the
        # manuscript, which rejects a reader figure without one.
        reader_caption=(
            "(A) Cohort accounting: records remaining after each recorded "
            "eligibility step of the bound cohort ledger. "
            "(B) Exposure and observed outcome: the share of the cohort in each "
            "exposure level and the observed, unadjusted outcome rate in that "
            "level. (C) Measurement missingness: the percentage of records "
            "without a recorded value for each analysis variable. "
            + (
                "(D) Measurement process: the percentage of records with at "
                "least one recorded measurement of each variable. "
                if panel_d_role == "data_quality"
                else "(D) Robustness range: the range of the estimate on each "
                "sensitivity axis, labelled with converged of total "
                "specifications. "
            )
            + "Values are read from the registered tables; the figure fits no "
            "model and applies no further selection."
        ),
    )
    outputs = save_publication_figure(
        fig,
        out_dir / figure_product,
        contract=contract,
        formats=("png", "svg", "pdf", "tiff"),
        dpi=300,
        pad_inches=0.12,
    )
    plt.close(fig)

    for item in bound.values():
        if sha256_file(item.path) != item.sha256:
            raise ValueError(f"typed input changed while rendering: {item.input_key}")
    figure_files = [path.name for key, path in outputs.items() if key != "contract"]
    summary = {
        "step_id": step_id,
        "status": "ok",
        "analysis_status": "ok",
        "method": "deterministic_composite_descriptive_figure",
        "analysis_family": "descriptive",
        "deterministic_standard_analysis": "composite_descriptive_figure",
        "rendering_only": True,
        "source_inputs": list(input_keys),
        "input_bindings": [
            {
                "input_key": key,
                "evidence_id": item.evidence_id,
                "sha256": item.sha256,
                "loaded": True,
                "row_count": item.row_count,
            }
            for key, item in bound.items()
        ],
        "source_data_files": source_files,
        "figure_files": figure_files,
        "figure_path": f"{figure_product}.png",
        "figure_contract": f"{figure_product}.figure_contract.json",
        "contract_files": [f"{figure_product}.figure_contract.json"],
        "output_files": {f"figure:{figure_product}": f"{figure_product}.png"},
    }
    (out_dir / "step_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


__all__ = [
    "COMPOSITE_ASSOCIATION_MEASUREMENT_PUBLICATION_FIGURE_INPUTS",
    "COMPOSITE_ASSOCIATION_PUBLICATION_FIGURE_INPUTS",
    "COMPOSITE_ASSOCIATION_ROBUSTNESS_PUBLICATION_FIGURE_INPUTS",
    "COMPOSITE_ASSOCIATION_SUMMARY_PUBLICATION_FIGURE_INPUTS",
    "COMPOSITE_DESCRIPTIVE_COHORT_DISTRIBUTION_FIGURE_INPUTS",
    "COMPOSITE_DESCRIPTIVE_FIGURE_INPUTS",
    "COMPOSITE_DESCRIPTIVE_ROBUSTNESS_FIGURE_INPUTS",
    "composite_descriptive_figure_consumed_input_keys",
    "composite_descriptive_figure_executor_code",
    "composite_descriptive_figure_executor_owns_step",
    "run_composite_descriptive_figure",
]
