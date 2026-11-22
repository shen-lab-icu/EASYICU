"""Code-backed renderer for the association publication four-table profile."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ...contracts.figure_plan import (
    ABSOLUTE_RISK_ASSOCIATION_COMPOSITE_INPUTS,
    BALANCE_ASSOCIATION_COMPOSITE_INPUTS,
    COHORT_BALANCE_ASSOCIATION_COMPOSITE_INPUTS,
)
from ...figures.publication import (
    PALETTE_CLINICAL,
    add_panel_label,
    apply_publication_style,
    draw_interval_rows,
    interval_text,
    label_rows,
    make_figure_contract,
    save_publication_figure,
    style_category_axis,
    style_value_axis,
    wrap_figure_label,
)
from ...figures.display_labels import (
    concise_clinical_level, display_label, effect_measure_label, grouped_axis_labels,
    label_lookup, scoped_label_lookup, wrap_axis_tick_labels,
)
from ...figures.robustness import (
    ROBUSTNESS_EFFECT_COMPARABILITY_UNRESOLVED,
    assess_robustness_effect_comparability,
    draw_robustness_coverage,
    robustness_matrix_to_coverage,
    save_association_coverage_audit,
)
from .cohort_flow_figure_executor import render_cohort_flow_axis
from .typed_input_binding import BoundTypedInput, contained_regular_file, sha256_file


def _association_finite_series(frame: pd.DataFrame, column: str) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"{column!r} must contain only finite numeric values")
    return values.astype(float)


def _integers(frame: pd.DataFrame, column: str) -> pd.Series:
    values = _association_finite_series(frame, column)
    if not np.isclose(values, np.rint(values), rtol=0.0, atol=1e-9).all():
        raise ValueError(f"{column!r} must contain only integer-like values")
    return values.astype("int64")


def _label(value: Any) -> str:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return "Not reported"
    return re.sub(r"[_\s]+", " ", str(value).strip()) or "Not reported"


def _sentence_label(value: Any) -> str:
    text = _label(value)
    return text[:1].upper() + text[1:]


def _measurement_state_label(value: Any) -> str:
    """Reader-facing label for generic measurement-source states."""

    token = re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")
    if token in {"observed", "measured", "source_present", "with_source"}:
        return "Measured"
    if token in {"no_source", "not_measured", "unmeasured", "source_absent"}:
        return "Not measured"
    return _label(value)


def _source_copy(bound: BoundTypedInput, out_dir: Path) -> str:
    source = bound.frame.copy()
    source.insert(0, "source_row_index", source.index.astype(int))
    source.insert(1, "source_table", bound.path.name)
    name = f"{bound.product}_source_data.csv"
    source.to_csv(out_dir / name, index=False)
    return name


def _validate_interval_table(
    frame: pd.DataFrame,
    *,
    estimate_column: str,
    require_fitted: bool = False,
) -> pd.DataFrame:
    result = frame.copy()
    result[estimate_column] = _association_finite_series(result, estimate_column)
    result["ci_low"] = _association_finite_series(result, "ci_low")
    result["ci_high"] = _association_finite_series(result, "ci_high")
    if (result["ci_low"] > result[estimate_column]).any() or (
        result[estimate_column] > result["ci_high"]
    ).any():
        raise ValueError("confidence intervals must contain their point estimates")
    if require_fitted and not result["fit_status"].astype(str).eq("fitted").all():
        raise ValueError("adjusted association rows must all have fit_status='fitted'")
    return result


_RATIO_SCALE_NAMES = {
    "or": "Odds ratio",
    "odds_ratio": "Odds ratio",
    "hr": "Hazard ratio",
    "hazard_ratio": "Hazard ratio",
    "rr": "Risk ratio",
    "risk_ratio": "Risk ratio",
}


def _forest(
    ax: Any,
    frame: pd.DataFrame,
    *,
    estimate_column: str,
    label_column: str,
    title: str,
    color: str,
    label_formatter: Any | None = None,
    reference_label: str | None = None,
) -> None:
    """Point estimates with their intervals, each row labelled with its values.

    Ratio measures use a log axis, where equal ratios in either direction span
    equal distances and the null line sits at 1.
    """

    scales = {str(value).strip().lower() for value in frame["effect_scale"]}
    ratio = bool(scales) and scales <= set(_RATIO_SCALE_NAMES)
    reference_label = reference_label if ratio else None
    positions = np.arange(len(frame)) + bool(reference_label)
    estimates = frame[estimate_column].to_numpy(dtype=float)
    lows = frame["ci_low"].to_numpy(dtype=float)
    highs = frame["ci_high"].to_numpy(dtype=float)
    draw_interval_rows(
        ax, estimates, lows, highs, positions, palette=PALETTE_CLINICAL, color=color,
        null=1.0 if ratio else None,
    )
    formatter = label_formatter or (lambda value: display_label(value))
    row_labels = [formatter(value) for value in frame[label_column]]
    if reference_label:
        # A categorical ratio's reference is an identity, not a fitted interval.
        ax.plot([1.0], [0], "s", color=color, markersize=4.0, markeredgewidth=0.0)
        label_rows(ax, ["1.00"], [0])
        row_labels.insert(0, f"{reference_label} (reference)")
    ax.set_yticks(np.arange(len(row_labels)), row_labels, fontsize=7.0)
    # Half a row of margin either side: the rows sit at a regular pitch.
    ax.set_ylim(len(row_labels) - 0.5, -0.5)
    style_category_axis(ax)
    style_value_axis(ax, grid=True)
    if ratio:
        if (frame[[estimate_column, "ci_low", "ci_high"]] <= 0).any().any():
            raise ValueError("ratio-scale estimates and intervals must be positive")
        from ._shared import apply_data_driven_interval_xlim

        apply_data_driven_interval_xlim(
            ax,
            estimates=estimates,
            lows=lows,
            highs=highs,
            multiplicative=True,
            null_value=1.0,
            pad_ratio=1.25,
        )
        names = {_RATIO_SCALE_NAMES[scale] for scale in scales}
        name = names.pop() if len(names) == 1 else "Ratio"
        ax.set_xlabel(f"{name} (95% CI, log scale)")
    else:
        from ._shared import apply_data_driven_interval_xlim

        apply_data_driven_interval_xlim(
            ax,
            estimates=estimates,
            lows=lows,
            highs=highs,
            multiplicative=False,
        )
        ax.set_xlabel(
            f"{effect_measure_label(next(iter(scales), 'estimate'))} (95% CI)"
        )
    label_rows(ax, [
        interval_text(estimate, low_value, high_value, ratio=ratio)
        for estimate, low_value, high_value in zip(estimates, lows, highs)
    ], positions)
    ax.set_title(title, loc="left", pad=7)


def _forest_reference_label(frame: pd.DataFrame, labels: Mapping[str, str]) -> str | None:
    """A single reference shared by the displayed, typed categorical contrasts."""
    columns = ["exposure", "reference_level", "exposure_level"]
    if not set(columns) <= set(frame) or frame[columns].isna().any().any():
        return None
    references = frame[["exposure", "reference_level"]].drop_duplicates()
    if len(references) != 1:
        return None
    scope, value = references.iloc[0]
    declared = scoped_label_lookup(scope, value, labels)
    token = f"{value:g}" if isinstance(value, (int, float, np.number)) else str(value)
    return declared or f"{display_label(scope, labels)} {token}"


def _inset_forest_row_labels(ax: Any) -> None:
    """Give contrasts their own text column above each forest row's interval.

    Both stacked panels retain the same plot bounds; long forest labels no
    longer reserve a left gutter for the risk panel. The right text column
    remains available for estimates and intervals.
    """
    from ...figures.presentation import wrap_figure_label

    ticks = ax.get_yticks()
    labels = [label.get_text() for label in ax.get_yticklabels()]
    ax.set_yticks(ticks, [""] * len(ticks))
    ax.tick_params(axis="y", left=False)
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    annotations = []
    for position, label in zip(ticks, labels):
        text = ax.annotate(
            label, xy=(0, position), xycoords=("axes fraction", "data"),
            xytext=(2, 6), textcoords="offset points", ha="left", va="bottom", fontsize=7.5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2},
        )
        text.set_text(wrap_figure_label(
            label, renderer=renderer, font=text.get_fontproperties(),
            width=ax.get_window_extent(renderer).width * 0.58,
        ))
        annotations.append(text)
    # Grow the canvas when wrapped row labels need more vertical space than
    # the forest's current row pitch.  The data coordinates remain unchanged.
    if len(annotations) > 1:
        ax.figure.canvas.draw()
        renderer = ax.figure.canvas.get_renderer()
        heights = [text.get_window_extent(renderer).height for text in annotations]
        positions = sorted(ax.transData.transform((0, tick))[1] for tick in ticks)
        pitch = min(b - a for a, b in zip(positions, positions[1:]))
        if pitch > 0 and max(heights) > pitch:
            width, height = ax.figure.get_size_inches()
            ax.figure.set_size_inches(width, height * max(heights) / pitch * 1.1, forward=False)


def _reader_contrast_labels(
    frame: pd.DataFrame,
    *,
    exposure_name: str | None,
    display_labels: Mapping[str, str],
) -> pd.Series | None:
    """Build reader-facing contrasts from typed levels without changing rows."""

    if not {"exposure_level", "reference_level"} <= set(frame.columns):
        return None
    labels: list[str] = []
    for row in frame.itertuples(index=False):
        scope_name = getattr(row, "exposure", exposure_name)
        if pd.isna(scope_name) or not scope_name:
            return None
        exposure_name = str(scope_name)
        ordinal_scope = re.sub(r"_(max|min|first|last)$", "", exposure_name)
        comparison_value = row.exposure_level
        reference_value = row.reference_level
        comparison = scoped_label_lookup(
            exposure_name, comparison_value, display_labels
        )
        reference = scoped_label_lookup(exposure_name, reference_value, display_labels)
        for value, current, side in (
            (comparison_value, comparison, "comparison"),
            (reference_value, reference, "reference"),
        ):
            numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
            level_token = (
                str(int(numeric))
                if pd.notna(numeric) and float(numeric).is_integer()
                else str(value)
            )
            declared = label_lookup(f"{ordinal_scope}_{level_token}", display_labels)
            if declared and current is None:
                concise = declared.split(":", 1)[0].strip()
                if side == "comparison":
                    comparison = concise
                else:
                    reference = concise
        scope = display_label(exposure_name, display_labels)
        if comparison is None:
            comparison_token = (
                f"{comparison_value:g}"
                if isinstance(comparison_value, (int, float, np.number))
                else str(comparison_value)
            )
            comparison = f"{scope} {comparison_token}"
        if reference is None:
            reference_token = (
                f"{reference_value:g}"
                if isinstance(reference_value, (int, float, np.number))
                else str(reference_value)
            )
            reference = f"{scope} {reference_token}"
        labels.append(
            f"{concise_clinical_level(comparison)} vs {concise_clinical_level(reference)}"
        )
    return pd.Series(labels, index=frame.index, dtype="string")


def _robustness_coverage(ax: Any, frame: pd.DataFrame, *, color: str) -> dict[str, Any]:
    """Render robustness summaries as audit coverage, never effect geometry."""

    return draw_robustness_coverage(
        ax,
        frame,
        color=color,
        label_formatter=_sentence_label,
    )


def _robustness_audit_metadata(source: str) -> dict[str, Any]:
    if source not in {"table:robustness_summary", "table:robustness_matrix"}:
        return {}
    return {
        "effect_comparison_authorized": False,
        "display_authority": (
            "audit_only"
            if source == "table:robustness_summary"
            else "specification_status_only"
        ),
        "reason_code": ROBUSTNESS_EFFECT_COMPARABILITY_UNRESOLVED,
    }


def _robustness_matrix_status(
    ax: Any, frame: pd.DataFrame, *, color: str
) -> dict[str, Any]:
    """Show specification status when a generic matrix lacks display identity."""

    assessment = assess_robustness_effect_comparability(frame)
    metadata = draw_robustness_coverage(
        ax,
        robustness_matrix_to_coverage(frame),
        color=color,
        title="Sensitivity-specification status",
        label_formatter=_sentence_label,
    )
    metadata.update(
        {
            "chart_type": "sensitivity_specification_status",
            "reason_code": assessment.reason_code,
            "comparability_message": assessment.message,
            "missing_identity_columns": list(assessment.missing_columns),
        }
    )
    return metadata


def _absolute_risk_context(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.loc[frame["estimate_type"].astype(str).eq("outcome_risk")].copy()
    if result.empty:
        raise ValueError("absolute-risk context has no outcome_risk rows")
    result["n"] = _integers(result, "n")
    result["event_n"] = _integers(result, "event_n")
    result["estimate"] = _association_finite_series(result, "estimate")
    result["ci_low"] = _association_finite_series(result, "ci_low")
    result["ci_high"] = _association_finite_series(result, "ci_high")
    if (
        (result["n"] <= 0).any()
        or (result["event_n"] < 0).any()
        or (result["event_n"] > result["n"]).any()
    ):
        raise ValueError(
            "absolute-risk counts do not nest within positive denominators"
        )
    expected = result["event_n"].astype(float) / result["n"].astype(float)
    if not np.isclose(result["estimate"], expected, rtol=0.0, atol=5e-7).all():
        raise ValueError("absolute-risk estimates do not reconcile to counts")
    if (result["ci_low"] > result["estimate"]).any() or (
        result["estimate"] > result["ci_high"]
    ).any():
        raise ValueError("absolute-risk intervals must contain their estimates")
    return result


_MEASURED_STATE_TOKENS = {"observed", "measured", "source_present", "with_source"}


def _draw_absolute_risk_points(
    ax: Any,
    frame: pd.DataFrame,
    *,
    color: str,
    neutral: str,
    level_label: Any,
    wrap_labels: bool = True,
) -> str:
    """Observed risk per group as a point with its 95% CI; returns the title.

    The measured-exposure total comes first in a neutral colour, set apart
    from the exposure levels; other measurement states follow the levels.
    Each tick states the group's events/n.
    """

    # Rows without a group type are measurement states (the older table shape).
    types = (
        frame["group_type"].astype(str)
        if "group_type" in frame.columns
        else pd.Series("source_state", index=frame.index)
    )
    values = frame["group_value"] if "group_value" in frame.columns else frame["label"]
    tokens = values.map(
        lambda value: re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")
    )
    is_level = types.eq("exposure_level")
    is_total = ~is_level & tokens.isin(_MEASURED_STATE_TOKENS) & bool(is_level.any())
    groups = (
        [(index, "total") for index in frame.index[is_total]]
        + [(index, "level") for index in frame.index[is_level]]
        + [(index, "state") for index in frame.index[~is_level & ~is_total]]
    )
    labels = []
    for position, (index, kind) in enumerate(groups):
        row = frame.loc[index]
        estimate = 100.0 * float(row["estimate"])
        draw_interval_rows(
            ax, [estimate], [100.0 * float(row["ci_low"])], [100.0 * float(row["ci_high"])],
            [position], palette=PALETTE_CLINICAL, orientation="vertical",
            color=color if kind == "level" or not is_level.any() else neutral,
        )
        name = (
            "All measured" if kind == "total"
            else level_label(values.loc[index]) if kind == "level"
            else _measurement_state_label(values.loc[index])
        )
        labels.append(f"{name}\n{int(row['event_n'])}/{int(row['n'])}")
    kinds = [kind for _index, kind in groups]
    for boundary in range(1, len(kinds)):
        if kinds[boundary] != kinds[boundary - 1]:
            ax.axvline(boundary - 0.5, color="#CCCCCC", linewidth=0.6, linestyle=":")
    ax.set_xticks(np.arange(len(groups)), labels, fontsize=7.5)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(0.0, 100.0 * float(frame["ci_high"].max()) * 1.12)
    if wrap_labels:
        wrap_axis_tick_labels(ax, "x")
    # The article strategy reads a risk panel by its reader-facing term.
    return (
        "Absolute risk by exposure level"
        if "level" in kinds
        else "Absolute risk by measurement state"
    )


def _measurement_availability(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["measured_one_n"] = _integers(result, "measured_one_n")
    result["eligible_n"] = _integers(result, "eligible_n")
    if (result["eligible_n"] <= 0).any() or (
        result["measured_one_n"] > result["eligible_n"]
    ).any():
        raise ValueError("measurement counts do not nest within eligible denominators")
    result["availability_pct"] = 100.0 * result["measured_one_n"] / result["eligible_n"]
    return result


def _measurement_missingness(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["n_total"] = _integers(result, "n_total")
    result["missing_n"] = _integers(result, "missing_n")
    result["missing_pct"] = _association_finite_series(result, "missing_pct")
    if (result["n_total"] <= 0).any() or (
        result["missing_n"] > result["n_total"]
    ).any():
        raise ValueError("missingness counts do not nest within positive denominators")
    expected = 100.0 * result["missing_n"] / result["n_total"]
    if not np.isclose(result["missing_pct"], expected, rtol=0.0, atol=5e-6).all():
        raise ValueError("missingness percentage does not reconcile to counts")
    return result


def _component_completeness(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["concept"] = result["concept"].astype(str)
    result["exposure_category"] = result["exposure_category"].astype(str)
    result["n_stratum"] = _integers(result, "n_stratum")
    result["measured_n"] = _integers(result, "measured_n")
    result["measured_pct"] = _association_finite_series(result, "measured_pct")
    if (result["n_stratum"] <= 0).any() or (
        result["measured_n"] > result["n_stratum"]
    ).any():
        raise ValueError(
            "component-completeness counts do not nest within positive denominators"
        )
    expected = 100.0 * result["measured_n"] / result["n_stratum"]
    if not np.isclose(result["measured_pct"], expected, rtol=0.0, atol=5e-6).all():
        raise ValueError(
            "component-completeness percentage does not reconcile to counts"
        )
    keys = result[["concept", "exposure_category"]]
    if keys.duplicated().any():
        raise ValueError(
            "component-completeness rows must be unique by concept and exposure category"
        )
    if "indicator_semantics" in result:
        if result.groupby("concept")["indicator_semantics"].nunique(dropna=False).gt(1).any():
            raise ValueError("component observation semantics must agree across strata")
        if "timestamp_observed_n" in result:
            timestamps = result.loc[result["indicator_semantics"].eq("conditional_event_time")]
            if not _integers(timestamps, "timestamp_observed_n").eq(timestamps["measured_n"]).all():
                raise ValueError("component timestamp counts do not reconcile")
    return result


def _draw_missingness(ax: Any, frame: pd.DataFrame, *, color: str) -> None:
    quality = frame.sort_values("missing_pct", ascending=True)
    label_column = "label" if "label" in quality.columns else "variable"
    positions = np.arange(len(quality))
    ax.barh(positions, quality["missing_pct"], color=color)
    ax.set_yticks(
        positions,
        [display_label(value) for value in quality[label_column]],
        fontsize=5.5,
    )
    ax.set_xlim(0, 100)
    ax.set_xlabel("Missing (%)")
    ax.set_title("Measurement missingness", loc="left", pad=12)


def _draw_component_completeness(ax: Any, frame: pd.DataFrame) -> None:
    concepts = list(dict.fromkeys(frame["concept"].astype(str)))
    categories = list(dict.fromkeys(frame["exposure_category"].astype(str)))
    matrix = frame.pivot(
        index="concept",
        columns="exposure_category",
        values="measured_pct",
    ).reindex(index=concepts, columns=categories)
    if matrix.isna().any().any():
        raise ValueError(
            "component-completeness grid must contain every declared concept-category cell"
        )
    image = ax.imshow(
        matrix.to_numpy(dtype=float),
        vmin=0,
        vmax=100,
        cmap="Blues",
        aspect="auto",
    )
    ax.set_xticks(
        np.arange(len(categories)),
        [display_label(value) for value in categories],
        rotation=25,
        ha="right",
        fontsize=5.5,
    )
    semantics = (
        frame.set_index("concept")["indicator_semantics"].to_dict()
        if "indicator_semantics" in frame else {}
    )
    observation_notes = {
        "conditional_event_time": (
            " (timestamp observed among events)" if "timestamp_observed_n" in frame
            else " (complete where applicable)"
        ),
        "binary_event_presence": " (event status known)",
    }
    ax.set_yticks(
        np.arange(len(concepts)),
        [display_label(value) + observation_notes.get(semantics.get(value), "") for value in concepts],
        fontsize=5.2,
    )
    for row_index in range(len(concepts)):
        for column_index in range(len(categories)):
            value = float(matrix.iloc[row_index, column_index])
            ax.text(
                column_index,
                row_index,
                f"{value:.0f}",
                ha="center",
                va="center",
                fontsize=4.5,
                color="white" if value >= 55 else "#202020",
            )
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Share of stratum (%)")
    ax.set_title("Component completeness", loc="left", pad=12)


# One explanatory clause per panel this renderer draws, keyed by the panel's
# reader-facing title.  A robustness status or coverage panel is an audit view,
# so its legend never presents it as an effect comparison.
_PANEL_LEGENDS = {
    "Exposure prevalence and observed outcome risk": (
        "the share of records in each exposure level and the observed outcome "
        "risk in that level"
    ),
    "Absolute risk by source state": (
        "the observed outcome risk in each exposure state with its 95% "
        "confidence interval"
    ),
    "Absolute risk by exposure level": (
        "the observed outcome risk with its 95% confidence interval in each "
        "exposure level, after the total with a measured exposure; numbers "
        "under each group are events/n"
    ),
    "Absolute risk by measurement state": (
        "the observed outcome risk with its 95% confidence interval in each "
        "measurement state; numbers under each group are events/n"
    ),
    "Primary adjusted association": (
        "estimates of the primary adjusted model with 95% confidence "
        "intervals; on a ratio scale the dashed line marks no association"
    ),
    "Scientific sensitivity analyses": (
        "estimates with 95% confidence intervals from each prespecified "
        "sensitivity analysis"
    ),
    "Sensitivity-specification status": (
        "whether each prespecified sensitivity specification was estimated, "
        "without comparing effect sizes"
    ),
    "Sensitivity-analysis coverage": (
        "how many specifications on each sensitivity axis were estimated, "
        "without comparing effect sizes"
    ),
    "Measurement missingness": (
        "the percentage of records without a recorded value for each variable"
    ),
    "Component completeness": (
        "the share of each stratum with an observed value or known event status. "
        "Event-time row labels specify timestamp observation or completeness where applicable"
    ),
    "Measurement availability": (
        "the percentage of eligible records with each measurement available"
    ),
    "Cohort accounting": "the records remaining after each recorded eligibility step",
    "Baseline balance": (
        "absolute standardized differences of the baseline variables between "
        "the compared groups"
    ),
}


def _reader_caption(panels: Any, *, letters: str) -> str:
    """The figure legend, one clause per drawn panel in its drawn order."""

    clauses = [
        f"({letter}) {title}: "
        + _PANEL_LEGENDS.get(title, "values from its registered source table")
        + "."
        for letter, (_panel_id, title, *_rest) in zip(letters, panels)
    ]
    return " ".join(
        [
            *clauses,
            "Values are read from the registered tables; the figure fits no "
            "model and applies no further selection.",
        ]
    )


def _caption_run_root(item: BoundTypedInput) -> Path | None:
    relative = Path(str(item.binding.get("relative_path") or ""))
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:
        return None
    root = item.path.absolute().parents[len(relative.parts) - 1]
    return root if contained_regular_file(root / relative, root) == item.path.resolve() else None


def _caption_producer_receipt(item: BoundTypedInput) -> dict[str, Any]:
    """Read a producer receipt linked to the bound output by its result sidecar.

    A summary alone cannot authorize a caption: the retained result sidecar
    must bind both its bytes and the displayed aggregate. No cohort or
    patient-level artifact is read.
    """
    root = _caption_run_root(item)
    producer = item.binding.get("produced_by_step")
    if root is None or not isinstance(producer, str) or not re.fullmatch(r"[\w-]+", producer):
        return {}
    path = contained_regular_file(root / "steps" / producer / "outputs/step_summary.json", root)
    if path is None:
        return {}
    digest = sha256_file(path)
    receipt = json.loads(path.read_text(encoding="utf-8"))
    name = receipt.get("output_files", {}).get(item.input_key)
    # Some producers name the step only in the result sidecar, which also
    # pins this summary's bytes. An explicit conflicting identity still fails.
    if receipt.get("step_id", producer) != producer or not isinstance(name, str) or Path(name).name != name:
        raise ValueError("caption producer receipt does not name the bound aggregate")
    sidecars = list((root / "evidence").glob(
        f"log_result_envelope_sidecar_*__result_envelope_sidecar__{producer}.json"
    ))
    if not sidecars:
        return {}
    if len(sidecars) != 1 or contained_regular_file(sidecars[0], root) is None:
        raise ValueError("caption producer sidecar is ambiguous or unsafe")
    sidecar_digest = sha256_file(sidecars[0])
    sidecar = json.loads(sidecars[0].read_text(encoding="utf-8"))
    linked = any(
        artifact.get("product_id") == item.input_key
        and artifact.get("sha256") == item.sha256
        and artifact.get("relative_path") == name
        for artifact in sidecar.get("artifacts", [])
    )
    if (
        sidecar.get("step_id") != producer or not linked
        or sidecar.get("raw_summary_artifact_sha256") != digest
        or sha256_file(item.path) != item.sha256 or sha256_file(path) != digest
        or sha256_file(sidecars[0]) != sidecar_digest
    ):
        raise ValueError("caption producer receipt has stale aggregate evidence")
    return receipt


def _caption_context(bound: Mapping[str, BoundTypedInput], step_id: str) -> dict[str, Any]:
    """Read the context pinned by the same manifest as every displayed input."""
    root = _caption_run_root(next(iter(bound.values())))
    if root is None or not re.fullmatch(r"[\w-]+", step_id):
        return {}
    path = contained_regular_file(root / "resolved_inputs" / f"{step_id}.json", root)
    if path is None:
        return {}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("step_id") != step_id:
        raise ValueError("caption manifest belongs to a different step")
    for key, item in bound.items():
        entry = manifest.get("inputs", {}).get(key, {})
        if any(entry.get(field) != item.binding.get(field) for field in (
            "sha256", "relative_path", "evidence_id",
        )):
            raise ValueError("caption manifest does not bind the displayed input")
    entry = manifest.get("context")
    if not entry:
        return {}
    relative = Path(str(entry.get("relative_path") or ""))
    context = None if relative.is_absolute() else contained_regular_file(root / relative, root)
    if context is None or sha256_file(context) != entry.get("sha256"):
        raise ValueError("caption context digest mismatch")
    payload = json.loads(context.read_text(encoding="utf-8"))
    if sha256_file(context) != entry.get("sha256"):
        raise ValueError("caption context changed while reading")
    return payload


def _association_caption(
    panels: Any, *, bound: Mapping[str, BoundTypedInput], labels: Mapping[str, str],
    step_id: str,
) -> str:
    """State only observed aggregate facts and their current producer definitions."""
    model_input = bound["table:adjusted_association_estimates"]
    model = model_input.frame
    receipt = _caption_producer_receipt(model_input)
    context = _caption_context(bound, step_id)

    def shared(column: str) -> Any:
        if column not in model:
            return None
        values = model[column].dropna().unique()
        return values[0] if len(values) == 1 else None

    clauses = []
    outcome, exposure = shared("outcome"), shared("exposure")
    if outcome is not None and exposure is not None:
        clauses.append(f"{display_label(exposure, labels)} and {display_label(outcome, labels)}.")
    cohort = context.get("cohort", {})
    unit = shared("analysis_unit") or cohort.get("provenance", {}).get("analysis_unit")
    unit_name = {"icu_stay": "ICU stays", "patient": "patients"}.get(unit, "analysis records")
    n = shared("n")
    for column in ("n", "cluster_count"):
        if shared(column) is not None and (_integers(model, column) <= 0).any():
            raise ValueError("caption denominators must be positive counts")
    contracts = [
        item for item in receipt.get("model_contracts", [])
        if item.get("model_id") == shared("model_id")
    ]
    dependence = contracts[0].get("dependence", {}) if len(contracts) == 1 else {}
    cluster_unit = shared("cluster_unit") or dependence.get("cluster_unit")
    clusters = shared("cluster_count")
    if n is not None and clusters is not None and clusters > n:
        raise ValueError("caption cluster count exceeds the analysed denominator")
    if receipt and n is not None and receipt.get("n_total", n) != n:
        raise ValueError("caption producer denominator differs from the bound model")
    if n is not None:
        population = f"Analysed population: {int(n):,} {unit_name}"
        if clusters is not None and cluster_unit == "patient":
            population += f" from {int(clusters):,} patient clusters"
        clauses.append(population + ".")
    else:
        clauses.append("The model's analysed denominator is not reported in the bound table.")
    landmark = receipt.get("landmark_runtime_receipt", {}).get("landmark_hours")
    if landmark is not None:
        clauses.append(f"The population was alive and observed at the {float(landmark):g} h landmark.")
    windows = [
        item for item in cohort.get("provenance", {}).get("exposure_group_labels", [])
        if item.get("variable") == exposure
    ]
    if len(windows) == 1:
        window = windows[0].get("parameters", {}).get("window", {})
        source_windows = context.get("time_windows", [])
        origins = {
            item.get("anchor") for item in source_windows
            if item.get("start_hours") == window.get("start_hours")
            and item.get("end_hours") == window.get("end_hours")
        }
        if len(origins) == 1 and None not in origins and window:
            origin = display_label(next(iter(origins)), labels)
            clauses.append(
                f"Exposure was measured {float(window['start_hours']):g}–"
                f"{float(window['end_hours']):g} h after {origin}."
            )
    risk_input = bound.get("table:absolute_risk_context")
    method = None
    if risk_input is not None:
        if "ci_method" in risk_input.frame:
            methods = risk_input.frame["ci_method"].dropna().astype(str).str.lower().unique()
            if len(methods) == 1 and methods[0] == "wilson":
                method = "Wilson"
        risk_receipt = _caption_producer_receipt(risk_input)
        if "Wilson 95% confidence intervals" in str(risk_receipt.get("method", "")):
            method = "Wilson"
    clauses.append(
        "Absolute-risk intervals are Wilson 95% confidence intervals."
        if method == "Wilson" else "Absolute-risk interval construction is not reported."
    )
    adjustment = shared("covariates")
    if adjustment is not None:
        covariates = [display_label(value.strip(), labels) for value in str(adjustment).split(";") if value.strip()]
        clauses.append("Adjustment set: " + (", ".join(covariates) or "none") + ".")
    else:
        clauses.append("The adjustment set is not reported.")
    variance = shared("variance_estimator")
    if variance == "cluster_robust":
        prefix = "patient-cluster-robust" if cluster_unit == "patient" else "cluster-robust"
        clauses.append(f"Model 95% confidence intervals use {prefix} covariance.")
    else:
        clauses.append("Model interval construction is not reported.")
    if shared("effect_scale") in {"odds_ratio", "OR"}:
        clauses.append("The model estimates odds ratios, which are distinct from risk ratios.")
    clauses.append("These are observational associations, not causal effects.")
    return " ".join([*clauses, _reader_caption(panels, letters="abcd")])


def _wrap_y_ticks_px(ax: Any, *, max_px: float, fontsize: float) -> int:
    """Wrap y-axis tick labels by rendered pixel width; returns max line count."""
    from matplotlib.font_manager import FontProperties

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    font = FontProperties(size=fontsize)
    raw = [tick.get_text() for tick in ax.get_yticklabels()]
    wrapped = [
        wrap_figure_label(lbl, renderer=renderer, font=font, width=max(max_px, 60.0))
        for lbl in raw
    ]
    ax.set_yticks(ax.get_yticks(), wrapped, fontsize=fontsize)
    return max((len(lbl.splitlines()) for lbl in wrapped), default=1)


def _ensure_status_strip_room(fig: Any, status_axes: list[Any]) -> None:
    """Ensure 3-column coverage/status strips have enough width for tick spacing."""
    for _ in range(3):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        min_w_pt = min(
            float(ax.get_window_extent(renderer).width) * 72.0 / float(fig.dpi)
            for ax in status_axes
        )
        if min_w_pt >= 140.0:
            break
        cur_w, cur_h = fig.get_size_inches()
        if cur_w >= 11.5:
            break
        fig.set_size_inches(min(cur_w + 1.1, 11.5), cur_h, forward=False)


def _render_cohort_balance_association_figure(
    *,
    bound: Mapping[str, BoundTypedInput],
    out_dir: Path,
    step_id: str,
    figure_product: str,
    input_keys: tuple[str, ...],
) -> dict[str, Any]:
    """Render cohort, balance, primary estimate, and robustness without refitting."""

    flow = bound["table:cohort_flow"].frame.copy()
    flow["n_remaining"] = _integers(flow, "n_remaining")
    if (flow["n_remaining"] < 0).any():
        raise ValueError("cohort-flow counts must be non-negative")

    table_one = bound["table:table_one"].frame.copy()
    computed = table_one.loc[
        table_one["standardized_difference_status"].astype(str).eq("computed")
    ].copy()
    computed["absolute_standardized_mean_difference"] = pd.to_numeric(
        computed["absolute_standardized_mean_difference"], errors="coerce"
    )
    computed = computed.loc[
        computed["absolute_standardized_mean_difference"].notna()
    ].copy()
    if computed.empty:
        raise ValueError("Table 1 has no computed standardized differences")
    if (computed["absolute_standardized_mean_difference"] < 0).any() or not np.isfinite(
        computed["absolute_standardized_mean_difference"].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Table 1 standardized differences must be finite and non-negative"
        )
    balance = (
        computed.groupby("variable", as_index=False)[
            "absolute_standardized_mean_difference"
        ]
        .max()
        .sort_values("absolute_standardized_mean_difference", ascending=True)
    )

    adjusted = _validate_interval_table(
        bound["table:adjusted_association_estimates"].frame,
        estimate_column="estimate",
        require_fitted=True,
    )
    robustness = _validate_interval_table(
        bound["table:robustness_matrix"].frame,
        estimate_column="point_estimate",
    )
    if not robustness["converged"].astype(bool).all():
        raise ValueError("robustness matrix contains non-converged rows")

    source_files = [_source_copy(bound[key], out_dir) for key in input_keys]
    evidence = {key: str(item.evidence_id or "") for key, item in bound.items()}
    palette = apply_publication_style(font_size=7.0)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(183 / 25.4, 132 / 25.4),
        gridspec_kw={"width_ratios": (1.18, 1.0), "height_ratios": (1.12, 0.88)},
        constrained_layout=True,
    )

    flow_labels = []
    for index, row in flow.iterrows():
        label = row.get("concept_id")
        if label is None or (not isinstance(label, str) and pd.isna(label)):
            label = row.get("predicate_kind")
        flow_labels.append(_label(label) if label is not None else f"Step {index + 1}")
    axes[0, 0].set_axis_off()
    axes[0, 0].set_title("Cohort accounting", loc="left", pad=12)
    add_panel_label(axes[0, 0], "A", x=-0.12, y=1.04)

    positions = np.arange(len(balance))
    axes[0, 1].barh(
        positions,
        balance["absolute_standardized_mean_difference"],
        color=palette["orange"],
    )
    axes[0, 1].set_yticks(
        positions,
        [_label(value) for value in balance["variable"]],
        fontsize=5.5,
    )
    axes[0, 1].axvline(0.1, color="#777777", linewidth=0.8, linestyle="--")
    axes[0, 1].set_xlabel("Absolute standardized difference")
    axes[0, 1].set_title("Baseline balance", loc="left", pad=12)
    add_panel_label(axes[0, 1], "B", x=-0.12, y=1.04)

    adjusted_label = next(
        (
            candidate
            for candidate in ("contrast", "exposure", "model_id")
            if candidate in adjusted.columns
            and adjusted[candidate].notna().all()
            and adjusted[candidate].astype(str).str.strip().ne("").all()
        ),
        "model_id",
    )
    _forest(
        axes[1, 0],
        adjusted,
        estimate_column="estimate",
        label_column=adjusted_label,
        title="Primary adjusted association",
        color=palette["blue"],
    )
    add_panel_label(axes[1, 0], "C", x=-0.12, y=1.04)

    _robustness_matrix_status(
        axes[1, 1],
        robustness,
        color=palette["blue_soft"],
    )
    add_panel_label(axes[1, 1], "D", x=-0.12, y=1.04)

    max_y_px = float(fig.bbox.width) * 0.20
    b_lines = _wrap_y_ticks_px(axes[0, 1], max_px=max_y_px, fontsize=5.5)
    c_lines = _wrap_y_ticks_px(axes[1, 0], max_px=max_y_px, fontsize=6.0)
    d_lines = max(
        (len(t.get_text().splitlines()) for t in axes[1, 1].get_yticklabels()), default=1
    )
    _ensure_status_strip_room(fig, [axes[1, 1]])
    cur_w, cur_h = fig.get_size_inches()
    top_need = 2.6 + 0.22 * len(balance) * b_lines if b_lines > 1 else 0.0
    bot_need = 1.6 + 0.26 * max(len(adjusted) * c_lines, len(robustness) * d_lines) if max(c_lines, d_lines) > 1 else 0.0
    if top_need + bot_need > cur_h:
        fig.set_size_inches(cur_w, top_need + bot_need, forward=False)

    # Settle constrained_layout before rendering Panel A cohort flow.
    fig.canvas.draw()
    render_cohort_flow_axis(axes[0, 0], flow, flow_labels, compact=True)

    panel_rows = (
        ("A", "Cohort accounting", "cohort_accounting", "cohort_flow", input_keys[0]),
        (
            "B",
            "Baseline balance",
            "descriptive_result",
            "standardized_difference",
            input_keys[1],
        ),
        (
            "C",
            "Primary adjusted association",
            "primary_estimand",
            "forest_plot",
            input_keys[2],
        ),
        (
            "D",
            "Sensitivity-specification status",
            "robustness",
            "sensitivity_specification_status",
            input_keys[3],
        ),
    )
    contract = make_figure_contract(
        figure_id=f"figure:{figure_product}",
        core_claim=(
            "Cohort accounting and baseline balance contextualize the primary "
            "adjusted association and its prespecified robustness estimates."
        ),
        archetype="quantitative_grid",
        width_mm=float(fig.get_figwidth()) * 25.4,
        height_mm=float(fig.get_figheight()) * 25.4,
        panels=[
            {
                "panel_id": panel_id,
                "title": title,
                "role": role,
                "article_role": role,
                "chart_type": chart_type,
                "claim": f"This panel visualizes values from {source} without refitting.",
                "evidence_ids": [evidence[source]],
                "metadata": {
                    "source_products": [source],
                    "source_data": [f"{source.partition(':')[2]}_source_data.csv"],
                    **_robustness_audit_metadata(source),
                },
            }
            for panel_id, title, role, chart_type, source in panel_rows
        ],
        source_data=source_files,
        reader_caption=_reader_caption(panel_rows, letters="ABCD"),
        statistics_note=(
            "Panel B reports source-table absolute standardized differences; "
            "Panels C and D preserve the reported point estimates and confidence "
            "intervals. The renderer performs no fitting or row selection."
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
    summary = {
        "step_id": step_id,
        "status": "ok",
        "analysis_status": "ok",
        "method": "deterministic_cohort_balance_association_figure",
        "analysis_family": "association",
        "deterministic_standard_analysis": "cohort_balance_association_figure",
        "rendering_only": True,
        "source_inputs": list(input_keys),
        "source_data_files": source_files,
        "figure_files": [
            path.name for key, path in outputs.items() if key != "contract"
        ],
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


def _render_balance_association_figure(
    *,
    bound: Mapping[str, BoundTypedInput],
    out_dir: Path,
    step_id: str,
    figure_product: str,
    input_keys: tuple[str, ...],
) -> dict[str, Any]:
    """Render a source-bound balance, estimate, and robustness suite."""

    balance = bound["table:balance_positivity_context"].frame.copy()
    balance = balance.loc[
        balance["standardized_difference_status"].astype(str).eq("computed")
    ].copy()
    balance["absolute_standardized_mean_difference"] = pd.to_numeric(
        balance["absolute_standardized_mean_difference"], errors="coerce"
    )
    balance = balance.loc[
        balance["absolute_standardized_mean_difference"].notna()
    ].copy()
    if balance.empty:
        raise ValueError("balance context has no computed standardized differences")
    if (balance["absolute_standardized_mean_difference"] < 0).any() or not np.isfinite(
        balance["absolute_standardized_mean_difference"].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "balance-context standardized differences must be finite and non-negative"
        )
    balance = (
        balance.groupby("variable", as_index=False)[
            "absolute_standardized_mean_difference"
        ]
        .max()
        .sort_values("absolute_standardized_mean_difference", ascending=True)
    )
    adjusted = _validate_interval_table(
        bound["table:adjusted_association_estimates"].frame,
        estimate_column="estimate",
        require_fitted=True,
    )
    robustness = _validate_interval_table(
        bound["table:robustness_matrix"].frame,
        estimate_column="point_estimate",
    )
    if not robustness["converged"].astype(bool).all():
        raise ValueError("robustness matrix contains non-converged rows")
    robustness_summary = bound["table:robustness_summary"].frame.copy()

    source_files = [_source_copy(bound[key], out_dir) for key in input_keys]
    evidence = {key: str(item.evidence_id or "") for key, item in bound.items()}
    palette = apply_publication_style(font_size=7.0)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.0), constrained_layout=True)

    positions = np.arange(len(balance))
    axes[0, 0].barh(
        positions,
        balance["absolute_standardized_mean_difference"],
        color=palette["orange"],
    )
    axes[0, 0].set_yticks(
        positions,
        [_label(value) for value in balance["variable"]],
        fontsize=5.5,
    )
    axes[0, 0].axvline(0.1, color="#777777", linewidth=0.8, linestyle="--")
    axes[0, 0].set_xlabel("Absolute standardized difference")
    axes[0, 0].set_title("Baseline balance", loc="left", pad=12)
    add_panel_label(axes[0, 0], "A", x=-0.12, y=1.04)

    adjusted_label = next(
        (
            candidate
            for candidate in ("contrast", "exposure", "model_id")
            if candidate in adjusted.columns
            and adjusted[candidate].notna().all()
            and adjusted[candidate].astype(str).str.strip().ne("").all()
        ),
        "model_id",
    )
    _forest(
        axes[0, 1],
        adjusted,
        estimate_column="estimate",
        label_column=adjusted_label,
        title="Primary adjusted association",
        color=palette["blue"],
    )
    add_panel_label(axes[0, 1], "B", x=-0.12, y=1.04)

    _robustness_matrix_status(
        axes[1, 0],
        robustness,
        color=palette["blue_soft"],
    )
    add_panel_label(axes[1, 0], "C", x=-0.12, y=1.04)

    _robustness_coverage(axes[1, 1], robustness_summary, color=palette["orange"])
    add_panel_label(axes[1, 1], "D", x=-0.12, y=1.04)

    max_y_px = float(fig.bbox.width) * 0.20
    a_lines = _wrap_y_ticks_px(axes[0, 0], max_px=max_y_px, fontsize=5.5)
    b_lines = _wrap_y_ticks_px(axes[0, 1], max_px=max_y_px, fontsize=6.0)
    c_lines = max(
        (len(t.get_text().splitlines()) for t in axes[1, 0].get_yticklabels()), default=1
    )
    d_lines = max(
        (len(t.get_text().splitlines()) for t in axes[1, 1].get_yticklabels()), default=1
    )
    _ensure_status_strip_room(fig, [axes[1, 0], axes[1, 1]])
    cur_w, cur_h = fig.get_size_inches()
    top_need = 1.8 + 0.25 * max(len(balance) * a_lines, len(adjusted) * b_lines)
    bot_need = 1.8 + 0.26 * max(len(robustness) * c_lines, len(robustness_summary) * d_lines)
    if max(a_lines, b_lines, c_lines, d_lines) > 1 and top_need + bot_need > cur_h:
        fig.set_size_inches(cur_w, top_need + bot_need, forward=False)

    panels = (
        (
            "baseline_balance",
            "Baseline balance",
            "descriptive_result",
            "standardized_difference",
            input_keys[0],
        ),
        (
            "primary_adjusted_association",
            "Primary adjusted association",
            "primary_estimand",
            "forest",
            input_keys[1],
        ),
        (
            "robustness_specification_status",
            "Sensitivity-specification status",
            "robustness",
            "sensitivity_specification_status",
            input_keys[2],
        ),
        (
            "robustness_coverage",
            "Sensitivity-analysis coverage",
            "robustness",
            "sensitivity_coverage_matrix",
            input_keys[3],
        ),
    )
    contract = make_figure_contract(
        figure_id=f"figure:{figure_product}",
        core_claim=(
            "Observed baseline balance contextualizes the primary adjusted "
            "association and its prespecified robustness estimates."
        ),
        archetype="quantitative_grid",
        width_mm=float(fig.get_figwidth()) * 25.4,
        height_mm=float(fig.get_figheight()) * 25.4,
        panels=[
            {
                "panel_id": panel_id,
                "title": title,
                "role": role,
                "article_role": role,
                "chart_type": chart_type,
                "claim": f"This panel visualizes values from {source} without refitting.",
                "evidence_ids": [evidence[source]],
                "metadata": {
                    "source_products": [source],
                    "source_data": [f"{source.partition(':')[2]}_source_data.csv"],
                    **_robustness_audit_metadata(source),
                },
            }
            for panel_id, title, role, chart_type, source in panels
        ],
        source_data=source_files,
        reader_caption=_reader_caption(panels, letters="ABCD"),
        statistics_note=(
            "All source rows and original columns are preserved in source-data "
            "files. The renderer performs no model fitting or row selection."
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
    summary = {
        "step_id": step_id,
        "status": "ok",
        "analysis_status": "ok",
        "method": "deterministic_balance_association_figure",
        "analysis_family": "association",
        "deterministic_standard_analysis": "balance_association_figure",
        "rendering_only": True,
        "source_inputs": list(input_keys),
        "source_data_files": source_files,
        "figure_files": [
            path.name for key, path in outputs.items() if key != "contract"
        ],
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


def render_association_publication_figure(
    *,
    bound: Mapping[str, BoundTypedInput],
    out_dir: Path,
    step_id: str,
    figure_product: str,
    input_keys: tuple[str, ...],
    display_labels: Mapping[str, str] | None = None,
    panel_placements: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Render all four bound products without fitting or selecting a model."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if tuple(input_keys) == COHORT_BALANCE_ASSOCIATION_COMPOSITE_INPUTS:
        return _render_cohort_balance_association_figure(
            bound=bound,
            out_dir=out_dir,
            step_id=step_id,
            figure_product=figure_product,
            input_keys=input_keys,
        )
    if tuple(input_keys) == BALANCE_ASSOCIATION_COMPOSITE_INPUTS:
        return _render_balance_association_figure(
            bound=bound,
            out_dir=out_dir,
            step_id=step_id,
            figure_product=figure_product,
            input_keys=input_keys,
        )

    distribution = (
        bound["table:exposure_outcome_distribution"].frame.copy()
        if "table:exposure_outcome_distribution" in bound
        else None
    )
    absolute_context = (
        _absolute_risk_context(bound["table:absolute_risk_context"].frame)
        if "table:absolute_risk_context" in bound
        else None
    )
    adjusted = _validate_interval_table(
        bound["table:adjusted_association_estimates"].frame,
        estimate_column="estimate",
        require_fitted=True,
    )
    robustness_key = next(
        (
            key
            for key in ("table:robustness_matrix", "table:robustness_summary")
            if key in bound
        ),
        None,
    )
    robustness = (
        bound[robustness_key].frame.copy() if robustness_key is not None else None
    )
    if robustness_key == "table:robustness_matrix" and robustness is not None:
        robustness = _validate_interval_table(
            robustness,
            estimate_column="point_estimate",
        )
    missingness_key = next(
        (
            key
            for key in (
                "table:measurement_missingness",
                "table:missingness_measurement_audit",
            )
            if key in bound
        ),
        None,
    )
    missingness = (
        _measurement_missingness(bound[missingness_key].frame)
        if missingness_key is not None
        else None
    )
    availability = (
        _measurement_availability(bound["table:measurement_process_audit"].frame)
        if "table:measurement_process_audit" in bound
        and "table:measurement_missingness" not in bound
        else None
    )
    robustness_summary = (
        bound["table:robustness_summary"].frame.copy()
        if robustness_key == "table:robustness_matrix"
        and "table:robustness_summary" in bound
        else None
    )
    completeness = (
        _component_completeness(
            bound["table:exposure_component_completeness_audit"].frame
        )
        if "table:exposure_component_completeness_audit" in bound
        else None
    )
    scientific_sensitivity_key = next(
        (
            key
            for key in bound
            if key
            not in {
                "table:exposure_outcome_distribution",
                "table:adjusted_association_estimates",
                "table:exposure_component_completeness_audit",
                "table:absolute_risk_context",
                "table:robustness_matrix",
                "table:robustness_summary",
                "table:measurement_missingness",
                "table:missingness_measurement_audit",
                "table:measurement_process_audit",
            }
        ),
        None,
    )
    scientific_sensitivity = None
    if scientific_sensitivity_key is not None:
        scientific_sensitivity = _validate_interval_table(
            bound[scientific_sensitivity_key].frame,
            estimate_column="estimate",
        )
        if not scientific_sensitivity["converged"].astype(bool).all():
            raise ValueError("scientific sensitivity table contains non-converged rows")
        scientific_sensitivity["effect_scale"] = scientific_sensitivity[
            "effect_measure"
        ]

    if distribution is not None:
        levels = distribution.loc[
            distribution["row_role"].astype(str).eq("exposure_level")
        ].copy()
        if levels.empty:
            raise ValueError("exposure/outcome distribution has no exposure-level rows")
        for column in (
            "n_rows",
            "exposure_denominator",
            "outcome_events",
            "outcome_denominator",
        ):
            levels[column] = _integers(levels, column)
        levels["exposure_pct"] = _association_finite_series(levels, "exposure_pct")
        levels["outcome_rate_pct"] = _association_finite_series(
            levels, "outcome_rate_pct"
        )
        if (
            (levels["exposure_denominator"] <= 0).any()
            or (levels["n_rows"] > levels["exposure_denominator"]).any()
            or (levels["outcome_denominator"] <= 0).any()
            or (levels["outcome_events"] > levels["outcome_denominator"]).any()
        ):
            raise ValueError(
                "distribution counts do not nest within positive denominators"
            )
        expected_prevalence = 100.0 * levels["n_rows"] / levels["exposure_denominator"]
        expected_rates = (
            100.0 * levels["outcome_events"] / levels["outcome_denominator"]
        )
        if (
            not np.isclose(
                levels["exposure_pct"], expected_prevalence, rtol=0.0, atol=5e-6
            ).all()
            or not np.isclose(
                levels["outcome_rate_pct"], expected_rates, rtol=0.0, atol=5e-6
            ).all()
        ):
            raise ValueError("distribution percentages do not reconcile to counts")
        has_risk_ci = {"ci_low_pct", "ci_high_pct"} <= set(levels.columns)
        if has_risk_ci:
            levels["ci_low_pct"] = _association_finite_series(levels, "ci_low_pct")
            levels["ci_high_pct"] = _association_finite_series(levels, "ci_high_pct")
            if (levels["ci_low_pct"] > levels["outcome_rate_pct"]).any() or (
                levels["outcome_rate_pct"] > levels["ci_high_pct"]
            ).any():
                raise ValueError(
                    "risk confidence intervals must contain reported rates"
                )
    else:
        levels = absolute_context
        has_risk_ci = True

    if (
        robustness_key == "table:robustness_matrix"
        and robustness is not None
        and not robustness["converged"].astype(bool).all()
    ):
        raise ValueError("robustness matrix contains non-converged rows")

    source_files = [_source_copy(bound[key], out_dir) for key in input_keys]
    evidence = {key: str(item.evidence_id or "") for key, item in bound.items()}
    labels = {
        key: concise_clinical_level(value) if "=" in key else value
        for key, value in (display_labels or {}).items()
    }
    context = _caption_context(bound, step_id)
    for grouping in context.get("cohort", {}).get("provenance", {}).get("exposure_group_labels", []):
        labels.update(grouped_axis_labels(grouping, labels))
    palette = apply_publication_style(font_size=7.5)
    placements = dict(panel_placements or {})
    # Coverage still needs drawing when its declared destination is the audit
    # surface; it is removed from the main canvas below, never discarded.
    show_panel_d = robustness_summary is not None or placements.get("D", "main") == "main"
    if show_panel_d:
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.0), constrained_layout=True)
    else:
        fig = plt.figure(figsize=(7.2, 5.0), constrained_layout=True)
        grid = fig.add_gridspec(2, 2, height_ratios=(1.0, 0.28))
        axes = np.empty((2, 2), dtype=object)
        axes[0, 0] = fig.add_subplot(grid[0, 0])
        axes[0, 1] = fig.add_subplot(grid[0, 1])
        axes[1, 0] = fig.add_subplot(grid[1, :])
        axes[1, 1] = None

    ax = axes[0, 0]
    x = np.arange(len(levels))
    if distribution is not None:
        prevalence_values = levels["exposure_pct"].to_numpy(dtype=float)
        risk_values = levels["outcome_rate_pct"].to_numpy(dtype=float)
        risk_yerr = None
        if has_risk_ci:
            risk_yerr = np.vstack(
                [
                    risk_values - levels["ci_low_pct"],
                    levels["ci_high_pct"] - risk_values,
                ]
            )
        prevalence_yerr = None
        if {"exposure_ci_low_pct", "exposure_ci_high_pct"} <= set(levels.columns):
            low = _association_finite_series(levels, "exposure_ci_low_pct")
            high = _association_finite_series(levels, "exposure_ci_high_pct")
            if (low > levels["exposure_pct"]).any() or (
                levels["exposure_pct"] > high
            ).any():
                raise ValueError(
                    "prevalence confidence intervals must contain reported prevalence"
                )
            prevalence_yerr = np.vstack(
                [prevalence_values - low, high - prevalence_values]
            )
        exposure_name = str(levels.iloc[0].get("exposure_column") or "exposure")
        level_labels = []
        for value in levels["exposure_level"]:
            numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
            raw = (
                str(int(numeric))
                if pd.notna(numeric) and float(numeric).is_integer()
                else str(value)
            )
            ordinal_scope = re.sub(r"_(max|min|first|last)$", "", exposure_name)
            declared_level = label_lookup(f"{ordinal_scope}_{raw}", labels)
            level_labels.append(
                labels.get(
                    f"{exposure_name}={raw}",
                    declared_level.split(":", 1)[0]
                    if declared_level
                    else _label(value),
                )
            )
        absolute_title = "Exposure prevalence and observed outcome risk"
    else:
        risk_exposure = (
            str(levels["exposure"].dropna().iloc[0])
            if "exposure" in levels.columns and levels["exposure"].notna().any()
            else None
        )

        def level_label(value: Any) -> str:
            declared = (
                scoped_label_lookup(risk_exposure, value, labels)
                if risk_exposure
                else None
            )
            return declared or str(value)

        absolute_title = _draw_absolute_risk_points(
            ax,
            levels,
            color=palette["orange"],
            neutral="#6F6F6F",
            level_label=level_label,
            wrap_labels=False,
        )
        if risk_exposure:
            ax.set_xlabel(display_label(risk_exposure, labels))
    if distribution is not None:
        width = 0.36
        ax.bar(
            x - width / 2,
            prevalence_values,
            width,
            color=palette["blue_soft"],
            yerr=prevalence_yerr,
            capsize=2.5,
            label="Exposure prevalence",
        )
        ax.bar(
            x + width / 2,
            risk_values,
            width,
            color=palette["orange"],
            yerr=risk_yerr,
            capsize=2.5,
            label="Outcome risk",
        )
        ax.legend(frameon=False, fontsize=7.0)
        ax.set_xlim(-0.55, len(x) - 0.45)
        bar_tops = [*prevalence_values, *risk_values]
        if prevalence_yerr is not None:
            bar_tops.extend(prevalence_values + prevalence_yerr[1])
        if risk_yerr is not None:
            bar_tops.extend(risk_values + risk_yerr[1])
        max_bar_top = max(float(v) for v in bar_tops) if bar_tops else 100.0
        ax.set_ylim(0, min(max(max_bar_top * 1.28, 15.0), 125.0))
        if ax.get_ylim()[1] > 100.0:
            ax.set_yticks([t for t in ax.get_yticks() if 0.0 <= t <= 100.0])
        ax.set_xticks(
            x,
            level_labels,
            rotation=0,
            ha="center",
            fontsize=6.5,
        )
        ax.set_xlabel(display_label(exposure_name, labels))
        ax.set_ylabel("Percent")
    else:
        outcomes = (
            adjusted["outcome"].dropna().astype(str).unique()
            if "outcome" in adjusted.columns
            else ()
        )
        ax.set_ylabel(
            f"{display_label(outcomes[0], labels)} (%)"
            if len(outcomes) == 1
            else "Observed outcome risk (%)"
        )
    ax.set_title(absolute_title, loc="left", pad=7)
    add_panel_label(ax, "a", x=-0.12, y=1.04)

    adjusted_label = "model_id"
    for candidate in ("contrast", "exposure", "model_id"):
        if (
            candidate in adjusted.columns
            and adjusted[candidate].notna().all()
            and adjusted[candidate].astype(str).str.strip().ne("").all()
        ):
            adjusted_label = candidate
            break
    exposure_name = None
    if distribution is not None and "exposure_column" in levels.columns:
        exposure_name = str(levels.iloc[0]["exposure_column"])
    reader_contrasts = _reader_contrast_labels(
        adjusted, exposure_name=exposure_name, display_labels=labels
    )
    if reader_contrasts is not None:
        adjusted = adjusted.copy()
        adjusted["_reader_contrast"] = reader_contrasts
        adjusted_label = "_reader_contrast"
    _forest(
        axes[0, 1],
        adjusted,
        estimate_column="estimate",
        label_column=adjusted_label,
        title="Primary adjusted association",
        color=palette["blue"],
        reference_label=_forest_reference_label(adjusted, labels),
        label_formatter=(lambda value: str(value))
        if adjusted_label == "_reader_contrast"
        else _label
        if adjusted_label == "contrast"
        else None,
    )
    contrast_exposures = (
        adjusted["exposure"].dropna().astype(str).unique()
        if "exposure" in adjusted.columns
        else ()
    )
    if len(contrast_exposures) == 1:
        exposure_label = display_label(contrast_exposures[0], labels)
        scope_pattern = re.compile(rf"(?<!\w){re.escape(exposure_label)}(?!\w)", re.IGNORECASE)
        if not all(scope_pattern.search(tick.get_text()) for tick in axes[0, 1].get_yticklabels()):
            axes[0, 1].set_ylabel(exposure_label)
    add_panel_label(axes[0, 1], "b", x=-0.12, y=1.04)

    if scientific_sensitivity is not None and scientific_sensitivity_key is not None:
        _forest(
            axes[1, 0],
            scientific_sensitivity,
            estimate_column="estimate",
            label_column="analysis_id",
            title="Scientific sensitivity analyses",
            color=palette["blue_soft"],
        )
        panel_c = (
            "Scientific sensitivity analyses",
            "robustness",
            scientific_sensitivity_key,
        )
    elif robustness_key == "table:robustness_matrix" and robustness is not None:
        _robustness_matrix_status(
            axes[1, 0],
            robustness,
            color=palette["blue_soft"],
        )
        panel_c = (
            "Sensitivity-specification status",
            "robustness",
            "table:robustness_matrix",
        )
    elif robustness_key == "table:robustness_summary" and robustness is not None:
        _robustness_coverage(axes[1, 0], robustness, color=palette["blue_soft"])
        panel_c = (
            "Sensitivity-analysis coverage",
            "robustness",
            "table:robustness_summary",
        )
    elif missingness is not None and missingness_key is not None:
        _draw_missingness(axes[1, 0], missingness, color=palette["blue_soft"])
        panel_c = ("Measurement missingness", "data_quality", missingness_key)
    else:  # pragma: no cover - guarded by exact typed profiles
        raise ValueError("association composite has no third-panel source")
    add_panel_label(axes[1, 0], "c", x=-0.12, y=1.04)

    if not show_panel_d:
        panel_d = None
    elif completeness is not None:
        _draw_component_completeness(axes[1, 1], completeness)
        panel_d = (
            "Component completeness",
            "data_quality",
            "table:exposure_component_completeness_audit",
        )
    elif missingness is not None and missingness_key is not None:
        _draw_missingness(axes[1, 1], missingness, color=palette["orange"])
        panel_d = ("Measurement missingness", "data_quality", missingness_key)
    elif availability is not None:
        quality = availability.sort_values("availability_pct", ascending=True)
        label_column = "concept" if "concept" in quality.columns else "variable"
        positions = np.arange(len(quality))
        axes[1, 1].barh(positions, quality["availability_pct"], color=palette["orange"])
        axes[1, 1].set_yticks(
            positions,
            [display_label(value) for value in quality[label_column]],
            fontsize=5.5,
        )
        axes[1, 1].set_xlim(0, 100)
        axes[1, 1].set_xlabel("Available among eligible (%)")
        axes[1, 1].set_title("Measurement availability", loc="left", pad=7)
        panel_d = (
            "Measurement availability",
            "data_quality",
            "table:measurement_process_audit",
        )
    elif robustness_summary is not None:
        _robustness_coverage(
            axes[1, 1],
            robustness_summary,
            color=palette["orange"],
        )
        panel_d = (
            "Sensitivity-analysis coverage",
            "robustness",
            "table:robustness_summary",
        )
    else:  # pragma: no cover - guarded by exact typed profiles
        raise ValueError("association composite has no fourth-panel source")
    if show_panel_d:
        add_panel_label(axes[1, 1], "d", x=-0.12, y=1.04)
    audit_strips = {"Sensitivity-specification status", "Sensitivity-analysis coverage"}
    if (
        show_panel_d
        and panel_c[0] in audit_strips
        and panel_d is not None
        and panel_d[0] in audit_strips
    ):
        # Status strips carry a few counts, not a result: they do not get the
        # height of a result panel.
        axes[0, 0].get_gridspec().set_height_ratios((1.0, 0.42))
        fig.set_size_inches(7.2, 5.4)

    if scientific_sensitivity is not None:
        panel_specs = (
            (
                "absolute_risk_context",
                absolute_title,
                "descriptive_result",
                "grouped_absolute_risk",
                "table:exposure_outcome_distribution",
            ),
            (
                "primary_adjusted_association",
                "Primary adjusted association",
                "primary_estimand",
                "forest_plot",
                "table:adjusted_association_estimates",
            ),
            (
                "scientific_sensitivity",
                "Scientific sensitivity analyses",
                "robustness",
                "sensitivity_forest_plot",
                scientific_sensitivity_key,
            ),
            (
                "component_completeness",
                "Component completeness",
                "data_quality",
                "availability_heatmap",
                "table:exposure_component_completeness_audit",
            ),
        )
        if not show_panel_d:
            panel_specs = panel_specs[:3]
    else:
        panel_specs = (
            (
                "A",
                absolute_title,
                "descriptive_result",
                (
                    "event_rate_panel"
                    if distribution is not None
                    else "dot_interval_absolute_risk"
                ),
                (
                    "table:exposure_outcome_distribution"
                    if distribution is not None
                    else "table:absolute_risk_context"
                ),
            ),
            (
                "B",
                "Primary adjusted association",
                "primary_estimand",
                "forest",
                "table:adjusted_association_estimates",
            ),
            (
                "C",
                panel_c[0],
                panel_c[1],
                (
                    "sensitivity_coverage_matrix"
                    if panel_c[2] == "table:robustness_summary"
                    else "sensitivity_specification_status"
                )
                if panel_c[1] == "robustness"
                else "bar",
                panel_c[2],
            ),
        )
        if show_panel_d and panel_d is not None:
            panel_specs = (
                *panel_specs,
                (
                    "D",
                    panel_d[0],
                    panel_d[1],
                    (
                        "sensitivity_coverage_matrix"
                        if panel_d[1] == "robustness"
                        else "availability_panel"
                    ),
                    panel_d[2],
                ),
            )
        if tuple(input_keys) == ABSOLUTE_RISK_ASSOCIATION_COMPOSITE_INPUTS:
            panel_specs = tuple(
                (panel_id, *spec[1:])
                for panel_id, spec in zip(
                    (
                        "absolute_risk_context",
                        "primary_adjusted_association",
                        "robustness_specification_status",
                        "robustness_coverage",
                    ),
                    panel_specs,
                )
            )
    audit_specs = [
        spec for spec in panel_specs
        if spec[3] in {"sensitivity_coverage_matrix", "sensitivity_specification_status"}
    ]
    audit_outputs = {}
    if audit_specs:
        audit_outputs = save_association_coverage_audit(
            out_path=out_dir / f"{figure_product}_audit", panels=audit_specs,
            frames={key: item.frame for key, item in bound.items()},
            evidence=evidence, color=palette["blue_soft"],
        )
        main_axes = []
        for spec, axis in zip(panel_specs, axes.flat):
            if spec in audit_specs:
                fig.delaxes(axis)
            else:
                main_axes.append(axis)
        panel_specs = tuple(spec for spec in panel_specs if spec not in audit_specs)
        columns = 1 if len(main_axes) == 2 else 2
        grid = fig.add_gridspec((len(main_axes) + columns - 1) // columns, columns)
        for index, axis in enumerate(main_axes):
            axis.set_subplotspec(grid[index])
            for text in axis.texts:
                if text.get_text() in tuple("abcd"):
                    text.set_text("abcd"[index])
        fig.set_size_inches(183 / 25.4, 137 / 25.4)
    if len(fig.axes) == 2:
        _inset_forest_row_labels(axes[0, 1])
        wrap_axis_tick_labels(axes[0, 0], "x")
    else:
        max_y_px = min(float(fig.bbox.width) * 0.19, float(fig.dpi) * 1.38)
        _wrap_y_ticks_px(axes[0, 1], max_px=max_y_px, fontsize=6.5)
        for lower_ax in fig.axes:
            if lower_ax in {axes[0, 0], axes[0, 1]}:
                continue
            if lower_ax.get_yticklabels() and any(t.get_text() for t in lower_ax.get_yticklabels()):
                _wrap_y_ticks_px(
                    lower_ax,
                    max_px=min(float(fig.bbox.width) * 0.15, float(fig.dpi) * 1.08),
                    fontsize=5.8,
                )
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        if distribution is not None:
            from matplotlib.font_manager import FontProperties

            pitch_px = float(axes[0, 0].get_window_extent(renderer).width) / max(len(x) + 0.10, 1.0)
            slot_px = max(pitch_px * 0.80, 28.0)
            tick_fs = 6.5
            tick_font = FontProperties(size=tick_fs)
            wrapped_x = [
                wrap_figure_label(lbl, renderer=renderer, font=tick_font, width=slot_px)
                for lbl in level_labels
            ]
            # If words still split in a narrow 2x2 column, step tick font down within journal floor.
            if any(
                any(w not in set(c.split()) for w in orig.split() if len(w) <= 18)
                for orig, c in zip(level_labels, wrapped_x)
            ):
                tick_fs = 5.8
                tick_font = FontProperties(size=tick_fs)
                wrapped_x = [
                    wrap_figure_label(lbl, renderer=renderer, font=tick_font, width=slot_px)
                    for lbl in level_labels
                ]
            axes[0, 0].set_xticks(x, wrapped_x, fontsize=tick_fs)
            max_x_lines = max((len(lbl.splitlines()) for lbl in wrapped_x), default=1)
            if max_x_lines > 2:
                cur_w, cur_h = fig.get_size_inches()
                fig.set_size_inches(cur_w, max(cur_h, 5.4 + 0.22 * (max_x_lines - 2)), forward=False)
        else:
            wrap_axis_tick_labels(axes[0, 0], "x")
    # Keep the declared physical canvas through the shared tight-crop exporter.
    from matplotlib.patches import Rectangle

    fig.set_figwidth(183 / 25.4)
    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure,
                             facecolor="none", edgecolor="none"))
    contract = make_figure_contract(
        figure_id=f"figure:{figure_product}",
        core_claim=(
            "The bound tables jointly show observed absolute risk, the primary "
            "adjusted association, and their declared supporting context."
        ),
        archetype="quantitative_grid",
        width_mm=183.0,
        height_mm=float(fig.get_figheight() * 25.4),
        panels=[
            {
                "panel_id": panel_id,
                "title": title,
                "role": role,
                "article_role": role,
                "chart_type": chart_type,
                "claim": f"This panel visualizes values from {source} without refitting.",
                "evidence_ids": [evidence[source]],
                "metadata": {
                    "source_products": [source],
                    "source_data": [f"{source.partition(':')[2]}_source_data.csv"],
                    **_robustness_audit_metadata(source),
                },
            }
            for panel_id, title, role, chart_type, source in panel_specs
        ],
        source_data=source_files,
        reader_caption=_association_caption(
            panel_specs, bound=bound, labels=labels, step_id=step_id,
        ),
        statistics_note=(
            "All source rows and original columns are preserved in source-data files. "
            "The renderer performs no model fitting or scientific row selection."
        ),
    )
    outputs = save_publication_figure(
        fig,
        out_dir / figure_product,
        contract=contract,
        formats=("png", "svg", "pdf", "tiff"),
        dpi=300,
        pad_inches=0,
    )
    plt.close(fig)

    for item in bound.values():
        if sha256_file(item.path) != item.sha256:
            raise ValueError(f"typed input changed while rendering: {item.input_key}")
    summary = {
        "step_id": step_id,
        "status": "ok",
        "analysis_status": "ok",
        "method": "deterministic_composite_association_figure",
        "analysis_family": "association",
        "deterministic_standard_analysis": "composite_association_figure",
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
        "supplementary_panel_ids": [spec[0] for spec in audit_specs],
        **({"supplementary_output_files": {
            f"figure:{figure_product}": f"{figure_product}_audit.png",
        }} if audit_specs else {}),
        "figure_files": [
            path.name for exports in (outputs, audit_outputs)
            for key, path in exports.items() if key != "contract"
        ],
        "figure_path": f"{figure_product}.png",
        "figure_contract": f"{figure_product}.figure_contract.json",
        "contract_files": [f"{figure_product}.figure_contract.json"] + (
            [f"{figure_product}_audit.figure_contract.json"] if audit_specs else []
        ),
        "output_files": {f"figure:{figure_product}": f"{figure_product}.png"},
    }
    (out_dir / "step_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


__all__ = ["render_association_publication_figure"]
