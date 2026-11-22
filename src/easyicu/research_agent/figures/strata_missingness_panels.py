"""Publication side panels for strata and measurement missingness."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from .publication import curve_kwargs
from .strata import strata_score_label as _strata_score_label


def _draw_strata_panel(
    ax: Any, frame: pd.DataFrame, *, palette: Dict[str, str], outcome_label: str
) -> None:
    import matplotlib.ticker as mticker
    import numpy as np

    y_values = frame["rate"].astype(float)
    has_intervals = {"lower", "upper"} <= set(frame.columns) and bool(
        frame[["lower", "upper"]].notna().all().all()
    )
    lower_values = (
        frame["lower"].astype(float) if has_intervals else y_values.copy()
    )
    upper_values = (
        frame["upper"].astype(float) if has_intervals else y_values.copy()
    )
    interval_errors = np.vstack(
        [
            (y_values - lower_values).clip(lower=0).to_numpy(),
            (upper_values - y_values).clip(lower=0).to_numpy(),
        ]
    )
    score_label = _strata_score_label(frame)
    if bool(frame.attrs.get("score_is_numeric", True)):
        x = frame["score"].astype(float)
        ax.plot(
            x,
            y_values,
            **curve_kwargs(palette, "blue"),
            marker="s",
            markersize=4.0,
        )
        if has_intervals:
            ax.errorbar(
                x,
                y_values,
                yerr=interval_errors,
                fmt="none",
                ecolor=palette.get("ink_2", "#4A4F57"),
                elinewidth=0.9,
                capsize=0.0,
                zorder=3,
            )
        if "n" in frame.columns:
            for x_value, rate, denominator in zip(x, y_values, frame["n"]):
                if pd.notna(denominator) and float(denominator) > 0:
                    ax.annotate(
                        f"n={int(denominator):,}",
                        (float(x_value), float(rate)),
                        xytext=(4, 4),
                        textcoords="offset points",
                        fontsize=5.8,
                        color=palette.get("neutral", "#8F8F8F"),
                    )
        ax.set_xlabel(score_label)
        ax.set_ylabel(f"{outcome_label} rate")
        ymax = max(
            0.05,
            min(
                1.0,
                float(upper_values.max()) * 1.25 if len(upper_values) else 0.05,
            ),
        )
        ax.set_ylim(0, ymax)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))
        ax.grid(
            axis="y",
            color=palette.get("neutral_light", "#D8D8D8"),
            linewidth=0.5,
            alpha=0.7,
        )
    else:
        y = np.arange(len(frame))
        ax.hlines(
            y,
            xmin=0,
            xmax=y_values,
            color=palette.get("neutral_light", "#D8D8D8"),
            linewidth=1.2,
        )
        ax.errorbar(
            y_values,
            y,
            xerr=interval_errors if has_intervals else None,
            fmt="s",
            color=palette.get("blue", "#0F4D92"),
            ecolor=palette.get("ink_2", "#4A4F57"),
            elinewidth=0.9,
            capsize=0,
            markersize=4.0,
        )
        labels = frame["score"].astype(str).tolist()
        if "n" in frame.columns:
            labels = [
                (
                    f"{label} (n={int(denominator):,})"
                    if pd.notna(denominator) and float(denominator) > 0
                    else label
                )
                for label, denominator in zip(labels, frame["n"])
            ]
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlabel(f"{outcome_label} rate")
        xmax = max(
            0.05,
            min(
                1.0,
                float(upper_values.max()) * 1.35 if len(upper_values) else 0.05,
            ),
        )
        ax.set_xlim(0, xmax)
        ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))
        ax.grid(
            axis="x",
            color=palette.get("neutral_light", "#D8D8D8"),
            linewidth=0.5,
            alpha=0.7,
        )
    ax.set_title(f"Observed outcome by {score_label}", loc="left", pad=3)


def _draw_missingness_panel(
    ax: Any, frame: pd.DataFrame, *, palette: Dict[str, str]
) -> None:
    import matplotlib.ticker as mticker
    import numpy as np

    plot = frame.copy()
    if plot.empty:
        ax.axis("off")
        ax.text(0.0, 0.5, "Missingness not available", va="center")
        return
    y = np.arange(len(plot))
    values = plot["missing_fraction"].astype(float).clip(lower=0)
    ax.barh(y, values, color=palette.get("teal", "#42949E"), height=0.58)
    labels: List[str] = []
    for _, row in plot.iterrows():
        label = str(row["variable"])
        try:
            feature_count = int(row.get("feature_count", 1))
        except (TypeError, ValueError):
            feature_count = 1
        if feature_count > 1:
            label = f"{label} ({feature_count})"
        labels.append(label)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_title("Feature missingness", loc="left", pad=3)
    ax.set_xlabel("Missing")
    xmax = max(0.05, min(1.0, float(values.max()) * 1.35 if len(values) else 0.05))
    ax.set_xlim(0, xmax)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))
    if float(values.max()) == 0.0:
        ax.text(
            0.01,
            0.5,
            "0% missing across displayed variables",
            transform=ax.transAxes,
            va="center",
            ha="left",
            color=palette.get("neutral", "#8F8F8F"),
            fontsize=7.0,
        )
    ax.grid(
        axis="x",
        color=palette.get("neutral_light", "#D8D8D8"),
        linewidth=0.5,
        alpha=0.7,
    )
