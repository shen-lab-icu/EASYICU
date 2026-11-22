"""Failing-first synthetic tests for U39: forest/risk figure axis limits.

Verifies that forest/ratio effect plots derive x-axis limits and labelled ticks
from all plotted marks, confidence intervals, and null/anchor references with
padding — never stopping at 4 when an effect of 4.8 (or wider interval) is
plotted, and never using a hard-coded upper bound.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from easyicu.research_agent.execution.runners.adjusted_association_executor import (
    ADJUSTED_ASSOCIATION_ESTIMATES_COLUMNS,
)
from easyicu.research_agent.execution.runners.adjusted_association_figure_executor import (
    ADJUSTED_ASSOCIATION_FIGURE_INPUT,
    run_adjusted_association_figure,
)
from easyicu.research_agent.execution.runners.association_publication_figure_renderer import (
    _forest,
)
from easyicu.research_agent.execution.runners.landmark_association_figure_executor import (
    _draw_sensitivity_forest,
)
from easyicu.research_agent.execution.runners.robustness_figure_executor import (
    run_robustness_figure,
)
from easyicu.research_agent.figures.publication import PALETTE_CLINICAL


def _write_adjusted_estimates(tmp_path: Path, rows: list[dict[str, str]]) -> tuple[Path, dict]:
    columns = list(ADJUSTED_ASSOCIATION_ESTIMATES_COLUMNS)
    run_dir = tmp_path / "run"
    (run_dir / "inputs").mkdir(parents=True, exist_ok=True)
    table = run_dir / "inputs" / "adjusted_association_estimates.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    manifest = {
        "step_id": "08_adjusted_effect_figure",
        "inputs": {
            ADJUSTED_ASSOCIATION_FIGURE_INPUT: {
                "declared_kind": "table",
                "evidence_kind": "table",
                "product": "adjusted_association_estimates",
                "evidence_id": "ev_est",
                "sha256": digest,
                "relative_path": "inputs/adjusted_association_estimates.csv",
                "product_contract": {
                    "schema_version": "easyicu.host_typed_product.v4",
                    "columns": columns,
                    "row_count": len(rows),
                },
                "consumption_contract": {
                    "input_key": ADJUSTED_ASSOCIATION_FIGURE_INPUT,
                    "mode": "all_rows",
                    "artifact_sha256": digest,
                    "verified_row_count": len(rows),
                },
                "identity_row": {
                    "input_key": ADJUSTED_ASSOCIATION_FIGURE_INPUT,
                    "product": "adjusted_association_estimates",
                    "sha256": digest,
                },
            }
        },
    }
    return run_dir, manifest


@pytest.mark.parametrize(
    ("estimate", "ci_low", "ci_high"),
    [
        (4.80, 4.40, 4.85),
        (4.80, 3.60, 6.40),
        (14.20, 9.50, 21.30),
    ],
)
def test_u39_adjusted_forest_xlim_and_ticks_cover_interval_beyond_four(
    tmp_path: Path, monkeypatch, estimate: float, ci_low: float, ci_high: float
) -> None:
    captured: list[tuple[tuple[float, float], list[float]]] = []
    orig_close = plt.close

    def _capture_close(fig=None):
        if fig is not None and hasattr(fig, "axes") and fig.axes:
            ax = fig.axes[0]
            fig.canvas.draw()
            captured.append((tuple(float(v) for v in ax.get_xlim()), [float(t) for t in ax.get_xticks()]))
        return orig_close(fig)

    monkeypatch.setattr(plt, "close", _capture_close)

    rows = [
        {
            "fit_status": "fitted",
            "estimate": "1.25",
            "ci_low": "1.05",
            "ci_high": "1.48",
            "effect_scale": "odds_ratio",
            "exposure": "synth_exposure",
            "requirement_id": "primary_level_1",
            "outcome": "synth_outcome",
            "covariates": "synth_age",
            "estimator_kind": "logistic",
            "analysis_set": "complete_case",
            "n": "400",
            "n_events": "80",
            "standard_error": "0.08",
            "notes": "",
        },
        {
            "fit_status": "fitted",
            "estimate": str(estimate),
            "ci_low": str(ci_low),
            "ci_high": str(ci_high),
            "effect_scale": "odds_ratio",
            "exposure": "synth_exposure",
            "requirement_id": "primary_level_2",
            "outcome": "synth_outcome",
            "covariates": "synth_age",
            "estimator_kind": "logistic",
            "analysis_set": "complete_case",
            "n": "400",
            "n_events": "80",
            "standard_error": "0.10",
            "notes": "",
        },
    ]
    run_dir, manifest = _write_adjusted_estimates(tmp_path, rows)
    run_adjusted_association_figure(
        out_dir=tmp_path / "out",
        run_dir=run_dir,
        resolved_inputs=manifest,
        step_id="08_adjusted_effect_figure",
        figure_product="adjusted_effect",
    )

    assert captured
    xlim, ticks = captured[-1]
    assert xlim[0] < min(1.0, 1.05, ci_low)
    assert xlim[1] > max(ci_high, estimate)
    visible_ticks = [t for t in ticks if xlim[0] <= t <= xlim[1]]
    assert visible_ticks
    assert max(visible_ticks) >= ci_high, (
        f"x-axis ticks {visible_ticks} stopped below plotted interval upper bound {ci_high} (xlim={xlim})"
    )


def test_u39_association_publication_forest_ticks_do_not_stop_at_four() -> None:
    frame = pd.DataFrame(
        [
            {
                "contrast": "Moderate vs low",
                "estimate": 1.40,
                "ci_low": 1.15,
                "ci_high": 1.70,
                "effect_scale": "odds_ratio",
            },
            {
                "contrast": "High vs low",
                "estimate": 4.80,
                "ci_low": 4.40,
                "ci_high": 4.85,
                "effect_scale": "odds_ratio",
            },
        ]
    )
    fig, ax = plt.subplots()
    try:
        _forest(
            ax,
            frame,
            estimate_column="estimate",
            label_column="contrast",
            title="Adjusted odds ratio",
            color="blue",
        )
        fig.canvas.draw()
        xlim = tuple(float(v) for v in ax.get_xlim())
        visible_ticks = [float(t) for t in ax.get_xticks() if xlim[0] <= float(t) <= xlim[1]]
        assert xlim[0] < 1.0
        assert xlim[1] > 4.85
        assert max(visible_ticks) >= 4.80
    finally:
        plt.close(fig)


def test_u39_robustness_forest_uses_log_safe_ticks_and_covers_anchor_beyond_four(
    tmp_path: Path, monkeypatch
) -> None:
    captured: list[tuple[tuple[float, float], list[float]]] = []
    orig_close = plt.close

    def _capture_close(fig=None):
        if fig is not None and hasattr(fig, "axes") and fig.axes:
            ax = fig.axes[0]
            fig.canvas.draw()
            captured.append((tuple(float(v) for v in ax.get_xlim()), [float(t) for t in ax.get_xticks()]))
        return orig_close(fig)

    monkeypatch.setattr(plt, "close", _capture_close)

    frame = pd.DataFrame(
        [
            {
                "spec_id": "primary_spec",
                "spec_label": "Primary specification",
                "axis": "primary",
                "point_estimate": 4.80,
                "ci_low": 3.90,
                "ci_high": 5.90,
                "contrast_id": "x:high_vs_low",
                "contrast_label": "High vs low",
                "independent_variant": True,
                "estimability_status": "estimated",
                "effect_scale": "OR",
                "converged": True,
                "effect_unit": "category contrast",
                "estimand_id": "synth_endpoint",
                "n": 400,
                "model_contract_n": 400,
                "event_n": 80,
                "source_model_id": "primary_spec",
                "notes": "",
            },
            {
                "spec_id": "alt_spec",
                "spec_label": "Alternative specification",
                "axis": "covariate",
                "point_estimate": 4.50,
                "ci_low": 3.60,
                "ci_high": 5.60,
                "contrast_id": "x:high_vs_low",
                "contrast_label": "High vs low",
                "independent_variant": True,
                "estimability_status": "estimated",
                "effect_scale": "OR",
                "converged": True,
                "effect_unit": "category contrast",
                "estimand_id": "synth_endpoint",
                "n": 400,
                "model_contract_n": 400,
                "event_n": 80,
                "source_model_id": "alt_spec",
                "notes": "",
            },
        ]
    )
    run_dir = tmp_path / "run"
    in_dir = run_dir / "inputs"
    in_dir.mkdir(parents=True)
    csv_path = in_dir / "robustness_matrix.csv"
    frame.to_csv(csv_path, index=False)
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    manifest = {
        "step_id": "09_robustness_fig",
        "inputs": {
            "table:robustness_matrix": {
                "declared_kind": "table",
                "evidence_kind": "table",
                "product": "robustness_matrix",
                "evidence_id": "ev_rob",
                "sha256": digest,
                "relative_path": "inputs/robustness_matrix.csv",
                "product_contract": {
                    "schema_version": "easyicu.host_typed_product.v4",
                    "columns": list(frame.columns),
                    "row_count": len(frame),
                },
                "consumption_contract": {
                    "input_key": "table:robustness_matrix",
                    "mode": "all_rows",
                    "artifact_sha256": digest,
                    "verified_row_count": len(frame),
                },
                "identity_row": {
                    "input_key": "table:robustness_matrix",
                    "product": "robustness_matrix",
                    "sha256": digest,
                },
            }
        },
    }

    run_robustness_figure(
        out_dir=tmp_path / "out",
        run_dir=run_dir,
        resolved_inputs=manifest,
        step_id="09_robustness_fig",
        figure_product="robustness_forest",
        chart_type="sensitivity_forest",
    )
    assert captured
    xlim, ticks = captured[-1]
    assert xlim[0] > 0.0 and xlim[0] < 1.0
    assert xlim[1] > 5.90
    assert all(t > 0.0 for t in ticks), f"log axis emitted non-positive ticks: {ticks}"
    visible_ticks = [t for t in ticks if xlim[0] <= t <= xlim[1]]
    assert max(visible_ticks) >= 5.90


def test_u39_landmark_sensitivity_forest_covers_large_ratios_and_null() -> None:
    primary = pd.DataFrame(
        [
            {
                "exposure": "synth_x",
                "synth_x": 2.0,
                "reference_synth_x": 1.0,
                "adjusted_odds_ratio": 1.80,
                "ci_low": 1.40,
                "ci_high": 2.30,
            },
            {
                "exposure": "synth_x",
                "synth_x": 5.0,
                "reference_synth_x": 1.0,
                "adjusted_odds_ratio": 12.50,
                "ci_low": 9.80,
                "ci_high": 16.00,
            },
        ]
    )
    sensitivity = pd.DataFrame(
        [
            {
                "exposure": "synth_x",
                "exposure_value": 2.0,
                "reference_exposure_value": 1.0,
                "adjusted_odds_ratio": 1.70,
                "ci_low": 1.30,
                "ci_high": 2.20,
            },
            {
                "exposure": "synth_x",
                "exposure_value": 5.0,
                "reference_exposure_value": 1.0,
                "adjusted_odds_ratio": 11.80,
                "ci_low": 9.10,
                "ci_high": 15.20,
            },
        ]
    )
    fig, ax = plt.subplots()
    try:
        _draw_sensitivity_forest(
            ax,
            primary_curve=primary,
            exposure_column="synth_x",
            reference_column="reference_synth_x",
            sensitivity_contrasts=sensitivity,
            palette=PALETTE_CLINICAL,
        )
        fig.canvas.draw()
        xlim = tuple(float(v) for v in ax.get_xlim())
        visible_ticks = [float(t) for t in ax.get_xticks() if xlim[0] <= float(t) <= xlim[1]]
        assert xlim[0] < 1.0
        assert xlim[1] > 16.0
        assert max(visible_ticks) >= 12.50
    finally:
        plt.close(fig)
