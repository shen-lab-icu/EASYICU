import matplotlib
import pandas as pd
import pytest

from easyicu.research_agent.execution.runners import robustness_figure_executor
from easyicu.research_agent.figures.robustness import draw_robustness_coverage, robustness_matrix_to_coverage


@pytest.mark.parametrize("chart", ["sensitivity_forest", "coverage"])
def test_robustness_rows_display_specification_labels(monkeypatch, tmp_path, chart):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Primary model", "Refitted model"]
    frame = pd.DataFrame({
        "spec_id": ["internal_primary", "internal_refit"],
        "spec_label": labels,
        "axis": ["primary", "model"],
        "converged": [True, True],
        "independent_variant": [True, True],
        "point_estimate": [1.2, 1.3], "ci_low": [1.0, 1.1], "ci_high": [1.4, 1.5],
        "effect_scale": ["OR", "OR"],
        "estimand_id": ["synthetic_association", "synthetic_association"],
        "contrast_id": ["contrast", "contrast"], "effect_unit": ["Units", "Units"],
    })
    if chart == "coverage":
        fig, ax = plt.subplots()
        try:
            coverage = robustness_matrix_to_coverage(frame)
            assert coverage["axis"].tolist() == frame["spec_id"].tolist()
            draw_robustness_coverage(ax, coverage, color="#0F4D92")
            displayed = [" ".join(tick.get_text().split()) for tick in ax.get_yticklabels()]
            assert displayed == labels
        finally:
            plt.close(fig)
    else:
        binding = {"evidence_id": "synthetic_matrix", "sha256": "a" * 64}
        inputs = {robustness_figure_executor.ROBUSTNESS_FIGURE_INPUT: binding}
        monkeypatch.setattr(robustness_figure_executor, "_load_matrix", lambda **_: (frame, binding, inputs))
        robustness_figure_executor.run_robustness_figure(
            out_dir=tmp_path, run_dir=tmp_path, resolved_inputs=inputs,
            step_id="draw_sensitivity", figure_product="sensitivity", chart_type=chart,
        )
        svg = (tmp_path / "sensitivity.svg").read_text(encoding="utf-8")
        assert all(label in svg for label in labels)
        assert "internal primary" not in svg and "internal refit" not in svg
