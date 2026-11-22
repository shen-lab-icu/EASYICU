from pathlib import Path
from types import SimpleNamespace as NS

import matplotlib
matplotlib.use('Agg')
import pandas as pd
import pytest

from easyicu.research_agent.figures import continuous_measurement_audit as continuous
from easyicu.research_agent.figures import distribution_availability as distribution


@pytest.mark.parametrize('module', [continuous, distribution])
def test_availability_labels_are_single_line_and_clear_of_adjacent_panel(module, monkeypatch, tmp_path):
    statuses = ['valid observed', 'no source', 'measured/source present but summary missing', 'contradictory/invalid']
    data = NS(distribution_row=pd.DataFrame({'value': [1]}), missingness_rows=pd.DataFrame({'value': [1]}),
              measurement_rows=pd.DataFrame({'count': [40, 30, 20, 10]}),
              status_rows=pd.DataFrame({'variable': ['synthetic'] * 4, 'n': [40, 30, 20, 10]}),
              status_schema=statuses, metric_values=dict(min=1, max=5, q25=2, q75=4, median=3),
              exposure_label='Synthetic measure', unit='units', observed_n=40, denominator_n=100,
              distribution_path=Path('distribution.csv'), missingness_path=Path('missingness.csv'),
              measurement_path=Path('availability.csv'))
    monkeypatch.setattr(module, 'make_figure_contract', lambda **kwargs: None)
    def inspect(fig, *args, **kwargs):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        a, b = fig.axes
        ticks = b.get_yticklabels()
        assert all('\n' not in tick.get_text() for tick in ticks)
        boxes = [tick.get_window_extent(renderer) for tick in ticks]
        assert all(not box.overlaps(a.get_window_extent(renderer)) for box in boxes)
        assert all(not x.overlaps(y) for i, x in enumerate(boxes) for y in boxes[i + 1:])
        return {}
    monkeypatch.setattr(module, 'save_publication_figure', inspect)
    if module is continuous:
        monkeypatch.setattr(module, '_resolve_upstream_manifest_step', lambda *a: {'expected_outputs': []})
        monkeypatch.setattr(module, '_planner_table_roles', lambda *a: {})
        monkeypatch.setattr(module, 'prepare_continuous_measurement_audit_inputs', lambda **kwargs: data)
        module.render_continuous_measurement_audit_bundle(run_dir=tmp_path, current_step_id='synthetic_figure', out_dir=tmp_path / 'out', preverified_parent_artifacts={'step_summary.json': b'{}'})
    else:
        monkeypatch.setattr(module, 'prepare_distribution_availability_inputs', lambda **kwargs: data)
        module.render_distribution_availability_bundle_from_prior_outputs(run_dir=tmp_path, current_step_id='synthetic_figure', out_dir=tmp_path / 'out', preverified_parent_artifacts={'step_summary.json': b'{}', 'a.csv': b'', 'b.csv': b''})
