import json
import re

import pandas as pd

from easyicu.research_agent.execution.runners import robustness_figure_executor as renderer


def _render_grid(monkeypatch, tmp_path, *, include_variants):
    roles = [
        ("Reference low", "primary", True),
        ("Reference high", "primary", True),
        ("Repeated fit", "model", False),
    ]
    if include_variants:
        roles.extend([
            ("Different window", "cohort", True),
            ("Alternate adjustment at low contrast", "model", True),
            ("Alternate adjustment at high contrast", "model", True),
        ])
    rows = pd.DataFrame([
        {
            "spec_id": f"spec_{index}", "spec_label": label, "axis": axis,
            "independent_variant": independent, "converged": True, "effect_scale": "OR",
            "point_estimate": 1.3, "ci_low": 1.1, "ci_high": 1.6,
        }
        for index, (label, axis, independent) in enumerate(roles)
    ])
    binding = {"evidence_id": "synthetic_matrix", "sha256": "a" * 64}
    inputs = {renderer.ROBUSTNESS_FIGURE_INPUT: binding}
    monkeypatch.setattr(renderer, "_load_matrix", lambda **_: (rows, binding, inputs))
    renderer.run_robustness_figure(
        out_dir=tmp_path, run_dir=tmp_path, resolved_inputs=inputs,
        step_id="draw_sensitivity", figure_product="sensitivity",
    )
    contract = json.loads((tmp_path / "sensitivity.figure_contract.json").read_text())
    svg = (tmp_path / "sensitivity.svg").read_text()
    return contract, svg


def test_caption_counts_independent_variants_and_labels_primary_rows(monkeypatch, tmp_path):
    contract, svg = _render_grid(monkeypatch, tmp_path, include_variants=True)

    assert "3 independent sensitivity variants" in contract["reader_caption"]
    assert svg.count("Primary estimate (reference)") == 2
    assert "not an independent variant" in svg


def test_reference_only_caption_omits_an_analysis_count(monkeypatch, tmp_path):
    contract, _ = _render_grid(monkeypatch, tmp_path, include_variants=False)

    assert not re.search(r"\b\d+\s+(?:independent|prespecified)", contract["reader_caption"])
    assert contract["panels"][0]["metadata"]["role_evidence_absent"] is True
