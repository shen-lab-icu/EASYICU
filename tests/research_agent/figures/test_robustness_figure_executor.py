"""The robustness renderer draws the replay owner's grid, and only that.

This file exists because the renderer shipped without one, and the gap hid a
live defect. It claimed a step from ``table:robustness_matrix`` alone, on the
belief that only the deterministic replay owner writes that product. Measured
2026-07-31 against the five real matrices on disk: four were Coder-authored
under three different headers, and for those the renderer would have claimed
the step and then raised at load -- four steps the Coder was drawing turned
into four dead ones. Claiming is a promise to produce the figure, so the
producer check belongs at selection, not only inside the sandbox.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from easyicu.research_agent.execution.runners.deterministic_robustness import (
    _MATRIX_COLUMNS,
)
from easyicu.research_agent.execution.runners.robustness_figure_executor import (
    ROBUSTNESS_FIGURE_INPUT,
    ROBUSTNESS_PRIMARY_EFFECT_INPUT,
    ROBUSTNESS_PRIMARY_ESTIMATE_INPUT,
    robustness_figure_executor_code,
    robustness_figure_executor_owns_step,
    run_robustness_figure,
)
from easyicu.research_agent.figures.robustness import independent_sensitivity_rows
from easyicu.research_agent.schema import AnalysisStep

#: Two real rows from
#: batch_20260729_..._e1_fresh27, the one recorded matrix the replay owner
#: actually wrote. The second specification did not converge, which is why the
#: "labelled, not dropped" behaviour has a real case to stand on.
_REAL_ROWS = [
    {
        "spec_id": "primary",
        "effect_scale": "OR",
        "point_estimate": "1.566375890701969",
        "ci_low": "1.024509145582385",
        "ci_high": "2.3948379978371683",
        "modeled_analytic_n": "1000",
        "axis": "primary",
        "converged": "True",
        "estimability_status": "estimated",
        "membership_n": "1000",
        "membership_executable": "True",
        "notes": "Primary analysis estimate (OR) from step_summary.",
    },
    {
        "spec_id": "alt_missing_complete_case",
        "effect_scale": "OR",
        "axis": "missing",
        "converged": "False",
        "estimability_status": "not_converged",
        "membership_n": "1000",
        "membership_executable": "True",
        "notes": "Strategy is supported by the deterministic estimator adapter.",
    },
]

#: One of the three headers the Coder really wrote for the same product.
_CODER_HEADER = [
    "comparison",
    "primary_n",
    "complete_case_n",
    "n_full",
    "primary_or",
    "complete_case_or",
    "absolute_or_difference",
    "note",
]

_LANDMARK_ODDS_RATIO_COLUMNS = [
    "spec_id",
    "axis",
    "n",
    "events",
    "odds_ratio",
    "ci_low",
    "ci_high",
    "converged",
    "fit_method",
]


def _step(**overrides) -> AnalysisStep:
    payload = {
        "step_id": "07_robustness_sensitivity_figure",
        "planned_analysis_role": "auxiliary",
        "intent": "Draw the locked robustness grid the replay owner refitted.",
        "inputs": [ROBUSTNESS_FIGURE_INPUT],
        "expected_outputs": ["figure:robustness_plot"],
        "method": "visualization",
        "input_consumption_contracts": [
            {
                "schema_version": "easyicu.artifact_consumption/1",
                "input_key": ROBUSTNESS_FIGURE_INPUT,
                "mode": "all_rows",
                "role_column": None,
                "expected_roles": [],
            }
        ],
    }
    payload.update(overrides)
    return AnalysisStep.model_validate(payload)


def _producer_bindings(columns=None):
    return {
        ROBUSTNESS_FIGURE_INPUT: {
            "product_contract": {"columns": list(columns or _MATRIX_COLUMNS)}
        }
    }


def _write_bound_matrix(tmp_path: Path, rows, columns=None):
    columns = list(columns or _MATRIX_COLUMNS)
    run_dir = tmp_path / "run"
    (run_dir / "inputs").mkdir(parents=True, exist_ok=True)
    table = run_dir / "inputs" / "robustness_matrix.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in columns})
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    manifest = {
        "step_id": "07_robustness_sensitivity_figure",
        "inputs": {
            ROBUSTNESS_FIGURE_INPUT: {
                "declared_kind": "table",
                "evidence_kind": "table",
                "product": "robustness_matrix",
                "evidence_id": "ev_1",
                "sha256": digest,
                "relative_path": "inputs/robustness_matrix.csv",
                "product_contract": {
                    "schema_version": "easyicu.host_typed_product.v4",
                    "columns": columns,
                    "row_count": len(rows),
                },
                "consumption_contract": {
                    "input_key": ROBUSTNESS_FIGURE_INPUT,
                    "mode": "all_rows",
                    "artifact_sha256": digest,
                    "verified_row_count": len(rows),
                },
                "identity_row": {
                    "input_key": ROBUSTNESS_FIGURE_INPUT,
                    "product": "robustness_matrix",
                    "sha256": digest,
                },
            }
        },
    }
    return run_dir, manifest


def _bind_statistic(run_dir, manifest, input_key, value):
    product = input_key.split(":", 1)[1]
    path = run_dir / "inputs" / f"{product}.json"
    path.write_text(
        json.dumps({"statistic": product, "value": value}),
        encoding="utf-8",
    )
    manifest["inputs"][input_key] = {
        "declared_kind": "statistic",
        "evidence_kind": "statistic",
        "product": product,
        "evidence_id": f"ev_{product}",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "relative_path": str(path.relative_to(run_dir)),
    }


def test_it_claims_a_step_bound_to_the_replay_owners_matrix():
    assert robustness_figure_executor_owns_step(
        _step(), resolved_bindings=_producer_bindings()
    )


def test_it_claims_the_normalized_primary_effect_input():
    step = _step(
        inputs=[ROBUSTNESS_FIGURE_INPUT, ROBUSTNESS_PRIMARY_EFFECT_INPUT],
        input_consumption_contracts=[
            {
                "schema_version": "easyicu.artifact_consumption/1",
                "input_key": ROBUSTNESS_FIGURE_INPUT,
                "mode": "all_rows",
                "role_column": None,
                "expected_roles": [],
            }
        ],
    )
    bindings = {
        **_producer_bindings(),
        ROBUSTNESS_PRIMARY_EFFECT_INPUT: {},
    }

    assert robustness_figure_executor_owns_step(step, resolved_bindings=bindings)


def test_it_claims_and_renders_signed_landmark_odds_ratio_projection(tmp_path):
    rows = [
        {
            "spec_id": "complete_case_primary_variables",
            "axis": "missing",
            "n": 900,
            "events": 140,
            "odds_ratio": 1.42,
            "ci_low": 1.18,
            "ci_high": 1.71,
            "converged": True,
            "fit_method": "verified_upstream_landmark_rcs_product",
        },
        {
            "spec_id": "landmark_24h",
            "axis": "timing",
            "n": 820,
            "events": 112,
            "odds_ratio": 1.36,
            "ci_low": 1.11,
            "ci_high": 1.66,
            "converged": True,
            "fit_method": "verified_upstream_linear_sensitivity_product",
        },
    ]
    bindings = _producer_bindings(columns=_LANDMARK_ODDS_RATIO_COLUMNS)
    assert robustness_figure_executor_owns_step(
        _step(), resolved_bindings=bindings
    )
    run_dir, manifest = _write_bound_matrix(
        tmp_path,
        rows,
        columns=_LANDMARK_ODDS_RATIO_COLUMNS,
    )

    summary = run_robustness_figure(
        out_dir=tmp_path / "out",
        run_dir=run_dir,
        resolved_inputs=manifest,
        step_id="07_robustness_sensitivity_figure",
        figure_product="robustness_plot",
    )

    assert summary["status"] == "ok"
    assert summary["effect_scale"] == "odds_ratio"
    source = pd.read_csv(tmp_path / "out" / "robustness_plot_source_data.csv")
    assert source["point_estimate"].tolist() == [1.42, 1.36]


def test_the_figure_product_name_does_not_decide_ownership():
    for product in (
        "figure:robustness",
        "figure:robustness_sensitivity",
        "figure:complete_case_robustness",
        "figure:a_synonym_no_planner_has_used_yet",
    ):
        assert robustness_figure_executor_owns_step(
            _step(expected_outputs=[product]), resolved_bindings=_producer_bindings()
        ), product


def test_it_declines_a_matrix_the_coder_shaped():
    """The defect this file was written for: four real matrices look like this."""

    assert not robustness_figure_executor_owns_step(
        _step(), resolved_bindings=_producer_bindings(columns=_CODER_HEADER)
    )


def test_it_declines_a_coder_matrix_that_shares_the_columns_it_reads():
    """Reading the columns it needs is not the same as being the producer's.

    A Coder table can carry ``spec_id``/``point_estimate``/``ci_low`` and still
    mean something else -- a two-by-two audit, a complete-case comparison. What
    makes the grid interpretable is the whole locked contract.
    """

    partial = [
        "spec_id",
        "effect_scale",
        "point_estimate",
        "ci_low",
        "ci_high",
        "axis",
        "converged",
    ]
    assert not robustness_figure_executor_owns_step(
        _step(), resolved_bindings=_producer_bindings(columns=partial)
    )


def test_it_declines_when_no_binding_map_was_supplied():
    assert not robustness_figure_executor_owns_step(_step(), resolved_bindings=None)


def test_it_declines_a_step_that_also_freezes_a_clustering():
    assert not robustness_figure_executor_owns_step(
        _step(trajectory_stability_spec={"n_resamples": 10, "sample_fraction": 0.8}),
        resolved_bindings=_producer_bindings(),
    )


def test_the_entrypoint_does_not_re_derive_ownership():
    """It cannot see the bindings the selector had, so it must not try.

    Re-deriving here is what broke the wiring the moment the producer clause
    landed: the selector said yes, the builder said no, and the step died
    between them.
    """

    code = robustness_figure_executor_code(_step())
    assert "run_robustness_figure(" in code
    assert "figure_product='robustness_plot'" in code


def test_an_interval_too_narrow_to_see_is_printed_not_left_bare(tmp_path):
    """A real interval that renders inside its own marker reads as no interval.

    These are the three rows a recorded run actually drew. Two are
    high-vs-reference contrasts spanning 1.60-1.72; the third is a per-unit
    contrast whose interval is four orders of magnitude tighter, so on the
    shared axis it collapsed to a bare point. The figure then showed a variant
    with an apparently missing interval next to two with full ones, which is
    the opposite of what the matrix recorded.
    """
    rows = [
        {
            "spec_id": "signed_upper_boundary_contrast",
            "effect_scale": "OR",
            "point_estimate": "1.656151776524735",
            "ci_low": "1.5986202812198484",
            "ci_high": "1.7157537278290238",
            "converged": "True",
            "estimability_status": "estimated",
            "axis": "primary",
            "membership_n": "44095",
            "membership_executable": "True",
            "modeled_analytic_n": "44095",
            "notes": "",
        },
        {
            "spec_id": "signed_linear_functional_form_sensitivity",
            "effect_scale": "OR",
            "point_estimate": "0.9999975870226232",
            "ci_low": "0.9999781605874776",
            "ci_high": "1.0000170138351634",
            "converged": "True",
            "estimability_status": "estimated",
            "axis": "functional_form",
            "membership_n": "44095",
            "membership_executable": "True",
            "modeled_analytic_n": "44095",
            "notes": "",
        },
        {
            "spec_id": "complete_case_lactate",
            "effect_scale": "OR",
            "point_estimate": "1.656151776524735",
            "ci_low": "1.5986202812198484",
            "ci_high": "1.7157537278290238",
            "converged": "True",
            "estimability_status": "estimated",
            "axis": "missing",
            "membership_n": "44095",
            "membership_executable": "True",
            "modeled_analytic_n": "44095",
            "notes": "",
        },
    ]
    run_dir, manifest = _write_bound_matrix(tmp_path, rows)
    summary = run_robustness_figure(
        out_dir=tmp_path / "out",
        run_dir=run_dir,
        resolved_inputs=manifest,
        step_id="07_robustness_sensitivity_figure",
        figure_product="robustness_plot",
    )

    assert summary["status"] == "ok"
    contract = json.loads(
        (tmp_path / "out" / "robustness_plot.figure_contract.json").read_text(
            encoding="utf-8"
        )
    )
    metadata = contract["panels"][0]["metadata"]
    assert metadata["sub_axis_resolution_rows"] == []
    assert metadata["chart_type"] == "specification_grid"
    svg = (tmp_path / "out" / "robustness_plot.svg").read_text()
    assert "0.9999976" in svg
    assert "0.9999782" in svg
    assert "1.000017" in svg
    note = contract["statistics_note"]
    note = note if isinstance(note, str) else " ".join(note)
    assert "without a common effect axis" in note


def test_the_figure_says_whether_a_shared_effect_axis_was_authorized(tmp_path):
    """A shared effect scale is not a shared question.

    The planning owner refuses to authorize one axis from `effect_scale`
    alone, because a per-unit OR and a high-vs-reference OR carry the same
    scale while answering different questions. The specification table retains
    each result without implying a common effect axis.
    """
    run_dir, manifest = _write_bound_matrix(tmp_path, _REAL_ROWS)
    run_robustness_figure(
        out_dir=tmp_path / "out",
        run_dir=run_dir,
        resolved_inputs=manifest,
        step_id="07_robustness_sensitivity_figure",
        figure_product="robustness_plot",
    )
    contract = json.loads(
        (tmp_path / "out" / "robustness_plot.figure_contract.json").read_text(
            encoding="utf-8"
        )
    )
    metadata = contract["panels"][0]["metadata"]
    assert metadata["effect_axis_comparability_authorized"] is False
    assert metadata["effect_axis_reason_code"]
    assert "estimand_id" in metadata["effect_axis_missing_identity_columns"]
    note = contract["statistics_note"]
    note = note if isinstance(note, str) else " ".join(note)
    assert "not authorized as directly comparable" in note


def test_it_renders_the_real_grid_and_labels_what_did_not_converge(tmp_path):
    run_dir, manifest = _write_bound_matrix(tmp_path, _REAL_ROWS)
    summary = run_robustness_figure(
        out_dir=tmp_path / "out",
        run_dir=run_dir,
        resolved_inputs=manifest,
        step_id="07_robustness_sensitivity_figure",
        figure_product="robustness_plot",
    )
    assert summary["status"] == "ok"
    assert summary["effect_scale"] == "OR"
    # The line at no effect. ``OR`` is the producer's own spelling and was
    # unrecognised until 2026-07-31, so this forest was drawn with no anchor
    # for a reader to judge an interval against, and nothing recorded that.
    assert summary["null_line_drawn"] is False
    assert summary["specifications_drawn"] == 1
    assert summary["specifications_not_estimable"] == 1
    assert summary["any_specification_not_estimable"] is True
    # The failed specification still travels with the figure.
    source = (tmp_path / "out" / "robustness_plot_source_data.csv").read_text()
    assert "alt_missing_complete_case" in source
    assert (tmp_path / "out" / "robustness_plot.png").is_file()
    contract = json.loads(
        (tmp_path / "out" / "robustness_plot.figure_contract.json").read_text()
    )
    assert contract["panels"][0]["panel_id"] == "robustness_grid"
    assert contract["panels"][0]["metadata"]["article_role"] == "robustness"
    assert contract["panels"][0]["metadata"]["chart_type"] == "specification_grid"
    assert contract["panels"][0]["metadata"]["source_products"] == [
        "table:robustness_matrix"
    ]


def test_one_specification_can_report_multiple_declared_contrasts(tmp_path):
    rows = [
        {
            **_REAL_ROWS[0],
            "spec_id": "age_functional_form_rcs_vs_linear",
            "spec_label": "age: RCS instead of linear adjustment",
            "contrast_id": "lactate:1_vs_2",
            "contrast_label": "1 vs 2",
            "effect_unit": "mmol/L",
        },
        {
            **_REAL_ROWS[0],
            "spec_id": "age_functional_form_rcs_vs_linear",
            "spec_label": "age: RCS instead of linear adjustment",
            "contrast_id": "lactate:4.9_vs_2",
            "contrast_label": "4.9 vs 2",
            "effect_unit": "mmol/L",
        },
    ]
    columns = [
        *_MATRIX_COLUMNS,
        "spec_label",
        "contrast_id",
        "contrast_label",
        "effect_unit",
    ]
    run_dir, manifest = _write_bound_matrix(tmp_path, rows, columns)

    summary = run_robustness_figure(
        out_dir=tmp_path / "out",
        run_dir=run_dir,
        resolved_inputs=manifest,
        step_id="07_robustness_sensitivity_figure",
        figure_product="robustness_plot",
    )

    assert summary["status"] == "ok"
    assert summary["specifications_drawn"] == 2
    svg = (tmp_path / "out" / "robustness_plot.svg").read_text()
    assert "1 vs 2" in svg
    assert "4.9 vs 2" in svg


def test_one_specification_cannot_repeat_the_same_contrast(tmp_path):
    rows = [
        {
            **_REAL_ROWS[0],
            "spec_id": "age_functional_form_rcs_vs_linear",
            "contrast_id": "lactate:1_vs_2",
        },
        {
            **_REAL_ROWS[0],
            "spec_id": "age_functional_form_rcs_vs_linear",
            "contrast_id": "lactate:1_vs_2",
        },
    ]
    columns = [*_MATRIX_COLUMNS, "contrast_id"]
    run_dir, manifest = _write_bound_matrix(tmp_path, rows, columns)

    with pytest.raises(ValueError, match="unique non-empty ids"):
        run_robustness_figure(
            out_dir=tmp_path / "out",
            run_dir=run_dir,
            resolved_inputs=manifest,
            step_id="07_robustness_sensitivity_figure",
            figure_product="robustness_plot",
        )


def test_it_renders_the_normalized_primary_effect_anchor(tmp_path):
    run_dir, manifest = _write_bound_matrix(tmp_path, _REAL_ROWS)
    _bind_statistic(run_dir, manifest, ROBUSTNESS_PRIMARY_EFFECT_INPUT, 1.566)

    summary = run_robustness_figure(
        out_dir=tmp_path / "out",
        run_dir=run_dir,
        resolved_inputs=manifest,
        step_id="07_robustness_sensitivity_figure",
        figure_product="robustness_plot",
    )

    assert summary["anchor_input_bound"] is True
    assert summary["anchor_line_drawn"] is False
    assert "Primary estimate:" not in (tmp_path / "out" / "robustness_plot.svg").read_text()
    source = pd.read_csv(
        tmp_path / "out" / "robustness_plot_bound_statistics_source_data.csv"
    )
    assert source.to_dict("records") == [
        {"statistic": "primary_effect", "value": 1.566}
    ]


def test_it_refuses_conflicting_primary_effect_aliases(tmp_path):
    run_dir, manifest = _write_bound_matrix(tmp_path, _REAL_ROWS)
    _bind_statistic(run_dir, manifest, ROBUSTNESS_PRIMARY_EFFECT_INPUT, 1.566)
    _bind_statistic(run_dir, manifest, ROBUSTNESS_PRIMARY_ESTIMATE_INPUT, 9.999)

    with pytest.raises(ValueError, match="bindings disagree"):
        run_robustness_figure(
            out_dir=tmp_path / "out",
            run_dir=run_dir,
            resolved_inputs=manifest,
            step_id="07_robustness_sensitivity_figure",
            figure_product="robustness_plot",
        )


@pytest.mark.parametrize("mutation", [None, "contrast", "missing_identity", "duplicate", "nonconverged"])
def test_forest_requires_comparable_independent_estimates(tmp_path, mutation):
    rows = [dict(_REAL_ROWS[0], spec_id=f"model_{index}", estimand_id="mortality_association",
                 contrast_id="high_vs_reference", effect_unit="odds_ratio", independent_variant=True)
            for index in range(2)]
    if mutation == "contrast":
        rows[1]["contrast_id"] = "per_unit"
    elif mutation == "missing_identity":
        rows[1]["effect_unit"] = ""
    elif mutation == "duplicate":
        rows[1]["independent_variant"] = False
    elif mutation == "nonconverged":
        rows[1]["converged"] = False
    columns = list(_MATRIX_COLUMNS) + ["estimand_id", "contrast_id", "effect_unit", "independent_variant"]
    run_dir, manifest = _write_bound_matrix(tmp_path, rows, columns)
    _bind_statistic(run_dir, manifest, ROBUSTNESS_PRIMARY_EFFECT_INPUT, 1.566)
    kwargs = dict(out_dir=tmp_path / "out", run_dir=run_dir, resolved_inputs=manifest,
                  step_id="07_robustness_sensitivity_figure", figure_product="robustness_plot", chart_type="sensitivity_forest")
    if mutation:
        with pytest.raises(ValueError, match="common robustness effect axis is not authorized"):
            run_robustness_figure(**kwargs)
        assert not (tmp_path / "out" / "robustness_plot.png").exists()
    else:
        summary = run_robustness_figure(**kwargs)
        assert summary["null_line_drawn"] and summary["anchor_line_drawn"]
        assert summary["chart_type"] == "sensitivity_forest"
        # The legend has to describe the axis the reader is actually looking at:
        # a logarithmic scale, a null line, and an anchor line are three separate
        # claims, and each is drawn only under its own condition.
        caption = json.loads(
            (tmp_path / "out" / "robustness_plot.figure_contract.json").read_text(
                encoding="utf-8"
            )
        )["reader_caption"]
        assert "logarithmic" in caption
        assert "dashed vertical line" in caption
        assert "solid vertical line" in caption
        assert "specification table" not in caption


def test_failed_fit_with_numeric_placeholders_remains_not_estimable(tmp_path):
    rows = [dict(_REAL_ROWS[0], converged=False)]
    run_dir, manifest = _write_bound_matrix(tmp_path, rows)
    summary = run_robustness_figure(out_dir=tmp_path / "out", run_dir=run_dir,
                                  resolved_inputs=manifest, step_id="07_robustness_sensitivity_figure",
                                  figure_product="robustness_plot")
    assert summary["specifications_drawn"] == 0
    assert summary["specifications_not_estimable"] == 1
    assert "Not estimable" in (tmp_path / "out" / "robustness_plot.svg").read_text()


def test_forest_labels_and_legend_do_not_overlap_at_export_size(tmp_path, monkeypatch):
    from easyicu.research_agent.execution.runners import robustness_figure_executor as owner
    save = owner.save_publication_figure
    checked = []

    def inspect_and_save(fig, *args, **kwargs):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ax = fig.axes[0]
        xmin, xmax = ax.get_xlim()
        boxes = [label.get_window_extent(renderer) for value, label in zip(ax.get_xticks(), ax.get_xticklabels())
                 if xmin <= value <= xmax]
        assert len(boxes) >= 2
        assert all(not left.overlaps(right) for index, left in enumerate(boxes) for right in boxes[index + 1:])
        assert all(not legend.get_window_extent(renderer).overlaps(ax.get_window_extent(renderer)) for legend in fig.legends)
        checked.append(True)
        return save(fig, *args, **kwargs)

    monkeypatch.setattr(owner, "save_publication_figure", inspect_and_save)
    test_forest_requires_comparable_independent_estimates(tmp_path, None)
    assert checked == [True]


def test_it_refuses_to_draw_a_matrix_the_replay_owner_did_not_write(tmp_path):
    """The render-time half, checked on its own rather than assumed."""

    run_dir, manifest = _write_bound_matrix(
        tmp_path,
        [{name: "1" for name in _CODER_HEADER}],
        columns=_CODER_HEADER,
    )
    with pytest.raises(ValueError, match="deterministic replay owner"):
        run_robustness_figure(
            out_dir=tmp_path / "out",
            run_dir=run_dir,
            resolved_inputs=manifest,
            step_id="07_robustness_sensitivity_figure",
            figure_product="robustness_plot",
        )


def test_it_refuses_a_digest_that_does_not_match_the_bytes(tmp_path):
    run_dir, manifest = _write_bound_matrix(tmp_path, _REAL_ROWS)
    table = run_dir / "inputs" / "robustness_matrix.csv"
    table.write_text(table.read_text().replace("1.566", "9.999"), encoding="utf-8")
    with pytest.raises(ValueError, match="digest verification failed"):
        run_robustness_figure(
            out_dir=tmp_path / "out",
            run_dir=run_dir,
            resolved_inputs=manifest,
            step_id="07_robustness_sensitivity_figure",
            figure_product="robustness_plot",
        )


def test_it_refuses_a_grid_that_mixes_two_effect_scales(tmp_path):
    run_dir, manifest = _write_bound_matrix(
        tmp_path,
        [_REAL_ROWS[0], {**_REAL_ROWS[0], "spec_id": "alt", "effect_scale": "RD"}],
    )
    with pytest.raises(ValueError, match="mixes effect scales"):
        run_robustness_figure(
            out_dir=tmp_path / "out",
            run_dir=run_dir,
            resolved_inputs=manifest,
            step_id="07_robustness_sensitivity_figure",
            figure_product="robustness_plot",
        )


def test_specification_table_retains_declared_contrasts_and_omits_duplicate_scalar():
    import matplotlib.pyplot as plt
    from easyicu.research_agent.execution.runners.robustness_figure_executor import (
        _draw_specification_table, _validated_rows,
    )
    from easyicu.research_agent.figures.robustness import assess_robustness_effect_comparability

    frame = pd.DataFrame([
        dict(spec_id='internal_primary', spec_label='Nonlinear model, upper contrast',
             axis='primary', point_estimate=1.96, ci_low=1.89, ci_high=2.03,
             contrast_id='x:4.9_vs_2', contrast_label='4.9 vs 2',
             independent_variant=True),
        dict(spec_id='internal_linear', spec_label='Linear sensitivity model',
             axis='functional_form', point_estimate=1.27, ci_low=1.25, ci_high=1.28,
             contrast_id='x:per_1_unit', contrast_label='Per 1 unit increase',
             independent_variant=True),
        dict(spec_id='internal_missing', spec_label='Primary complete-case set',
             axis='missing', point_estimate=1.96, ci_low=1.89, ci_high=2.03,
             contrast_id='x:4.9_vs_2', contrast_label='4.9 vs 2',
             independent_variant=False),
    ]).assign(effect_scale='OR', converged=True, effect_unit='recorded exposure units')
    assert not assess_robustness_effect_comparability(frame).authorized
    rows, scale, _ = _validated_rows(frame)
    fig, ax = plt.subplots()
    try:
        _draw_specification_table(ax, rows, scale, True, 1.96)
        rendered = '\n'.join(t.get_text() for t in ax.texts)
        assert '4.9 vs 2' in rendered
        assert 'Per 1 unit increase' in rendered
        assert 'not an independent variant' in rendered.replace('\n', ' ')
        assert 'Nonlinear model, upper contrast' in rendered.replace('\n', ' ')
        assert 'internal' not in rendered
        assert 'not declared' not in rendered
        assert 'Bound primary estimate' not in rendered
        assert 'Primary estimate:' not in rendered
        assert '1.96 [1.89, 2.03]' in rendered
        assert '1.27 [1.25, 1.28]' in rendered
    finally:
        plt.close(fig)


def test_the_specification_table_states_its_own_reader_legend(tmp_path):
    """A figure a reader cannot explain is not an article figure.

    ``build_manuscript_figures`` deliberately refuses to promote a bare
    ``core_claim`` into a legend, so a contract that states no ``reader_caption``
    is reported as an evidence error rather than papered over. This renderer was
    the last article-facing owner still silent about its own panel, and on
    2026-09-12 that single gap held an otherwise complete 13/13 run at
    ``evidence_complete=false``, which also kept ``manuscript_ready`` false.
    """
    run_dir, manifest = _write_bound_matrix(tmp_path, _REAL_ROWS)
    summary = run_robustness_figure(
        out_dir=tmp_path / "out",
        run_dir=run_dir,
        resolved_inputs=manifest,
        step_id="07_robustness_sensitivity_figure",
        figure_product="robustness_plot",
    )
    contract = json.loads(
        (tmp_path / "out" / "robustness_plot.figure_contract.json").read_text(
            encoding="utf-8"
        )
    )
    caption = contract["reader_caption"]

    assert summary["status"] == "ok"
    assert caption
    # The field is a plain-text legend; a stray newline would fail model
    # validation for every consumer that re-reads the registered contract.
    assert not any(ord(character) < 32 for character in caption)
    # It names the panel the contract declares, so the two cannot drift apart.
    assert contract["panels"][0]["title"] in caption
    # One sentence per element this drawing actually produced: a table rather
    # than an axis, the refused comparability, and the row that did not fit.
    assert "specification table" in caption
    assert "not authorized as directly comparable" in caption
    # These two real rows declare no contrast or effect unit, so the legend may
    # not assert a pair the table cannot show.
    assert "says so on its own line" in caption
    assert "declared contrast and effect unit" not in caption
    assert "Not estimable" in caption
    independent_count = int(independent_sensitivity_rows(pd.DataFrame(_REAL_ROWS)).sum())
    noun = "variant" if independent_count == 1 else "variants"
    assert f"{independent_count} independent sensitivity {noun}" in caption
    assert "locked specifications" not in caption
    # And nothing about furniture a table never drew.
    assert "logarithmic" not in caption
    assert "dashed vertical line" not in caption
    assert "solid vertical line" not in caption


def test_interval_ends_share_one_decimal_precision():
    """``0.7383 [0.702, 0.7765]`` reads as a coarser lower bound than it is."""

    from easyicu.research_agent.execution.runners.robustness_figure_executor import (
        _interval_text,
    )

    assert _interval_text(0.7383, 0.7020, 0.7765) == "0.7383 [0.7020, 0.7765]"
    # Common trailing zeros still go, so short inputs stay short.
    assert _interval_text(1.96, 1.89, 2.03) == "1.96 [1.89, 2.03]"
    assert _interval_text(12.5, 3.0, 51.0) == "12.5 [3.0, 51.0]"
    # A tight interval straddling 1 keeps the digits that separate its ends,
    # at the same decimals on both sides of 1.
    assert _interval_text(
        0.9999975870226232, 0.9999781605874776, 1.0000170
    ) == "0.9999976 [0.9999782, 1.0000170]"


def test_a_primary_estimate_already_in_the_table_is_not_repeated_below_it():
    """Two copies of one statistic need not be rounded the same way.

    A bound ``2.09106`` against a matrix value of ``2.0910632`` used to fail an
    exact comparison, and the table then printed "Primary estimate: 2.09106
    (contrast not declared)" beneath the very row showing ``2.091`` with its
    declared contrast -- a footer that contradicts the table above it.
    """

    import matplotlib.pyplot as plt
    from easyicu.research_agent.execution.runners.robustness_figure_executor import (
        _draw_specification_table, _validated_rows,
    )

    frame = pd.DataFrame([
        dict(spec_id='primary_upper', spec_label='Nonlinear model, upper contrast',
             axis='primary', point_estimate=2.0910632, ci_low=2.0161, ci_high=2.1689,
             contrast_id='x:4.9_vs_2', contrast_label='4.9 vs 2',
             independent_variant=True),
        dict(spec_id='primary_lower', spec_label='Primary exposure curve, lower contrast',
             axis='primary', point_estimate=0.7383, ci_low=0.7020, ci_high=0.7765,
             contrast_id='x:1_vs_2', contrast_label='1 vs 2',
             independent_variant=True),
    ]).assign(effect_scale='OR', converged=True, effect_unit='mmol/L')
    rows, scale, _ = _validated_rows(frame)
    fig, ax = plt.subplots()
    try:
        _draw_specification_table(ax, rows, scale, True, 2.09106)
        rendered = '\n'.join(t.get_text() for t in ax.texts)
        assert '2.091 [2.016, 2.169]' in rendered
        assert 'Primary estimate:' not in rendered
        assert 'not declared' not in rendered
    finally:
        plt.close(fig)


@pytest.mark.parametrize("anchor, repeated", [(1.4, False), (2.0910632, True)])
def test_primary_anchor_is_not_duplicated_when_its_contrast_is_unavailable(anchor, repeated):
    import matplotlib.pyplot as plt
    from easyicu.research_agent.execution.runners.robustness_figure_executor import (
        _draw_specification_table,
        _validated_rows,
    )

    rows, scale, _ = _validated_rows(pd.DataFrame([{
        "spec_id": "primary", "axis": "primary", "effect_scale": "OR",
        "point_estimate": 1.4, "ci_low": 1.1, "ci_high": 1.8, "converged": True,
    }]))
    fig, ax = plt.subplots()
    try:
        _draw_specification_table(ax, rows, scale, True, anchor)
        texts = [text.get_text() for text in ax.texts]
        assert any("Primary estimate:" in text for text in texts) is repeated
        if repeated:
            assert "Primary estimate: 2.091 (contrast not declared)" in texts
        assert "1.4 [1.1, 1.8]" in texts
        assert any("Contrast / unit not declared" in text for text in texts)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("missing", ["estimand_id", "contrast_id", "effect_unit"])
def test_csv_blank_identity_cannot_authorize_a_forest(tmp_path, monkeypatch, missing):
    from easyicu.research_agent.execution.runners import robustness_figure_executor as owner

    monkeypatch.setattr(owner, "save_publication_figure", lambda *a, **k: pytest.fail(
        "An undeclared comparison reached figure export",
    ))
    identity = dict(estimand_id="endpoint_odds", contrast_id="raised_vs_usual",
                    effect_unit="category contrast", independent_variant=True)
    identity[missing] = None
    rows = [dict(_REAL_ROWS[0], **identity),
            dict(_REAL_ROWS[0], spec_id="variant", axis="cohort", **identity)]
    run_dir, manifest = _write_bound_matrix(
        tmp_path, rows, columns=list(dict.fromkeys([*_MATRIX_COLUMNS, *identity])),
    )
    with pytest.raises(ValueError, match="common robustness effect axis is not authorized"):
        run_robustness_figure(
            out_dir=tmp_path / "out", run_dir=run_dir, resolved_inputs=manifest,
            step_id="07_robustness_sensitivity_figure", figure_product="robustness_plot",
            chart_type="sensitivity_forest",
        )


@pytest.mark.parametrize("level", [None, 0.9])
def test_caption_reports_the_supplied_confidence_level_only(level):
    from easyicu.research_agent.execution.runners.robustness_figure_executor import (
        _bound_identity_legend,
        _validated_rows,
    )
    rows, _, _ = _validated_rows(pd.DataFrame([dict(
        _REAL_ROWS[0], contrast_label="Raised vs usual marker", effect_unit="category contrast",
        variance_estimator="cluster_robust", cluster_unit="patient", cluster_count=30,
        confidence_level=level,
    )]))
    caption = " ".join(_bound_identity_legend(rows))
    assert "patient-cluster-robust covariance (30 clusters)" in caption
    if level is None:
        assert "Confidence level not declared" in caption
        assert "%" not in caption
    else:
        assert "90% confidence intervals" in caption
        assert "Confidence level not declared" not in caption


def test_a_specification_reporting_two_contrasts_names_each_row():
    """The same label twice reads as a duplicated line, not as two contrasts."""

    import matplotlib.pyplot as plt
    from easyicu.research_agent.execution.runners.robustness_figure_executor import (
        _draw_specification_table, _validated_rows,
    )

    base = dict(spec_id='age_rcs', spec_label='age: RCS instead of linear adjustment',
                axis='functional_form', independent_variant=True)
    frame = pd.DataFrame([
        dict(base, point_estimate=0.7382, ci_low=0.7018, ci_high=0.7764,
             contrast_id='x:1_vs_2', contrast_label='1 vs 2'),
        dict(base, point_estimate=2.091, ci_low=2.016, ci_high=2.170,
             contrast_id='x:4.9_vs_2', contrast_label='4.9 vs 2'),
    ]).assign(effect_scale='OR', converged=True, effect_unit='mmol/L')
    rows, scale, _ = _validated_rows(frame)
    fig, ax = plt.subplots()
    try:
        _draw_specification_table(ax, rows, scale, False, None)
        rendered = ' '.join(t.get_text().replace('\n', ' ') for t in ax.texts)
        assert 'adjustment, 1 vs 2' in rendered
        assert 'adjustment, 4.9 vs 2' in rendered
    finally:
        plt.close(fig)


def test_a_grid_that_only_restates_the_primary_carries_no_robustness_evidence(tmp_path):
    """A restatement is drawn as fitted and labelled, but it is no evidence."""

    restated = {
        **_REAL_ROWS[0],
        "spec_id": "complete_case_primary_covariates",
        "axis": "missing",
        "independent_variant": "False",
        "estimability_status": "not_independent",
    }
    refit = {
        **_REAL_ROWS[0],
        "spec_id": "first_stay_only",
        "axis": "cohort",
        "point_estimate": "1.4",
        "ci_low": "1.0",
        "ci_high": "2.1",
    }

    def panel_metadata(rows, name):
        run_dir, manifest = _write_bound_matrix(tmp_path / name, rows)
        summary = run_robustness_figure(
            out_dir=tmp_path / name / "out",
            run_dir=run_dir,
            resolved_inputs=manifest,
            step_id="07_robustness_sensitivity_figure",
            figure_product="robustness_plot",
        )
        assert summary["status"] == "ok"
        contract = json.loads(
            (tmp_path / name / "out" / "robustness_plot.figure_contract.json").read_text()
        )
        return contract["panels"][0]["metadata"]

    assert panel_metadata([_REAL_ROWS[0], restated], "restated")["role_evidence_absent"] is True
    assert "role_evidence_absent" not in panel_metadata(
        [_REAL_ROWS[0], restated, refit], "varied"
    )
