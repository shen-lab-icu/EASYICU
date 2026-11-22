"""Failing-first tests for bounded figure layout redraw loop and generic layout_hint hook (U24)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.figures.publication import (
    JOURNAL_MIN_ANNOTATION_FONT_PT,
    LAYOUT_REDRAW_HINTS,
    FigureLayoutHint,
    apply_publication_style,
    audit_publication_exports,
    make_figure_contract,
    run_figure_with_layout_redraw,
    save_publication_figure,
)
from easyicu.research_agent.figures.skill import PublicationFigureSkill
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ResearchContext,
    ValidationFinding,
)


def _svg_with_overlap(*, overlap: bool) -> str:
    second_x = 84 if overlap else 260
    padding = "x" * 1400
    return (
        '<svg width="420pt" height="240pt" viewBox="0 0 420 240" '
        'xmlns="http://www.w3.org/2000/svg">\n'
        '  <rect width="420" height="240" fill="white"/>\n'
        '  <g id="label_alpha"><text x="80" y="60" style="font-size: 16px">Synthetic Marker Alpha</text></g>\n'
        f'  <g id="label_beta"><text x="{second_x}" y="61" style="font-size: 16px">Synthetic Outcome Beta</text></g>\n'
        f"  <!-- {padding} -->\n"
        "</svg>\n"
    )


def _write_fake_bundle(out_dir: Path, stem: str, *, overlap: bool) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    svg = out_dir / f"{stem}.svg"
    png = out_dir / f"{stem}.png"
    svg.write_text(_svg_with_overlap(overlap=overlap), encoding="utf-8")
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 1500)
    return {"svg": svg, "png": png}


def test_layout_hint_ladder_scales_canvas_spacing_and_clamps_annotation_font() -> None:
    assert [hint.layout_scale for hint in LAYOUT_REDRAW_HINTS] == [1.0, 1.2, 1.4]
    assert LAYOUT_REDRAW_HINTS[1].wspace_scale > LAYOUT_REDRAW_HINTS[0].wspace_scale
    assert LAYOUT_REDRAW_HINTS[2].wspace_scale > LAYOUT_REDRAW_HINTS[1].wspace_scale
    assert LAYOUT_REDRAW_HINTS[1].hspace_scale > LAYOUT_REDRAW_HINTS[0].hspace_scale
    assert LAYOUT_REDRAW_HINTS[2].hspace_scale > LAYOUT_REDRAW_HINTS[1].hspace_scale
    assert LAYOUT_REDRAW_HINTS[1].annotation_font_scale < LAYOUT_REDRAW_HINTS[0].annotation_font_scale
    assert LAYOUT_REDRAW_HINTS[2].annotation_font_scale < LAYOUT_REDRAW_HINTS[1].annotation_font_scale
    assert JOURNAL_MIN_ANNOTATION_FONT_PT >= 5.0
    # Even at the strongest redraw step, annotation font never drops below journal minimum.
    assert LAYOUT_REDRAW_HINTS[2].scaled_font(6.0) >= JOURNAL_MIN_ANNOTATION_FONT_PT
    assert LAYOUT_REDRAW_HINTS[2].scaled_font(4.0) == JOURNAL_MIN_ANNOTATION_FONT_PT


def test_redraw_loop_fixes_layout_failure_on_first_redraw_and_records_attempts(tmp_path: Path) -> None:
    seen_hints: list[FigureLayoutHint] = []
    source_csv = tmp_path / "source_data.csv"
    source_csv.write_text("stratum,rate\nlow,0.12\nhigh,0.34\n", encoding="utf-8")
    before_sha = hashlib.sha256(source_csv.read_bytes()).hexdigest()

    def render_fn(*, layout_hint: FigureLayoutHint) -> dict[str, Path]:
        seen_hints.append(layout_hint)
        # Attempt 1 (scale 1.0) overlaps; attempt 2 (scale 1.2) fixes spacing.
        return _write_fake_bundle(
            tmp_path,
            "synth_fig",
            overlap=(layout_hint.layout_scale < 1.15),
        )

    outcome = run_figure_with_layout_redraw(
        render_fn,
        audit_fn=lambda paths: audit_publication_exports(paths),
        figure_id="synth_fig",
        max_redraws=2,
    )

    assert len(seen_hints) == 2
    assert [h.layout_scale for h in seen_hints] == [1.0, 1.2]
    assert outcome.receipt["attempt_count"] == 2
    assert outcome.receipt["redraw_count"] == 1
    assert outcome.receipt["final_outcome"] == "passed"
    assert outcome.receipt["passed"] is True
    assert outcome.receipt["layout_only_failure"] is False
    assert [row["outcome"] for row in outcome.receipt["attempts"]] == [
        "layout_failed",
        "passed",
    ]
    assert [row["hint"]["layout_scale"] for row in outcome.receipt["attempts"]] == [1.0, 1.2]
    # Only the last redraw's findings count (clean pass).
    assert not any(f.severity == "error" for f in outcome.findings)
    # Source data untouched.
    assert hashlib.sha256(source_csv.read_bytes()).hexdigest() == before_sha


def test_redraw_loop_stops_after_two_redraws_on_persistent_layout_failure(tmp_path: Path) -> None:
    scales: list[float] = []

    def render_fn(*, layout_scale: float) -> dict[str, Path]:
        scales.append(layout_scale)
        return _write_fake_bundle(tmp_path, "synth_persistent", overlap=True)

    outcome = run_figure_with_layout_redraw(
        render_fn,
        audit_fn=lambda paths: audit_publication_exports(paths),
        figure_id="synth_persistent",
        max_redraws=2,
    )

    assert scales == [1.0, 1.2, 1.4]
    assert outcome.receipt["attempt_count"] == 3
    assert outcome.receipt["redraw_count"] == 2
    assert outcome.receipt["final_outcome"] == "layout_failed"
    assert outcome.receipt["passed"] is False
    assert outcome.receipt["layout_only_failure"] is True
    assert [row["outcome"] for row in outcome.receipt["attempts"]] == [
        "layout_failed",
        "layout_failed",
        "layout_failed",
    ]
    # Final findings retain the layout failure so QA receipt and researcher-to-complete show it.
    errors = [f for f in outcome.findings if f.severity == "error"]
    assert len(errors) == 1
    assert (errors[0].detail or {}).get("reason") == "svg_text_overlap_spacing"


def test_redraw_loop_never_redraws_on_data_mixed_or_unknown_failure(tmp_path: Path) -> None:
    for expected_outcome, findings in (
        (
            "data_failed",
            [
                ValidationFinding(
                    validator="visual_qa",
                    severity="error",
                    message="Figure has missing data marks.",
                    detail={"reason": "figure_missing_data_marks"},
                )
            ],
        ),
        (
            "mixed_failed",
            [
                ValidationFinding(
                    validator="publication_figure_export",
                    severity="error",
                    message="Overlap spacing.",
                    detail={"reason": "svg_text_overlap_spacing"},
                ),
                ValidationFinding(
                    validator="visual_qa",
                    severity="error",
                    message="Numeric mismatch.",
                    detail={"reason": "figure_value_source_mismatch"},
                ),
            ],
        ),
        (
            "data_failed",
            [
                ValidationFinding(
                    validator="publication_figure_export",
                    severity="error",
                    message="Unclassified failure.",
                    detail={"reason": "unknown_future_code"},
                )
            ],
        ),
    ):
        calls = 0

        def render_fn(*, layout_hint: FigureLayoutHint) -> dict[str, Path]:
            nonlocal calls
            calls += 1
            return _write_fake_bundle(tmp_path, "synth_data", overlap=False)

        outcome = run_figure_with_layout_redraw(
            render_fn,
            audit_fn=lambda _paths, _f=findings: list(_f),
            figure_id="synth_data",
            max_redraws=2,
        )
        assert calls == 1
        assert outcome.receipt["attempt_count"] == 1
        assert outcome.receipt["redraw_count"] == 0
        assert outcome.receipt["final_outcome"] == expected_outcome
        assert outcome.receipt["layout_only_failure"] is False


def test_executor_without_layout_hint_skips_when_deterministic_and_retries_once_when_nondeterministic(
    tmp_path: Path,
) -> None:
    det_calls = 0

    def det_renderer() -> dict[str, Path]:
        nonlocal det_calls
        det_calls += 1
        return _write_fake_bundle(tmp_path, "synth_det", overlap=True)

    det_outcome = run_figure_with_layout_redraw(
        det_renderer,
        audit_fn=lambda paths: audit_publication_exports(paths),
        figure_id="synth_det",
        deterministic=True,
        max_redraws=2,
    )
    assert det_calls == 1
    assert det_outcome.receipt["attempt_count"] == 1
    assert det_outcome.receipt["hint_supported"] is False
    assert det_outcome.receipt["redraw_skipped_reason"] == "deterministic_renderer_no_layout_hint"

    nondet_calls = 0

    def nondet_renderer() -> dict[str, Path]:
        nonlocal nondet_calls
        nondet_calls += 1
        return _write_fake_bundle(tmp_path, "synth_nondet", overlap=(nondet_calls == 1))

    nondet_outcome = run_figure_with_layout_redraw(
        nondet_renderer,
        audit_fn=lambda paths: audit_publication_exports(paths),
        figure_id="synth_nondet",
        deterministic=False,
        max_redraws=2,
    )
    assert nondet_calls == 2
    assert nondet_outcome.receipt["attempt_count"] == 2
    assert nondet_outcome.receipt["redraw_count"] == 1
    assert nondet_outcome.receipt["final_outcome"] == "passed"
    assert not any(f.severity == "error" for f in nondet_outcome.findings)


def test_save_publication_figure_accepts_layout_hint_and_scales_canvas_without_altering_data(
    tmp_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    expected_x = [1.0, 2.0, 3.0]
    expected_y = [0.15, 0.28, 0.41]

    def _draw_and_save(stem: str, hint: FigureLayoutHint | None) -> tuple[tuple[float, float], list[float]]:
        apply_publication_style(layout_hint=hint)
        fig, ax = plt.subplots(figsize=(5.0, 3.0))
        (line,) = ax.plot(expected_x, expected_y)
        ax.set_xlabel("Synthetic level")
        ax.set_ylabel("Synthetic rate")
        contract = make_figure_contract(
            figure_id=stem,
            core_claim="Synthetic plotted values remain identical across layout hints.",
            panels=[
                {
                    "panel_id": "A",
                    "title": "Synthetic panel",
                    "role": "descriptive_result",
                    "claim": "Synthetic rate across three levels.",
                    "evidence_ids": ["synth_tbl"],
                }
            ],
            export_formats=["svg", "png"],
        )
        save_publication_figure(fig, tmp_path / stem, contract=contract, layout_hint=hint)
        size = tuple(float(v) for v in fig.get_size_inches())
        y_vals = [float(v) for v in line.get_ydata()]
        plt.close(fig)
        return size, y_vals

    size_base, y_base = _draw_and_save("fig_base", LAYOUT_REDRAW_HINTS[0])
    size_scaled, y_scaled = _draw_and_save("fig_scaled", LAYOUT_REDRAW_HINTS[1])

    assert size_scaled[0] > size_base[0] * 1.15
    assert size_scaled[1] > size_base[1] * 1.15
    assert y_scaled == y_base == expected_y


def test_publication_figure_skill_records_redraw_attempts_in_qa_receipt(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from easyicu.research_agent.figures import skill as skill_mod

    evidence = EvidenceStore(tmp_path)
    assoc_path = tmp_path / "primary_association.csv"
    pd.DataFrame(
        [
            {
                "model": "Unadjusted",
                "exposure": "synth_alpha",
                "outcome": "synth_beta",
                "or": 1.45,
                "ci_low": 1.12,
                "ci_high": 1.88,
                "n": 250,
            },
            {
                "model": "Adjusted",
                "exposure": "synth_alpha",
                "outcome": "synth_beta",
                "or": 1.32,
                "ci_low": 1.04,
                "ci_high": 1.68,
                "n": 250,
            },
        ]
    ).to_csv(assoc_path, index=False)
    evidence.register_file(
        kind="table",
        description="Synthetic primary association table.",
        source_path=assoc_path,
        evidence_id="primary_association",
        produced_by_step="01_synth_model",
    )
    miss_path = tmp_path / "missingness_summary.csv"
    pd.DataFrame(
        [
            {"variable": "synth_alpha", "missing_fraction": 0.04},
            {"variable": "synth_covar", "missing_fraction": 0.11},
        ]
    ).to_csv(miss_path, index=False)
    evidence.register_file(
        kind="table",
        description="Synthetic missingness summary.",
        source_path=miss_path,
        evidence_id="missingness_summary",
        produced_by_step="01_synth_model",
    )

    context = ResearchContext(
        research_question="Assess synthetic alpha and synthetic beta.",
        cohort=CohortDescriptor(cohort_name="synth", database="synthetic", n_stays=250, n_patients=250),
        variables=[],
        primary_exposure="synth_alpha",
        target_outcome="synth_beta",
    )
    plan = AnalysisPlan(
        research_question=context.research_question,
        steps=[
            AnalysisStep(
                step_id="01_synth_model",
                planned_analysis_role="primary",
                intent="Estimate synthetic association and emit figure.",
                expected_outputs=["table:primary_association", "figure:synth_main"],
                method="adjusted_association",
            )
        ],
    )

    real_audit = skill_mod.audit_publication_exports
    audit_calls = 0

    def first_attempt_overlaps(paths, **kwargs):
        nonlocal audit_calls
        audit_calls += 1
        if audit_calls == 1:
            return [
                ValidationFinding(
                    validator="publication_figure_export",
                    severity="error",
                    message=(
                        "SVG figure 'easyicu_publication_figure.svg' has overlapping text "
                        "elements; multi-panel labels, annotations or axis text need more spacing."
                    ),
                    detail={"reason": "svg_text_overlap_spacing"},
                )
            ]
        return real_audit(paths, **kwargs)

    monkeypatch.setattr(skill_mod, "audit_publication_exports", first_attempt_overlaps)

    result = PublicationFigureSkill().run(
        context=context,
        plan=plan,
        evidence=evidence,
        run_dir=tmp_path,
    )

    assert result.generated is True
    assert audit_calls == 2
    assert not any(f.severity == "error" for f in result.findings)
    assert result.visual_qa_receipt is not None
    assert result.visual_qa_receipt["attempt_count"] == 2
    assert result.visual_qa_receipt["redraw_count"] == 1
    assert result.visual_qa_receipt["final_outcome"] == "passed"
    assert [row["hint"]["layout_scale"] for row in result.visual_qa_receipt["attempts"]] == [1.0, 1.2]

    summary_rec = evidence.get("publication_figure_skill_summary")
    assert summary_rec is not None
    summary_payload = json.loads((tmp_path / summary_rec.relative_path).read_text(encoding="utf-8"))
    assert summary_payload["visual_qa_receipt"]["attempt_count"] == 2
    assert summary_payload["visual_qa_receipt"]["final_outcome"] == "passed"


def test_publication_figure_skill_exhausts_two_redraws_on_persistent_layout_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from easyicu.research_agent.figures import skill as skill_mod

    evidence = EvidenceStore(tmp_path)
    assoc_path = tmp_path / "primary_association.csv"
    pd.DataFrame(
        [
            {
                "model": "Primary",
                "exposure": "synth_alpha",
                "outcome": "synth_beta",
                "or": 1.45,
                "ci_low": 1.12,
                "ci_high": 1.88,
                "n": 250,
            },
            {
                "model": "Adjusted",
                "exposure": "synth_alpha",
                "outcome": "synth_beta",
                "or": 1.32,
                "ci_low": 1.04,
                "ci_high": 1.68,
                "n": 250,
            },
        ]
    ).to_csv(assoc_path, index=False)
    evidence.register_file(
        kind="table",
        description="Synthetic primary association table.",
        source_path=assoc_path,
        evidence_id="primary_association",
        produced_by_step="01_synth_model",
    )
    miss_path = tmp_path / "missingness_summary.csv"
    pd.DataFrame(
        [
            {"variable": "synth_alpha", "missing_fraction": 0.04},
            {"variable": "synth_covar", "missing_fraction": 0.11},
        ]
    ).to_csv(miss_path, index=False)
    evidence.register_file(
        kind="table",
        description="Synthetic missingness summary.",
        source_path=miss_path,
        evidence_id="missingness_summary",
        produced_by_step="01_synth_model",
    )

    context = ResearchContext(
        research_question="Assess synthetic alpha and synthetic beta.",
        cohort=CohortDescriptor(cohort_name="synth", database="synthetic", n_stays=250, n_patients=250),
        variables=[],
        primary_exposure="synth_alpha",
        target_outcome="synth_beta",
    )
    plan = AnalysisPlan(
        research_question=context.research_question,
        steps=[
            AnalysisStep(
                step_id="01_synth_model",
                planned_analysis_role="primary",
                intent="Estimate synthetic association and emit figure.",
                expected_outputs=["table:primary_association", "figure:synth_main"],
                method="adjusted_association",
            )
        ],
    )

    audit_calls = 0

    def always_overlap(paths, **kwargs):
        nonlocal audit_calls
        audit_calls += 1
        return [
            ValidationFinding(
                validator="publication_figure_export",
                severity="error",
                message=(
                    "SVG figure 'easyicu_publication_figure.svg' has overlapping text "
                    "elements; multi-panel labels, annotations or axis text need more spacing."
                ),
                detail={"reason": "svg_text_overlap_spacing"},
            )
        ]

    monkeypatch.setattr(skill_mod, "audit_publication_exports", always_overlap)

    result = PublicationFigureSkill().run(
        context=context,
        plan=plan,
        evidence=evidence,
        run_dir=tmp_path,
    )

    assert result.generated is True
    assert audit_calls == 3
    assert result.visual_qa_receipt is not None
    assert result.visual_qa_receipt["attempt_count"] == 3
    assert result.visual_qa_receipt["redraw_count"] == 2
    assert result.visual_qa_receipt["final_outcome"] == "layout_failed"
    assert result.visual_qa_receipt["layout_only_failure"] is True
    assert [row["hint"]["layout_scale"] for row in result.visual_qa_receipt["attempts"]] == [1.0, 1.2, 1.4]
    errors = [f for f in result.findings if f.severity == "error"]
    assert len(errors) == 1
    assert (errors[0].detail or {}).get("reason") == "svg_text_overlap_spacing"
