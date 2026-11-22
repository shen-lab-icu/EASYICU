"""Failing-first visual QA estimator tests for SVG translate transforms and rotated OBBs."""

from __future__ import annotations

from pathlib import Path

from easyicu.research_agent.figures.publication import apply_publication_style
from easyicu.research_agent.gates.visual_qa import audit_svg_text_layout


def test_visual_qa_parses_matplotlib_translate_multiline_text_and_flags_real_overlap(
    tmp_path: Path,
) -> None:
    """Matplotlib exports multi-line text with transform='translate(x y)' and no x/y."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_publication_style(font_size=7.0)

    # Deliberately overlapping multi-line labels (same y, 2pt apart horizontally).
    fig, ax = plt.subplots(figsize=(4.0, 2.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.50, 0.5, "Stratum 1: baseline age <50 years\n(434/6,200)", ha="center", va="center", fontsize=7.0)
    ax.text(0.51, 0.5, "Stratum 2: adult age 50-64 years\n(1,391/9,010)", ha="center", va="center", fontsize=7.0)
    bad_svg = tmp_path / "multiline_overlap.svg"
    fig.savefig(bad_svg, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    bad_findings = audit_svg_text_layout(bad_svg)
    assert any(
        f.severity == "error" and f.detail.get("reason") == "svg_text_overlap_spacing"
        for f in bad_findings
    ), f"Expected blocking overlap on colliding multi-line SVG texts, got: {bad_findings}"

    # Provably well-separated multi-line labels must produce no blocking overlap.
    fig, ax = plt.subplots(figsize=(5.5, 2.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.22, 0.5, "Stratum 1: baseline age <50 years\n(434/6,200)", ha="center", va="center", fontsize=7.0)
    ax.text(0.78, 0.5, "Stratum 2: adult age 50-64 years\n(1,391/9,010)", ha="center", va="center", fontsize=7.0)
    good_svg = tmp_path / "multiline_clean.svg"
    fig.savefig(good_svg, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    good_findings = audit_svg_text_layout(good_svg)
    assert not [f for f in good_findings if f.severity == "error"], good_findings


def test_visual_qa_rotated_ticks_no_false_positive_but_flags_genuine_overlap(
    tmp_path: Path,
) -> None:
    """Parallel rotated labels separated in perpendicular space must not trigger AABB false positives,
    while genuinely intersecting rotated labels must still be flagged as blocking errors."""
    # Provably non-overlapping parallel 35-deg labels (52pt horizontal step -> ~29.8pt perpendicular
    # gap between 7.5pt-tall labels; AABB inflates height to ~45pt and falsely overlaps ~22%).
    clean_svg = tmp_path / "rotated_parallel_clean.svg"
    clean_svg.write_text(
        """
        <svg width="360pt" height="160pt" viewBox="0 0 360 160" xmlns="http://www.w3.org/2000/svg">
          <rect width="360" height="160" fill="white"/>
          <g id="tick_1">
            <text x="80" y="90" transform="rotate(-35 80 90)" style="font-size: 6.5px; text-anchor: end">Baseline stratum &lt;50 yr</text>
          </g>
          <g id="tick_2">
            <text x="132" y="90" transform="rotate(-35 132 90)" style="font-size: 6.5px; text-anchor: end">Adult stratum 50-64 yr</text>
          </g>
          <g id="tick_3">
            <text x="184" y="90" transform="rotate(-35 184 90)" style="font-size: 6.5px; text-anchor: end">Older stratum 65-79 yr</text>
          </g>
        </svg>
        """.strip(),
        encoding="utf-8",
    )
    clean_findings = audit_svg_text_layout(clean_svg)
    assert not [f for f in clean_findings if f.severity == "error"], (
        f"Provably disjoint parallel rotated labels falsely flagged: {clean_findings}"
    )

    # Genuinely overlapping rotated labels (matplotlib translate+rotate form, only 4pt apart).
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_publication_style(font_size=7.0)
    fig, ax = plt.subplots(figsize=(2.2, 2.2))
    ax.bar([0, 1, 2, 3], [20, 30, 25, 25], width=0.5)
    ax.set_xticks(
        [0, 1, 2, 3],
        [
            "Long clinical stratum A (<50 years)",
            "Long clinical stratum B (50-64 years)",
            "Long clinical stratum C (65-79 years)",
            "Long clinical stratum D (>=80 years)",
        ],
        rotation=10,
        ha="right",
    )
    bad_rot_svg = tmp_path / "rotated_genuine_overlap.svg"
    fig.savefig(bad_rot_svg, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    bad_rot_findings = audit_svg_text_layout(bad_rot_svg)
    assert any(
        f.severity == "error" and f.detail.get("reason") == "svg_text_overlap_spacing"
        for f in bad_rot_findings
    ), f"Expected genuine rotated overlap to be flagged, got: {bad_rot_findings}"
