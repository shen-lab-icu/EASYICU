"""Visual QA layout tests for the composite descriptive figure executor (U21)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from easyicu.research_agent.contracts.figure_plan import (
    DESCRIPTIVE_COHORT_DISTRIBUTION_COMPOSITE_INPUTS,
)
from easyicu.research_agent.execution.runners.composite_descriptive_figure_executor import (
    COMPOSITE_DESCRIPTIVE_FIGURE_INPUTS,
    run_composite_descriptive_figure,
)
from easyicu.research_agent.figures.publication import audit_publication_exports
from easyicu.research_agent.gates.visual_qa import VisualQAAuditor


def _binding(key: str, frame: pd.DataFrame, path: Path) -> dict[str, object]:
    frame.to_csv(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    product = key.partition(":")[2]
    return {
        "declared_kind": "table",
        "evidence_kind": "table",
        "product": product,
        "relative_path": path.name,
        "sha256": digest,
        "evidence_id": f"evidence_{product}",
        "produced_by_step": "01_upstream",
        "product_contract": {"columns": list(frame.columns), "row_count": len(frame)},
        "consumption_contract": {
            "input_key": key,
            "mode": "all_rows",
            "artifact_sha256": digest,
            "verified_row_count": len(frame),
        },
        "identity_row": {
            "input_key": key,
            "declared_kind": "table",
            "product": product,
            "evidence_id": f"evidence_{product}",
            "sha256": digest,
        },
    }


def _long_cohort_flow() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "step_order": [0, 1, 2, 3, 4],
            "predicate_kind": ["universe", "inclusion", "inclusion", "exclusion", "exclusion"],
            "concept_id": [
                "All recorded adult intensive care admissions in study window",
                "First qualifying ICU stay per unique hospitalized individual",
                "Adult admission age >= 18 years with verified admission time",
                "Exclude stays shorter than 24 hours without baseline labs",
                "Exclude missing primary exposure classification or vital status",
            ],
            "n_before": [48971, 48971, 36214, 34890, 29412],
            "n_excluded": [0, 12757, 1324, 5478, 1984],
            "n_remaining": [48971, 36214, 34890, 29412, 27428],
        }
    )


def _distribution_for_levels(
    specs: list[tuple[str, str, int, int]],
) -> tuple[pd.DataFrame, dict[str, str]]:
    total_n = sum(item[2] for item in specs)
    total_events = sum(item[3] for item in specs)
    rows = []
    display_labels: dict[str, str] = {}
    for code, label, count, events in specs:
        display_labels[f"age_stratum={code}"] = label
        rows.append(
            {
                "row_role": "exposure_level",
                "exposure_column": "age_stratum",
                "exposure_level": code,
                "n_rows": count,
                "exposure_denominator": total_n,
                "exposure_pct": 100.0 * count / total_n,
                "outcome_events": events,
                "outcome_denominator": count,
                "outcome_rate_pct": 100.0 * events / count,
            }
        )
    rows.append(
        {
            "row_role": "overall",
            "exposure_column": "age_stratum",
            "exposure_level": "overall",
            "n_rows": total_n,
            "exposure_denominator": total_n,
            "exposure_pct": 100.0,
            "outcome_events": total_events,
            "outcome_denominator": total_n,
            "outcome_rate_pct": 100.0 * total_events / total_n,
        }
    )
    return pd.DataFrame(rows), display_labels


def _inject_deliberate_overlap(svg_path: Path, out_path: Path) -> Path:
    text = svg_path.read_text(encoding="utf-8")
    snippet = (
        '<g id="injected_overlap_a">'
        '<text x="160" y="90" style="font-size: 12px; text-anchor: middle">Injected overlap alpha</text>'
        '</g>'
        '<g id="injected_overlap_b">'
        '<text x="162" y="91" style="font-size: 12px; text-anchor: middle">Injected overlap beta</text>'
        '</g>'
        "</svg>"
    )
    assert "</svg>" in text
    out_path.write_text(text.replace("</svg>", snippet, 1), encoding="utf-8")
    return out_path


@pytest.mark.parametrize(
    "level_specs",
    [
        [
            ("0", "Younger adult clinical stratum (age <65 years)", 15210, 1825),
            ("1", "Older adult clinical stratum (age >=65 years)", 12218, 2566),
        ],
        [
            ("0", "Low risk clinical stratum (age <65 years)", 10120, 910),
            ("1", "Intermediate clinical stratum (65-79 years)", 11408, 1940),
            ("2", "High risk elderly stratum (age >=80 years)", 5900, 1541),
        ],
        [
            ("0", "Stratum 1: baseline age <50 years", 6200, 434),
            ("1", "Stratum 2: adult age 50-64 years", 9010, 1391),
            ("2", "Stratum 3: older adult 65-79 years", 7318, 1464),
            ("3", "Stratum 4: advanced age >=80 years", 4900, 1102),
        ],
    ],
    ids=["2_levels", "3_levels", "4_levels"],
)
def test_cohort_distribution_composite_passes_visual_qa_for_realistic_long_labels(
    tmp_path: Path,
    level_specs: list[tuple[str, str, int, int]],
) -> None:
    flow = _long_cohort_flow()
    distribution, display_labels = _distribution_for_levels(level_specs)
    bindings = {
        "table:cohort_flow": _binding("table:cohort_flow", flow, tmp_path / "cohort_flow.csv"),
        "table:exposure_outcome_distribution": _binding(
            "table:exposure_outcome_distribution",
            distribution,
            tmp_path / "exposure_outcome_distribution.csv",
        ),
    }
    out_dir = tmp_path / "out"
    summary = run_composite_descriptive_figure(
        out_dir=out_dir,
        run_dir=tmp_path,
        resolved_inputs={"step_id": "06_descriptive_main", "inputs": bindings},
        step_id="06_descriptive_main",
        figure_product="easyicu_publication_figure",
        input_keys=DESCRIPTIVE_COHORT_DISTRIBUTION_COMPOSITE_INPUTS,
        display_labels=display_labels,
    )
    assert summary["status"] == "ok"
    svg_path = out_dir / "easyicu_publication_figure.svg"
    assert svg_path.is_file()

    # Exact figure-skill export QA and VisualQAAuditor must both report zero errors and zero crop warnings.
    export_findings = audit_publication_exports([svg_path])
    qa_findings = VisualQAAuditor().audit(figure_paths=[svg_path])
    assert [f for f in export_findings if f.severity in {"error", "warning"}] == [], export_findings
    assert [f for f in qa_findings if f.severity in {"error", "warning"}] == [], qa_findings

    # Source-data provenance and exact values must remain unchanged.
    source_dist = pd.read_csv(out_dir / "exposure_outcome_distribution_source_data.csv")
    assert source_dist.loc[source_dist["row_role"] == "exposure_level", "n_rows"].tolist() == [
        item[2] for item in level_specs
    ]
    assert source_dist.loc[source_dist["row_role"] == "exposure_level", "outcome_events"].tolist() == [
        item[3] for item in level_specs
    ]

    # Deliberately overlapping SVG variant must still be caught as a blocking error.
    bad_svg = _inject_deliberate_overlap(svg_path, tmp_path / "deliberate_overlap.svg")
    bad_findings = audit_publication_exports([bad_svg])
    assert any(
        f.severity == "error" and f.detail.get("reason") == "svg_text_overlap_spacing"
        for f in bad_findings
    )


def test_cohort_distribution_composite_handles_many_levels_worst_case(
    tmp_path: Path,
) -> None:
    """Six long-label levels with large counts must shrink within journal floor then widen."""
    specs = [
        ("0", "Stratum 1: baseline age <40 years", 3200, 128),
        ("1", "Stratum 2: adult age 40-54 years", 5410, 379),
        ("2", "Stratum 3: middle age 55-64 years", 6600, 792),
        ("3", "Stratum 4: older adult 65-74 years", 6120, 1102),
        ("4", "Stratum 5: elderly age 75-84 years", 4198, 966),
        ("5", "Stratum 6: advanced age >=85 years", 1900, 532),
    ]
    flow = _long_cohort_flow()
    distribution, display_labels = _distribution_for_levels(specs)
    bindings = {
        "table:cohort_flow": _binding("table:cohort_flow", flow, tmp_path / "cohort_flow.csv"),
        "table:exposure_outcome_distribution": _binding(
            "table:exposure_outcome_distribution",
            distribution,
            tmp_path / "exposure_outcome_distribution.csv",
        ),
    }
    out_dir = tmp_path / "out_many"
    summary = run_composite_descriptive_figure(
        out_dir=out_dir,
        run_dir=tmp_path,
        resolved_inputs={"step_id": "06_many_levels", "inputs": bindings},
        step_id="06_many_levels",
        figure_product="easyicu_publication_figure",
        input_keys=DESCRIPTIVE_COHORT_DISTRIBUTION_COMPOSITE_INPUTS,
        display_labels=display_labels,
    )
    assert summary["status"] == "ok"
    svg_path = out_dir / "easyicu_publication_figure.svg"
    export_findings = audit_publication_exports([svg_path])
    assert [f for f in export_findings if f.severity in {"error", "warning"}] == [], export_findings

    contract = json.loads((out_dir / "easyicu_publication_figure.figure_contract.json").read_text())
    assert contract["width_mm"] >= 183.0


def test_four_table_descriptive_composite_passes_visual_qa_with_long_labels(
    tmp_path: Path,
) -> None:
    specs = [
        ("0", "Stratum 1: baseline age <50 years", 6200, 434),
        ("1", "Stratum 2: adult age 50-64 years", 9010, 1391),
        ("2", "Stratum 3: older adult 65-79 years", 7318, 1464),
        ("3", "Stratum 4: advanced age >=80 years", 4900, 1102),
    ]
    flow = _long_cohort_flow()
    distribution, display_labels = _distribution_for_levels(specs)
    missingness = pd.DataFrame(
        {
            "variable": [
                "baseline_lactate_peak_24h",
                "baseline_creatinine_peak_24h",
                "mean_arterial_pressure_min_24h",
                "respiratory_oxygenation_ratio_24h",
                "bilirubin_peak_first_day_icu",
            ],
            "label": [
                "Peak arterial lactate in first 24h (mmol/L)",
                "Peak serum creatinine in first 24h (mg/dL)",
                "Minimum mean arterial pressure 24h (mmHg)",
                "Lowest oxygenation ratio in first 24h",
                "Peak total bilirubin in first 24h (mg/dL)",
            ],
            "n_total": [27428] * 5,
            "missing_n": [4100, 1200, 210, 6800, 9120],
            "missing_pct": [100.0 * n / 27428 for n in [4100, 1200, 210, 6800, 9120]],
        }
    )
    process = pd.DataFrame(
        {
            "concept": [
                "Peak arterial lactate in first 24h",
                "Peak serum creatinine in first 24h",
                "Minimum mean arterial pressure 24h",
                "Lowest oxygenation ratio first 24h",
                "Peak total bilirubin first 24h",
            ],
            "n_total": [27428] * 5,
            "measured_one_n": [23328, 26228, 27218, 20628, 18308],
            "eligible_n": [27428] * 5,
        }
    )
    frames = {
        "table:cohort_flow": flow,
        "table:exposure_outcome_distribution": distribution,
        "table:missingness_measurement_audit": missingness,
        "table:measurement_process_audit": process,
    }
    bindings = {
        key: _binding(key, frame, tmp_path / f"{key.partition(':')[2]}.csv")
        for key, frame in frames.items()
    }
    out_dir = tmp_path / "out_four"
    summary = run_composite_descriptive_figure(
        out_dir=out_dir,
        run_dir=tmp_path,
        resolved_inputs={"step_id": "07_four_table", "inputs": bindings},
        step_id="07_four_table",
        figure_product="descriptive_four_table",
        input_keys=COMPOSITE_DESCRIPTIVE_FIGURE_INPUTS,
        display_labels=display_labels,
    )
    assert summary["status"] == "ok"
    svg_path = out_dir / "descriptive_four_table.svg"
    export_findings = audit_publication_exports([svg_path])
    assert [f for f in export_findings if f.severity in {"error", "warning"}] == [], export_findings

    bad_svg = _inject_deliberate_overlap(svg_path, tmp_path / "four_overlap.svg")
    assert any(
        f.severity == "error" and f.detail.get("reason") == "svg_text_overlap_spacing"
        for f in audit_publication_exports([bad_svg])
    )
