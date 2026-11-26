from __future__ import annotations

from pathlib import Path

import pytest

from easyicu.pi_engine.contracts import (
    EngineConfig,
    FlowStep,
    ResultsDocument,
    ResultTable,
    ToolContext,
)
from easyicu.pi_engine.validators import TOOLS


def _audit(tmp_path: Path, tables: list[ResultTable], text: str) -> list[str]:
    (tmp_path / "results").mkdir(exist_ok=True)
    (tmp_path / "manuscript").mkdir(exist_ok=True)
    doc = ResultsDocument(
        question="Synthetic validation check",
        database="synthetic_db",
        cohort_flow=[FlowStep(step="included", n=100)],
        definitions=[],
        estimates=[],
        tables=tables,
    )
    (tmp_path / "results/result_tables.json").write_text(
        doc.model_dump_json(), encoding="utf-8"
    )
    (tmp_path / "manuscript/manuscript.md").write_text(text, encoding="utf-8")
    ctx = ToolContext(
        session_id="s1",
        run_id="r1",
        workspace=tmp_path,
        source={},
        config=EngineConfig(),
        guard_log=tmp_path / "guard.log",
        literature_packet=None,
        skills_dir=None,
        private_dir=None,
    )
    spec = next(t for t in TOOLS if t.name == "pe_numeric_audit_manuscript")
    res = spec.run(spec.params.model_validate({}), ctx)
    assert res.status == "ok"
    return [f["code"] for f in res.data["findings"]]


def _bound_table(lo_col: str, hi_col: str) -> list[ResultTable]:
    return [
        ResultTable(
            id="t2",
            title="Table 2. Synthetic interval performance",
            columns=["Metric", "Estimate", lo_col, hi_col],
            rows=[["AUROC", 0.84, 0.79, 0.89], ["Hazard ratio", 1.44, 1.12, 1.85]],
        )
    ]


@pytest.mark.parametrize(
    ("lo_col", "hi_col"),
    [
        ("97.5% low", "97.5% high"),
        ("2.5% low", "97.5% hi"),
        ("95.0 % low", "95.0 % high"),
    ],
)
def test_aux_col_non_integer_percent_prefix(
    tmp_path: Path, lo_col: str, hi_col: str
) -> None:
    tables = [
        ResultTable(
            id="t2",
            title="Table 2. Synthetic interval performance",
            columns=["Metric", "Estimate", lo_col, hi_col],
            rows=[
                ["AUROC", 0.84, 0.79, 0.89],
                ["Other score A", 0.79, 0.71, 0.86],
                ["Other score B", 0.89, 0.81, 0.96],
            ],
        )
    ]
    assert _audit(tmp_path, tables, "AUROC was 0.84.") == []
    assert _audit(tmp_path, tables, "AUROC was 0.79.\nAUROC was 0.89.") == [
        "metric_claim_mismatch",
        "metric_claim_mismatch",
    ]


@pytest.mark.parametrize(
    ("lo_col", "hi_col"), [("est_low", "est_high"), ("val_low", "val_hi")]
)
def test_aux_col_underscore_suffix_unique(
    tmp_path: Path, lo_col: str, hi_col: str
) -> None:
    tables = _bound_table(lo_col, hi_col)
    assert _audit(tmp_path, tables, "AUROC was 0.84 and HR was 1.44.") == []
    assert _audit(tmp_path, tables, "Model achieved AUROC 0.79.") == [
        "metric_claim_mismatch"
    ]
    assert _audit(tmp_path, tables, "Adjusted HR was 1.85.") == ["number_role_mismatch"]


@pytest.mark.parametrize(
    ("lo_col", "hi_col"),
    [
        ("Low bound", "High bound"),
        ("low-bound", "high-bound"),
        ("low limit", "high limit"),
        ("bound low", "bound high"),
        ("est-low", "est-high"),
        ("val-low", "val-hi"),
    ],
)
def test_aux_col_non_ci_bound_phrases(tmp_path: Path, lo_col: str, hi_col: str) -> None:
    tables = _bound_table(lo_col, hi_col)
    assert _audit(tmp_path, tables, "AUROC was 0.84 and HR was 1.44.") == []
    assert _audit(tmp_path, tables, "Model achieved AUROC 0.79.") == [
        "metric_claim_mismatch"
    ]
    assert _audit(tmp_path, tables, "Adjusted HR was 1.85.") == ["number_role_mismatch"]


def test_aux_col_preserves_clinical_arm_headers(tmp_path: Path) -> None:
    tables = [
        ResultTable(
            id="t2",
            title="Table 2. Synthetic arm performance",
            columns=[
                "Metric",
                "Low-dose",
                "High-dose",
                "High-risk",
                "Low-flow",
                "Highest marker",
            ],
            rows=[["AUROC", 0.84, 0.83, 0.82, 0.81, 0.80]],
        )
    ]
    prose = (
        "Low-dose AUROC 0.84, High-dose AUROC 0.83, High-risk AUROC 0.82, "
        "Low-flow AUROC 0.81, and Highest marker AUROC 0.80."
    )
    assert _audit(tmp_path, tables, prose) == []


def test_vital_exemption_stat_a_guard_with_table_value(tmp_path: Path) -> None:
    tables = [
        ResultTable(
            id="t1",
            title="Table 1. Synthetic baseline vitals",
            columns=["Variable", "Overall", "p-value"],
            rows=[
                ["Heart rate (bpm)", 92, 0.04],
                ["Respiratory rate (/min)", 18, 0.04],
                ["Synthetic low ref", 80, 0.04],
                ["Synthetic high ref", 104, 0.04],
            ],
        )
    ]
    assert (
        _audit(tmp_path, tables, "Baseline vitals showed mean HR 92 and RR 18.") == []
    )
    assert _audit(tmp_path, tables, "Model showed HR 92 (95% CI, 80-104).") == [
        "number_role_mismatch"
    ]
    assert _audit(tmp_path, tables, "Model showed RR 18 (p = 0.04).") == [
        "number_role_mismatch"
    ]
