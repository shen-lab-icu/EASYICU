from __future__ import annotations

from pathlib import Path
import re

import pytest

from easyicu.pi_engine.contracts import (
    EngineConfig,
    FlowStep,
    ResultsDocument,
    ResultTable,
    ToolContext,
)
from easyicu.pi_engine.validators import _AUX_COL, TOOLS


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
        ("0.5%low", "99.5%high"),
        ("95% low bound", "97.5% high limit"),
        ("95% bound low", "97.5% limit high"),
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
    assert _audit(tmp_path, tables, "AUROC was 0.79%.\nAUROC was 0.89%.") == [
        "metric_claim_mismatch",
        "metric_claim_mismatch",
    ]


@pytest.mark.parametrize(
    ("lo_col", "hi_col"),
    [
        ("est_low", "est_high"),
        ("val_low", "val_hi"),
        ("Low bound", "High bound"),
        ("low-bound", "high-bound"),
        ("low limit", "high limit"),
        ("bound low", "bound high"),
        ("limit-low", "limit-high"),
        ("est low bound", "conf high limit"),
        ("est-low", "est-high"),
        ("val-low", "val-hi"),
        ("cri-low", "conf-high"),
        ("pred-low", "boot-high"),
        ("q2.5-low", "quant-high"),
    ],
)
def test_aux_col_unambiguous_bound_and_suffix_headers(
    tmp_path: Path, lo_col: str, hi_col: str
) -> None:
    tables = _bound_table(lo_col, hi_col)
    assert _audit(tmp_path, tables, "AUROC was 0.84 and HR was 1.44.") == []
    assert _audit(tmp_path, tables, "Model achieved AUROC 0.79.") == [
        "metric_claim_mismatch"
    ]
    assert _audit(tmp_path, tables, "Adjusted HR was 1.85.") == ["number_role_mismatch"]


_NON_AUX_RESULT_COLS = [
    "low limit of detection",
    "High limit of quantification",
    "low-limit assay",
    "below low limit",
    "high bound cohort",
    "low bound lactate",
    "dose-low",
    "dose-high",
    "Dose-high",
    "risk-low",
    "Risk-low",
    "risk-high",
    "group-low",
    "group-high",
    "arm-low",
    "arm-high",
    "flow-low",
    "flow-high",
    "peep-low",
    "PEEP-low",
    "peep-high",
    "sofa-high",
    "lactate-high",
    "stratum-low",
    "tertile-high",
    "quartile-low",
    "severity-high",
    "Low-dose",
    "High-dose",
    "High-risk",
    "Low-flow",
    "Highest marker",
    "low_dose",
    "hi_flow",
]


@pytest.mark.parametrize("col", _NON_AUX_RESULT_COLS)
def test_aux_col_preserves_non_aux_result_headers(tmp_path: Path, col: str) -> None:
    assert re.search(_AUX_COL, col) is None
    tables = [
        ResultTable(
            id="t2",
            title="Table 2. Synthetic subgroup performance",
            columns=["Metric", "Overall", col],
            rows=[["AUROC", 0.81, 0.84], ["Hazard ratio", 1.20, 1.44]],
        )
    ]
    assert _audit(tmp_path, tables, "AUROC was 0.84 and HR was 1.44.") == []


def test_aux_col_preserves_percent_low_and_count_headers(tmp_path: Path) -> None:
    for col in ("percent-low", "high_risk_n", "est_low_count"):
        assert re.search(_AUX_COL, col) is None
    tables = [
        ResultTable(
            id="t2",
            title="Table 2. Synthetic percent subgroup",
            columns=["Metric", "Overall", "percent-low"],
            rows=[["AUROC", 0.81, 0.84]],
        )
    ]
    assert _audit(tmp_path, tables, "AUROC was 0.84%.") == []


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
