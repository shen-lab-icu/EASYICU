"""Validate recorded synthetic prediction results independently of their producer."""

import json

from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext
from easyicu.pi_engine.validators_w2 import _ValidityParams, _validity


def _run(tmp_path, estimate, table=None, validated=False):
    ctx = ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )
    (tmp_path / "receipts").mkdir(exist_ok=True)
    (tmp_path / "receipts/analysis_calls.json").write_text(
        json.dumps(
            {
                "analyses": [
                    {"tool": "pe_methods_prediction_validation"}
                    for _ in range(int(validated))
                ]
            }
        )
    )
    document = ResultsDocument.model_validate(
        {
            "question": "Synthetic",
            "database": "synthetic",
            "cohort_flow": [],
            "definitions": [],
            "estimates": [
                {
                    "id": "metric",
                    "label": "score",
                    "measure": "AUROC",
                    "method": "sandbox",
                    **estimate,
                }
            ],
            "tables": [table] if table else [],
        }
    )
    return {
        item["code"]: item["severity"]
        for item in _validity(document, _ValidityParams(), ctx)
    }


def test_prediction_needs_split_and_bounded_metric(tmp_path):
    bad = _run(tmp_path, {"estimate": 1.15, "n": 100, "events": 0})
    assert bad["prediction_split_unavailable"] == "error"
    assert bad["prediction_metric_out_of_bounds"] == "error"
    table = {
        "id": "threshold",
        "title": "Threshold",
        "columns": ["tp", "fp", "tn", "fn", "n"],
        "rows": [[15, 10, 70, 5, 100]],
    }
    assert (
        _run(
            tmp_path,
            {"estimate": 0.78, "ci_low": 0.72, "ci_high": 0.84, "n": 100, "events": 20},
            table,
            True,
        )
        == {}
    )


def test_single_class_and_inconsistent_threshold(tmp_path):
    table = {
        "id": "threshold",
        "title": "Threshold",
        "columns": ["tp", "fp", "tn", "fn", "n"],
        "rows": [[15, 10, 70, 5, 120]],
    }
    findings = _run(tmp_path, {"estimate": 0.78, "n": 100, "events": 0}, table, True)
    assert findings["prediction_metric_out_of_bounds"] == "error"
    assert findings["prediction_table_inconsistent"] == "error"
    table["rows"] = [[15, 10, 70, 5, 100]]
    assert _run(tmp_path, {"estimate": 0.78, "n": 100, "events": 20}, table, True) == {}
