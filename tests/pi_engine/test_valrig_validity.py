"""Regression tests for recorded split and post-adjustment evidence."""

from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext
from easyicu.pi_engine.validators_w2 import _ValidityParams, _validity


def _run(tmp_path, split=None, method="ordinary", tables=()):
    ctx = ToolContext(
        "synthetic",
        "synthetic",
        tmp_path,
        {},
        EngineConfig(engine="pi"),
        tmp_path / "guard.jsonl",
    )
    document = ResultsDocument.model_validate(
        {
            "question": "Synthetic comparison",
            "database": "synthetic",
            "cohort_flow": [],
            "definitions": [],
            "estimates": [
                {"id": "fit", "label": "signal", "measure": "RD", "method": method}
            ],
            "tables": list(tables),
        }
    )
    return {
        item["code"]: item["severity"]
        for item in _validity(
            document, _ValidityParams.model_validate({"prediction_split": split}), ctx
        )
    }


def test_row_split_requires_patient_separation(tmp_path):
    assert (
        _run(tmp_path, {"unit": "row", "patient_overlap": False})[
            "prediction_split_unit"
        ]
        == "error"
    )
    assert _run(tmp_path, {"unit": "stay", "patient_overlap": False}) == {}


def test_propensity_balance_uses_post_adjustment_aliases(tmp_path):
    post = {
        "id": "balance",
        "title": "Post-adjustment balance",
        "columns": ["covariate", "abs_smd"],
        "rows": [["synthetic", 0.18]],
    }
    assert (
        _run(tmp_path, method="propensity_aipw", tables=[post])[
            "post_adjustment_imbalance"
        ]
        == "warning"
    )
    before = {
        "id": "balance",
        "title": "Unadjusted before balance",
        "columns": ["smd"],
        "rows": [[0.45]],
    }
    post["columns"] = ["smd_after"]
    post["rows"] = [[0.10]]
    assert _run(tmp_path, method="iptw", tables=[before, post]) == {}


def test_positivity_verdict_is_advisory(tmp_path):
    table = {
        "id": "overlap",
        "title": "Positivity",
        "columns": ["verdict"],
        "rows": [["fail"]],
    }
    assert (
        _run(tmp_path, method="weighting", tables=[table])["positivity_violation"]
        == "warning"
    )
    table["rows"] = [["pass"]]
    balance = {
        "id": "balance",
        "title": "Adjusted",
        "columns": ["smd_after"],
        "rows": [[0.10]],
    }
    assert _run(tmp_path, method="weighting", tables=[table, balance]) == {}
