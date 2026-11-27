import json

import pytest

from easyicu.pi_engine.contracts import EngineConfig, ResultsDocument, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.validators_w2 import _ValidityParams, _validity


def _doc(tmp_path, **kw):
    ctx = ToolContext("s", "s", tmp_path, {}, EngineConfig(engine="pi"), tmp_path / "g")
    est = (
        dict(id="m1", label="s", measure="AUROC", method="sandbox", estimate=0.78) | kw
    )
    raw = dict(
        question="S", database="s", cohort_flow=[], definitions=[], estimates=[est]
    )
    return ctx, ResultsDocument.model_validate(raw)


@pytest.mark.parametrize(
    ("method", "n", "events", "flagged"),
    [
        ("sandbox", 200, 250, True),
        ("multiclass", 200, 250, True),
        ("binary logistic", 200, 250, True),
        ("sandbox", 200, 200, False),
        ("binary logistic", 200, 200, True),
        ("sandbox", 200, 100, False),
    ],
)
def test_m3_events_gt_n_flagged(tmp_path, method, n, events, flagged):
    ctx, doc = _doc(tmp_path, method=method, n=n, events=events)
    split = dict(unit="patient", patient_overlap=False)
    by_code = {
        f["code"]: f["severity"]
        for f in _validity(doc, _ValidityParams(prediction_split=split), ctx)
    }
    assert (by_code.get("prediction_metric_out_of_bounds") == "error") is flagged


@pytest.mark.parametrize(
    ("entries", "unreadable", "no_split"),
    [
        ([{"tool": ["bad"]}], True, True),
        ([{"tool": {"a": 1}}], True, True),
        ([{"tool": 123}], True, True),
        ([{"tool": True}], True, True),
        ([{"tool": "pe_methods_prediction_validation"}, {"tool": ["bad"]}], True, True),
        ([{"tool": None}], False, True),
        ([{}], False, True),
        ([{"tool": "pe_methods_prediction_validation"}], False, False),
    ],
)
def test_m2_receipt_tool_validation(tmp_path, entries, unreadable, no_split):
    ctx, doc = _doc(tmp_path, n=200, events=100)
    (tmp_path / "results").mkdir()
    (tmp_path / "results/result_tables.json").write_text(doc.model_dump_json())
    (tmp_path / "receipts").mkdir()
    (tmp_path / "receipts/analysis_calls.json").write_text(
        json.dumps({"analyses": entries})
    )
    res = dispatch("pe_validators_validity", {}, ctx)
    assert res["status"] == "ok"
    by_code = {f["code"]: f["severity"] for f in res["data"]["findings"]}
    assert (by_code.get("prediction_receipt_unreadable") == "error") is unreadable
    assert (by_code.get("prediction_split_unavailable") == "error") is no_split
