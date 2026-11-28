import json

import pandas as pd
import pytest

from easyicu.pi_engine import tools_results
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import RunReceipt, dispatch_recorded
from easyicu.pi_engine.registry import dispatch
from easyicu.research_agent.reporting.pdf_render import PDFRenderResult


def _write(tmp_path, monkeypatch, *, case="findings", receipt_text=None):
    def render(*, tex_path):
        pdf = tex_path.with_suffix(".pdf")
        pdf.write_bytes(b"%PDF-1.4\n")
        return PDFRenderResult(pdf, None, None, "synthetic", True, [])

    monkeypatch.setattr(tools_results, "render_pdf_for_run", render)
    ctx = ToolContext(
        session_id="synthetic",
        run_id="synthetic",
        workspace=tmp_path,
        source={},
        config=EngineConfig(engine="pi"),
        guard_log=tmp_path / "guard.jsonl",
    )
    estimate = {
        "id": "primary",
        "label": "Group contrast",
        "measure": "mean_difference",
        "estimate": 0.5,
        "p_value": 0.02,
        "n": 40,
        "method": "linear",
    }
    estimates = [estimate, {**estimate, "id": "secondary"}]
    args = dict(
        question="Compare synthetic groups", database="synthetic", estimates=estimates
    )
    receipts = tmp_path / "receipts"
    receipts.mkdir(exist_ok=True)
    if case == "findings":
        args["cohort_flow"] = [{"step": "Eligible", "n": 100}]
    assert dispatch("pe_results_record", args, ctx)["status"] == "ok"
    if receipt_text is not None:
        (receipts / "run_receipt.json").write_text(receipt_text)
    headings = "abstract introduction methods results discussion limitations".split()
    sections = dict.fromkeys(headings, "Synthetic comparison.")
    args = {"sections": {**sections, "title": "Synthetic review"}}
    describe = "pe_methods_describe"
    path = "tables/description.parquet"
    description = {
        "table_path": path,
        "model": dict(
            group_by="arm", group_levels=[0, 1], variables=[{"column": "score"}]
        ),
    }
    if case == "clean":
        RunReceipt(ctx, {}, [])
        (tmp_path / "engine_identity.json").write_text('{"commit":"synthetic"}')
        (tmp_path / "tables").mkdir()
        frame = pd.DataFrame({"arm": [0, 1] * 20, "score": range(40)})
        frame.to_parquet(tmp_path / path)
        assert dispatch_recorded(describe, description, ctx)["status"] == "ok"
        tests = [{"family": "primary", "p_value": p} for p in (0.02, 0.03)]
        adjust = "pe_methods_multiple_testing"
        assert dispatch_recorded(adjust, {"tests": tests}, ctx)["status"] == "ok"
        args["citation_keys"] = ["strobe_2007"]
    if case == "findings":
        causal, flow = "pe_validators_causal_language", "pe_validators_flow"
        receipt = RunReceipt(ctx, {}, [describe, causal, flow], [causal, flow])
        failed = dispatch_recorded(describe, description, ctx)
        assert (failed["status"], failed["guard"]) == ("error", "passed")
        receipt.record_tool(describe, failed)
        args["sections"]["results"] = "Exposure directly caused mortality in ICU stays."
        assert dispatch("pe_results_write_manuscript", args, ctx)["status"] == "ok"
        claim = dispatch(causal, {"study_design": "observational"}, ctx)
        for tool, checked, code in (
            (causal, claim, "observational_causal_overclaim"),
            (flow, dispatch(flow, {}, ctx), "analysis_n_mismatch"),
        ):
            assert code in {f["code"] for f in checked["data"]["findings"]}
            receipt.record_tool(tool, checked)
    result = dispatch("pe_results_write_manuscript", args, ctx)
    assert result["status"] == "ok", result.get("error_code")
    report = json.loads((receipts / "advisory_review.json").read_bytes())
    assert result["data"]["advisory_review"] == "receipts/advisory_review.json"
    assert report["advisory_only"] is True
    reviewers = ["statistician", "clinician", "methodologist"]
    assert [c["reviewer"] for c in report["critiques"]] == reviewers
    return report


def test_advisory_preserves_success_and_aggregates_live_findings(tmp_path, monkeypatch):
    report = _write(tmp_path, monkeypatch)
    statistician, clinician, methodologist = report["critiques"]
    assert {c["topic"] for c in statistician["comments"]} >= {
        "multiple_testing",
        "missingness",
    }
    assert clinician["recommendation"] == "major_revision"
    topics = {c["topic"] for c in clinician["comments"]}
    assert topics == {"causal_language", "cohort_integrity"}
    assert [c["topic"] for c in methodologist["comments"]].count("scientific_gate") == 1
    assert "reproducibility" in {c["topic"] for c in methodologist["comments"]}
    assert report["aggregated_recommendation"] == "major_revision"
    assert report["counts"]["major"] == 3


def test_clean_review_accepts_all_perspectives(tmp_path, monkeypatch):
    report = _write(tmp_path, monkeypatch, case="clean")
    assert report["aggregated_recommendation"] == "accept"
    assert all(
        c["recommendation"] == "accept" and c["comments"] == []
        for c in report["critiques"]
    )


@pytest.mark.parametrize(
    "receipt_text", [None, '{"tools_called":{"pe_methods_describe":1}}']
)
def test_default_advisory_with_no_native_receipt(tmp_path, monkeypatch, receipt_text):
    report = _write(tmp_path, monkeypatch, case="standalone", receipt_text=receipt_text)
    assert report["critiques"][1]["recommendation"] == "accept"
    assert "literature" in {c["topic"] for c in report["critiques"][2]["comments"]}
