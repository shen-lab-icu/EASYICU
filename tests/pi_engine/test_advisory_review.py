import json

from easyicu.pi_engine import tools_results
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.research_agent.reporting.pdf_render import PDFRenderResult


def _write(tmp_path, monkeypatch, *, clean=False):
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
    estimates = [estimate] if clean else [estimate, {**estimate, "id": "secondary"}]
    args = dict(
        question="Compare synthetic groups", database="synthetic", estimates=estimates
    )
    assert dispatch("pe_results_record", args, ctx)["status"] == "ok"
    receipts = tmp_path / "receipts"
    receipts.mkdir(exist_ok=True)
    receipt = {"validator_findings": []}
    if clean:
        receipt["engine_identity"] = {"commit": "synthetic"}
        (receipts / "analysis_calls.json").write_text(
            json.dumps(
                {
                    "analyses": [{"tool": "pe_methods_describe", "arguments": {}}],
                    "tables": {},
                }
            )
        )
    else:
        finding = {"code": "observational_causal_overclaim", "severity": "error"}
        receipt["validator_findings"] = [finding, finding]
    (receipts / "run_receipt.json").write_text(json.dumps(receipt))
    headings = "abstract introduction methods results discussion limitations".split()
    sections = dict.fromkeys(headings, "Synthetic comparison.")
    args = {"sections": {**sections, "title": "Synthetic review"}}
    if clean:
        args["citation_keys"] = ["strobe_2007"]
    result = dispatch("pe_results_write_manuscript", args, ctx)
    assert result["status"] == "ok", result.get("error_code")
    report = json.loads((receipts / "advisory_review.json").read_bytes())
    assert result["data"]["advisory_review"] == "receipts/advisory_review.json"
    assert report["advisory_only"] is True
    reviewers = ["statistician", "clinician", "methodologist"]
    assert [c["reviewer"] for c in report["critiques"]] == reviewers
    return report


def test_advisory_reject_preserves_success_and_aggregates_findings(
    tmp_path, monkeypatch
):
    report = _write(tmp_path, monkeypatch)
    statistician, clinician, methodologist = report["critiques"]
    assert {c["topic"] for c in statistician["comments"]} >= {
        "multiple_testing",
        "missingness",
    }
    assert clinician["recommendation"] == "reject"
    assert [c["topic"] for c in clinician["comments"]] == ["causal_overclaim"]
    assert [c["topic"] for c in methodologist["comments"]].count("scientific_gate") == 1
    assert "reproducibility" in {c["topic"] for c in methodologist["comments"]}
    assert report["aggregated_recommendation"] == "reject"
    assert report["counts"]["reject"] == 1


def test_clean_review_accepts_all_perspectives(tmp_path, monkeypatch):
    report = _write(tmp_path, monkeypatch, clean=True)
    assert report["aggregated_recommendation"] == "accept"
    assert all(
        c["recommendation"] == "accept" and c["comments"] == []
        for c in report["critiques"]
    )
