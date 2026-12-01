import json
import re

import pandas as pd
import pytest

from easyicu.pi_engine import tools_results
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import RunReceipt, dispatch_recorded, read_receipt
from easyicu.pi_engine.registry import dispatch
from easyicu.research_agent.reporting.pdf_render import PDFRenderResult

from tests.support.cohort_membership_support import COMPLETE_MANUSCRIPT, _PROSE


def _write(
    tmp_path,
    monkeypatch,
    *,
    case="findings",
    receipt_text=None,
    gap=None,
    complete_sections=False,
):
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
    if complete_sections:
        # S2805/LB-13: the export assertion covers advisory review.
        parts = re.split(r"^## ([^\n]+)\n", COMPLETE_MANUSCRIPT, flags=re.MULTILINE)
        sections = dict.fromkeys(headings, _PROSE)
        sections.update(
            (heading.lower(), text.strip())
            for heading, text in zip(parts[1::2], parts[2::2], strict=True)
        )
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
        causal = "pe_validators_causal_language"
        receipt = RunReceipt(ctx, {}, [causal], [causal])
        if gap != "methodologist":
            (tmp_path / "engine_identity.json").write_text('{"commit":"synthetic"}')
        (tmp_path / "tables").mkdir()
        frame = pd.DataFrame({"arm": [0, 1] * 20, "score": range(40)})
        frame.to_parquet(tmp_path / path)
        assert dispatch_recorded(describe, description, ctx)["status"] == "ok"
        tests = [{"family": "primary", "p_value": p} for p in (0.02, 0.03)]
        adjust = "pe_methods_multiple_testing"
        if gap != "statistician":
            assert dispatch_recorded(adjust, {"tests": tests}, ctx)["status"] == "ok"
        args["citation_keys"] = ["strobe_2007"]
        if gap == "clinician":
            args["sections"]["results"] = "Exposure directly caused adverse events."
            if complete_sections:
                args["sections"]["results"] += f"\n\n{_PROSE}"
            assert dispatch("pe_results_write_manuscript", args, ctx)["status"] == "ok"
            (tmp_path / "manuscript/manuscript.pdf").unlink()
            claim = dispatch(causal, {"study_design": "observational"}, ctx)
            receipt.record_tool(causal, claim)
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
    return ctx, report


def test_advisory_preserves_success_and_aggregates_live_findings(tmp_path, monkeypatch):
    _, report = _write(tmp_path, monkeypatch)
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
    _, report = _write(tmp_path, monkeypatch, case="clean")
    assert report["aggregated_recommendation"] == "accept"
    assert all(
        c["recommendation"] == "accept" and c["comments"] == []
        for c in report["critiques"]
    )


@pytest.mark.parametrize(
    "receipt_text", [None, '{"tools_called":{"pe_methods_describe":1}}']
)
def test_default_advisory_with_no_native_receipt(tmp_path, monkeypatch, receipt_text):
    _, report = _write(
        tmp_path, monkeypatch, case="standalone", receipt_text=receipt_text
    )
    assert report["critiques"][1]["recommendation"] == "accept"
    assert "literature" in {c["topic"] for c in report["critiques"][2]["comments"]}
    refs = {c["topic"]: c["evidence_refs"] for c in report["critiques"][2]["comments"]}
    assert refs["reproducibility"] == ["engine_identity.json"]
    assert refs["literature"] == ["manuscript/references.bib"]


_TOOL = "pe_validators_manuscript_completeness"


@pytest.mark.parametrize("corrupt_bib", [False, True])
def test_recorded_review_preserves_sections(tmp_path, monkeypatch, corrupt_bib):
    ctx, _ = _write(tmp_path, monkeypatch, case="standalone")
    receipt = RunReceipt(ctx, {}, [_TOOL], [_TOOL])
    manuscript = tmp_path / "manuscript"
    (manuscript / "manuscript.md").write_text("# Title\n\n## Methods\nShort.\n")
    sections = dispatch_recorded(_TOOL, {"strategy": "sections"}, ctx)
    receipt.record_tool(_TOOL, sections)
    findings = sections["data"]["findings"]
    assert len(findings) == 5
    assert {f["code"] for f in findings} == {"manuscript_section_incomplete"}
    if corrupt_bib:
        (manuscript / "references.bib").write_bytes(b"\xff\xfe@article{bad}\n")
    reviews = []
    for _ in range(2):
        review = dispatch_recorded(_TOOL, {"strategy": "review"}, ctx)
        receipt.record_tool(_TOOL, review)
        reviews.append((review, read_receipt(tmp_path)["validator_findings"]))
    for review, recorded_findings in reviews:
        assert (review["status"], review["guard"]) == ("ok", "passed")
        assert recorded_findings == findings
        assert review["data"]["findings"] == []
        report = review["data"]["advisory_review"]
        assert report["aggregated_recommendation"] == "major_revision"
        assert len(report["critiques"]) == 3
        assert "literature" in report["critiques"]["methodologist"]["comments"]


@pytest.mark.parametrize(
    ("gap", "topics"),
    [
        (None, {}),
        ("statistician", {"statistician": ["multiple_testing"]}),
        ("clinician", {"clinician": ["causal_language"]}),
        ("methodologist", {"methodologist": ["reproducibility"]}),
    ],
)
def test_recorded_review_strategy(tmp_path, monkeypatch, gap, topics):
    ctx, report = _write(
        tmp_path, monkeypatch, case="clean", gap=gap, complete_sections=True
    )
    review = dispatch(_TOOL, {"strategy": "review"}, ctx)
    assert (review["status"], review["guard"]) == ("ok", "passed")
    assert review == dispatch(_TOOL, {"strategy": "review"}, ctx)
    public = review["data"]["advisory_review"]
    assert public["aggregated_recommendation"] == report["aggregated_recommendation"]
    assert {
        role: list(critique["comments"])
        for role, critique in public["critiques"].items()
        if critique["comments"]
    } == topics
    assert dispatch("pe_export_package", {}, ctx)["status"] == "ok"


def test_review_unreadable_results_is_advisory(tmp_path, monkeypatch):
    ctx, _ = _write(tmp_path, monkeypatch, case="clean")
    path = tmp_path / "results/result_tables.json"
    path.hardlink_to(path.rename(tmp_path / "linked.json"))
    result = dispatch(_TOOL, {"strategy": "review"}, ctx)
    assert (result["status"], result["guard"]) == ("ok", "passed")
    assert result["summary"] == "Recorded evidence could not be reviewed."
    assert result["data"] == {"advisory_review": None, "findings": []}
