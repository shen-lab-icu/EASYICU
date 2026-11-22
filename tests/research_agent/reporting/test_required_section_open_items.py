"""Required-section gaps discovered during host convergence reach draft delivery."""

import json
from types import SimpleNamespace

from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementError, EvidenceStore
from easyicu.research_agent.literature import CitationRecord, LiteratureBundle, LiteratureScreeningDecision
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.manuscript_audit_repair import run_manuscript_audit_repair
from easyicu.research_agent.reporting.manuscript_draft_delivery import OPEN_ITEMS_APPENDIX_HEADING
from easyicu.research_agent.reporting.manuscript_finding_classes import REQUIRED_SECTION_INCOMPLETE
from easyicu.research_agent.reporting.manuscript_sections import quality_repair_section_errors
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, CritiqueReport


def test_convergence_refills_newly_exposed_gap_before_delivering_empty_section(tmp_path, monkeypatch):
    unsupported = "The synthetic signal always guarantees recovery."
    refilled = "The registered observation describes the study sample and its follow-up."
    scaffold = (
        "# Synthetic study\n\n## Results\n\n[Registered observation](evidence/study.json)\n\n"
        f"## Discussion\n\n## Conclusion\n\n{unsupported}\n"
    )
    evidence = EvidenceStore(tmp_path)
    findings = []
    refill_requests = []
    bound_path = tmp_path / "manuscript_scaffold_bound.md"

    def draft(repair):
        return write_phase._DraftStageResult((), (), None, "Writer unavailable" if repair else None, scaffold)

    def bind(candidate):
        if unsupported in candidate.scaffold:
            raise EvidenceEnforcementError(
                "Unsupported scientific claim.",
                detail={"unsupported_scientific_claim_sentences": [unsupported]},
            )
        refill_requests.append(candidate.host_refill_sections)
        bound = candidate.scaffold
        if "conclusion" in candidate.host_refill_sections:
            bound = bound.rstrip() + f"\n\n{refilled}\n"
        bound_path.write_text(bound, encoding="utf-8")
        return write_phase._BindingStageResult(
            bound, bound_path, CritiqueReport(reviewer="synthetic", status="pass"),
        )

    _, binding = run_manuscript_audit_repair(
        draft=draft, bind=bind,
        section_errors=lambda _, bound: quality_repair_section_errors(
            bound.bound, require_section_completeness=True,
        ),
        findings=findings, run_dir=tmp_path, evidence=evidence,
    )
    assert refill_requests == [(), ("abstract", "results", "conclusion")]
    assert refilled in binding.bound
    assert unsupported not in binding.bound
    assert "[to be completed by the researcher: Discussion]" in binding.bound

    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["delivered_with_open_items"]["manuscript_outcome"] == "draft_with_open_items"
    gaps = {
        item["section"]: item["instruction"] for item in receipt["delivered_with_open_items"]["items"]
        if item["code"] == REQUIRED_SECTION_INCOMPLETE
    }
    assert gaps["Discussion"] == "Section Discussion needs researcher completion."
    assert "Conclusion" not in gaps

    def render_pdf(*, tex_path, bib_path, output_dir, draft_watermark):
        assert draft_watermark is True
        tex = tex_path.read_text(encoding="utf-8")
        assert "DRAFT -- NOT FOR SUBMISSION" in tex
        assert OPEN_ITEMS_APPENDIX_HEADING in tex
        assert gaps["Discussion"] in tex
        assert bib_path is not None and bib_path.is_file()
        pdf_path = output_dir / "manuscript_scaffold.pdf"
        pdf_path.write_bytes(b"%PDF-synthetic")
        receipt_path = output_dir / "manuscript_pdf_receipt.json"
        receipt_path.write_text('{"schema_version": "easyicu.manuscript_pdf_receipt.v1"}', encoding="utf-8")
        return SimpleNamespace(success=True, pdf_path=pdf_path, receipt_path=receipt_path, engine="synthetic")

    monkeypatch.setattr(write_phase, "render_pdf_for_run", render_pdf)
    pipeline = SimpleNamespace(
        _enable_latex=True, _enable_pdf_render=True, _latex_draft_watermark=False,
        _latex_venue_template="article", _enable_causal_audit=False,
        _enable_reporting_checklist=False, _enable_reviewer_round=False,
    )
    plan = AnalysisPlan(research_question="How does the sample vary?", steps=[
        AnalysisStep(step_id="describe_sample", intent="Summarize the synthetic sample."),
    ])
    literature = LiteratureBundle(
        research_question=plan.research_question,
        citations=[CitationRecord(
            key="synthetic_reference", title="Synthetic study methods", authors=["Synthetic, A."],
            year="2025", venue="Synthetic Methods", doi="10.1000/synthetic",
        )],
        screening_decisions=[LiteratureScreeningDecision(
            citation_key="synthetic_reference", source="synthetic_search", disposition="include",
            evidence_role="related_context", rationale="Synthetic reference for draft rendering.",
        )],
    )
    write_phase._publish_and_audit_manuscript(
        pipeline, bound=binding.bound, bound_path=bound_path, context=None, plan=plan,
        current_verified_evidence_records=(), evidence=evidence, findings=findings, literature=literature,
        manuscript_authors=None, manuscript_title="Synthetic study", per_step_records=[],
        repro_envelope=None, run_dir=tmp_path, run_id="synthetic", emit_progress=lambda *args, **kwargs: None,
    )
    assert (tmp_path / "manuscript_scaffold.pdf").is_file()
    assert (tmp_path / "manuscript_scaffold.bib").is_file()
