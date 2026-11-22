"""Exercise the write phase's delivery of a review draft with unresolved figure layout."""

import hashlib
import json
from types import SimpleNamespace

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.contracts.product_files import EMPTY_BIBTEX
from easyicu.research_agent.reporting import pdf_render, readiness, write_phase
from easyicu.research_agent.reporting.completion import completion_outcomes
from easyicu.research_agent.reporting.readiness import write_readiness_artifacts
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    CritiqueReport,
    ResearchContext,
    ValidationFinding,
)


def test_write_phase_delivers_watermarked_layout_draft_without_requested_exports(tmp_path, monkeypatch):
    context = ResearchContext(
        research_question="Describe the synthetic observation.",
        cohort=CohortDescriptor(cohort_name="synthetic", database="synthetic", n_stays=100),
        variables=[],
    )
    plan = AnalysisPlan(research_question=context.research_question, steps=[AnalysisStep(
        step_id="describe", intent="Describe the observation.", planned_analysis_role="primary",
        method="descriptive_summary", expected_outputs=["table:summary"],
    )])
    evidence = EvidenceStore(tmp_path, enforcement_mode="strict")
    summary = tmp_path / "summary.csv"
    summary.write_text("group,n\nobserved,100\n", encoding="utf-8")
    source = evidence.register_file(
        kind="table", description="Synthetic observation counts", source_path=summary,
        evidence_id="summary", produced_by_step="describe",
    )
    records = [{"step_id": "describe", "status": "ok", "evidence_ids": [source.evidence_id]}]
    bound = f"# Synthetic study\n\n## Results\n\nObservation counts are in the [summary]({source.relative_path}).\n"
    bound_path = tmp_path / "manuscript_scaffold_bound.md"
    bound_path.write_text(bound, encoding="utf-8")
    critique = CritiqueReport(reviewer="Synthetic critic", status="pass")
    (tmp_path / "manuscript_critique.json").write_text(critique.model_dump_json(), encoding="utf-8")
    draft = write_phase._DraftStageResult((source,), (source.evidence_id,), None, None, bound)
    binding = write_phase._BindingStageResult(bound, bound_path, critique)
    finding = ValidationFinding(
        validator="publication_figure_export", severity="error", message="Panel labels overlap.",
        detail={"reason": "svg_text_overlap_spacing"},
    )
    monkeypatch.setattr(
        write_phase, "_activate_publication_figure", lambda *args, **kwargs: kwargs["findings"].append(finding),
    )
    monkeypatch.setattr(write_phase, "_activate_publication_inputs", lambda *args, **kwargs: None)
    monkeypatch.setattr(write_phase, "_draft_bind_and_repair_manuscript", lambda *args, **kwargs: (draft, binding))
    monkeypatch.setattr(write_phase, "_write_reproducibility_artifacts", lambda *args, **kwargs: None)

    # Keep the actual TeX generation and renderer receipt. Stub the local engine only.
    def compile_pdf(command, *, cwd, timeout):
        assert "DRAFT -- NOT FOR SUBMISSION" in (cwd / "manuscript_scaffold.tex").read_text(encoding="utf-8")
        (cwd / "manuscript_scaffold.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
        return 0, ""

    monkeypatch.setattr(pdf_render, "_which_first", lambda *names: "tectonic")
    monkeypatch.setattr(pdf_render, "_run_with_log", compile_pdf)
    pipeline = SimpleNamespace(
        _enable_latex=False, _enable_pdf_render=False, _latex_draft_watermark=False,
        _latex_venue_template="article", _enable_causal_audit=False,
        _enable_reporting_checklist=False, _enable_reviewer_round=False,
        _user_extension_activation=SimpleNamespace(receipt={
            "activation_sha256": "0" * 64, "skills": [], "mcp_servers": [],
        }),
    )
    findings = []
    result = write_phase.run_write_phase(
        pipeline,
        plan_result=SimpleNamespace(
            context=context, agent_context=context, evidence=evidence, findings=findings,
            role_resolver=lambda role: None, prompt_version="test", repro_envelope=None,
        ),
        execute_result=SimpleNamespace(plan=plan, per_step_records=records, runtime_state=None),
        run_dir=tmp_path, run_id="synthetic", stop_after_analysis=False,
        manuscript_title=None, manuscript_authors=None, run_language="en",
        emit_progress=lambda *args, **kwargs: None,
    )
    receipt_path = tmp_path / "manuscript_pdf_receipt.json"
    assert receipt_path.is_file()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["draft_watermark"] is True
    bibliography = tmp_path / "manuscript_scaffold.bib"
    assert bibliography.read_text(encoding="utf-8") == EMPTY_BIBTEX
    assert receipt["bibliography"] == {
        "name": bibliography.name, "sha256": hashlib.sha256(bibliography.read_bytes()).hexdigest(),
    }
    monkeypatch.setattr(
        readiness, "assess_scientific_capability", lambda **kwargs: SimpleNamespace(
            capability_id=None, scientific_validator_available=True,
            claim_ceiling_allows_reportable=True, to_dict=dict,
        ),
    )
    gates, _ = write_readiness_artifacts(
        context=context, plan=plan, findings=findings, per_step_records=records, evidence=evidence,
        run_dir=tmp_path, manuscript_path=result.bound_path, stop_after_analysis=False,
    )
    assert gates["manuscript_draft_with_open_items"] is True
    assert gates["manuscript_ready"] is False
    assert gates["publication_ready"] is False
    assert completion_outcomes(gates)["manuscript_outcome"] == {
        "status": "draft_with_open_items", "reason_code": None, "reason_codes": ("svg_text_overlap_spacing",),
    }
    [item] = gates["manuscript_open_editorial_items"]
    assert item["code"] == "svg_text_overlap_spacing"
    assert item["section"] == "Figures"
    assert "Adjust figure text spacing" in item["instruction"]
