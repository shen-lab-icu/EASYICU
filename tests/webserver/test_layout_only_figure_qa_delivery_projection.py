"""Failing-first webserver, projection, and UI tests for layout-only visual QA failure (U24)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.reporting.readiness import write_readiness_artifacts
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ResearchContext,
    ValidationFinding,
)
from easyicu.webserver import agent_pipeline_runs, run_record
from easyicu.webserver.pi_copilot.workflow import build_research_workflow_snapshot
from easyicu.webserver.scientific_readiness_projection import (
    build_scientific_readiness_projection,
)
from tests.support.manuscript_delivery import record_synthetic_audit_appendix


def _setup_synthetic_run_dir(
    run_dir: Path,
    *,
    visual_findings: list[ValidationFinding],
    monkeypatch,
) -> dict:
    from easyicu.research_agent.reporting import readiness as readiness_mod

    monkeypatch.setattr(
        readiness_mod,
        "assess_scientific_capability",
        lambda **kwargs: type(
            "Cap",
            (),
            {
                "capability_id": "synthetic_cap",
                "scientific_validator_available": True,
                "claim_ceiling_allows_reportable": True,
                "issue_code": None,
                "reason": "ok",
                "to_dict": lambda self: {"capability_id": "synthetic_cap"},
            },
        )(),
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    evidence = EvidenceStore(run_dir)
    tbl = run_dir / "synth_summary.csv"
    tbl.write_text("stratum,n,rate\nA,50,0.20\nB,50,0.40\n", encoding="utf-8")
    tbl_rec = evidence.register_file(
        kind="table",
        description="Synthetic summary table.",
        source_path=tbl,
        evidence_id="synth_summary",
        produced_by_step="01_synth_summary",
    )
    audit = run_dir / "missingness_audit.csv"
    audit.write_text("var,missing_pct\nsynth_x,2.0\n", encoding="utf-8")
    evidence.register_file(
        kind="table",
        description="Synthetic missingness audit.",
        source_path=audit,
        evidence_id="missingness_audit",
        produced_by_step="02_synth_audit",
    )
    pub_dir = run_dir / "publication_figures"
    pub_dir.mkdir(parents=True, exist_ok=True)
    contract_path = pub_dir / "easyicu_publication_figure.figure_contract.json"
    contract_path.write_text(
        json.dumps(
            {
                "figure_id": "easyicu_publication_figure",
                "core_claim": "Synthetic prevalence and outcome distribution.",
                "panels": [
                    {
                        "panel_id": "A",
                        "title": "Synthetic distribution",
                        "role": "descriptive_result",
                        "claim": "Synthetic prevalence across strata.",
                        "evidence_ids": [tbl_rec.evidence_id],
                    },
                    {
                        "panel_id": "B",
                        "title": "Missingness audit",
                        "role": "audit",
                        "claim": "Synthetic missingness context.",
                        "evidence_ids": ["missingness_audit"],
                    },
                ],
                "source_data": ["synth_summary.csv"],
            }
        ),
        encoding="utf-8",
    )
    contract_rec = evidence.register_file(
        kind="log",
        description="Synthetic publication figure contract.",
        source_path=contract_path,
        evidence_id="publication_figure_contract",
        producer="publication_figure_skill",
        generation_mode="deterministic_figure_skill",
        metadata={
            "artifact_role": "figure_contract",
            "source_evidence_ids": [tbl_rec.evidence_id],
            "checkpoint_source_evidence_ids": [tbl_rec.evidence_id],
        },
    )
    for suffix, body in (("svg", "<svg></svg>"), ("png", "PNGDATA")):
        fp = pub_dir / f"easyicu_publication_figure.{suffix}"
        fp.write_text(body, encoding="utf-8")
        evidence.register_file(
            kind="figure",
            description=f"Synthetic publication figure ({suffix}).",
            source_path=fp,
            evidence_id=f"publication_figure_{suffix}",
            producer="publication_figure_skill",
            generation_mode="deterministic_figure_skill",
            metadata={
                "figure_role": "publication_figure",
                "figure_contract": contract_rec.evidence_id,
                "source_evidence_ids": [tbl_rec.evidence_id],
                "checkpoint_source_evidence_ids": [tbl_rec.evidence_id],
            },
        )

    bound_text = (
        "# Synthetic Study Draft\n\n"
        "## Results\n\n"
        "Synthetic summary is bound in [summary](evidence/synth_summary) "
        "and missingness in [audit](evidence/missingness_audit).\n"
    )
    bound_path = run_dir / "manuscript_scaffold_bound.md"
    bound_path.write_text(bound_text, encoding="utf-8")
    bound_sha = hashlib.sha256(bound_text.encode("utf-8")).hexdigest()

    tex_bytes = b"\\documentclass{article}\\begin{document}Synthetic Draft\\end{document}\n"
    bib_bytes = b"@article{synth2026, title={Synthetic Ref}, author={Doe, J.}, year={2026}}\n"
    pdf_bytes = b"%PDF-1.4\n% DRAFT WATERMARK\n%%EOF\n"
    (run_dir / "manuscript_scaffold.tex").write_bytes(tex_bytes)
    (run_dir / "manuscript_scaffold.bib").write_bytes(bib_bytes)
    (run_dir / "manuscript_scaffold.pdf").write_bytes(pdf_bytes)
    (run_dir / "manuscript_critique.json").write_text(
        json.dumps({"reviewer": "synthetic", "status": "pass"}),
        encoding="utf-8",
    )
    (run_dir / "manuscript_pdf_receipt.json").write_text(
        json.dumps(
            {
                "schema_version": "easyicu.manuscript_pdf_receipt.v1",
                "status": "rendered",
                "draft_watermark": True,
                "bound_manuscript_sha256": bound_sha,
                "audit_appendix": record_synthetic_audit_appendix(run_dir),
                "security": {
                    "network_allowed": False,
                    "shell_escape_allowed": False,
                    "untrusted_input_mode": True,
                },
                "pdf": {
                    "name": "manuscript_scaffold.pdf",
                    "sha256": hashlib.sha256(pdf_bytes).hexdigest(),
                    "bytes": len(pdf_bytes),
                },
                "source": {
                    "name": "manuscript_scaffold.tex",
                    "sha256": hashlib.sha256(tex_bytes).hexdigest(),
                    "bytes": len(tex_bytes),
                },
                "bibliography": {
                    "name": "manuscript_scaffold.bib",
                    "sha256": hashlib.sha256(bib_bytes).hexdigest(),
                    "bytes": len(bib_bytes),
                },
            }
        ),
        encoding="utf-8",
    )

    context = ResearchContext(
        research_question="Describe synthetic biomarker alpha and event beta.",
        cohort=CohortDescriptor(cohort_name="synth", database="synthetic", n_stays=100, n_patients=100),
        variables=[],
        target_outcome="synth_event_beta",
    )
    plan = AnalysisPlan(
        research_question=context.research_question,
        steps=[
            AnalysisStep(
                step_id="01_synth_summary",
                planned_analysis_role="primary",
                intent="Summarize synthetic cohort.",
                expected_outputs=["table:synth_summary"],
                method="descriptive_summary",
            ),
            AnalysisStep(
                step_id="02_synth_audit",
                planned_analysis_role="auxiliary",
                intent="Audit synthetic missingness.",
                expected_outputs=["table:missingness_audit"],
                method="missingness_audit",
            ),
        ],
    )

    gates, _ = write_readiness_artifacts(
        context=context,
        plan=plan,
        findings=visual_findings,
        per_step_records=[
            {"step_id": "01_synth_summary", "status": "ok"},
            {"step_id": "02_synth_audit", "status": "ok"},
        ],
        evidence=evidence,
        run_dir=run_dir,
        manuscript_path=bound_path,
        stop_after_analysis=False,
    )
    (run_dir / "manifest.json").write_text(json.dumps({"readiness": gates}), encoding="utf-8")
    return gates


def test_layout_only_figure_qa_failure_delivers_watermarked_draft_pdf_bib_and_researcher_to_complete(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run_dir = tmp_path / "run_layout_only"
    layout_finding = ValidationFinding(
        validator="publication_figure_export",
        severity="error",
        message=(
            "SVG figure 'easyicu_publication_figure.svg' has overlapping text elements; "
            "multi-panel labels, annotations or axis text need more spacing."
        ),
        detail={"reason": "svg_text_overlap_spacing"},
    )
    gates = _setup_synthetic_run_dir(run_dir, visual_findings=[layout_finding], monkeypatch=monkeypatch)

    axes = agent_pipeline_runs._readiness_axes(run_dir)
    assert axes["analysis_validated"] is True
    assert axes["publication_figure_visual_qa_passed"] is False
    assert axes["publication_figure_visual_qa_layout_only_failure"] is True
    assert axes["display_suite_complete"] is False
    assert axes["manuscript_ready"] is False
    assert axes["publication_ready"] is False
    assert axes["manuscript_draft_with_open_items"] is True

    # Run gate is NOT blocked / NOT research_agent_pipeline_failed_closed.
    gate = agent_pipeline_runs._gate_from_axes(axes, pending=False)
    assert gate["status"] == "analysis_only"
    assert gate["reason"] != "research_agent_pipeline_failed_closed"
    assert gate["analysis_outcome"] == {"status": "completed", "reason_code": None}
    assert gate["manuscript_outcome"] == {
        "status": "draft_with_open_items", "reason_code": None, "reason_codes": ("svg_text_overlap_spacing",),
    }

    parsed_gate = run_record.RunGate.from_payload(gate)
    assert parsed_gate.analysis_outcome.status == "completed"
    assert parsed_gate.manuscript_outcome.status == "draft_with_open_items"

    # Watermarked PDF and .bib are validated and offered.
    pdf_receipt, docs = agent_pipeline_runs._validated_manuscript_documents(run_dir)
    assert pdf_receipt is not None
    assert pdf_receipt["draft_watermark"] is True
    doc_names = {doc["name"] for doc in docs}
    assert {"manuscript_scaffold.pdf", "manuscript_scaffold.bib"} <= doc_names

    # Scientific readiness projection: figure layout QA finding is routed to
    # manuscript (severity="major", never an analysis blocker) and surfaced
    # under researcher-to-complete.
    proj = build_scientific_readiness_projection(
        run_id="run_layout_only",
        run_dir=run_dir,
        axes=axes,
        literature_evidence={},
        study={},
    )
    assert proj.status == "analysis_only"
    assert proj.publication_ready is False
    assert proj.paper_authorized is False
    fig_qa_finding = next(
        f for f in proj.findings if f.code == "PUBLICATION_FIGURE_VISUAL_QA_NOT_PASSED"
    )
    assert fig_qa_finding.domain == "manuscript"
    assert fig_qa_finding.severity == "major"
    ms = proj.facts["manuscript"]
    assert ms["draft_with_open_items"] is True
    assert ms["evidence_bound_draft_available"] is True
    assert ms["evidence_bound_draft_generated"] is False
    assert ms["n_researcher_to_complete"] >= 1
    assert any(
        item["code"] == "svg_text_overlap_spacing"
        for item in ms["draft_researcher_to_complete"]["items"]
    )
    assert "MANUSCRIPT_DRAFT_RESEARCHER_TO_COMPLETE" in {f.code for f in proj.findings}

    wrapper_dir = tmp_path / "wrapper"
    agent_pipeline_runs._write_projection(
        wrapper_dir=wrapper_dir,
        study={"id": "study_synth", "question": "Synthetic question?"},
        provider={"provider": "synthetic"},
        acquisition=None,
        run_dir=run_dir,
    )
    assert (wrapper_dir / "manuscript_scaffold.pdf").is_file()
    assert (wrapper_dir / "manuscript_scaffold.bib").is_file()

    # With no unrelated scientific-maturity blockers, layout-only figure QA
    # must NOT mark the analysis domain as blocked.
    clean_dir = tmp_path / "run_layout_clean_maturity"
    clean_dir.mkdir(parents=True, exist_ok=True)
    maturity_raw = json.loads((run_dir / "scientific_maturity_audit.json").read_text(encoding="utf-8"))
    only_fig_findings = [
        item
        for item in maturity_raw.get("findings", [])
        if item.get("code") == "PUBLICATION_FIGURE_VISUAL_QA_NOT_PASSED"
    ]
    assert len(only_fig_findings) == 1
    assert only_fig_findings[0]["severity"] == "major"
    (clean_dir / "scientific_maturity_audit.json").write_text(
        json.dumps({"status": "needs_revision", "score": 85, "findings": only_fig_findings}),
        encoding="utf-8",
    )
    (clean_dir / "run_status.json").write_text(
        (run_dir / "run_status.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    clean_proj = build_scientific_readiness_projection(
        run_id="run_layout_clean_maturity",
        run_dir=clean_dir,
        axes=axes,
        literature_evidence={},
        study={},
    )
    clean_analysis_domain = next(d for d in clean_proj.domains if d.domain == "analysis")
    assert clean_analysis_domain.status != "blocked"

    # Workflow snapshot surfaces draft_with_open_items on manuscript stage.
    workflow = build_research_workflow_snapshot(
        study={"id": "study_synth", "question": "Synthetic question?"},
        active_export_present=True,
        active_job=None,
        latest_run={
            "run_id": "run_layout_only",
            "run_type": "full",
            "engine": "easyicu.research_agent.pipeline",
            "run_status": "completed",
            "gate_status": gate["status"],
            "gate_reason": gate["reason"],
            "gate_checks": {c["id"]: c["passed"] for c in gate["checks"]},
            "analysis_outcome": gate["analysis_outcome"],
            "manuscript_outcome": gate["manuscript_outcome"],
            "artifact_names": [
                "evidence_ledger.json",
                "result_tables.json",
                "manuscript_draft.json",
                "manuscript_provenance.json",
                "manuscript_scaffold.pdf",
                "manuscript_scaffold.bib",
                "source_run_manifest.json",
                "agent_plan.json",
            ],
        },
    )
    manuscript_stage = next(s for s in workflow.stages if s.id == "manuscript")
    assert manuscript_stage.status == "review_required"
    assert manuscript_stage.reason_code == "manuscript_draft_with_open_items"

    # UI outcome card offers PDF & .bib downloads with draft_with_open_items notice.
    repo_root = Path(__file__).resolve().parents[2]
    outcome_js = repo_root / "src/easyicu/webserver/static/js/screens-guided-pi-run-outcome.js"
    sha = "a" * 64
    script = f"""
const fs = require('fs');
const vm = require('vm');
const declared = {{}};
const ctx = {{
  window: {{
    EasyICU: {{
      guidedPi: {{
        declare: (name, mod) => {{ declared[name] = mod; }},
        optional: () => null,
      }},
    }},
  }},
}};
vm.runInNewContext(fs.readFileSync({json.dumps(str(outcome_js))}, 'utf8'), ctx);
const widget = declared.runOutcome.create({{
  tr: (en) => en,
  esc: (s) => String(s ?? ''),
  iconHtml: () => '',
  resourceButton: (res, label) => `<button data-art="${{res.artifact}}">${{label}}</button>`,
  api: () => ({{ piCopilotResearchDocumentUrl: () => '/doc', piCopilotResearchArtifactDownloadUrl: () => '/art' }}),
  projectId: () => 'proj_synth',
  host: () => null,
  canPreview: () => true,
  preview: () => null,
  workflowContext: () => ({{}}),
  errorText: (e) => String(e),
  recordHostAction: () => Promise.resolve(),
  onError: () => {{}},
  session: () => null,
  manuscriptNotPassedText: (c) => `NOT_PASSED:${{c}}`,
}});
const latestRun = {{
  present: true,
  run_id: 'run_layout_only',
  analysis_results_available: true,
  execution_complete: true,
  analysis_validated: true,
  numeric_verified: true,
  evidence_complete: true,
  manuscript_ready: false,
  report_revision_ready: false,
  manuscript_outcome: {json.dumps(gate["manuscript_outcome"])},
  artifact_refs: [
    {{ run_id: 'run_layout_only', artifact: 'evidence_ledger.json', sha256: '{sha}' }},
    {{ run_id: 'run_layout_only', artifact: 'result_tables.json', sha256: '{sha}' }},
    {{ run_id: 'run_layout_only', artifact: 'manuscript_scaffold.pdf', sha256: '{sha}' }},
    {{ run_id: 'run_layout_only', artifact: 'manuscript_scaffold.bib', sha256: '{sha}' }},
    {{ run_id: 'run_layout_only', artifact: 'manuscript_provenance.json', sha256: '{sha}' }},
  ],
}};
const wf = {{ stages: [{{ id: 'analysis', status: 'complete' }}, {{ id: 'manuscript', status: 'review_required' }}], current_stage: 'manuscript' }};
console.log(JSON.stringify({{
  col: widget.collection(latestRun, wf).map(r => r.artifact),
  html: widget.render(latestRun, wf),
}}));
"""
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    rendered = json.loads(proc.stdout)
    assert "manuscript_scaffold.pdf" in rendered["col"]
    assert "manuscript_scaffold.bib" in rendered["col"]
    assert 'data-manuscript-outcome="draft_with_open_items"' in rendered["html"]
    assert gates["manuscript_ready"] is False


def test_data_class_and_mixed_figure_qa_failures_still_fail_closed_in_webserver_gate(
    tmp_path: Path,
    monkeypatch,
) -> None:
    for subdir, findings in (
        (
            "run_data_only",
            [
                ValidationFinding(
                    validator="visual_qa",
                    severity="error",
                    message="Figure values do not match registered evidence.",
                    detail={"reason": "figure_value_source_mismatch"},
                )
            ],
        ),
        (
            "run_mixed",
            [
                ValidationFinding(
                    validator="publication_figure_export",
                    severity="error",
                    message="Overlap.",
                    detail={"reason": "svg_text_overlap_spacing"},
                ),
                ValidationFinding(
                    validator="visual_qa",
                    severity="error",
                    message="Unknown code.",
                    detail={"reason": "brand_new_unclassified_code"},
                ),
            ],
        ),
    ):
        run_dir = tmp_path / subdir
        _setup_synthetic_run_dir(run_dir, visual_findings=findings, monkeypatch=monkeypatch)
        axes = agent_pipeline_runs._readiness_axes(run_dir)
        assert axes["analysis_validated"] is False, subdir
        assert axes["publication_figure_visual_qa_layout_only_failure"] is False, subdir
        assert axes["publication_figure_visual_qa_data_error_count"] >= 1, subdir
        assert axes["manuscript_draft_with_open_items"] is False, subdir
        gate = agent_pipeline_runs._gate_from_axes(axes, pending=False)
        assert gate["status"] == "blocked", subdir
        assert gate["reason"] == "research_agent_pipeline_failed_closed", subdir
        assert gate["analysis_outcome"]["status"] == "blocked", subdir
        assert gate["manuscript_outcome"]["status"] == "not_passed", subdir
        proj = build_scientific_readiness_projection(
            run_id=subdir,
            run_dir=run_dir,
            axes=axes,
            literature_evidence={},
            study={},
        )
        assert proj.status == "blocked", subdir
        assert proj.facts["manuscript"]["draft_with_open_items"] is False, subdir
