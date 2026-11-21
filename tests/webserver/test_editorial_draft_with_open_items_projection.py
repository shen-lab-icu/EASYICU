"""Failing-first webserver, Copilot, file-guide and UI tests for draft_with_open_items (U17)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

from easyicu.webserver import agent_pipeline_runs, problem_bundle, run_record
from easyicu.webserver.pi_copilot.projections import project_job, project_run_outcome, project_run_row
from easyicu.webserver.pi_copilot.workflow import build_research_workflow_snapshot
from easyicu.webserver.run_file_guide import first_report_state, run_file_guide
from easyicu.webserver.scientific_readiness_projection import build_scientific_readiness_projection


def _write_editorial_draft_run_dir(run_dir: Path, *, critique_status: str = "needs_revision") -> str:
    run_dir.mkdir(parents=True, exist_ok=True)
    bound_text = (
        "# Synthetic Draft\n\n"
        "## Items for the researcher to complete\n\n"
        "- `MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY` (Results): Add a brief evidence-bound summary sentence beside the table or figure callout.\n"
    )
    bound_path = run_dir / "manuscript_scaffold_bound.md"
    bound_path.write_text(bound_text, encoding="utf-8")
    bound_sha = hashlib.sha256(bound_text.encode("utf-8")).hexdigest()

    tex_bytes = b"\\documentclass{article}\\begin{document}Draft\\end{document}\n"
    bib_bytes = b"@article{synth2025, title={Synthetic Reference}, author={Author, A.}, year={2025}}\n"
    pdf_bytes = b"%PDF-1.4\n% draft watermark\n%%EOF\n"
    (run_dir / "manuscript_scaffold.tex").write_bytes(tex_bytes)
    (run_dir / "manuscript_scaffold.bib").write_bytes(bib_bytes)
    (run_dir / "manuscript_scaffold.pdf").write_bytes(pdf_bytes)
    (run_dir / "manuscript_critique.json").write_text(
        json.dumps({"reviewer": "synthetic", "status": critique_status}),
        encoding="utf-8",
    )
    (run_dir / "manuscript_pdf_receipt.json").write_text(
        json.dumps(
            {
                "schema_version": "easyicu.manuscript_pdf_receipt.v1",
                "status": "rendered",
                "draft_watermark": True,
                "bound_manuscript_sha256": bound_sha,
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
    open_items = [
        {
            "code": "MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY",
            "section": "Results",
            "instruction": "Add a brief evidence-bound summary sentence beside the table or figure callout.",
        }
    ]
    (run_dir / "manuscript_audit_repair.json").write_text(
        json.dumps(
            {
                "schema_version": "easyicu.manuscript_audit_repair/1",
                "status": "delivered_with_open_items",
                "delivered_with_open_items": {
                    "schema_version": "easyicu.manuscript_editorial_draft/1",
                    "delivered": True,
                    "manuscript_outcome": "draft_with_open_items",
                    "open_item_count": 1,
                    "items": open_items,
                    "delivered_bound_sha256": bound_sha,
                },
            }
        ),
        encoding="utf-8",
    )
    gates = {
        "execution_complete": True,
        "analysis_validated": True,
        "evidence_complete": False,
        "numeric_verified": True,
        "manuscript_ready": False,
        "manuscript_generated": True,
        "publication_ready": False,
        "paper_authorized": False,
        "missing_evidence_count": 0,
        "evidence_error_count": 2,
        "numeric_error_count": 0,
        "analysis_error_count": 0,
        "manuscript_requested": True,
        "manuscript_draft_with_open_items": True,
        "manuscript_open_editorial_items": open_items,
        "manuscript_open_editorial_item_count": 1,
    }
    (run_dir / "run_status.json").write_text(
        json.dumps(
            {
                "schema_version": "easyicu.run_status/2",
                "status": "analysis_only",
                "analysis_outcome": {"status": "completed", "reason_code": None},
                "manuscript_outcome": {"status": "draft_with_open_items", "reason_code": None},
                "gates": gates,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "manifest.json").write_text(json.dumps({"readiness": gates}), encoding="utf-8")
    return bound_sha


def test_validated_documents_and_gate_preserve_draft_with_open_items_and_offer_pdf_bib(tmp_path):
    run_dir = tmp_path / "run_editorial"
    _write_editorial_draft_run_dir(run_dir, critique_status="needs_revision")

    axes = agent_pipeline_runs._readiness_axes(run_dir)
    assert axes["manuscript_draft_with_open_items"] is True
    assert axes["manuscript_open_editorial_item_count"] == 1
    assert axes["manuscript_ready"] is False

    gate = agent_pipeline_runs._gate_from_axes(axes, pending=False)
    assert gate["status"] == "analysis_only"
    assert gate["reason"] != "research_agent_pipeline_failed_closed"
    assert gate["manuscript_outcome"] == {"status": "draft_with_open_items", "reason_code": None}

    # RunGate.from_payload preserves draft_with_open_items when valid, rejects when forged.
    parsed = run_record.RunGate.from_payload(gate)
    assert parsed.manuscript_outcome.status == "draft_with_open_items"
    forged = dict(gate)
    forged["checks"] = [
        {**c, "passed": False} if c["id"] == "numeric_verified" else c
        for c in gate["checks"]
    ]
    assert run_record.RunGate.from_payload(forged).manuscript_outcome.status == "not_passed"

    # Receipt-bound PDF + .bib are delivered when critique is needs_revision, withheld when blocked.
    receipt, docs = agent_pipeline_runs._validated_manuscript_documents(run_dir)
    assert receipt is not None
    doc_names = {d["name"] for d in docs}
    assert {"manuscript_scaffold.pdf", "manuscript_scaffold.bib"} <= doc_names

    blocked_dir = tmp_path / "run_blocked"
    _write_editorial_draft_run_dir(blocked_dir, critique_status="blocked")
    blocked_receipt, blocked_docs = agent_pipeline_runs._validated_manuscript_documents(blocked_dir)
    assert blocked_receipt is None and blocked_docs == []

    # File guide offers PDF as Report draft (PDF) and .bib in manuscript/.
    assert first_report_state(doc_names, gate_checks=gate["checks"]) == "draft"
    guide = {entry.name: entry for entry in run_file_guide(doc_names, gate_checks=gate["checks"])}
    assert guide["manuscript_scaffold.pdf"].folder == "manuscript"
    assert guide["manuscript_scaffold.pdf"].title_en == "Report draft (PDF)"
    assert guide["manuscript_scaffold.bib"].folder == "manuscript"


def test_scientific_readiness_projection_reports_researcher_to_complete_count(tmp_path):
    run_dir = tmp_path / "run_readiness"
    _write_editorial_draft_run_dir(run_dir)
    (run_dir / "reporting_checklist_strobe.json").write_text(
        json.dumps(
            {
                "items": [
                    {"item_id": "1a", "status": "addressed"},
                    {"item_id": "22", "status": "researcher_to_complete", "section": "Funding", "action_required": "Confirm funding."},
                ]
            }
        ),
        encoding="utf-8",
    )
    axes = agent_pipeline_runs._readiness_axes(run_dir)
    proj = build_scientific_readiness_projection(
        run_id="run_readiness",
        run_dir=run_dir,
        axes=axes,
        literature_evidence={},
        study={},
    )
    assert proj.status == "analysis_only"
    assert proj.publication_ready is False
    assert proj.paper_authorized is False
    ms = proj.facts["manuscript"]
    assert ms["evidence_bound_draft_generated"] is False
    assert ms["draft_with_open_items"] is True
    assert ms["reporting_checklist"]["n_researcher_to_complete"] == 1
    assert ms["draft_researcher_to_complete"]["n_items"] == 1
    assert ms["n_researcher_to_complete"] == 2
    codes = {f.code for f in proj.findings}
    assert "MANUSCRIPT_DRAFT_RESEARCHER_TO_COMPLETE" in codes
    assert "PAPER_AUTHORITY_NOT_GRANTED" in codes


def test_copilot_projections_workflow_and_problem_bundle_handle_draft_with_open_items(tmp_path):
    sha = "a" * 64
    gate = {
        "status": "analysis_only",
        "reason": "research_agent_pipeline_complete_human_interpretation_required",
        "reportable": False,
        "analysis_outcome": {"status": "completed", "reason_code": None},
        "manuscript_outcome": {"status": "draft_with_open_items", "reason_code": None},
        "checks": [
            {"id": "execution_complete", "passed": True},
            {"id": "analysis_validated", "passed": True},
            {"id": "evidence_complete", "passed": False},
            {"id": "numeric_verified", "passed": True},
            {"id": "manuscript_ready", "passed": False},
            {"id": "publication_ready", "passed": False},
            {"id": "paper_authorized", "passed": False},
        ],
    }
    artifacts = [
        {"name": "evidence_ledger.json", "sha256": sha, "bytes": 120},
        {"name": "manuscript_draft.json", "sha256": sha, "bytes": 320},
        {"name": "manuscript_provenance.json", "sha256": sha, "bytes": 420},
        {"name": "manuscript_scaffold.pdf", "sha256": sha, "bytes": 1024},
        {"name": "manuscript_scaffold.bib", "sha256": sha, "bytes": 128},
        {"name": "result_tables.json", "sha256": sha, "bytes": 256},
    ]
    projected_job = project_job(
        {
            "id": "job_1",
            "kind": "agent-run",
            "status": "completed",
            "result": {"run_id": "run_editorial", "gate": gate, "artifacts": artifacts},
        }
    )
    assert projected_job["manuscript_outcome"] == {"status": "draft_with_open_items", "reason_code": None}
    assert projected_job["manuscript_ready"] is False
    ref_names = {r["artifact"] for r in projected_job["artifact_refs"]}
    assert {"manuscript_scaffold.pdf", "manuscript_scaffold.bib"} <= ref_names

    outcome_proj = project_run_outcome(
        {"ok": True, "run_id": "run_editorial", "gate": gate, "artifacts": artifacts}
    )
    assert outcome_proj["manuscript_outcome"] == {"status": "draft_with_open_items", "reason_code": None}
    assert outcome_proj["manuscript_ready"] is False

    run_row_proj = project_run_row(
        {
            "run_id": "run_editorial",
            "gate_status": "analysis_only",
            "run_status": "completed",
            "analysis_outcome": gate["analysis_outcome"],
            "manuscript_outcome": gate["manuscript_outcome"],
        }
    )
    assert run_row_proj["manuscript_outcome"] == {"status": "draft_with_open_items", "reason_code": None}

    workflow = build_research_workflow_snapshot(
        study={"id": "study_1", "question": "Synthetic question?"},
        active_export_present=True,
        active_job=None,
        latest_run={
            "run_id": "run_editorial",
            "run_type": "full",
            "engine": "easyicu.research_agent.pipeline",
            "run_status": "completed",
            "gate_status": "analysis_only",
            "gate_reason": gate["reason"],
            "gate_checks": {c["id"]: c["passed"] for c in gate["checks"]},
            "analysis_outcome": gate["analysis_outcome"],
            "manuscript_outcome": gate["manuscript_outcome"],
            "artifact_names": [a["name"] for a in artifacts] + ["source_run_manifest.json", "agent_plan.json"],
        },
    )
    manuscript_stage = next(stage for stage in workflow.stages if stage.id == "manuscript")
    assert manuscript_stage.status == "review_required"
    assert manuscript_stage.reason_code == "manuscript_draft_with_open_items"

    # problem_bundle preserves closed draft_with_open_items state rather than mapping to unknown.
    wrapper_dir = tmp_path / "wrapper"
    wrapper_dir.mkdir()
    (wrapper_dir / "source_run_manifest.json").write_text(
        json.dumps({"status": "draft_with_open_items"}),
        encoding="utf-8",
    )
    state, _basis, _events = problem_bundle._run_diagnostics(wrapper_dir, "unknown")
    assert state == "draft_with_open_items"


def test_copilot_ui_run_outcome_card_offers_pdf_bib_for_draft_with_open_items():
    repo_root = Path(__file__).resolve().parents[2]
    outcome_js = repo_root / "src/easyicu/webserver/static/js/screens-guided-pi-run-outcome.js"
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
const sha = 'a'.repeat(64);
const widget = declared.runOutcome.create({{
  tr: (en) => en,
  esc: (s) => String(s ?? ''),
  iconHtml: () => '',
  resourceButton: (res, label) => `<button data-art="${{res.artifact}}">${{label}}</button>`,
  api: () => ({{ piCopilotResearchDocumentUrl: () => '/doc', piCopilotResearchArtifactDownloadUrl: () => '/art' }}),
  projectId: () => 'proj_1',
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
  run_id: 'run_editorial',
  analysis_results_available: true,
  execution_complete: true,
  analysis_validated: true,
  numeric_verified: true,
  evidence_complete: false,
  manuscript_ready: false,
  report_revision_ready: false,
  manuscript_outcome: {{ status: 'draft_with_open_items', reason_code: null }},
  artifact_refs: [
    {{ run_id: 'run_editorial', artifact: 'evidence_ledger.json', sha256: sha }},
    {{ run_id: 'run_editorial', artifact: 'result_tables.json', sha256: sha }},
    {{ run_id: 'run_editorial', artifact: 'manuscript_scaffold.pdf', sha256: sha }},
    {{ run_id: 'run_editorial', artifact: 'manuscript_scaffold.bib', sha256: sha }},
    {{ run_id: 'run_editorial', artifact: 'manuscript_provenance.json', sha256: sha }},
  ],
}};
const workflow = {{ stages: [{{ id: 'analysis', status: 'complete' }}, {{ id: 'manuscript', status: 'review_required' }}], current_stage: 'manuscript' }};
const col = widget.collection(latestRun, workflow).map(r => r.artifact);
const html = widget.render(latestRun, workflow);
console.log(JSON.stringify({{ col, html }}));
"""
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)
    assert "manuscript_scaffold.pdf" in data["col"]
    assert "manuscript_scaffold.bib" in data["col"]
    assert "article_report.json" in data["col"]
    assert 'data-manuscript-outcome="draft_with_open_items"' in data["html"]
    assert 'data-manuscript-outcome="not_passed"' not in data["html"]
    assert 'data-art="manuscript_scaffold.pdf"' in data["html"]
    assert 'data-art="manuscript_provenance.json"' in data["html"]
