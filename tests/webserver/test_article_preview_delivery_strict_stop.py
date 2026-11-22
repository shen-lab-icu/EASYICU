"""Host delivery uses the final manuscript after a strict Writer stop."""

import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.contracts.product_files import (
    HOST_DELIVERY_RECEIPT,
    PlanDeliverables,
    host_delivery_owners,
    verified_host_deliveries,
)
from easyicu.research_agent.pipeline import _pipeline_run___write_invoker
from easyicu.research_agent.reporting import pdf_render, write_phase
from easyicu.research_agent.reporting.completion import apply_host_delivery_completion, completion_outcomes
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, CritiqueReport
from easyicu.webserver import agent_pipeline_runs


def _plan(*kinds):
    return AnalysisPlan(
        research_question="Summarize the synthetic observation.",
        steps=[AnalysisStep(step_id=kind, intent="Deliver the report", host_delivery_kind=kind) for kind in kinds],
        deliverables=PlanDeliverables(requested=kinds, confirmed=True, source="user_edit"),
    )


def _project_delivery(run_dir, plan, axes, *, receipt=None, documents=None):
    payload = plan.model_dump(mode="json")
    gate = agent_pipeline_runs._gate_from_axes(axes, pending=False)
    failures = agent_pipeline_runs._check_host_manuscript_delivery(
        run_dir=run_dir,
        plan=payload,
        owners=host_delivery_owners(payload),
        axes=axes,
        gate=gate,
        manuscript_text=(run_dir / "manuscript_scaffold_bound.md").read_text(encoding="utf-8"),
        provenance=agent_pipeline_runs._manuscript_provenance_projection(run_dir),
        documents=documents if documents is not None else [],
        pdf_receipt=receipt,
    )
    return gate, failures


def test_strict_writer_stop_records_stale_provenance_without_delivering_candidate(tmp_path):
    plan = _plan("article_preview")
    bound_path = tmp_path / "manuscript_scaffold_bound.md"
    findings = []

    def reject_candidate(**_kwargs):
        candidate = "# Synthetic report\n\nA candidate summary awaiting audit.\n"
        bound_path.write_text(candidate, encoding="utf-8")
        write_phase._persist_manuscript_provenance_artifact(
            bound=candidate,
            numeric_binding_map={},
            run_dir=tmp_path,
            evidence=EvidenceStore(tmp_path),
            findings=findings,
            plan=plan,
        )
        raise write_phase.EvidenceEnforcementError("Synthetic audit rejected the candidate.")

    _pipeline_run___write_invoker(
        SimpleNamespace(findings=findings), SimpleNamespace(plan=plan),
        _emit_progress=lambda *args, **kwargs: None, force_writer_probe=False,
        manuscript_authors=None, manuscript_title=None, run_dir=tmp_path, run_id=tmp_path.name,
        run_language="en", self=SimpleNamespace(_run_write_phase=reject_candidate),
        stop_after_analysis=False,
    )
    receipt_path = tmp_path / HOST_DELIVERY_RECEIPT
    assert not receipt_path.exists()
    assert agent_pipeline_runs._manuscript_provenance_projection(tmp_path) == {}
    axes = {
        "execution_complete": True, "analysis_validated": True, "manuscript_requested": True,
        "manuscript_generated": False, "evidence_complete": False, "numeric_verified": False,
    }
    expected = {
        "reason_code": "strict_evidence_enforcement_failed",
        "document": "manuscript_scaffold_bound.md",
        "field": "manuscript_state.reason_code",
        "binding_failure": {
            "reason_code": "manuscript_provenance_digest_mismatch",
            "document": "manuscript_provenance.json",
            "field": "manuscript_sha256",
        },
    }
    # A stored run predating failure receipts must project the same result.
    gate, failures = _project_delivery(tmp_path, plan, axes)
    assert gate["manuscript_detail"] == expected
    assert failures == {"article_preview"}

    apply_host_delivery_completion(axes, plan=plan, run_dir=tmp_path)
    receipt = json.loads(receipt_path.read_bytes())
    assert receipt["failures"] == {"article_preview": expected}
    assert receipt["deliveries"] == {}
    payload = plan.model_dump(mode="json")
    assert verified_host_deliveries(
        tmp_path,
        run_id=tmp_path.name,
        plan_sha256=canonical_sha256(payload),
        owners=host_delivery_owners(payload),
    ) == {}
    outcomes = completion_outcomes(axes)
    assert outcomes["analysis_outcome"]["status"] == "completed"
    assert outcomes["manuscript_outcome"] == {"status": "not_passed", "reason_code": expected["reason_code"]}
    gate, failures = _project_delivery(tmp_path, plan, axes)
    assert gate["manuscript_detail"] == expected
    assert gate["manuscript_outcome"] == outcomes["manuscript_outcome"]
    assert failures == {"article_preview"}


def test_appendix_disappearing_during_read_preserves_verified_preview_and_pdf(tmp_path, monkeypatch):
    plan = _plan("article_preview", "manuscript_pdf")
    bound = "# Synthetic report\n\nA bound summary of the observation.\n"
    bound_path = tmp_path / "manuscript_scaffold_bound.md"
    bound_path.write_text(bound, encoding="utf-8")
    write_phase._persist_manuscript_provenance_artifact(
        bound=bound,
        numeric_binding_map={},
        run_dir=tmp_path,
        evidence=EvidenceStore(tmp_path),
        findings=[],
        plan=plan,
    )
    (tmp_path / "manuscript_critique.json").write_text(
        CritiqueReport(status="pass", reviewer="synthetic").model_dump_json(), encoding="utf-8",
    )
    tex_path = tmp_path / "manuscript_scaffold.tex"
    tex_path.write_text("Synthetic LaTeX", encoding="utf-8")
    pdf_path = tmp_path / "manuscript_scaffold.pdf"
    pdf_path.write_bytes(b"%PDF synthetic")
    appendix = tmp_path / "manuscript_audit_appendix.md"
    appendix_text = "Synthetic audit appendix"
    appendix.write_text(appendix_text, encoding="utf-8")
    receipt_path = pdf_render._write_receipt(
        output_dir=tmp_path, tex_path=tex_path, bib_path=None,
        pdf_path=pdf_path, engine="synthetic", draft_watermark=True,
    )
    write_phase._bind_pdf_receipt_to_bound_manuscript(
        receipt_path=receipt_path, bound_path=bound_path, bound=bound, run_dir=tmp_path,
    )
    write_phase._record_host_deliveries(
        plan=plan, run_dir=tmp_path, bound=bound, published={pdf_path.name, receipt_path.name},
    )

    def assert_delivery_without_appendix():
        receipt, documents = agent_pipeline_runs._validated_manuscript_documents(tmp_path)
        assert {entry["name"] for entry in documents} == {pdf_path.name, tex_path.name}
        gate, failures = _project_delivery(
            tmp_path, plan, {"execution_complete": True, "analysis_validated": True},
            receipt=receipt, documents=documents,
        )
        assert not failures
        assert all(step["status"] == "verified" for step in gate["host_delivery_steps"])

    appendix.write_text("Changed appendix", encoding="utf-8")
    assert_delivery_without_appendix()
    appendix.unlink()
    assert_delivery_without_appendix()
    appendix.write_text(appendix_text, encoding="utf-8")

    original_read = type(appendix).read_bytes

    def remove_appendix_before_read(path):
        if path == appendix:
            path.unlink()
        return original_read(path)

    monkeypatch.setattr(type(appendix), "read_bytes", remove_appendix_before_read)
    assert_delivery_without_appendix()
