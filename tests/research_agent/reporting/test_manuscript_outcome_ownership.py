"""Exercise the public verdict and strict-stop diagnostic with synthetic manuscripts."""

from hashlib import sha256
import json
from types import SimpleNamespace

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.reporting import readiness
from easyicu.research_agent.reporting.completion import blocked_article_preview_detail, completion_outcomes
from easyicu.research_agent.reporting.manuscript_draft_delivery import (
    EDITORIAL_DRAFT_SCHEMA_VERSION,
    persist_integrity_error,
    stop_for_integrity_codes,
)
from easyicu.research_agent.reporting.manuscript_state import BlockedBody, ManuscriptState, render_not_generated
from easyicu.research_agent.schema import (
    AnalysisPlan, AnalysisStep, CohortDescriptor, CritiqueReport, ResearchContext, ValidationFinding,
)
from easyicu.webserver.agent_pipeline_runs import _write_projection
from easyicu.webserver.run_record import RunGate
from tests.support.manuscript_delivery import record_synthetic_draft_render


def test_public_gate_distinguishes_an_editorial_draft_from_a_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(
        readiness, "assess_scientific_capability", lambda **kwargs: SimpleNamespace(
            capability_id=None, scientific_validator_available=True,
            claim_ceiling_allows_reportable=True, to_dict=dict,
        ),
    )
    question = "Describe the synthetic observation."
    context = ResearchContext(
        research_question=question, variables=[],
        cohort=CohortDescriptor(cohort_name="synthetic", database="synthetic", n_stays=100),
    )
    plan = AnalysisPlan(research_question=question, steps=[AnalysisStep(
        step_id="describe", intent=question, method="descriptive_summary",
        expected_outputs=["table:summary"], planned_analysis_role="primary",
    )])
    codes = ["MANUSCRIPT_REGISTERED_LABEL_REPLACED", "MANUSCRIPT_DISPLAY_LABEL_MISSING"]

    def project(run_dir, *, editorial, findings=()):
        run_dir.mkdir()
        evidence = EvidenceStore(run_dir)
        table = run_dir / "summary.csv"
        table.write_text("group,n\nobserved,100\n", encoding="utf-8")
        reference = evidence.register_file(
            kind="table", description="Synthetic observation counts", source_path=table,
            evidence_id="summary", produced_by_step="describe",
        )
        bound = run_dir / "manuscript_scaffold_bound.md"
        bound.write_text(
            f"# Synthetic report\n\n## Results\n\nThe observations are in the [summary]({reference.relative_path}).\n",
            encoding="utf-8",
        )
        receipt = run_dir / "manuscript_audit_repair.json"
        if editorial:
            receipt.write_text(json.dumps({
                "status": "delivered_with_open_items",
                "delivered_with_open_items": {
                    "schema_version": EDITORIAL_DRAFT_SCHEMA_VERSION,
                    "delivered": True,
                    "manuscript_outcome": "draft_with_open_items",
                    "delivered_bound_sha256": sha256(bound.read_bytes()).hexdigest(),
                    "items": [{"code": code, "section": "Results"} for code in codes],
                    "reason_codes": codes,
                    "open_item_count": len(codes),
                },
            }), encoding="utf-8")
            record_synthetic_draft_render(run_dir)
            critique = CritiqueReport(reviewer="Synthetic critic", status="needs_revision")
            (run_dir / "manuscript_critique.json").write_text(critique.model_dump_json(), encoding="utf-8")
            tex = run_dir / "manuscript_scaffold.tex"
            tex.write_text("Synthetic draft source.\n", encoding="utf-8")
            render_path = run_dir / "manuscript_pdf_receipt.json"
            render = json.loads(render_path.read_bytes())
            render["source"] = {"name": tex.name, "sha256": sha256(tex.read_bytes()).hexdigest()}
            render["pdf"]["name"] = "manuscript_scaffold.pdf"
            render["security"] = {
                "network_allowed": False, "shell_escape_allowed": False, "untrusted_input_mode": True,
            }
            render_path.write_text(json.dumps(render), encoding="utf-8")
        gates, _ = readiness.write_readiness_artifacts(
            context=context, plan=plan,
            per_step_records=[{"step_id": "describe", "status": "ok", "evidence_ids": [reference.evidence_id]}],
            findings=findings, evidence=evidence, run_dir=run_dir, manuscript_path=bound,
            stop_after_analysis=False,
        )
        wrapper = run_dir.parent / (run_dir.name + "_public")
        _write_projection(wrapper_dir=wrapper, study={"question": question}, provider={}, acquisition=None, run_dir=run_dir)
        payload = json.loads((wrapper / "quality_gate.json").read_bytes())["gate"]
        return gates, payload, receipt

    passed, public, _ = project(tmp_path / "passing", editorial=False)
    assert public["manuscript_outcome"]["status"] == "passed"
    assert passed["manuscript_ready"] is True

    draft, public, receipt = project(tmp_path / "editorial", editorial=True)
    owner = json.loads(receipt.read_bytes())["delivered_with_open_items"]
    assert public["manuscript_outcome"]["status"] == owner["manuscript_outcome"]
    assert public["manuscript_outcome"].get("reason_codes") == owner["reason_codes"]
    assert RunGate.from_payload(public).manuscript_outcome.status == owner["manuscript_outcome"]
    assert draft["manuscript_ready"] is False
    assert draft["publication_ready"] is False

    layout = ValidationFinding(
        validator="publication_figure_export", severity="error", message="Panel labels overlap.",
        detail={"reason": "svg_text_overlap_spacing"},
    )
    draft, public, _ = project(tmp_path / "editorial_with_layout", editorial=True, findings=[layout])
    assert any(item["code"] == layout.detail["reason"] for item in draft["manuscript_open_editorial_items"])
    assert public["manuscript_outcome"].get("reason_codes") == owner["reason_codes"]

    conflicting_axes = {**draft, "manuscript_ready": True, "evidence_complete": True, "missing_evidence_count": 1}
    assert completion_outcomes(conflicting_axes)["manuscript_outcome"]["status"] == "not_passed"


def test_strict_stop_checks_provenance_against_the_retained_body(tmp_path):
    blocked_body = BlockedBody("# Synthetic candidate\n\nAn unverified statement.\n", "bound")
    stop = stop_for_integrity_codes(["MANUSCRIPT_UNVERIFIED_EVIDENCE"], body=blocked_body)
    persist_integrity_error(stop, run_dir=tmp_path, evidence=None)
    marker = render_not_generated(
        ManuscriptState.blocked("strict_evidence_enforcement_failed"), "The audit blocked this manuscript.",
    )
    (tmp_path / "manuscript_scaffold_bound.md").write_text(marker, encoding="utf-8")

    def diagnose(digest):
        (tmp_path / "manuscript_provenance.json").write_text(json.dumps({
            "schema_version": "easyicu.manuscript-provenance/1", "manuscript_sha256": digest,
        }), encoding="utf-8")
        result = blocked_article_preview_detail(tmp_path, {"manuscript_generated": False})
        assert result["reason_code"] == "strict_evidence_enforcement_failed"
        return result

    unrelated = diagnose(sha256(b"Unrelated synthetic body.").hexdigest())
    assert unrelated.get("binding_failure", {}).get("reason_code") == "manuscript_provenance_digest_mismatch"
    withheld = diagnose(sha256(blocked_body.text.encode("utf-8")).hexdigest())
    assert "binding_failure" not in withheld
    assert withheld["provenance_describes_withheld_draft"] is True
    current = diagnose(sha256(marker.encode("utf-8")).hexdigest())
    assert "binding_failure" not in current
    assert "provenance_describes_withheld_draft" not in current

    integrity_stop = json.loads((tmp_path / "manuscript_audit_repair.json").read_bytes())["integrity_stop"]
    outcome = completion_outcomes({
        "execution_complete": True, "analysis_validated": True, "numeric_verified": True,
        "evidence_complete": True, "manuscript_ready": True, "manuscript_draft_with_open_items": True,
        "manuscript_integrity_stop": integrity_stop,
        "writer_stop": {
            "stage": "write", "reason_code": "writer_provider_failed", "provider_outcome": "timeout", "attempt_count": 1,
        },
    })["manuscript_outcome"]
    assert outcome["status"] == "not_passed"
    assert outcome["reason_code"] == "strict_evidence_enforcement_failed"
