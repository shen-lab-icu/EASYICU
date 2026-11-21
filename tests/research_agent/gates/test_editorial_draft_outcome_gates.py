"""Failing-first gate and completion-axis tests for draft_with_open_items (U17)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from easyicu.research_agent.reporting.completion import (
    ManuscriptOutcome,
    RunCompletionDecision,
    RunCompletionFacts,
    completion_outcomes,
)
from easyicu.research_agent.reporting.manuscript_draft_delivery import (
    EDITORIAL_DRAFT_OUTCOME_STATUS,
    EDITORIAL_DRAFT_RECEIPT_STATUS,
    EDITORIAL_DRAFT_SCHEMA_VERSION,
    readiness_editorial_draft_state,
)
from easyicu.research_agent.schema import ValidationFinding


def _base_axes(**overrides):
    axes = {
        "execution_complete": True,
        "analysis_validated": True,
        "evidence_complete": False,
        "numeric_verified": True,
        "manuscript_ready": False,
        "publication_ready": False,
        "paper_authorized": False,
        "missing_evidence_count": 0,
        "evidence_error_count": 2,
        "manuscript_requested": True,
        "manuscript_draft_with_open_items": True,
    }
    axes.update(overrides)
    return axes


def test_completion_outcomes_emits_draft_with_open_items_while_keeping_manuscript_ready_false():
    outcome = ManuscriptOutcome(status=EDITORIAL_DRAFT_OUTCOME_STATUS)
    assert outcome.status == "draft_with_open_items"
    assert outcome.reason_code is None

    projected = completion_outcomes(_base_axes())
    assert projected["analysis_outcome"] == {"status": "completed", "reason_code": None}
    assert projected["manuscript_outcome"] == {"status": "draft_with_open_items", "reason_code": None}

    # RunCompletionDecision still keeps manuscript_ready, publication_ready, paper_authorized False.
    decision = RunCompletionDecision(
        facts=RunCompletionFacts(
            execution_complete=True,
            evidence_complete=False,
            numeric_verified=True,
            analysis_validated=True,
            publication_figure_bundle_ready=True,
            publication_provenance_ready=True,
            display_suite_complete=True,
            article_contract_complete=True,
            article_figure_strategy_complete=True,
            scientific_maturity_article_grade=True,
            plan_truncated=False,
            replan_budget_exhausted=False,
            administrative_metadata_verified=True,
        ),
        execution_paper_eligible=True,
        plan_authority_verified=True,
        plan_authority_sha256="a" * 64,
    )
    assert decision.manuscript_ready is False
    assert decision.publication_ready is False
    assert decision.paper_authorized is False
    assert decision.status == "analysis_only"


def test_completion_outcomes_never_emits_draft_with_open_items_on_integrity_or_host_failure():
    # Numeric unverified -> not_passed
    bad_num = completion_outcomes(_base_axes(numeric_verified=False))
    assert bad_num["manuscript_outcome"]["status"] == "not_passed"
    bad_num_only = completion_outcomes(_base_axes(evidence_complete=True, numeric_verified=False))
    assert bad_num_only["manuscript_outcome"] == {
        "status": "not_passed",
        "reason_code": "numeric_verified_not_satisfied",
    }

    # Missing evidence -> not_passed
    bad_ev = completion_outcomes(_base_axes(missing_evidence_count=1))
    assert bad_ev["manuscript_outcome"]["status"] == "not_passed"

    # Host delivery failure -> not_passed with host failure reason
    bad_delivery = completion_outcomes(
        _base_axes(host_delivery_failure="research_pipeline_manuscript_pdf_delivery_unverified")
    )
    assert bad_delivery["manuscript_outcome"] == {
        "status": "not_passed",
        "reason_code": "research_pipeline_manuscript_pdf_delivery_unverified",
    }

    # Analysis blocked -> not_passed
    bad_analysis = completion_outcomes(_base_axes(analysis_validated=False))
    assert bad_analysis["analysis_outcome"]["status"] == "blocked"
    assert bad_analysis["manuscript_outcome"]["status"] == "not_passed"


def _write_receipt_fixture(run_dir: Path, bound_text: str, *, critique_status="needs_revision", items=None, quality_findings=None):
    digest = hashlib.sha256(bound_text.encode("utf-8")).hexdigest()
    receipt = {
        "schema_version": "easyicu.manuscript_audit_repair/1",
        "status": EDITORIAL_DRAFT_RECEIPT_STATUS,
        "delivered_with_open_items": {
            "schema_version": EDITORIAL_DRAFT_SCHEMA_VERSION,
            "delivered": True,
            "manuscript_outcome": EDITORIAL_DRAFT_OUTCOME_STATUS,
            "open_item_count": len(items or []),
            "items": list(items or []),
            "delivered_bound_sha256": digest,
        },
    }
    (run_dir / "manuscript_audit_repair.json").write_text(json.dumps(receipt), encoding="utf-8")
    (run_dir / "manuscript_critique.json").write_text(
        json.dumps({"reviewer": "synthetic", "status": critique_status}),
        encoding="utf-8",
    )
    (run_dir / "manuscript_quality_audit.json").write_text(
        json.dumps(
            {
                "status": "changes_required",
                "findings": list(quality_findings or []),
            }
        ),
        encoding="utf-8",
    )


def test_readiness_editorial_draft_state_enforces_digest_and_integrity_checks(tmp_path):
    bound = "# Title\n\n## Items for the researcher to complete\n\n- `MANUSCRIPT_REPEATED_SENTENCE` (Discussion): Remove or rephrase.\n"
    items = [
        {
            "code": "MANUSCRIPT_REPEATED_SENTENCE",
            "section": "Discussion",
            "instruction": "Remove or rephrase the duplicated sentence across sections.",
        }
    ]
    quality_findings = [
        {
            "code": "MANUSCRIPT_REPEATED_SENTENCE",
            "severity": "error",
            "section": "Discussion",
            "message": "Repeated sentence.",
            "excerpts": ["Repeated observational note without numbers."],
        }
    ]
    _write_receipt_fixture(tmp_path, bound, items=items, quality_findings=quality_findings)

    active = [
        ValidationFinding(validator="manuscript_quality", severity="error", message="Editorial finding."),
        ValidationFinding(validator="critic_agent", severity="error", message="CriticAgent marked manuscript as needs_revision"),
    ]
    clean = readiness_editorial_draft_state(
        run_dir=tmp_path,
        manuscript_text=bound,
        active_findings=active,
        execution_complete=True,
        analysis_validated=True,
        plan_truncated=False,
        manuscript_generated=True,
        numeric_verified=True,
        missing_evidence_count=0,
        manuscript_ready=False,
        stop_after_analysis=False,
        writer_probe_mode=False,
        force_diagnostic_only=False,
    )
    assert clean["manuscript_draft_with_open_items"] is True
    assert clean["manuscript_open_editorial_item_count"] == 1

    # Tampered bound manuscript digest -> fails closed.
    tampered = readiness_editorial_draft_state(
        run_dir=tmp_path,
        manuscript_text=bound + "\nExtra tampered prose.\n",
        active_findings=active,
        execution_complete=True,
        analysis_validated=True,
        plan_truncated=False,
        manuscript_generated=True,
        numeric_verified=True,
        missing_evidence_count=0,
        manuscript_ready=False,
        stop_after_analysis=False,
        writer_probe_mode=False,
        force_diagnostic_only=False,
    )
    assert tampered["manuscript_draft_with_open_items"] is False

    # Active integrity validator error -> fails closed.
    with_integrity = readiness_editorial_draft_state(
        run_dir=tmp_path,
        manuscript_text=bound,
        active_findings=[
            *active,
            ValidationFinding(validator="evidence_bound_writer", severity="error", message="Evidence check failed."),
        ],
        execution_complete=True,
        analysis_validated=True,
        plan_truncated=False,
        manuscript_generated=True,
        numeric_verified=True,
        missing_evidence_count=0,
        manuscript_ready=False,
        stop_after_analysis=False,
        writer_probe_mode=False,
        force_diagnostic_only=False,
    )
    assert with_integrity["manuscript_draft_with_open_items"] is False

    # Integrity finding hidden inside manuscript_quality_audit.json -> fails closed.
    _write_receipt_fixture(
        tmp_path,
        bound,
        items=items,
        quality_findings=[
            *quality_findings,
            {
                "code": "MANUSCRIPT_ADJUSTMENT_SET_CONFLICT",
                "severity": "error",
                "section": "Methods/Results",
                "message": "Adjustment set conflict.",
                "excerpts": [],
            },
        ],
    )
    hidden_integrity = readiness_editorial_draft_state(
        run_dir=tmp_path,
        manuscript_text=bound,
        active_findings=active,
        execution_complete=True,
        analysis_validated=True,
        plan_truncated=False,
        manuscript_generated=True,
        numeric_verified=True,
        missing_evidence_count=0,
        manuscript_ready=False,
        stop_after_analysis=False,
        writer_probe_mode=False,
        force_diagnostic_only=False,
    )
    assert hidden_integrity["manuscript_draft_with_open_items"] is False
