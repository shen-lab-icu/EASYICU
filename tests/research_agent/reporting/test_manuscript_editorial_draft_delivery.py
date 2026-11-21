"""Failing-first end-to-end tests for editorial-only manuscript draft delivery (U17)."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementError,
    EvidenceEnforcementMode,
    EvidenceStore,
)
from easyicu.research_agent.literature import (
    CitationRecord,
    LiteratureBundle,
    LiteratureScreeningDecision,
)
from easyicu.research_agent.reporting import manuscript_quality, write_phase
from easyicu.research_agent.reporting.administrative_authority import (
    render_manuscript_administrative_sections,
)
from easyicu.research_agent.reporting.manuscript_audit_repair import (
    run_manuscript_audit_repair,
)
from easyicu.research_agent.reporting.manuscript_draft_delivery import (
    OPEN_ITEMS_APPENDIX_HEADING,
)
from easyicu.research_agent.reporting.manuscript_sections import (
    ManuscriptSectionContractError,
)
from easyicu.research_agent.reporting.readiness import write_readiness_artifacts
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CritiqueReport,
    ResearchContext,
    ValidationFinding,
)


def _synthetic_scaffold() -> str:
    body = """# Synthetic widget evaluation in a retrospective study

**Keywords:** synthetic study, widget score, evaluation, retrospective analysis

## Abstract

**Background:** Widget score evaluation requires transparent reporting in retrospective analyses.

**Methods:** We performed a retrospective evaluation using registered artifacts {evidence:metric_summary}.

**Results:** The cohort comprised 240 ICU stays {evidence:metric_summary}.

**Conclusions:** This study describes baseline characteristics.

## Introduction

Transparent reporting of synthetic metrics supports reproducible statistical interpretation [@synth_2025].

## Methods

### Study design and cohort
We conducted a retrospective analysis [@synth_2025] {evidence:metric_summary}.

### Variables
The predictor was the synthetic widget score and the outcome was synthetic event status {evidence:metric_summary}.

### Statistical analysis
The adjustment set comprised baseline age and baseline sex {evidence:metric_summary}.

### Software and reproducibility
Analyses ran using versioned host scripts and registered evidence artifacts {evidence:metric_summary}.

## Results

### Cohort characteristics
The cohort comprised 240 ICU stays {evidence:metric_summary}.

### Model performance
The AUROC was 0.78 {evidence:metric_summary}.

### Secondary analyses
The outcome count was 36 {evidence:metric_summary}.

## Discussion

Interpretation is limited to the studied population [@synth_2025].

## Limitations

Independent validation will require a separate sample.

## Conclusion

The prespecified analysis was performed.
"""
    return body + "\n" + render_manuscript_administrative_sections(None)


def _build_synthetic_run(tmp_path: Path):
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    summary = {
        "cohort_n": 240,
        "events": 36,
        "auroc": 0.78,
    }
    store.register_json(
        kind="statistic",
        description="Synthetic discrimination summary",
        payload=summary,
        filename="metric_summary.json",
        evidence_id="metric_summary",
        produced_by_step="step_primary",
    )
    store.register_step_summary_numerics(
        step_id="step_primary",
        evidence_id="metric_summary",
        summary=summary,
    )
    records = [
        {
            "step_id": "step_primary",
            "status": "ok",
            "step_summary": summary,
            "step_summary_evidence_id": "metric_summary",
            "evidence_ids": ["metric_summary"],
        }
    ]
    context = ResearchContext.model_validate(
        {
            "research_question": "How well does the synthetic widget score discriminate the synthetic event?",
            "cohort": {
                "cohort_name": "synthetic_ward",
                "database": "synthetic",
                "n_stays": 240,
            },
            "primary_exposure": "widget_score",
            "target_outcome": "synthetic_event",
            "variables": [
                {"name": "widget_score", "dtype": "float", "description": "synthetic widget score"},
                {"name": "synthetic_event", "dtype": "bool", "description": "synthetic event"},
            ],
        }
    )
    plan = AnalysisPlan(
        research_question=context.research_question,
        analysis_type="prediction_model",
        steps=[
            AnalysisStep(
                step_id="step_primary",
                intent="Evaluate synthetic widget score discrimination for the synthetic event.",
                planned_analysis_role="primary",
                scientific_action_id="prediction.discrimination_calibration",
                expected_outputs=["table:prediction_scores", "table:model_performance"],
                inputs=["widget_score", "synthetic_event", "cohort:analysis_cohort"],
            )
        ],
    )
    literature = LiteratureBundle(
        research_question=context.research_question,
        citations=[
            CitationRecord(
                key="synth_2025",
                title="Synthetic observational evaluation methods",
                authors=["Synthetic, A."],
                year="2025",
                venue="Journal of Synthetic Methods",
                doi="10.1000/synthetic.2025",
            )
        ],
        screening_decisions=[
            LiteratureScreeningDecision(
                citation_key="synth_2025",
                source="synthetic_search",
                disposition="include",
                evidence_role="related_context",
                rationale="Synthetic methodological reference.",
            )
        ],
    )
    return store, records, context, plan, literature


def _exercise_repair(
    tmp_path: Path,
    *,
    initial_scaffold: str,
    repair_scaffold_fn,
    extra_quality_findings=(),
    monkeypatch=None,
    pipeline_pdf_stub=False,
):
    from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer

    store, records, context, plan, literature = _build_synthetic_run(tmp_path)
    if monkeypatch is not None:
        monkeypatch.setattr(
            RegisteredOutputEnvelopeConsumer,
            "authoritative_writer_records",
            lambda self, recs, **kwargs: recs,
        )
    if extra_quality_findings and monkeypatch is not None:
        real_audit = manuscript_quality.audit_manuscript_quality

        def patched_audit(*args, **kwargs):
            audit = real_audit(*args, **kwargs)
            findings = (*audit.findings, *extra_quality_findings)
            status = "changes_required" if any(f.severity == "error" for f in findings) else "pass"
            return replace(audit, status=status, findings=findings)

        monkeypatch.setattr(manuscript_quality, "audit_manuscript_quality", patched_audit)
        monkeypatch.setattr(write_phase, "audit_manuscript_quality", patched_audit)

    findings: list[ValidationFinding] = []
    pipeline = SimpleNamespace(
        _evidence_enforcement_mode=EvidenceEnforcementMode.STRICT,
        _enable_latex=True,
        _enable_pdf_render=True,
        _latex_draft_watermark=False,
        _latex_venue_template="generic",
        _enable_causal_audit=False,
        _enable_reporting_checklist=False,
        _enable_reviewer_round=False,
        _reporting_checklist_names=(),
        _benchmark_task_kind=None,
        _user_extension_activation=SimpleNamespace(
            receipt={"activation_sha256": "a" * 64, "skills": [], "mcp_servers": []}
        ),
    )
    critique_pass = CritiqueReport(reviewer="synthetic", status="pass")

    def draft(section_repair):
        scaffold = initial_scaffold if section_repair is None else repair_scaffold_fn(section_repair)
        return write_phase._DraftStageResult(
            current_verified_evidence_records=store.current_verified_records(records),
            current_evidence_names=("metric_summary",),
            manuscript_packet=None,
            writer_error_message=None,
            scaffold=scaffold,
        )

    def bind(item):
        return write_phase._bind_and_review_manuscript(
            pipeline,
            critic=SimpleNamespace(review_manuscript=lambda **_: critique_pass),
            evidence=store,
            findings=findings,
            literature=literature,
            per_step_records=records,
            current_evidence_names=item.current_evidence_names,
            scaffold=item.scaffold,
            writer_error_message=item.writer_error_message,
            writer_probe_mode=False,
            writer_probe_failed_steps=(),
            run_dir=tmp_path,
            reader_display_labels={},
            manuscript_language="en",
            context=context,
            plan=plan,
            reader_tables=(),
        )

    from easyicu.research_agent.reporting.manuscript_audit_repair import REPAIRABLE_MANUSCRIPT_CODES
    from easyicu.research_agent.reporting.manuscript_sections import quality_repair_section_errors

    def section_errors(_draft, binding):
        return quality_repair_section_errors(
            binding.bound,
            analysis_plan=plan,
            repairable_warning_codes=REPAIRABLE_MANUSCRIPT_CODES,
            expected_primary_result_facts=binding.primary_result_facts,
            expected_display_labels=(),
            reader_display_labels={},
            expected_baseline_mentions={},
        )

    if monkeypatch is not None:
        monkeypatch.setattr(write_phase, "_draft_manuscript", lambda *_a, section_repair=None, **_kw: draft(section_repair))
    if pipeline_pdf_stub and monkeypatch is not None:
        pdf_calls: list[dict] = []

        def fake_render_pdf(*, tex_path, bib_path, output_dir, draft_watermark=False, **_kwargs):
            pdf_calls.append({"tex_path": tex_path, "bib_path": bib_path, "draft_watermark": draft_watermark})
            pdf_path = Path(output_dir) / "manuscript_scaffold.pdf"
            pdf_bytes = b"%PDF-1.4\n% synthetic watermarked draft\n%%EOF\n"
            pdf_path.write_bytes(pdf_bytes)
            receipt_path = Path(output_dir) / "manuscript_pdf_receipt.json"
            receipt_payload = {
                "schema_version": "easyicu.manuscript_pdf_receipt.v1",
                "status": "rendered",
                "engine": "synthetic-pdflatex",
                "draft_watermark": bool(draft_watermark),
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
                    "sha256": hashlib.sha256(Path(tex_path).read_bytes()).hexdigest(),
                    "bytes": Path(tex_path).stat().st_size,
                },
            }
            if bib_path and Path(bib_path).exists():
                bib_bytes = Path(bib_path).read_bytes()
                receipt_payload["bibliography"] = {
                    "name": "manuscript_scaffold.bib",
                    "sha256": hashlib.sha256(bib_bytes).hexdigest(),
                    "bytes": len(bib_bytes),
                }
            receipt_path.write_text(json.dumps(receipt_payload, indent=2), encoding="utf-8")
            return SimpleNamespace(
                success=True,
                pdf_path=pdf_path,
                receipt_path=receipt_path,
                engine="synthetic-pdflatex",
                notes=[],
            )

        monkeypatch.setattr(write_phase, "render_pdf_for_run", fake_render_pdf)
        monkeypatch.setattr(write_phase, "_activate_publication_figure", lambda *a, **k: None)
        monkeypatch.setattr(write_phase, "_activate_publication_inputs", lambda *a, **k: literature)
        monkeypatch.setattr(write_phase, "_write_reproducibility_artifacts", lambda *a, **k: None)
        monkeypatch.setattr(
            write_phase,
            "execution_gate_status",
            lambda **k: {"execution_complete": True, "step_scientific_requirements_complete": True},
        )
        return pipeline, store, records, context, plan, findings, pdf_calls

    return store, records, context, plan, findings, draft, bind, section_errors


def test_editorial_only_exhausted_audit_delivers_watermarked_draft_with_open_items(tmp_path, monkeypatch):
    """Scenario (a) & (e): editorial-only findings + clean numerics -> draft delivered with bounded appendix."""
    editorial_scaffold = _synthetic_scaffold().replace(
        "### Model performance\nThe AUROC was 0.78 {evidence:metric_summary}.",
        "### Model performance\nSee Figure 1 {evidence:metric_summary}.",
    ).replace(
        "The prespecified analysis was performed.",
        "Independent validation is required.",
    )
    pipeline, store, records, context, plan, findings, pdf_calls = _exercise_repair(
        tmp_path,
        initial_scaffold=editorial_scaffold,
        repair_scaffold_fn=lambda _req: editorial_scaffold,
        monkeypatch=monkeypatch,
        pipeline_pdf_stub=True,
    )
    result = write_phase.run_write_phase(
        pipeline,
        plan_result=SimpleNamespace(
            context=context,
            agent_context=context,
            evidence=store,
            findings=findings,
            role_resolver=lambda _: object(),
            prompt_version="test",
            resume_state=None,
            repro_envelope=None,
        ),
        execute_result=SimpleNamespace(plan=plan, runtime_state=object(), per_step_records=records),
        run_dir=tmp_path,
        run_id="synthetic_editorial_run",
        stop_after_analysis=False,
        manuscript_title="Synthetic draft title",
        manuscript_authors=["A. Synthetic"],
        run_language="en",
        emit_progress=lambda *_a, **_k: None,
    )

    assert result.manuscript_critique.status == "needs_revision"
    bound_text = (tmp_path / "manuscript_scaffold_bound.md").read_text(encoding="utf-8")
    assert f"## {OPEN_ITEMS_APPENDIX_HEADING}" in bound_text
    assert "MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY" in bound_text
    assert "MANUSCRIPT_CONCLUSION_WITHOUT_INTERPRETATION" in bound_text

    # Scenario (e): appendix contains NO numbers and NO raw prose excerpts beyond code/section/instruction.
    appendix_start = bound_text.index(f"## {OPEN_ITEMS_APPENDIX_HEADING}")
    appendix_tail = bound_text[appendix_start:]
    footnote_match = re.search(r"(?m)^\[\^claim_\d+\]:", appendix_tail)
    appendix_only = appendix_tail[: footnote_match.start()].strip() if footnote_match else appendix_tail.strip()
    assert re.search(r"\d", appendix_only) is None, f"Appendix must contain no digits:\n{appendix_only}"
    assert "See Figure 1" not in appendix_only
    assert "Independent validation is required" not in appendix_only
    assert "240" not in appendix_only and "0.78" not in appendix_only

    # Receipt records delivered_with_open_items bound to exact manuscript digest.
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "delivered_with_open_items"
    delivered = receipt["delivered_with_open_items"]
    assert delivered["delivered"] is True
    assert delivered["manuscript_outcome"] == "draft_with_open_items"
    assert delivered["open_item_count"] >= 2
    assert delivered["delivered_bound_sha256"] == hashlib.sha256(bound_text.encode("utf-8")).hexdigest()
    codes = {item["code"] for item in delivered["items"]}
    assert {"MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY", "MANUSCRIPT_CONCLUSION_WITHOUT_INTERPRETATION"} <= codes

    # PDF with draft watermark & .bib requested and produced.
    assert len(pdf_calls) == 1
    assert pdf_calls[0]["draft_watermark"] is True
    assert (tmp_path / "manuscript_scaffold.pdf").exists()
    assert (tmp_path / "manuscript_scaffold.tex").exists()
    assert (tmp_path / "manuscript_scaffold.bib").exists()
    assert "synth_2025" in (tmp_path / "manuscript_scaffold.bib").read_text(encoding="utf-8")
    tex_text = (tmp_path / "manuscript_scaffold.tex").read_text(encoding="utf-8")
    assert OPEN_ITEMS_APPENDIX_HEADING in tex_text

    # Readiness & run_status: manuscript_ready stays False, outcome is draft_with_open_items.
    gates, _ = write_readiness_artifacts(
        context=context,
        plan=plan,
        findings=findings,
        per_step_records=records,
        evidence=store,
        run_dir=tmp_path,
        manuscript_path=tmp_path / "manuscript_scaffold_bound.md",
        stop_after_analysis=False,
    )
    assert gates["manuscript_ready"] is False
    assert gates["publication_ready"] is False
    assert gates["paper_authorized"] is False
    assert gates["numeric_verified"] is True
    assert gates["analysis_validated"] is True
    assert gates["manuscript_draft_with_open_items"] is True
    assert gates["manuscript_open_editorial_item_count"] == delivered["open_item_count"]
    assert gates["manuscript_outcome"] == {"status": "draft_with_open_items", "reason_code": None}
    assert not (tmp_path / "manuscript_ready.md").exists()

    run_status = json.loads((tmp_path / "run_status.json").read_text(encoding="utf-8"))
    assert run_status["manuscript_outcome"] == {"status": "draft_with_open_items", "reason_code": None}
    assert run_status["gates"]["manuscript_ready"] is False
    provenance = json.loads((tmp_path / "manuscript_provenance.json").read_text(encoding="utf-8"))
    assert provenance["manuscript_sha256"] == hashlib.sha256(bound_text.encode("utf-8")).hexdigest()
    review_note = (tmp_path / "author_review_note.md").read_text(encoding="utf-8")
    assert "## Open editorial items for researcher completion" in review_note
    assert "MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY" in review_note


def test_editorial_last_rejection_on_clean_draft_still_delivers_editorial_draft(tmp_path, monkeypatch):
    """When repair candidates fail with an editorial section-contract error, best clean attempt ships as draft."""
    editorial_scaffold = _synthetic_scaffold().replace(
        "### Model performance\nThe AUROC was 0.78 {evidence:metric_summary}.",
        "### Model performance\nSee Figure 1 {evidence:metric_summary}.",
    )

    def broken_editorial_repair(_req):
        raise ManuscriptSectionContractError(
            section_name="Results",
            missing_subsections=("Model performance",),
        )

    store, records, context, plan, findings, draft, bind, section_errors = _exercise_repair(
        tmp_path,
        initial_scaffold=editorial_scaffold,
        repair_scaffold_fn=broken_editorial_repair,
        monkeypatch=monkeypatch,
    )
    _current, binding = run_manuscript_audit_repair(
        draft=draft,
        bind=bind,
        section_errors=section_errors,
        findings=findings,
        run_dir=tmp_path,
        evidence=store,
        context=context,
    )
    assert binding.manuscript_critique.status == "needs_revision"
    assert f"## {OPEN_ITEMS_APPENDIX_HEADING}" in binding.bound
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "delivered_with_open_items"
    assert receipt["delivered_with_open_items"]["delivered"] is True


def test_one_integrity_finding_among_editorial_ones_still_fails_closed(tmp_path, monkeypatch):
    """Scenario (b): mixing MANUSCRIPT_ADJUSTMENT_SET_CONFLICT (integrity) with editorial finding fails closed."""
    mixed_scaffold = _synthetic_scaffold().replace(
        "The prespecified analysis was performed.",
        "Independent validation is required.",
    )
    integrity_finding = manuscript_quality.ManuscriptQualityFinding(
        code="MANUSCRIPT_ADJUSTMENT_SET_CONFLICT",
        severity="error",
        section="Methods/Results",
        message="Methods and Results report different adjustment sets.",
        excerpts=("Methods: baseline age, baseline severity", "Results: baseline age, baseline sex"),
    )
    store, records, context, plan, findings, draft, bind, section_errors = _exercise_repair(
        tmp_path,
        initial_scaffold=mixed_scaffold,
        repair_scaffold_fn=lambda _req: mixed_scaffold,
        extra_quality_findings=(integrity_finding,),
        monkeypatch=monkeypatch,
    )
    _current, binding = run_manuscript_audit_repair(
        draft=draft,
        bind=bind,
        section_errors=section_errors,
        findings=findings,
        run_dir=tmp_path,
        evidence=store,
        context=context,
    )
    assert binding.manuscript_critique.status == "blocked"
    assert f"## {OPEN_ITEMS_APPENDIX_HEADING}" not in binding.bound
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "exhausted"
    assert "delivered_with_open_items" not in receipt

    gates, _ = write_readiness_artifacts(
        context=context,
        plan=plan,
        findings=findings,
        per_step_records=records,
        evidence=store,
        run_dir=tmp_path,
        manuscript_path=tmp_path / "manuscript_scaffold_bound.md",
        stop_after_analysis=False,
    )
    assert gates["manuscript_ready"] is False
    assert gates["manuscript_draft_with_open_items"] is False
    assert gates["manuscript_outcome"]["status"] == "not_passed"


def test_editorial_code_with_unbound_number_in_excerpt_is_blocking_end_to_end(tmp_path, monkeypatch):
    """Scenario (c): an editorial code whose excerpt carries an unbound number blocks draft delivery."""
    finding = manuscript_quality.ManuscriptQualityFinding(
        code="MANUSCRIPT_REPEATED_SENTENCE",
        severity="error",
        section="Discussion",
        message="Repeated sentence with an unbound synthetic number.",
        excerpts=("The synthetic cohort showed 77.7% adverse events in subgroup B.",),
    )
    scaffold = _synthetic_scaffold()
    store, records, context, plan, findings, draft, bind, section_errors = _exercise_repair(
        tmp_path,
        initial_scaffold=scaffold,
        repair_scaffold_fn=lambda _req: scaffold,
        extra_quality_findings=(finding,),
        monkeypatch=monkeypatch,
    )
    _current, binding = run_manuscript_audit_repair(
        draft=draft,
        bind=bind,
        section_errors=section_errors,
        findings=findings,
        run_dir=tmp_path,
        evidence=store,
        context=context,
    )
    assert binding.manuscript_critique.status == "blocked"
    assert f"## {OPEN_ITEMS_APPENDIX_HEADING}" not in binding.bound
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "exhausted"
    assert "delivered_with_open_items" not in receipt


def test_unknown_audit_code_blocks_draft_delivery_end_to_end(tmp_path, monkeypatch):
    """Scenario (d): unknown finding code defaults to integrity and blocks draft delivery."""
    finding = manuscript_quality.ManuscriptQualityFinding(
        code="MANUSCRIPT_NOVEL_UNKNOWN_CODE",
        severity="error",
        section="Discussion",
        message="Unknown audit code emitted by a future check.",
        excerpts=("Harmless synthetic sentence.",),
    )
    scaffold = _synthetic_scaffold()
    store, records, context, plan, findings, draft, bind, section_errors = _exercise_repair(
        tmp_path,
        initial_scaffold=scaffold,
        repair_scaffold_fn=lambda _req: scaffold,
        extra_quality_findings=(finding,),
        monkeypatch=monkeypatch,
    )
    _current, binding = run_manuscript_audit_repair(
        draft=draft,
        bind=bind,
        section_errors=section_errors,
        findings=findings,
        run_dir=tmp_path,
        evidence=store,
        context=context,
    )
    assert binding.manuscript_critique.status == "blocked"
    assert f"## {OPEN_ITEMS_APPENDIX_HEADING}" not in binding.bound
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "exhausted"
    assert "delivered_with_open_items" not in receipt


def test_uncovered_question_part_with_host_repair_facts_delivers_draft_without_facts_blocks(tmp_path, monkeypatch):
    """writer_question_part_uncovered is editorial only when host repair_facts exist."""
    scaffold = _synthetic_scaffold()
    for has_facts in (True, False):
        case_dir = tmp_path / ("with_facts" if has_facts else "without_facts")
        case_dir.mkdir()
        store, records, context, plan, findings, draft, base_bind, section_errors = _exercise_repair(
            case_dir,
            initial_scaffold=scaffold,
            repair_scaffold_fn=lambda _req: scaffold,
            monkeypatch=monkeypatch,
        )
        coverage_finding = ValidationFinding(
            validator="writer_question_coverage",
            severity="error",
            message="Planned question part was not placed in Results.",
            detail={
                "reason_code": "writer_question_part_uncovered",
                "step_id": "step_primary",
                "product_id": "table:model_performance",
                "outcome": "synthetic_event",
                "repair_facts": (
                    [
                        {
                            "claim_placeholder": "{claim:step_primary.synthetic_metric}",
                            "subsection": "Unavailable heading",
                            "text": "The synthetic event metric was recorded.",
                        }
                    ]
                    if has_facts
                    else []
                ),
            },
        )

        def bind_with_coverage(item, _base=base_bind, _cov=coverage_finding, _findings=findings):
            res = _base(item)
            _findings.append(_cov)
            blocked = res.manuscript_critique.model_copy(
                update={
                    "status": "blocked",
                    "concerns": ["writer_question_coverage found unanswered planned result parts."],
                }
            )
            (case_dir / "manuscript_critique.json").write_text(blocked.model_dump_json(indent=2), encoding="utf-8")
            return replace(res, manuscript_critique=blocked, question_coverage_findings=(_cov,))

        _current, binding = run_manuscript_audit_repair(
            draft=draft,
            bind=bind_with_coverage,
            section_errors=section_errors,
            findings=findings,
            run_dir=case_dir,
            evidence=store,
            context=context,
        )
        receipt = json.loads((case_dir / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
        if has_facts:
            assert binding.manuscript_critique.status == "needs_revision"
            assert receipt["status"] == "delivered_with_open_items"
            assert f"## {OPEN_ITEMS_APPENDIX_HEADING}" in binding.bound
            assert "writer_question_part_uncovered" in binding.bound
            gates, _ = write_readiness_artifacts(
                context=context,
                plan=plan,
                findings=findings,
                per_step_records=records,
                evidence=store,
                run_dir=case_dir,
                manuscript_path=case_dir / "manuscript_scaffold_bound.md",
                stop_after_analysis=False,
            )
            assert gates["analysis_validated"] is True
            assert gates["manuscript_ready"] is False
            assert gates["manuscript_draft_with_open_items"] is True
            assert gates["manuscript_outcome"] == {"status": "draft_with_open_items", "reason_code": None}
        else:
            assert binding.manuscript_critique.status == "blocked"
            assert receipt["status"] == "non_repairable"
            assert "delivered_with_open_items" not in receipt
            assert f"## {OPEN_ITEMS_APPENDIX_HEADING}" not in binding.bound

