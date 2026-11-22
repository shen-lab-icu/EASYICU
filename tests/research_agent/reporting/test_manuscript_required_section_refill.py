"""Synthetic regression coverage for the final writer completeness gate."""

import csv
import json
import re
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.evidence_store import (
    EvidenceStore,
    EvidenceEnforcementError,
    EvidenceEnforcementMode,
)
from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.literature import CitationRecord, LiteratureBundle, LiteratureScreeningDecision
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.administrative_authority import (
    render_manuscript_administrative_sections,
)
from easyicu.research_agent.reporting.manuscript_draft_delivery import is_delivered_with_open_items
from easyicu.research_agent.reporting.manuscript_finding_classes import (
    classify_finding_code,
    has_unbound_prose_numbers,
)
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.manuscript_surface import render_reader_manuscript
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, CritiqueReport


METRICS = {
    "auroc": 0.812,
    "average_precision": 0.431,
    "brier_score": 0.178,
    "calibration_intercept": -0.139,
    "calibration_slope": 0.947,
}
SOURCE_TOKEN = "{evidence:synthetic_summary}"
COMPLETE_RESULTS = "\n\n".join(
    f"The observed overall model {metric} estimate was {value} {SOURCE_TOKEN}."
    for metric, value in (
        ("AUROC", METRICS["auroc"]), ("Brier score", METRICS["brier_score"]),
        ("calibration intercept", METRICS["calibration_intercept"]),
        ("calibration slope", METRICS["calibration_slope"]),
    )
)
CONCLUSION = (
    "This study describes baseline characteristics.\n\nIndependent validation is required."
)
LITERATURE = LiteratureBundle(
    research_question="How does the synthetic model perform?",
    citations=[
        CitationRecord(
            key="synthetic_methods", title="Synthetic model evaluation methods",
            authors=["Synthetic, A."], year="2025", venue="Synthetic Methods",
            doi="10.1000/synthetic",
        ),
    ],
    screening_decisions=[
        LiteratureScreeningDecision(
            citation_key="synthetic_methods", source="synthetic_search",
            disposition="include", evidence_role="related_context",
            rationale="Synthetic reference for testing exact citation binding.",
        ),
    ],
)
SCAFFOLD = """# Synthetic risk model evaluation

**Keywords:** prediction, model evaluation, risk

## Abstract

**Background:** Risk models require evaluation before their estimates are used for decisions.

**Methods:** We used a retrospective design with separate samples for development and evaluation.

**Results:** The cohort comprised 300 stays {evidence:synthetic_summary}.

**Conclusions:** This study describes baseline characteristics.

## Introduction

Development and evaluation are distinct stages in clinical model research [@synthetic_methods].

## Methods

### Study design and cohort
We assembled a retrospective sample of eligible stays and reserved an evaluation partition [@synthetic_methods].

### Variables
The predictor was a synthetic measurement and the outcome was a binary event.

### Statistical analysis
We summarized outcomes in the evaluation partition.

### Software and reproducibility
The model was fitted with scripted preprocessing and estimation.

## Results

### Cohort characteristics
The cohort comprised 300 stays {evidence:synthetic_summary}.

### Model performance
The AUROC was 0.999 {evidence:synthetic_summary}.

The Brier score was 0.992 {evidence:synthetic_summary}.

Context for the analysis is described here.

The prespecified analysis was performed.

## Discussion

A separate evaluation partition limits reuse of the observations that informed model development [@synthetic_methods].

## Limitations

The study used observations from a single source.

## Conclusion

""" + render_manuscript_administrative_sections(None)


def _run_scaffold(tmp_path, monkeypatch, scaffold, *, register_table=True, metrics_in_summary=False):
    mode = EvidenceEnforcementMode.STRICT
    store = EvidenceStore(tmp_path, enforcement_mode=mode)
    summary = {
        "status": "ok",
        "deterministic_standard_analysis": "static_prediction_model",
        "cohort_n": 300,
        "output_files": {"table:model_performance": "synthetic_performance.csv"},
    }
    if metrics_in_summary:
        summary.update(METRICS)
    store.register_json(
        kind="statistic", description="Synthetic aggregate summary", payload=summary,
        filename="synthetic_summary.json", evidence_id="synthetic_summary",
        produced_by_step="fit_model", generation_mode="deterministic_standard",
    )
    store.register_step_summary_numerics(
        step_id="fit_model", evidence_id="synthetic_summary", summary=summary,
    )
    recorded_ids = ["synthetic_summary"]
    if register_table:
        table_path = tmp_path / "synthetic_performance.csv"
        with table_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=METRICS)
            writer.writeheader()
            writer.writerow(METRICS)
        store.register_file(
            kind="table", description="Synthetic aggregate model performance",
            source_path=table_path, evidence_id="synthetic_performance",
            produced_by_step="fit_model", generation_mode="deterministic_standard",
        )
        recorded_ids.append("synthetic_performance")
    records = [{
        "step_id": "fit_model", "status": "ok", "step_summary": summary,
        "step_summary_evidence_id": "synthetic_summary", "evidence_ids": recorded_ids,
    }]
    plan = AnalysisPlan(
        research_question="How does the synthetic model perform?",
        analysis_type="prediction_model",
        steps=[AnalysisStep(
            step_id="fit_model", intent="Evaluate synthetic model performance.",
            planned_analysis_role="primary",
            scientific_action_id="prediction.discrimination_calibration",
            expected_outputs=["table:model_performance"],
        )],
    )
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer, "authoritative_writer_records",
        lambda self, rows, **kwargs: rows,
    )
    monkeypatch.setattr(
        write_phase, "_draft_manuscript",
        lambda *_args, section_repair=None, **_kwargs: write_phase._DraftStageResult(
            (), tuple(recorded_ids), None,
            "Synthetic writer could not revise" if section_repair is not None else None,
            scaffold,
        ),
    )
    findings = []
    draft, binding = write_phase._draft_bind_and_repair_manuscript(
        SimpleNamespace(_evidence_enforcement_mode=mode),
        context=None, agent_context=None, evidence=store, findings=findings, literature=LITERATURE,
        per_step_records=records, plan_result=SimpleNamespace(resume_state={}),
        execute_result=SimpleNamespace(plan=plan),
        critic=SimpleNamespace(
            review_manuscript=lambda **_: CritiqueReport(reviewer="synthetic", status="pass"),
        ),
        role_resolver=lambda _: None, prompt_version="test",
        runtime_state=SimpleNamespace(semantics=None), run_dir=tmp_path,
        run_id="synthetic", run_language="en", writer_probe_mode=False,
        writer_probe_failed_steps=(), emit_progress=lambda *_args, **_kwargs: None,
    )
    return draft, binding, plan, store, records, findings


def test_exhausted_writer_refills_results_and_conclusion_from_registered_table(tmp_path, monkeypatch):
    scaffold = re.sub(r"(?m)^\*\*Keywords:\*\*.*\n", "", SCAFFOLD)
    draft, binding, plan, store, records, findings = _run_scaffold(tmp_path, monkeypatch, scaffold)
    reader = render_reader_manuscript(binding.bound)
    results, conclusion = re.search(
        r"(?s)## Results\n(.*?)\n## Discussion.*?## Conclusion\n(.*?)(?=\n## |\Z)", reader,
    ).groups()
    assert all(str(value) in results for value in METRICS.values())
    assert "held-out" in conclusion and not re.search(r"\d", conclusion)
    assert "0.999" not in binding.bound and "0.992" not in binding.bound
    assert all(
        any(claim.canonical == value and claim.evidence_id == "synthetic_performance"
            for claim in binding.numeric_binding_map.values())
        for value in METRICS.values()
    )
    assert binding.untraced_numerics == ()
    assert not has_unbound_prose_numbers(
        binding.bound, numeric_binding_map=binding.numeric_binding_map, require_inline_markers=True,
    )
    assert len(results.split()) >= 40 and len(conclusion.split()) >= 8
    assert "sha256" not in reader and "[^claim_" not in reader
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text())
    assert receipt["host_convergence"]["status"] == "converged"
    assert receipt["status"] == "delivered_with_open_items"
    assert receipt["delivered_with_open_items"]["manuscript_outcome"] == "draft_with_open_items"
    assert is_delivered_with_open_items(tmp_path, binding.bound)
    assert not draft.writer_error_message

    def render_pdf(*, tex_path, output_dir, draft_watermark, **kwargs):
        assert draft_watermark is True
        source = tex_path.read_text()
        assert "DRAFT -- NOT FOR SUBMISSION" in source
        assert "sha256" not in source and "claim_" not in source
        pdf = output_dir / "manuscript_scaffold.pdf"
        pdf.write_bytes(b"%PDF-synthetic")
        receipt = output_dir / "manuscript_pdf_receipt.json"
        receipt.write_text(json.dumps({"schema_version": "easyicu.manuscript_pdf_receipt.v1"}))
        return SimpleNamespace(success=True, pdf_path=pdf, receipt_path=receipt, engine="synthetic")

    monkeypatch.setattr(write_phase, "render_pdf_for_run", render_pdf)
    write_phase._publish_and_audit_manuscript(
        SimpleNamespace(
            _enable_latex=True, _enable_pdf_render=True, _latex_draft_watermark=False,
            _latex_venue_template="article", _enable_causal_audit=False,
            _enable_reporting_checklist=False, _enable_reviewer_round=False,
        ),
        bound=binding.bound, bound_path=binding.bound_path, context=None, plan=plan,
        current_verified_evidence_records=store.current_verified_records(records),
        evidence=store, findings=findings, literature=LITERATURE, manuscript_authors=None,
        manuscript_title="Synthetic model evaluation", per_step_records=records,
        repro_envelope=None, run_dir=tmp_path, run_id="synthetic",
        emit_progress=lambda *_args, **_kwargs: None,
    )
    assert (tmp_path / "manuscript_scaffold.pdf").is_file()
    appendix = (tmp_path / "manuscript_audit_appendix.md").read_text()
    assert "Numeric and Claim Provenance" in appendix
    assert "## Relocated Audit Notes" in appendix
    assert re.search(r"\[\^claim_\d+\]:", appendix)


def test_full_pass_is_unchanged_and_required_section_floors_remain_editorial_errors(tmp_path, monkeypatch):
    complete = SCAFFOLD[:SCAFFOLD.index("The AUROC")] + COMPLETE_RESULTS + (
        "\n\n## Discussion\n\n"
        "The evaluation design limits reuse of the observations that informed model development [@synthetic_methods]."
        "\n\n## Limitations\n\nThe study used observations from a single source."
        f"\n\n## Conclusion\n\n{CONCLUSION}\n\n"
        + render_manuscript_administrative_sections(None)
    )
    complete = complete.replace(
        f"**Results:** The cohort comprised 300 stays {SOURCE_TOKEN}.",
        f"**Results:** The cohort comprised 300 stays {SOURCE_TOKEN}. " + COMPLETE_RESULTS.split("\n\n", 1)[0],
    ).replace(
        "**Conclusions:** This study describes baseline characteristics.",
        "**Conclusions:** This study describes baseline characteristics. Independent validation is required.",
    )
    draft, binding, plan, store, *_ = _run_scaffold(
        tmp_path, monkeypatch, complete, metrics_in_summary=True,
    )
    assert draft.scaffold == complete
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text())
    assert receipt["status"] == "not_needed"
    assert CONCLUSION in binding.bound
    quality = json.loads((tmp_path / "manuscript_quality_audit.json").read_text())
    assert quality["status"] == "pass"

    incomplete = re.sub(
        r"(?ms)(^## (?:Abstract|Methods|Discussion|Conclusion)\n).*?(?=^## |\Z)",
        r"\1\n[to be completed by the researcher: add study findings here before review]\n\n",
        binding.bound,
    )
    incomplete = re.sub(
        r"(?ms)(^### Model performance\n).*?(?=^## |\Z)",
        r"\1\n" + ("Unreported evidence cannot support a publication claim. " * 14) + "\n\n",
        incomplete,
    )
    audit_errors = write_phase._persist_manuscript_quality_artifacts(
        bound=incomplete, analysis_plan=plan, bound_evidence_id="manuscript_scaffold_bound",
        run_dir=tmp_path, evidence=store, findings=[],
    )
    typed = {
        finding.section for finding in audit_errors
        if finding.code == "MANUSCRIPT_REQUIRED_SECTION_INCOMPLETE"
        and classify_finding_code(finding.code) == "editorial"
    }
    assert typed == {"Abstract", "Methods", "Results", "Discussion", "Conclusion"}


def test_unregistered_values_are_rejected_and_unfilled_sections_remain_open(tmp_path, monkeypatch):
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    with pytest.raises(EvidenceEnforcementError):
        bind_numeric_values("The AUROC was 0.999.", evidence=store)

    no_table = tmp_path / "no-table"
    no_table.mkdir()
    _, binding, *_ = _run_scaffold(no_table, monkeypatch, SCAFFOLD, register_table=False)
    receipt = json.loads((no_table / "manuscript_audit_repair.json").read_text())
    assert receipt["status"] == "delivered_with_open_items"
    assert is_delivered_with_open_items(no_table, binding.bound)
    assert {"Results", "Conclusion"} <= {
        item["section"] for item in receipt["delivered_with_open_items"]["items"]
        if item["code"] == "MANUSCRIPT_REQUIRED_SECTION_INCOMPLETE"
    }
    assert binding.untraced_numerics == ()
