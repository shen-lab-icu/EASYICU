"""Exercise registered Writer fallback through watermarked document delivery."""

import hashlib
import json
from types import SimpleNamespace

from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.completion import apply_host_delivery_completion, completion_outcomes
from easyicu.research_agent.reporting.manuscript_draft_delivery import readiness_editorial_draft_state
from easyicu.research_agent.reporting.writer_stop import current_writer_stop
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, ResearchContext


def _registered_run(root):
    evidence = EvidenceStore(root, enforcement_mode="strict")
    context = ResearchContext.model_validate({
        "research_question": "Does the synthetic serum marker associate with ward transfer?",
        "cohort": {"cohort_name": "synthetic_ward", "database": "miiv", "n_stays": 240},
        "primary_exposure": "serum_marker",
        "target_outcome": "ward_transfer",
        "variables": [
            {"name": "serum_marker", "dtype": "float", "description": "serum marker"},
            {"name": "ward_transfer", "dtype": "bool", "description": "ward transfer"},
        ],
    })
    plan = AnalysisPlan(
        research_question=context.research_question, analysis_type="association_study",
        display_labels={"serum_marker": "serum marker", "ward_transfer": "ward transfer"},
        steps=[AnalysisStep(
            step_id="primary", intent="Estimate the marker association.", planned_analysis_role="primary",
            scientific_action_id="association.adjusted_regression", expected_outputs=["table:association_summary"],
        )],
    )
    for name, obj, producer in (("analysis_plan", plan, "planner"), ("research_context", context, "pipeline")):
        evidence.register_json(
            kind="log", description="Registered synthetic run input", payload=obj.model_dump(mode="json"),
            filename=f"{name}.json", evidence_id=name, producer=producer, generation_mode="system",
        )
    summary = {
        "interpretation_class": "adjusted_association", "effect_scale": "odds_ratio",
        "primary_estimate": 1.34, "odds_ratio": 1.34, "ci_lower": 1.12, "ci_upper": 1.60,
        "primary_estimate_interval": [1.12, 1.60], "analysis_role": "primary",
        "analysis_set": "complete_case", "exposure": "serum_marker", "outcome": "ward_transfer",
        "adjustment_covariates": ["serum_marker"],
    }
    evidence.register_json(
        kind="statistic", description="Synthetic model summary", payload=summary,
        filename="summary.json", evidence_id="summary", produced_by_step="primary",
        generation_mode="deterministic_standard",
    )
    evidence.register_step_summary_numerics(step_id="primary", evidence_id="summary", summary=summary)
    assert evidence.register_step_summary_scientific_claims(step_id="primary", evidence_id="summary", summary=summary)
    records = [{
        "step_id": "primary", "status": "ok", "generation_mode": "deterministic_standard",
        "step_summary": summary, "step_summary_evidence_id": "summary", "evidence_ids": ["summary"],
    }]
    return evidence, context, plan, records


def _bind_registered_fallback(root, provider, monkeypatch):
    evidence, context, plan, records = _registered_run(root)
    monkeypatch.setattr(write_phase, "_rehydrate_step_numeric_authority", lambda **_: None)
    monkeypatch.setattr(write_phase, "_ensure_unsigned_novelty_positioning_packet", lambda **_: None)
    monkeypatch.setattr(write_phase, "_build_and_register_writer_evidence_digest", lambda *a, **k: "")
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer, "authoritative_writer_records",
        lambda self, records, **kwargs: records,
    )
    pipeline = SimpleNamespace(
        _enable_nature_writing_skill=False, _user_extension_activation=SimpleNamespace(writing_advisory=""),
        _writer_digest_widened=False, _evidence_enforcement_mode=evidence.enforcement_mode,
        _enable_latex=False, _enable_pdf_render=False, _latex_draft_watermark=False,
        _latex_venue_template="article", _enable_causal_audit=False,
        _enable_reporting_checklist=False, _enable_reviewer_round=False,
    )
    findings = []
    draft, binding = write_phase._draft_bind_and_repair_manuscript(
        pipeline, context=context, agent_context=context, evidence=evidence, findings=findings,
        literature=None, per_step_records=records, plan_result=SimpleNamespace(resume_state=None),
        execute_result=SimpleNamespace(plan=plan), critic=None, role_resolver=lambda _: provider,
        prompt_version="test", runtime_state=SimpleNamespace(semantics=None), run_dir=root,
        run_id="synthetic", run_language="en", writer_probe_mode=False, writer_probe_failed_steps=(),
        emit_progress=lambda *a, **k: None,
    )
    return draft, binding, pipeline, evidence, context, plan, records, findings


def test_registered_writer_fallback_publishes_a_review_draft(tmp_path, monkeypatch):
    provider = ScriptedMockLLMClient([TimeoutError("Synthetic timeout")], repeat_last=True)
    draft, binding, pipeline, evidence, context, plan, records, findings = _bind_registered_fallback(
        tmp_path, provider, monkeypatch,
    )
    assert binding.manuscript_critique.status == "needs_revision"
    assert binding.manuscript_critique.reviewer == "HostWriterFallback"
    failure = current_writer_stop(findings)
    receipt = json.loads((tmp_path / "diagnostics/research_pipeline_failure.json").read_text())
    assert failure == receipt["typed_failure"]

    binding, stop = write_phase._prepare_manuscript_delivery(
        pipeline, binding=binding, draft=draft, context=context, plan=plan,
        evidence=evidence, run_dir=tmp_path, findings=findings, literature=None,
        per_step_records=records, language="en",
    )
    assert stop is None

    def render_pdf(*, tex_path, output_dir, draft_watermark, **kwargs):
        assert draft_watermark
        tex = tex_path.read_text()
        assert "DRAFT -- NOT FOR SUBMISSION" in tex
        assert "Items for the researcher to complete" in tex
        pdf = output_dir / "manuscript_scaffold.pdf"
        pdf.write_bytes(b"%PDF-synthetic")
        pdf_receipt = output_dir / "manuscript_pdf_receipt.json"
        pdf_receipt.write_text(json.dumps({
            "schema_version": "easyicu.manuscript_pdf_receipt.v1",
            "status": "rendered",
            "draft_watermark": draft_watermark,
            "pdf": {"sha256": hashlib.sha256(pdf.read_bytes()).hexdigest()},
        }))
        return SimpleNamespace(success=True, pdf_path=pdf, receipt_path=pdf_receipt, engine="synthetic")

    monkeypatch.setattr(write_phase, "render_pdf_for_run", render_pdf)
    write_phase._publish_and_audit_manuscript(
        pipeline, bound=binding.bound, bound_path=binding.bound_path, context=context,
        plan=plan, current_verified_evidence_records=evidence.current_verified_records(records),
        evidence=evidence, findings=findings, literature=None, manuscript_authors=None,
        manuscript_title="Synthetic study", per_step_records=records, repro_envelope=None,
        run_dir=tmp_path, run_id=tmp_path.name, emit_progress=lambda *a, **kw: None,
    )

    axes = dict(execution_complete=True, analysis_validated=True, manuscript_ready=False, numeric_verified=True)
    axes.update(readiness_editorial_draft_state(
        run_dir=tmp_path, manuscript_text=binding.bound, active_findings=findings,
        plan_truncated=False, manuscript_generated=True, missing_evidence_count=0,
        stop_after_analysis=False, writer_probe_mode=False, force_diagnostic_only=False, **axes,
    ))
    items = axes["manuscript_open_editorial_items"]
    codes = {item["code"] for item in items}
    assert {failure["reason_code"], "writer_fallback_literature_pending"} <= codes
    assert {item["section"] for item in items if item["code"] == "MANUSCRIPT_SECTION_EMPTY"} == {
        "Introduction", "Discussion", "Limitations",
    }
    assert {item["section"] for item in items if item["code"] == "MANUSCRIPT_SECTION_MISSING"} == {
        "Data and code availability", "Funding", "Ethics approval", "Conflicts of interest",
        "Supplementary artifact release",
    }
    axes["writer_stop"] = failure
    apply_host_delivery_completion(axes, plan=plan, run_dir=tmp_path)
    outcome = completion_outcomes(axes)["manuscript_outcome"]
    assert outcome["status"] == "draft_with_open_items"
    assert outcome["reason_code"] == "writer_provider_failed"
    assert outcome["forward_action"] == "Write the report again"
