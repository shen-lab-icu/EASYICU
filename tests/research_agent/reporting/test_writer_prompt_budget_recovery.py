"""The Writer can reduce transport overhead and still fail closed on evidence."""

import json
from types import SimpleNamespace

from easyicu.research_agent.agents import reporting
from easyicu.research_agent.agents._support import _coder_prompt_payload_bytes
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.manuscript_sections import (
    ManuscriptSectionSpec,
    _call_section_with_truncation_recovery,
)
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, CritiqueReport, ResearchContext


def _context():
    return ResearchContext.model_validate({
        "research_question": "Does a synthetic serum marker associate with ward transfer?",
        "cohort": {"cohort_name": "synthetic_ward", "database": "miiv", "n_stays": 240},
        "primary_exposure": "serum_marker",
        "target_outcome": "ward_transfer",
        "variables": [
            {"name": "serum_marker", "dtype": "float"},
            {"name": "ward_transfer", "dtype": "bool"},
        ],
    })


def test_writer_compacts_oversized_packet_with_all_cited_facts(monkeypatch):
    provider = ScriptedMockLLMClient(["## Abstract\n\nComplete."], repeat_last=True)
    writer = reporting.WriterAgent(provider)
    digest = (
        "## EXECUTED METHOD BOUNDARY\n"
        "- The synthetic marker is an adjusted association. {evidence:method_owner}\n"
        "## primary numbers\n"
        "- Effect estimate = 1.34; cite={evidence:result_owner}\n"
        "- Interval = [1.12, 1.60]; cite={evidence:interval_owner}\n"
        "- Standalone authorized claim: {claim:synthetic_primary.association}\n"
    )
    feedback = "Preserve the boundary sentence supported by {evidence:feedback_owner}."
    required = ["method_owner", "result_owner", "interval_owner", "feedback_owner"]
    spec = ManuscriptSectionSpec("abstract", "Abstract", "Write the abstract.", 2048)
    common = {"context": _context(), "evidence_digest": digest}
    writer._call_section(
        section_name=spec.section_name, instruction=spec.instruction, max_tokens=spec.max_tokens,
        evidence_ids=required, repair_feedback=feedback, **common,
    )
    baseline_messages = provider.calls.pop()[0]
    limit = _coder_prompt_payload_bytes(baseline_messages[:-1]) + 500
    monkeypatch.setattr(reporting, "_WRITER_PROMPT_BYTE_LIMIT", limit)
    receipts = []
    unused = [f"unused_synthetic_registration_{index}_" + "x" * 200 for index in range(40)]

    completed = _call_section_with_truncation_recovery(
        spec, call_section=writer._call_section, instruction=spec.instruction,
        max_tokens=spec.max_tokens, common={**common, "evidence_ids": required + unused},
        repair_feedback=feedback, receipts=receipts,
    )

    assert completed == "## Abstract\n\nComplete."
    assert len(provider.calls) == 1
    messages, request = provider.calls[0]
    assert _coder_prompt_payload_bytes(messages[:-1]) <= limit
    assert request["max_tokens"] == spec.max_tokens
    assert digest.rstrip() in messages[1].content
    assert ", ".join(required) in messages[1].content
    assert messages[-1].content == feedback
    assert unused[-1] not in messages[1].content
    (receipt,) = receipts
    (attempt,) = receipt["attempts"]
    assert attempt["status"] == "resolved"
    diagnostic = attempt["feedback"][0]
    assert diagnostic["code"] == "WRITER_PROMPT_BUDGET_EXCEEDED"
    assert diagnostic["facts"]["actual_bytes"] > diagnostic["facts"]["limit_bytes"] == limit


def test_irreducible_writer_packet_has_one_retry_then_bound_fallback(tmp_path, monkeypatch):
    context = _context()
    plan = AnalysisPlan(
        research_question=context.research_question, analysis_type="association_study",
        display_labels={"serum_marker": "serum marker", "ward_transfer": "ward transfer"},
        steps=[AnalysisStep(
            step_id="primary", intent="Estimate the marker association.",
            planned_analysis_role="primary", scientific_action_id="association.adjusted_regression",
            expected_outputs=["table:association_summary"],
        )],
    )
    evidence = EvidenceStore(tmp_path, enforcement_mode="strict")
    for key, obj, producer in (("analysis_plan", plan, "planner"), ("research_context", context, "pipeline")):
        evidence.register_json(
            kind="log", description="Synthetic registered input", payload=obj.model_dump(mode="json"),
            filename=f"{key}.json", evidence_id=key, producer=producer, generation_mode="system",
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
    irreducible = (
        "## EXECUTED METHOD BOUNDARY\n"
        + ("- Registered scientific context. {evidence:summary}\n" * 1600)
    )
    monkeypatch.setattr(write_phase, "_rehydrate_step_numeric_authority", lambda **_: None)
    monkeypatch.setattr(write_phase, "_ensure_unsigned_novelty_positioning_packet", lambda **_: None)
    monkeypatch.setattr(write_phase, "_build_and_register_writer_evidence_digest", lambda *a, **k: irreducible)
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer, "authoritative_writer_records",
        lambda self, records, **kwargs: records,
    )
    provider = ScriptedMockLLMClient(["Unexpected call."])
    critic = SimpleNamespace(review_manuscript=lambda **_: CritiqueReport(status="pass", reviewer="Synthetic"))
    pipeline = SimpleNamespace(
        _enable_nature_writing_skill=True,
        _user_extension_activation=SimpleNamespace(writing_advisory=""),
        _writer_digest_widened=False, _evidence_enforcement_mode=evidence.enforcement_mode,
    )
    _, binding = write_phase._draft_bind_and_repair_manuscript(
        pipeline, context=context, agent_context=context, evidence=evidence, findings=[],
        literature=None, per_step_records=records, plan_result=SimpleNamespace(resume_state=None),
        execute_result=SimpleNamespace(plan=plan), critic=critic, role_resolver=lambda _: provider,
        prompt_version="test", runtime_state=SimpleNamespace(semantics=None), run_dir=tmp_path,
        run_id="synthetic", run_language="en", writer_probe_mode=False, writer_probe_failed_steps=(),
        emit_progress=lambda *a, **k: None,
    )

    receipt = json.loads((tmp_path / "diagnostics/research_pipeline_failure.json").read_bytes())["typed_failure"]
    assert receipt["attempt_count"] == 2
    assert receipt["reason_code"] == "writer_provider_failed"
    assert receipt["provider_outcome"] == "provider_budget"
    budget = receipt["prompt_budget"]
    assert budget["first_actual_bytes"] > budget["actual_bytes"] > budget["limit_bytes"]
    assert budget["code"] == "WRITER_PROMPT_BUDGET_EXCEEDED"
    assert provider.calls == []
    assert "1.34" in binding.bound
    assert "draft for researcher review" in binding.bound
    assert not binding.untraced_numerics
