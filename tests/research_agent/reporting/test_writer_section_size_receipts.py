from __future__ import annotations

import json
from types import SimpleNamespace

from easyicu.research_agent.agents.reporting import WriterAgent
from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, CritiqueReport, ResearchContext
from easyicu.research_agent.reporting.manuscript_sections import manuscript_section_specs
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient


def _context():
    return ResearchContext.model_validate({
        "research_question": "Does phase lag correspond to signal instability?",
        "cohort": {"cohort_name": "signal_archive", "database": "eicu", "n_stays": 120},
        "primary_exposure": "phase_lag",
        "target_outcome": "signal_instability",
        "variables": [
            {"name": "phase_lag", "dtype": "float"},
            {"name": "signal_instability", "dtype": "bool"},
        ],
    })


def _large_digest():
    # A wide aggregate panel with many optional diagnostics under one owner.
    return (
        'RUN_CONTEXT\n  {"cohort_name":"signal_archive"}\n'
        '- main_model [ok]\n  {"primary_estimate": 1.34}\n'
        '## EXECUTED METHOD BOUNDARY\n'
        '- Verified adjusted model. {evidence:method_owner}\n'
        '## secondary numbers (cite if relevant; binder will accept any registered claim)\n'
        '- uncertainty_panel\n'
        + "".join(
            f"  diagnostics.partition_{i}.estimated_sampling_stability=0.9995; "
            "cite={evidence:panel_owner}\n"
            for i in range(320)
        )
        + "  sampling_stability_boundary=0.914; cite={evidence:scaffold_owner}\n"
        + "  reportable_secondary_results.interval=0.871; cite={evidence:secondary_owner}\n"
        + "## Scope approved at plan review\n"
        + "A change in the recording instrument limited the analyzed scope.\n"
    )


def test_large_writer_sections_keep_protected_results_with_repair_headroom():
    provider = ScriptedMockLLMClient(["Complete."], repeat_last=True)
    writer = WriterAgent(provider)
    digest = _large_digest()
    # A 23 KB wide digest enlarged by about 30%.
    assert 29_000 < len(digest.encode()) < 31_000
    for spec in manuscript_section_specs():
        writer._call_section(
            section_name=spec.section_name,
            instruction=spec.instruction + "\nPreserve the scaffold owner {evidence:scaffold_owner}.",
            context=_context(),
            evidence_ids=["method_owner", "panel_owner", "scaffold_owner", "secondary_owner"],
            evidence_digest=digest,
        )

    for messages, _ in provider.calls:
        assert sum(len(message.content.encode()) for message in messages) <= 56_000
        prompt = messages[1].content
        assert '"primary_estimate":1.34' in prompt
        assert "sampling_stability_boundary=0.914" in prompt
        assert "reportable_secondary_results.interval=0.871" in prompt
        assert "recording instrument limited the analyzed scope" in prompt
        assert "{evidence:method_owner}" in prompt

    assert len(writer.request_receipts) == len(provider.calls)
    for receipt in writer.request_receipts:
        assert not receipt["compacted"] and not receipt["fallback"]
        assert receipt["section_bytes"]["evidence"] <= 20_000
        assert sum(receipt["section_bytes"].values()) == receipt["prompt_bytes"]
        assert "sampling_stability" not in json.dumps(receipt)


def test_oversized_protected_writer_evidence_takes_the_typed_retry(tmp_path, monkeypatch):
    context = _context()
    plan = AnalysisPlan(
        research_question=context.research_question, analysis_type="association_study",
        display_labels={"phase_lag": "phase lag", "signal_instability": "signal instability"},
        steps=[AnalysisStep(
            step_id="main_model", intent="Estimate the signal association.",
            planned_analysis_role="primary", scientific_action_id="association.adjusted_regression",
            expected_outputs=["table:association_summary"],
        )],
    )
    evidence = EvidenceStore(tmp_path, enforcement_mode="strict")
    for key, item, producer in (("analysis_plan", plan, "planner"), ("research_context", context, "pipeline")):
        evidence.register_json(
            kind="log", description="Synthetic registered input", payload=item.model_dump(mode="json"),
            filename=f"{key}.json", evidence_id=key, producer=producer, generation_mode="system",
        )
    summary = {
        "interpretation_class": "adjusted_association", "effect_scale": "odds_ratio",
        "primary_estimate": 1.34, "odds_ratio": 1.34, "ci_lower": 1.12, "ci_upper": 1.60,
        "primary_estimate_interval": [1.12, 1.60], "analysis_role": "primary",
        "analysis_set": "complete_case", "exposure": "phase_lag", "outcome": "signal_instability",
        "adjustment_covariates": ["phase_lag"],
    }
    evidence.register_json(
        kind="statistic", description="Synthetic model summary", payload=summary,
        filename="summary.json", evidence_id="design_owner", produced_by_step="main_model",
        generation_mode="deterministic_standard",
    )
    evidence.register_step_summary_numerics(step_id="main_model", evidence_id="design_owner", summary=summary)
    assert evidence.register_step_summary_scientific_claims(
        step_id="main_model", evidence_id="design_owner", summary=summary,
    )
    records = [{
        "step_id": "main_model", "status": "ok", "generation_mode": "deterministic_standard",
        "step_summary": summary, "step_summary_evidence_id": "design_owner", "evidence_ids": ["design_owner"],
    }]
    digest = "## EXECUTED METHOD BOUNDARY\n" + "".join(
        f"- Required design coordinate {index}: {'β' * 220}. {{evidence:design_owner}}\n"
        for index in range(50)
    )
    monkeypatch.setattr(write_phase, "_rehydrate_step_numeric_authority", lambda **_: None)
    monkeypatch.setattr(write_phase, "_ensure_unsigned_novelty_positioning_packet", lambda **_: None)
    monkeypatch.setattr(write_phase, "_build_and_register_writer_evidence_digest", lambda *a, **k: digest)
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer, "authoritative_writer_records", lambda self, records, **_: records,
    )
    provider = ScriptedMockLLMClient(["Unexpected call."])
    critic = SimpleNamespace(review_manuscript=lambda **_: CritiqueReport(status="pass", reviewer="Synthetic"))
    pipeline = SimpleNamespace(
        _enable_nature_writing_skill=True, _user_extension_activation=SimpleNamespace(writing_advisory=""),
        _writer_digest_widened=False, _evidence_enforcement_mode=evidence.enforcement_mode,
    )
    _, binding = write_phase._draft_bind_and_repair_manuscript(
        pipeline, context=context, agent_context=context, evidence=evidence, findings=[], literature=None,
        per_step_records=records, plan_result=SimpleNamespace(resume_state=None),
        execute_result=SimpleNamespace(plan=plan), critic=critic, role_resolver=lambda _: provider,
        prompt_version="test", runtime_state=SimpleNamespace(semantics=None), run_dir=tmp_path,
        run_id="synthetic", run_language="en", writer_probe_mode=False, writer_probe_failed_steps=(),
        emit_progress=lambda *a, **k: None,
    )

    assert not provider.calls
    stop = json.loads((tmp_path / "diagnostics/research_pipeline_failure.json").read_bytes())["typed_failure"]
    assert stop["attempt_count"] == 2
    assert stop["provider_outcome"] == "provider_budget"
    assert stop["prompt_budget"]["owner"] == "evidence"
    assert stop["prompt_budget"]["protected_bytes"] > stop["prompt_budget"]["owner_limit_bytes"]
    receipts = json.loads((tmp_path / "writer_request_receipts.json").read_bytes())
    assert [receipt["compacted"] for receipt in receipts] == [False, True]
    assert [receipt["fallback"] for receipt in receipts] == [False, True]
    assert evidence.get("writer_request_receipts") is not None
    assert "Required design coordinate" not in json.dumps(receipts)
    assert "1.34" in binding.bound and not binding.untraced_numerics
    assert "draft for researcher review" in binding.bound
