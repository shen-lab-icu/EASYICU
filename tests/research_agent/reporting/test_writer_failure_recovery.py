"""A stopped Writer leaves a redacted receipt and an evidence-bound draft."""

import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.bounded_repair import DEFAULT_REPAIR_ATTEMPTS
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.providers.structured_retry import automatic_retry_scope
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.completion import completion_outcomes
from easyicu.research_agent.reporting.manuscript_quality import _sections
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, CritiqueReport, ResearchContext
from easyicu.webserver.agent_pipeline_runs import _gate_from_axes, completed_run_needs_report_rewrite
from easyicu.webserver.pi_copilot.workflow import build_research_workflow_snapshot
from easyicu.webserver.stop_next_actions import project_stop_next_actions
from easyicu.webserver.study_contexts import scientific_configuration_sha256


PRIVATE_MARKER = "synthetic-private-provider-echo"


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


def _draft_and_bind(root, provider, monkeypatch):
    evidence, context, plan, records = _registered_run(root)
    monkeypatch.setattr(write_phase, "_rehydrate_step_numeric_authority", lambda **_: None)
    monkeypatch.setattr(write_phase, "_ensure_unsigned_novelty_positioning_packet", lambda **_: None)
    monkeypatch.setattr(write_phase, "_build_and_register_writer_evidence_digest", lambda *a, **k: "")
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer, "authoritative_writer_records",
        lambda self, records, **kwargs: records,
    )
    critic = SimpleNamespace(review_manuscript=lambda **_: CritiqueReport(status="pass", reviewer="Synthetic"))
    pipeline = SimpleNamespace(
        _enable_nature_writing_skill=False, _user_extension_activation=SimpleNamespace(writing_advisory=""),
        _writer_digest_widened=False, _evidence_enforcement_mode=evidence.enforcement_mode,
    )
    findings = []
    _, binding = write_phase._draft_bind_and_repair_manuscript(
        pipeline, context=context, agent_context=context, evidence=evidence, findings=findings,
        literature=None, per_step_records=records, plan_result=SimpleNamespace(resume_state=None),
        execute_result=SimpleNamespace(plan=plan), critic=critic, role_resolver=lambda _: provider,
        prompt_version="test", runtime_state=SimpleNamespace(semantics=None), run_dir=root,
        run_id="synthetic", run_language="en", writer_probe_mode=False, writer_probe_failed_steps=(),
        emit_progress=lambda *a, **k: None,
    )
    return binding, findings


def test_writer_failure_retries_and_delivers_registered_facts(tmp_path, monkeypatch):
    provider = ScriptedMockLLMClient([TimeoutError(PRIVATE_MARKER)], repeat_last=True)
    binding, findings = _draft_and_bind(tmp_path, provider, monkeypatch)

    assert len(provider.calls) == 1 + DEFAULT_REPAIR_ATTEMPTS
    receipt = (tmp_path / "diagnostics/research_pipeline_failure.json").read_text(encoding="utf-8")
    assert PRIVATE_MARKER not in receipt
    assert all(PRIVATE_MARKER not in finding.message for finding in findings)
    failure = json.loads(receipt)["typed_failure"]
    assert failure == {
        "stage": "write", "reason_code": "writer_provider_failed",
        "attempt_count": len(provider.calls), "provider_outcome": "timeout",
    }
    sections = _sections(binding.bound)
    assert "analysis_plan.json" in sections["Methods"]
    assert "1.34" in sections["Results"]
    assert "1.34" in sections["Abstract"]
    assert "Conclusion" in sections and sections["Conclusion"]
    assert not binding.untraced_numerics
    assert "draft for researcher review" in binding.bound
    assert binding.manuscript_critique.status == "needs_revision"
    editorial = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert editorial["delivered_with_open_items"]["delivered"] is True
    assert any(item["code"] == failure["reason_code"] for item in editorial["delivered_with_open_items"]["items"])


@pytest.mark.parametrize(
    ("responses", "code", "provider_outcome"),
    [(["  "], "writer_empty_output", "empty_output"),
     (["# A synthetic study", "## Abstract"], "writer_validation_failed", "section_validation")],
)
def test_writer_names_empty_and_invalid_output(tmp_path, monkeypatch, responses, code, provider_outcome):
    provider = ScriptedMockLLMClient(responses, repeat_last=True)
    with automatic_retry_scope(disabled=True):
        _draft_and_bind(tmp_path, provider, monkeypatch)
    receipt = json.loads((tmp_path / "diagnostics/research_pipeline_failure.json").read_text(encoding="utf-8"))
    assert receipt["typed_failure"]["reason_code"] == code
    assert receipt["typed_failure"]["provider_outcome"] == provider_outcome
    assert receipt["typed_failure"]["attempt_count"] == 1
    assert len(provider.calls) == len(responses)


def test_writer_failure_outcome_uses_the_report_only_action():
    failure = {
        "stage": "write", "reason_code": "writer_provider_failed",
        "attempt_count": 4, "provider_outcome": "timeout",
    }
    axes = {
        "execution_complete": True, "analysis_validated": True, "numeric_verified": True,
        "manuscript_draft_with_open_items": True, "writer_stop": failure,
    }
    outcomes = completion_outcomes(axes)
    manuscript = outcomes["manuscript_outcome"]
    assert manuscript["status"] == "draft_with_open_items"
    assert manuscript["reason_code"] == failure["reason_code"]
    assert manuscript["forward_action"] == "Write the report again"
    assert completed_run_needs_report_rewrite({"run_status": "completed", **outcomes})
    gate = _gate_from_axes(axes, pending=False)
    assert project_stop_next_actions(gate, report_rewrite_available=False) == []
    (action,) = project_stop_next_actions(gate, report_rewrite_available=True)
    assert action["kind"] == "regenerate_manuscript"
    assert action["params"]["route"] == "report_only"

    study = {
        "id": "synthetic_writer_failure", "revision": 1, "question": "Describe the synthetic study.",
        "data_source": {"database": "miiv"},
    }
    workflow = build_research_workflow_snapshot(
        study=study, active_export_present=False, active_job=None,
        latest_run={
            "run_id": "synthetic_run", "run_type": "full", "engine": "easyicu.research_agent.pipeline",
            "run_status": "completed", "gate_status": gate["status"], "gate_reason": gate["reason"],
            "gate_detail": gate["detail"], "gate_checks": axes, **outcomes,
            "scientific_configuration_sha256": scientific_configuration_sha256(study),
            "artifact_names": [
                "source_run_manifest.json", "agent_plan.json", "evidence_ledger.json",
                "result_tables.json", "manuscript_draft.json",
            ],
        },
    )
    assert workflow.report_rewrite_available
    assert [item.kind for item in workflow.next_actions] == ["regenerate_manuscript"]
