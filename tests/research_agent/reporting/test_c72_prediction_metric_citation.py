"""Prediction-metric citations stay on verified, plan-owned aggregate evidence."""

from types import SimpleNamespace

import pytest

from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.audits.manuscript_claims import audit_manuscript_numeric_claims
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values, rebind_prediction_metric_citations
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, CritiqueReport


def _summary(store, step, **fields):
    summary = {"status": "ok", **fields}
    record = store.register_json(
        kind="statistic", description="Synthetic aggregate", payload=summary,
        filename=f"{step}.json", evidence_id=step, produced_by_step=step,
        generation_mode="deterministic_standard",
    )
    store.register_step_summary_numerics(step_id=step, evidence_id=record.evidence_id, summary=summary)
    return {
        "step_id": step, "status": "ok", "step_summary": summary,
        "step_summary_evidence_id": record.evidence_id, "evidence_ids": [record.evidence_id],
    }


def _table(store, step, filename, csv_text):
    path = store.root / filename
    path.write_text(csv_text, encoding="utf-8")
    step_id = step["step_id"]
    record = store.register_file(
        kind="table", description="Synthetic prediction result", source_path=path,
        evidence_id=f"{step_id}_table", produced_by_step=step_id, generation_mode="deterministic_standard",
    )
    step["evidence_ids"].append(record.evidence_id)
    return record


def test_shared_metrics_rebind_to_the_planned_performance_table(tmp_path, monkeypatch):
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer, "authoritative_writer_records", lambda self, rows, **kwargs: rows,
    )
    store = EvidenceStore(tmp_path, enforcement_mode="strict")
    performance = _summary(
        store, "fit", deterministic_standard_analysis="static_prediction_model",
        output_files={"table:model_performance": "evaluation.csv"},
        prediction_validation_receipt={"result": {"summary": {"auroc": 0.81206, "brier_score": 0.1881063}}},
    )
    table = _table(store, performance, "evaluation.csv", "auroc,brier_score\n0.81206,0.1881063\n")
    calibration = _summary(
        store, "calibrate", deterministic_standard_analysis="static_prediction_model",
        method="deterministic_prediction_calibration_metrics",
        output_files={"table:calibration": "calibration.csv"},
    )
    _table(store, calibration, "calibration.csv", "row_role,brier_score\nsummary,0.1881063\n")
    resampling = _summary(
        store, "resample", deterministic_standard_analysis="static_prediction_model",
        method="deterministic_prediction_internal_validation",
        output_files={"table:validation": "validation.csv"},
    )
    _table(store, resampling, "validation.csv", "auroc\n0.81206\n")
    records = [calibration, resampling, performance]
    plan = AnalysisPlan(
        research_question="How well does the model predict the synthetic event?",
        analysis_type="prediction_model",
        steps=[AnalysisStep(
            step_id="fit", intent="Evaluate the prespecified model.", planned_analysis_role="primary",
            scientific_action_id="prediction.discrimination_calibration", expected_outputs=["table:model_performance"],
        )],
    )
    findings = []
    binding = write_phase._bind_and_review_manuscript(
        SimpleNamespace(_evidence_enforcement_mode=store.enforcement_mode),
        critic=SimpleNamespace(review_manuscript=lambda **_: CritiqueReport(reviewer="synthetic", status="pass")),
        evidence=store, findings=findings, literature=None, per_step_records=records,
        current_evidence_names=store.current_resolvable_names(records),
        scaffold=(
            "# Synthetic evaluation\n\n## Results\n\n"
            "The AUROC was 0.812 and the Brier score was 0.188 {evidence:calibrate}.\n"
        ),
        writer_error_message=None, writer_probe_mode=False, writer_probe_failed_steps=(),
        run_dir=tmp_path, reader_display_labels={}, manuscript_language="en", plan=plan,
    )
    assert not binding.manuscript_critique.unsupported_claims
    assert {claim.evidence_id for claim in binding.numeric_binding_map.values()} == {table.evidence_id}
    assert not binding.untraced_numerics
    assert any(
        (finding.detail or {}).get("reason_code") == "evidence_token_rebound_to_registered_source"
        for finding in findings
    )


def test_brier_alias_agrees_with_the_post_bind_audit(tmp_path):
    store = EvidenceStore(tmp_path, enforcement_mode="strict")
    records = [
        _summary(store, "calibrate", calibration_gap=0.188121),
        _summary(store, "fit", metrics={"statistic:brier": 0.18812061234}),
        _summary(store, "resample", brier_score=0.276),
    ]
    text = "The Brier score was 0.188121 {evidence:calibrate}."
    rebound, _ = rebind_prediction_metric_citations(text, evidence=store, per_step_records=records)
    assert rebound == text.replace("{evidence:calibrate}", "{evidence:fit}")
    bound = store.bind_manuscript(rebound, per_step_records=records)
    bound, claims, untraced = bind_numeric_values(bound, evidence=store, per_step_records=records)
    assert {claim.source_field for claim in claims.values()} == {"metrics.statistic:brier"}
    assert not untraced
    assert not audit_manuscript_numeric_claims(bound, per_step_records=records)


@pytest.mark.parametrize(("printed", "reason"), [
    ("0.188", "evidence_token_rebound_to_registered_source"),
    ("0.189", "no_registered_metric_value"),
], ids=("even_tie", "odd_tie"))
def test_metric_requires_half_even_match_at_printed_precision(tmp_path, printed, reason):
    store = EvidenceStore(tmp_path, enforcement_mode="strict")
    records = [_summary(store, "calibrate", calibration_gap=0.189), _summary(store, "fit", brier_score=0.1885)]
    text = f"The Brier score was {printed} {{evidence:calibrate}}."
    rebound, findings = rebind_prediction_metric_citations(text, evidence=store, per_step_records=records)
    assert [finding.detail["reason_code"] for finding in findings] == [reason]
    if reason == "no_registered_metric_value":
        assert rebound == text and findings[0].severity == "error"
    else:
        assert rebound == text.replace("{evidence:calibrate}", "{evidence:fit}")
