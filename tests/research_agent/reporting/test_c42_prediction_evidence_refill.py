"""Synthetic coverage for host repair of prediction manuscript authority."""

from types import SimpleNamespace

import pytest

from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.manuscript_quality import _sections
from easyicu.research_agent.reporting.manuscript_surface import render_reader_manuscript
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, CritiqueReport


@pytest.fixture(autouse=True)
def _synthetic_writer_records(monkeypatch):
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer, "authoritative_writer_records",
        lambda self, rows, **kwargs: rows,
    )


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


def _bind(store, records, body, *, plan=None, refill=()):
    findings = []
    binding = write_phase._bind_and_review_manuscript(
        SimpleNamespace(_evidence_enforcement_mode=store.enforcement_mode),
        critic=SimpleNamespace(review_manuscript=lambda **_: CritiqueReport(
            reviewer="synthetic", status="pass",
        )),
        evidence=store, findings=findings, literature=None, per_step_records=records,
        current_evidence_names=store.current_resolvable_names(records),
        scaffold="# Synthetic prediction study\n\n" + body, writer_error_message=None,
        writer_probe_mode=False, writer_probe_failed_steps=(), run_dir=store.root,
        reader_display_labels=plan.display_labels if plan else {}, manuscript_language="en",
        plan=plan, host_refill_sections=refill,
    )
    return binding, [finding.detail or {} for finding in findings]


def _metric_binding(tmp_path, *owners):
    store = EvidenceStore(tmp_path, enforcement_mode="strict")
    # The ordinary value matcher can resolve an unrelated, same-valued field
    # on the cited record, which makes the metric-specific audit essential.
    records = [_summary(store, "audit_step", calibration_gap=0.193)]
    records.extend(_summary(store, f"estimate_{label}", **fields) for label, fields in owners)
    return _bind(store, records, (
        "## Results\n\n"
        "The Brier score was 0.19 {evidence:audit_step}.\n"
    ))


def test_unique_rounded_metric_owner_rebinds_and_records_open_item(tmp_path):
    binding, details = _metric_binding(tmp_path, ("red", {"brier_score": 0.1881}))
    results = _sections(binding.bound)["Results"]
    assert "estimate_red" in results and "audit_step" not in results
    assert {claim.source_field for claim in binding.numeric_binding_map.values()} == {"brier_score"}
    assert binding.untraced_numerics == ()
    assert any(
        item["code"] == "evidence_token_rebound_to_registered_source"
        for detail in details for item in detail.get("editorial_open_items", ())
    )


@pytest.mark.parametrize(("reason", "owners"), [
    ("ambiguous_registered_metric_owner", (
        ("red", {"brier_score": 0.1881}),
        ("blue", {"brier_score": 0.1911}),
    )),
    ("no_registered_metric_value", (("red", {"average_precision": 0.19}),)),
    ("no_registered_metric_value", (("red", {"brier_score": 0.201}),)),
], ids=("ambiguous", "wrong_metric", "wrong_value"))
def test_no_unique_exact_metric_owner_stays_blocked(tmp_path, reason, owners):
    binding, details = _metric_binding(tmp_path, *owners)
    assert binding.manuscript_critique.status == "blocked"
    assert any(detail.get("reason_code") == reason for detail in details)
    assert "audit_step" in _sections(binding.bound)["Results"]


def test_prediction_refill_interprets_the_registered_primary_evaluation(tmp_path):
    store = EvidenceStore(tmp_path, enforcement_mode="strict")
    record = _summary(
        store, "fit_model", deterministic_standard_analysis="static_prediction_model",
        output_files={"table:model_performance": "synthetic_performance.csv"},
    )
    source = tmp_path / "synthetic_performance.csv"
    source.write_text(
        "auroc,auroc_ci_low,auroc_ci_high,brier_score,calibration_intercept,calibration_slope\n"
        "0.82,0.72,0.91,0.19,0,0.83\n",
        encoding="utf-8",
    )
    table = store.register_file(
        kind="table", description="Synthetic aggregate performance", source_path=source,
        evidence_id="synthetic_performance", produced_by_step="fit_model",
        generation_mode="deterministic_standard",
    )
    record["evidence_ids"].append(table.evidence_id)
    plan = AnalysisPlan(
        research_question="How well can the model predict the synthetic outcome?",
        analysis_type="prediction_model",
        endpoint={
            "name": "synthetic_event", "kind": "binary", "levels": [0, 1],
            "absence_semantics": "no_absent_rows",
        },
        display_labels={"synthetic_event": "synthetic event"},
        steps=[AnalysisStep(
            step_id="fit_model", intent="Evaluate the primary model.",
            planned_analysis_role="primary",
            scientific_action_id="prediction.discrimination_calibration",
            expected_outputs=["table:model_performance"],
        )],
    )
    binding, _ = _bind(store, [record], (
        "## Results\n\n### Model performance\n\n"
        "## Conclusion\n\nIndependent validation is required.\n"
    ), plan=plan, refill=("conclusion",))
    conclusion = _sections(render_reader_manuscript(binding.bound))["Conclusion"]
    assert "synthetic event" in conclusion
    assert "more often than chance" in conclusion
    assert "calibration slope was below the ideal" in conclusion
    assert "Independent validation is required." in conclusion
    assert not any(character.isdigit() for character in conclusion)
    assert "synthetic_performance" in _sections(binding.bound)["Conclusion"]
    assert binding.untraced_numerics == ()
