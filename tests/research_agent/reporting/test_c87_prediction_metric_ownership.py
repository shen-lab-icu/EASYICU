"""Prediction citation repair against synthetic aggregate products."""

import re
from types import SimpleNamespace

import pytest

from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.manuscript_post import rebind_prediction_metric_citations
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, CritiqueReport


def _product(store, name, *, primary=False, contents, **summary_fields):
    product = "table:model_performance" if primary else "table:calibration"
    action = "prediction.discrimination_calibration" if primary else "prediction.calibration_metrics"
    filename = f"{name}_aggregate.csv"
    summary = {
        "status": "ok",
        "deterministic_standard_analysis": "static_prediction_model",
        "method": f"deterministic_{action.replace('.', '_')}",
        "output_files": {product: filename},
        **summary_fields,
    }
    statistic = store.register_json(
        kind="statistic", description="Synthetic aggregate summary", payload=summary,
        filename=f"{name}_summary.json", evidence_id=name, produced_by_step=name,
    )
    store.register_step_summary_numerics(step_id=name, evidence_id=statistic.evidence_id, summary=summary)
    path = store.root / filename
    path.write_text(contents, encoding="utf-8")
    table = store.register_file(
        kind="table", description="Synthetic aggregate evaluation", source_path=path,
        evidence_id=f"{name}_table", produced_by_step=name, generation_mode="deterministic_standard",
    )
    step = AnalysisStep(
        step_id=name, intent="Evaluate the synthetic model.", scientific_action_id=action,
        planned_analysis_role="primary" if primary else "secondary", expected_outputs=[product],
    )
    record = {
        "step_id": name, "status": "ok", "step_summary": summary,
        "step_summary_evidence_id": statistic.evidence_id,
        "evidence_ids": [statistic.evidence_id, table.evidence_id],
    }
    return step, record


def _plan(*steps):
    return AnalysisPlan(
        research_question="Can synthetic signals predict an artificial event?",
        analysis_type="prediction_model", steps=list(steps),
    )


def _bind(store, records, plan, text, *, findings=None):
    return write_phase._bind_and_review_manuscript(
        SimpleNamespace(_evidence_enforcement_mode=store.enforcement_mode),
        critic=SimpleNamespace(review_manuscript=lambda **_: CritiqueReport(reviewer="synthetic", status="pass")),
        evidence=store, findings=[] if findings is None else findings, literature=None, per_step_records=records,
        current_evidence_names=store.current_resolvable_names(records),
        scaffold=f"# Synthetic evaluation\n\n## Results\n\n{text}\n",
        writer_error_message=None, writer_probe_mode=False, writer_probe_failed_steps=(),
        run_dir=store.root, reader_display_labels={}, manuscript_language="en", plan=plan,
    )


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer, "authoritative_writer_records", lambda self, rows, **kwargs: rows,
    )
    return EvidenceStore(tmp_path, enforcement_mode="strict")


def test_rebind_selects_the_unique_planned_registering_step(store):
    fit, fit_record = _product(store, "fit", primary=True, contents="auroc\n0.8126\n")
    calibration, calibration_record = _product(
        store, "calibrate", contents="row_role,brier_score\nsummary,0.1784\n", brier_score=0.1784,
    )
    _, off_plan_record = _product(
        store, "off_plan", contents="row_role,brier_score\nsummary,0.1784\n", brier_score=0.1784,
    )
    source = "The Brier score was 0.178 {evidence:fit}."
    text, findings = rebind_prediction_metric_citations(
        source, evidence=store, per_step_records=[fit_record, calibration_record, off_plan_record],
        plan=_plan(fit, calibration),
    )
    assert text == source.replace("{evidence:fit}", "{evidence:calibrate_table}")
    assert not [finding for finding in findings if finding.severity == "error"]


@pytest.mark.parametrize("case", ["different_owners", "ambiguous_owner", "unregistered_value"])
def test_host_replaces_a_sentence_without_one_verified_citation(store, case):
    fit, fit_record = _product(
        store, "fit", primary=True, contents="auroc,brier_score\n0.8126,0.1912\n",
    )
    calibration, calibration_record = _product(
        store, "calibrate", contents="row_role,calibration_slope\nsummary,0.91\n",
    )
    other, other_record = _product(
        store, "recalibrate", contents="row_role,calibration_slope\nsummary,0.91\n",
    )
    text = {
        "different_owners": "The AUROC was 0.813 and calibration slope was 0.91 {evidence:calibrate}.",
        "ambiguous_owner": "The calibration slope was 0.91 {evidence:fit}.",
        "unregistered_value": "The Brier score was 0.999 {evidence:fit}.",
    }[case]
    steps, records = [fit, calibration], [fit_record, calibration_record]
    if case == "ambiguous_owner":
        steps.append(other)
        records.append(other_record)
    findings = []
    result = _bind(store, records, _plan(*steps), text, findings=findings)
    assert "In the held-out evaluation" in result.bound
    assert text.split(" {evidence:")[0] not in result.bound
    assert not result.manuscript_critique.unsupported_claims
    assert not result.untraced_numerics
    assert not result.filter_loss
    assert any(
        finding.detail.get("reason_code") == "prediction_sentence_replaced_with_registered_performance"
        for finding in findings if finding.detail
    )
    assert "## Audit\n\nThe host replaced unresolved prediction claims" in result.bound
    replacement = next(line for line in result.bound.splitlines() if line.startswith("In the held-out evaluation"))
    assert {result.numeric_binding_map[key].evidence_id for key in re.findall(r"\[\^([^\]]+)\]", replacement)} == {
        "fit_table"
    }


def test_table_registered_brier_passes_the_numeric_audit(store):
    fit, fit_record = _product(
        store, "fit", primary=True, contents="auroc,brier_score\n0.8126,0.1912\n", brier_score=0.1912,
    )
    calibration, calibration_record = _product(
        store, "calibrate", contents="row_role,brier_score\nsummary,0.1784\n",
    )
    result = _bind(
        store, [fit_record, calibration_record], _plan(fit, calibration),
        "The Brier score was 0.178 {evidence:calibrate_table}.",
    )
    assert not result.manuscript_critique.unsupported_claims
    assert not result.untraced_numerics
    assert any(
        (claim.evidence_id, claim.source_field) == ("calibrate_table", "rows[0].brier_score")
        for claim in result.numeric_binding_map.values()
    )
