"""Exercise verified prediction interpretations through manuscript delivery."""

import csv
import hashlib
import json
import re
import shutil
import subprocess
from types import SimpleNamespace

import pandas as pd
import pytest
from matplotlib.figure import Figure

from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.execution.runners.robustness_figure_executor import (
    _draw_specification_table,
    _validated_rows,
)
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.prediction_report_facts import audit_registered_manuscript_numeric_claims
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, ResearchContext


def _prediction(root, slope, intercept, *, secondary=False, window=False):
    store = EvidenceStore(root, enforcement_mode="strict")
    context = ResearchContext.model_validate({
        "research_question": "Predict an unplanned return visit.",
        "cohort": {"cohort_name": "synthetic", "database": "miiv", "n_stays": 100,
                   "provenance": {"analysis_unit": "icu_stay"}},
        "target_outcome": "return_event",
        "variables": [{"name": "return_event", "dtype": "bool", "description": "return visit",
                       **({"analysis_window": "followup"} if window else {})}],
        "time_windows": [{"name": "followup", "end_hours": 120}] if window else [],
    })
    steps = [AnalysisStep(
        step_id="model", intent="Fit a model for return visits.", planned_analysis_role="primary",
        method="L2-penalised logistic regression", expected_outputs=["table:model_performance"],
    )]
    if secondary:
        steps.append(AnalysisStep(
            step_id="calibration", intent="Assess held-out calibration.", planned_analysis_role="secondary",
            scientific_action_id="prediction.calibration_metrics", expected_outputs=["table:calibration"],
        ))
    plan = AnalysisPlan(
        research_question=context.research_question, analysis_type="prediction_model", steps=steps,
        display_labels={"return_event": "return visit"},
    )
    for name, obj, producer in (("analysis_plan", plan, "planner"), ("research_context", context, "pipeline")):
        store.register_json(kind="log", description="Synthetic registered input",
                            payload=obj.model_dump(mode="json"), filename=f"{name}.json", evidence_id=name,
                            producer=producer, generation_mode="system")

    def register(step, filename, row, summary):
        path = root / filename
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        table = store.register_file(
            kind="table", description="Synthetic aggregate", source_path=path, evidence_id=f"{step}_table",
            produced_by_step=step, generation_mode="deterministic_standard",
        )
        result = store.register_json(
            kind="statistic", description="Synthetic aggregate", payload=summary, filename="step_summary.json",
            evidence_id=f"{step}_summary", produced_by_step=step, generation_mode="deterministic_standard",
        )
        return {"step_id": step, "status": "ok", "step_summary": summary,
                "step_summary_evidence_id": result.evidence_id, "evidence_ids": [result.evidence_id, table.evidence_id]}

    metrics = {"calibration_slope": slope, "calibration_intercept": intercept, "brier_score": 0.147}
    base_summary = {"status": "ok", "deterministic_standard_analysis": "static_prediction_model"}
    records = [register("model", "prediction_performance.csv", {
        "model": "logistic_regression_l2", "auroc": 0.811, **metrics,
    }, {**base_summary, "output_files": {"table:model_performance": "prediction_performance.csv"}})]
    if secondary:
        records.append(register("calibration", "calibration_assessment.csv", {
            "row_role": "summary", **metrics, "calibration_slope": slope + 0.0000001,
            "calibration_intercept": intercept - 0.0000001,
        }, {**base_summary, "method": "deterministic_prediction_calibration_metrics",
            "input_bindings": [{"input_key": "table:model_performance", "loaded": True,
                                "evidence_id": "model_table", "sha256": store.get("model_table").sha256}],
            "output_files": {"table:calibration": "calibration_assessment.csv"}}))
    return store, context, plan, records


def _prepare(root, monkeypatch, run, *, scaffold=None):
    store, context, plan, records = run
    monkeypatch.setattr(RegisteredOutputEnvelopeConsumer, "authoritative_writer_records",
                        lambda self, records, **kwargs: records)
    failure = {"reason_code": "writer_provider_failed", "stage": "write"} if scaffold is None else None
    draft_input = write_phase._DraftStageResult(
        current_verified_evidence_records=store.current_verified_records(records),
        current_evidence_names=store.current_resolvable_names(records), manuscript_packet=None,
        writer_error_message="Synthetic Writer outage" if failure else None,
        scaffold=scaffold or "", writer_failure=failure,
    )
    monkeypatch.setattr(write_phase, "_draft_manuscript", lambda *args, **kwargs: draft_input)
    pipeline = SimpleNamespace(
        _evidence_enforcement_mode=store.enforcement_mode, _enable_latex=False, _enable_pdf_render=True,
        _latex_draft_watermark=False, _latex_venue_template="article", _enable_causal_audit=False,
        _enable_reporting_checklist=False, _enable_reviewer_round=False,
    )
    findings = []
    draft, binding = write_phase._draft_bind_and_repair_manuscript(
        pipeline, context=context, agent_context=context, evidence=store, findings=findings, literature=None,
        per_step_records=records, plan_result=SimpleNamespace(resume_state=None),
        execute_result=SimpleNamespace(plan=plan), critic=None, role_resolver=None,
        prompt_version="test", runtime_state=None, run_dir=root, run_id="synthetic", run_language="en",
        writer_probe_mode=False, writer_probe_failed_steps=(), emit_progress=lambda *a, **k: None,
    )
    binding, stop = write_phase._prepare_manuscript_delivery(
        pipeline, binding=binding, draft=draft, context=context, plan=plan, evidence=store, run_dir=root,
        findings=findings, literature=None, per_step_records=records, language="en",
    )
    return pipeline, binding, stop, findings


def _pdf(root, monkeypatch, run, *, scaffold=None):
    pipeline, binding, stop, findings = _prepare(root, monkeypatch, run, scaffold=scaffold)
    assert stop is None
    assert not binding.untraced_numerics
    return _publish_pdf(root, run, binding.bound, binding.bound_path, pipeline, findings)


def _publish_pdf(root, run, bound, bound_path, pipeline, findings):
    assert shutil.which("pdftotext") and (shutil.which("latexmk") or shutil.which("tectonic"))
    store, context, plan, records = run
    write_phase._publish_and_audit_manuscript(
        pipeline, bound=bound, bound_path=bound_path, context=context, plan=plan,
        current_verified_evidence_records=store.current_verified_records(records), evidence=store,
        findings=findings, literature=None, manuscript_authors=None, manuscript_title="Synthetic follow-up",
        per_step_records=records, repro_envelope=None, run_dir=root, run_id="synthetic",
        emit_progress=lambda *a, **k: None,
    )
    receipt = json.loads((root / "manuscript_pdf_receipt.json").read_bytes())
    assert receipt["bound_manuscript_sha256"] == hashlib.sha256(bound.encode()).hexdigest()
    result = subprocess.run(["pdftotext", str(root / "manuscript_scaffold.pdf"), "-"],
                            check=True, capture_output=True, text=True)
    return " ".join(result.stdout.split())


@pytest.mark.parametrize(
    ("slope", "intercept", "slope_description", "intercept_description"),
    [
        (1.002, -0.002, "close to the ideal value of one", "close to the ideal value of zero"),
        (0.80, -0.20, "below the ideal value of one, consistent with overfitting",
         "below the ideal value of zero"),
        (1.25, 0.20, "above the ideal value of one", "above the ideal value of zero"),
    ],
    ids=["near", "below", "above"],
)
def test_reader_pdf_interprets_calibration(tmp_path, monkeypatch, slope, intercept, slope_description,
                                           intercept_description):
    pdf = _pdf(tmp_path, monkeypatch, _prediction(tmp_path, slope, intercept))
    assert f"calibration slope was {slope_description}" in pdf
    assert f"calibration intercept was {intercept_description}" in pdf


def test_writer_direction_contradicting_bound_calibration_is_rejected(tmp_path):
    store, _, _, records = _prediction(tmp_path, 0.80, -0.20)
    scaffold = "## Results\n\nThe calibration slope was 0.80, higher than the ideal {evidence:model_table}."
    bound = store.bind_manuscript(scaffold, per_step_records=records)
    bound, claims, untraced = bind_numeric_values(
        bound, evidence=store, per_step_records=records, enforcement_mode=store.enforcement_mode,
    )
    assert claims and not untraced
    findings = audit_registered_manuscript_numeric_claims(bound, store, records)
    assert any((finding.detail or {}).get("reason") == "prediction_direction_contradicts_registered_value"
               and finding.severity == "error" for finding in findings)


def test_reader_pdf_names_the_executed_estimator(tmp_path, monkeypatch):
    pdf = _pdf(tmp_path, monkeypatch, _prediction(tmp_path, 1.002, -0.002))
    methods = re.split(r"\b\d+ Methods\b", pdf, maxsplit=1)[1].split("Results", 1)[0]
    assert "L2-penalised logistic regression" in methods


def test_reader_pdf_reports_shared_calibration_once(tmp_path, monkeypatch):
    pdf = _pdf(tmp_path, monkeypatch, _prediction(tmp_path, 1.002, -0.002, secondary=True))
    results = re.split(r"\b\d+ Results\b", pdf, maxsplit=1)[1].split("Discussion", 1)[0]
    assert results.count("calibration slope was 1.002") == 1
    assert results.count("calibration intercept was") == 1
    assert results.count("Brier score was") == 1


def _register_figure(root, run, figure, *, role="model_performance"):
    store, _, _, records = run
    path = root / "exhibit.pdf"
    figure.savefig(path)
    legend = store.register_json(
        kind="log", description="Synthetic figure contract", filename="exhibit.figure_contract.json",
        evidence_id="figure_contract", produced_by_step="plot", generation_mode="deterministic_standard",
        payload={"figure_id": "figure:exhibit", "core_claim": "Held-out validation",
                 "reader_caption": "Performance in the validation partition.",
                 "panels": [{"panel_id": "A", "title": "Validation", "claim": "Held-out evaluation",
                             "role": role, "metadata": {"placement": "main"}}]},
    )
    exhibit = store.register_file(
        kind="figure", description="Synthetic exhibit", source_path=path, evidence_id="exhibit",
        produced_by_step="plot", generation_mode="deterministic_standard", inputs=[legend.evidence_id],
        metadata={"contract_evidence_id": legend.evidence_id},
    )
    records.append({"step_id": "plot", "status": "ok", "evidence_ids": [exhibit.evidence_id, legend.evidence_id]})


def _publish_scaffold(root, run, scaffold):
    store, _, _, records = run
    bound = store.bind_manuscript(scaffold, per_step_records=records)
    bound, _, untraced = bind_numeric_values(bound, evidence=store, per_step_records=records,
                                             enforcement_mode=store.enforcement_mode)
    assert not untraced
    path = root / "manuscript_scaffold_bound.md"
    path.write_text(bound)
    pipeline = SimpleNamespace(
        _enable_latex=True, _enable_pdf_render=True, _latex_draft_watermark=True,
        _latex_venue_template="article", _enable_causal_audit=False,
        _enable_reporting_checklist=False, _enable_reviewer_round=False,
    )
    return _publish_pdf(root, run, bound, path, pipeline, [])


def test_reader_pdf_integrates_a_bare_figure_reference(tmp_path):
    run = _prediction(tmp_path, 1.002, -0.002)
    figure = Figure()
    figure.add_subplot().plot([0, 1], [0, 1])
    _register_figure(tmp_path, run, figure)
    pdf = _publish_scaffold(tmp_path, run, "# Follow-up\n\n## Results\n\n"
                            "The validation partition evaluated model discrimination {evidence:model_table}.\n\n"
                            "See Figure 1 {evidence:figure_contract}.\n")
    assert "evaluated model discrimination (Figure 1)." in pdf
    assert "See Figure 1." not in pdf


def test_reader_pdf_deduplicates_abstract_background_and_introduction(tmp_path):
    run = _prediction(tmp_path, 1.002, -0.002)
    repeated = "Unplanned return visits are an outcome of interest after discharge."
    pdf = _publish_scaffold(tmp_path, run, f"# Follow-up\n\n## Abstract\n\n**Background:** {repeated}\n\n"
                            f"## Introduction\n\n{repeated} The cohort covered an outpatient pathway.\n")
    assert pdf.count(repeated) == 1
    assert "The cohort covered an outpatient pathway." in pdf


def test_reader_pdf_names_prediction_figure_endpoint_window(tmp_path):
    run = _prediction(tmp_path, 1.002, -0.002, window=True)
    figure = Figure()
    figure.add_subplot().plot([0, 1], [0, 1])
    _register_figure(tmp_path, run, figure, role="calibration")
    pdf = _publish_scaffold(tmp_path, run, "# Follow-up\n\n## Results\n\nSee Figure 1 {evidence:figure_contract}.\n")
    assert "Prediction endpoint: return visit within 5 days of ICU admission." in pdf


def test_reader_pdf_labels_a_robustness_specification(tmp_path):
    run = _prediction(tmp_path, 1.002, -0.002)
    figure = Figure()
    rows, scale, _ = _validated_rows(pd.DataFrame([{
        "axis": "missing", "spec_id": "synthetic_refit", "spec_label": "synthetic_refit",
        "effect_scale": "odds_ratio", "point_estimate": 1.32, "ci_low": 1.1, "ci_high": 1.5,
        "converged": True,
    }]))
    _draw_specification_table(figure.add_subplot(), rows, scale, False, None)
    _register_figure(tmp_path, run, figure, role="robustness")
    pdf = _publish_scaffold(tmp_path, run, "# Follow-up\n\n## Results\n\nSee Figure 1 {evidence:figure_contract}.\n")
    assert "Missing-data specification" in pdf
    assert "Unnamed study label" not in pdf


def test_reader_pdf_reports_the_registered_continuous_effect(tmp_path, monkeypatch):
    store = EvidenceStore(tmp_path, enforcement_mode="strict")
    context = ResearchContext.model_validate({
        "research_question": "Study queue rank and follow-up duration.",
        "cohort": {"cohort_name": "synthetic", "database": "miiv", "n_stays": 100},
        "target_outcome": "return_event", "primary_exposure": "queue_rank",
        "variables": [
            {"name": "queue_rank", "dtype": "int", "description": "queue rank"},
            {"name": "follow_duration", "dtype": "float", "description": "follow-up duration", "unit": "hours"},
            {"name": "return_event", "dtype": "bool", "description": "return visit"},
        ],
    })
    step = AnalysisStep(
        step_id="trend", intent="Estimate the trend across queue ranks.", planned_analysis_role="secondary",
        method="ordinal_stratified_descriptive_analysis", inputs=["queue_rank", "follow_duration"],
        expected_outputs=["table:ordered_stratified_outcomes", "table:ordinal_trend"],
    )
    primary = AnalysisStep(step_id="model", intent="Estimate the return visit association.",
                           planned_analysis_role="primary", expected_outputs=["table:association_summary"])
    plan = AnalysisPlan(research_question=context.research_question, analysis_type="association_study", steps=[primary, step],
                        display_labels={"follow_duration": "follow-up duration", "queue_rank=1": "Early queue",
                                        "queue_rank=2": "Later queue"})
    for name, obj, producer in (("analysis_plan", plan, "planner"), ("research_context", context, "pipeline")):
        store.register_json(kind="log", description="Synthetic registered input",
                            payload=obj.model_dump(mode="json"), filename=f"{name}.json", evidence_id=name,
                            producer=producer, generation_mode="system")
    summary = {
        "interpretation_class": "ordered_stratified_secondary", "status": "ok",
        "ordered_stratified_contract": {
            "execution_owner": "ordered_stratified_executor_v1", "ordered_exposure_column": "queue_rank",
            "continuous_outcome_column": "follow_duration", "ordered_levels": [1, 2],
        },
        "reportable_secondary_results": {
            "schema_version": "easyicu.ordered_stratified_reporting/2",
            "interpretation_ceiling": "secondary_association_not_causal",
            "ordered_exposure": "queue_rank", "continuous_outcome": "follow_duration",
            "continuous_level_summaries": [
                {"level": 1, "n": 60, "median": 7, "q25": 3, "q75": 8},
                {"level": 2, "n": 40, "median": 12, "q25": 9, "q75": 15},
            ],
            "continuous_trend": {"test_id": "jonckheere_terpstra", "adjustment": "crude",
                                 "effect_size_name": "cross_group_concordance_minus_discordance",
                                 "effect_size": 0.317},
        },
    }
    evidence = store.register_json(kind="statistic", description="Synthetic ordered result",
                                   payload=summary, filename="step_summary.json", evidence_id="trend_summary",
                                   produced_by_step="trend", generation_mode="deterministic_standard")
    store.register_step_summary_numerics(step_id="trend", evidence_id=evidence.evidence_id, summary=summary)
    records = [{"step_id": "trend", "status": "ok", "step_summary": summary,
                "step_summary_evidence_id": evidence.evidence_id, "evidence_ids": [evidence.evidence_id]}]
    estimate = {
        "status": "ok", "interpretation_class": "adjusted_association", "effect_scale": "odds_ratio",
        "primary_estimate": 1.34, "odds_ratio": 1.34, "ci_lower": 1.12, "ci_upper": 1.60,
        "primary_estimate_interval": [1.12, 1.60], "analysis_role": "primary", "analysis_set": "complete_case",
        "exposure": "queue_rank", "outcome": "return_event",
    }
    source = store.register_json(kind="statistic", description="Synthetic primary estimate", payload=estimate,
                                 filename="step_summary.json", evidence_id="primary_summary", produced_by_step="model",
                                 generation_mode="deterministic_standard")
    store.register_step_summary_numerics(step_id="model", evidence_id=source.evidence_id, summary=estimate)
    assert store.register_step_summary_scientific_claims(step_id="model", evidence_id=source.evidence_id, summary=estimate)
    records.append({"step_id": "model", "status": "ok", "step_summary": estimate,
                    "step_summary_evidence_id": source.evidence_id, "evidence_ids": [source.evidence_id]})
    pdf = _pdf(tmp_path, monkeypatch, (store, context, plan, records))
    assert "effect size for follow-up duration was 0.317" in pdf
    assert "cross-group concordance minus discordance" in pdf
