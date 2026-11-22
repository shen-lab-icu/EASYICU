"""Synthetic regressions for host provenance and plan-owned result reporting."""

from statistics import NormalDist
from types import SimpleNamespace

import pytest

from easyicu import official_demo_sources
from easyicu.research_agent.agents.roles import CriticAgent
from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementError,
    EvidenceEnforcementMode,
    EvidenceStore,
)
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.descriptive_report_facts import (
    compile_primary_counts_only_report_facts,
    render_descriptive_report_claims,
    writer_question_coverage,
)
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.manuscript_quality import audit_manuscript_quality
from easyicu.research_agent.reporting.manuscript_result_structure import required_result_subsections
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, CohortDescriptor, ResearchContext

from tests.support.descriptive_report_fixtures import DRAFT, LABELS, _observed, _plan


def test_critic_accepts_the_host_demo_release_projection(tmp_path, monkeypatch):
    release = SimpleNamespace(
        id="example_demo_v3_2", title="Example Registry Demo", version="3.2",
        database="example", landing_page="https://archive.example/release/", archive_sha256="a" * 64,
    )
    monkeypatch.setattr(official_demo_sources, "SOURCE_BY_ID", {release.id: release})
    context = ResearchContext(
        research_question="How did the example signal vary?", variables=[],
        cohort=CohortDescriptor(cohort_name="Example", database=release.database, n_stays=120,
                                provenance={"source_identity": {
                                    "database": release.database, "registration_id": "example_registration",
                                    "source_id": release.id, "version": release.version,
                                    "archive_sha256": release.archive_sha256,
                                }}),
    )
    store = EvidenceStore(tmp_path, enforcement_mode="strict")
    critic = CriticAgent()

    binding = write_phase._bind_and_review_manuscript(
        SimpleNamespace(_evidence_enforcement_mode=EvidenceEnforcementMode.STRICT),
        critic=critic, evidence=store, findings=[], literature=None, per_step_records=[],
        current_evidence_names=[], scaffold=(
            "# Signal variation\n\n## Abstract\n\n**Methods:** We described variation within stays.\n\n"
            "## Methods\n\n### Study design and cohort\n\nWe included eligible admissions.\n\n"
            "## Discussion\n\nWe used the registered study export.\n\n"
        ), writer_error_message=None, writer_probe_mode=True, writer_probe_failed_steps=(),
        run_dir=tmp_path, reader_display_labels={}, manuscript_language="en", context=context,
    )
    assert "official demo release" in binding.bound
    assert not binding.untraced_numerics
    assert not binding.manuscript_critique.unsupported_claims
    unverified = "Data source: Predictor performance was robust."
    assert critic.review_manuscript(scaffold=unverified, available_evidence_ids=[]).unsupported_claims


def _register_result(store, step, summary, table=None):
    summary_id = f"{step}_summary"
    store.register_json(kind="statistic", description="Synthetic aggregate summary", payload=summary,
                        filename="step_summary.json", evidence_id=summary_id, produced_by_step=step,
                        generation_mode="deterministic_standard")
    active = [summary_id]
    if table is not None:
        filename, = summary["output_files"].values()
        table_id = f"{step}_table"
        store.register_text(kind="table", filename=filename, text=table, evidence_id=table_id,
                            description="Synthetic aggregate table", produced_by_step=step,
                            generation_mode="deterministic_standard")
        active.append(table_id)
    return {"step_id": step, "status": "ok", "step_summary": summary,
            "step_summary_evidence_id": summary_id, "evidence_ids": active}


def _compile(store, records, plan):
    return compile_primary_counts_only_report_facts(
        records, evidence=store, reader_display_labels=LABELS, plan=plan, include_repair_facts=True,
    )


def test_prediction_secondary_headings_follow_the_plan_and_carry_registered_results(tmp_path, monkeypatch):
    monkeypatch.setattr(RegisteredOutputEnvelopeConsumer, "authoritative_writer_records",
                        lambda self, records, **kwargs: records)
    store = EvidenceStore(tmp_path, enforcement_mode="strict")
    plan = AnalysisPlan(research_question="Can we predict the synthetic outcome?", analysis_type="prediction_model",
                        steps=[AnalysisStep(step_id="model", intent="Predict the outcome.",
                                            expected_outputs=["table:model_performance"],
                                            planned_analysis_role="primary")])
    draft = ("# Prediction\n\n## Results\n\n### Cohort characteristics\n\nThe cohort was described.\n\n"
             "### Model performance\n\nHeld-out discrimination was evaluated.\n")
    assert "Secondary analyses" not in required_result_subsections(plan)
    assert all("Secondary analyses" not in finding.excerpts
               for finding in audit_manuscript_quality(draft, analysis_plan=plan).findings)
    primary_only = plan.model_copy(deep=True)

    outputs = (
        ("calibration_metrics", "table:calibration", "secondary",
         "row_role,brier_score,calibration_intercept,calibration_slope\nsummary,0.17,-0.12,0.83\n",
         "the Brier score was 0.17"),
        ("internal_validation", "table:validation", "secondary",
         "auroc,bootstrap_auroc_corrected\n0.78,0.73\n", "optimism-corrected AUROC was 0.73"),
        ("decision_curve", "table:clinical_utility", "sensitivity",
         "threshold,net_benefit_model\n0.1,0.21\n0.3,-0.04\n", "net benefit ranged from -0.04 to 0.21"),
    )
    records = []
    for action, product, role, table, _ in outputs:
        step = AnalysisStep(step_id=action, intent="Evaluate the registered predictions.",
                            planned_analysis_role=role, scientific_action_id=f"prediction.{action}",
                            inputs=["table:prediction_scores"], expected_outputs=[product])
        plan.steps.append(step)
        records.append(_register_result(store, action, {
            "status": "ok", "deterministic_standard_analysis": "static_prediction_model",
            "method": f"deterministic_prediction_{action}", "output_files": {product: f"{action}.csv"},
        }, table))

    assert "Secondary analyses" not in render_descriptive_report_claims(
        draft, _compile(store, records, primary_only),
    )
    facts = _compile(store, records, plan)
    rendered = render_descriptive_report_claims(draft, facts)
    assert "### Secondary analyses\n" in rendered
    secondary, sensitivity = rendered.split("### Secondary analyses\n", 1)[1].split(
        "### Sensitivity and subgroup analyses\n", 1,
    )
    for action, _, role, _, phrase in outputs:
        assert phrase in (secondary if role == "secondary" else sensitivity)
        assert f"{{evidence:{action}_table}}" in rendered
    bound = store.bind_manuscript(rendered, per_step_records=records)
    assert not bind_numeric_values(bound, evidence=store, per_step_records=records)[2]
    with pytest.raises(EvidenceEnforcementError):
        bind_numeric_values(bound.replace("0.17", "0.19"), evidence=store, per_step_records=records)

    inactive = [{**row, "evidence_ids": [row["step_summary_evidence_id"]]} for row in records]
    without_results = render_descriptive_report_claims(draft, _compile(store, inactive, plan))
    assert any("Secondary analyses" in finding.excerpts
               for finding in audit_manuscript_quality(without_results, analysis_plan=plan).findings)


def test_clustered_descriptive_exposure_shares_are_refilled_without_a_writer_token(tmp_path, monkeypatch):
    monkeypatch.setattr(RegisteredOutputEnvelopeConsumer, "authoritative_writer_records",
                        lambda self, records, **kwargs: records)
    store = EvidenceStore(tmp_path, enforcement_mode="strict")
    summary = _observed()[0][0]["step_summary"]
    method = "patient_cluster_robust_wald"
    summary.update(interval_method=method, effective_interval_method=method)
    summary["descriptive_estimates"]["dependence"] = {
        "schema_version": "easyicu.planned_dependence/1", "variance_estimator": "cluster_robust",
        "cluster_unit": "patient", "group_source": "synthetic_stay_id",
        "group_derivation": "prefix_before_delimiter", "delimiter": ":s",
    }
    half_width = 2 * NormalDist().inv_cdf(0.975)
    for row in (*summary["descriptive_estimates"]["exposure_prevalence"],
                *summary["descriptive_estimates"]["outcome_absolute_risks"]):
        estimate = row["estimate_pct"]
        row.update(interval_method=method, covariance="cluster_robust", ci_low_pct=estimate - half_width,
                   ci_high_pct=estimate + half_width, confidence_level=0.95, standard_error_pct=2, cluster_count=30)
    record = _register_result(store, "distribution", summary)
    source = record["step_summary_evidence_id"]
    store.register_step_summary_numerics(step_id="distribution", evidence_id=source, summary=summary)
    store.register_step_summary_scientific_claims(step_id="distribution", evidence_id=source, summary=summary)
    plan = _plan()
    plan.steps = plan.steps[:1]
    facts = _compile(store, [record], plan)
    claims = store.scientific_claims()
    assert claims
    draft = DRAFT.replace("### Descriptive results\n", "### Descriptive results\n\n"
                          + "\n\n".join(claim.placeholder for claim in claims) + "\n")
    rendered = render_descriptive_report_claims(draft, facts)
    bound = store.bind_manuscript(rendered, per_step_records=[record], reader_labels=LABELS)
    bound, _, untraced = bind_numeric_values(bound, evidence=store, per_step_records=[record])
    assert not untraced
    assert writer_question_coverage(bound, plan=plan, facts=facts, evidence=store,
                                    claims=claims, claim_labels=LABELS) == []
