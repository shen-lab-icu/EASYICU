"""Exercise registered answers through STRICT binding and the reader PDF."""

import csv
import hashlib
import json
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import pandas as pd

from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.figures.display_labels import display_label
from easyicu.research_agent.methods.table_one import build_grouped_table_one
from easyicu.research_agent.reporting import manuscript_host_convergence, write_phase
from easyicu.research_agent.reporting.manuscript_labels import paper_display_text_projector
from easyicu.research_agent.reporting.manuscript_surface import render_reader_manuscript
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, ResearchContext, TableOneSpec


def _run(root, family, steps, *, variables=()):
    evidence = EvidenceStore(root, enforcement_mode="strict")
    context = ResearchContext.model_validate({
        "research_question": "Study scheduled contact and return visits.",
        "cohort": {"cohort_name": "synthetic", "database": "miiv", "n_stays": 100,
                   "provenance": {"analysis_unit": "icu_stay"}},
        "target_outcome": "return_event", "primary_exposure": "contact_flag",
        "variables": [
            {"name": "return_event", "dtype": "bool", "description": "return visit"},
            {"name": "contact_flag", "dtype": "bool", "description": "scheduled contact"},
            *variables,
        ],
    })
    plan = AnalysisPlan(
        research_question=context.research_question, analysis_type=family, steps=steps,
        display_labels={"return_event": "return visit", "contact_flag": "scheduled contact",
                        "contact_flag=0": "No scheduled contact", "contact_flag=1": "Scheduled contact"},
    )
    for name, obj, producer in (("analysis_plan", plan, "planner"), ("research_context", context, "pipeline")):
        evidence.register_json(kind="log", description="Synthetic registered input",
                               payload=obj.model_dump(mode="json"), filename=f"{name}.json", evidence_id=name,
                               producer=producer, generation_mode="system")
    return evidence, context, plan


def _register(evidence, summary, *, step="measure", extra=(), scientific=False):
    evidence.register_json(kind="statistic", description="Synthetic aggregate", payload=summary,
                           filename="step_summary.json", evidence_id="summary",
                           produced_by_step=step, generation_mode="deterministic_standard")
    evidence.register_step_summary_numerics(step_id=step, evidence_id="summary", summary=summary)
    if scientific:
        assert evidence.register_step_summary_scientific_claims(step_id=step, evidence_id="summary", summary=summary)
    return [{"step_id": step, "status": "ok", "step_summary": summary, "step_summary_evidence_id": "summary",
             "evidence_ids": ["summary", *extra], "generation_mode": "deterministic_standard"}]


def _deliver(root, monkeypatch, run, records):
    if not (shutil.which("pdftotext") and (shutil.which("latexmk") or shutil.which("tectonic"))):
        pytest.skip("PDF engine and pdftotext are required")
    evidence, context, plan = run
    monkeypatch.setattr(RegisteredOutputEnvelopeConsumer, "authoritative_writer_records",
                        lambda self, records, **kwargs: records)
    failure = {"reason_code": "writer_provider_failed", "stage": "write"}
    draft_input = write_phase._DraftStageResult(
        current_verified_evidence_records=(), current_evidence_names=(), manuscript_packet=None,
        writer_error_message="Synthetic Writer outage", scaffold="", writer_failure=failure,
    )
    monkeypatch.setattr(write_phase, "_draft_manuscript", lambda *args, **kwargs: draft_input)
    pipeline = SimpleNamespace(
        _evidence_enforcement_mode=evidence.enforcement_mode, _enable_latex=False, _enable_pdf_render=False,
        _latex_draft_watermark=False, _latex_venue_template="article", _enable_causal_audit=False,
        _enable_reporting_checklist=False, _enable_reviewer_round=False,
    )
    findings = []
    draft, binding = write_phase._draft_bind_and_repair_manuscript(
        pipeline, context=context, agent_context=context, evidence=evidence, findings=findings, literature=None,
        per_step_records=records, plan_result=SimpleNamespace(resume_state=None),
        execute_result=SimpleNamespace(plan=plan), critic=None, role_resolver=None,
        prompt_version="test", runtime_state=None, run_dir=root, run_id="synthetic", run_language="en",
        writer_probe_mode=False, writer_probe_failed_steps=(), emit_progress=lambda *a, **k: None,
    )
    binding, stop = write_phase._prepare_manuscript_delivery(
        pipeline, binding=binding, draft=draft, context=context, plan=plan, evidence=evidence, run_dir=root,
        findings=findings, literature=None, per_step_records=records, language="en",
    )
    assert stop is None
    assert not binding.untraced_numerics
    bound = binding.bound
    write_phase._publish_and_audit_manuscript(
        pipeline, bound=bound, bound_path=binding.bound_path, context=context, plan=plan,
        current_verified_evidence_records=evidence.current_verified_records(records), evidence=evidence,
        findings=findings, literature=None, manuscript_authors=None, manuscript_title="Synthetic follow-up",
        per_step_records=records, repro_envelope=None, run_dir=root, run_id=root.name,
        emit_progress=lambda *a, **k: None,
    )
    receipt = json.loads((root / "manuscript_pdf_receipt.json").read_bytes())
    assert receipt["bound_manuscript_sha256"] == hashlib.sha256(bound.encode()).hexdigest()
    result = subprocess.run(["pdftotext", str(root / "manuscript_scaffold.pdf"), "-"],
                            check=True, capture_output=True, text=True)
    return " ".join(result.stdout.split())


def _association():
    return {
        "status": "ok", "interpretation_class": "adjusted_association", "effect_scale": "odds_ratio",
        "primary_estimate": 1.34, "odds_ratio": 1.34, "ci_lower": 1.12, "ci_upper": 1.60,
        "primary_estimate_interval": [1.12, 1.60], "analysis_role": "primary", "analysis_set": "complete_case",
        "exposure": "contact_flag", "outcome": "return_event",
    }


def test_registered_primary_claim_delivered_under_primary_results(tmp_path, monkeypatch):
    steps = [
        AnalysisStep(step_id="model", intent="Fit the primary model.", planned_analysis_role="primary", expected_outputs=["table:association_summary"]),
        AnalysisStep(step_id="measure", intent="Publish the model contrasts.", planned_analysis_role="sensitivity"),
    ]
    run = _run(tmp_path, "association_study", steps)
    records = _register(run[0], {**_association(), "cohort_n": 100}, scientific=True)
    refill = manuscript_host_convergence._refill_abstract_findings

    def with_cohort_count(scaffold, *args, **kwargs):
        scaffold = scaffold.replace("**Results:**", "**Results:** The analysis cohort included "
                                    "100 records {evidence:summary}.", 1)
        return refill(scaffold, *args, **kwargs)

    monkeypatch.setattr(manuscript_host_convergence, "_refill_abstract_findings", with_cohort_count)
    pdf = _deliver(tmp_path, monkeypatch, run, records)
    abstract = pdf.split("Abstract", 1)[1].split("Introduction", 1)[0]
    primary = pdf.split("Primary association", 1)[1].split("Sensitivity and subgroup analyses", 1)[0]
    assert "adjusted odds ratio, 1.34" in primary and "95% CI" in primary
    assert "adjusted odds ratio, 1.34" in abstract and "95% CI" in abstract
    assert "100 records" in abstract


def test_prediction_fallback_pdf_names_clinical_aim_and_cohort(tmp_path, monkeypatch):
    step = AnalysisStep(step_id="measure", intent="Evaluate the model.", planned_analysis_role="primary",
                        expected_outputs=["table:model_performance"])
    run = _run(tmp_path, "prediction_model", [step])
    store = run[0]
    (tmp_path / "question_requirements.json").write_text(json.dumps({
        "schema_version": "easyicu.question_requirements/1",
        "question": run[2].research_question,
        "stated": [{"id": "r1", "kind": "prediction_model", "aim_role": "primary",
                    "quote": "Study scheduled contact and return visits.", "coverage": "plan",
                    "concepts": ["return_event"]}],
        "judged": [{"id": "r1", "owner_step_ids": ["measure"]}],
    }), encoding="utf-8")
    path = tmp_path / "prediction_performance.csv"
    row = {"auroc": 0.81, "auroc_ci_low": 0.71, "auroc_ci_high": 0.91,
           "auroc_ci_method": "patient_stratified_bootstrap_percentile_95pct",
           "validation_n": 100, "validation_event_n": 30, "validation_event_rate": 0.3}
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    store.register_file(kind="table", description="Synthetic performance", source_path=path,
                        evidence_id="performance", produced_by_step="measure", generation_mode="deterministic_standard")
    records = _register(store, {
        "status": "ok", "deterministic_standard_analysis": "static_prediction_model",
        "output_files": {"table:model_performance": path.name},
    }, extra=("performance",))
    pdf = _deliver(tmp_path, monkeypatch, run, records)
    abstract = pdf.split("Abstract", 1)[1].split("Introduction", 1)[0]
    assert re.search(r"predict return visit.{0,160}ICU stays", abstract, re.I)
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_bytes())
    assert "MANUSCRIPT_PRIMARY_AIM_RESULT_UNAVAILABLE" not in receipt["delivered_with_open_items"]["reason_codes"]
    conclusion = re.split(r"\b\d+ Conclusion\b", pdf, maxsplit=1)[1].split("Items for the researcher to complete", 1)[0]
    assert "95% CI" not in conclusion and "30 of 100" not in conclusion


def test_analysis_cohort_occurrence_reaches_pdf_without_question_memo(tmp_path, monkeypatch):
    step = AnalysisStep(
        step_id="measure", intent="Describe recorded contact and return visits.", planned_analysis_role="primary",
        expected_outputs=["table:exposure_outcome_distribution"],
        inputs=["contact_flag", "return_event", "artifact:analysis_cohort"],
        exposure_outcome_distribution_spec={"schema_version": "easyicu.exposure_outcome_distribution/3", "exposure": "contact_flag", "outcome": "return_event",
                                            "exposure_levels": [0, 1], "outcome_levels": [0, 1], "outcome_positive_value": 1,
                                            "interval_method": "none_counts_only", "confidence_level": None, "repeated_unit_interval_method": None,
                                            "level_match_policy": "exact_typed", "denominator_policy": "all_declared_rows",
                                            "missing_outcome_policy": "fail_closed"},
    )
    run = _run(tmp_path, "descriptive_epidemiology", [step])

    def row(level, count, denominator, *, events=False):
        return {"level_index": level, "level": level, "events" if events else "n": count,
                "denominator": denominator, "estimate_pct": 100 * count / denominator,
                "interval_method": "none_counts_only", "covariance": "none_counts_only",
                "standard_error_pct": None, "ci_low_pct": None, "ci_high_pct": None,
                "confidence_level": None, "cluster_count": None}

    summary = {
        "status": "ok", "analysis_family": "descriptive", "interpretation_class": "exposure_outcome_distribution",
        "interpretation_ceiling": "descriptive_unadjusted_not_causal",
        "analysis_role": "primary", "analysis_set": "bound_typed_cohort", "cohort_n": 100,
        "exposure": "contact_flag", "outcome": "return_event", "interval_method": "none_counts_only",
        "effective_interval_method": "none_counts_only", "typed_cohort_input": "artifact:analysis_cohort",
        "output_files": {"table:exposure_outcome_distribution": "distribution.csv"},
        "descriptive_estimates": {
            "schema_version": "easyicu.exposure_outcome_descriptive_estimates/1",
            "analysis_role": "primary", "analysis_set": "bound_typed_cohort",
            "interpretation_ceiling": "descriptive_unadjusted_not_causal",
            "dependence": None,
            "exposure_prevalence": [row(0, 60, 100), row(1, 40, 100)],
            "outcome_absolute_risks": [row(0, 12, 60, events=True), row(1, 20, 40, events=True)],
            "risk_difference": None,
        },
    }
    records = _register(run[0], summary, scientific=True)
    pdf = _deliver(tmp_path, monkeypatch, run, records)
    abstract = pdf.split("Abstract", 1)[1].split("Introduction", 1)[0]
    assert re.search(r"analysis cohort, 40 of 100 ICU stays \(40(?:\.00)?%\)", abstract, re.I)


def test_fallback_pdf_omits_verbatim_conclusion_repeat(tmp_path, monkeypatch):
    step = AnalysisStep(step_id="measure", intent="Estimate the association.", planned_analysis_role="primary", expected_outputs=["table:association_summary"])
    run = _run(tmp_path, "association_study", [step])
    records = _register(run[0], _association(), scientific=True)
    pdf = _deliver(tmp_path, monkeypatch, run, records)
    assert pdf.count("as estimated by the adjusted odds ratio") == 1


def test_catalog_admission_categories_reach_pdf_table(tmp_path, monkeypatch):
    primary = AnalysisStep(
        step_id="measure", intent="Estimate the association.", planned_analysis_role="primary",
        expected_outputs=["table:association_summary"],
    )
    spec = TableOneSpec(
        schema_version="easyicu.table_one/2", p_values_required=False,
        p_value_adjustment="not_applicable_repeated_units",
        group_by="contact_flag", group_levels=[0, 1],
        variables=[{"name": "entry_class", "variable_kind": "categorical",
                    "summary": "count_percent", "levels": ["med", "surg"],
                    "test": "none_descriptive_smd_only"}],
    )
    baseline = AnalysisStep(step_id="baseline", intent="Describe source categories.",
                            method="grouped_table_one", inputs=["contact_flag", "entry_class"],
                            expected_outputs=["table:table_one"], table_one_spec=spec)
    run = _run(tmp_path, "association_study", [primary, baseline], variables=[{
        "name": "entry_class", "dtype": "object", "source_concept": "adm",
        "description": "Admission case mix", "observed_domain": {"levels": ["med", "surg"]},
    }])
    records = _register(run[0], _association(), scientific=True)
    path = tmp_path / "table_one.csv"
    cohort = pd.DataFrame({"contact_flag": [0, 0, 1, 1], "entry_class": ["med", "surg", "med", "surg"]})
    build_grouped_table_one(cohort, spec).to_csv(path, index=False)
    run[0].register_file(kind="table", source_path=path, description="Synthetic baseline summary",
                         evidence_id="baseline_table", produced_by_step="baseline")
    records.append({"step_id": "baseline", "status": "ok", "evidence_ids": ["baseline_table"]})
    pdf = _deliver(tmp_path, monkeypatch, run, records)
    assert re.search(r"\bMedical\b", pdf) and re.search(r"\bSurgical\b", pdf)
    assert not re.search(r"\b(?:med|surg)\b", pdf)


def test_registered_status_and_locative_label_read_as_prose():
    validation = "automated_golden; independent_clinical_review_pending"
    definition = SimpleNamespace(validation_status=validation, database_conformance={"example": "mapping_only"})
    variable = SimpleNamespace(name="return_event", clinical_definition=definition)
    context = SimpleNamespace(variables=[variable])
    project = paper_display_text_projector(
        context, {"return_event": "In-facility return"}, language="en", registered_codes=True,
    )
    prose = project(
        f"The facility In-facility return was recorded. Validation was {validation}. "
        "The database review covered mapping_only."
    )
    assert "facility In-facility" not in prose
    assert "passed automated reference checks and awaiting independent clinical review" in prose
    assert "covered source mapping only" in prose


def test_audit_tick_formats_the_registered_score_version():
    assert display_label("baseline_apache3") == "Baseline APACHE-3"


def test_reader_checklist_deduplicates_identical_display_instructions():
    bound = (
        "## Items for the researcher to complete\n\nReview these items.\n\n"
        "- `SYNTHETIC_FIRST` (Methods): Describe data collection.\n"
        "- `SYNTHETIC_SECOND` (Methods): Describe data collection.\n"
    )
    assert render_reader_manuscript(bound).count("Describe data collection.") == 1
