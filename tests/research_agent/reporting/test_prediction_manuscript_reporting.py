"""Synthetic regressions for the prediction manuscript's registered sources."""

import csv

import pandas as pd

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.methods.table_one import build_grouped_table_one
from easyicu.research_agent.reporting.descriptive_report_facts import (
    missing_primary_result_facts,
    place_descriptive_report_facts,
    place_primary_result_summaries,
)
from easyicu.research_agent.reporting.latex import scaffold_to_latex
from easyicu.research_agent.reporting.manuscript_draft_delivery import render_open_items_appendix
from easyicu.research_agent.reporting.manuscript_figures import build_manuscript_figures
from easyicu.research_agent.reporting.manuscript_host_convergence import fill_empty_slots_for_delivered_draft
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.manuscript_surface import render_reader_manuscript
from easyicu.research_agent.reporting.manuscript_quality import audit_manuscript_quality
from easyicu.research_agent.reporting.manuscript_tables import build_manuscript_tables
from easyicu.research_agent.reporting.prediction_report_facts import prediction_performance_report_facts
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, ResearchContext, TableOneSpec


def _run(tmp_path):
    store = EvidenceStore(tmp_path, enforcement_mode="strict")
    summary = {
        "deterministic_standard_analysis": "static_prediction_model",
        "predictor_roster": ["synthetic_marker", "synthetic_signal"],
        "output_files": {"table:model_performance": "prediction_performance.csv"},
        "prediction_robustness_results": [{
            "analysis": "complete_case_refit_same_patient_split",
            "predictors": ["synthetic_marker", "synthetic_signal"],
            "validation_n": 80, "validation_event_n": 20, "auroc": 0.75,
            "auroc_ci_low": 0.65, "auroc_ci_high": 0.85,
            "auroc_ci_method": "patient_stratified_bootstrap_percentile_95pct",
        }],
    }
    row = {
        "model": "logistic_regression_l2", "predictors": "synthetic_marker|synthetic_signal",
        "auroc": 0.81, "auroc_ci_low": 0.71, "auroc_ci_high": 0.91,
        "auroc_ci_method": "patient_stratified_bootstrap_percentile_95pct",
        "validation_n": 100, "validation_event_n": 30, "validation_event_rate": 0.3,
        "patient_overlap_n": 0, "split_seed": 1729, "validation_fraction": 0.2,
        "preprocessing_fit_scope": "development_partition_only",
        "repeated_split_n": 10, "repeated_split_auroc_mean": 0.8, "repeated_split_auroc_sd": 0.02,
    }
    path = tmp_path / "prediction_performance.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    store.register_file(kind="table", description="Synthetic aggregate performance", source_path=path,
                        evidence_id="performance", produced_by_step="model",
                        generation_mode="deterministic_standard")
    store.register_json(kind="statistic", description="Synthetic prediction summary", payload=summary,
                        filename="step_summary.json", evidence_id="model_summary",
                        produced_by_step="model", generation_mode="deterministic_standard")
    records = [{"step_id": "model", "status": "ok", "step_summary": summary,
                "evidence_ids": ["model_summary", "performance"], "step_summary_evidence_id": "model_summary"}]
    return store, records


def test_prediction_abstract_places_and_checks_interval_frequency_and_interpretation(tmp_path):
    store, records = _run(tmp_path)
    facts = prediction_performance_report_facts(store, records, subsection="Model performance")
    text = "## Abstract\n\n**Results:**\n\n**Conclusions:** Independent validation is required.\n"
    assert "Abstract" in missing_primary_result_facts(text, facts)
    placed = place_primary_result_summaries(text, facts)
    assert "0.81 (95% CI 0.71 to 0.91)" in placed
    assert "30 of 100" in placed and "30%" in placed
    assert "**Conclusions:**" in placed and "ranked" in placed.split("**Conclusions:**")[1]
    assert "Abstract" not in missing_primary_result_facts(placed, facts)
    bound = store.bind_manuscript(placed, per_step_records=records)
    assert not bind_numeric_values(bound, evidence=store, per_step_records=records)[2]
    incomplete = placed.replace("ranked", "classified")
    assert "Abstract" in missing_primary_result_facts(incomplete, facts)


def test_prediction_results_carry_registered_resampling_and_complete_case(tmp_path):
    store, records = _run(tmp_path)
    facts = prediction_performance_report_facts(store, records, subsection="Model performance")
    assert any("outcome-stratified patient bootstrap" in fact.text for fact in facts)
    assert any("0.8" in fact.text and "0.02" in fact.text for fact in facts)
    assert any(fact.subsection == "Complete-case sensitivity analysis" and "0.75" in fact.text
               for fact in facts)
    text = "## Results\n\n### Model performance\n\n### Complete-case refit\n"
    placed = place_descriptive_report_facts(text, facts)
    assert "### Complete-case sensitivity analysis\n\nThe complete-case refit" in placed
    assert "Results" not in missing_primary_result_facts(placed, facts)
    bound = store.bind_manuscript(placed, per_step_records=records)
    assert not bind_numeric_values(bound, evidence=store, per_step_records=records)[2]


def test_empty_complete_case_cross_reference_is_editorial():
    text = """## Results

### Complete-case sensitivity analysis

## Discussion

The performance differences in the complete-case analysis support the model.
"""
    findings = audit_manuscript_quality(text, require_administrative_sections=False).findings
    assert any(f.code == "MANUSCRIPT_EMPTY_SENSITIVITY_CROSS_REFERENCE" and f.section == "Discussion"
               for f in findings)


def test_editorial_preview_moves_empty_results_to_completion_notes():
    text = "## Results\n\n### Complete-case sensitivity analysis\n\n## Discussion\n\nInterpretation.\n"
    filled, actions = fill_empty_slots_for_delivered_draft(text)
    assert "[" not in render_reader_manuscript(filled)
    assert actions
    appendix = render_open_items_appendix([{"code": "MANUSCRIPT_SUBSECTION_MISSING_OR_EMPTY", "section": "Results"}])
    assert "MANUSCRIPT_SUBSECTION_MISSING_OR_EMPTY" not in render_reader_manuscript(appendix)
    latex = scaffold_to_latex(markdown=f"# Synthetic article\n\n{filled}\n{appendix}")
    assert r"\section*{Items for the researcher to complete}" in latex
    assert "to be completed by the researcher:" not in latex


def test_caption_from_registered_panel_title(tmp_path):
    store = EvidenceStore(tmp_path)
    contract = store.register_json(
        kind="log", description="Synthetic figure contract", filename="curve.figure_contract.json",
        evidence_id="curve_contract", produced_by_step="plots", payload={
            "figure_id": "curve", "core_claim": "Restricted claim",
            "panels": [{"panel_id": "A", "title": "Held-out calibration curve",
                        "claim": "Restricted claim", "role": "descriptive_result"}],
        },
    )
    path = tmp_path / "curve.pdf"
    path.write_bytes(b"synthetic figure bytes")
    store.register_file(kind="figure", description="Synthetic figure", source_path=path,
                        evidence_id="curve_pdf", produced_by_step="plots",
                        inputs=[contract.evidence_id], metadata={"contract_evidence_id": contract.evidence_id})
    projection = build_manuscript_figures(evidence_records=store.records(), run_dir=tmp_path)
    assert projection.figures[0].caption == "Held-out calibration curve."
    assert "Restricted claim" not in projection.figures[0].caption


def test_table_one_uses_registered_units_and_binary_event_labels(tmp_path):
    context = ResearchContext.model_validate({
        "research_question": "Synthetic prediction",
        "cohort": {"cohort_name": "Synthetic", "database": "synthetic", "n_stays": 100},
        "target_outcome": "synthetic_mortality",
        "variables": [
            {"name": "synthetic_marker", "role": "lab", "dtype": "float64", "unit": "mmHg"},
            {"name": "synthetic_mortality", "role": "outcome", "dtype": "int64", "description": "ICU mortality",
             "source_concept": "death"},
        ],
    })
    spec = TableOneSpec(
        schema_version="easyicu.table_one/2", p_values_required=False,
        p_value_adjustment="not_applicable_repeated_units",
        group_by="synthetic_mortality", group_levels=[0, 1],
        variables=[{"name": "synthetic_marker", "variable_kind": "continuous", "summary": "median_iqr",
                    "test": "none_descriptive_smd_only"}],
    )
    plan = AnalysisPlan(
        research_question=context.research_question,
        steps=[AnalysisStep(
            step_id="baseline", intent="Describe baseline variables.",
            inputs=["synthetic_mortality", "synthetic_marker"],
            expected_outputs=["table:table_one"], method="grouped_table_one", table_one_spec=spec,
        )],
    )
    synthetic = pd.DataFrame({"synthetic_mortality": [0, 0, 1, 1],
                              "synthetic_marker": [1.0, 2.0, 3.0, 4.0]})
    path = tmp_path / "table_one.csv"
    build_grouped_table_one(synthetic, spec).to_csv(path, index=False)
    store = EvidenceStore(tmp_path)
    record = store.register_file(kind="table", description="Synthetic baseline table", source_path=path,
                                 evidence_id="baseline_table", produced_by_step="baseline")
    table, = build_manuscript_tables(
        plan=plan, evidence_records=[record], run_dir=tmp_path, context=context,
    )
    assert table.columns[2:4] == ("No recorded death", "Recorded death")
    assert "(mmHg)" in table.rows[1][0]
    assert any("standardized mean difference (SMD)" in note for note in table.notes)


def test_registered_cohort_and_executed_roster_drive_methods(tmp_path):
    from easyicu.research_agent.reporting.prediction_manuscript_methods import place_prediction_methods

    store, records = _run(tmp_path)
    context = ResearchContext.model_validate({
        "research_question": "Synthetic prediction",
        "cohort": {"cohort_name": "Synthetic", "database": "synthetic", "n_stays": 100},
        "target_outcome": "death",
        "variables": [
            {"name": "los_icu", "role": "other", "dtype": "float64", "unit": "days"},
            {"name": "death", "role": "outcome", "dtype": "int64"},
            {"name": "death_time", "role": "time", "dtype": "float64", "unit": "h",
             "observation_semantics": {"kind": "conditional_event_time", "event_status_column": "death",
                                       "representative_column": "death_time", "time_origin": "icu_admission",
                                       "time_unit": "h"}},
        ],
    })
    plan = AnalysisPlan.model_validate({
        "research_question": "Synthetic prediction", "analysis_type": "prediction",
        "steps": [{"step_id": "model", "intent": "Fit prediction model", "planned_analysis_role": "primary",
                   "method": "prediction", "inputs": ["synthetic_marker"],
                   "expected_outputs": ["table:model_performance"]}],
        "cohort": {"name": "Synthetic cohort", "inclusion": [{
            "concept_id": "los_icu", "op": ">", "value": 2, "aggregation": "first",
            "time_window": {"anchor": "icu_admission", "start_offset_hours": 0, "end_offset_hours": 48},
        }, {
            "concept_id": "death", "op": "==", "value": 0, "aggregation": "any",
            "time_window": {"anchor": "icu_admission", "start_offset_hours": -6, "end_offset_hours": 48},
        }]},
    })
    store.register_json(kind="log", description="Synthetic plan", payload=plan.model_dump(mode="json"),
                        filename="plan.json", evidence_id="analysis_plan", producer="planner", generation_mode="system")
    store.register_json(kind="log", description="Synthetic context", payload=context.model_dump(mode="json"),
                        filename="context.json", evidence_id="research_context", producer="pipeline", generation_mode="system")
    scaffold = """## Methods

### Study design and cohort

Eligibility required death = 0.

### Variables

The primary predictor set included a stale predictor.

### Statistical analysis

## Discussion

The model predicts risk at admission.
"""
    placed = place_prediction_methods(scaffold, evidence=store, records=records, plan=plan)
    assert "> 2 days" in placed and "48 hours" in placed
    assert "6 hours before ICU admission up to but excluding 48 hours" in placed
    assert "early discharges" in placed and "death = 0" not in placed
    assert "retained by this rule" in placed and "counted as outcome events" in placed
    assert "synthetic marker" in placed and "synthetic signal" in placed
    assert "stale predictor" not in placed
    assert "same patient" in placed and "complete-case" in placed
    assert "targeted 20% of patient groups" in placed
    assert "coefficients and intercept are not reported" in placed
    assert "predicts risk at admission" not in placed
    bound = store.bind_manuscript(placed, per_step_records=records)
    assert not bind_numeric_values(bound, evidence=store, per_step_records=records)[2]
