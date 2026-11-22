"""Synthetic contracts for reporting a landmark association."""

from __future__ import annotations

import pandas as pd
import pytest

from easyicu.research_agent.acquisition.hospital_mortality_followup import HOSPITAL_MORTALITY_FOLLOWUP_COLUMNS
from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementMode, EvidenceStore
from easyicu.research_agent.methods.table_one import build_grouped_table_one
from easyicu.research_agent.research_context.stay_events import ICU_LENGTH_OF_STAY_CONCEPT
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, ArtifactConsumptionContract, TableOneSpec


def _receipt():
    stages = (
        "source_cohort", "alive_and_under_observation_at_landmark",
        "valid_exposure_primary_population", "complete_case_model_population",
    )
    return {
        "schema_version": "easyicu.landmark_spline_runtime_receipt/2",
        "protocol_content_sha256": "a" * 64,
        "execution_contract_sha256": "b" * 64,
        "runtime_projection_sha256": "c" * 64,
        "landmark_hours": 36,
        "population_rule": "alive_and_under_observation_at_landmark_with_valid_exposure",
        "spline_knot_quantiles": [0.1, 0.5, 0.9],
        "observed_knots": [2.0, 4.0, 8.0],
        "adjustment_columns": [],
        "primary_population_n": 100,
        "complete_case_n": 80,
        "events": 20,
        "functional_form_comparison": {
            "comparison": "restricted_cubic_spline_vs_linear",
            "likelihood_ratio_statistic": 4.25, "degrees_of_freedom": 1, "p_value": 0.039,
            "linear_aic": 101.0, "spline_aic": 99.0, "linear_bic": 106.0, "spline_bic": 107.0,
        },
        "population_flow": [
            {"stage": stage, "n": n, "excluded_from_previous": excluded,
             "population_rule": stage}
            for stage, n, excluded in zip(stages, (140, 120, 100, 80), (0, 20, 20, 20), strict=True)
        ],
        "adjusted_absolute_risk": {
            "method": "marginal_standardization_over_primary_complete_case_covariates",
            "interval": "delta_method_logit_scale_95_percent_confidence_interval",
            "grid_rows": 41,
        },
        "interpretation": "descriptive_prognostic_association_not_causal",
    }


def _primary():
    return AnalysisStep(
        step_id="fit", planned_analysis_role="primary", intent="Fit landmark association.",
        method="signed_landmark_restricted_cubic_spline", inputs=["artifact:analysis_cohort"],
        expected_outputs=["table:model_population_flow"],
    )


def test_table_one_distinguishes_source_rows_from_complete_cases(tmp_path):
    from easyicu.research_agent.reporting.manuscript_tables import build_manuscript_tables

    spec = TableOneSpec(
        schema_version="easyicu.table_one/2", p_values_required=False,
        p_value_adjustment="not_applicable_repeated_units",
        group_by="group", group_levels=[0, 1],
        variables=[{"name": "measure", "variable_kind": "continuous",
                    "summary": "median_iqr", "test": "none_descriptive_smd_only"}],
    )
    baseline = AnalysisStep(
        step_id="baseline", intent="Summarize source cohort", method="table_one",
        inputs=["artifact:analysis_cohort", "group", "measure"],
        expected_outputs=["table:table_one"], table_one_spec=spec,
    )
    plan = AnalysisPlan(research_question="How is a marker associated with an outcome?", steps=[baseline, _primary()])
    store = EvidenceStore(tmp_path / "run")
    path = tmp_path / "table_one.csv"
    synthetic = pd.DataFrame({"group": [0, 1] * 70, "measure": range(140)})
    build_grouped_table_one(synthetic, spec).to_csv(path, index=False)
    table = store.register_file(kind="table", description="Baseline", source_path=path,
                                produced_by_step="baseline", generation_mode="deterministic_standard")
    model = store.register_json(kind="statistic", description="Executed model", filename="step_summary.json",
                                payload={"status": "ok", "scientific_runtime_receipt": _receipt()},
                                produced_by_step="fit", generation_mode="deterministic_standard")

    (display,) = build_manuscript_tables(plan=plan, evidence_records=[table, model],
                                         run_dir=store.root, primary_analysis_n=80)
    assert display.columns[1] == "Source cohort"
    assert "source cohort" in display.caption.lower()
    assert "source cohort (n=140)" in " ".join(display.notes).lower()
    assert "analysis sample (n=80)" in " ".join(display.notes).lower()


def test_family_flow_uses_the_landmark_model_population_ledger():
    from easyicu.research_agent.planning.figure_plan_shaping import ensure_cohort_accounting_figure_step

    cohort = AnalysisStep(
        step_id="cohort", intent="Apply source eligibility", method="cohort_definition_and_attrition",
        expected_outputs=["artifact:analysis_cohort", "table:cohort_flow"],
    )
    figure = AnalysisStep(
        step_id="family_cohort_flow_figure", planned_analysis_role="auxiliary",
        method="visualization", intent="Draw cohort stages.", inputs=["table:cohort_flow"],
        expected_outputs=["figure:cohort_flow"],
        input_consumption_contracts=[ArtifactConsumptionContract(input_key="table:cohort_flow", mode="all_rows")],
    )
    plan = AnalysisPlan(research_question="How is a marker associated with an outcome?", steps=[cohort, _primary(), figure])
    shaped, _ = ensure_cohort_accounting_figure_step(plan=plan)
    (renderer,) = [step for step in shaped.steps if "figure:cohort_flow" in step.expected_outputs]
    assert renderer.inputs == ["table:model_population_flow"]
    assert shaped.steps[0].expected_outputs == cohort.expected_outputs


def test_model_flow_labels_only_stages_carried_by_the_ledger(tmp_path):
    from easyicu.research_agent.execution.runners.cohort_flow_figure_executor import (
        _display_labels, _landmark_flow_scope, _verified_flow,
    )

    source = pd.DataFrame(_receipt()["population_flow"])
    path = tmp_path / "flow.csv"
    source.to_csv(path, index=False)
    flow = _verified_flow(path, {"product_contract": {"columns": list(source.columns), "row_count": len(source)}})
    assert _landmark_flow_scope(flow) == "analysis_selection"
    assert _display_labels(flow, complete=True) == [
        "Source cohort", "Alive and under observation at landmark (time not recorded)", "Valid exposure",
        "Analyzed (complete cases)",
    ]
    assert _display_labels(flow.iloc[:2], complete=True) == ["Source cohort", "Eligible at landmark (time not recorded)"]


def test_reader_rewrites_and_flags_engineering_terms():
    from easyicu.research_agent.reporting.manuscript_quality import _internal_excerpts, repair_reader_internal_phrases
    from easyicu.research_agent.reporting.manuscript_surface import audit_reader_pdf_hygiene

    raw = "Locked specification grid. The model identity was established from the recorded predictors."
    repaired, _ = repair_reader_internal_phrases(raw)
    assert "prespecified sensitivity analyses" in repaired.lower()
    assert "model identity" not in repaired
    assert {"locked specification", "model identity"} <= set(_internal_excerpts(raw))
    assert len(audit_reader_pdf_hygiene(raw)) == 2


def test_reader_deduplicates_exact_contrast_sentences_in_results():
    from easyicu.research_agent.reporting.manuscript_surface import render_reader_manuscript

    contrast = "At the upper contrast the odds ratio was 1.45 (95% CI 1.20–1.75)."
    text = f"## Abstract\n\n{contrast}\n\n## Results\n\n### Cohort\n\n{contrast}\n\n### Association\n\n{contrast} Another sentence stands."
    reader = render_reader_manuscript(text)
    assert reader.count(contrast) == 2
    assert "Another sentence stands." in reader


@pytest.mark.parametrize("method", ["wald", "likelihood ratio", "unavailable"])
def test_nested_comparison_uses_executed_diagnostics(method, tmp_path):
    from easyicu.research_agent.reporting.cohort_and_diagnostic_facts import (
        _compile_diagnostics_from_summary_dict, place_methods_promised_result_facts,
    )
    from easyicu.research_agent.reporting.descriptive_report_facts import place_descriptive_report_facts
    from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values

    receipt = _receipt()
    comparison = receipt["functional_form_comparison"]
    if method == "wald":
        comparison["method"] = "cluster_robust_nested_wald_chi2"
        comparison["statistic"] = comparison.pop("likelihood_ratio_statistic")
    elif method == "unavailable":
        for key in ("degrees_of_freedom", "likelihood_ratio_statistic", "p_value"):
            del comparison[key]
    source = {"status": "ok", "scientific_runtime_receipt": receipt}
    store = EvidenceStore(tmp_path)
    record = store.register_json(kind="statistic", description="Model comparison", payload=source,
                                 filename="step_summary.json", produced_by_step="fit",
                                 generation_mode="deterministic_standard")
    store.register_step_summary_numerics(step_id="fit", evidence_id=record.evidence_id, summary=source)
    facts = _compile_diagnostics_from_summary_dict(source=source, evidence_id=record.evidence_id,
                                                   sha256=record.sha256, step_id="fit")
    (fact,) = facts["nonlinearity_wald"]
    if method == "unavailable":
        assert "were not computed" in fact.text
        assert fact.source_fields == ()
    else:
        assert method in fact.text.lower().replace("-", " ")
        assert "4.25" in fact.text and "df = 1" in fact.text and "p = 0.039" in fact.text
        assert any(field.endswith(".degrees_of_freedom") for field in fact.source_fields)
        records = [{"step_id": "fit", "status": "ok", "step_summary": source,
                    "deterministic_standard_analysis": "signed_landmark_spline_association",
                    "step_summary_evidence_id": record.evidence_id, "evidence_ids": [record.evidence_id]}]
        if method == "wald":
            mode = "covariate_refit_same_primary_population"
            path = tmp_path / "diagnostic.csv"
            pd.DataFrame([{
                "method": comparison["method"], "statistic": 7, "additional_spline_parameters": 2,
                "nonlinearity_p_value": 0, "execution_mode": mode, "target_column": "marker",
                "linear_aic": 203, "spline_aic": 207,
            }]).to_csv(path, index=False)
            table = store.register_file(kind="table", description="Sensitivity model comparison", source_path=path,
                                        produced_by_step="refit", generation_mode="deterministic_standard")
            summary = {"status": "ok", "execution_mode": mode, "target_column": "marker",
                       "output_files": {"table:diagnostic": path.name}}
            refit = store.register_json(kind="statistic", description="Refit", filename="step_summary.json",
                                        payload=summary, produced_by_step="refit", generation_mode="deterministic_standard")
            records.append({"step_id": "refit", "status": "ok", "step_summary": summary,
                            "step_summary_evidence_id": refit.evidence_id,
                            "evidence_ids": [refit.evidence_id, table.evidence_id]})
        results, placed = place_methods_promised_result_facts(
            "## Results\n\n### Primary association\n\n### Sensitivity and subgroup analyses\n\n",
            evidence=store, records=records, place=place_descriptive_report_facts,
        )
        assert fact.text in results
        if method == "wald":
            assert "statistic = 7, df = 2, p = 0" in results
        _, bindings, untraced = bind_numeric_values(
            results, evidence=store, per_step_records=records,
            enforcement_mode=EvidenceEnforcementMode.STRICT,
        )
        assert not untraced
        assert {claim.source_field for claim in bindings.values()} == {
            field for diagnostic in placed for field in diagnostic.source_fields
        }


@pytest.mark.parametrize("observation", [ICU_LENGTH_OF_STAY_CONCEPT, HOSPITAL_MORTALITY_FOLLOWUP_COLUMNS[-1]])
def test_landmark_methods_use_the_registered_follow_up_axis(observation, tmp_path):
    from easyicu.research_agent.authority.landmark_manuscript_methods import landmark_methods
    from easyicu.research_agent.planning.sensitivity_authority import PrespecifiedSensitivitySpec
    from easyicu.research_agent.reporting.manuscript_method_facts import place_manuscript_method_facts
    from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
    from easyicu.research_agent.schema import (
        CohortDescriptor, ResearchContext, UserPreferences,
    )

    spec = PrespecifiedSensitivitySpec(axis="timing", strategy="landmark", spec_id="timing",
                                       landmark_hours=36, require_alive_at_landmark=True,
                                       event_time_variable="event_hours", observation_duration_variable=observation,
                                       observation_duration_unit="hours")
    text = " ".join(row.text for row in landmark_methods([spec], _receipt()["landmark_hours"]))
    assert "36 hours after ICU admission" in text
    assert "deaths at or before the landmark" in text.lower()
    assert "observation ended before the landmark" in text
    if observation == ICU_LENGTH_OF_STAY_CONCEPT:
        assert "alive and in the ICU" in text
        assert "ICU discharge" in text
    else:
        assert "alive and still under hospital observation" in text
        assert "hospital discharge" in text
        assert "alive and in the ICU" not in text
    assert not landmark_methods([spec], 48)
    store = EvidenceStore(tmp_path)
    context = ResearchContext(
        research_question="How is a marker associated with an outcome?",
        cohort=CohortDescriptor(cohort_name="Synthetic", database="synthetic", n_stays=140),
        variables=[], user_preferences=UserPreferences(sensitivity_specs=[spec]),
    )
    record = store.register_json(kind="log", description="Planned design", payload=context.model_dump(mode="json"),
                                 filename="research_context.json", evidence_id="research_context",
                                 producer="pipeline", generation_mode="system")
    store.register_json(kind="statistic", description="Executed model", filename="step_summary.json",
                        payload={"status": "ok", "scientific_runtime_receipt": _receipt()},
                        produced_by_step="fit", generation_mode="deterministic_standard")
    facts = store.manuscript_method_facts()
    methods, _ = place_manuscript_method_facts("## Methods\n\n### Study design and cohort\n\n", facts)
    assert all(fact.text in methods and fact.evidence_id == record.evidence_id for fact in facts)
    methods, removed = store.enforce_evidence_bound_scaffold(methods)
    assert not removed
    _, bindings, untraced = bind_numeric_values(
        methods, evidence=store, method_facts=facts, enforcement_mode=EvidenceEnforcementMode.STRICT,
    )
    assert not untraced
    (claim,) = bindings.values()
    assert claim.canonical == spec.landmark_hours and claim.source_field.endswith(".landmark_hours")
