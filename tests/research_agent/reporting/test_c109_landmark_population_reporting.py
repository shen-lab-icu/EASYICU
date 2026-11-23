"""Synthetic landmark reporting contracts spanning execution and reader binding."""

import pandas as pd

from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementMode, EvidenceStore
from easyicu.research_agent.execution.runners.cohort_flow_figure_executor import (
    _display_labels, _landmark_scope_caption, _verified_flow,
)
from easyicu.research_agent.reporting.cohort_and_diagnostic_facts import compile_cohort_attrition_report_facts
from easyicu.research_agent.reporting.manuscript_audit_repair import adjudicate_registered_sentences
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values


def _ledger():
    stages = (
        "source_cohort", "alive_and_under_observation_at_landmark",
        "valid_exposure_primary_population", "complete_case_model_population",
    )
    return [
        {"stage": stage, "n": n, "excluded_from_previous": excluded, "population_rule": stage}
        for stage, n, excluded in zip(stages, (200, 150, 140, 120), (0, 50, 10, 20), strict=True)
    ]


def _registered(tmp_path, *, legacy=False, exclusions=None):
    store = EvidenceStore(tmp_path)
    receipt = {
        "schema_version": "easyicu.landmark_spline_runtime_receipt/2",
        "protocol_content_sha256": "a" * 64,
        "execution_contract_sha256": "b" * 64,
        "runtime_projection_sha256": "c" * 64,
        "landmark_hours": 36,
        "population_rule": "alive_and_under_observation_at_landmark_with_valid_exposure",
        "spline_knot_quantiles": [0.1, 0.5, 0.9],
        "observed_knots": [1, 2, 3],
        "adjustment_columns": [],
        "primary_population_n": 140,
        "complete_case_n": 120,
        "events": 20,
        "functional_form_comparison": {
            "comparison": "restricted_cubic_spline_vs_linear",
            "likelihood_ratio_statistic": 4.25, "degrees_of_freedom": 1, "p_value": 0.039,
            "linear_aic": 101.0, "spline_aic": 99.0, "linear_bic": 106.0, "spline_bic": 107.0,
        },
        "population_flow": _ledger(),
        "eligibility_predicate": {"observation_clock": "hospital", "observation_unit": "days"},
        "eligibility_exclusions": exclusions or {
            "source_n": 200, "early_deaths_n": 30, "short_observation_n": 40, "overlap_n": 20,
        },
        "adjusted_absolute_risk": {
            "method": "marginal_standardization_over_primary_complete_case_covariates",
            "interval": "delta_method_logit_scale_95_percent_confidence_interval",
            "grid_rows": 41,
        },
        "interpretation": "descriptive_prognostic_association_not_causal",
    }
    if legacy:
        from easyicu.research_agent.acquisition.hospital_mortality_followup import HOSPITAL_MORTALITY_FOLLOWUP_COLUMNS
        from easyicu.research_agent.planning.sensitivity_authority import PrespecifiedSensitivitySpec
        from easyicu.research_agent.schema import CohortDescriptor, ResearchContext, UserPreferences

        receipt.pop("eligibility_predicate")
        receipt.pop("eligibility_exclusions")
        context = ResearchContext(
            research_question="How is a marker associated with an endpoint?",
            cohort=CohortDescriptor(cohort_name="Synthetic", database="synthetic", n_stays=200),
            variables=[],
            user_preferences=UserPreferences(sensitivity_specs=[PrespecifiedSensitivitySpec(
                axis="timing", strategy="landmark", spec_id="timing", landmark_hours=36,
                require_alive_at_landmark=True, event_time_variable="event_hours",
                observation_duration_variable=HOSPITAL_MORTALITY_FOLLOWUP_COLUMNS[-1],
                observation_duration_unit="hours",
            )]),
        )
        store.register_json(kind="log", description="Synthetic design", payload=context.model_dump(mode="json"),
                            filename="research_context.json", evidence_id="research_context",
                            producer="pipeline", generation_mode="system")
    summary = {"status": "ok", "scientific_runtime_receipt": receipt,
               "output_files": {"table:synthetic_opportunity": "sensitivity.csv"}}
    record = store.register_json(
        kind="statistic", description="Synthetic association model", filename="step_summary.json",
        payload=summary, produced_by_step="fit", generation_mode="deterministic_standard",
    )
    store.register_step_summary_numerics(step_id="fit", evidence_id=record.evidence_id, summary=summary)
    steps = [{"step_id": "fit", "status": "ok", "step_summary": summary,
              "evidence_ids": [record.evidence_id],
              "step_summary_evidence_id": record.evidence_id}]
    return store, record, steps


def test_surfaces_share_executed_landmark(tmp_path):
    from easyicu.research_agent.contracts.landmark_spline_validation import landmark_sensitivity_table_row

    store, _, _ = _registered(tmp_path / "run")
    frame = pd.DataFrame(_ledger()).assign(landmark_hours=36, observation_clock="hospital", observation_unit="days")
    path = tmp_path / "flow.csv"
    frame.to_csv(path, index=False)
    flow = _verified_flow(path, {"product_contract": {"columns": list(frame.columns), "row_count": len(frame)}})
    caption = _landmark_scope_caption(flow, "analysis_selection")
    assert "36 hours after ICU admission" in caption and "hospital observation" in caption
    label = _display_labels(flow, complete=True)[1]
    assert "36 h" in label and "hospital observation" in label
    methods = " ".join(fact.text for fact in store.manuscript_method_facts())
    assert "36 hours after ICU admission" in methods and "hospital observation" in methods
    row = landmark_sensitivity_table_row({"icu_observation_shorter_than_landmark_n": 40}, "hospital", 36)
    assert row["Hospital observation shorter than the 36 h landmark"] == 40


def test_runner_registers_predicate_and_overlapping_exclusions(tmp_path):
    import numpy as np

    from easyicu.research_agent.acquisition.hospital_mortality_followup import HOSPITAL_MORTALITY_FOLLOWUP_COLUMNS
    from easyicu.research_agent.authority.current_case_scientific_runtime import (
        build_current_case_scientific_runtime_authority,
    )
    from easyicu.research_agent.execution.runners.landmark_spline_executor import run_landmark_spline_association

    observation = HOSPITAL_MORTALITY_FOLLOWUP_COLUMNS[-1]
    flow, risk, sensitivity = ("table:synthetic_population_flow", "table:synthetic_risk", "table:synthetic_opportunity")
    authority = build_current_case_scientific_runtime_authority({
        "schema_version": "easyicu.landmark_spline_runtime_authority/2",
        "authority_kind": "landmark_spline_association", "protocol_content_sha256": "a" * 64,
        "plan_method": "signed_landmark_restricted_cubic_spline", "plan_intent": "Fit synthetic landmark association.",
        "plan_outputs": [flow, risk, sensitivity, "table:synthetic_contrasts", "table:synthetic_curve",
                         "table:synthetic_linear_sensitivity", "log:synthetic_receipt"],
        "exposure_column": "marker", "outcome_column": "endpoint", "outcome_time_column": "event_hours",
        "observation_duration_column": observation, "observation_duration_unit": "hours", "landmark_hours": 24,
        "required_adjustment_columns": [], "categorical_adjustment_columns": [],
        "alternative_exposure_columns": [], "dependence": None,
        "spline_knot_quantiles": [0.1, 0.5, 0.9], "spline_reference": "median_in_primary_population",
        "curve_quantile_range": [0.1, 0.9], "curve_points": 41, "linear_sensitivity_per_unit": 1.0,
        "interpretation": "descriptive_prognostic_association_not_causal",
        "adjusted_absolute_risk_product": risk, "population_flow_product": flow,
        "variable_opportunity_sensitivity_product": sensitivity,
    })
    rng = np.random.default_rng(17)
    frame = pd.DataFrame({
        "marker": rng.normal(size=240), "endpoint": rng.binomial(1, 0.3, size=240),
        "event_hours": 48.0, observation: 72.0,
    })
    frame.loc[:29, ["endpoint", "event_hours"]] = [1, 24]
    frame.loc[10:49, observation] = 12
    frame.loc[50:54, observation] = float("nan")
    summary = run_landmark_spline_association(
        frame=frame, authority=authority, runtime_projection_sha256="b" * 64, out_dir=tmp_path,
    )
    receipt = summary["scientific_runtime_receipt"]
    assert receipt["eligibility_exclusions"] == {
        "source_n": 240, "early_deaths_n": 30, "short_observation_n": 40, "overlap_n": 20,
    }
    assert receipt["population_flow"][1]["n"] == 185
    table = pd.read_csv(tmp_path / summary["output_files"][flow])
    assert table["landmark_hours"].eq(receipt["landmark_hours"]).all()
    assert table["observation_clock"].eq(receipt["eligibility_predicate"]["observation_clock"]).all()
    sensitivity_row = pd.read_csv(tmp_path / summary["output_files"][sensitivity]).iloc[0]
    assert sensitivity_row["Hospital observation shorter than the 24 h landmark"] == 40


def test_missing_landmark_has_editorial_item(tmp_path):
    from easyicu.research_agent.reporting.manuscript_figures import build_manuscript_figures
    from easyicu.research_agent.reporting.manuscript_finding_classes import classify_finding_code

    store = EvidenceStore(tmp_path / "run")
    figure = store.register_json(
        kind="log", description="Missing eligibility", filename="missing.figure_contract.json",
        payload={"figure_id": "figure:flow", "width_mm": 100, "height_mm": 60,
                 "core_claim": "Cohort eligibility", "archetype": "quantitative_grid",
                 "reader_caption": "The landmark time is not recorded.",
                 "panels": [{"panel_id": "flow", "title": "Cohort eligibility",
                             "role": "cohort_accounting", "claim": "Cohort eligibility",
                             "metadata": {"cohort_flow_scope": "eligibility_only"}}]},
        produced_by_step="plot",
    )
    path = tmp_path / "missing.png"
    path.write_bytes(b"synthetic image bytes")
    store.register_file(kind="figure", description="Eligibility figure", source_path=path, produced_by_step="plot",
                        inputs=[figure.evidence_id], metadata={"contract_evidence_id": figure.evidence_id})
    gallery = build_manuscript_figures(evidence_records=store.records(), run_dir=store.root)
    assert "not recorded" not in gallery.figures[0].caption
    (finding,) = gallery.findings
    assert classify_finding_code(finding.detail["reason_code"]) == "editorial"


def test_legacy_sensitivity_header_uses_registered_observation_clock(tmp_path):
    from easyicu.webserver.agent_pipeline_runs import _table_projection

    store, _, _ = _registered(tmp_path / "run", legacy=True)
    path = tmp_path / "sensitivity.csv"
    path.write_text("icu_observation_shorter_than_landmark_n\n40\n", encoding="utf-8")
    store.register_file(kind="table", source_path=path, description="Synthetic sensitivity",
                        produced_by_step="fit", generation_mode="deterministic_standard")
    (table,) = _table_projection(store.root)["tables"]
    assert table["headers"] == ["Hospital observation shorter than the 36 h landmark"]

    missing = EvidenceStore(tmp_path / "missing")
    missing.register_file(kind="table", source_path=path, description="Synthetic sensitivity",
                          produced_by_step="fit", generation_mode="deterministic_standard")
    (table,) = _table_projection(missing.root)["tables"]
    assert table["headers"] == ["Observation shorter than the landmark"]
    assert table["editorial_open_items"][0]["code"] == "MANUSCRIPT_LANDMARK_REGISTRATION_MISSING"


def test_exclusions_bind_each_count_and_its_denominator(tmp_path):
    store, _, steps = _registered(tmp_path)
    fact = next((fact for fact in compile_cohort_attrition_report_facts(steps, store) if "met both" in fact.text), None)
    assert fact is not None
    assert "30 of 200" in fact.text and "40 of 200" in fact.text and "20 of 200" in fact.text
    _, bindings, _ = bind_numeric_values(fact.scaffold, evidence=store, enforcement_mode=EvidenceEnforcementMode.STRICT)
    assert {claim.source_field.rsplit(".", 1)[-1] for claim in bindings.values()} == {
        "source_n", "early_deaths_n", "short_observation_n", "overlap_n",
    }


def test_small_exclusion_cells_use_existing_suppression_policy(tmp_path):
    store, _, steps = _registered(tmp_path, exclusions={
        "source_n": 200, "early_deaths_n": 30, "short_observation_n": 20, "overlap_n": 5,
    })
    fact = next((fact for fact in compile_cohort_attrition_report_facts(steps, store) if "met both" in fact.text), None)
    assert fact is not None
    assert "met both exclusion criteria (count suppressed among 200 ICU stays)" in fact.text
    _, bindings, _ = bind_numeric_values(fact.scaffold, evidence=store, enforcement_mode=EvidenceEnforcementMode.STRICT)
    assert not any(claim.source_field.endswith(".overlap_n") for claim in bindings.values())


def test_writer_source_count_is_relabelled_by_registered_binding(tmp_path):
    store, record, steps = _registered(tmp_path)
    prose = f"## Abstract\n\n**Results:** The analysis cohort included 200 ICU stays {{evidence:{record.evidence_id}}}.\n"
    text, feedback = adjudicate_registered_sentences(prose, evidence=store, per_step_records=steps, run_dir=None)
    assert "The source cohort included 200 ICU stays" in text
    assert [item.code for item in feedback] == ["MANUSCRIPT_COHORT_COUNT_ROLE_REPAIRED"]


def test_table_one_source_count_uses_its_role_in_writer_and_host_prose(tmp_path):
    from easyicu.research_agent.reporting.descriptive_report_facts import _compile_grouped_table_one_cohort_report_facts
    from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, TableOneSpec

    store, _, steps = _registered(tmp_path)
    shared_input = "artifact:synthetic_cohort"
    baseline = AnalysisStep(
        step_id="baseline", intent="Describe the source cohort", method="table_one",
        inputs=[shared_input, "group", "marker"], expected_outputs=["table:table_one"],
        table_one_spec=TableOneSpec(
            schema_version="easyicu.table_one/2", p_values_required=False,
            p_value_adjustment="not_applicable_repeated_units",
            group_by="group", group_levels=[0, 1],
            variables=[{"name": "marker", "variable_kind": "continuous", "summary": "median_iqr",
                        "test": "none_descriptive_smd_only"}],
        ),
    )
    model = AnalysisStep(
        step_id="fit", intent="Fit a landmark association", method="signed_landmark_restricted_cubic_spline",
        inputs=[shared_input], expected_outputs=["table:synthetic_population_flow"], planned_analysis_role="primary",
    )
    plan = AnalysisPlan(research_question="How does a marker relate to an endpoint?", steps=[baseline, model])
    summary = {
        "status": "ok", "analysis_family": "grouped_table_one", "cohort_n": 200, "variables": ["marker"],
        "output_files": {"table:table_one": "table_one.csv"}, "cohort_input_key": shared_input,
    }
    record = store.register_json(
        kind="statistic", description="Synthetic baseline characteristics", filename="step_summary.json",
        payload=summary, produced_by_step="baseline", generation_mode="deterministic_standard",
    )
    store.register_step_summary_numerics(step_id="baseline", evidence_id=record.evidence_id, summary=summary)
    steps.append({"step_id": "baseline", "status": "ok", "step_summary": summary,
                  "evidence_ids": [record.evidence_id], "step_summary_evidence_id": record.evidence_id})
    prose = f"## Results\n\nThe analysis cohort included 200 ICU stays {{evidence:{record.evidence_id}}}.\n"
    text, feedback = adjudicate_registered_sentences(prose, evidence=store, per_step_records=steps,
                                                    run_dir=None, plan=plan)
    assert "The source cohort included 200 ICU stays" in text
    assert [item.code for item in feedback] == ["MANUSCRIPT_COHORT_COUNT_ROLE_REPAIRED"]
    (fact,) = _compile_grouped_table_one_cohort_report_facts(steps, store, plan=plan)
    assert fact.text.startswith("The source cohort")


def test_model_denominator_is_reported_in_abstract_and_results(tmp_path):
    from dataclasses import asdict

    from easyicu.research_agent.reporting.descriptive_report_facts import (
        place_descriptive_report_facts, place_primary_result_summaries,
    )
    from easyicu.research_agent.reporting.manuscript_finding_classes import classify_finding
    from easyicu.research_agent.reporting.manuscript_quality import audit_manuscript_quality

    store, _, steps = _registered(tmp_path)
    facts = compile_cohort_attrition_report_facts(steps, store)
    model = next((fact for fact in facts if "model analyzed" in fact.text), None)
    assert model is not None
    assert model.text == "The primary model analyzed 120 ICU stays"
    assert model.required_result_sections == ("Abstract", "Results")
    text = "## Abstract\n\n**Results:**\n\n## Results\n\n### Cohort characteristics\n"
    audit = audit_manuscript_quality(text, expected_primary_result_facts=(model,))
    omissions = [finding for finding in audit.findings if finding.code == "MANUSCRIPT_LANDMARK_POPULATION_REPORT_MISSING"]
    assert {finding.section for finding in omissions} == {"Abstract", "Results"}
    assert all(not classify_finding(finding.code, asdict(finding), bound_literals=()).blocking for finding in omissions)
    placed = place_primary_result_summaries(place_descriptive_report_facts(text, (model,)), (model,))
    assert placed.count(model.scaffold) == 2
    _, bindings, _ = bind_numeric_values(placed, evidence=store, per_step_records=steps,
                                       enforcement_mode=EvidenceEnforcementMode.STRICT)
    assert {claim.count_role for claim in bindings.values()} == {"analysed"}
    assert {claim.source_field for claim in bindings.values()} == {"scientific_runtime_receipt.complete_case_n"}
