"""Archived-manuscript regressions exercised with synthetic evidence."""

import json

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementError, EvidenceStore
from easyicu.research_agent.reporting.manuscript_labels import RegisteredLabelSpans, paper_language_display_labels
from easyicu.research_agent.reporting.manuscript_method_facts import (
    method_fact_binding, place_manuscript_method_facts, prepare_baseline_availability,
)
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.manuscript_tables import ManuscriptTableProjectionError, build_manuscript_tables
from easyicu.research_agent.reporting.writer_evidence import repair_writer_sensitivity_counts
from easyicu.research_agent.schema import AnalysisPlan, ResearchContext


_SCAFFOLD = "# Synthetic study\n\n**Keywords:**\n\n## Abstract\n\n## Methods\n\n### Variables\n\n### Software and reproducibility\n\n## Results\n"
_ESTIMAND = "Adjusted odds of transfer at assay values versus 2 units among eligible stays"


def _register(store, filename, payload, **kwargs):
    return store.register_text(
        text=json.dumps(payload), filename=filename, description="Synthetic evidence", **kwargs,
    )


def _report_source(tmp_path):
    store = EvidenceStore(tmp_path, enforcement_mode="strict")
    context = ResearchContext.model_validate({
        "research_question": "Does the observed assay relate to transfer?",
        "cohort": {"cohort_name": "Eligible stays", "database": "synthetic", "n_stays": 100,
                   "provenance": {"source_identity": {
                       "database": "synthetic", "registration_id": "test-source", "version": "2.4",
                   }}},
        "primary_exposure": "assay", "target_outcome": "transfer",
        "variables": [
            {"name": "assay", "description": "Serum marker", "dtype": "float64",
             "source_concept": "marker", "item_ids": ["180"], "unit": "units",
             "unit_normalization": "Converted to reference units"},
            {"name": "transfer", "description": "Care transfer", "dtype": "bool"},
        ],
    })
    candidate = dict(
        design_id="selected_design", analysis_type="association", estimand=_ESTIMAND,
        time_zero="12 hours after admission", observation_window="Until hospital discharge",
        primary_method="Adjusted logistic regression", required_variables=["assay", "transfer"],
        assumptions=["Complete case analysis"], novelty_positioning="A synthetic example",
        figure_role="Illustrate the contrasts", supports="A descriptive association",
        cannot_prove="Causal effects", disposition="selected", decision_reason="Prespecified design choice",
    )
    plan = AnalysisPlan.model_validate({
        "research_question": context.research_question, "steps": [],
        "design_selection": {"candidates": [candidate, {
            **candidate, "design_id": "rejected_design", "disposition": "rejected",
            "estimand": "Unadjusted odds among eligible stays",
        }]},
    })
    for key, model in (("research_context", context), ("analysis_plan", plan)):
        _register(store, key + ".json", model.model_dump(mode="json"), kind="log",
                  evidence_id=key, producer="pipeline", generation_mode="system")
    return store, context, plan


def _project(store, context, plan):
    spans = RegisteredLabelSpans()
    fit = _register(store, "step_summary.json", {"status": "ok", "scientific_runtime_receipt": {
        "schema_version": "easyicu.landmark_spline_runtime_receipt/1",
        "protocol_content_sha256": "a" * 64, "execution_contract_sha256": "b" * 64,
        "runtime_projection_sha256": "c" * 64, "landmark_hours": 12,
        "population_rule": "eligible records at the landmark",
        "spline_knot_quantiles": [0.1, 0.5, 0.9], "observed_knots": [1.25, 2.0, 4.0],
        "adjustment_columns": [], "primary_population_n": 100, "complete_case_n": 100, "events": 20,
        "functional_form_comparison": {
            "comparison": "restricted_cubic_spline_vs_linear", "likelihood_ratio_statistic": 1.1,
            "degrees_of_freedom": 1, "p_value": 0.2,
            "linear_aic": 100, "spline_aic": 102, "linear_bic": 104, "spline_bic": 106,
        },
        "interpretation": "descriptive_prognostic_association_not_causal",
    }}, kind="statistic", evidence_id="fit", produced_by_step="fit", generation_mode="deterministic_standard")
    steps = [{"step_id": "fit", "status": "ok", "evidence_ids": [fit.evidence_id]}]
    text, facts = prepare_baseline_availability(
        _SCAFFOLD, evidence=store, records=steps, context=context, labels={}, language="en",
        label_spans=spans, plan=plan,
    )
    text = place_manuscript_method_facts(text, facts)[0]
    return text, method_fact_binding(store, steps, extra_facts=facts, label_spans=spans), steps


def test_reproducibility_restores_verified_release_and_extraction_rules(tmp_path):
    store, context, plan = _report_source(tmp_path)
    text, _, _ = _project(store, context, plan)
    software = text.split("### Software and reproducibility", 1)[1].split("## Results", 1)[0]
    assert "release 2.4" in software
    assert "Converted to reference units" in software
    assert "concept identifier “marker”" in software
    assert "source item identifiers for Serum marker were 180" in software
    assert "used knots at 1.25, 2.0, 4.0" in software
    assert "logit of the outcome probability = intercept + restricted cubic spline" in software
    assert "{evidence:research_context}" in software


def test_selected_estimand_is_delivered_with_plan_owned_numeric_binding(tmp_path):
    store, context, plan = _report_source(tmp_path)
    text, options, steps = _project(store, context, plan)
    assert "versus 2 units among eligible stays" in text.split("## Methods", 1)[0]
    assert "12 hours after admission" in text.split("## Methods", 1)[1]
    bound = store.bind_manuscript(text, per_step_records=steps)
    _, bindings, _ = bind_numeric_values(bound, evidence=store, per_step_records=steps, **options)
    assert any(c.source_field.endswith(".estimand") for c in bindings.values())
    with pytest.raises(EvidenceEnforcementError):
        bind_numeric_values(bound.replace("versus 2 units", "versus 71.25 units"),
                            evidence=store, per_step_records=steps, **options)


def test_empty_keywords_are_filled_from_registered_question_variables(tmp_path):
    store, context, plan = _report_source(tmp_path)
    text, _, _ = _project(store, context, plan)
    assert "**Keywords:** Serum marker, Care transfer" in text


def test_code_cased_source_alias_uses_registered_expansion(monkeypatch):
    context = ResearchContext.model_validate({
        "research_question": "Describe signal coverage",
        "cohort": {"cohort_name": "Synthetic", "database": "synthetic", "n_stays": 100},
        "variables": [
            {"name": "aux", "description": "Auxiliary signal amplitude", "dtype": "float64"},
            {"name": "other_day_max", "description": "Peak signal", "source_concept": "otherdemo", "dtype": "float64"},
        ],
    })
    assert paper_language_display_labels(context, {"aux": "Aux"}, include_unlabeled=True)["aux"] == (
        "Auxiliary signal amplitude"
    )
    from easyicu.research_agent.reporting import manuscript_labels

    monkeypatch.setattr(
        manuscript_labels, "_dictionary_concept_label",
        lambda key, *, language: "Oxygen signal index" if key == "otherdemo" else None,
    )
    project = manuscript_labels.paper_table_text_projector(context, {}, language="en")
    assert project("Otherdemo") == "Oxygen signal index"


def _contrast_summary(store):
    source = _register(store, "points.json", {}, kind="table", evidence_id="points", producer="pipeline")
    linear = _register(store, "linear.json", {}, kind="table", evidence_id="linear", producer="pipeline")
    rows = [
        {"axis": "primary", "model_id": "base", "independent_variant": True},
        {"axis": "functional_form", "model_id": "linear", "independent_variant": True},
        {"axis": "model", "model_id": "alternate", "independent_variant": True},
        {"axis": "model", "model_id": "alternate", "independent_variant": True},
    ]
    points = [
        dict(kind="spline_point", source_evidence_id="points", value=value, reference=2,
             estimate=effect, lower=effect - 0.2, upper=effect + 0.2)
        for value, effect in ((1, 0.7), (4, 1.4))
    ]
    return dict(
        status="ok", analysis_family="robustness_sensitivity", authority_kind="signed_landmark_spline_robustness",
        primary_effect_is_nonlinear_curve_summary=False, runtime_projection_sha256="d" * 64,
        complete_case_n=100, primary_or=points[1]["estimate"], primary_ci_low=points[1]["lower"],
        primary_ci_high=points[1]["upper"], robustness_rows=rows,
        input_bindings=[dict(evidence_id=x.evidence_id, sha256=x.sha256, loaded=True) for x in (source, linear)],
        reportable_model_contrasts=dict(
            schema_version="easyicu.model_contrast_reporting/1",
            execution_owner="landmark_spline_robustness_executor_v1",
            interpretation="descriptive_prognostic_association_not_causal", runtime_projection_sha256="d" * 64,
            exposure="assay", outcome="transfer", exposure_unit="units", landmark_hours=12,
            population_rule="alive_and_under_observation_at_landmark_with_valid_exposure",
            n=100, events=20, adjustment_columns=[], confidence_level=0.95,
            interval_method="wald_log_odds", variance_estimator="model_based",
            contrasts=[*points, dict(kind="linear_increment", source_evidence_id="linear",
                                     value=1, estimate=1.2, lower=1.1, upper=1.4)],
        ),
    )


def _registered_summary(store):
    payload = _contrast_summary(store)
    record = _register(store, "step_summary.json", payload, kind="statistic",
                       evidence_id="sensitivity", produced_by_step="sensitivity",
                       producer="signed", generation_mode="deterministic_standard")
    ledger = dict(step_id="sensitivity", status="ok", evidence_ids=[record.evidence_id],
                  step_summary_evidence_id=record.evidence_id, step_summary=payload)
    return record, ledger


def test_primary_result_table_uses_all_registered_primary_points(tmp_path):
    store = EvidenceStore(tmp_path)
    record, _ = _registered_summary(store)
    plan = AnalysisPlan.model_validate({
        "research_question": "Does the assay relate to transfer?", "steps": [{
            "step_id": "sensitivity", "intent": "Project signed contrasts", "inputs": ["assay"],
            "expected_outputs": ["table:contrasts"],
        }],
    })
    tables = build_manuscript_tables(plan=plan, evidence_records=store.records(), run_dir=tmp_path)
    assert tables and tables[0].source_sha256 == record.sha256
    assert tuple(row[1] for row in tables[0].rows) == ("0.7", "1.4")
    edited = tmp_path / store.get("points").relative_path
    edited.write_text('{"altered": true}', encoding="utf-8")
    with pytest.raises(ManuscriptTableProjectionError):
        build_manuscript_tables(plan=plan, evidence_records=store.records(), run_dir=tmp_path)


def test_same_model_at_multiple_coordinates_counts_once(tmp_path):
    store = EvidenceStore(tmp_path)
    _, ledger = _registered_summary(store)
    findings = []
    text = repair_writer_sensitivity_counts(
        "## Results\n\nFigure 2 shows 3 independent variants.\n",
        evidence=store, records=[ledger], findings=findings,
    )
    assert "2 independent sensitivity variants {evidence:sensitivity}" in text
    assert any(item.severity == "warning" for item in findings)
    subset = "## Results\n\nFigure 2 shows 1 independent variant.\n"
    assert repair_writer_sensitivity_counts(
        subset, evidence=store, records=[ledger], findings=[],
    ) == subset
    findings.clear()
    repair_writer_sensitivity_counts(
        "## Results\n\nThree independent sensitivity variants differed.\n",
        evidence=store, records=[ledger], findings=findings,
    )
    assert any(item.severity == "error" for item in findings)
