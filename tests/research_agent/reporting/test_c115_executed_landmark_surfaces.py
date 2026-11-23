"""One executed landmark predicate governs every reporting surface."""

import json
import re

import numpy as np
import pandas as pd
from pydantic import Field

from easyicu.research_agent.acquisition.hospital_mortality_followup import (
    HOSPITAL_MORTALITY_FOLLOWUP_COLUMNS,
)
from easyicu.research_agent.authority.current_case_scientific_runtime import (
    LandmarkSplineRuntimeAuthority,
)
from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementMode, EvidenceStore
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.contracts.typed_schema import typed_product_schema_receipt
from easyicu.research_agent.execution.runners.cohort_flow_figure_executor import run_cohort_flow_figure
from easyicu.research_agent.execution.runners.landmark_spline_executor import run_landmark_spline_association
from easyicu.research_agent.reporting.cohort_and_diagnostic_facts import compile_cohort_attrition_report_facts
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values


class _SyntheticLandmarkAuthority(LandmarkSplineRuntimeAuthority):
    # The production authority fixes the hour at 24. Vary only that field here
    # so a hard-coded default is observable, while keeping digest validation.
    landmark_hours: int = Field(gt=0)


def test_report_surfaces_use_one_executed_landmark(tmp_path):
    observation = HOSPITAL_MORTALITY_FOLLOWUP_COLUMNS[-1]
    flow, risk, sensitivity = ("table:synthetic_population_flow", "table:synthetic_risk", "table:synthetic_opportunity")
    authority_body = {
        "schema_version": "easyicu.landmark_spline_runtime_authority/2",
        "authority_kind": "landmark_spline_association",
        "protocol_content_sha256": "a" * 64,
        "plan_method": "signed_landmark_restricted_cubic_spline",
        "plan_intent": "Fit a synthetic landmark association.",
        "plan_outputs": [flow, risk, sensitivity, "table:synthetic_contrasts", "table:synthetic_curve",
                         "table:synthetic_linear_sensitivity", "log:synthetic_receipt"],
        "exposure_column": "marker", "outcome_column": "endpoint", "outcome_time_column": "event_hours",
        "observation_duration_column": observation, "observation_duration_unit": "hours", "landmark_hours": 30,
        "required_adjustment_columns": [], "categorical_adjustment_columns": [],
        "alternative_exposure_columns": [], "dependence": None,
        "spline_knot_quantiles": [0.1, 0.5, 0.9], "spline_reference": "median_in_primary_population",
        "curve_quantile_range": [0.1, 0.9], "curve_points": 41, "linear_sensitivity_per_unit": 1.0,
        "interpretation": "descriptive_prognostic_association_not_causal",
        "adjusted_absolute_risk_product": risk, "population_flow_product": flow,
        "variable_opportunity_sensitivity_product": sensitivity,
    }
    authority = _SyntheticLandmarkAuthority.model_validate_json(json.dumps({
        **authority_body, "execution_contract_sha256": canonical_sha256(authority_body),
    }))
    rng = np.random.default_rng(17)
    frame = pd.DataFrame({
        "marker": rng.normal(size=240), "endpoint": rng.binomial(1, 0.3, size=240),
        "event_hours": 48.0, observation: 72.0,
    })
    # Equal, overlapping counts force STRICT binding to use the clause's field.
    frame.loc[:29, ["endpoint", "event_hours"]] = [1, authority.landmark_hours]
    frame.loc[20:49, observation] = 12

    out_dir = tmp_path / "fit"
    summary = run_landmark_spline_association(
        frame=frame, authority=authority, runtime_projection_sha256="b" * 64, out_dir=out_dir,
    )
    assert summary["status"] == "ok"
    receipt = summary["scientific_runtime_receipt"]
    hours = receipt["landmark_hours"]
    clock = receipt["eligibility_predicate"]["observation_clock"]
    eligible, observation_label = {
        "hospital": ("alive and still under hospital observation", "hospital observation"),
        "icu": ("alive and in the ICU", "ICU observation"),
        "recorded": ("alive and still under observation", "observation"),
    }[clock]
    predicate = f"At the landmark, {hours:g} hours after ICU admission, eligibility required patients to be {eligible}"

    store = EvidenceStore(tmp_path)
    record = store.register_json(
        kind="statistic", description="Synthetic association model", filename="step_summary.json",
        payload=summary, produced_by_step="fit", generation_mode="deterministic_standard",
    )
    store.register_step_summary_numerics(step_id="fit", evidence_id=record.evidence_id, summary=summary)
    flow_record = store.register_file(
        kind="table", description="Executed population flow", source_path=out_dir / summary["output_files"][flow],
        produced_by_step="fit", generation_mode="deterministic_standard",
    )
    steps = [{
        "step_id": "fit", "status": summary["status"], "step_summary": summary,
        "evidence_ids": [record.evidence_id, flow_record.evidence_id],
        "step_summary_evidence_id": record.evidence_id,
    }]

    methods = " ".join(fact.text for fact in store.manuscript_method_facts() if fact.evidence_id == record.evidence_id)
    assert predicate in methods, "Methods eligibility must match the executed predicate"

    product = flow.partition(":")[2]
    flow_contract = typed_product_schema_receipt(
        artifact_path=store.root / flow_record.relative_path, expected_sha256=flow_record.sha256,
    )
    assert flow_contract is not None
    flow_binding = {
        "declared_kind": "table", "evidence_kind": "table", "product": product,
        "relative_path": flow_record.relative_path, "sha256": flow_record.sha256,
        "evidence_id": flow_record.evidence_id, "produced_by_step": "fit",
        "identity_row": {"input_key": flow, "product": product, "sha256": flow_record.sha256},
        "product_contract": flow_contract, "consumption_contract": {"mode": "all_rows"},
    }
    figure_dir = tmp_path / "figure"
    figure = run_cohort_flow_figure(
        out_dir=figure_dir, run_dir=store.root, step_id="flow_figure", figure_product="synthetic_flow",
        source_input=flow, resolved_inputs={"step_id": "flow_figure", "inputs": {flow: flow_binding}},
    )
    figure_contract = json.loads((figure_dir / figure["figure_contract"]).read_text(encoding="utf-8"))
    assert predicate in figure_contract["reader_caption"], "Figure caption eligibility must match the executed predicate"

    headers = pd.read_csv(out_dir / summary["output_files"][sensitivity], nrows=0).columns
    header = f"{observation_label[0].upper()}{observation_label[1:]} shorter than the {hours:g} h landmark"
    assert header in headers, "Sensitivity header must match the executed predicate"

    (attrition,) = (
        fact for fact in compile_cohort_attrition_report_facts(steps, store)
        if fact.evidence_id == record.evidence_id and fact.text.startswith("The eligibility ledger recorded ")
    )
    exclusions = receipt["eligibility_exclusions"]
    denominator = f"{exclusions['source_n']:,}"
    clauses = (
        ("deaths at or before the landmark", "early_deaths_n"),
        (f"{observation_label} shorter than the landmark", "short_observation_n"),
    )
    for label, field in clauses:
        assert f"{label} (n = {exclusions[field]:,} of {denominator} " in attrition.text, (
            f"{field} must state its source denominator"
        )

    bound, bindings, untraced = bind_numeric_values(
        attrition.scaffold, evidence=store, per_step_records=steps, enforcement_mode=EvidenceEnforcementMode.STRICT,
    )
    assert not untraced
    prefix = "scientific_runtime_receipt.eligibility_exclusions."
    for label, field in clauses:
        match = re.search(
            rf"{re.escape(label)} \(n = {exclusions[field]:,}\[\^(\w+)\] of {denominator}\[\^(\w+)\] ",
            bound,
        )
        assert match is not None, f"STRICT binding must cite both numbers for {field}"
        numerator_ref, denominator_ref = match.groups()
        assert bindings[numerator_ref].source_field == prefix + field
        assert bindings[denominator_ref].source_field == prefix + "source_n"
        assert bindings[numerator_ref].evidence_id == bindings[denominator_ref].evidence_id == record.evidence_id
