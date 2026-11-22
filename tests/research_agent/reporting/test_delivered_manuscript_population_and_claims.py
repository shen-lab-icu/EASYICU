"""Synthetic regressions for registered manuscript populations and claims."""

import csv
import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementMode, EvidenceStore
from easyicu.research_agent.authority.manuscript_claim_policy import filter_evidence_bound_scaffold
from easyicu.research_agent.authority.scientific_claims import ScientificClaim
from easyicu.research_agent.reporting.cohort_and_diagnostic_facts import (
    compile_cohort_attrition_report_facts,
)
from easyicu.research_agent.reporting.descriptive_report_facts import render_descriptive_report_claims
from easyicu.research_agent.reporting.manuscript_method_facts import place_manuscript_method_facts
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.manuscript_tables import (
    ManuscriptTableProjectionError,
    build_manuscript_tables,
)
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, ResearchContext


def _register(store, name, payload, *, kind="statistic", step="synthetic"):
    path = store.root / name
    if isinstance(payload, list):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(payload[0]))
            writer.writeheader()
            writer.writerows(payload)
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")
    return store.register_file(
        kind=kind,
        source_path=path,
        description="Synthetic reporting authority",
        produced_by_step=step,
        producer="pipeline",
        generation_mode="deterministic_standard",
    )


def _flag_context():
    return ResearchContext.model_validate({
        "research_question": "Describe the frequency of a status.",
        "cohort": {"cohort_name": "synthetic", "database": "miiv", "n_stays": 100},
        "primary_exposure": "status_flag",
        "variables": [{
            "name": "status_flag",
            "dtype": "int64",
            "description": "Recorded status requires a score increase of at least 2 points",
            "observed_domain": {"is_binary": True, "levels": [0, 1]},
            "clinical_definition": {
                "contract_id": "synthetic", "definition": "Synthetic status",
                "version": "1", "source_id": "synthetic",
                "status": "source_bound_golden", "canonical_definition": True,
                "validation_status": "independent_clinical_review_pending",
            },
            "derived_from_concepts": ["score_component", "event_input"],
            "observation_semantics": {
                "kind": "positive_only_event", "event_count_column": "status_count",
                "measured_column": "status_measured", "representative_column": "status_flag",
            },
        }],
    })


def test_conflicting_clinical_level_label_stops_manuscript_projection(tmp_path):
    context = _flag_context()
    plan = AnalysisPlan.model_construct(
        display_labels={"status_flag=1": "Score reached 4 points"},
        steps=[AnalysisStep.model_construct(
            step_id="baseline", table_one_spec=SimpleNamespace(group_by="status_flag"),
        )],
    )
    with pytest.raises(ManuscriptTableProjectionError, match="registered exposure definition"):
        build_manuscript_tables(plan=plan, evidence_records=(), run_dir=tmp_path, context=context)


def test_derived_flag_methods_distinguish_event_absence_and_component_missingness(tmp_path):
    store = EvidenceStore(tmp_path)
    path = tmp_path / "context.json"
    path.write_text(_flag_context().model_dump_json(), encoding="utf-8")
    store.register_file(
        kind="log", source_path=path, description="Synthetic context",
        evidence_id="research_context", producer="pipeline", generation_mode="system",
    )
    methods = " ".join(fact.text for fact in store.manuscript_method_facts())
    assert "no recorded event" in methods
    assert "raw inputs" in methods
    assert "were coded" not in methods


def test_methods_report_the_registered_nonmissing_covariate_denominator(tmp_path):
    store = EvidenceStore(tmp_path)
    _register(store, "table_one.csv", [{
        "variable": "baseline_measure", "group": "Overall", "category": "",
        "denominator_n": 100, "nonmissing_n": 80, "missing_n": 20,
    }], kind="table")
    facts = store.manuscript_method_facts()
    assert any("baseline measure" in fact.text and "80 of 100" in fact.text
               and fact.typed_values == (80, 100) for fact in facts)
    scaffold, _ = place_manuscript_method_facts("## Methods\n\n### Variables\n", facts)
    strict, removed = store.enforce_evidence_bound_scaffold(scaffold)
    assert not removed and facts[0].scaffold in strict


def _landmark_fixture(tmp_path):
    store = EvidenceStore(tmp_path)
    summary = {
        "status": "ok",
        "deterministic_standard_analysis": "signed_landmark_analysis_cohort",
        "n_source": 100,
        "n_eligible": 70,
        "landmark_runtime_receipt": {
            "schema_version": "easyicu.landmark_categorical_cohort_runtime_receipt/1",
            "landmark_hours": 12,
            "require_alive_at_landmark": True,
            "exclude_negative_event_times": True,
        },
        "output_files": {"table:cohort_flow": "cohort_flow.csv"},
    }
    summary_record = _register(store, "step_summary.json", summary)
    stages = [
        ("source_cohort", 100, 0, 100),
        ("nonnegative_event_time", 100, 0, 100),
        ("alive_at_landmark", 100, 20, 80),
        ("observed_at_landmark", 80, 10, 70),
    ]
    table = _register(store, "cohort_flow.csv", [
        dict(step_order=index, predicate_kind=stage, n_before=before, n_excluded=excluded,
             n_remaining=remaining, landmark_hours=12)
        for index, (stage, before, excluded, remaining) in enumerate(stages)
    ], kind="table")
    rows = [{
        "status": "ok", "step_id": "synthetic", "step_summary": summary,
        "step_summary_evidence_id": summary_record.evidence_id,
        "evidence_ids": [summary_record.evidence_id, table.evidence_id],
    }]
    return store, rows, table


def test_signed_landmark_methods_state_early_events_short_observation_and_unknown_times(tmp_path):
    store, _, table = _landmark_fixture(tmp_path)
    facts = store.manuscript_method_facts()
    assert any(
        fact.evidence_id == table.evidence_id and fact.typed_values == (12,)
        and all(phrase in fact.text for phrase in (
            "at or before the landmark", "missing observation duration",
            "missing event times prevent eligibility assessment",
        ))
        for fact in facts
    )
    scaffold, _ = place_manuscript_method_facts("## Methods\n\n### Variables\n", facts)
    strict, removed = store.enforce_evidence_bound_scaffold(scaffold)
    assert not removed and facts[0].scaffold in strict


def test_signed_landmark_abstract_and_results_use_the_registered_flow(tmp_path):
    store, records, table = _landmark_fixture(tmp_path)
    facts = compile_cohort_attrition_report_facts(records, store)
    assert any(
        fact.evidence_id == table.evidence_id and "70" in fact.text
        and "eligible" in fact.text and fact.required_result_sections == ("Abstract", "Results")
        for fact in facts
    )
    assert any("20" in fact.text and "80" in fact.text for fact in facts)
    assert any("10" in fact.text and "70" in fact.text for fact in facts)
    draft = (
        "## Abstract\n\n**Methods:** Every input row was analyzed. We used existing records.\n\n"
        "**Results:**\n\n## Methods\n\n### Study design and cohort\n\n"
        "All source records were included.\n\n## Results\n\n### Cohort characteristics\n"
    )
    projected = render_descriptive_report_claims(draft, facts)
    assert "**Methods:** We used existing records." in projected
    assert "All source records" not in projected
    assert "**Results:** Of 100 source ICU stays, 70 were eligible at the landmark" in projected
    assert "### Cohort characteristics\n\nOf 100 source ICU stays, 70 were eligible" in projected
    bound = store.bind_manuscript(projected, per_step_records=records)
    _, _, untraced = bind_numeric_values(
        bound, evidence=store, per_step_records=records,
        enforcement_mode=EvidenceEnforcementMode.STRICT,
    )
    assert not untraced


def test_primary_model_and_covariate_complete_case_sensitivity_keep_distinct_denominators(tmp_path):
    store, records, _ = _landmark_fixture(tmp_path)
    primary = {
        "status": "ok", "analysis_role": "primary", "n_total": 60,
        "landmark_runtime_receipt": {
            "schema_version": "easyicu.landmark_categorical_association_runtime_receipt/1",
            "n_analyzed": 60, "n_eligible": 70,
        },
        "model_contracts": [{"analysis_role": "primary", "model_id": "primary"}],
    }
    sensitivity = {
        "status": "ok", "analysis_family": "robustness_sensitivity",
        "primary_model_id": "primary", "complete_case_n": 40,
    }
    for step, summary in (("primary", primary), ("sensitivity", sensitivity)):
        source = _register(store, "step_summary.json", summary, step=step)
        records.append({
            "step_id": step, "status": "ok", "step_summary": summary,
            "step_summary_evidence_id": source.evidence_id,
            "evidence_ids": [source.evidence_id],
        })
    facts = compile_cohort_attrition_report_facts(records, store)
    assert any("categorical-contrast model analyzed 60" in fact.text for fact in facts)
    assert any("covariate-complete-case sensitivity analysis used 40" in fact.text for fact in facts)


def test_binary_distribution_methods_state_how_early_and_untimed_events_are_counted(tmp_path):
    store = EvidenceStore(tmp_path)
    receipt = {
        "analysis_role": "primary", "analysis_set": "bound_typed_cohort",
        "interpretation_ceiling": "descriptive_unadjusted_not_causal",
    }
    _register(store, "step_summary.json", {
        **receipt, "status": "ok", "interpretation_class": "exposure_outcome_distribution",
        "denominator_policy": "all_declared_rows", "missing_outcome_policy": "fail_closed",
        "descriptive_estimates": {
            **receipt, "schema_version": "easyicu.exposure_outcome_descriptive_estimates/1",
            "exposure_prevalence": [{}], "outcome_absolute_risks": [{}],
        },
    })
    assert any(
        all(phrase in fact.text for phrase in (
            "early events", "short stays", "without event times", "registered binary endpoint",
        ))
        for fact in store.manuscript_method_facts()
    )


def test_primary_frequency_has_its_own_population_label():
    claim = ScientificClaim.model_validate({
        "claim_id": "observed_outcome_frequency", "claim_type": "descriptive_absolute_risk",
        "schema_version": "easyicu.scientific_claim/2",
        "exposure": "primary model complete-case records", "outcome": "status",
        "population": "the primary model complete-case records",
        "direction": "descriptive_only", "analysis_role": "auxiliary",
        "status": "supported", "step_id": "synthetic", "evidence_id": "risk",
        "estimand": "observed outcome frequency was 25% (20 events among 80 records; counts only, no confidence interval)",
    })
    sentence = claim.render_reader_text()
    assert "the primary model's analysis sample" in sentence
    assert "complete-case" not in sentence


@pytest.mark.parametrize("sentence", [
    "The odds ratio for category B was 1.32 {evidence:summary}.",
    "The spline OR was 1.48 {evidence:summary}.",
], ids=["categorical", "spline"])
def test_numeric_effect_needs_claim_authority_outside_results(sentence):
    result = filter_evidence_bound_scaffold(
        "## Discussion\n\n" + sentence,
        resolve_claim=lambda _: None, resolve_evidence=lambda _: True,
    )
    assert sentence in result.unsupported_scientific_claim_sentences
    assert sentence not in result.scaffold
