"""Study statements use the registered source, cohort, and analysis facts."""

import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.agents.roles import CriticAgent
from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementError, EvidenceEnforcementMode, EvidenceStore,
)
from easyicu.research_agent.literature import CitationRecord, LiteratureBundle, LiteratureScreeningDecision
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.manuscript_audit_repair import run_manuscript_audit_repair
from easyicu.research_agent.schema import AnalysisPlan, ResearchContext


@pytest.fixture
def study(tmp_path):
    context = ResearchContext.model_validate({
        "research_question": "How does the signal relate to the recorded event?",
        "cohort": {
            "cohort_name": "Cedar cohort", "database": "synthetic", "n_stays": 120,
            "inclusion_criteria": ["adult admissions"], "exclusion_criteria": ["elective admissions"],
            "provenance": {"source_identity": {
                "database": "synthetic", "registration_id": "synthetic-registration", "version": "3.2",
            }},
        },
        "time_windows": [{"name": "baseline", "anchor": "icu_admission", "end_hours": 12}],
        "user_preferences": {"sensitivity_specs": [
            {"spec_id": "later-entry", "axis": "timing", "strategy": "landmark", "landmark_hours": 12},
        ]},
        "target_outcome": "adverse event",
        "variables": [
            {"name": "adverse event", "dtype": "bool", "description": "unplanned transfer"},
            {"name": "scheduled discharge", "dtype": "bool"},
        ],
    })
    plan = AnalysisPlan.model_validate({
        "research_question": context.research_question,
        "analysis_type": "association_study",
        "steps": [{
            "step_id": "analyse", "intent": "Evaluate the primary association.",
            "planned_analysis_role": "primary",
            "method": "adjusted_association_models", "expected_outputs": ["table:adjusted_association_estimates"],
            "model_requirements": [{
                "requirement_id": "primary_model", "outcome": "adverse event", "outcome_type": "binary",
                "method_family": "statsmodels_logit_mle", "exposure_source": "monitor",
                "analysis_role": "primary", "analysis_set": "complete_case",
                "covariates": ["baseline pulse", "baseline pressure"],
                "covariate_rationales": {
                    "baseline pulse": "Pre-exposure clinical factor.",
                    "baseline pressure": "Pre-exposure clinical factor.",
                },
                "covariate_temporal_roles": {
                    "baseline pulse": "baseline_static", "baseline pressure": "baseline_static",
                },
            }],
        }],
    })
    evidence = EvidenceStore(tmp_path, enforcement_mode="strict")
    for name, value, producer, mode in (
        ("research_context", context, "pipeline", "system"),
        ("analysis_plan", plan, "planner", "llm"),
    ):
        path = tmp_path / f"{name}.json"
        path.write_text(value.model_dump_json(), encoding="utf-8")
        evidence.register_file(kind="log", description="Synthetic study authority", source_path=path,
                               evidence_id=name, producer=producer, generation_mode=mode)
    return context, plan, evidence


BODY = """# Synthetic study

**Keywords:** observation, monitoring

## Abstract

**Background:** The study addressed monitoring.

**Methods:** The protocol was registered.

**Results:** This study describes baseline characteristics.

**Conclusions:** Independent validation is required.

## Introduction

Prior work described monitoring practices [@synthetic_methods].

## Methods

### Study design and cohort

The analysis used the registered cohort following prior work [@synthetic_methods].

### Variables

Recorded source definition for the primary outcome: “unplanned transfer” {evidence:research_context}.

### Statistical analysis

METHOD

### Software and reproducibility

The study used the registered software.

## Results

### Cohort characteristics

The prespecified analysis was performed.

### Primary association

The prespecified analysis was performed.

## Discussion

Prior work described comparable clinical settings [@synthetic_methods].

DISCUSSION

## Limitations

The authority for definitions is the study context {evidence:research_context}.

## Conclusion

CONCLUSION
"""


def _bind(tmp_path, study, *, method="", discussion="", conclusion="Context for the analysis is described here."):
    context, plan, evidence = study
    findings = []
    pipeline = SimpleNamespace(_evidence_enforcement_mode=EvidenceEnforcementMode.STRICT)
    literature = LiteratureBundle(
        research_question=plan.research_question,
        citations=[CitationRecord(
            key="synthetic_methods", title="Synthetic study methods", authors=["Example, A."],
            year="2025", venue="Synthetic Methods", doi="10.1000/synthetic",
        )],
        screening_decisions=[LiteratureScreeningDecision(
            citation_key="synthetic_methods", source="synthetic_search", disposition="include",
            evidence_role="related_context", rationale="Registered context for the synthetic study.",
        )],
    )
    scaffold = BODY.replace("METHOD\n", method + "\n").replace(
        "DISCUSSION\n", discussion + "\n",
    ).replace("CONCLUSION\n", conclusion + "\n")

    def draft(_repair):
        return write_phase._DraftStageResult((), ("analysis_plan", "research_context"), None, None, scaffold)

    def bind(candidate):
        return write_phase._bind_and_review_manuscript(
            pipeline, critic=CriticAgent(), evidence=evidence, findings=findings, literature=literature,
            per_step_records=[], current_evidence_names=candidate.current_evidence_names,
            scaffold=candidate.scaffold, writer_error_message=None, writer_probe_mode=False,
            writer_probe_failed_steps=(), run_dir=tmp_path, reader_display_labels={},
            manuscript_language="en", plan=plan, context=context,
        )

    draft_result, binding = run_manuscript_audit_repair(
        draft=draft, bind=bind, section_errors=lambda *_: (), findings=findings,
        run_dir=tmp_path, evidence=evidence, context=context,
    )
    delivered, _ = write_phase._prepare_manuscript_delivery(
        pipeline, binding=binding, draft=draft_result, context=context, plan=plan, evidence=evidence,
        run_dir=tmp_path, findings=findings, literature=literature, per_step_records=[], language="en",
    )
    return delivered


@pytest.mark.parametrize(("section", "sentence", "code"), [
    ("method", "The adjustment set comprised baseline pulse and baseline temperature.",
     "MANUSCRIPT_METHOD_RECORD_CONTRADICTION"),
    ("method", "The primary model was linear regression. {evidence:analysis_plan}",
     "MANUSCRIPT_METHOD_RECORD_CONTRADICTION"),
    ("method", "Time zero was hospital admission.", "MANUSCRIPT_METHOD_RECORD_CONTRADICTION"),
    ("method", "The baseline window was 0 to 24 hours after ICU admission.",
     "MANUSCRIPT_METHOD_RECORD_CONTRADICTION"),
    ("method", "Missing values were handled using multiple imputation.",
     "MANUSCRIPT_METHOD_RECORD_CONTRADICTION"),
    ("method", "This study was a randomized trial.", "MANUSCRIPT_METHOD_RECORD_CONTRADICTION"),
    ("method", "The sensitivity analyses consisted of multiple imputation.", "MANUSCRIPT_METHOD_RECORD_CONTRADICTION"),
    ("method", "The analysis landmark was 24 hours after ICU admission.", "MANUSCRIPT_METHOD_RECORD_CONTRADICTION"),
    ("method", "Data were obtained from the Birch registry.", "MANUSCRIPT_SOURCE_RECORD_CONTRADICTION"),
    ("method", "Data source: Synthetic version 4.1.", "MANUSCRIPT_SOURCE_RECORD_CONTRADICTION"),
    ("method", "The cohort included only elective admissions.", "MANUSCRIPT_COHORT_RECORD_CONTRADICTION"),
    ("method", "The primary outcome was scheduled discharge.", "MANUSCRIPT_OUTCOME_RECORD_CONTRADICTION"),
    ("conclusion", "Clinicians should administer the intervention routinely.",
     "MANUSCRIPT_CLINICAL_RECOMMENDATION"),
], ids=["covariates", "model", "time-zero", "window", "missing-data", "design", "sensitivity", "landmark", "source-name",
        "source-version", "cohort", "outcome", "clinical-recommendation"])
def test_registered_integrity_stops(tmp_path, study, section, sentence, code):
    with pytest.raises(EvidenceEnforcementError) as stop:
        _bind(tmp_path, study, **{section: sentence})
    assert code in stop.value.detail.get("reason_codes", ())
    assert not (tmp_path / "manuscript_scaffold.pdf").exists()


def test_registered_method_rewrite_is_bound_and_listed(tmp_path, study):
    original = "Missing data were handled according to the registered protocol."
    result = _bind(tmp_path, study, method=original)
    assert original not in result.bound
    assert "The registered plan specified complete-case handling for the primary analysis [analysis_plan]" in result.bound
    assert "`method_sentence_rewritten_from_record` (Methods)" in result.bound
    report = json.loads((tmp_path / "manuscript_audit_repair.json").read_text())
    assert report["status"] == "delivered_with_open_items"


def test_unsupported_method_and_background_list_each_removal(tmp_path, study):
    first = "We assessed measurement availability before selecting the final model."
    second = "We audited measurement patterns before the model fit."
    background = "Monitoring practices vary across clinical settings."
    result = _bind(tmp_path, study, method=f"{first} {second}", discussion=background)
    assert all(sentence not in result.bound for sentence in (first, second, background))
    assert result.bound.count("`method_sentence_removed_unsupported` (Methods)") == 2
    assert "`MANUSCRIPT_UNSUPPORTED_NONNUMERIC_PROSE_REMOVED` (Discussion)" in result.bound


@pytest.mark.parametrize(("original", "template"), [
    ("The baseline window was specified in advance.", "The registered analysis window spanned"),
    ("The analysis landmark was specified in advance.", "The registered sensitivity landmark was"),
], ids=["window", "landmark"])
def test_numeric_timing_template_has_exact_source_binding(tmp_path, study, original, template):
    result = _bind(tmp_path, study, method=original)
    assert original not in result.bound
    assert template in result.bound
    assert result.numeric_binding_map
    assert not result.untraced_numerics
    assert "`method_sentence_rewritten_from_record` (Methods)" in result.bound
