"""Failing-first tests for STROBE autofill accuracy and researcher-to-complete disclosures."""

from __future__ import annotations

from types import SimpleNamespace

from easyicu.research_agent.reporting.reporting_checklist import (
    build_strobe_checklist,
)


def _rec(evidence_id: str, relative_path: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        evidence_id=evidence_id,
        relative_path=relative_path or f"evidence/{evidence_id}.json",
    )


def _realistic_descriptive_cohort_records() -> list[SimpleNamespace]:
    return [
        _rec("research_context", "evidence/research_context.json"),
        _rec("analysis_plan", "evidence/analysis_plan.json"),
        _rec("literature_bundle", "evidence/literature_bundle.json"),
        _rec("manuscript_scaffold_bound", "evidence/manuscript_scaffold_bound.md"),
        _rec(
            "table_cohort_flow_11aa22bb",
            "evidence/table_cohort_flow_11aa22bb__cohort_flow.csv",
        ),
        _rec(
            "table_table_one_22bb33cc",
            "evidence/table_table_one_22bb33cc__table_one.csv",
        ),
        _rec(
            "table_exposure_outcome_distribution_33cc44dd",
            "evidence/table_exposure_outcome_distribution_33cc44dd__exposure_outcome_distribution.csv",
        ),
        _rec(
            "log_data_preparation_provenance_44dd55ee",
            "evidence/log_data_preparation_provenance_44dd55ee__data_preparation_provenance.json",
        ),
        _rec(
            "table_missingness_summary_55ee66ff",
            "evidence/table_missingness_summary_55ee66ff__missingness_summary.csv",
        ),
        _rec(
            "table_adjusted_association_estimates_66ff77aa",
            "evidence/table_adjusted_association_estimates_66ff77aa__adjusted_association_estimates.csv",
        ),
        _rec(
            "table_robustness_summary_77aa88bb",
            "evidence/table_robustness_summary_77aa88bb__robustness_summary.csv",
        ),
    ]


_REALISTIC_BOUND_MANUSCRIPT = """# Retrospective Cohort Study of Synthetic Marker Strata and Hospital Mortality

## Abstract
Background: We conducted a retrospective observational cohort study of adult ICU stays.
Methods: Baseline characteristics, missingness, stratified subgroup checks, and sensitivity analyses were summarized.
Results: Elevated synthetic marker strata showed higher in-hospital mortality across primary and sensitivity analyses.
Conclusions: Findings are observational and require cautious interpretation.

## Introduction
Prior literature describes physiological stress markers in critical illness. Study objectives were prespecified.

## Methods
### Study design and cohort
This retrospective cohort study included adult ICU stays from a synthetic single-center ICU database.
### Variables
The primary exposure, in-hospital mortality outcome, and baseline covariates were extracted from structured records.
### Statistical analysis
Baseline covariates were summarized by exposure stratum. Stratified subgroup analyses examined effect modification by age and sex. Missing data were audited and addressed with complete-case analysis plus multiple-imputation sensitivity checks. Sensitivity analyses repeated the primary model under alternative cohort definitions. Follow-up ended at hospital discharge with no loss to follow-up during the inpatient stay.

## Results
### Cohort characteristics
Participant flow retained 3,500 eligible stays, summarized in Table 1.
### Primary outcome
Outcome event counts and incidence rates were tabulated across synthetic marker strata.
### Primary association
Unadjusted and confounder-adjusted estimates with 95% confidence intervals are presented.
### Sensitivity and subgroup analyses
Sensitivity analyses and stratified estimates remained consistent with the primary model.

## Discussion
Key findings aligned with the prespecified study objectives and prior observational reports. Results should be interpreted cautiously in the context of the observational design and should not be over-interpreted as causal effects. Generalizability to non-academic hospitals is not established without external validation.

## Limitations
A key limitation of this observational study is that residual confounding cannot be ruled out and causal inference is not supported. Rare strata showed statistical imprecision, and external validity from a single-database cohort remains limited.

## Conclusion
In this retrospective ICU cohort, higher synthetic marker values were associated with higher hospital mortality; independent validation is required.

## Data and code availability
Data and code availability require verification against the source-data licence and the final release inventory before submission.

## Funding
Funding information requires author verification before submission.

## Ethics approval
Ethics and data-access statements require author verification before submission.

## Conflicts of interest
Conflict-of-interest information requires author verification before submission.
"""


def test_strobe_descriptive_cohort_run_closes_covered_items_and_flags_human_disclosures():
    recs = _realistic_descriptive_cohort_records()
    report = build_strobe_checklist(
        evidence_records=recs,
        bound_manuscript=_REALISTIC_BOUND_MANUSCRIPT,
        task_kind="descriptive_association",
    )
    by_id = {item.item_id: item for item in report.items}

    expected_addressed = {
        "1a", "1b", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11",
        "12a", "12b", "12c", "12e", "13a", "14a", "15", "16", "17", "18",
        "19", "20", "21",
    }
    for item_id in expected_addressed:
        assert by_id[item_id].status == "addressed", (
            f"item {item_id} should be addressed, got {by_id[item_id].status} "
            f"({by_id[item_id].rationale})"
        )
        assert by_id[item_id].evidence_ids, f"item {item_id} missing evidence reference"

    # Manuscript-covered items record real manuscript section references.
    assert any("Methods" in s for s in by_id["12b"].manuscript_sections)
    assert any("Limitations" in s for s in by_id["19"].manuscript_sections)
    assert any("Discussion" in s for s in by_id["20"].manuscript_sections)
    assert any(
        "Discussion" in s or "Limitations" in s
        for s in by_id["21"].manuscript_sections
    )

    # Design-conditional N/A stays N/A.
    assert by_id["12d"].status == "not_applicable"

    # Human-disclosure item 22 is typed researcher_to_complete, never addressed or open.
    item_22 = by_id["22"]
    assert item_22.status == "researcher_to_complete"
    assert item_22.completion_owner
    assert item_22.action_required
    assert "funding" in item_22.action_required.lower()

    summary = report.summary()
    assert summary["n_addressed"] == len(expected_addressed)
    assert summary["n_researcher_to_complete"] == 1
    assert summary["n_open"] == 0
    assert summary["n_partial"] == 0
    assert summary["n_not_applicable"] == 1
    assert summary["researcher_to_complete_item_ids"] == ["22"]
    assert summary["open_item_ids"] == []
    assert summary["coverage"] < 1.0  # researcher_to_complete is never counted as passed


def test_strobe_pure_descriptive_cohort_run_with_cohort_summary_and_outcome_incidence():
    recs = [
        _rec("research_context"),
        _rec("analysis_plan"),
        _rec("literature_bundle"),
        _rec("manuscript_scaffold_bound", "evidence/manuscript_scaffold_bound.md"),
        _rec(
            "table_cohort_flow_aa11bb22",
            "evidence/table_cohort_flow_aa11bb22__cohort_flow.csv",
        ),
        _rec(
            "table_cohort_summary_bb22cc33",
            "evidence/table_cohort_summary_bb22cc33__cohort_summary.csv",
        ),
        _rec(
            "table_outcome_incidence_cc33dd44",
            "evidence/table_outcome_incidence_cc33dd44__outcome_incidence.csv",
        ),
        _rec(
            "table_measurement_missingness_dd44ee55",
            "evidence/table_measurement_missingness_dd44ee55__measurement_missingness.csv",
        ),
    ]
    manuscript = """# Descriptive Cohort Summary of Synthetic ICU Stays

## Abstract
A retrospective descriptive cohort study summarizing baseline characteristics and mortality incidence.

## Methods
### Study design and cohort
Adult ICU stays were summarized descriptively. Missingness across routine measurements was audited.

## Results
Cohort flow, cohort summary, and outcome incidence rates with 95% confidence intervals are reported.

## Discussion
Key descriptive findings were interpreted cautiously in context of routine-data constraints. External validity to other hospital settings remains limited.

## Limitations
Limitations include potential measurement bias and limited generalizability from a single cohort.

## Funding
Funding information requires author verification before submission.
"""
    report = build_strobe_checklist(
        evidence_records=recs,
        bound_manuscript=manuscript,
        task_kind="descriptive_epidemiology",
    )
    by_id = {item.item_id: item for item in report.items}
    for item_id in ("9", "12c", "13a", "14a", "15", "16", "18", "19", "20", "21"):
        assert by_id[item_id].status == "addressed", (item_id, by_id[item_id].rationale)
    assert by_id["12d"].status == "not_applicable"
    assert by_id["22"].status == "researcher_to_complete"
    # Unperformed subgroup and sensitivity analyses stay honestly open.
    assert by_id["12b"].status == "open"
    assert by_id["12e"].status == "open"
    assert by_id["17"].status == "open"


def test_strobe_human_disclosure_never_marked_addressed_even_with_funding_prose():
    recs = [_rec("manuscript_scaffold_bound", "evidence/manuscript_scaffold_bound.md")]
    manuscript = (
        "## Abstract\nA retrospective cohort study.\n\n"
        "## Funding\nThis study was supported by institutional grant SYN-001.\n"
    )
    report = build_strobe_checklist(evidence_records=recs, bound_manuscript=manuscript)
    item_22 = {item.item_id: item for item in report.items}["22"]
    assert item_22.status == "researcher_to_complete"
    assert item_22.evidence_ids == []


def test_strobe_negative_missing_required_passages_leave_items_open():
    recs = [
        _rec("research_context"),
        _rec("analysis_plan"),
        _rec("manuscript_scaffold_bound", "evidence/manuscript_scaffold_bound.md"),
        _rec("table_table_one_11223344", "evidence/table_table_one_11223344__table_one.csv"),
    ]
    manuscript_lacking_passages = """# Retrospective Cohort Study

## Abstract
A retrospective cohort study of adult ICU stays.

## Methods
This single-center retrospective cohort used routine records. Residual confounding is a known concern in ICU data. No subgroup or interaction analyses were performed. Sensitivity analyses were not conducted. Loss to follow-up was not evaluated.

## Results
Mortality was 14.2% overall across 2,000 stays.

## Discussion
Mortality was 14.2% overall in this single-center cohort.

## Limitations

## Funding
Funding information requires author verification before submission.
"""
    report = build_strobe_checklist(
        evidence_records=recs,
        bound_manuscript=manuscript_lacking_passages,
        task_kind="survival_analysis",
    )
    by_id = {item.item_id: item for item in report.items}

    # Missing or negated passages must leave their items strictly OPEN (never addressed/partial).
    assert by_id["12b"].status == "open"
    assert by_id["12d"].status == "open"
    assert by_id["12e"].status == "open"
    assert by_id["13a"].status == "open"
    assert by_id["15"].status == "open"
    assert by_id["19"].status == "open"
    assert by_id["20"].status == "open"
    assert by_id["21"].status == "open"
    assert by_id["22"].status == "researcher_to_complete"


def test_strobe_scientific_caveats_with_negation_words_are_credited():
    recs = [_rec("manuscript_scaffold_bound", "evidence/manuscript_scaffold_bound.md")]
    manuscript = """## Methods
All stays were followed through hospital discharge with no loss to follow-up.

## Discussion
Results should be interpreted cautiously and should not be over-interpreted as causal.
Generalizability to community ICUs is not established without external validation.

## Limitations
A key limitation is that residual confounding cannot be ruled out and causality is not supported.
"""
    report = build_strobe_checklist(
        evidence_records=recs,
        bound_manuscript=manuscript,
        task_kind=None,
    )
    by_id = {item.item_id: item for item in report.items}
    assert by_id["12d"].status == "addressed"
    assert by_id["19"].status == "addressed"
    assert by_id["20"].status == "addressed"
    assert by_id["21"].status == "addressed"
