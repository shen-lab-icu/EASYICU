"""Required Results subsections keep their own host-computed facts without duplication.

In descriptive studies, ``Cohort characteristics`` and ``Descriptive results``
are separate required subsections. Host-computed cohort facts (grouped Table 1,
study-population occurrence, or a fallback analysis-cohort count when no Table 1
fact ran) belong in ``Cohort characteristics`` so it never remains callout-only;
exposure-distribution shares, outcome absolute risks, and risk differences belong
in ``Descriptive results`` without repeating cohort prose across subsections.

Synthetic variables and counts only (``biomarker_high`` and ``ward_transfer``).
"""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import Any

from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementMode,
    EvidenceStore,
)
from easyicu.research_agent.authority.manuscript_claim_policy import (
    place_scientific_claim_tokens_in_results,
)
from easyicu.research_agent.reporting.descriptive_report_facts import (
    _compile_grouped_table_one_cohort_report_facts,
    _compile_study_population_occurrence_report_facts,
    compile_counts_only_report_facts,
    compile_primary_counts_only_report_facts,
    insert_question_fact_tokens,
    place_descriptive_report_facts,
    render_descriptive_report_claims,
    take_question_fact_tokens,
    writer_question_coverage,
)
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.manuscript_quality import audit_manuscript_quality
from easyicu.research_agent.reporting.manuscript_result_structure import planned_result_roles
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, ResearchContext


LABELS = {
    "biomarker_high=0": "Low biomarker",
    "biomarker_high=1": "High biomarker",
    "ward_transfer": "Ward transfer",
}


def _context(n_stays: int = 320) -> ResearchContext:
    return ResearchContext.model_validate(
        {
            "research_question": "Describe biomarker status and ward transfer in a synthetic cohort.",
            "cohort": {
                "cohort_name": "synthetic_descriptive",
                "database": "synthetic",
                "n_stays": n_stays,
                "provenance": {"analysis_unit": "icu_stay"},
            },
            "primary_exposure": "biomarker_high",
            "target_outcome": "ward_transfer",
            "variables": [
                {"name": "biomarker_high", "dtype": "int64", "description": "Biomarker group"},
                {"name": "ward_transfer", "dtype": "int64", "description": "Ward transfer"},
            ],
        }
    )


def _descriptive_plan(*, include_baseline: bool = True) -> AnalysisPlan:
    steps = []
    if include_baseline:
        steps.append(
            AnalysisStep(
                step_id="baseline_table",
                intent="Summarize baseline cohort characteristics.",
                planned_analysis_role="auxiliary",
                method="grouped_table_one",
                inputs=["artifact:analysis_cohort", "biomarker_high"],
                expected_outputs=["table:table_one"],
            )
        )
    steps.append(
        AnalysisStep(
            step_id="distribution",
            intent="Describe biomarker shares and ward transfer risk.",
            planned_analysis_role="primary",
            method="descriptive",
            inputs=["artifact:analysis_cohort", "biomarker_high", "ward_transfer"],
            expected_outputs=["table:exposure_outcome_distribution"],
            exposure_outcome_distribution_spec={
                "exposure": "biomarker_high",
                "exposure_levels": [0, 1],
                "outcome": "ward_transfer",
                "outcome_levels": [0, 1],
                "outcome_positive_value": 1,
                "level_match_policy": "exact_typed",
                "denominator_policy": "all_declared_rows",
                "missing_outcome_policy": "fail_closed",
                "confidence_level": 0.95,
            },
        )
    )
    return AnalysisPlan(
        research_question="Describe biomarker status and ward transfer in a synthetic cohort.",
        analysis_type="descriptive_epidemiology",
        display_labels=LABELS,
        steps=steps,
    )


def _clustered_distribution_summary() -> dict[str, Any]:
    ceiling = "descriptive_unadjusted_not_causal"

    def prevalence_row(index: int, count: int) -> dict[str, Any]:
        return {
            "level_index": index,
            "level": index,
            "n": count,
            "denominator": 320,
            "estimate_pct": 100.0 * count / 320,
            "standard_error_pct": 2.0,
            "ci_low_pct": 100.0 * count / 320 - 3.919928,
            "ci_high_pct": 100.0 * count / 320 + 3.919928,
            "confidence_level": 0.95,
            "interval_method": "patient_cluster_robust_wald",
            "covariance": "cluster_robust",
            "cluster_count": 280,
        }

    def risk_row(index: int, events: int, denom: int, low: float, high: float) -> dict[str, Any]:
        return {
            "level_index": index,
            "level": index,
            "events": events,
            "denominator": denom,
            "estimate_pct": 100.0 * events / denom,
            "standard_error_pct": 2.0,
            "ci_low_pct": low,
            "ci_high_pct": high,
            "confidence_level": 0.95,
            "interval_method": "patient_cluster_robust_wald",
            "covariance": "cluster_robust",
            "cluster_count": 140,
        }

    return {
        "status": "ok",
        "interpretation_class": "exposure_outcome_distribution",
        "interpretation_ceiling": ceiling,
        "analysis_role": "primary",
        "analysis_set": "bound_typed_cohort",
        "cohort_n": 320,
        "exposure": "biomarker_high",
        "outcome": "ward_transfer",
        "interval_method": "patient_cluster_robust_wald",
        "effective_interval_method": "patient_cluster_robust_wald",
        "adjusted_effect": None,
        "descriptive_estimates": {
            "schema_version": "easyicu.exposure_outcome_descriptive_estimates/1",
            "analysis_role": "primary",
            "analysis_set": "bound_typed_cohort",
            "interpretation_ceiling": ceiling,
            "dependence": {
                "schema_version": "easyicu.planned_dependence/1",
                "variance_estimator": "cluster_robust",
                "cluster_unit": "patient",
                "group_source": "synthetic_stay_id",
                "group_derivation": "prefix_before_delimiter",
                "delimiter": ":s",
            },
            "exposure_prevalence": [
                prevalence_row(0, 160),
                prevalence_row(1, 160),
            ],
            "outcome_absolute_risks": [
                risk_row(0, 16, 160, 6.080072, 13.919928),
                risk_row(1, 48, 160, 26.080072, 33.919928),
            ],
            "risk_difference": {
                "reference_level_index": 0,
                "reference_level": 0,
                "comparison_level_index": 1,
                "comparison_level": 1,
                "direction": "comparison_minus_reference",
                "n": 320,
                "estimate_pct": 20.0,
                "standard_error_pct": 5.0,
                "ci_low_pct": 10.20018,
                "ci_high_pct": 29.79982,
                "confidence_level": 0.95,
                "interval_method": "linear_probability_wald",
                "covariance": "cluster_robust",
                "cluster_count": 280,
                "interpretation_ceiling": ceiling,
            },
        },
    }


def _counts_only_distribution_summary() -> dict[str, Any]:
    ceiling = "descriptive_unadjusted_not_causal"

    def counts_row(index: int, field: str, count: int, denom: int) -> dict[str, Any]:
        return {
            "level_index": index,
            "level": index,
            field: count,
            "denominator": denom,
            "estimate_pct": 100.0 * count / denom,
            "interval_method": "none_counts_only",
            "covariance": "none_counts_only",
            "ci_low_pct": None,
            "ci_high_pct": None,
            "confidence_level": None,
            "standard_error_pct": None,
            "cluster_count": None,
        }

    return {
        "status": "ok",
        "interpretation_class": "exposure_outcome_distribution",
        "interpretation_ceiling": ceiling,
        "analysis_role": "primary",
        "analysis_set": "bound_typed_cohort",
        "cohort_n": 320,
        "exposure": "biomarker_high",
        "outcome": "ward_transfer",
        "interval_method": "none_counts_only",
        "adjusted_effect": None,
        "descriptive_estimates": {
            "schema_version": "easyicu.exposure_outcome_descriptive_estimates/1",
            "analysis_role": "primary",
            "analysis_set": "bound_typed_cohort",
            "interpretation_ceiling": ceiling,
            "dependence": None,
            "exposure_prevalence": [
                counts_row(0, "n", 160, 320),
                counts_row(1, "n", 160, 320),
            ],
            "outcome_absolute_risks": [
                counts_row(0, "events", 16, 160),
                counts_row(1, "events", 48, 160),
            ],
            "risk_difference": None,
        },
    }


def _table_one_summary() -> dict[str, Any]:
    return {
        "status": "ok",
        "analysis_family": "grouped_table_one",
        "cohort_n": 320,
        "cohort_input_key": "artifact:analysis_cohort",
        "variables": ["age", "biomarker_high"],
        "output_files": {"table:table_one": "table_one.csv"},
    }


def _manuscript(*, cohort_body: str, descriptive_body: str, conclusion_body: str) -> str:
    return (
        "# Synthetic descriptive biomarker study\n\n"
        "**Keywords:** biomarker; descriptive cohort\n\n"
        "## Abstract\n\n"
        "**Background:** Synthetic biomarker distributions are summarized for reporting checks.\n\n"
        "**Methods:** Prespecified descriptive proportions were tabulated without inferential modeling.\n\n"
        "**Results:** Observed descriptive counts are reported in the main text.\n\n"
        f"**Conclusions:** {conclusion_body}\n\n"
        "## Introduction\n\n"
        "Synthetic descriptive studies require every Results subsection to state verified findings.\n\n"
        "## Methods\n\n"
        "### Study design and cohort\n\n"
        "This synthetic cohort included eligible ICU stays.\n\n"
        "### Variables\n\n"
        "Biomarker status and ward transfer were recorded from structured tables.\n\n"
        "### Statistical analysis\n\n"
        "Unadjusted proportions were summarized across biomarker groups.\n\n"
        "### Software and reproducibility\n\n"
        "Deterministic summary artifacts were registered.\n\n"
        "## Results\n\n"
        f"### Cohort characteristics\n\n{cohort_body}\n\n"
        f"### Descriptive results\n\n{descriptive_body}\n\n"
        "## Discussion\n\n"
        "Findings are descriptive and do not establish causal effects.\n\n"
        "## Limitations\n\n"
        "Single-center synthetic summaries cannot generalize externally.\n\n"
        "## Conclusion\n\n"
        f"{conclusion_body}\n"
    )


def _subsection(manuscript: str, heading: str) -> str:
    after = manuscript.split(f"### {heading}", 1)[1]
    for marker in ("\n### ", "\n## "):
        if marker in after:
            after = after.split(marker, 1)[0]
    return after


def _register_store(tmp_path, *, dist_summary: dict[str, Any], include_table_one: bool = True):
    store = EvidenceStore(tmp_path / "run", enforcement_mode=EvidenceEnforcementMode.STRICT)
    records = []
    if include_table_one:
        t1 = _table_one_summary()
        store.register_json(
            kind="statistic",
            description="Synthetic Table 1 summary",
            payload=t1,
            filename="baseline_summary.json",
            evidence_id="baseline_summary",
            produced_by_step="baseline_table",
            generation_mode="deterministic_standard",
        )
        store.register_step_summary_numerics(
            step_id="baseline_table",
            evidence_id="baseline_summary",
            summary=t1,
        )
        store.register_text(
            kind="table",
            text="group,n\n0,160\n1,160\n",
            filename="table_one.csv",
            evidence_id="table_one",
            description="Synthetic Table 1",
            produced_by_step="baseline_table",
        )
        records.append(
            {
                "step_id": "baseline_table",
                "status": "ok",
                "step_summary": t1,
                "step_summary_evidence_id": "baseline_summary",
                "evidence_ids": ["baseline_summary", "table_one"],
            }
        )
    else:
        store.register_text(
            kind="table",
            text="group,n\n0,160\n1,160\n",
            filename="table_one.csv",
            evidence_id="table_one",
            description="Synthetic Table 1",
        )
    store.register_json(
        kind="statistic",
        description="Synthetic descriptive distribution",
        payload=dist_summary,
        filename="dist_summary.json",
        evidence_id="dist_summary",
        produced_by_step="distribution",
        generation_mode="deterministic_standard",
    )
    store.register_step_summary_numerics(
        step_id="distribution",
        evidence_id="dist_summary",
        summary=dist_summary,
    )
    store.register_step_summary_scientific_claims(
        step_id="distribution",
        evidence_id="dist_summary",
        summary=dist_summary,
    )
    records.append(
        {
            "step_id": "distribution",
            "status": "ok",
            "step_summary": dist_summary,
            "step_summary_evidence_id": "dist_summary",
            "evidence_ids": ["dist_summary"],
        }
    )
    return store, records


def test_grouped_table_one_cohort_fact_stays_in_cohort_characteristics_and_clears_callout_only(
    tmp_path, monkeypatch
) -> None:
    store, records = _register_store(
        tmp_path, dist_summary=_clustered_distribution_summary(), include_table_one=True
    )
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer,
        "authoritative_writer_records",
        lambda self, completed, **kwargs: completed,
    )
    plan = _descriptive_plan(include_baseline=True)
    context = _context()
    claims = store.scientific_claims()
    claim_tokens = "\n\n".join(claim.placeholder for claim in claims)
    draft = _manuscript(
        cohort_body="See Table 1 {evidence:table_one}.",
        descriptive_body=claim_tokens,
        conclusion_body=claims[-1].placeholder,
    )

    pre_audit = audit_manuscript_quality(
        draft, analysis_plan=plan, require_administrative_sections=False
    )
    assert any(
        f.code == "MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY"
        and "Cohort characteristics" in f.excerpts
        for f in pre_audit.findings
    )

    facts = compile_primary_counts_only_report_facts(
        records,
        evidence=store,
        reader_display_labels=LABELS,
        context=context,
        plan=plan,
        include_repair_facts=True,
    )
    coverage = writer_question_coverage(
        draft, plan=plan, facts=facts, evidence=store, claims=claims, claim_labels=LABELS
    )
    repairs = [item for finding in coverage for item in finding.detail["repair_facts"]]
    assert repairs
    repaired_scaffold, inserted = insert_question_fact_tokens(draft, repairs)
    assert inserted

    taken, selected = take_question_fact_tokens(repaired_scaffold, facts)
    placed = render_descriptive_report_claims(
        place_descriptive_report_facts(taken, selected), facts
    )
    assert render_descriptive_report_claims(placed, facts) == placed

    bound = store.bind_manuscript(placed, per_step_records=records, reader_labels=LABELS)
    bound, bindings, untraced = bind_numeric_values(
        bound,
        evidence=store,
        enforcement_mode=EvidenceEnforcementMode.STRICT,
        per_step_records=records,
    )
    assert bindings and untraced == []

    cohort_section = _subsection(bound, "Cohort characteristics")
    descriptive_section = _subsection(bound, "Descriptive results")
    assert "The analysis cohort included 320" in cohort_section
    assert "See Table 1" in cohort_section
    assert "The analysis cohort included 320" not in descriptive_section
    assert "Of the 320" in descriptive_section
    assert "Low biomarker" in descriptive_section and "High biomarker" in descriptive_section
    assert "10.00" in descriptive_section or "10.0" in descriptive_section

    audit = audit_manuscript_quality(
        bound, analysis_plan=plan, require_administrative_sections=False
    )
    codes = {f.code for f in audit.findings}
    assert "MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY" not in codes
    assert "MANUSCRIPT_REPEATED_SENTENCE" not in codes
    assert writer_question_coverage(
        bound, plan=plan, facts=facts, evidence=store, claims=claims, claim_labels=LABELS
    ) == []


def test_misplaced_cohort_fact_in_descriptive_results_moves_without_duplication(tmp_path) -> None:
    store, records = _register_store(
        tmp_path, dist_summary=_clustered_distribution_summary(), include_table_one=True
    )
    plan = _descriptive_plan(include_baseline=True)
    table_one_facts = _compile_grouped_table_one_cohort_report_facts(
        records, store, context=_context()
    )
    [cohort_fact] = table_one_facts
    draft = _manuscript(
        cohort_body="See Table 1 {evidence:table_one}.",
        descriptive_body=(
            f"{cohort_fact.scaffold}\n\n"
            "Observed ward transfer was 16 of 160 ICU stays (10.00%) {evidence:dist_summary}."
        ),
        conclusion_body="Observed descriptive risk differed between groups.",
    )

    placed = place_descriptive_report_facts(draft, table_one_facts)

    cohort_section = _subsection(placed, "Cohort characteristics")
    descriptive_section = _subsection(placed, "Descriptive results")
    assert cohort_fact.scaffold in cohort_section
    assert cohort_fact.scaffold not in descriptive_section
    assert placed.count(cohort_fact.scaffold) == 1
    assert place_descriptive_report_facts(placed, table_one_facts) == placed

    audit = audit_manuscript_quality(
        placed, analysis_plan=plan, require_administrative_sections=False
    )
    codes = {f.code for f in audit.findings}
    assert "MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY" not in codes
    assert "MANUSCRIPT_REPEATED_SENTENCE" not in codes


def test_study_population_occurrence_stays_in_cohort_characteristics_on_descriptive_layout(
    tmp_path,
) -> None:
    summary = deepcopy(_counts_only_distribution_summary())
    summary.update(analysis_role="secondary", typed_cohort_input="cohort:study_population")
    summary["descriptive_estimates"]["analysis_role"] = "secondary"
    store = EvidenceStore(tmp_path / "run", enforcement_mode=EvidenceEnforcementMode.STRICT)
    store.register_json(
        kind="statistic",
        description="Synthetic study-cohort occurrence",
        payload=summary,
        filename="occurrence.json",
        evidence_id="occurrence_summary",
        produced_by_step="occurrence",
        generation_mode="deterministic_standard",
    )
    records = [
        {
            "step_id": "occurrence",
            "status": "ok",
            "step_summary": summary,
            "step_summary_evidence_id": "occurrence_summary",
            "evidence_ids": ["occurrence_summary"],
        }
    ]
    facts = _compile_study_population_occurrence_report_facts(
        records, store, LABELS, context=_context()
    )
    assert len(facts) == 2

    plan = _descriptive_plan(include_baseline=False)
    draft = _manuscript(
        cohort_body="See Table 1 {evidence:table_one}.",
        descriptive_body="Observed ward transfer was 16 of 160 ICU stays (10.00%) {evidence:occurrence_summary}.",
        conclusion_body="Observed descriptive risk differed between groups.",
    )

    placed = place_descriptive_report_facts(draft, facts)
    cohort_section = _subsection(placed, "Cohort characteristics")
    descriptive_section = _subsection(placed, "Descriptive results")
    assert all(fact.scaffold in cohort_section for fact in facts)
    assert all(fact.scaffold not in descriptive_section for fact in facts)
    assert all(placed.count(fact.scaffold) == 1 for fact in facts)

    audit = audit_manuscript_quality(
        placed, analysis_plan=plan, require_administrative_sections=False
    )
    codes = {f.code for f in audit.findings}
    assert "MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY" not in codes
    assert "MANUSCRIPT_REPEATED_SENTENCE" not in codes


def test_clustered_distribution_without_table_one_fills_callout_only_cohort_characteristics(
    tmp_path,
) -> None:
    store, records = _register_store(
        tmp_path, dist_summary=_clustered_distribution_summary(), include_table_one=False
    )
    plan = _descriptive_plan(include_baseline=False)
    context = _context()
    claims = store.scientific_claims()
    facts = compile_counts_only_report_facts(
        records,
        evidence=store,
        reader_display_labels=LABELS,
        context=context,
        plan=plan,
        include_repair_facts=True,
    )
    assert len(facts) == 1

    draft = _manuscript(
        cohort_body="See Table 1 {evidence:table_one}.",
        descriptive_body="\n\n".join(claim.placeholder for claim in claims),
        conclusion_body=claims[-1].placeholder,
    )
    coverage = writer_question_coverage(
        draft, plan=plan, facts=facts, evidence=store, claims=claims, claim_labels=LABELS
    )
    repairs = [item for finding in coverage for item in finding.detail["repair_facts"]]
    repaired_scaffold, _ = insert_question_fact_tokens(draft, repairs)
    taken, selected = take_question_fact_tokens(repaired_scaffold, facts)
    placed = render_descriptive_report_claims(
        place_descriptive_report_facts(taken, selected), facts
    )
    assert render_descriptive_report_claims(placed, facts) == placed

    bound = store.bind_manuscript(placed, per_step_records=records, reader_labels=LABELS)
    bound, bindings, untraced = bind_numeric_values(
        bound,
        evidence=store,
        enforcement_mode=EvidenceEnforcementMode.STRICT,
        per_step_records=records,
    )
    assert bindings and untraced == []

    cohort_section = _subsection(bound, "Cohort characteristics")
    descriptive_section = _subsection(bound, "Descriptive results")
    assert "The analysis cohort comprised 320" in cohort_section
    assert "The analysis cohort comprised 320" not in descriptive_section
    assert "Of the 320" in descriptive_section

    audit = audit_manuscript_quality(
        bound, analysis_plan=plan, require_administrative_sections=False
    )
    codes = {f.code for f in audit.findings}
    assert "MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY" not in codes
    assert "MANUSCRIPT_REPEATED_SENTENCE" not in codes


def test_descriptive_absolute_risk_and_risk_difference_claims_route_to_descriptive_results(
    tmp_path,
) -> None:
    store, _records = _register_store(
        tmp_path, dist_summary=_clustered_distribution_summary(), include_table_one=False
    )
    plan = _descriptive_plan(include_baseline=False)
    claims = store.scientific_claims()
    assert {claim.claim_type for claim in claims} == {
        "descriptive_absolute_risk",
        "descriptive_risk_difference",
    }

    draft = _manuscript(
        cohort_body="The analysis cohort included 320 ICU stays {evidence:dist_summary}.\n\nSee Table 1 {evidence:table_one}.",
        descriptive_body="See Figure 1 {evidence:dist_summary}.",
        conclusion_body=claims[-1].placeholder,
    )
    placement = place_scientific_claim_tokens_in_results(
        draft, claims=claims, planned_step_roles=planned_result_roles(plan)
    )

    cohort_section = _subsection(placement.scaffold, "Cohort characteristics")
    descriptive_section = _subsection(placement.scaffold, "Descriptive results")
    assert all(claim.placeholder in descriptive_section for claim in claims)
    assert all(claim.placeholder not in cohort_section for claim in claims)

    audit = audit_manuscript_quality(
        placement.scaffold, analysis_plan=plan, require_administrative_sections=False
    )
    assert "MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY" not in {f.code for f in audit.findings}


def test_counts_only_descriptive_keeps_table_one_in_cohort_and_shares_outcomes_in_descriptive_results(
    tmp_path, monkeypatch
) -> None:
    store, records = _register_store(
        tmp_path, dist_summary=_counts_only_distribution_summary(), include_table_one=True
    )
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer,
        "authoritative_writer_records",
        lambda self, completed, **kwargs: completed,
    )
    plan = _descriptive_plan(include_baseline=True)
    facts = compile_primary_counts_only_report_facts(
        records,
        evidence=store,
        reader_display_labels=LABELS,
        context=_context(),
        plan=plan,
    )
    draft = _manuscript(
        cohort_body="See Table 1 {evidence:table_one}.",
        descriptive_body="See Figure 1 {evidence:dist_summary}.",
        conclusion_body="Observed descriptive risk differed between groups.",
    )

    placed = place_descriptive_report_facts(draft, facts)
    cohort_section = _subsection(placed, "Cohort characteristics")
    descriptive_section = _subsection(placed, "Descriptive results")

    assert "The analysis cohort included 320 ICU stays {evidence:baseline_summary}." in cohort_section
    assert "The analysis cohort included 320 ICU stays {evidence:baseline_summary}." not in descriptive_section
    assert "Of the 320 ICU stays in the analysis cohort" in descriptive_section
    assert "Ward transfer was 10.00% (16 of 160 ICU stays)" in descriptive_section
    assert place_descriptive_report_facts(placed, facts) == placed

    audit = audit_manuscript_quality(
        placed, analysis_plan=plan, require_administrative_sections=False
    )
    codes = {f.code for f in audit.findings}
    assert "MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY" not in codes
    assert "MANUSCRIPT_REPEATED_SENTENCE" not in codes
