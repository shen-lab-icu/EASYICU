"""Synthetic descriptive report-fact tests for clinical reader coordinates and typed failures.

All variables, labels, and counts are synthetic. Exercises the post-scaffold
descriptive writer binding path with clinical comparison operators, balanced
bracket ranges, string closed grouping levels, grouping records, and genuinely
inconsistent inputs.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementMode,
    EvidenceStore,
)
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.descriptive_report_facts import (
    compile_continuous_outcome_report_facts,
    compile_counts_only_report_facts,
    manuscript_group_labels,
    missing_primary_result_facts,
    place_descriptive_report_facts,
    render_descriptive_report_claims,
    writer_question_coverage,
)
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.manuscript_quality import render_reader_manuscript
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CritiqueReport,
    ResearchContext,
)


def _counts_only_summary(
    *,
    exposure: str = "age_band",
    levels: tuple[Any, Any] = (0, 1),
    outcome: str = "readmission_28d",
    cohort_n: int = 100,
    n0: int = 60,
    e0: int = 6,
    e1: int = 12,
) -> dict[str, Any]:
    n1 = cohort_n - n0
    ceiling = "descriptive_unadjusted_not_causal"

    def counts_row(idx: int, lvl: Any, field: str, count: int, denom: int) -> dict[str, Any]:
        return {
            "level_index": idx,
            "level": lvl,
            field: count,
            "denominator": denom,
            "estimate_pct": round(100.0 * count / denom, 6),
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
        "analysis_family": "descriptive",
        "interpretation_class": "exposure_outcome_distribution",
        "interpretation_ceiling": ceiling,
        "analysis_role": "primary",
        "analysis_set": "bound_typed_cohort",
        "cohort_n": cohort_n,
        "exposure": exposure,
        "outcome": outcome,
        "interval_method": "none_counts_only",
        "adjusted_effect": None,
        "descriptive_estimates": {
            "schema_version": "easyicu.exposure_outcome_descriptive_estimates/1",
            "analysis_role": "primary",
            "analysis_set": "bound_typed_cohort",
            "interpretation_ceiling": ceiling,
            "dependence": None,
            "exposure_prevalence": [
                counts_row(0, levels[0], "n", n0, cohort_n),
                counts_row(1, levels[1], "n", n1, cohort_n),
            ],
            "outcome_absolute_risks": [
                counts_row(0, levels[0], "events", e0, n0),
                counts_row(1, levels[1], "events", e1, n1),
            ],
            "risk_difference": None,
        },
    }


def _clustered_summary(
    *,
    exposure: str = "age_band",
    levels: tuple[Any, Any] = (0, 1),
    outcome: str = "readmission_28d",
) -> dict[str, Any]:
    ceiling = "descriptive_unadjusted_not_causal"

    def prev_row(idx: int, lvl: Any, count: int) -> dict[str, Any]:
        return {
            "level_index": idx,
            "level": lvl,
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

    def risk_row(idx: int, lvl: Any, events: int, denom: int, low: float, high: float) -> dict[str, Any]:
        return {
            "level_index": idx,
            "level": lvl,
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
        "analysis_family": "descriptive",
        "interpretation_class": "exposure_outcome_distribution",
        "interpretation_ceiling": ceiling,
        "analysis_role": "primary",
        "analysis_set": "bound_typed_cohort",
        "cohort_n": 320,
        "exposure": exposure,
        "outcome": outcome,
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
                prev_row(0, levels[0], 160),
                prev_row(1, levels[1], 160),
            ],
            "outcome_absolute_risks": [
                risk_row(0, levels[0], 16, 160, 6.080072, 13.919928),
                risk_row(1, levels[1], 48, 160, 26.080072, 33.919928),
            ],
            "risk_difference": None,
        },
    }


def _descriptive_plan(
    *,
    exposure: str,
    levels: list[Any],
    outcome: str,
    display_labels: dict[str, str],
    counts_only: bool = True,
    include_baseline: bool = True,
) -> AnalysisPlan:
    dist_spec: dict[str, Any] = {
        "exposure": exposure,
        "exposure_levels": levels,
        "outcome": outcome,
        "outcome_levels": [0, 1],
        "outcome_positive_value": 1,
        "level_match_policy": "exact_typed",
        "denominator_policy": "all_declared_rows",
        "missing_outcome_policy": "fail_closed",
    }
    if counts_only:
        dist_spec.update(
            schema_version="easyicu.exposure_outcome_distribution/3",
            interval_method="none_counts_only",
            repeated_unit_interval_method=None,
            confidence_level=None,
        )
    else:
        dist_spec.update(
            schema_version="easyicu.exposure_outcome_distribution/2",
            interval_method="wilson",
            confidence_level=0.95,
        )
    steps = [
        AnalysisStep(
            step_id="cohort_accounting",
            intent="Account for eligible stays.",
            planned_analysis_role="auxiliary",
            method="cohort_definition_and_attrition",
            inputs=["stay_id", exposure, outcome],
            expected_outputs=["artifact:analysis_cohort", "table:cohort_flow"],
        ),
        AnalysisStep(
            step_id="measurement_quality",
            intent="Audit missingness.",
            planned_analysis_role="auxiliary",
            method="measurement_audit",
            inputs=["artifact:analysis_cohort", exposure, outcome],
            expected_outputs=["table:measurement_missingness"],
        ),
        AnalysisStep(
            step_id="distribution",
            intent="Describe group shares and outcome proportions.",
            planned_analysis_role="primary",
            method="descriptive",
            inputs=["artifact:analysis_cohort", exposure, outcome],
            expected_outputs=["table:exposure_outcome_distribution"],
            exposure_outcome_distribution_spec=dist_spec,
        ),
    ]
    if include_baseline:
        steps.append(
            AnalysisStep(
                step_id="baseline_table",
                intent="Summarize baseline characteristics.",
                planned_analysis_role="auxiliary",
                method="grouped_table_one",
                inputs=["artifact:analysis_cohort", exposure],
                expected_outputs=["table:table_one"],
            )
        )
    return AnalysisPlan(
        research_question="Describe synthetic outcome proportions across closed grouping levels.",
        analysis_type="descriptive_epidemiology",
        display_labels=display_labels,
        steps=steps,
    )


def _context(
    *,
    exposure: str = "age_band",
    outcome: str = "readmission_28d",
    outcome_description: str = "Readmission within 28 days",
    n_stays: int = 100,
) -> ResearchContext:
    return ResearchContext.model_validate(
        {
            "research_question": "Describe synthetic outcome proportions across closed grouping levels.",
            "cohort": {
                "cohort_name": "synthetic_descriptive",
                "database": "synthetic",
                "n_stays": n_stays,
                "provenance": {"analysis_unit": "icu_stay"},
            },
            "primary_exposure": None,
            "target_outcome": outcome,
            "variables": [
                {"name": exposure, "dtype": "object", "description": "Synthetic closed grouping"},
                {"name": outcome, "dtype": "int64", "description": outcome_description},
            ],
        }
    )


def _scaffold(claim_tokens: str = "", cohort_body: str = "See Table 1 {evidence:table_one}.") -> str:
    return (
        "# Synthetic descriptive study\n\n"
        "**Keywords:** cohort; descriptive\n\n"
        "## Abstract\n\n"
        "**Background:** Context for the analysis is described here.\n\n"
        "**Methods:** The prespecified descriptive analysis was performed.\n\n"
        "**Results:**\n\n"
        "**Conclusions:** Independent validation is required.\n\n"
        "## Introduction\n\n"
        "Context for the analysis is described here.\n\n"
        "## Methods\n\n"
        "### Study design and cohort\n\n"
        "Eligible stays were included in the synthetic cohort.\n\n"
        "### Variables\n\n"
        "Grouping levels and binary outcomes were tabulated.\n\n"
        "### Statistical analysis\n\n"
        "Unadjusted proportions were summarized across levels.\n\n"
        "### Software and reproducibility\n\n"
        "Deterministic artifacts were registered.\n\n"
        "## Results\n\n"
        f"### Cohort characteristics\n\n{cohort_body}\n\n"
        f"### Descriptive results\n\n{claim_tokens}\n\n"
        "## Discussion\n\n"
        "Independent validation is required.\n\n"
        "## Limitations\n\n"
        "Single-center context applies.\n\n"
        "## Conclusion\n\n"
        "Independent validation is required.\n"
    )


def _register_descriptive_run(
    tmp_path: Path,
    *,
    summary: dict[str, Any],
    plan: AnalysisPlan,
    include_baseline: bool = True,
):
    root = tmp_path / "run"
    store = EvidenceStore(root, enforcement_mode=EvidenceEnforcementMode.STRICT)
    records: list[dict[str, Any]] = []
    store.register_json(
        kind="log",
        description="Approved synthetic descriptive plan",
        payload=plan.model_dump(mode="json"),
        filename="analysis_plan.json",
        evidence_id="analysis_plan",
        producer="planner",
    )
    if include_baseline:
        t1 = {
            "status": "ok",
            "analysis_family": "grouped_table_one",
            "cohort_n": summary["cohort_n"],
            "cohort_input_key": "artifact:analysis_cohort",
            "variables": [summary["exposure"]],
            "output_files": {"table:table_one": "table_one.csv"},
        }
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
            step_id="baseline_table", evidence_id="baseline_summary", summary=t1
        )
        store.register_text(
            kind="table",
            text="group,n\n0,60\n1,40\n",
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
            text="group,n\n0,60\n1,40\n",
            filename="table_one.csv",
            evidence_id="table_one",
            description="Synthetic Table 1",
        )
    store.register_json(
        kind="statistic",
        description="Synthetic distribution summary",
        payload=summary,
        filename="dist_summary.json",
        evidence_id="dist_summary",
        produced_by_step="distribution",
        generation_mode="deterministic_standard",
    )
    store.register_step_summary_numerics(
        step_id="distribution", evidence_id="dist_summary", summary=summary
    )
    claims = store.register_step_summary_scientific_claims(
        step_id="distribution", evidence_id="dist_summary", summary=summary
    )
    records.append(
        {
            "step_id": "distribution",
            "status": "ok",
            "step_summary": summary,
            "step_summary_evidence_id": "dist_summary",
            "evidence_ids": ["dist_summary"],
        }
    )
    return root, store, records, claims


@pytest.mark.parametrize(
    "case_name,exposure,outcome,display_labels,counts_only,include_baseline",
    [
        (
            "ineq_counts_only_with_table1",
            "age_band",
            "readmission_28d",
            {
                "age_band=0": "Age <65 years",
                "age_band=1": "Age >=65 years",
                "readmission_28d": "Readmission (<28 days)",
            },
            True,
            True,
        ),
        (
            "balanced_brackets_counts_only",
            "score_tier",
            "readmission_28d",
            {
                "score_tier=0": "Score [0-2]",
                "score_tier=1": "Score [3-5]",
                "readmission_28d": "Readmission [binary]",
            },
            True,
            True,
        ),
        (
            "ineq_clustered_exposure_only_no_table1",
            "age_band",
            "readmission_28d",
            {
                "age_band=0": "Age <65 years",
                "age_band=1": "Age >=65 years",
                "readmission_28d": "Readmission (<28 days)",
            },
            False,
            False,
        ),
    ],
)
def test_approved_clinical_inequality_and_bracket_display_labels_survive_full_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    exposure: str,
    outcome: str,
    display_labels: dict[str, str],
    counts_only: bool,
    include_baseline: bool,
) -> None:
    summary = (
        _counts_only_summary(exposure=exposure, outcome=outcome)
        if counts_only
        else _clustered_summary(exposure=exposure, outcome=outcome)
    )
    plan = _descriptive_plan(
        exposure=exposure,
        levels=[0, 1],
        outcome=outcome,
        display_labels=display_labels,
        counts_only=counts_only,
        include_baseline=include_baseline,
    )
    root, store, records, claims = _register_descriptive_run(
        tmp_path, summary=summary, plan=plan, include_baseline=include_baseline
    )
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer,
        "authoritative_writer_records",
        lambda self, completed, **kwargs: completed,
    )
    monkeypatch.setattr(write_phase, "_persist_reader_artifacts", lambda **kwargs: None)
    monkeypatch.setattr(write_phase, "_persist_manuscript_quality_artifacts", lambda **kwargs: ())

    claim_tokens = "\n\n".join(claim.placeholder for claim in claims)
    scaffold = _scaffold(claim_tokens=claim_tokens)
    findings = []
    result = write_phase._bind_and_review_manuscript(
        SimpleNamespace(_evidence_enforcement_mode=EvidenceEnforcementMode.STRICT),
        critic=SimpleNamespace(
            review_manuscript=lambda **kwargs: CritiqueReport(reviewer="synthetic", status="pass")
        ),
        evidence=store,
        findings=findings,
        literature=None,
        per_step_records=records,
        current_evidence_names=[r.evidence_id for r in store.records()],
        scaffold=scaffold,
        writer_error_message=None,
        writer_probe_mode=False,
        writer_probe_failed_steps=(),
        run_dir=root,
        reader_display_labels=display_labels,
        manuscript_language="en",
        context=_context(exposure=exposure, outcome=outcome, n_stays=summary["cohort_n"]),
        plan=plan,
    )

    assert result.untraced_numerics == ()
    assert result.filter_feedback == ()
    assert result.primary_result_facts
    assert missing_primary_result_facts(result.bound, result.primary_result_facts) == {}
    reader = render_reader_manuscript(result.bound)
    if counts_only:
        assert display_labels[f"{exposure}=0"] in reader
        assert display_labels[f"{exposure}=1"] in reader
        assert display_labels[outcome] in reader
        assert result.question_coverage_findings == ()
    else:
        assert "The analysis cohort comprised 320 ICU stays" in reader
        assert any(
            display_labels[f"{exposure}=0"] in fact.text
            and display_labels[f"{exposure}=1"] in fact.text
            for fact in result.primary_result_facts
        )


@pytest.mark.parametrize(
    "levels,display_labels,expected_text_0,expected_text_1",
    [
        (
            ("<65", ">=80"),
            {
                "age_band=<65": "Under 65 years",
                "age_band=>=80": "80 years or older",
                "readmission_28d": "Hospital readmission",
            },
            "Under 65 years",
            "80 years or older",
        ),
        (
            ("<65", ">=80"),
            {
                "age_band=<65": "Age <65 years",
                "age_band=>=80": "Age >=80 years",
                "readmission_28d": "Hospital readmission",
            },
            "Age <65 years",
            "Age >=80 years",
        ),
        (
            ("low", "high"),
            {
                "age_band=low": "Low exposure",
                "age_band=high": "High exposure",
                "readmission_28d": "Hospital readmission",
            },
            "Low exposure",
            "High exposure",
        ),
    ],
)
def test_string_closed_grouping_levels_match_display_labels_and_bind_under_strict(
    tmp_path: Path,
    levels: tuple[str, str],
    display_labels: dict[str, str],
    expected_text_0: str,
    expected_text_1: str,
) -> None:
    summary = _counts_only_summary(exposure="age_band", levels=levels, outcome="readmission_28d")
    plan = _descriptive_plan(
        exposure="age_band",
        levels=list(levels),
        outcome="readmission_28d",
        display_labels=display_labels,
        counts_only=True,
        include_baseline=False,
    )
    _, store, records, claims = _register_descriptive_run(
        tmp_path, summary=summary, plan=plan, include_baseline=False
    )

    facts = compile_counts_only_report_facts(
        records,
        evidence=store,
        reader_display_labels=display_labels,
        scientific_claims=claims,
        context=_context(exposure="age_band", outcome="readmission_28d"),
        plan=plan,
    )
    rendered = render_descriptive_report_claims(_scaffold(), facts)
    bound = store.bind_manuscript(rendered, per_step_records=records)
    bound, bindings, untraced = bind_numeric_values(
        bound,
        evidence=store,
        enforcement_mode=EvidenceEnforcementMode.STRICT,
        per_step_records=records,
    )
    assert bindings and untraced == []
    reader = render_reader_manuscript(bound)
    assert expected_text_0 in reader and expected_text_1 in reader
    assert 'age band="low"' not in reader and 'age band="<65"' not in reader
    assert writer_question_coverage(bound, plan=plan, facts=facts, evidence=store) == []


def test_cjk_display_label_fallback_to_clinical_english_description_does_not_crash(
    tmp_path: Path,
) -> None:
    summary = _counts_only_summary(exposure="age_band", levels=(0, 1), outcome="readmission_28d")
    labels = {
        "age_band=0": "Low group",
        "age_band=1": "High group",
        "readmission_28d": "28天再入",
    }
    plan = _descriptive_plan(
        exposure="age_band",
        levels=[0, 1],
        outcome="readmission_28d",
        display_labels=labels,
        counts_only=True,
        include_baseline=False,
    )
    _, store, records, claims = _register_descriptive_run(
        tmp_path, summary=summary, plan=plan, include_baseline=False
    )
    context = _context(
        exposure="age_band",
        outcome="readmission_28d",
        outcome_description="Readmission (<28 days) [binary]",
    )

    facts = compile_counts_only_report_facts(
        records,
        evidence=store,
        reader_display_labels=labels,
        scientific_claims=claims,
        context=context,
        manuscript_language="en",
        plan=plan,
    )
    assert any("Readmission (<28 days) [binary]" in fact.text for fact in facts)


@pytest.mark.parametrize(
    "unsafe_label",
    [
        "Age [18, 65)",
        "Age <script>alert(1)</script>",
        "Age [link](https://example.invalid)",
        "Age {evidence:dist_summary}",
    ],
)
def test_unsafe_display_label_falls_back_to_safe_coordinate_without_corrupting_evidence_links(
    tmp_path: Path,
    unsafe_label: str,
) -> None:
    summary = _counts_only_summary(exposure="age_band", levels=(0, 1), outcome="readmission_28d")
    labels = {
        "age_band=0": unsafe_label,
        "age_band=1": "Older group",
        "readmission_28d": "Hospital readmission",
    }
    plan = _descriptive_plan(
        exposure="age_band",
        levels=[0, 1],
        outcome="readmission_28d",
        display_labels=labels,
        counts_only=True,
        include_baseline=False,
    )
    _, store, records, claims = _register_descriptive_run(
        tmp_path, summary=summary, plan=plan, include_baseline=False
    )

    facts = compile_counts_only_report_facts(
        records,
        evidence=store,
        reader_display_labels=labels,
        scientific_claims=claims,
        context=_context(exposure="age_band", outcome="readmission_28d"),
        plan=plan,
    )
    rendered = render_descriptive_report_claims(_scaffold(), facts)
    bound = store.bind_manuscript(rendered, per_step_records=records)
    bound, bindings, untraced = bind_numeric_values(
        bound,
        evidence=store,
        enforcement_mode=EvidenceEnforcementMode.STRICT,
        per_step_records=records,
    )
    assert bindings and untraced == []
    assert unsafe_label not in bound
    assert "age band=0" in bound
    reader = render_reader_manuscript(bound)
    assert "60 (60.00%) had age band=0 and 40 (40.00%) Older group." in reader


def test_exposure_groupings_labels_handle_ascii_inequalities_brackets_and_underscores(
    tmp_path: Path,
) -> None:
    record = {
        "schema_version": "easyicu.exposure_groupings_record/1",
        "compiled": {
            "groupings": [
                {
                    "disposition": "applied",
                    "variable": "lactate_group",
                    "compared": {"reference": 1, "contrast": 2},
                    "labels": {
                        "g1": "Normal_band <=2.0 mmol/L [0-2]",
                        "g2": "Elevated >=2.0 mmol/L",
                    },
                    "derivation": {
                        "concept": "lact",
                        "window": {"start_hours": 0, "end_hours": 12},
                        "scale": "nominal",
                        "unmeasured": "exclude",
                        "source_columns": {"max": "lact_max"},
                        "groups": [
                            {"id": "g1", "rule": {"summary": "max", "op": "<=", "value": 2.0, "unit": "mmol/L"}},
                            {"id": "g2", "rule": "otherwise"},
                        ],
                    },
                }
            ]
        },
    }
    store = EvidenceStore(tmp_path / "en")
    store.register_text(
        kind="log",
        text=json.dumps(record),
        filename="groups.json",
        evidence_id="exposure_groupings",
        description="Synthetic grouping labels",
    )
    en_labels, citations = manuscript_group_labels(store, {}, language="en")
    assert en_labels["lactate_group=1"] == "Normal band at most 2.0 mmol/L [0-2]"
    assert en_labels["lactate_group=2"] == "Elevated at least 2.0 mmol/L"
    assert citations["lactate_group=1"] == ("exposure_groupings",)

    zh_record = json.loads(json.dumps(record))
    zh_record["compiled"]["groupings"][0]["labels"] = {
        "g1": "正常（<=2.0 mmol/L）",
        "g2": "升高（>=2.0 mmol/L）",
    }
    zh_store = EvidenceStore(tmp_path / "zh")
    zh_store.register_text(
        kind="log",
        text=json.dumps(zh_record),
        filename="groups.json",
        evidence_id="exposure_groupings",
        description="Synthetic zh grouping labels",
    )
    zh_labels, _ = manuscript_group_labels(zh_store, {}, language="zh")
    assert zh_labels["lactate_group=1"] == "正常（不高于2.0 mmol/L）"
    assert zh_labels["lactate_group=2"] == "升高（不低于2.0 mmol/L）"


def test_continuous_outcome_facts_allow_clinical_inequality_and_bracket_labels(
    tmp_path: Path,
) -> None:
    store = EvidenceStore(tmp_path / "run", enforcement_mode=EvidenceEnforcementMode.STRICT)
    table_csv = (
        "variable,row_role,group,group_n,n_nonmissing,missing_n,median,q25,q75,unit\n"
        "recovery_hours,exposure_level,0,60,60,0,12.5,8.0,18.0,hours\n"
        "recovery_hours,exposure_level,1,40,40,0,24.0,16.0,36.0,hours\n"
    )
    summary = {
        "status": "ok",
        "analysis_role": "secondary",
        "interpretation_class": "continuous_outcome_summary",
        "interpretation_ceiling": "descriptive_unadjusted_not_causal",
        "grouping_variable": "age_band",
        "outcome_variables": ["recovery_hours"],
        "adjusted_effect": None,
        "uncertainty_interval": None,
        "inferential_tests": [],
        "output_files": {"table:continuous_outcome_summary": "continuous.csv"},
    }
    store.register_text(
        kind="table",
        text=table_csv,
        filename="continuous.csv",
        evidence_id="continuous_table",
        description="Synthetic continuous outcomes",
        produced_by_step="secondary_cont",
    )
    store.register_json(
        kind="statistic",
        description="Synthetic continuous summary",
        payload=summary,
        filename="continuous_summary.json",
        evidence_id="continuous_summary",
        produced_by_step="secondary_cont",
        generation_mode="deterministic_standard",
    )
    labels = {
        "age_band=0": "Age <65 years",
        "age_band=1": "Age >=65 years",
        "recovery_hours": "Recovery time [ICU]",
    }
    plan = AnalysisPlan(
        research_question="Summarize recovery time across age bands.",
        analysis_type="descriptive_epidemiology",
        display_labels=labels,
        steps=[
            AnalysisStep(
                step_id="secondary_cont",
                intent="Summarize continuous outcome.",
                planned_analysis_role="secondary",
                method="continuous_outcome_summary",
                inputs=["artifact:analysis_cohort", "age_band", "recovery_hours"],
                expected_outputs=["table:continuous_outcome_summary"],
            )
        ],
    )
    store.register_json(
        kind="log",
        description="Approved plan",
        payload=plan.model_dump(mode="json"),
        filename="analysis_plan.json",
        evidence_id="analysis_plan",
        producer="planner",
    )
    records = [
        {
            "step_id": "secondary_cont",
            "status": "ok",
            "step_summary": summary,
            "step_summary_evidence_id": "continuous_summary",
            "evidence_ids": ["continuous_summary", "continuous_table"],
        }
    ]

    facts = compile_continuous_outcome_report_facts(
        records,
        evidence=store,
        reader_display_labels=labels,
        plan=plan,
    )
    assert len(facts) == 2
    assert "Age <65 years" in facts[0].text and "Age >=65 years" in facts[0].text
    assert "recovery time [ICU]" in facts[0].text
    rendered = render_descriptive_report_claims(
        "## Results\n\n### Secondary analyses\n\n", facts
    )
    bound, bindings, untraced = bind_numeric_values(
        rendered,
        evidence=store,
        enforcement_mode=EvidenceEnforcementMode.STRICT,
        per_step_records=records,
    )
    assert bindings and untraced == []


def test_genuinely_inconsistent_descriptive_inputs_raise_typed_phase_named_error(
    tmp_path: Path,
) -> None:
    from easyicu.research_agent.reporting.descriptive_report_facts import (
        DESCRIPTIVE_REPORT_FACTS_OWNER,
        DescriptiveReportFactError,
    )

    summary = _counts_only_summary(exposure="age_band", levels=(0, 1), outcome="readmission_28d")
    summary["descriptive_estimates"]["exposure_prevalence"][0]["n"] = 50
    summary["descriptive_estimates"]["exposure_prevalence"][0]["estimate_pct"] = 50.0
    plan = _descriptive_plan(
        exposure="age_band",
        levels=[0, 1],
        outcome="readmission_28d",
        display_labels={},
        counts_only=True,
        include_baseline=False,
    )
    _, store, records, _ = _register_descriptive_run(
        tmp_path / "partition", summary=summary, plan=plan, include_baseline=False
    )

    with pytest.raises(DescriptiveReportFactError) as partition_exc:
        compile_counts_only_report_facts(records, evidence=store, reader_display_labels={})
    assert isinstance(partition_exc.value, ValueError)
    assert type(partition_exc.value) is DescriptiveReportFactError
    assert partition_exc.value.phase == "write"
    assert partition_exc.value.owner == DESCRIPTIVE_REPORT_FACTS_OWNER
    assert partition_exc.value.easyicu_safe_diagnostic["phase"] == "write"
    assert partition_exc.value.easyicu_safe_diagnostic["owner"] == DESCRIPTIVE_REPORT_FACTS_OWNER
    assert partition_exc.value.easyicu_safe_diagnostic["reason_code"] == partition_exc.value.code

    forged = _counts_only_summary(exposure="{evidence:forged}", levels=(0, 1), outcome="readmission_28d")
    _, store2, records2, _ = _register_descriptive_run(
        tmp_path / "forged", summary=forged, plan=plan, include_baseline=False
    )
    with pytest.raises(DescriptiveReportFactError) as forged_exc:
        compile_counts_only_report_facts(records2, evidence=store2, reader_display_labels={})
    assert forged_exc.value.phase == "write"
    assert forged_exc.value.code == "unsafe_reader_coordinate"
