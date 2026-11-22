"""Failing-first synthetic tests for U33 manuscript completeness, display, and dedup.

Covers:
1. Host-owned evidence-bound stepwise cohort attrition facts in Results (from
   verified cohort_flow table / population_flow and export_selection_counts).
2. Host-owned evidence-bound main baseline distribution summary facts in Results
   (from verified Table 1).
3. Methods-to-Results coverage:
   - Methods-named diagnostics/sensitivities with registered statistics are
     placed as evidence-bound Results facts when the Writer omits them.
   - Methods-named diagnostics/sensitivities without registered statistics
     become typed editorial open items (never silently dropped).
4. Robustness table display labels non-independent restatement rows as
   "Restates the primary analysis" without duplicating the primary numeric
   interval, while leaving panel/summary ``independent_variant`` semantics
   unchanged.
5. Strengthened repeated-sentence dedup removes citation/whitespace variants,
   short repeated cohort-definition sentences, near-duplicate adjacent
   sentences, and repeated Limitations items while preserving any sentence that
   carries a different number, claim token, or group/subject.
6. Writer requirement lists prompt for stepwise attrition, baseline summaries,
   and registered Methods-promised diagnostics/sensitivities.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from easyicu.research_agent.audits.envelope_consumers import (
    RegisteredOutputEnvelopeConsumer,
)
from easyicu.research_agent.authority.context_numeric_claims import (
    register_context_numeric_claims,
)
from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementMode,
    EvidenceStore,
)
from easyicu.research_agent.execution.runners.robustness_figure_executor import (
    _draw_specification_table,
    _validated_rows,
    run_robustness_figure,
)
from easyicu.research_agent.methods.table_one import build_grouped_table_one
from easyicu.research_agent.reporting.descriptive_report_facts import (
    compile_primary_counts_only_report_facts,
    place_descriptive_report_facts,
    render_descriptive_report_claims,
)
from easyicu.research_agent.reporting.manuscript_audit_repair import (
    _SENTENCE_EDITING,
)
from easyicu.research_agent.reporting.manuscript_finding_classes import (
    EDITORIAL_FINDING_CODES,
    classify_finding,
    editorial_open_item_instruction,
)
from easyicu.research_agent.reporting.manuscript_host_convergence import (
    deduplicate_repeated_sentences,
)
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.manuscript_quality import (
    audit_manuscript_quality,
)
from easyicu.research_agent.reporting.manuscript_result_structure import (
    result_section_instruction,
)
from easyicu.research_agent.reporting.manuscript_sections import (
    MANUSCRIPT_SECTION_SPECS,
)
from easyicu.research_agent.reporting.robustness_consistency import (
    robustness_consistency,
)
from easyicu.research_agent.robustness.panel import (
    RobustnessPanel,
    RobustnessPanelRow,
)
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ConceptDescriptor,
    ResearchContext,
    TableOneSpec,
    TableOneVariableSpec,
    UserPreferences,
    VariableRole,
)


def _subsection(manuscript: str, heading: str) -> str:
    pattern = rf"(?ms)^### {re.escape(heading)}[ \t]*\n(?P<body>.*?)(?=^### |^## |\Z)"
    match = re.search(pattern, manuscript)
    return match.group("body") if match else ""


def _synthetic_scaffold(
    *,
    methods_stat: str = "Models used registered multivariable regression.",
    cohort_body: str = "See Table 1 {evidence:table_one}.",
    primary_body: str = "See Figure 1 {evidence:primary_summary}.",
    sensitivity_body: str = "Sensitivity specifications were inspected {evidence:primary_summary}.",
    limitations_body: str = "Observational data cannot establish causal inference.",
) -> str:
    return "\n".join(
        [
            "# Synthetic biomarker evaluation in an observational ward cohort",
            "",
            "**Keywords:** synthetic cohort, index score, observational study",
            "",
            "## Abstract",
            "",
            "**Background:** Evaluation of synthetic ward indicators informs observational methodology.",
            "",
            "**Methods:** Retrospective cohort analysis of eligible stays.",
            "",
            "**Results:** The analysis cohort comprised eligible stays.",
            "",
            "**Conclusions:** Findings describe observed associations in the synthetic cohort.",
            "",
            "## Introduction",
            "",
            "Observational studies require transparent cohort accounting and reporting.",
            "",
            "## Methods",
            "",
            "### Study design and cohort",
            "Eligible stays were identified from the synthetic ward registry.",
            "",
            "### Variables",
            "The primary exposure was index score and the outcome was synthetic event.",
            "",
            "### Statistical analysis",
            methods_stat,
            "",
            "### Software and reproducibility",
            "Analyses executed deterministic host scripts with digest verification.",
            "",
            "## Results",
            "",
            "### Cohort characteristics",
            cohort_body,
            "",
            "### Primary outcome",
            "Observed endpoint counts were recorded from the primary summary.",
            "",
            "### Primary association",
            primary_body,
            "",
            "### Sensitivity and subgroup analyses",
            sensitivity_body,
            "",
            "## Discussion",
            "",
            "Results should be interpreted cautiously within the studied synthetic cohort.",
            "",
            "## Limitations",
            "",
            limitations_body,
            "",
            "## Conclusion",
            "",
            "The prespecified analyses describe the observed cohort relationships.",
            "",
        ]
    )


def _synthetic_context(
    *,
    n_stays: int = 800,
    export_report: dict | None = None,
) -> ResearchContext:
    data_constraints = (
        json.dumps(
            {
                "source_selection": {
                    "basis": "export_contract",
                    "host_applied": [],
                    "export_report": export_report,
                }
            }
        )
        if export_report is not None
        else None
    )
    return ResearchContext(
        research_question="Assess the association between index score and synthetic event.",
        cohort=CohortDescriptor(
            cohort_name="synthetic_ward",
            database="synthetic_db",
            n_stays=n_stays,
            id_columns=["stay_id"],
            outcome_columns=["synthetic_event"],
        ),
        variables=[
            ConceptDescriptor(name="stay_id", dtype="object", role=VariableRole.ID),
            ConceptDescriptor(
                name="index_score",
                dtype="float64",
                unit="points",
                role=VariableRole.VITAL,
            ),
            ConceptDescriptor(
                name="vital_ratio",
                dtype="float64",
                unit="units",
                role=VariableRole.VITAL,
            ),
            ConceptDescriptor(
                name="ward_stratum",
                dtype="object",
                role=VariableRole.DEMOGRAPHIC,
            ),
            ConceptDescriptor(
                name="synthetic_event",
                dtype="int64",
                role=VariableRole.OUTCOME,
            ),
        ],
        primary_exposure="index_score",
        target_outcome="synthetic_event",
        user_preferences=UserPreferences(data_constraints=data_constraints),
    )


# ---------------------------------------------------------------------------
# 1. Host-owned stepwise cohort attrition facts in Results
# ---------------------------------------------------------------------------


def test_u33_stepwise_cohort_attrition_from_flow_table_placed_and_strict_bound(
    tmp_path: Path, monkeypatch
) -> None:
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    flow_path = tmp_path / "cohort_flow.csv"
    pd.DataFrame(
        [
            {
                "stage": "source_cohort",
                "n_remaining": 1000,
                "n_excluded": 0,
                "population_rule": "all_source_stays",
            },
            {
                "stage": "short_observation_rule",
                "n_remaining": 880,
                "n_excluded": 120,
                "population_rule": "exclude_short_observation_stays",
            },
            {
                "stage": "missing_marker_rule",
                "n_remaining": 800,
                "n_excluded": 80,
                "population_rule": "exclude_missing_index_score",
            },
        ]
    ).to_csv(flow_path, index=False)
    flow_rec = store.register_file(
        kind="table",
        description="Stepwise cohort flow",
        source_path=flow_path,
        evidence_id="cohort_flow",
        produced_by_step="01_cohort",
        generation_mode="deterministic_standard",
    )
    summary = {
        "step_id": "01_cohort",
        "status": "ok",
        "cohort_n": 800,
        "output_files": {"table:cohort_flow": flow_path.name},
    }
    summary_rec = store.register_json(
        kind="statistic",
        description="Cohort step summary",
        payload=summary,
        filename="step_summary.json",
        evidence_id="cohort_summary",
        produced_by_step="01_cohort",
        generation_mode="deterministic_standard",
    )
    store.register_step_summary_numerics(
        step_id="01_cohort", evidence_id=summary_rec.evidence_id, summary=summary
    )
    records = [
        {
            "step_id": "01_cohort",
            "status": "ok",
            "generation_mode": "deterministic_standard",
            "step_summary": summary,
            "step_summary_evidence_id": summary_rec.evidence_id,
            "evidence_ids": [summary_rec.evidence_id, flow_rec.evidence_id],
        }
    ]
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer,
        "authoritative_writer_records",
        lambda self, completed, **kwargs: completed,
    )
    labels = {
        "short_observation_rule": "short-observation exclusion",
        "missing_marker_rule": "missing index-score exclusion",
    }
    facts = compile_primary_counts_only_report_facts(
        records,
        evidence=store,
        reader_display_labels=labels,
        context=_synthetic_context(n_stays=800),
    )
    scaffold = _synthetic_scaffold(
        cohort_body="The cohort flow is summarized below.",
        primary_body="Primary model completed.",
        sensitivity_body="Sensitivity review completed.",
    )
    placed = render_descriptive_report_claims(
        place_descriptive_report_facts(scaffold, facts), facts
    )
    cohort_section = _subsection(placed, "Cohort characteristics")

    assert "120" in cohort_section and "880" in cohort_section
    assert "80" in cohort_section and "800" in cohort_section
    assert "short-observation exclusion" in cohort_section.lower()
    assert "missing index-score exclusion" in cohort_section.lower()
    assert "{evidence:cohort_flow}" in cohort_section

    bound = store.bind_manuscript(placed, per_step_records=records, reader_labels=labels)
    bound, bindings, untraced = bind_numeric_values(
        bound,
        evidence=store,
        enforcement_mode=EvidenceEnforcementMode.STRICT,
        per_step_records=records,
    )
    assert bindings
    assert untraced == []


def test_u33_stepwise_cohort_attrition_from_export_selection_counts_strict_bound(
    tmp_path: Path, monkeypatch
) -> None:
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    export_report = {
        "mode": "adult_first",
        "count_unit": "icu_stay",
        "source_total": 1000,
        "selected": 730,
        "selected_before_cap": 730,
        "selected_before_concept_prefilter": 730,
        "demographic_steps": [
            {
                "criterion": "age",
                "parameters": {"age_min": 18},
                "n_before": 1000,
                "n_excluded": 150,
                "n_remaining": 850,
                "n_excluded_missing": 0,
            },
            {
                "criterion": "los",
                "parameters": {"los_min": 24},
                "n_before": 850,
                "n_excluded": 120,
                "n_remaining": 730,
                "n_excluded_missing": 0,
            },
        ],
        "concept_matches": None,
        "selected_before_icd": 730,
        "max_patients_applied": False,
        "applied_filters": ["demographics"],
        "icd": {"enabled": False, "include_tokens": [], "exclude_tokens": []},
    }
    context = _synthetic_context(n_stays=730, export_report=export_report)
    store.register_json(
        kind="log",
        description="Synthetic research context",
        payload=context.model_dump(mode="json"),
        filename="research_context.json",
        evidence_id="research_context",
        producer="pipeline",
        produced_by_step=None,
        generation_mode="system",
    )
    register_context_numeric_claims(store, context=context)
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer,
        "authoritative_writer_records",
        lambda self, completed, **kwargs: completed,
    )

    facts = compile_primary_counts_only_report_facts(
        [],
        evidence=store,
        reader_display_labels={},
        context=context,
    )
    scaffold = _synthetic_scaffold(
        cohort_body="Baseline cohort accounting follows.",
        primary_body="Primary analysis finished.",
        sensitivity_body="Sensitivity review finished.",
    )
    placed = render_descriptive_report_claims(
        place_descriptive_report_facts(scaffold, facts), facts
    )
    cohort_section = _subsection(placed, "Cohort characteristics")

    assert "150" in cohort_section and "850" in cohort_section
    assert "120" in cohort_section and "730" in cohort_section
    assert "{evidence:research_context}" in cohort_section

    bound = store.bind_manuscript(placed, per_step_records=[])
    bound, bindings, untraced = bind_numeric_values(
        bound,
        evidence=store,
        enforcement_mode=EvidenceEnforcementMode.STRICT,
        per_step_records=[],
    )
    assert bindings
    assert untraced == []


# ---------------------------------------------------------------------------
# 2. Host-owned baseline distribution summary facts from verified Table 1
# ---------------------------------------------------------------------------


def test_u33_baseline_distribution_summary_from_table_one_placed_and_strict_bound(
    tmp_path: Path, monkeypatch
) -> None:
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    frame = pd.DataFrame(
        {
            "exposure_group": ["low"] * 4 + ["high"] * 4,
            "index_score": [10.0, 12.0, 14.0, 16.0, 20.0, 22.0, 24.0, 26.0],
            "vital_ratio": [1.0, 1.2, 1.4, 1.6, 2.0, 2.2, 2.4, 2.6],
            "ward_stratum": ["medical", "medical", "surgical", "medical", "surgical", "medical", "medical", "surgical"],
        }
    )
    spec = TableOneSpec(
        group_by="exposure_group",
        group_levels=["low", "high"],
        p_values_required=True,
        variables=[
            TableOneVariableSpec(
                name="index_score",
                variable_kind="continuous",
                summary="median_iqr",
                test="mann_whitney_or_kruskal",
            ),
            TableOneVariableSpec(
                name="vital_ratio",
                variable_kind="continuous",
                summary="mean_sd",
                test="welch_t_or_anova",
            ),
            TableOneVariableSpec(
                name="ward_stratum",
                variable_kind="categorical",
                summary="count_percent",
                test="chi_square_with_fisher_exact_for_sparse_2x2",
                levels=["medical", "surgical"],
            ),
        ],
    )
    table_one_df = build_grouped_table_one(frame, spec)
    table_path = tmp_path / "table_one.csv"
    table_one_df.to_csv(table_path, index=False)
    table_rec = store.register_file(
        kind="table",
        description="Synthetic grouped Table 1",
        source_path=table_path,
        evidence_id="table_one",
        produced_by_step="01_baseline",
        generation_mode="deterministic_standard",
    )
    summary = {
        "step_id": "01_baseline",
        "status": "ok",
        "analysis_family": "grouped_table_one",
        "cohort_input_key": "cohort:analysis_cohort",
        "cohort_n": 8,
        "group_by": "exposure_group",
        "group_levels": ["low", "high"],
        "variables": ["index_score", "vital_ratio", "ward_stratum"],
        "output_files": {"table:table_one": table_path.name},
    }
    summary_rec = store.register_json(
        kind="statistic",
        description="Baseline summary",
        payload=summary,
        filename="step_summary.json",
        evidence_id="baseline_summary",
        produced_by_step="01_baseline",
        generation_mode="deterministic_standard",
    )
    store.register_step_summary_numerics(
        step_id="01_baseline", evidence_id=summary_rec.evidence_id, summary=summary
    )
    records = [
        {
            "step_id": "01_baseline",
            "status": "ok",
            "generation_mode": "deterministic_standard",
            "step_summary": summary,
            "step_summary_evidence_id": summary_rec.evidence_id,
            "evidence_ids": [summary_rec.evidence_id, table_rec.evidence_id],
        }
    ]
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer,
        "authoritative_writer_records",
        lambda self, completed, **kwargs: completed,
    )
    labels = {
        "index_score": "index score",
        "vital_ratio": "vital ratio",
        "ward_stratum": "ward stratum",
        "ward_stratum=medical": "medical ward",
        "ward_stratum=surgical": "surgical ward",
    }
    facts = compile_primary_counts_only_report_facts(
        records,
        evidence=store,
        reader_display_labels=labels,
        context=_synthetic_context(n_stays=8),
    )
    scaffold = _synthetic_scaffold(
        cohort_body="See Table 1 {evidence:table_one}.",
        primary_body="Primary analysis reported.",
        sensitivity_body="Sensitivity analysis reported.",
    )
    placed = render_descriptive_report_claims(
        place_descriptive_report_facts(scaffold, facts), facts
    )
    cohort_section = _subsection(placed, "Cohort characteristics")

    assert "The analysis cohort included 8" in cohort_section
    assert "median" in cohort_section.lower() and "18" in cohort_section
    assert "index score" in cohort_section.lower()
    assert "mean" in cohort_section.lower() and "vital ratio" in cohort_section.lower()
    assert "medical ward" in cohort_section.lower() and "62.5" in cohort_section
    assert "index_score" not in cohort_section
    assert "vital_ratio" not in cohort_section
    assert "{evidence:table_one}" in cohort_section

    bound = store.bind_manuscript(placed, per_step_records=records, reader_labels=labels)
    bound, bindings, untraced = bind_numeric_values(
        bound,
        evidence=store,
        enforcement_mode=EvidenceEnforcementMode.STRICT,
        per_step_records=records,
    )
    assert bindings
    assert untraced == []


# ---------------------------------------------------------------------------
# 3. Methods-to-Results coverage (registered -> placed; unregistered -> open item)
# ---------------------------------------------------------------------------


def test_u33_methods_named_registered_diagnostics_and_early_death_placed_in_results(
    tmp_path: Path, monkeypatch
) -> None:
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    primary_summary = {
        "step_id": "02_primary_spline",
        "status": "ok",
        "analysis_family": "association",
        "cohort_n": 800,
        "scientific_runtime_receipt": {
            "functional_form_comparison": {
                "comparison": "restricted_cubic_spline_vs_linear",
                "test_type": "wald",
                "wald_statistic": 14.62,
                "df": 2,
                "nonlinearity_p_value": 0.0007,
                "linear_aic": 912.4,
                "spline_aic": 901.8,
                "linear_bic": 931.1,
                "spline_bic": 929.9,
            },
            "variable_opportunity_sensitivity": {
                "population_rule": "all_rows_with_observed_exposure",
                "adjusted_odds_ratio": 1.34,
                "ci_low": 1.12,
                "ci_high": 1.61,
                "n": 860,
                "events": 118,
            },
        },
        "output_files": {},
    }
    summary_rec = store.register_json(
        kind="statistic",
        description="Primary spline summary with diagnostics and early-death sensitivity",
        payload=primary_summary,
        filename="step_summary.json",
        evidence_id="primary_summary",
        produced_by_step="02_primary_spline",
        generation_mode="deterministic_standard",
    )
    store.register_step_summary_numerics(
        step_id="02_primary_spline",
        evidence_id=summary_rec.evidence_id,
        summary=primary_summary,
    )
    records = [
        {
            "step_id": "02_primary_spline",
            "status": "ok",
            "generation_mode": "deterministic_standard",
            "step_summary": primary_summary,
            "step_summary_evidence_id": summary_rec.evidence_id,
            "evidence_ids": [summary_rec.evidence_id],
        }
    ]
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer,
        "authoritative_writer_records",
        lambda self, completed, **kwargs: completed,
    )

    from easyicu.research_agent.reporting.cohort_and_diagnostic_facts import (
        place_methods_promised_result_facts,
        registered_diagnostic_kinds_from_records,
    )

    scaffold = _synthetic_scaffold(
        methods_stat=(
            "Nonlinearity was evaluated using a Wald test of the spline terms and "
            "AIC/BIC model comparison between restricted cubic spline and linear models. "
            "An early-death sensitivity analysis included stays with events before the landmark."
        ),
        cohort_body="The cohort included 800 stays {evidence:primary_summary}.",
        primary_body="Primary spline modeling evaluated index score {evidence:primary_summary}.",
        sensitivity_body="Robustness checks were conducted {evidence:primary_summary}.",
    )
    placed, placed_facts = place_methods_promised_result_facts(
        scaffold,
        records=records,
        evidence=store,
        reader_display_labels={},
        context=_synthetic_context(n_stays=800),
        place=place_descriptive_report_facts,
    )
    assert placed_facts
    primary_section = _subsection(placed, "Primary association")
    sensitivity_section = _subsection(placed, "Sensitivity and subgroup analyses")

    assert "14.62" in primary_section and "0.0007" in primary_section
    assert "901.8" in primary_section and "912.4" in primary_section
    assert "929.9" in primary_section and "931.1" in primary_section
    assert "860" in sensitivity_section and "118" in sensitivity_section
    assert "1.34" in sensitivity_section and "1.12" in sensitivity_section and "1.61" in sensitivity_section

    bound = store.bind_manuscript(placed, per_step_records=records)
    bound, bindings, untraced = bind_numeric_values(
        bound,
        evidence=store,
        enforcement_mode=EvidenceEnforcementMode.STRICT,
        per_step_records=records,
    )
    assert bindings
    assert untraced == []

    reg_kinds = registered_diagnostic_kinds_from_records(records, evidence=store)
    audit = audit_manuscript_quality(
        bound,
        require_administrative_sections=False,
        registered_diagnostic_kinds=reg_kinds,
    )
    assert not any(
        f.code == "MANUSCRIPT_METHODS_PROMISED_DIAGNOSTIC_UNREGISTERED"
        for f in audit.findings
    )


def test_u33_methods_promised_unregistered_diagnostic_becomes_typed_editorial_open_item() -> None:
    scaffold = _synthetic_scaffold(
        methods_stat=(
            "Nonlinearity was assessed with a Wald test of the spline terms and "
            "unmeasured confounding was evaluated using E-values."
        ),
        cohort_body="The cohort included eligible stays.",
        primary_body="Primary association results were observed.",
        sensitivity_body="No additional sensitivity outputs were reported.",
    )
    audit = audit_manuscript_quality(
        scaffold,
        require_administrative_sections=False,
        registered_diagnostic_kinds=frozenset(),
    )
    unregistered = [
        f
        for f in audit.findings
        if f.code == "MANUSCRIPT_METHODS_PROMISED_DIAGNOSTIC_UNREGISTERED"
    ]
    assert unregistered
    assert unregistered[0].severity == "error"
    assert unregistered[0].section == "Results"
    assert "MANUSCRIPT_METHODS_PROMISED_DIAGNOSTIC_UNREGISTERED" in EDITORIAL_FINDING_CODES

    classified = classify_finding("MANUSCRIPT_METHODS_PROMISED_DIAGNOSTIC_UNREGISTERED", {})
    assert classified.finding_class == "editorial"
    assert classified.blocking is False

    instruction = editorial_open_item_instruction(
        "MANUSCRIPT_METHODS_PROMISED_DIAGNOSTIC_UNREGISTERED"
    )
    assert instruction and not re.search(r"\d", instruction)


# ---------------------------------------------------------------------------
# 4. Robustness display: restatement row labelled as restating primary
# ---------------------------------------------------------------------------


def test_u33_robustness_restatement_row_displayed_as_restating_primary_without_duplicate_ci(
    tmp_path: Path,
) -> None:
    frame = pd.DataFrame(
        [
            dict(
                spec_id="primary_spec",
                spec_label="Primary adjusted specification",
                axis="primary",
                point_estimate=1.84,
                ci_low=1.60,
                ci_high=2.12,
                contrast_id="x:high_vs_low",
                contrast_label="High vs low index score",
                independent_variant=True,
                estimability_status="estimated",
            ),
            dict(
                spec_id="alt_cohort_spec",
                spec_label="Alternative cohort restriction",
                axis="cohort",
                point_estimate=1.71,
                ci_low=1.48,
                ci_high=1.98,
                contrast_id="x:high_vs_low",
                contrast_label="High vs low index score",
                independent_variant=True,
                estimability_status="estimated",
            ),
            dict(
                spec_id="complete_case_restatement",
                spec_label="Complete-case sensitivity",
                axis="missing",
                point_estimate=1.84,
                ci_low=1.60,
                ci_high=2.12,
                contrast_id="x:high_vs_low",
                contrast_label="High vs low index score",
                independent_variant=False,
                estimability_status="not_independent",
            ),
        ]
    ).assign(
        effect_scale="OR",
        converged=True,
        effect_unit="category contrast",
        estimand_id="synthetic_endpoint_odds",
        n=800,
        model_contract_n=800,
        event_n=120,
        source_model_id="primary_spec",
        notes="",
    )

    rows, scale, _ = _validated_rows(frame)
    fig, ax = plt.subplots()
    try:
        _draw_specification_table(ax, rows, scale, True, 1.84)
        rendered = "\n".join(t.get_text() for t in ax.texts)
        flat = rendered.replace("\n", " ")
        assert "Restates the primary analysis" in flat
        assert "not an independent variant" in flat
        # Primary interval appears ONCE (for primary_spec), never duplicated on complete_case_restatement.
        assert rendered.count("1.84 [1.60, 2.12]") == 1
        assert "1.71 [1.48, 1.98]" in rendered
    finally:
        plt.close(fig)

    # Panel/summary independent_variant semantics remain unchanged.
    run_dir = tmp_path / "run"
    in_dir = run_dir / "inputs"
    in_dir.mkdir(parents=True)
    csv_path = in_dir / "robustness_matrix.csv"
    frame.to_csv(csv_path, index=False)
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    manifest = {
        "step_id": "07_robustness_figure",
        "inputs": {
            "table:robustness_matrix": {
                "evidence_id": "robustness_matrix",
                "relative_path": "inputs/robustness_matrix.csv",
                "sha256": digest,
                "declared_kind": "table",
                "evidence_kind": "table",
                "product": "robustness_matrix",
                "generation_mode": "deterministic_standard",
                "identity_row": {
                    "input_key": "table:robustness_matrix",
                    "product": "robustness_matrix",
                    "evidence_id": "robustness_matrix",
                    "sha256": digest,
                },
                "consumption_contract": {
                    "input_key": "table:robustness_matrix",
                    "mode": "all_rows",
                    "artifact_sha256": digest,
                    "verified_row_count": len(frame),
                },
                "product_contract": {
                    "columns": list(frame.columns),
                    "row_count": len(frame),
                },
            }
        },
    }
    summary = run_robustness_figure(
        out_dir=tmp_path / "out",
        run_dir=run_dir,
        resolved_inputs=manifest,
        step_id="07_robustness_figure",
        figure_product="robustness_plot",
    )
    assert summary["status"] == "ok"
    exported_source = pd.read_csv(tmp_path / "out" / "robustness_plot_source_data.csv")
    restated_row = exported_source.loc[
        exported_source["spec_id"] == "complete_case_restatement"
    ].iloc[0]
    assert bool(restated_row["independent_variant"]) is False

    # Robustness consistency summary semantics still mark restatement separately from independent variants.
    panel = RobustnessPanel.from_rows(
        [
            RobustnessPanelRow(
                spec_id=row["spec_id"],
                axis=row["axis"],
                n=int(row["n"]),
                point_estimate=float(row["point_estimate"]),
                ci_low=float(row["ci_low"]),
                ci_high=float(row["ci_high"]),
                se=0.07,
                evidence_id="robustness_matrix",
                converged=True,
                independent_variant=bool(row["independent_variant"]),
                effect_scale=row["effect_scale"],
                estimand_id=row["estimand_id"],
                contrast_id=row["contrast_id"],
                effect_unit=row["effect_unit"],
            )
            for row in frame.to_dict(orient="records")
        ],
        primary_spec_id="primary_spec",
    )
    assert panel.n_variants == 1
    consistency = robustness_consistency(panel)
    assert consistency.comparable is True
    assert consistency.restatements == ("complete_case_restatement",)
    assert [item.spec_id for item in consistency.variants] == ["alt_cohort_spec"]


# ---------------------------------------------------------------------------
# 5. Strengthened repeated-sentence dedup with strict number/claim safety
# ---------------------------------------------------------------------------


def test_u33_dedup_removes_citation_short_adjacent_and_limitations_repeats_but_preserves_distinct_numbers_and_claims() -> None:
    scaffold = "\n".join(
        [
            "# Synthetic evaluation",
            "",
            "## Methods",
            "",
            "### Study design and cohort",
            # Short (<60 chars) cohort-definition repeat with SAME number (24 hours) and citation token difference
            "Only adult stays lasting at least 24 hours were eligible [@ref_a]. "
            "Only adult stays lasting at least 24 hours were eligible [@ref_b].",
            # Near-duplicate adjacent sentence with minor wording/connector variation
            "Eligible stays were linked deterministically to baseline ward measurements. "
            "In addition, eligible stays were linked deterministically to baseline ward measurements in this study.",
            "",
            "## Results",
            "",
            "### Primary association",
            # CRITICAL SAFETY: Different numbers -> BOTH MUST SURVIVE!
            "The high-risk stratum had 42 synthetic events {evidence:s1}. "
            "The high-risk stratum had 58 synthetic events {evidence:s2}.",
            # CRITICAL SAFETY: Different claim tokens -> BOTH MUST SURVIVE!
            "Model sensitivity yielded an adjusted odds ratio of 1.35 {claim:s1.primary}. "
            "Model sensitivity yielded an adjusted odds ratio of 1.35 {claim:s2.secondary}.",
            # CRITICAL SAFETY: Same number, different group/subject -> BOTH MUST SURVIVE!
            "Group alpha included 120 stays {evidence:s1}. "
            "Group beta included 120 stays {evidence:s1}.",
            "",
            "## Limitations",
            "",
            "- Residual confounding cannot be excluded in an observational study.",
            "- Residual confounding cannot be excluded in an observational study [@ref_a].",
            "- Because this is an observational study, residual confounding cannot be excluded.",
            "- Single-database design limits external generalizability.",
            "- The single-database design limits external generalisability [@ref_b].",
            "- Measurement timing varied across clinical units.",
            "",
        ]
    )

    deduped, actions = deduplicate_repeated_sentences(scaffold, ops=_SENTENCE_EDITING)
    assert actions

    # Short cohort-definition repeat with same number + differing citation token -> deduplicated to 1
    assert deduped.count("at least 24 hours were eligible") == 1
    # Near-duplicate adjacent sentence -> deduplicated to 1
    assert deduped.count("linked deterministically to baseline ward measurements") == 1
    # Limitations repeated exact + citation-variant + near-duplicate items -> deduplicated to 1 each
    assert deduped.lower().count("residual confounding cannot be excluded") == 1
    assert len(re.findall(r"external generali[sz]ability", deduped, flags=re.I)) == 1
    # Distinct limitation item survives
    assert "Measurement timing varied across clinical units." in deduped

    # CRITICAL SAFETY INVARIANTS: different numbers, different claims, different groups ALL SURVIVE!
    assert "42 synthetic events" in deduped
    assert "58 synthetic events" in deduped
    assert "{claim:s1.primary}" in deduped
    assert "{claim:s2.secondary}" in deduped
    assert "Group alpha included 120 stays" in deduped
    assert "Group beta included 120 stays" in deduped


# ---------------------------------------------------------------------------
# 6. Writer requirement lists include attrition, baseline summaries, diagnostics
# ---------------------------------------------------------------------------


def test_u33_writer_requirement_lists_require_attrition_baseline_and_diagnostics() -> None:
    plan = AnalysisPlan(
        research_question="Evaluate index score and synthetic event.",
        analysis_type="association",
        steps=[
            AnalysisStep(
                step_id="01_primary",
                intent="Primary association model.",
                planned_analysis_role="primary",
                expected_outputs=["table:primary_results"],
                inputs=["index_score", "synthetic_event"],
            ),
            AnalysisStep(
                step_id="02_sensitivity",
                intent="Sensitivity analyses.",
                planned_analysis_role="sensitivity",
                expected_outputs=["table:robustness_matrix"],
                inputs=["index_score", "synthetic_event"],
            ),
        ],
    )
    plan_instruction = result_section_instruction(plan).lower()
    results_spec = next(spec for spec in MANUSCRIPT_SECTION_SPECS if spec.key == "results")
    default_instruction = results_spec.instruction.lower()

    for text in (plan_instruction, default_instruction):
        assert "attrition" in text
        assert "baseline" in text
        assert "diagnostic" in text or "nonlinearity" in text
