"""Synthetic regression tests for U14 descriptive manuscript audit and repair."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any

import pytest

from easyicu.research_agent.agents.reporting import WriterAgent
from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementError,
    EvidenceEnforcementMode,
    EvidenceStore,
)
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.descriptive_report_facts import (
    compile_primary_counts_only_report_facts,
    insert_question_fact_tokens,
    place_descriptive_report_facts,
    render_descriptive_report_claims,
    take_question_fact_tokens,
    writer_question_coverage,
)
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.manuscript_quality import audit_manuscript_quality
from easyicu.research_agent.reporting.manuscript_sections import (
    completed_section_repair_candidate,
)
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ConceptDescriptor,
    CritiqueReport,
    ResearchContext,
)
from tests.support.manuscript_delivery import synthetic_context_literature


LABELS = {
    "biomarker_x=0": "Low biomarker X",
    "biomarker_x=1": "Elevated biomarker X",
    "ward_transfer": "ward transfer",
}


def _context() -> ResearchContext:
    return ResearchContext(
        research_question="Describe biomarker X strata and ward transfer among synthetic ICU stays.",
        cohort=CohortDescriptor(
            database="miiv",
            cohort_name="synthetic_adult_icu",
            n_stays=180,
            provenance={"analysis_unit": "icu_stay"},
        ),
        primary_exposure="biomarker_x",
        target_outcome="ward_transfer",
        variables=[
            ConceptDescriptor(name="biomarker_x", role="lab", dtype="int64", description="Synthetic biomarker X"),
            ConceptDescriptor(name="ward_transfer", role="outcome", dtype="int64", description="Synthetic ward transfer"),
        ],
    )


def _clustered_distribution_summary(*, role: str = "primary", cohort_input: str = "artifact:analysis_cohort") -> dict[str, Any]:
    return {
        "status": "ok",
        "analysis_status": "ok",
        "analysis_family": "descriptive_epidemiology",
        "analysis_role": role,
        "analysis_set": "bound_typed_cohort",
        "typed_cohort_input": cohort_input,
        "interpretation_class": "exposure_outcome_distribution",
        "interpretation_ceiling": "descriptive_unadjusted_not_causal",
        "adjusted_effect": None,
        "exposure": "biomarker_x",
        "outcome": "ward_transfer",
        "cohort_n": 180,
        "interval_method": "patient_cluster_robust_wald",
        "effective_interval_method": "patient_cluster_robust_wald",
        "confidence_level": 0.95,
        "descriptive_estimates": {
            "schema_version": "easyicu.exposure_outcome_descriptive_estimates/1",
            "analysis_role": role,
            "analysis_set": "bound_typed_cohort",
            "interpretation_ceiling": "descriptive_unadjusted_not_causal",
            "dependence": {
                "schema_version": "easyicu.planned_dependence/1",
                "variance_estimator": "cluster_robust",
                "cluster_unit": "patient",
                "group_source": "synthetic_stay_id",
                "group_derivation": "prefix_before_delimiter",
                "delimiter": ":s",
            },
            "exposure_prevalence": [
                {
                    "level_index": 0,
                    "level": 0,
                    "n": 100,
                    "denominator": 180,
                    "estimate_pct": 100.0 * 100 / 180,
                    "standard_error_pct": 3.7,
                    "ci_low_pct": 48.3,
                    "ci_high_pct": 62.8,
                    "confidence_level": 0.95,
                    "interval_method": "patient_cluster_robust_wald",
                    "covariance": "cluster_robust",
                    "cluster_count": 150,
                },
                {
                    "level_index": 1,
                    "level": 1,
                    "n": 80,
                    "denominator": 180,
                    "estimate_pct": 100.0 * 80 / 180,
                    "standard_error_pct": 3.7,
                    "ci_low_pct": 37.2,
                    "ci_high_pct": 51.7,
                    "confidence_level": 0.95,
                    "interval_method": "patient_cluster_robust_wald",
                    "covariance": "cluster_robust",
                    "cluster_count": 150,
                },
            ],
            "outcome_absolute_risks": [
                {
                    "level_index": 0,
                    "level": 0,
                    "events": 12,
                    "denominator": 100,
                    "estimate_pct": 12.0,
                    "standard_error_pct": 3.2,
                    "ci_low_pct": 5.728115,
                    "ci_high_pct": 18.271885,
                    "confidence_level": 0.95,
                    "interval_method": "patient_cluster_robust_wald",
                    "covariance": "cluster_robust",
                    "cluster_count": 85,
                },
                {
                    "level_index": 1,
                    "level": 1,
                    "events": 24,
                    "denominator": 80,
                    "estimate_pct": 30.0,
                    "standard_error_pct": 5.1,
                    "ci_low_pct": 20.004184,
                    "ci_high_pct": 39.995816,
                    "confidence_level": 0.95,
                    "interval_method": "patient_cluster_robust_wald",
                    "covariance": "cluster_robust",
                    "cluster_count": 70,
                },
            ],
        },
    }


def _distribution_step(step_id: str = "exposure_occurrence", role: str = "primary") -> AnalysisStep:
    return AnalysisStep(
        step_id=step_id,
        intent="Describe biomarker X distribution and observed ward transfer.",
        method="descriptive",
        planned_analysis_role=role,
        inputs=["artifact:analysis_cohort", "biomarker_x", "ward_transfer"],
        expected_outputs=["table:exposure_outcome_distribution"],
        exposure_outcome_distribution_spec={
            "schema_version": "easyicu.exposure_outcome_distribution/2",
            "exposure": "biomarker_x",
            "exposure_levels": [0, 1],
            "outcome": "ward_transfer",
            "outcome_levels": [0, 1],
            "outcome_positive_value": 1,
            "level_match_policy": "exact_typed",
            "denominator_policy": "all_declared_rows",
            "missing_outcome_policy": "fail_closed",
            "interval_method": "wilson",
            "confidence_level": 0.95,
        },
    )


def _descriptive_plan(step: AnalysisStep | None = None) -> AnalysisPlan:
    occ_step = step or _distribution_step()
    steps = [
        AnalysisStep(
            step_id="cohort_accounting",
            intent="Account for eligible ICU stays.",
            method="cohort_accounting",
            inputs=[],
            expected_outputs=["artifact:analysis_cohort", "table:cohort_flow"],
        ),
        occ_step,
    ]
    return AnalysisPlan(
        research_question=_context().research_question,
        analysis_type="descriptive_epidemiology",
        display_labels=LABELS,
        steps=steps,
    )


def _section(text: str, name: str) -> str:
    match = re.search(rf"(?ms)^## {re.escape(name)}\s*\n(.*?)(?=^## |\Z)", text)
    assert match is not None
    return match.group(1).strip()


def _subsection(text: str, name: str) -> str:
    results = _section(text, "Results")
    match = re.search(rf"(?ms)^### {re.escape(name)}\s*\n(.*?)(?=^### |\Z)", results)
    assert match is not None
    return match.group(1).strip()


def _build_draft(
    claims: list[Any], *, extra_descriptive_sentence: str = "", omitted_result_claim=None,
) -> str:
    tokens = "\n\n".join(claim.placeholder for claim in claims if claim != omitted_result_claim)
    extra = f"{extra_descriptive_sentence}\n\n" if extra_descriptive_sentence else ""
    return (
        "# Biomarker X Distribution and Ward Transfer in Synthetic ICU Stays\n\n"
        "**Keywords:** biomarker X; ward transfer; descriptive epidemiology\n\n"
        "## Abstract\n\n"
        "**Background:** Describing biomarker X strata clarifies ICU clinical observation.\n\n"
        "**Methods:** This retrospective descriptive study examined synthetic ICU stays without adjustment covariates {evidence:cohort_sum}.\n\n"
        "**Results:** The analysis cohort included a total of 180 ICU stays {evidence:cohort_sum}.\n\n"
        f"**Conclusions:**\n\n{claims[-1].placeholder}\n\n"
        "## Introduction\n\n"
        "Characterizing biomarker X strata and ward transfer informs routine clinical observation [@synth_context].\n\n"
        "## Methods\n\n"
        "### Study design and cohort\n"
        "Adult ICU stays from the synthetic archive were retained [@synth_context] {evidence:cohort_sum}.\n\n"
        "### Variables\n"
        "Biomarker X was represented as a closed two-level exposure and ward transfer as a binary outcome {evidence:occ_sum}.\n\n"
        "### Statistical analysis\n"
        "No adjustment covariates were included in this descriptive study {evidence:occ_sum}.\n\n"
        "### Software and reproducibility\n"
        "Analyses used registered software artifacts {evidence:occ_sum}.\n\n"
        "## Results\n\n"
        "### Cohort characteristics\n"
        "The analysis cohort comprised 180 ICU stays {evidence:cohort_sum}.\n\n"
        "### Descriptive results\n"
        f"{extra}{tokens}\n\n"
        "## Discussion\n\n"
        "Clinical observation of biomarker X strata provides descriptive context for synthetic ICU cohorts [@synth_context].\n\n"
        "## Limitations\n\n"
        "This single-archive descriptive design does not evaluate causal mechanisms [@synth_context].\n\n"
        "## Conclusion\n\n"
        f"{claims[-1].placeholder}\n\n"
        "## Data and code availability\n\n"
        "Artifacts are recorded in the run manifest.\n\n"
        "## Funding\n\n"
        "No external funding.\n\n"
        "## Ethics approval\n\n"
        "Synthetic non-human fixture data.\n\n"
        "## Conflicts of interest\n\n"
        "None declared.\n\n"
        "## Supplementary artifact release\n\n"
        "No supplementary artifacts were released.\n"
    )


def _setup_clustered_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    cohort_summary = {"status": "ok", "analyzed_n": 180, "cohort_n": 180}
    occ_summary = _clustered_distribution_summary()
    store.register_json(
        kind="statistic",
        description="Synthetic cohort accounting summary",
        payload=cohort_summary,
        filename="cohort_sum.json",
        evidence_id="cohort_sum",
        produced_by_step="cohort_accounting",
        generation_mode="deterministic_standard",
    )
    store.register_step_summary_numerics(
        step_id="cohort_accounting",
        evidence_id="cohort_sum",
        summary=cohort_summary,
    )
    store.register_json(
        kind="statistic",
        description="Synthetic exposure occurrence summary",
        payload=occ_summary,
        filename="occ_sum.json",
        evidence_id="occ_sum",
        produced_by_step="exposure_occurrence",
        generation_mode="deterministic_standard",
    )
    store.register_step_summary_numerics(
        step_id="exposure_occurrence",
        evidence_id="occ_sum",
        summary=occ_summary,
    )
    store.register_step_summary_scientific_claims(
        step_id="exposure_occurrence",
        evidence_id="occ_sum",
        summary=occ_summary,
    )
    records = [
        {
            "step_id": "cohort_accounting",
            "status": "ok",
            "step_summary": cohort_summary,
            "step_summary_evidence_id": "cohort_sum",
            "evidence_ids": ["cohort_sum"],
        },
        {
            "step_id": "exposure_occurrence",
            "status": "ok",
            "step_summary": occ_summary,
            "step_summary_evidence_id": "occ_sum",
            "evidence_ids": ["occ_sum"],
        },
    ]
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer,
        "authoritative_writer_records",
        lambda self, recs, **kwargs: recs,
    )
    monkeypatch.setattr(write_phase, "_persist_reader_artifacts", lambda **kwargs: None)
    return store, records, _context(), _descriptive_plan()


def test_host_question_repair_preserves_unmodified_shared_count_across_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, records, context, plan = _setup_clustered_run(tmp_path, monkeypatch)
    claims = store.scientific_claims()
    # Unmodified sibling sentence in Descriptive results cites both cohort_sum and occ_sum
    # with a shared count. The missing registered outcome claim must be inserted without
    # changing the sibling sentence or its cited sources.
    shared_count_sentence = (
        "The analysis cohort included 180 ICU stays "
        "{evidence:cohort_sum} {evidence:occ_sum}."
    )
    missing_claim = claims[0]
    initial = _build_draft(
        claims,
        omitted_result_claim=missing_claim,
        extra_descriptive_sentence=shared_count_sentence,
    )
    store.enforce_evidence_bound_scaffold(initial, per_step_records=records)

    client = ScriptedMockLLMClient([], repeat_last=True)
    writer = WriterAgent(client)

    def draft(*_args, section_repair, **_kwargs):
        scaffold = initial
        if section_repair:
            # Writer omits the outcome-claim placeholder so host fallback must close it.
            client.responses.append("## Results\n\n" + _section(initial, "Results"))
            try:
                scaffold, _ = writer.repair_sections(
                    section_repair[0],
                    section_errors=section_repair[1],
                    context=context,
                    evidence_ids=("cohort_sum", "occ_sum"),
                    analysis_plan=plan,
                )
            except Exception as exc:
                candidate = completed_section_repair_candidate(
                    exc, expected_section_keys=tuple(section_repair[1]),
                )
                if candidate is None:
                    raise
                scaffold = candidate[0]
        return write_phase._DraftStageResult((), ("cohort_sum", "occ_sum"), None, None, scaffold)

    monkeypatch.setattr(write_phase, "_draft_manuscript", draft)
    findings = []
    critique_pass = CritiqueReport(reviewer="scripted", status="pass")
    repaired_draft, binding = write_phase._draft_bind_and_repair_manuscript(
        SimpleNamespace(_evidence_enforcement_mode=EvidenceEnforcementMode.STRICT),
        context=context,
        agent_context=context,
        evidence=store,
        findings=findings,
        literature=synthetic_context_literature(context.research_question),
        per_step_records=records,
        plan_result=SimpleNamespace(resume_state=None),
        execute_result=SimpleNamespace(plan=plan),
        critic=SimpleNamespace(review_manuscript=lambda **_: critique_pass),
        role_resolver=None,
        prompt_version="test",
        runtime_state=None,
        run_dir=tmp_path,
        run_id="synth",
        run_language="en",
        writer_probe_mode=False,
        writer_probe_failed_steps=(),
        emit_progress=lambda *_args, **_kwargs: None,
    )

    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text())
    assert receipt["status"] == "pass"
    assert receipt["host_fallback"]["status"] == "pass"
    assert binding.question_coverage_findings == ()
    assert not binding.untraced_numerics
    assert "55.56%" in binding.bound and "44.44%" in binding.bound
    repaired_results = _section(repaired_draft.scaffold, "Results")
    assert missing_claim.placeholder in repaired_results
    assert shared_count_sentence in repaired_results


def test_repair_recovers_when_writer_echoes_audit_value_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, records, context, plan = _setup_clustered_run(tmp_path, monkeypatch)
    claims = store.scientific_claims()
    missing_claim = claims[0]
    initial = _build_draft(claims, omitted_result_claim=missing_claim)
    store.enforce_evidence_bound_scaffold(initial, per_step_records=records)

    client = ScriptedMockLLMClient([], repeat_last=True)
    writer = WriterAgent(client)
    attempt_index = 0

    def draft(*_args, section_repair, **_kwargs):
        nonlocal attempt_index
        if section_repair is None:
            return write_phase._DraftStageResult((), ("cohort_sum", "occ_sum"), None, None, initial)
        attempt_index += 1
        feedback = " ".join(section_repair[1]["results"])
        token = missing_claim.placeholder
        assert token in feedback
        if attempt_index == 1:
            # Simulate an LLM echoing an {audit_value:...} diagnostic marker from the masked host fact.
            bad_response = "## Results\n\n" + _section(initial, "Results").replace(
                "### Descriptive results",
                "### Descriptive results\n\nOf the {audit_value:va} ICU stays, biomarker X was summarized {evidence:occ_sum}.",
            )
            client.responses.append(bad_response)
        else:
            good_response = "## Results\n\n" + _section(initial, "Results").replace(
                "### Descriptive results",
                f"### Descriptive results\n\n{token}",
            )
            client.responses.append(good_response)
        try:
            scaffold, _ = writer.repair_sections(
                section_repair[0],
                section_errors=section_repair[1],
                context=context,
                evidence_ids=("cohort_sum", "occ_sum"),
                analysis_plan=plan,
            )
        except Exception as exc:
            candidate = completed_section_repair_candidate(
                exc, expected_section_keys=tuple(section_repair[1]),
            )
            if candidate is None:
                raise
            scaffold = candidate[0]
        return write_phase._DraftStageResult((), ("cohort_sum", "occ_sum"), None, None, scaffold)

    monkeypatch.setattr(write_phase, "_draft_manuscript", draft)
    findings = []
    critique_pass = CritiqueReport(reviewer="scripted", status="pass")
    repaired_draft, binding = write_phase._draft_bind_and_repair_manuscript(
        SimpleNamespace(_evidence_enforcement_mode=EvidenceEnforcementMode.STRICT),
        context=context,
        agent_context=context,
        evidence=store,
        findings=findings,
        literature=synthetic_context_literature(context.research_question),
        per_step_records=records,
        plan_result=SimpleNamespace(resume_state=None),
        execute_result=SimpleNamespace(plan=plan),
        critic=SimpleNamespace(review_manuscript=lambda **_: critique_pass),
        role_resolver=None,
        prompt_version="test",
        runtime_state=None,
        run_dir=tmp_path,
        run_id="synth",
        run_language="en",
        writer_probe_mode=False,
        writer_probe_failed_steps=(),
        emit_progress=lambda *_args, **_kwargs: None,
    )

    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text())
    assert attempt_index == 2
    assert receipt["status"] == "pass"
    assert receipt["attempts"][0]["status"] == "rejected"
    assert {item["code"] for item in receipt["attempts"][0]["findings"]} == {
        "MANUSCRIPT_REPAIR_AUTHORITY_CHANGED",
    }
    assert receipt["attempts"][1]["status"] == "pass"
    assert binding.question_coverage_findings == ()
    assert "55.56%" in binding.bound
    assert missing_claim.placeholder in _section(repaired_draft.scaffold, "Results")


def test_study_population_and_secondary_exposure_occurrence_close_question_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer,
        "authoritative_writer_records",
        lambda self, recs, **kwargs: recs,
    )
    context = _context()

    # Case A: secondary exposure_occurrence on cohort:study_population (STUDY_POPULATION_PRODUCTS).
    study_store = EvidenceStore(tmp_path / "study_pop", enforcement_mode=EvidenceEnforcementMode.STRICT)
    study_summary = _clustered_distribution_summary(
        role="secondary", cohort_input="cohort:study_population",
    )
    study_store.register_json(
        kind="statistic",
        description="Synthetic study-population exposure occurrence",
        payload=study_summary,
        filename="study_occ.json",
        evidence_id="study_occ_sum",
        produced_by_step="exposure_occurrence",
        generation_mode="deterministic_standard",
    )
    study_store.register_step_summary_numerics(
        step_id="exposure_occurrence", evidence_id="study_occ_sum", summary=study_summary,
    )
    study_store.register_step_summary_scientific_claims(
        step_id="exposure_occurrence", evidence_id="study_occ_sum", summary=study_summary,
    )
    study_records = [
        {
            "step_id": "exposure_occurrence",
            "status": "ok",
            "step_summary": study_summary,
            "step_summary_evidence_id": "study_occ_sum",
            "evidence_ids": ["study_occ_sum"],
        }
    ]
    study_plan = _descriptive_plan(_distribution_step(role="secondary"))
    study_facts = compile_primary_counts_only_report_facts(
        study_records,
        evidence=study_store,
        reader_display_labels=LABELS,
        context=context,
        plan=study_plan,
        include_repair_facts=True,
    )
    study_claims = study_store.scientific_claims()
    study_draft = _build_draft(study_claims).replace("occ_sum", "study_occ_sum").replace(
        "cohort_sum", "study_occ_sum",
    )
    placed_study = render_descriptive_report_claims(study_draft, study_facts)
    # Study-population occurrence stays in Cohort characteristics AND satisfies coverage.
    assert "In the study cohort, 100 of 180 ICU stays" in _subsection(placed_study, "Cohort characteristics")
    assert "In the study cohort," not in _subsection(placed_study, "Descriptive results")
    bound_study = study_store.bind_manuscript(placed_study, per_step_records=study_records, reader_labels=LABELS)
    bound_study, _, untraced_study = bind_numeric_values(
        bound_study,
        evidence=study_store,
        enforcement_mode=EvidenceEnforcementMode.STRICT,
        per_step_records=study_records,
    )
    assert not untraced_study
    assert writer_question_coverage(
        bound_study,
        plan=study_plan,
        facts=study_facts,
        evidence=study_store,
        claims=study_claims,
        claim_labels=LABELS,
    ) == []

    # Case B: secondary exposure_occurrence on artifact:analysis_cohort.
    sec_store = EvidenceStore(tmp_path / "secondary", enforcement_mode=EvidenceEnforcementMode.STRICT)
    sec_summary = _clustered_distribution_summary(
        role="secondary", cohort_input="artifact:analysis_cohort",
    )
    sec_store.register_json(
        kind="statistic",
        description="Synthetic secondary analysis-cohort exposure occurrence",
        payload=sec_summary,
        filename="sec_occ.json",
        evidence_id="sec_occ_sum",
        produced_by_step="exposure_occurrence",
        generation_mode="deterministic_standard",
    )
    sec_store.register_step_summary_numerics(
        step_id="exposure_occurrence", evidence_id="sec_occ_sum", summary=sec_summary,
    )
    sec_store.register_step_summary_scientific_claims(
        step_id="exposure_occurrence", evidence_id="sec_occ_sum", summary=sec_summary,
    )
    sec_records = [
        {
            "step_id": "exposure_occurrence",
            "status": "ok",
            "step_summary": sec_summary,
            "step_summary_evidence_id": "sec_occ_sum",
            "evidence_ids": ["sec_occ_sum"],
        }
    ]
    sec_plan = _descriptive_plan(_distribution_step(role="secondary"))
    sec_facts = compile_primary_counts_only_report_facts(
        sec_records,
        evidence=sec_store,
        reader_display_labels=LABELS,
        context=context,
        plan=sec_plan,
        include_repair_facts=True,
    )
    sec_claims = sec_store.scientific_claims()
    sec_draft = (
        _build_draft(sec_claims)
        .replace("occ_sum", "sec_occ_sum")
        .replace("cohort_sum", "sec_occ_sum")
        .replace(
            "## Discussion",
            "### Secondary analyses\nSecondary exposure strata were tabulated {evidence:sec_occ_sum}.\n\n## Discussion",
        )
    )
    initial_cov = writer_question_coverage(
        sec_draft,
        plan=sec_plan,
        facts=sec_facts,
        evidence=sec_store,
        claims=sec_claims,
        claim_labels=LABELS,
    )
    dist_finding = next(f for f in initial_cov if f.detail["outcome"] == "exposure_distribution")
    assert dist_finding.detail["repair_facts"], "secondary exposure_occurrence must emit repair_facts"
    assert dist_finding.detail["repair_facts"][0]["subsection"] == "Secondary analyses"

    repaired_sec, inserted = insert_question_fact_tokens(sec_draft, dist_finding.detail["repair_facts"])
    assert inserted
    taken_sec, selected_sec = take_question_fact_tokens(repaired_sec, sec_facts)
    placed_sec = render_descriptive_report_claims(
        place_descriptive_report_facts(taken_sec, selected_sec), sec_facts,
    )
    bound_sec = sec_store.bind_manuscript(placed_sec, per_step_records=sec_records, reader_labels=LABELS)
    bound_sec, _, untraced_sec = bind_numeric_values(
        bound_sec,
        evidence=sec_store,
        enforcement_mode=EvidenceEnforcementMode.STRICT,
        per_step_records=sec_records,
    )
    assert not untraced_sec
    assert writer_question_coverage(
        bound_sec,
        plan=sec_plan,
        facts=sec_facts,
        evidence=sec_store,
        claims=sec_claims,
        claim_labels=LABELS,
    ) == []


def test_descriptive_study_without_adjustment_raises_no_adjustment_set_conflict() -> None:
    base = (
        "# Biomarker X Strata and Ward Transfer\n\n"
        "**Keywords:** biomarker X; ward transfer\n\n"
        "## Abstract\n\n"
        "**Background:** Descriptive context.\n\n"
        "**Methods:** Retrospective descriptive study.\n\n"
        "**Results:** Observed ward transfer was 20.00%.\n\n"
        "**Conclusions:** Unadjusted ward transfer differed across biomarker X strata.\n\n"
        "## Introduction\n\n"
        "Biomarker X distribution is summarized here.\n\n"
        "## Methods\n\n"
        "### Study design and cohort\n"
        "Adult ICU stays were included.\n\n"
        "### Variables\n"
        "Biomarker X and ward transfer were measured.\n\n"
        "### Statistical analysis\n"
        "{methods_clause}\n\n"
        "### Software and reproducibility\n"
        "Deterministic outputs were recorded.\n\n"
        "## Results\n\n"
        "### Cohort characteristics\n"
        "The cohort comprised 180 ICU stays.\n\n"
        "### Descriptive results\n"
        "{results_clause}\n\n"
        "## Discussion\n\n"
        "Findings are descriptive only.\n\n"
        "## Limitations\n\n"
        "No confounding adjustment was undertaken.\n\n"
        "## Conclusion\n\n"
        "Observed unadjusted proportions are reported without causal inference.\n"
    )
    plan = _descriptive_plan()

    false_positive_pairs = [
        (
            "No adjustment covariates were included in this descriptive study.",
            "These proportions are unadjusted and cannot be interpreted after adjustment for confounders. "
            "Among stays with elevated biomarker X, ward transfer was 30.00%.",
        ),
        (
            "The adjustment set was empty because this was a descriptive study.",
            "Ward transfer was 30.00%, after adjustment for no covariates.",
        ),
        (
            "No model was adjusted for covariates.",
            "After adjustment for nothing, ward transfer was 20.00%.",
        ),
    ]
    for methods_clause, results_clause in false_positive_pairs:
        manuscript = base.format(methods_clause=methods_clause, results_clause=results_clause)
        # Must not raise MANUSCRIPT_ADJUSTMENT_SET_CONFLICT even without analysis_plan...
        audit_no_plan = audit_manuscript_quality(manuscript, require_administrative_sections=False)
        assert "MANUSCRIPT_ADJUSTMENT_SET_CONFLICT" not in {f.code for f in audit_no_plan.findings}
        # ...and must not raise it with the unadjusted descriptive AnalysisPlan either.
        audit_with_plan = audit_manuscript_quality(
            manuscript, analysis_plan=plan, require_administrative_sections=False,
        )
        assert "MANUSCRIPT_ADJUSTMENT_SET_CONFLICT" not in {f.code for f in audit_with_plan.findings}

    # Control: an association study with genuinely conflicting adjustment sets MUST still be caught.
    assoc_manuscript = base.format(
        methods_clause="The adjustment set comprised age and sex.",
        results_clause="After adjustment for age and severity, the odds ratio was 1.85.",
    )
    assoc_plan = AnalysisPlan(
        research_question="Estimate adjusted association between biomarker X and ward transfer.",
        analysis_type="association_study",
        steps=[],
    )
    assoc_audit = audit_manuscript_quality(
        assoc_manuscript, analysis_plan=assoc_plan, require_administrative_sections=False,
    )
    assert "MANUSCRIPT_ADJUSTMENT_SET_CONFLICT" in {f.code for f in assoc_audit.findings}
