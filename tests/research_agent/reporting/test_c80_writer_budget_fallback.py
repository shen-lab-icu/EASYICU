"""Provider-budget fallback must deliver the verified parts of the manuscript."""

import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.authority.provider_budget import ProviderCallBudgetExhausted
from easyicu.research_agent.planning.outcome_requirements import OUTCOME_REQUIREMENTS_FACT
from easyicu.research_agent.planning.scientific_review import PlanScientificFinding, PlanScientificReview
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.manuscript_draft_delivery import (
    ManuscriptIntegrityError,
    is_delivered_with_open_items,
    readiness_editorial_draft_state,
)
from easyicu.research_agent.reporting.plan_review_limitations import PLAN_REVIEW_LIMITATION_SENTENCES
from easyicu.research_agent.reporting.writer_stop import current_writer_stop
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, ResearchContext


@pytest.fixture
def run(tmp_path, monkeypatch):
    evidence = EvidenceStore(tmp_path, enforcement_mode="strict")
    context = ResearchContext.model_validate({
        "research_question": "Does the synthetic exposure relate to recovery?",
        "cohort": {"cohort_name": "synthetic_ward", "database": "miiv", "n_stays": 240},
        "primary_exposure": "exposure_band",
        "target_outcome": "recovered",
        "variables": [
            {"name": "exposure_band", "dtype": "str", "description": "exposure band"},
            {"name": "recovered", "dtype": "bool", "description": "recovery"},
            {"name": "recovery_time", "dtype": "float", "description": "recovery time"},
        ],
    })
    plan = AnalysisPlan(
        research_question=context.research_question, analysis_type="association_study",
        display_labels={"exposure_band": "exposure band", "recovered": "recovery", "recovery_time": "recovery time"},
        steps=[
            AnalysisStep(
                step_id="primary", intent="Estimate the association.", planned_analysis_role="primary",
                scientific_action_id="association.adjusted_regression", expected_outputs=["table:association_summary"],
            ),
            AnalysisStep(
                step_id="ordered", intent="Describe recovery across exposure bands.",
                method="ordinal_stratified_descriptive_analysis", scientific_action_id="association.ordinal_trend",
                planned_analysis_role="secondary", expected_outputs=["table:ordinal_trend"],
                inputs=["exposure_band", "recovered", "recovery_time"],
            ),
        ],
    )
    for name, obj, producer in (("analysis_plan", plan, "planner"), ("research_context", context, "pipeline")):
        evidence.register_json(
            kind="log", description="Synthetic run input", payload=obj.model_dump(mode="json"),
            filename=f"{name}.json", evidence_id=name, producer=producer, generation_mode="system",
        )
    records = []

    def register_result(step, summary):
        source = evidence.register_json(
            kind="statistic", description="Synthetic analysis summary", payload=summary,
            filename=f"{step}.json", evidence_id=f"{step}_summary", produced_by_step=step,
            generation_mode="deterministic_standard",
        )
        evidence.register_step_summary_numerics(step_id=step, evidence_id=source.evidence_id, summary=summary)
        records.append({
            "step_id": step, "status": "ok", "generation_mode": "deterministic_standard",
            "step_summary": summary, "step_summary_evidence_id": source.evidence_id,
            "evidence_ids": [source.evidence_id],
        })
        return source

    register_result("primary", {
        "interpretation_class": "adjusted_association", "effect_scale": "odds_ratio",
        "primary_estimate": 1.34, "odds_ratio": 1.34, "ci_lower": 1.12, "ci_upper": 1.60,
        "primary_estimate_interval": [1.12, 1.60], "analysis_role": "primary",
        "analysis_set": "complete_case", "exposure": "exposure_band", "outcome": "recovered",
        "adjustment_covariates": ["exposure_band"],
    })
    monkeypatch.setattr(write_phase, "_rehydrate_step_numeric_authority", lambda **_: None)
    monkeypatch.setattr(write_phase, "_ensure_unsigned_novelty_positioning_packet", lambda **_: None)
    monkeypatch.setattr(write_phase, "_build_and_register_writer_evidence_digest", lambda *a, **k: "")
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer, "authoritative_writer_records",
        lambda self, records, **kwargs: records,
    )
    pipeline = SimpleNamespace(
        _enable_nature_writing_skill=False, _user_extension_activation=SimpleNamespace(writing_advisory=""),
        _writer_digest_widened=False, _evidence_enforcement_mode=evidence.enforcement_mode,
    )
    findings = []
    provider = ScriptedMockLLMClient([
        ProviderCallBudgetExhausted(category="writer", used=2, limit=2),
    ], repeat_last=True)

    def bind():
        draft, binding = write_phase._draft_bind_and_repair_manuscript(
            pipeline, context=context, agent_context=context, evidence=evidence, findings=findings,
            literature=None, per_step_records=records, plan_result=SimpleNamespace(resume_state=None),
            execute_result=SimpleNamespace(plan=plan), critic=None, role_resolver=lambda _: provider,
            prompt_version="test", runtime_state=SimpleNamespace(semantics=None), run_dir=tmp_path,
            run_id="synthetic", run_language="en", writer_probe_mode=False, writer_probe_failed_steps=(),
            emit_progress=lambda *a, **k: None,
        )
        return binding

    return SimpleNamespace(evidence=evidence, register_result=register_result, bind=bind, findings=findings)


def _register_review(evidence, *, limitations=(), facts=None):
    review = PlanScientificReview(
        status="analysis_only", approval_allowed=True, top_journal_candidate=False, score=70,
        dimension_scores={}, context_sha256="a" * 64, plan_sha256="b" * 64,
        literature_sha256="c" * 64, figure_strategy_sha256="d" * 64,
        generated_at="2026-10-09T00:00:00Z", facts=facts or {},
        findings=[
            PlanScientificFinding(
                code=code, severity="major", dimension="icu_clinical_design",
                message="A synthetic limitation.", remediation="Revise the study.",
                remediation_route="study_authority_change",
            )
            for code in limitations
        ],
    )
    return evidence.register_json(
        kind="log", description="Synthetic approved review", payload=review.model_dump(mode="json"),
        filename="scientific_plan_review.json", evidence_id="scientific_plan_review",
        producer="plan_scientific_review", generation_mode="deterministic_skill",
    )


def test_budget_fallback_delivers_reviewed_scope_with_editorial_items(tmp_path, run):
    limitation = "POPULATION_CRITERION_NOT_APPLIED"
    _register_review(run.evidence, limitations=[limitation])
    binding = run.bind()

    assert is_delivered_with_open_items(tmp_path, binding.bound)
    assert PLAN_REVIEW_LIMITATION_SENTENCES[limitation] in binding.bound
    assert "### Statistical analysis\n\nThe registered" in binding.bound
    # C145: keywords come from the registered exposure/outcome reader labels,
    # never left as a researcher placeholder when those labels exist.
    assert "**Keywords:** exposure band, recovery" in binding.bound
    assert "**Keywords:** [to be completed by the researcher:" not in binding.bound
    assert "Funding information requires author verification before submission." in binding.bound
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text())
    assert receipt["delivered_with_open_items"]["manuscript_outcome"] == "draft_with_open_items"
    axes = readiness_editorial_draft_state(
        run_dir=tmp_path, manuscript_text=binding.bound, active_findings=run.findings,
        execution_complete=True, analysis_validated=True, numeric_verified=True, manuscript_ready=False,
        plan_truncated=False, manuscript_generated=True, missing_evidence_count=0,
        stop_after_analysis=False, writer_probe_mode=False, force_diagnostic_only=False,
    )
    assert axes["manuscript_draft_with_open_items"]
    failure = current_writer_stop(run.findings)
    assert failure["provider_outcome"] == "provider_budget"
    items = {(item["code"], item["section"]) for item in axes["manuscript_open_editorial_items"]}
    assert {
        ("writer_provider_failed", "Manuscript"),
        ("MANUSCRIPT_SECTION_MISSING", "Data and code availability"),
        ("MANUSCRIPT_SECTION_MISSING", "Ethics approval"),
        ("MANUSCRIPT_SECTION_MISSING", "Funding"),
        ("MANUSCRIPT_SECTION_MISSING", "Conflicts of interest"),
        ("MANUSCRIPT_SECTION_EMPTY", "Discussion"),
    } <= items
    assert ("MANUSCRIPT_KEYWORDS_MISSING", "Title") not in items
    assert {"Cohort characteristics", "Secondary analyses"} <= {
        item.get("slot") for item in axes["manuscript_open_editorial_items"]
        if item["code"] == "MANUSCRIPT_SUBSECTION_MISSING_OR_EMPTY" and item["section"] == "Results"
    }


def test_budget_fallback_places_verified_ordered_secondary_outcome(tmp_path, run):
    _register_review(run.evidence, facts={
        OUTCOME_REQUIREMENTS_FACT: [{
            "concept": "recovery_time", "label": "recovery time", "aliases": ["recovery time"],
            "owner_step_ids": ["ordered"],
        }],
    })
    source = run.register_result("ordered", {
        "status": "ok", "analysis_role": "secondary", "interpretation_class": "ordered_stratified_secondary",
        "ordered_stratified_contract": {
            "execution_owner": "ordered_stratified_executor_v1", "ordered_exposure_column": "exposure_band",
            "continuous_outcome_column": "recovery_time", "ordered_levels": ["low", "middle", "high"],
        },
        "reportable_secondary_results": {
            "schema_version": "easyicu.ordered_stratified_reporting/2", "analysis_role": "secondary",
            "interpretation_ceiling": "secondary_association_not_causal",
            "ordered_exposure": "exposure_band", "continuous_outcome": "recovery_time",
            "ordered_levels": ["low", "middle", "high"],
            "continuous_level_summaries": [
                {"level": "low", "n": 60, "median": 5.31, "q25": 3.27, "q75": 6.76},
                {"level": "middle", "n": 80, "median": 7.89, "q25": 6.48, "q75": 9.17},
                {"level": "high", "n": 100, "median": 9.51, "q25": 8.18, "q75": 12.24},
            ],
        },
    })

    binding = run.bind()

    assert not binding.question_coverage_findings
    assert is_delivered_with_open_items(tmp_path, binding.bound)
    result = binding.bound.split("### Secondary analyses", 1)[1].split("## Discussion", 1)[0]
    assert "Median recovery time" in result
    assert source.relative_path in result
    assert any(
        claim.evidence_id == source.evidence_id
        and claim.source_field.startswith("reportable_secondary_results.continuous_level_summaries[")
        for claim in binding.numeric_binding_map.values()
    )


def test_budget_fallback_blocks_even_when_editorial_items_can_be_filled(tmp_path, run):
    source = _register_review(run.evidence, limitations=["POPULATION_CRITERION_NOT_APPLIED"])
    review = tmp_path / source.relative_path
    review.write_text(review.read_text() + " ", encoding="utf-8")

    with pytest.raises(ManuscriptIntegrityError, match="MANUSCRIPT_UNVERIFIED_EVIDENCE"):
        run.bind()

    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text())
    assert receipt["integrity_stop"]["reason_codes"] == ["MANUSCRIPT_UNVERIFIED_EVIDENCE"]
    assert "delivered_with_open_items" not in receipt
    assert not (tmp_path / "manuscript_reader.md").exists()
