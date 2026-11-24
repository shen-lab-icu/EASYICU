"""Exercise Writer prompt projection and registered manuscript delivery together."""

import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.literature import CitationRecord, LiteratureBundle, LiteratureScreeningDecision
from easyicu.research_agent.planning.method_literature import method_literature_citations
from easyicu.research_agent.providers.mocks import PatternScriptedMockLLMClient
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.manuscript_sections import manuscript_section_specs
from easyicu.research_agent.reporting.writer_stop import current_writer_stop
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, CritiqueReport, ResearchContext


def _run(tmp_path, monkeypatch, *, overflow, failure=False):
    context = ResearchContext.model_validate({
        "research_question": "Does the synthetic signal marker associate with transfer?",
        "cohort": {"cohort_name": "synthetic", "database": "miiv", "n_stays": 240},
        "primary_exposure": "signal_marker",
        "target_outcome": "ward_transfer",
        "variables": [
            {"name": "signal_marker", "dtype": "float", "description": "signal marker"},
            {"name": "ward_transfer", "dtype": "bool", "description": "ward transfer"},
        ],
    })
    plan = AnalysisPlan(
        research_question=context.research_question, analysis_type="association_study",
        display_labels={"signal_marker": "signal marker", "ward_transfer": "ward transfer"},
        steps=[AnalysisStep(
            step_id="primary", intent="Estimate the marker association.", planned_analysis_role="primary",
            scientific_action_id="association.adjusted_regression", expected_outputs=["table:association_summary"],
        )],
    )
    method = CitationRecord.model_validate(next(
        record for record in method_literature_citations() if record["key"] == "strobe_2007"
    ))
    papers = [
        CitationRecord(
            key=f"signal_study_{index}", year="2022", venue="Synthetic Methods Journal",
            title="Signal measurement | external validation" if index == 0 else
            f"Evaluation of signal measurement and transfer in a synthetic validation cohort {index}",
            relevance="A study of measuring signal stability in a distinct synthetic cohort. " * 6,
            bibliographic_notices=["Author correction: clarified the measurement procedure."] if index == 0 else [],
        )
        for index in range(14 if overflow in {"Methods", "Limitations"} else 1)
    ]
    literature = LiteratureBundle(
        research_question=context.research_question, citations=[*papers, method],
        screening_decisions=[
            LiteratureScreeningDecision(
                citation_key=paper.key, source="pubmed", disposition="include",
                evidence_role="direct_comparator" if i == 0 else "related_context",
                rationale="Synthetic source for the measurement setting.",
            )
            for i, paper in enumerate(papers)
        ],
    )
    evidence = EvidenceStore(tmp_path, enforcement_mode="strict")
    for key, obj, producer in (("analysis_plan", plan, "planner"), ("research_context", context, "pipeline")):
        evidence.register_json(
            kind="log", description="Registered synthetic input", payload=obj.model_dump(mode="json"),
            filename=f"{key}.json", evidence_id=key, producer=producer, generation_mode="system",
        )
    summary = {
        "interpretation_class": "adjusted_association", "effect_scale": "odds_ratio",
        "primary_estimate": 1.34, "odds_ratio": 1.34, "ci_lower": 1.12, "ci_upper": 1.60,
        "primary_estimate_interval": [1.12, 1.60], "analysis_role": "primary",
        "analysis_set": "complete_case", "exposure": "signal_marker", "outcome": "ward_transfer",
        "adjustment_covariates": ["signal_marker"],
    }
    evidence.register_json(
        kind="statistic", description="Synthetic estimate", payload=summary, filename="summary.json",
        evidence_id="summary", produced_by_step="primary", generation_mode="deterministic_standard",
    )
    evidence.register_step_summary_numerics(step_id="primary", evidence_id="summary", summary=summary)
    assert evidence.register_step_summary_scientific_claims(step_id="primary", evidence_id="summary", summary=summary)
    records = [{
        "step_id": "primary", "status": "ok", "generation_mode": "deterministic_standard",
        "step_summary": summary, "step_summary_evidence_id": "summary", "evidence_ids": ["summary"],
    }]
    digest = '## EXECUTED METHOD BOUNDARY\n- Adjusted association. {evidence:summary}\n'
    if overflow == "Introduction":
        digest += (
            "\n## Study metadata\n" + "- Recorded measurement classification.\n" * 410
            + "\n## secondary numbers (cite if relevant)\n- supplemental\n"
            + "".join(
                f"  stability.{i}=0.813 (canonical=0.813062342890{i:03}); cite={{evidence:summary}}\n"
                for i in range(100)
            )
        )

    monkeypatch.setattr(write_phase, "_rehydrate_step_numeric_authority", lambda **_: None)
    monkeypatch.setattr(write_phase, "_ensure_unsigned_novelty_positioning_packet", lambda **_: None)
    monkeypatch.setattr(write_phase, "_build_and_register_writer_evidence_digest", lambda *a, **k: digest)
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer, "authoritative_writer_records",
        lambda self, records, **kwargs: records,
    )

    comparison = "[@" + "; @".join(paper.key for paper in papers) + "]"
    intro_cite = comparison if overflow == "Methods" else "[@signal_study_0]"
    discussion_cite = comparison if overflow == "Limitations" else "[@signal_study_0]"
    result = "{claim:primary.primary_estimate}"
    responses = {
        "title": "# Signal measurement and transfer in an observational analysis of a synthetic ward archive\n\n"
                 "**Keywords:** signal, measurement, transfer, registration, association",
        "abstract": "## Abstract\n\n**Background:** Measurement protocols vary across settings.\n\n"
                    "**Methods:** The study examined a ward archive.\n\n"
                    "**Results:** The analysis used the registered model {evidence:summary}.\n\n"
                    "**Conclusions:** Transfer was the prespecified endpoint.",
        "introduction": "## Introduction\n\nMeasurement procedures can vary between wards " + intro_cite + ".\n\n"
                        "This study examined the relation between the marker and transfer.\n\n"
                        "The objective was to evaluate the signal in the available setting.",
        "methods": "## Methods\n\n### Study design and cohort\n"
                   "The reporting approach was informed by observational study guidance [@strobe_2007].\n\n"
                   "### Variables\nThe signal marker and ward transfer were the study variables.\n\n"
                   "### Statistical analysis\nThe registered model supplied the association estimate.\n\n"
                   "### Software and reproducibility\nThe executed analysis was registered.",
        "results": "## Results\n\nThe prespecified analysis examined the ward archive.\n\n" + result,
        "discussion": "## Discussion\n\nPrior signal measurement studies provide context " + discussion_cite + ".\n\n"
                      "The analysis used the recorded transfer endpoint.",
        "limitations": "## Limitations\n\nRecording procedures may differ across wards and over time "
                       "[@signal_study_0].",
        "conclusion": "## Conclusion\n\nIndependent validation is required.",
    }
    specs = manuscript_section_specs(plan)
    responses["results"] = "## Results\n\nThe prespecified analysis examined the ward archive.\n\n" + (
        "\n\n".join(
            f"### {heading}\n\n{result if i == 0 else 'The interpretation is limited to the study population.'}"
            for i, heading in enumerate(next(s for s in specs if s.key == "results").required_subsections)
        ) or result
    )
    provider = PatternScriptedMockLLMClient([
        (f"Write ONLY the **{spec.section_name}** section", [
            TimeoutError("Synthetic provider timeout") if failure and spec.section_name == overflow
            else responses[spec.key]
            for _ in range(6)
        ])
        for spec in specs
    ])
    pipeline = SimpleNamespace(
        _enable_nature_writing_skill=False, _user_extension_activation=SimpleNamespace(writing_advisory=""),
        _writer_digest_widened=False, _evidence_enforcement_mode=evidence.enforcement_mode,
    )
    findings = []
    draft, binding = write_phase._draft_bind_and_repair_manuscript(
        pipeline, context=context, agent_context=context, evidence=evidence, findings=findings,
        literature=literature, per_step_records=records, plan_result=SimpleNamespace(resume_state=None),
        execute_result=SimpleNamespace(plan=plan),
        critic=SimpleNamespace(review_manuscript=lambda **_: CritiqueReport(status="pass", reviewer="Synthetic")),
        role_resolver=lambda _: provider, prompt_version="test", runtime_state=SimpleNamespace(semantics=None),
        run_dir=tmp_path, run_id="synthetic", run_language="en", writer_probe_mode=False,
        writer_probe_failed_steps=(), emit_progress=lambda *a, **k: None,
    )
    binding, stop = write_phase._prepare_manuscript_delivery(
        pipeline, binding=binding, draft=draft, context=context, plan=plan, evidence=evidence,
        run_dir=tmp_path, findings=findings, literature=literature, per_step_records=records, language="en",
    )
    assert stop is None
    return binding, findings, provider


@pytest.mark.parametrize("section", ["Methods", "Limitations"])
def test_prior_citations_do_not_force_writer_fallback(tmp_path, monkeypatch, section):
    binding, findings, provider = _run(tmp_path, monkeypatch, overflow=section)
    assert current_writer_stop(findings) is None
    assert "Recording procedures may differ across wards and over time" in binding.bound
    assert "1.34" in binding.bound and not binding.untraced_numerics
    audit = json.loads((tmp_path / "manuscript_literature_audit.json").read_text())
    assert audit["status"] == "pass"
    assert "signal_study_13" in audit["cited_keys"]
    prompt = next(messages[1].content for messages, _ in provider.calls
                  if f"Write ONLY the **{section}** section" in messages[1].content)
    assert "Signal measurement | external validation" in prompt
    assert "bibliographic_notice=Author correction:" in prompt


def test_evidence_compaction_preserves_writer_and_literal(tmp_path, monkeypatch):
    binding, findings, provider = _run(tmp_path, monkeypatch, overflow="Introduction")
    assert current_writer_stop(findings) is None
    assert "Measurement procedures can vary between wards" in binding.bound
    assert "1.34" in binding.bound and not binding.untraced_numerics
    prompt = next(messages[1].content for messages, _ in provider.calls
                  if "Write ONLY the **Introduction** section" in messages[1].content)
    assert "stability.0=0.813" in prompt and "{evidence:summary}" in prompt
    assert "(canonical=0.813062342890000)" not in prompt


def test_genuine_provider_failure_after_literature_projection_keeps_fallback(tmp_path, monkeypatch):
    binding, findings, _ = _run(tmp_path, monkeypatch, overflow="Methods", failure=True)
    failure = current_writer_stop(findings)
    assert failure["provider_outcome"] == "timeout"
    assert "draft for researcher review" in binding.bound
    assert "1.34" in binding.bound and not binding.untraced_numerics
