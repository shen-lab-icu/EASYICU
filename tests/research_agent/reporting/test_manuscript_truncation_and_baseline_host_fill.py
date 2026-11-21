"""Failing-first tests for U16: truncation handling, repair context/budget, and baseline host fills."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from easyicu.research_agent.agents.reporting import (
    WriterAgent,
    _WRITER_REPAIR_FEEDBACK_BYTE_LIMIT,
)
from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementError,
    EvidenceEnforcementMode,
    EvidenceStore,
)
from easyicu.research_agent.authority.manuscript_claim_policy import (
    filter_evidence_bound_scaffold,
)
from easyicu.research_agent.providers.clients import (
    _record_provider_call_receipt,
    clear_provider_call_receipt,
)
from easyicu.research_agent.providers.mocks import PatternScriptedMockLLMClient
from easyicu.research_agent.reporting.descriptive_report_facts import (
    DescriptiveReportFact,
)
from easyicu.research_agent.reporting.manuscript_audit_repair import (
    REPAIRABLE_MANUSCRIPT_CODES,
    numeric_removal_feedback,
    removal_losses,
    run_manuscript_audit_repair,
    scaffold_without_removed_sentences,
)
from easyicu.research_agent.reporting.manuscript_baseline import (
    baseline_reporting_mentions,
)
from easyicu.research_agent.reporting.manuscript_post import (
    drop_untraceable_numeric_sentences,
)
from easyicu.research_agent.reporting.manuscript_quality import (
    audit_manuscript_quality,
    expected_manuscript_display_labels,
)
from easyicu.research_agent.reporting.manuscript_sections import (
    MANUSCRIPT_SECTION_SPECS,
    completed_section_repair_candidate,
    quality_repair_section_errors,
    render_manuscript_sections,
    repair_named_manuscript_sections,
)
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ConceptDescriptor,
    ResearchContext,
    UserPreferences,
    VariableRole,
)


def _synthetic_baseline_context() -> ResearchContext:
    return ResearchContext(
        research_question=(
            "Describe the adult ICU study population and baseline characteristics "
            "including serum copper, ward transfer status, and baseline severity."
        ),
        cohort=CohortDescriptor(
            cohort_name="synthetic_baseline_cohort",
            database="miiv",
            n_patients=240,
            n_stays=240,
            id_columns=["stay_id"],
            outcome_columns=["ward_transfer"],
            provenance={
                "accepted_baseline_requirements": {
                    "schema_version": "easyicu.accepted_baseline_requirements/2",
                    "source_plan_sha256": "0" * 64,
                    "tables": [
                        {
                            "source_step_id": "step_table_one",
                            "group_by": None,
                            "variables": [
                                {"name": "serum_copper", "source_concept": "serum_copper"},
                                {"name": "ward_transfer", "source_concept": "ward_transfer"},
                                {"name": "baseline_score", "source_concept": "baseline_score"},
                            ],
                        }
                    ],
                }
            },
        ),
        variables=[
            ConceptDescriptor(
                name="stay_id",
                dtype="int64",
                role=VariableRole.ID,
            ),
            ConceptDescriptor(
                name="serum_copper",
                dtype="float64",
                role=VariableRole.LAB,
                description="Serum copper concentration",
                source_concept="serum_copper",
                unit="umol/L",
            ),
            ConceptDescriptor(
                name="ward_transfer",
                dtype="int64",
                role=VariableRole.DEMOGRAPHIC,
                description="Ward transfer status",
                source_concept="ward_transfer",
            ),
            ConceptDescriptor(
                name="baseline_score",
                dtype="float64",
                role=VariableRole.COMPOSITE_SCORE,
                description="Baseline acuity score",
                source_concept="baseline_score",
            ),
        ],
        user_preferences=UserPreferences(
            covariates=["serum_copper", "ward_transfer", "baseline_score"],
            covariate_selection="exact",
        ),
    )


def _synthetic_baseline_plan() -> AnalysisPlan:
    return AnalysisPlan(
        research_question=(
            "Describe the adult ICU study population and baseline characteristics "
            "including serum copper, ward transfer status, and baseline severity."
        ),
        analysis_type="descriptive_epidemiology",
        display_labels={
            "serum_copper": "serum copper",
            "ward_transfer": "ward transfer status",
            "baseline_score": "baseline acuity score",
        },
        steps=[
            AnalysisStep(
                step_id="step_table_one",
                intent="Summarize baseline characteristics of the ICU study population.",
                inputs=["stay_id", "serum_copper", "ward_transfer", "baseline_score"],
                expected_outputs=["table:table_one"],
                method="grouped_table_one",
            )
        ],
    )


def _minimal_section(section_name: str) -> str:
    if section_name == "Title and Keywords":
        return (
            "# Baseline characteristics of an adult ICU cohort\n\n"
            "**Keywords:** intensive care, baseline characteristics, cohort, serum copper, descriptive study"
        )
    if section_name == "Abstract":
        return (
            "## Abstract\n\n"
            "**Background:** Describing baseline characteristics supports transparent ICU reporting.\n\n"
            "**Methods:** We performed a retrospective descriptive cohort study.\n\n"
            "**Results:** The analysis cohort included 240 ICU stays {evidence:table_one_summary}.\n\n"
            "**Conclusions:** This study describes baseline characteristics."
        )
    if section_name == "Methods":
        return (
            "## Methods\n\n"
            "### Study design and cohort\n"
            "We conducted a retrospective descriptive cohort study {evidence:research_context}.\n\n"
            "### Variables\n"
            "Baseline variables represented included serum copper, ward transfer status, "
            "and baseline acuity score {evidence:table_one}.\n\n"
            "### Statistical analysis\n"
            "Baseline distributions were summarized descriptively {evidence:table_one_summary}.\n\n"
            "### Software and reproducibility\n"
            "All analyses used registered study artifacts {evidence:table_one_summary}."
        )
    if section_name == "Results":
        return (
            "## Results\n\n"
            "### Cohort characteristics\n"
            "The analysis cohort included 240 ICU stays {evidence:table_one_summary}.\n\n"
            "See Table 1 {evidence:table_one}.\n\n"
            "### Descriptive results\n"
            "The analysis cohort included 240 ICU stays {evidence:table_one_summary}."
        )
    return f"## {section_name}\n\nThis study describes baseline characteristics."


@pytest.mark.parametrize("use_receipt", [False, True])
def test_writer_call_section_detects_provider_length_truncation_even_on_period(
    monkeypatch: pytest.MonkeyPatch,
    use_receipt: bool,
) -> None:
    from easyicu.research_agent.agents import reporting as reporting_mod
    from easyicu.research_agent.reporting.manuscript_sections import ManuscriptSectionTruncatedError

    # Ends cleanly on a period so punctuation checks alone cannot detect truncation.
    truncated = "## Abstract\n\n**Background:** ICU baseline summaries aid reproducibility."
    client = PatternScriptedMockLLMClient([], default=truncated)
    if use_receipt:
        def _fake_complete(_llm: Any, _messages: Any, *, max_tokens: int = 2048, **_kwargs: Any) -> str:
            _record_provider_call_receipt(
                finish_reason="length",
                usage={"prompt_tokens": 100, "completion_tokens": max_tokens, "total_tokens": 100 + max_tokens},
                transport_attempts=1,
            )
            return truncated

        monkeypatch.setattr(reporting_mod, "authorized_complete", _fake_complete)
    else:
        client.last_finish_reason = "length"
    writer = WriterAgent(client)
    clear_provider_call_receipt()

    with pytest.raises(ManuscriptSectionTruncatedError) as exc_info:
        writer._call_section(
            section_name="Abstract",
            instruction="Write the complete Abstract.",
            context=_synthetic_baseline_context(),
            evidence_ids=["research_context", "table_one"],
            evidence_digest="## EXECUTED METHOD BOUNDARY\nDescriptive baseline summary.\n",
            max_tokens=2048,
        )

    assert exc_info.value.code == "MANUSCRIPT_SECTION_TRUNCATED"
    assert exc_info.value.section_key == "abstract"
    assert exc_info.value.finish_reason == "length"
    assert exc_info.value.max_tokens == 2048
    assert completed_section_repair_candidate(exc_info.value) is None


def test_render_manuscript_sections_escalates_budget_on_truncation_and_fails_closed_if_exhausted() -> None:
    from easyicu.research_agent.reporting.manuscript_sections import ManuscriptSectionTruncatedError

    plan = _synthetic_baseline_plan()
    conclusion_budgets: list[int] = []
    conclusion_prompts: list[str] = []

    def recovering_call(**kwargs: Any) -> str:
        name = str(kwargs["section_name"])
        if name != "Conclusion":
            return _minimal_section(name)
        conclusion_budgets.append(int(kwargs["max_tokens"]))
        conclusion_prompts.append(str(kwargs["instruction"]) + "\n" + str(kwargs.get("repair_feedback", "")))
        if len(conclusion_budgets) == 1:
            raise ManuscriptSectionTruncatedError(
                section_name=name,
                max_tokens=int(kwargs["max_tokens"]),
                finish_reason="length",
                partial_text="## Conclusion\n\nThis study describes",
            )
        return "## Conclusion\n\nThis study describes baseline characteristics."

    receipts: list[Any] = []
    rendered = render_manuscript_sections(
        call_section=recovering_call,
        common={
            "context": _synthetic_baseline_context(),
            "analysis_plan": plan,
            "evidence_ids": ("research_context", "table_one", "table_one_summary"),
            "reader_display_labels": dict(plan.display_labels),
        },
        repair_receipts=receipts,
    )

    assert conclusion_budgets[0] == 512
    assert conclusion_budgets[1] >= 2048
    assert "MANUSCRIPT_SECTION_TRUNCATED" in conclusion_prompts[1]
    assert "## Conclusion\n\nThis study describes baseline characteristics." in rendered
    assert any(
        any(item.get("code") == "MANUSCRIPT_SECTION_TRUNCATED" for attempt in receipt.get("attempts", ()) for item in attempt.get("feedback", ()))
        for receipt in receipts
    )

    # Fail closed if truncation persists after bounded escalation retries.
    def always_truncated_call(**kwargs: Any) -> str:
        name = str(kwargs["section_name"])
        if name == "Conclusion":
            raise ManuscriptSectionTruncatedError(
                section_name=name,
                max_tokens=int(kwargs["max_tokens"]),
                finish_reason="length",
                partial_text="## Conclusion\n\nCut mid sentence",
            )
        return _minimal_section(name)

    with pytest.raises(ManuscriptSectionTruncatedError) as exc_info:
        render_manuscript_sections(
            call_section=always_truncated_call,
            common={"context": _synthetic_baseline_context(), "analysis_plan": plan},
        )
    assert exc_info.value.section_key == "conclusion"
    assert completed_section_repair_candidate(exc_info.value) is None


def test_repair_named_manuscript_sections_rejects_truncated_repair_and_bounds_feedback() -> None:
    from easyicu.research_agent.reporting.manuscript_sections import ManuscriptSectionTruncatedError

    plan = _synthetic_baseline_plan()
    context = _synthetic_baseline_context()
    manuscript = "\n\n".join(_minimal_section(spec.section_name) for spec in MANUSCRIPT_SECTION_SPECS)

    # 1. A mid-sentence truncated repair must raise ManuscriptSectionTruncatedError
    #    (never leak via completed_section_repair_candidate).
    def truncated_repair_call(**kwargs: Any) -> str:
        return (
            "## Results\n\n"
            "### Cohort characteristics\n"
            "The analysis cohort included 240 ICU stays {evidence:table_one_summary}.\n\n"
            "See Table 1 {evidence:table_one}.\n\n"
            "### Descriptive results\n"
            "The analysis cohort included"
        )

    with pytest.raises(ManuscriptSectionTruncatedError) as exc_info:
        repair_named_manuscript_sections(
            manuscript,
            section_errors={"results": ("MANUSCRIPT_SECTION_TRUNCATED: Section truncated.",)},
            call_section=truncated_repair_call,
            common={
                "context": context,
                "analysis_plan": plan,
                "evidence_ids": ("research_context", "table_one", "table_one_summary"),
                "reader_display_labels": dict(plan.display_labels),
            },
        )
    assert exc_info.value.section_key == "results"
    assert completed_section_repair_candidate(exc_info.value) is None

    # 2. Repair prompts include target labels/subsections, give Conclusion >= 2048 tokens,
    #    escalate on MANUSCRIPT_SECTION_TRUNCATED, and stay within the 8 KB feedback budget.
    captured: dict[str, dict[str, Any]] = {}

    def inspecting_call(**kwargs: Any) -> str:
        name = str(kwargs["section_name"])
        captured[name] = {
            "max_tokens": int(kwargs["max_tokens"]),
            "repair_feedback": str(kwargs.get("repair_feedback", "")),
        }
        return _minimal_section(name)

    long_errors = tuple(
        f"MANUSCRIPT_UNBINDABLE_NUMERIC_SENTENCE: Synthetic verbose rejection #{idx} " + ("detail " * 140)
        for idx in range(12)
    )
    repair_named_manuscript_sections(
        manuscript,
        section_errors={
            "abstract": ("MANUSCRIPT_ABSTRACT_LABEL_MISSING_OR_EMPTY: Abstract label 'Methods' is missing or empty.", *long_errors),
            "results": ("MANUSCRIPT_SECTION_TRUNCATED: Results truncated.",),
            "conclusion": ("MANUSCRIPT_CONCLUSION_WITHOUT_INTERPRETATION: Missing interpretation.",),
        },
        call_section=inspecting_call,
        common={
            "context": context,
            "analysis_plan": plan,
            "evidence_ids": ("research_context", "table_one", "table_one_summary"),
            "reader_display_labels": dict(plan.display_labels),
        },
    )

    assert len(captured["Abstract"]["repair_feedback"].encode("utf-8")) <= _WRITER_REPAIR_FEEDBACK_BYTE_LIMIT
    assert "**Methods:**" in captured["Abstract"]["repair_feedback"]
    assert "**Results:**" in captured["Abstract"]["repair_feedback"]
    assert "**Conclusions:**" in captured["Abstract"]["repair_feedback"]
    assert "TOKENS TO KEEP VERBATIM" in captured["Abstract"]["repair_feedback"]
    assert "### Cohort characteristics" in captured["Results"]["repair_feedback"]
    assert "### Descriptive results" in captured["Results"]["repair_feedback"]
    assert captured["Results"]["max_tokens"] >= 8192
    assert captured["Conclusion"]["max_tokens"] >= 2048


def test_evidence_enforcement_rejection_is_scoped_to_owning_section() -> None:
    scaffold = (
        "# Baseline characteristics of an adult ICU cohort\n\n"
        "**Keywords:** intensive care, cohort, baseline, copper, study\n\n"
        "## Abstract\n\n"
        "**Background:** Background prose.\n\n"
        "**Methods:** Methods prose.\n\n"
        "**Results:** Results prose {evidence:table_one_summary}.\n\n"
        "**Conclusions:** This study describes baseline characteristics.\n\n"
        "## Methods\n\n"
        "### Variables\n"
        "Variables prose.\n\n"
        "## Results\n\n"
        "### Cohort characteristics\n"
        "Unsupported synthetic finding about ward transfer elevation.\n\n"
        "## Conclusion\n\n"
        "This study describes baseline characteristics."
    )
    requests_seen: list[dict[str, tuple[str, ...]]] = []
    bind_calls = 0

    def draft(section_repair: Any) -> Any:
        if section_repair is not None:
            requests_seen.append(dict(section_repair[1]))
        return SimpleNamespace(scaffold=scaffold, writer_error_message=None)

    def bind(item: Any) -> Any:
        nonlocal bind_calls
        bind_calls += 1
        if bind_calls == 2:
            raise EvidenceEnforcementError(
                "STRICT evidence mode rejected unsupported sentence.",
                detail={
                    "removed_sentences": [
                        "Unsupported synthetic finding about ward transfer elevation."
                    ]
                },
            )
        return SimpleNamespace(bound=item.scaffold)

    def section_errors(_draft: Any, _binding: Any) -> dict[str, tuple[str, ...]]:
        if bind_calls >= 3:
            return {}
        return {
            "methods": ("MANUSCRIPT_BASELINE_METHODS_INCOMPLETE: missing serum_copper",),
            "results": ("MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY: callout only",),
        }

    run_manuscript_audit_repair(
        draft=draft,
        bind=bind,
        section_errors=section_errors,
        findings=[],
        run_dir=None,
        evidence=None,
    )

    assert len(requests_seen) >= 2
    second_request = requests_seen[1]
    assert "Unsupported synthetic finding about ward transfer elevation." in "\n".join(second_request["results"])
    assert "Unsupported synthetic finding about ward transfer elevation." not in "\n".join(second_request["methods"])


def test_baseline_methods_host_fill_is_evidence_bound_strict_clean_and_fails_closed() -> None:
    from easyicu.research_agent.reporting.manuscript_baseline import (
        fill_missing_baseline_methods_statement,
    )

    context = _synthetic_baseline_context()
    plan = _synthetic_baseline_plan()
    expected = baseline_reporting_mentions(context, plan.display_labels)
    manuscript = "\n\n".join(_minimal_section(spec.section_name) for spec in MANUSCRIPT_SECTION_SPECS).replace(
        "Baseline variables represented included serum copper, ward transfer status, "
        "and baseline acuity score {evidence:table_one}.",
        "Data completeness was summarized for recorded fields {evidence:table_one}.",
    )

    # 1. Fail closed without a verified registered evidence ID.
    unchanged, no_repairs = fill_missing_baseline_methods_statement(
        manuscript,
        expected_mentions=expected,
        context=context,
        reader_display_labels=plan.display_labels,
        allowed_evidence_ids=(),
    )
    assert unchanged == manuscript
    assert no_repairs == ()

    # 2. Fail closed on unsafe numeric-only / snake_case-only variable aliases.
    unsafe_unchanged, unsafe_repairs = fill_missing_baseline_methods_statement(
        manuscript,
        expected_mentions={"lab_24h_peak": ("lab_24h_peak", "24h peak concentration")},
        allowed_evidence_ids=("table_one",),
    )
    assert unsafe_unchanged == manuscript
    assert unsafe_repairs == ()

    # 3. Deterministic evidence-bound fill closes MANUSCRIPT_BASELINE_METHODS_INCOMPLETE
    #    and passes STRICT claim policy with zero removed/unsupported sentences.
    filled, repairs = fill_missing_baseline_methods_statement(
        manuscript,
        expected_mentions=expected,
        context=context,
        reader_display_labels=plan.display_labels,
        allowed_evidence_ids=("research_context", "table_one", "table_one_summary"),
    )
    assert repairs and repairs[0]["code"] == "MANUSCRIPT_BASELINE_METHODS_HOST_FILLED"
    assert "{evidence:table_one}" in filled

    policy = filter_evidence_bound_scaffold(
        filled,
        resolve_evidence=lambda eid: eid if eid in {"research_context", "table_one", "table_one_summary"} else None,
        resolve_claim=lambda _ref: None,
    )
    assert policy.removed_result_sentences == ()
    assert policy.unsupported_scientific_claim_sentences == ()

    audit = audit_manuscript_quality(
        filled,
        analysis_plan=plan,
        expected_display_labels=("Table 1",),
        reader_display_labels=plan.display_labels,
        expected_baseline_mentions=expected,
        require_administrative_sections=False,
    )
    assert not any(f.code == "MANUSCRIPT_BASELINE_METHODS_INCOMPLETE" for f in audit.findings)
    assert not any(f.code == "MANUSCRIPT_INTERNAL_TERM_EXPOSED" for f in audit.findings)


def test_abstract_labels_host_fill_restores_all_labels_from_bound_sections() -> None:
    from easyicu.research_agent.reporting.manuscript_quality import (
        fill_missing_abstract_labels_from_bound_sections,
    )

    plan = _synthetic_baseline_plan()
    manuscript = (
        "# Baseline characteristics of an adult ICU cohort\n\n"
        "**Keywords:** intensive care, baseline characteristics, cohort, serum copper, descriptive study\n\n"
        "## Abstract\n\n"
        "**Background:** Describing baseline characteristics supports transparent ICU reporting.\n\n"
        "**Results:**\n\n"
        "## Introduction\n\n"
        "Describing baseline characteristics supports transparent ICU reporting {evidence:research_context}.\n\n"
        "## Methods\n\n"
        "### Study design and cohort\n"
        "We conducted a retrospective descriptive cohort study {evidence:research_context}.\n\n"
        "### Variables\n"
        "Baseline variables represented included serum copper, ward transfer status, "
        "and baseline acuity score {evidence:table_one}.\n\n"
        "### Statistical analysis\n"
        "Baseline distributions were summarized descriptively {evidence:table_one_summary}.\n\n"
        "### Software and reproducibility\n"
        "All analyses used registered study artifacts {evidence:table_one_summary}.\n\n"
        "## Results\n\n"
        "### Cohort characteristics\n"
        "See Table 1 {evidence:table_one}.\n\n"
        "The analysis cohort included 240 ICU stays {evidence:table_one_summary}.\n\n"
        "### Descriptive results\n"
        "The analysis cohort included 240 ICU stays {evidence:table_one_summary}.\n\n"
        "## Discussion\n\n"
        "This study describes baseline characteristics.\n\n"
        "## Limitations\n\n"
        "This study describes baseline characteristics.\n\n"
        "## Conclusion\n\n"
        "This study describes baseline characteristics."
    )
    cohort_fact = DescriptiveReportFact(
        subsection="Cohort characteristics",
        text="The analysis cohort included 240 ICU stays",
        evidence_id="table_one_summary",
        source_sha256="abc123",
        source_fields=("cohort_n",),
        required_result_sections=("Results",),
    )

    filled, repairs = fill_missing_abstract_labels_from_bound_sections(
        manuscript,
        primary_result_facts=(cohort_fact,),
        allow_descriptive_baseline_conclusion=True,
    )
    assert repairs
    abstract = filled.split("## Abstract", 1)[1].split("## Introduction", 1)[0]
    assert "**Methods:**" in abstract
    assert "**Results:**" in abstract and "240 ICU stays {evidence:table_one_summary}." in abstract
    assert "See Table 1" not in abstract
    assert "**Conclusions:**" in abstract and "This study describes baseline characteristics." in abstract
    assert abstract.index("**Background:**") < abstract.index("**Methods:**") < abstract.index("**Results:**") < abstract.index("**Conclusions:**")

    policy = filter_evidence_bound_scaffold(
        filled,
        resolve_evidence=lambda eid: eid if eid in {"research_context", "table_one", "table_one_summary"} else None,
        resolve_claim=lambda _ref: None,
    )
    assert policy.removed_result_sentences == ()
    assert policy.unsupported_scientific_claim_sentences == ()

    audit = audit_manuscript_quality(
        filled,
        analysis_plan=plan,
        expected_display_labels=("Table 1",),
        reader_display_labels=plan.display_labels,
        require_administrative_sections=False,
    )
    assert not any(f.code == "MANUSCRIPT_ABSTRACT_LABEL_MISSING_OR_EMPTY" for f in audit.findings)
    assert not any(f.code == "MANUSCRIPT_SECTION_TRUNCATED" for f in audit.findings)


def test_m2_style_baseline_study_exhaustion_repro_and_strict_host_fallback_recovery(
    tmp_path: Path,
) -> None:
    context = _synthetic_baseline_context()
    plan = _synthetic_baseline_plan()
    expected_mentions = baseline_reporting_mentions(context, plan.display_labels)

    store = EvidenceStore(tmp_path / "evidence", enforcement_mode=EvidenceEnforcementMode.STRICT)
    store.register_json(
        kind="log",
        description="Sealed cohort research context.",
        payload={"cohort_name": "synthetic_baseline_cohort"},
        filename="research_context.json",
        evidence_id="research_context",
        producer="pipeline",
        generation_mode="system",
    )
    table_csv = tmp_path / "table_one.csv"
    table_csv.write_text("variable,overall\nserum_copper,14.2\nward_transfer,48\n", encoding="utf-8")
    store.register_file(
        kind="table",
        description="Grouped Table 1 baseline characteristics.",
        source_path=table_csv,
        evidence_id="table_one",
        produced_by_step="step_table_one",
        producer="table_one_executor",
        generation_mode="system",
    )
    summary_record = store.register_json(
        kind="statistic",
        description="Grouped Table 1 step summary.",
        payload={
            "status": "ok",
            "analysis_family": "grouped_table_one",
            "cohort_n": 240,
            "cohort_input_key": "closed_analysis_cohort",
            "variables": ["serum_copper", "ward_transfer", "baseline_score"],
            "output_files": {"table:table_one": "table_one.csv"},
        },
        filename="table_one_summary.json",
        evidence_id="table_one_summary",
        produced_by_step="step_table_one",
        producer="table_one_executor",
        generation_mode="system",
    )
    store.register_numeric_claim(
        value="240",
        canonical=240.0,
        evidence_id="table_one_summary",
        step_id="step_table_one",
        source_field="cohort_n",
        tolerance=0.0,
    )
    per_step_records = [
        {
            "step_id": "step_table_one",
            "status": "ok",
            "evidence_ids": ["table_one", "table_one_summary"],
            "step_summary_evidence_id": "table_one_summary",
            "step_summary": {
                "status": "ok",
                "analysis_family": "grouped_table_one",
                "cohort_n": 240,
            },
        }
    ]

    # Synthetic M2-style broken writer scaffold:
    # - Abstract labels Methods/Results/Conclusions empty (ABSTRACT_LABEL_MISSING_OR_EMPTY + SECTION_TRUNCATED)
    # - Methods/Variables omits all accepted baseline variables (BASELINE_METHODS_INCOMPLETE)
    # - Results/Cohort characteristics is callout-only (RESULT_SUBSECTION_CALLOUT_ONLY)
    # - Results/Descriptive results contains an unbindable numeric sentence (UNBINDABLE_NUMERIC_SENTENCE)
    # - Conclusion has only generic validation caveat (CONCLUSION_WITHOUT_INTERPRETATION)
    broken_scaffold = (
        "# Baseline characteristics of an adult ICU cohort\n\n"
        "**Keywords:** intensive care, baseline characteristics, cohort, serum copper, descriptive study\n\n"
        "## Abstract\n\n"
        "**Background:** Describing baseline characteristics supports transparent ICU reporting.\n\n"
        "**Methods:**\n\n"
        "**Results:**\n\n"
        "**Conclusions:**\n\n"
        "## Introduction\n\n"
        "Describing baseline characteristics supports transparent ICU reporting {evidence:research_context}.\n\n"
        "## Methods\n\n"
        "### Study design and cohort\n"
        "We conducted a retrospective descriptive cohort study {evidence:research_context}.\n\n"
        "### Variables\n"
        "Data completeness was summarized for recorded fields {evidence:table_one}.\n\n"
        "### Statistical analysis\n"
        "Baseline distributions were summarized descriptively {evidence:table_one_summary}.\n\n"
        "### Software and reproducibility\n"
        "All analyses used registered study artifacts {evidence:table_one_summary}.\n\n"
        "## Results\n\n"
        "### Cohort characteristics\n"
        "See Table 1 {evidence:table_one}.\n\n"
        "### Descriptive results\n"
        "The analysis cohort included 240 ICU stays {evidence:table_one_summary}.\n\n"
        "The observed mortality was 99.9% {evidence:table_one_summary}.\n\n"
        "## Discussion\n\n"
        "This study describes baseline characteristics.\n\n"
        "## Limitations\n\n"
        "This study describes baseline characteristics.\n\n"
        "## Conclusion\n\n"
        "Independent validation is required."
    )

    cohort_fact = DescriptiveReportFact(
        subsection="Cohort characteristics",
        text="The analysis cohort included 240 ICU stays",
        evidence_id=summary_record.evidence_id,
        source_sha256=summary_record.sha256,
        source_fields=("cohort_n",),
        required_result_sections=("Results",),
    )
    primary_facts = (cohort_fact,)

    @dataclass(frozen=True)
    class _SyntheticDraft:
        scaffold: str
        writer_error_message: str | None = None
        current_evidence_names: tuple[str, ...] = ("research_context", "table_one", "table_one_summary")
        current_verified_evidence_records: tuple[Any, ...] = ()

    verified_records = tuple(store.current_verified_records(per_step_records))

    def draft(section_repair: Any) -> Any:
        # Writer repeatedly fails to fix the scaffold (returns the same broken draft).
        return _SyntheticDraft(
            scaffold=broken_scaffold,
            current_verified_evidence_records=verified_records,
        )

    def bind(item: Any) -> Any:
        checked, _removed = store.enforce_evidence_bound_scaffold(
            item.scaffold, per_step_records=per_step_records,
        )
        bound = store.bind_manuscript(checked, per_step_records=per_step_records)
        spans: list[tuple[int, int, tuple[int, ...]]] = []
        filtered, removed = drop_untraceable_numeric_sentences(
            bound,
            evidence=store,
            per_step_records=per_step_records,
            removal_spans=spans,
        )
        filter_feedback: tuple[Any, ...] = ()
        filter_loss: tuple[Any, ...] = ()
        repair_scaffold = None
        if removed:
            before, numeric_drops, filter_feedback = numeric_removal_feedback(bound, spans)
            filter_loss = removal_losses(before, numeric_drops, ())
            repair_scaffold = scaffold_without_removed_sentences(item.scaffold, numeric_drops)
        return SimpleNamespace(
            bound=filtered,
            numeric_binding_map={},
            untraced_numerics=(),
            question_coverage_findings=(),
            filter_feedback=filter_feedback,
            filter_loss=filter_loss,
            repair_scaffold=repair_scaffold,
            primary_result_facts=primary_facts,
        )

    def section_errors(draft_item: Any, binding_item: Any) -> dict[str, tuple[str, ...]]:
        return quality_repair_section_errors(
            binding_item.bound,
            analysis_plan=plan,
            repairable_warning_codes=REPAIRABLE_MANUSCRIPT_CODES,
            expected_primary_result_facts=binding_item.primary_result_facts,
            expected_display_labels=expected_manuscript_display_labels(draft_item.current_evidence_names),
            reader_display_labels=dict(plan.display_labels),
            expected_baseline_mentions=expected_mentions,
        )

    # 1. With verified registered cohort fact + baseline contract, host fallback
    #    recovers the M2-style exhausted draft while keeping FULL STRICT enforcement.
    final_draft, final_binding = run_manuscript_audit_repair(
        draft=draft,
        bind=bind,
        section_errors=section_errors,
        findings=[],
        run_dir=tmp_path,
        evidence=store,
        context=context,
    )
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "pass"
    assert receipt["host_fallback"]["status"] == "pass"
    assert receipt["host_fallback"]["numeric_checks"] == "pass"
    assert receipt["host_fallback"]["evidence_checks"] == "pass"
    assert "99.9%" not in final_draft.scaffold
    assert "99.9%" not in final_binding.bound
    assert final_binding.filter_feedback == ()
    final_audit = audit_manuscript_quality(
        final_binding.bound,
        analysis_plan=plan,
        expected_display_labels=("Table 1",),
        reader_display_labels=plan.display_labels,
        expected_baseline_mentions=expected_mentions,
        expected_primary_result_facts=primary_facts,
        require_administrative_sections=False,
    )
    assert final_audit.status == "pass", [f.code for f in final_audit.findings]

    # 2. Fail-closed counterpart: without verified cohort evidence for Cohort characteristics,
    #    host fallback cannot fabricate prose and must still fail closed.
    store_no_cohort = EvidenceStore(
        tmp_path / "evidence_no_cohort", enforcement_mode=EvidenceEnforcementMode.STRICT,
    )
    store_no_cohort.register_json(
        kind="log",
        description="Sealed cohort research context.",
        payload={"cohort_name": "synthetic_baseline_cohort"},
        filename="research_context.json",
        evidence_id="research_context",
        producer="pipeline",
        generation_mode="system",
    )
    store_no_cohort.register_file(
        kind="table",
        description="Grouped Table 1 baseline characteristics.",
        source_path=table_csv,
        evidence_id="table_one",
        produced_by_step="step_table_one",
        producer="table_one_executor",
        generation_mode="system",
    )
    store_no_cohort.register_json(
        kind="statistic",
        description="Summary without cohort_n.",
        payload={"status": "ok", "analysis_family": "descriptive_only"},
        filename="table_one_summary.json",
        evidence_id="table_one_summary",
        produced_by_step="step_table_one",
        producer="table_one_executor",
        generation_mode="system",
    )
    store_no_cohort.register_numeric_claim(
        value="240",
        canonical=240.0,
        evidence_id="table_one_summary",
        step_id="step_table_one",
        source_field="reported_n",
        tolerance=0.0,
    )

    def bind_no_cohort(item: Any) -> Any:
        checked, _removed = store_no_cohort.enforce_evidence_bound_scaffold(
            item.scaffold, per_step_records=per_step_records,
        )
        bound = store_no_cohort.bind_manuscript(checked, per_step_records=per_step_records)
        spans: list[tuple[int, int, tuple[int, ...]]] = []
        filtered, removed = drop_untraceable_numeric_sentences(
            bound,
            evidence=store_no_cohort,
            per_step_records=per_step_records,
            removal_spans=spans,
        )
        filter_feedback: tuple[Any, ...] = ()
        filter_loss: tuple[Any, ...] = ()
        repair_scaffold = None
        if removed:
            before, numeric_drops, filter_feedback = numeric_removal_feedback(bound, spans)
            filter_loss = removal_losses(before, numeric_drops, ())
            repair_scaffold = scaffold_without_removed_sentences(item.scaffold, numeric_drops)
        return SimpleNamespace(
            bound=filtered,
            numeric_binding_map={},
            untraced_numerics=(),
            question_coverage_findings=(),
            filter_feedback=filter_feedback,
            filter_loss=filter_loss,
            repair_scaffold=repair_scaffold,
            primary_result_facts=(),
        )

    fail_closed_dir = tmp_path / "fail_closed"
    fail_closed_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(EvidenceEnforcementError, match="MANUSCRIPT_BINDING_FILTER_REPAIR_EXHAUSTED"):
        run_manuscript_audit_repair(
            draft=draft,
            bind=bind_no_cohort,
            section_errors=section_errors,
            findings=[],
            run_dir=fail_closed_dir,
            evidence=store_no_cohort,
            context=context,
        )


def test_audit_repair_records_truncation_feedback_and_retries_without_splicing(tmp_path: Path) -> None:
    from easyicu.research_agent.reporting.manuscript_sections import ManuscriptSectionTruncatedError

    good = "\n\n".join(_minimal_section(spec.section_name) for spec in MANUSCRIPT_SECTION_SPECS)
    bad = good.replace(
        "The analysis cohort included 240 ICU stays {evidence:table_one_summary}.\n\nSee Table 1",
        "See Table 1",
    )
    requests_seen: list[dict[str, tuple[str, ...]]] = []

    def draft(section_repair: Any) -> Any:
        if section_repair is None:
            return SimpleNamespace(scaffold=bad, writer_error_message=None)
        requests_seen.append(dict(section_repair[1]))
        if len(requests_seen) == 1:
            raise ManuscriptSectionTruncatedError(
                section_name="Results",
                max_tokens=4096,
                finish_reason="length",
                partial_text="## Results\n\n### Cohort characteristics\nThe analysis cohort",
            )
        return SimpleNamespace(scaffold=good, writer_error_message=None)

    def bind(item: Any) -> Any:
        return SimpleNamespace(bound=item.scaffold)

    def section_errors(_draft: Any, binding: Any) -> dict[str, tuple[str, ...]]:
        if "240 ICU stays {evidence:table_one_summary}.\n\nSee Table 1" in binding.bound:
            return {}
        return {"results": ("MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY: Cohort characteristics",)}

    final_draft, _ = run_manuscript_audit_repair(
        draft=draft,
        bind=bind,
        section_errors=section_errors,
        findings=[],
        run_dir=tmp_path,
        evidence=EvidenceStore(tmp_path / "ev"),
    )
    assert len(requests_seen) == 2
    assert "MANUSCRIPT_SECTION_TRUNCATED" in "\n".join(requests_seen[1]["results"])
    assert "240 ICU stays {evidence:table_one_summary}.\n\nSee Table 1" in final_draft.scaffold
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "pass"
    assert receipt["attempts"][0]["status"] == "rejected"
    assert receipt["attempts"][0]["findings"][0]["code"] == "MANUSCRIPT_SECTION_TRUNCATED"
