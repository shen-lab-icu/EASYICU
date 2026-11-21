"""Manuscript audit repair names exact bounded targets for both the Writer and receipt.

Synthetic fixtures only (serum zinc and ward transfer in a descriptive cohort).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.agents.reporting import WriterAgent
from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementError,
    EvidenceEnforcementMode,
    EvidenceStore,
)
from easyicu.research_agent.bounded_repair import RepairFeedback
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.reporting.administrative_authority import (
    render_manuscript_administrative_sections,
)
from easyicu.research_agent.reporting.manuscript_audit_repair import (
    REPAIRABLE_MANUSCRIPT_CODES,
    run_manuscript_audit_repair,
)
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.manuscript_quality import audit_manuscript_quality
from easyicu.research_agent.reporting.manuscript_sections import (
    completed_section_repair_candidate,
    quality_repair_section_errors,
)
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, ResearchContext


LONG_REPEAT = (
    "In this single-center retrospective evaluation of ward transfer episodes, "
    "serum zinc concentrations remained descriptive and unadjusted across all "
    "prespecified categories; they do not establish a causal relationship or "
    "generalize without independent external cohort validation across distinct care settings."
)
assert len(LONG_REPEAT) > 200
assert "; " in LONG_REPEAT


def _plan() -> AnalysisPlan:
    return AnalysisPlan(
        research_question="Describe serum zinc and ward transfer in a synthetic ICU cohort.",
        analysis_type="descriptive_epidemiology",
        steps=[
            AnalysisStep(
                step_id="zinc_dist",
                intent="Summarize serum zinc and ward transfer counts.",
                method="descriptive",
                planned_analysis_role="primary",
                expected_outputs=["table:zinc_summary"],
            ),
        ],
    )


def _context() -> ResearchContext:
    return ResearchContext.model_validate(
        {
            "research_question": "Describe serum zinc and ward transfer in a synthetic ICU cohort.",
            "cohort": {"cohort_name": "synthetic_zinc", "database": "miiv", "n_stays": 180},
            "primary_exposure": "serum_zinc",
            "target_outcome": "ward_transfer",
            "variables": [
                {"name": "serum_zinc", "dtype": "float64", "description": "Serum zinc"},
                {"name": "ward_transfer", "dtype": "bool", "description": "Ward transfer"},
            ],
        }
    )


def _base_manuscript() -> str:
    return (
        "# Serum zinc and ward transfer in a retrospective ICU cohort\n\n"
        "**Keywords:** serum zinc, ward transfer, intensive care, cohort, descriptive\n\n"
        "## Abstract\n\n"
        "**Background:** Ward transfer patterns provide context for ICU resource planning.\n\n"
        "**Methods:** We summarized the supplied serum zinc representation across eligible stays.\n\n"
        "**Results:** The cohort comprised 180 ICU stays {evidence:zinc_summary}.\n\n"
        "**Conclusions:** These counts summarize ward transfer within the studied cohort.\n\n"
        "## Introduction\n\n"
        "Serum zinc measurements have been examined in observational critical care registries.\n\n"
        "## Methods\n\n"
        "### Study design and cohort\n"
        "We studied the supplied retrospective ICU cohort {evidence:zinc_summary}.\n\n"
        "### Variables\n"
        "Serum zinc was represented by its supplied peak concentration {evidence:zinc_summary}.\n\n"
        "### Statistical analysis\n"
        "Descriptive counts and proportions were summarized without model adjustment {evidence:zinc_summary}.\n\n"
        "### Software and reproducibility\n"
        "Analyses used registered pipeline artifacts {evidence:zinc_summary}.\n\n"
        "## Results\n\n"
        "### Cohort characteristics\n"
        "The cohort comprised 180 ICU stays {evidence:zinc_summary}.\n\n"
        "### Descriptive results\n"
        "The ward transfer count was 24 {evidence:zinc_summary}.\n\n"
        "## Discussion\n\n"
        "These descriptive observations apply only to the recorded cohort.\n\n"
        "## Limitations\n\n"
        "Single-database observational records cannot establish causal relationships.\n\n"
        "## Conclusion\n\n"
        "The descriptive summary characterizes ward transfer patterns in this cohort.\n\n"
        + render_manuscript_administrative_sections(None)
    )


@dataclass(frozen=True)
class _Draft:
    scaffold: str
    writer_error_message: str | None = None


def _section(text: str, name: str) -> str:
    return text.split(f"## {name}\n", 1)[1].split("\n## ", 1)[0].strip()


def _evidence_store(tmp_path) -> tuple[EvidenceStore, list[dict]]:
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    summary = {"cohort_n": 180, "transfer_events": 24}
    store.register_json(
        kind="statistic",
        description="Synthetic zinc summary",
        payload=summary,
        filename="zinc_summary.json",
        evidence_id="zinc_summary",
        produced_by_step="zinc_dist",
    )
    store.register_step_summary_numerics(
        step_id="zinc_dist", evidence_id="zinc_summary", summary=summary,
    )
    records = [
        {
            "step_id": "zinc_dist",
            "status": "ok",
            "step_summary": summary,
            "step_summary_evidence_id": "zinc_summary",
            "evidence_ids": ["zinc_summary"],
        }
    ]
    return store, records


def _bind_real(store: EvidenceStore, records: list[dict], scaffold: str):
    bound = store.bind_manuscript(scaffold, per_step_records=records)
    bound, values, untraced = bind_numeric_values(
        bound,
        evidence=store,
        per_step_records=records,
        enforcement_mode=EvidenceEnforcementMode.STRICT,
    )
    return SimpleNamespace(
        bound=bound,
        numeric_binding_map=values,
        untraced_numerics=tuple(untraced),
    )


@pytest.mark.parametrize("repeat_origin", ["Conclusion", "Discussion"])
def test_repair_request_and_receipt_name_bounded_terms_repeated_sentence_and_subsection(
    tmp_path, repeat_origin,
):
    store, records = _evidence_store(tmp_path)
    plan = _plan()
    context = _context()
    # 14 distinct internal runtime identifiers (mixed backticked and bare) to test the 12-term cap.
    identifiers = [f"zinc_raw_{i:02d}" for i in range(1, 15)]
    leaked_methods = (
        "Variables included "
        + ", ".join(f"`{name}`" if idx < 8 else name for idx, name in enumerate(identifiers))
        + " {evidence:zinc_summary}."
    )
    bad = _base_manuscript().replace(
        "Serum zinc was represented by its supplied peak concentration {evidence:zinc_summary}.",
        leaked_methods,
    ).replace(
        "The ward transfer count was 24 {evidence:zinc_summary}.",
        "See Figure 1 {evidence:zinc_summary}.",
    )
    if repeat_origin == "Conclusion":
        bad = bad.replace(
            "## Conclusion\n\nThe descriptive summary characterizes ward transfer patterns in this cohort.",
            f"## Conclusion\n\n{LONG_REPEAT}\n\n{LONG_REPEAT}",
        )
    else:
        bad = bad.replace(
            "## Discussion\n\n",
            f"## Discussion\n\n{LONG_REPEAT}\n\n",
        ).replace(
            "## Conclusion\n\nThe descriptive summary characterizes ward transfer patterns in this cohort.",
            f"## Conclusion\n\n{LONG_REPEAT}",
        )

    repaired_responses = [
        "## Methods\n\n" + _section(_base_manuscript(), "Methods"),
        "## Results\n\n" + _section(_base_manuscript(), "Results"),
        "## Conclusion\n\n" + _section(_base_manuscript(), "Conclusion"),
    ]
    client = ScriptedMockLLMClient(repaired_responses)
    writer = WriterAgent(client)
    seen_requests: list[dict[str, tuple[str, ...]]] = []

    def draft(section_repair):
        if section_repair is None:
            return SimpleNamespace(scaffold=bad, writer_error_message=None)
        scaffold_in, request = section_repair
        seen_requests.append(request)
        try:
            text, _ = writer.repair_sections(
                scaffold_in,
                section_errors=request,
                context=context,
                analysis_plan=plan,
                evidence_ids=("zinc_summary",),
                evidence_digest="Registered synthetic zinc cohort summary.",
            )
        except Exception as exc:
            candidate = completed_section_repair_candidate(exc, expected_section_keys=tuple(request))
            if candidate is None:
                raise
            text = candidate[0]
        return SimpleNamespace(scaffold=text, writer_error_message=None)

    def section_errors(_draft, binding):
        return quality_repair_section_errors(
            binding.bound,
            analysis_plan=plan,
            repairable_warning_codes=REPAIRABLE_MANUSCRIPT_CODES,
        )

    final_draft, final_binding = run_manuscript_audit_repair(
        draft=draft,
        bind=lambda item: _bind_real(store, records, item.scaffold),
        section_errors=section_errors,
        findings=[],
        run_dir=tmp_path,
        evidence=store,
        context=context,
    )

    assert audit_manuscript_quality(final_binding.bound, analysis_plan=plan).status == "pass"
    assert len(seen_requests) == 1
    req = seen_requests[0]
    assert set(req) == {"methods", "results", "conclusion"}

    # (a) Writer repair request & LLM prompts name the identifiers (bounded to 12),
    # the callout-only subsection, and the repeated sentence (<= 200 chars) + source section.
    methods_req = "\n".join(req["methods"])
    results_req = "\n".join(req["results"])
    conclusion_req = "\n".join(req["conclusion"])

    assert "MANUSCRIPT_INTERNAL_TERM_EXPOSED" in methods_req
    assert "zinc_raw_01" in methods_req and "zinc_raw_12" in methods_req
    assert "zinc_raw_13" not in methods_req and "zinc_raw_14" not in methods_req

    assert "MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY" in results_req
    assert "Descriptive results" in results_req

    assert "MANUSCRIPT_REPEATED_SENTENCE" in conclusion_req
    assert f"earlier in {repeat_origin}" in conclusion_req
    assert LONG_REPEAT[:160] in conclusion_req
    assert LONG_REPEAT not in conclusion_req  # Bounded to <= 200 chars.

    prompts_by_section = {
        call[0][1].content.split("**", 2)[1]: call[0][-1].content
        for call in client.calls
    }
    assert "zinc_raw_01" in prompts_by_section["Methods"]
    assert "zinc_raw_13" not in prompts_by_section["Methods"]
    assert "Descriptive results" in prompts_by_section["Results"]
    assert f"earlier in {repeat_origin}" in prompts_by_section["Conclusion"]
    assert LONG_REPEAT[:160] in prompts_by_section["Conclusion"]
    assert LONG_REPEAT not in prompts_by_section["Conclusion"]

    # (b) Persisted receipt records bounded excerpts, subsection, and repeated-sentence sections.
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "pass"
    feedback_by_code = {item["code"]: item for item in receipt["attempts"][0]["feedback"]}

    internal_facts = feedback_by_code["MANUSCRIPT_INTERNAL_TERM_EXPOSED"]["facts"]
    assert len(internal_facts["excerpts"]) == 12
    assert all(len(term) <= 200 for term in internal_facts["excerpts"])
    assert any("zinc_raw_01" in term for term in internal_facts["excerpts"])
    assert any("zinc_raw_12" in term for term in internal_facts["excerpts"])
    assert all("zinc_raw_13" not in term for term in internal_facts["excerpts"])

    callout_facts = feedback_by_code["MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY"]["facts"]
    assert callout_facts["subsection"] == "Descriptive results"
    assert callout_facts["excerpts"] == ["Descriptive results"]

    repeat_facts = feedback_by_code["MANUSCRIPT_REPEATED_SENTENCE"]["facts"]
    assert len(repeat_facts["excerpts"]) == 1
    assert len(repeat_facts["excerpts"][0]) <= 200
    assert repeat_facts["excerpts"][0].startswith(LONG_REPEAT[:160])
    assert "; " in repeat_facts["excerpts"][0]  # Internal semicolon did not split the sentence.
    expected_sections = ["Conclusion"] if repeat_origin == "Conclusion" else ["Discussion", "Conclusion"]
    assert repeat_facts["sections"] == expected_sections
    assert "zinc_raw_01" not in final_draft.scaffold


def test_strict_authority_rejection_passes_bounded_rejected_sentences_to_retry_and_receipt(tmp_path):
    store, records = _evidence_store(tmp_path)
    plan = _plan()
    strict_base = (
        _base_manuscript()
        .replace(
            "These counts summarize ward transfer within the studied cohort.",
            "This study describes baseline characteristics.",
        )
        .replace(
            "The ward transfer count was 24 {evidence:zinc_summary}.",
            "The outcome count was 24 {evidence:zinc_summary}.",
        )
        .replace(
            "The descriptive summary characterizes ward transfer patterns in this cohort.",
            "The prespecified analysis was performed.",
        )
    )
    bad = strict_base.replace(
        "The outcome count was 24 {evidence:zinc_summary}.",
        "See Figure 1 {evidence:zinc_summary}.",
    )
    long_unsupported = (
        "Serum zinc was strongly associated with lower ward transfer risk in every subgroup "
        "across prolonged follow-up windows and remained independently protective even after "
        "unrecorded adjustments that were never part of the executed descriptive protocol."
    )
    assert len(long_unsupported) > 200
    unsupported_candidate = bad.replace(
        "See Figure 1 {evidence:zinc_summary}.",
        f"The outcome count was 24 {{evidence:zinc_summary}}.\n\n{long_unsupported}",
    )
    requests: list[dict[str, tuple[str, ...]]] = []

    def draft(section_repair):
        if section_repair is None:
            return SimpleNamespace(scaffold=bad, writer_error_message=None)
        _, req = section_repair
        requests.append(req)
        scaffold = unsupported_candidate if len(requests) == 1 else strict_base
        return SimpleNamespace(scaffold=scaffold, writer_error_message=None)

    def bind(item):
        store.enforce_evidence_bound_scaffold(item.scaffold, per_step_records=records)
        return _bind_real(store, records, item.scaffold)

    _, binding = run_manuscript_audit_repair(
        draft=draft,
        bind=bind,
        section_errors=lambda _d, b: quality_repair_section_errors(
            b.bound, analysis_plan=plan, repairable_warning_codes=REPAIRABLE_MANUSCRIPT_CODES,
        ),
        findings=[],
        run_dir=tmp_path,
        evidence=store,
    )

    assert audit_manuscript_quality(binding.bound, analysis_plan=plan).status == "pass"
    assert len(requests) == 2
    retry_results = "\n".join(requests[1]["results"])
    assert "MANUSCRIPT_AUDIT_NON_REPAIRABLE" in retry_results
    assert long_unsupported[:160] in retry_results
    assert long_unsupported not in retry_results

    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert [row["status"] for row in receipt["attempts"]] == ["rejected", "pass"]
    rejected_finding = receipt["attempts"][0]["findings"][0]
    assert rejected_finding["code"] == "MANUSCRIPT_AUDIT_NON_REPAIRABLE"
    assert len(rejected_finding["facts"]["excerpts"]) == 1
    assert len(rejected_finding["facts"]["excerpts"][0]) <= 200
    assert rejected_finding["facts"]["excerpts"][0].startswith(long_unsupported[:160])


def test_repair_feedback_serialization_enforces_bounds():
    oversized_terms = [f"term_{i:02d}_" + ("x" * 240) for i in range(20)]
    item = RepairFeedback(
        "MANUSCRIPT_INTERNAL_TERM_EXPOSED",
        "methods",
        {
            "excerpts": oversized_terms,
            "subsection": "Subsection " + ("y" * 240),
            "sections": [f"Section_{i}" for i in range(15)],
        },
    )
    payload = item.as_dict()
    assert len(payload["facts"]["excerpts"]) == 12
    assert all(len(entry) <= 200 for entry in payload["facts"]["excerpts"])
    assert len(payload["facts"]["subsection"]) <= 200
    assert len(payload["facts"]["sections"]) == 12


def test_exhausted_receipt_and_host_fallback_record_exact_remaining_prose_targets(tmp_path):
    store, records = _evidence_store(tmp_path)
    plan = _plan()
    bad = (
        _base_manuscript()
        .replace(
            "Serum zinc was represented by its supplied peak concentration {evidence:zinc_summary}.",
            "Serum zinc used `zinc_peak_24h` {evidence:zinc_summary}.",
        )
        .replace(
            "The cohort comprised 180 ICU stays {evidence:zinc_summary}.\n\n### Descriptive results",
            "See Table 1 {evidence:zinc_summary}.\n\n### Descriptive results",
        )
        .replace(
            "## Conclusion\n\nThe descriptive summary characterizes ward transfer patterns in this cohort.",
            f"## Conclusion\n\n{LONG_REPEAT}\n\n{LONG_REPEAT}",
        )
    )
    token = "{claim:zinc_dist.report_fact_exposure}"
    coverage_finding = SimpleNamespace(
        validator="writer_question_coverage",
        severity="error",
        message="No bound Results sentence for zinc_dist / table:exposure_outcome_distribution / exposure_distribution.",
        detail={
            "reason_code": "writer_question_part_uncovered",
            "step_id": "zinc_dist",
            "product_id": "table:exposure_outcome_distribution",
            "outcome": "exposure_distribution",
            "repair_facts": [
                {
                    "subsection": "Descriptive results",
                    "claim_placeholder": token,
                    "text": "Of the 180 ICU stays in the analysis cohort, 90 (50.00%) had elevated serum zinc",
                }
            ],
        },
    )

    def bind(item):
        scaffold = item.scaffold
        covered = token in scaffold
        if covered:
            scaffold = scaffold.replace(
                token,
                "The analysis cohort included 180 ICU stays {evidence:zinc_summary}.",
            )
        bound_result = _bind_real(store, records, scaffold)
        return SimpleNamespace(
            bound=bound_result.bound,
            numeric_binding_map=bound_result.numeric_binding_map,
            untraced_numerics=bound_result.untraced_numerics,
            question_coverage_findings=() if covered else (coverage_finding,),
        )

    def draft(section_repair):
        if section_repair is None:
            return _Draft(scaffold=bad)
        return _Draft(scaffold=bad)

    run_manuscript_audit_repair(
        draft=draft,
        bind=bind,
        section_errors=lambda _d, b: quality_repair_section_errors(
            b.bound, analysis_plan=plan, repairable_warning_codes=REPAIRABLE_MANUSCRIPT_CODES,
        ),
        findings=[],
        run_dir=tmp_path,
        evidence=store,
    )

    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "exhausted"
    assert receipt["host_fallback"]["status"] == "pass"
    remaining = {item["code"]: item for item in receipt["host_fallback"]["remaining_findings"]}
    assert remaining["MANUSCRIPT_INTERNAL_TERM_EXPOSED"]["facts"]["excerpts"] == ["`zinc_peak_24h`"]
    assert remaining["MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY"]["facts"]["subsection"] == "Cohort characteristics"
    assert remaining["MANUSCRIPT_REPEATED_SENTENCE"]["facts"]["sections"] == ["Conclusion"]
    assert len(remaining["MANUSCRIPT_REPEATED_SENTENCE"]["facts"]["excerpts"][0]) <= 200

