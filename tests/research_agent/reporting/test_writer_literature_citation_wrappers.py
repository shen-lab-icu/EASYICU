"""Writer citation wrappers must disappear before reader numbering."""

import re

from easyicu.research_agent.agents.reporting import WriterAgent
from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.literature import LiteratureBundle
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.reporting.manuscript_reader import build_manuscript_reader
from easyicu.research_agent.reporting.write_phase import _apply_binding_literature_hygiene
from easyicu.research_agent.schema import ResearchContext


def _literature():
    keys = ("synthetic_source", "synthetic_followup")
    return LiteratureBundle.model_validate({
        "research_question": "Describe a synthetic signal.",
        "citations": [
            {"key": key, "title": title, "authors": ["A. Example"],
             "venue": "Synthetic Reports", "year": "2024"}
            for key, title in zip(keys, ("A synthetic signal study", "A synthetic follow-up study"))
        ],
        "screening_decisions": [
            {"citation_key": key, "source": "synthetic_test", "disposition": "include",
             "evidence_role": "related_context", "rationale": "Synthetic fixture"}
            for key in keys
        ],
    })


def test_writer_output_cannot_produce_brace_wrapped_reader_ordinal(tmp_path):
    context = ResearchContext.model_validate({
        "research_question": "Describe a synthetic signal.",
        "cohort": {"cohort_name": "synthetic", "database": "miiv", "n_stays": 120},
        "variables": [],
    })
    provider_text = "## Introduction\n\nEarlier work described the signal {[@synthetic_source]}."
    writer = WriterAgent(ScriptedMockLLMClient([provider_text]))
    scaffold = writer._call_section(
        section_name="Introduction", instruction="Write the introduction.",
        context=context, evidence_ids=(), evidence_digest=None,
    )
    evidence = EvidenceStore(tmp_path, enforcement_mode="strict")
    bound = evidence.bind_manuscript(scaffold)
    reader = build_manuscript_reader(manuscript=bound, evidence=evidence, literature=_literature())
    reference, = reader["references"]
    paragraph = reader["article_blocks"][-1]["segments"][0]["text"]
    visible = paragraph.replace(f"[@{reference['key']}]", f"[{reference['number']}]")

    assert not re.search(r"\{\[\d+\]\}", visible), "Reader ordinal retained its Writer braces"
    assert scaffold == "## Introduction\n\nEarlier work described the signal [@synthetic_source]."
    assert visible == "Earlier work described the signal [1]."


def test_binding_normalizes_grouped_legacy_citations_and_still_rejects_unknown_keys(tmp_path):
    scaffold = (
        "## Introduction\n\nEarlier work described the signal { [@synthetic_source; @synthetic_followup] }. "
        "An unsupported statement appeared {[@synthetic_unknown]}.\n\n"
        "## Methods\n\nThe setup used {signal labels} and {evidence:synthetic_setup}."
    )
    cleaned = _apply_binding_literature_hygiene(
        scaffold, literature=_literature(), current_evidence_names=("synthetic_setup",),
        evidence=EvidenceStore(tmp_path), run_dir=tmp_path, findings=[],
    )

    assert "signal [@synthetic_source; @synthetic_followup]." in cleaned, (
        "Legacy citation retained its Writer braces"
    )
    assert "unsupported statement" not in cleaned
    assert "{signal labels} and {evidence:synthetic_setup}" in cleaned
