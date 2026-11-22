"""The same phonetic rule serves Writer cleanup and bound reader prose."""

import re

from easyicu.research_agent.reporting import manuscript_surface as surface


def test_post_binding_article_repairs_preserve_reader_numbers_and_markup():
    manuscript = (
        "## Results\n\n"
        "An sample marker appeared in a hour, in an unit, and on a MRI scan. "
        "An *isotope* was detected and a **ultrasound** was performed. "
        "The team used an one-stage design and a X-ray. "
        "Table A illustrates the result for Grade A events. "
        "See [the methods](https://example.invalid/a-hour) and [@a_mri]. "
        "One estimate was 12.5%.\n"
    )
    reader = surface.render_reader_manuscript(manuscript)
    assert "A sample marker appeared in an hour, in a unit, and on an MRI scan." in reader
    assert "An *isotope*" in reader
    assert "an **ultrasound**" in reader
    assert "a one-stage design and an X-ray" in reader
    assert "Table A illustrates the result for Grade A events." in reader
    assert "(https://example.invalid/a-hour) and [@a_mri]" in reader
    assert re.findall(r"\d+(?:\.\d+)?", reader) == re.findall(r"\d+(?:\.\d+)?", manuscript)


def test_writer_and_reader_share_auditable_phonetic_rule():
    assert surface.indefinite_article("hour of observation") == "an"
    assert surface.indefinite_article("unit of analysis") == "a"
    assert surface.indefinite_article("MRI scan") == "an"
    assert surface.indefinite_article("patient-level model") == "a"
    assert surface.indefinite_article("NASA study") == "a"
    assert surface.indefinite_article("HER2 assay") == "a"
    draft = "An synthetic marker was used for a hour."
    repaired, audit = surface.repair_indefinite_articles(draft)
    assert repaired == "A synthetic marker was used for an hour."
    assert len(audit) == 2
    assert surface.repair_indefinite_articles(repaired) == (repaired, ())


def test_writer_normalizes_an_article_before_sealing_the_section():
    from easyicu.research_agent.agents.reporting import WriterAgent
    from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
    from easyicu.research_agent.schema import ResearchContext

    context = ResearchContext.model_validate({
        "research_question": "Describe an invented marker.",
        "cohort": {"cohort_name": "invented", "database": "miiv", "n_stays": 100},
        "variables": [],
    })
    writer = WriterAgent(ScriptedMockLLMClient([
        "## Methods\n\nAn sample marker was observed during a hour. {evidence:summary}",
    ]))
    assert writer._call_section(
        section_name="Methods", instruction="Describe the generic measurement.",
        context=context, evidence_ids=("summary",), evidence_digest=None,
    ) == "## Methods\n\nA sample marker was observed during an hour. {evidence:summary}"
