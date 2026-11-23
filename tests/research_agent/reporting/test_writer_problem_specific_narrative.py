from easyicu.research_agent.agents.reporting import WriterAgent
from easyicu.research_agent.reporting.manuscript_sections import (
    _leading_with_analyzed_population,
    manuscript_section_specs,
)
from easyicu.research_agent.schema import CohortDescriptor, ResearchContext


def test_every_writer_section_has_problem_specific_narrative_rules():
    context = ResearchContext(
        research_question="Does signal drift correspond to sensor instability?",
        cohort=CohortDescriptor(cohort_name="sensor_cohort", database="eicu", n_stays=120),
        variables=[],
    )
    writer = WriterAgent(None)
    common = {"context": context, "evidence_ids": (), "evidence_digest": None}
    build_request = _leading_with_analyzed_population(writer._build_section_request, common)

    for spec in manuscript_section_specs():
        messages, _ = build_request(
            section_name=spec.section_name, instruction=spec.instruction, **common,
        )
        prompt = messages[1].content
        assert "PROBLEM-SPECIFIC NARRATIVE RULE:" in prompt, spec.section_name
        assert (
            "Organize the section around the ANALYZED POPULATION above and this question's "
            "time zero, exposure or representation, estimand, and failure modes. "
            "Do not pad the section with generic pipeline praise or sentences that could be "
            "transplanted unchanged into an unrelated ICU study."
        ) in prompt, spec.section_name
        assert (
            "When the primary clinical contrast is unavailable or blocked, state the scientific "
            "boundary once, explain its consequence, and do not repeat the same refusal "
            "throughout the section."
        ) in prompt, spec.section_name
