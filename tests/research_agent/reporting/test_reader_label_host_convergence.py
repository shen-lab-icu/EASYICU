from easyicu.research_agent.reporting.manuscript_labels import (
    audit_reader_display_labels,
    extract_recorded_definitions,
    host_recorded_definition_sentence,
)
from easyicu.research_agent.schema import ConceptDescriptor, ResearchContext


def test_host_definition_uses_registered_name_in_reader_prose():
    definition = "Elapsed time from referral to clinical review"
    context = ResearchContext.model_validate({
        "research_question": "How long does clinical review take?",
        "cohort": {"cohort_name": "synthetic", "database": "synthetic", "n_stays": 20},
        "variables": [ConceptDescriptor(name="interval", dtype="float", description=definition)],
    })
    labels = {"interval": "Referral delay"}
    (concept,) = extract_recorded_definitions(context, plan={"display_labels": labels})
    sentence = host_recorded_definition_sentence(concept, section="Methods", evidence_id="definition")

    assert sentence == (
        f"For this analysis, referral delay followed the recorded dictionary definition: "
        f"“{definition}” {{evidence:definition}}."
    )
    assert not audit_reader_display_labels(f"## Methods\n\n{sentence}", labels, context=context)
    assert any(finding.blocking for finding in audit_reader_display_labels(
        "## Methods\n\nThe interval was defined in the protocol.", labels, context=context,
    ))
