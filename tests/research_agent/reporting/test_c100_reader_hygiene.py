from types import SimpleNamespace

import pandas as pd

from easyicu.research_agent.figures.publication import FigureContract
from easyicu.research_agent.figures.robustness import draw_robustness_coverage
from easyicu.research_agent.reporting import manuscript_figures, manuscript_method_facts
from easyicu.research_agent.reporting.manuscript_audit_repair import remove_unsupported_editorial_prose
from easyicu.research_agent.reporting.manuscript_draft_delivery import render_open_items_appendix
from easyicu.research_agent.reporting.manuscript_figures import ReaderFigureCallout
from easyicu.research_agent.reporting.manuscript_labels import (
    MISSING_READER_LABEL,
    audit_reader_display_labels,
    paper_display_text_projector,
)
from easyicu.research_agent.reporting.manuscript_quality import repair_registered_display_callouts
from easyicu.research_agent.reporting.manuscript_surface import render_reader_manuscript


def test_registered_internal_labels_are_projected_or_reported():
    phenotype = SimpleNamespace(
        name="infection_flag", role="exposure", description="Infection index panel4",
        source_concept="infection_index", observed_domain={},
        clinical_definition=SimpleNamespace(
            definition="Infection index panel4", validation_status="reference_verified",
            database_conformance={},
        ),
    )
    context = SimpleNamespace(variables=[phenotype])
    labels = {"infection_flag": "Recorded infection status"}
    project = paper_display_text_projector(context, labels, language="en", registered_codes=True)
    text = project("Infection index panel4 was used. Status was reference verified.")
    assert "Recorded infection status was used" in text
    assert "reference verified" not in text
    assert {finding.code for finding in audit_reader_display_labels(text, labels, context=context)} == {
        MISSING_READER_LABEL,
    }


def test_registered_specification_label_does_not_leak_into_figure_ticks():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure()
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    draw_robustness_coverage(axis, pd.DataFrame({
        "axis": ["reference_spec", "variant_spec"],
        "spec_label": ["Reference analysis", "Infection index panel4"],
        "total_specs": [1, 1], "converged_specs": [1, 1],
    }), color="#123456")
    ticks = [" ".join(tick.get_text().split()) for tick in axis.get_yticklabels()]
    assert ticks == ["Reference analysis", "Unnamed study label"]


def test_descriptive_caption_names_registered_observed_estimand():
    caption = (
        "The prespecified unadjusted risk difference is comparison minus reference. "
        "It is a descriptive contrast and does not authorize association or causal interpretation."
    )
    contract = FigureContract(
        figure_id="figure:groups", core_claim="Observed event rates", reader_caption=caption,
        source_data=["groups_risk_difference_source_data.csv"],
    )
    projected = getattr(manuscript_figures, "_reader_caption", lambda item: item.reader_caption)(contract)
    assert "observed, unadjusted risk difference" in projected
    assert "causal effect" in projected
    assert "does not authorize association" not in projected
    assert manuscript_figures._reader_caption(contract.model_copy(update={"source_data": []})) == caption


def test_methods_carry_category_definitions_or_an_editorial_item():
    defined = SimpleNamespace(
        name="arrival_route", description="Arrival by scheduled transfer or emergency referral",
        clinical_definition=None, observation_semantics=None,
    )
    missing = SimpleNamespace(name="service_class", description=None, clinical_definition=None, observation_semantics=None)
    table = SimpleNamespace(categorical_variables=("arrival_route", "service_class"))
    context = SimpleNamespace(variables=[defined, missing])
    source = SimpleNamespace(evidence_id="research_context", sha256="a" * 64)
    method = "## Methods\n\n### Variables\n\nCovariates were recorded.\n"
    facts, gaps = getattr(manuscript_method_facts, "category_definition_facts", lambda **_: ((), ()))(
        context=context, source=source, tables=[table], distribution_groups=(),
    )
    manuscript, _ = manuscript_method_facts.place_manuscript_method_facts(method, facts)
    assert "Arrival by scheduled transfer or emergency referral" in manuscript
    assert gaps == ("service_class",)


def test_first_figure_references_follow_the_registered_numbers():
    manuscript = (
        "## Results\n\n### Cohort characteristics\n\nSee Figure 2 {evidence:plot_b}.\n\n"
        "### Primary association\n\nSee Figure 1 {evidence:plot_a}.\n"
    )
    figures = (
        ReaderFigureCallout("Figure 1", "A", "plot_a", "main", "Primary association"),
        ReaderFigureCallout("Figure 2", "B", "plot_b", "main", "Cohort characteristics"),
    )
    ordered, _ = repair_registered_display_callouts(
        manuscript, expected_display_labels=tuple(fig.label for fig in figures), reader_figures=figures,
    )
    assert ordered.index("Figure 1 {evidence:plot_a}") < ordered.index("Figure 2 {evidence:plot_b}")
    assert ordered.count("Figure 1 {evidence:plot_a}") == 1
    assert repair_registered_display_callouts(
        ordered, expected_display_labels=tuple(fig.label for fig in figures), reader_figures=figures,
    )[0] == ordered


def test_duplicate_open_item_has_one_appendix_entry():
    item = {"code": "MANUSCRIPT_REGISTERED_LABEL_REPLACED", "section": "Results", "excerpt_hash": "a" * 64}
    appendix = render_open_items_appendix([item, dict(item)])
    assert appendix.count("MANUSCRIPT_REGISTERED_LABEL_REPLACED") == 1
    distinct = render_open_items_appendix([
        item, {**item, "excerpt_hash": "b" * 64}, {**item, "section": "Methods"},
    ])
    assert distinct.count("MANUSCRIPT_REGISTERED_LABEL_REPLACED") == 3

    first = "We inspected record availability."
    second = "We assessed measurement coverage."
    sentences = (first, first, second)
    _, feedback = remove_unsupported_editorial_prose("## Methods\n\n" + " ".join(sentences), sentences)
    appendix = render_open_items_appendix([
        {"code": change.code, "section": change.path, "excerpt_hash": change.facts.get("excerpt_hash")}
        for change in feedback
    ])
    assert appendix.count("MANUSCRIPT_UNSUPPORTED_NONNUMERIC_PROSE_REMOVED") == 2


def test_conclusion_deduplicates_after_reader_projection():
    repeated = "The observed pattern merits external validation."
    manuscript = (
        "## Conclusion\n\nThe observed pattern merits external validation [^claim_a].\n\n"
        f"{repeated}\n\nThe observed pattern merits external validation in a different setting.\n\n"
        "[^claim_a]: Registered evidence.\n"
    )
    reader = render_reader_manuscript(manuscript)
    assert reader.count(repeated) == 1
    assert "validation in a different setting." in reader
