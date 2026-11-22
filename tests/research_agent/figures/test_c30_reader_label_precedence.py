"""Reader wording keeps supplied labels ahead of registered names."""

from types import SimpleNamespace

from easyicu.concept import catalog
from easyicu.research_agent.figures.display_labels import figure_language_labels
from easyicu.research_agent.reporting.manuscript_labels import paper_language_display_labels


def test_english_source_description_precedes_a_registered_name(monkeypatch):
    monkeypatch.setattr(
        catalog, "CONCEPT_DICTIONARY", {"synthetic_marker": ("Registry name", "合成")}
    )
    labels = figure_language_labels(
        {"synthetic_marker": "合成"}, {"synthetic_marker": "Given Name"}
    )
    assert labels == {"synthetic_marker": "Given name"}


def test_supplied_label_matching_identifier_is_not_replaced(monkeypatch):
    monkeypatch.setattr(catalog, "CONCEPT_DICTIONARY", {"marker": ("Registry name", "合成")})
    variable = SimpleNamespace(
        name="marker", description="Alternative description",
        source_concept="marker", role="lab",
    )
    context = SimpleNamespace(variables=[variable])
    assert paper_language_display_labels(context, {"marker": "marker"}) == {
        "marker": "marker"
    }
