from types import SimpleNamespace

from easyicu.research_agent.reporting.manuscript_audit_repair import _SENTENCE_EDITING
from easyicu.research_agent.reporting.manuscript_host_convergence import deduplicate_repeated_sentences
from easyicu.research_agent.reporting.manuscript_labels import paper_language_display_labels
from easyicu.research_agent.reporting.manuscript_provenance import _reader_blocks
from easyicu.research_agent.reporting.manuscript_surface import render_reader_manuscript, repeated_reader_sentences
from easyicu.research_agent.reporting.manuscript_tables import _group_columns


def test_short_repeated_sentence_across_sections_is_detected_and_removed():
    sentence = "The recorded pattern remained uncertain."
    text = f"## Results\n\n{sentence}\n\n## Discussion\n\n{sentence}\n"
    assert repeated_reader_sentences({"Results": sentence, "Discussion": sentence})
    repaired, actions = deduplicate_repeated_sentences(text, ops=_SENTENCE_EDITING)
    assert repaired.count(sentence) == 1
    assert actions
    different = "## Results\n\nThe recorded value was 20 units.\n\n## Discussion\n\nThe recorded value was 30 units.\n"
    repaired, _ = deduplicate_repeated_sentences(different, ops=_SENTENCE_EDITING)
    assert "20 units" in repaired and "30 units" in repaired


def test_orphan_evidence_wrapper_is_removed_from_both_reader_views():
    text = "## Results\n\nThe result was recorded. {[1]} A citation remains [2]."
    assert "{[1]}" not in render_reader_manuscript(text)
    blocks = _reader_blocks(text)
    visible = " ".join(segment["text"] for block in blocks for segment in block["segments"])
    assert "{[1]}" not in visible
    assert "[2]" in visible


def test_raw_variable_label_resolves_from_dictionary_for_table():
    variable = SimpleNamespace(name="foo", description="Synthetic measurement", source_concept=None,
                               observation_semantics=None, clinical_definition=None, observed_domain={})
    context = SimpleNamespace(variables=[variable])
    labels = paper_language_display_labels(context, {"foo": "foo"}, include_unlabeled=False)
    spec = SimpleNamespace(group_levels=[], group_by="foo", p_values_required=False,
                           variables=[SimpleNamespace(name="foo", levels=[], summary="mean_sd")])
    source = [dict(variable="foo", category="", group="Overall", denominator_n="20",
                   standardized_mean_difference="", mean="4", sd="2", missing_n="0", missing_pct="0")]
    _, rows = _group_columns(labels, spec, source, [])
    assert rows[1][0] == "Synthetic measurement, mean (SD)"
    assert not rows[1][0].startswith("foo")
