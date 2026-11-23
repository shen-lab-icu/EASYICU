from dataclasses import replace
from types import SimpleNamespace

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.reporting.manuscript_figures import ManuscriptFigure, reader_figure_text
from easyicu.research_agent.reporting.manuscript_labels import (
    RAW_READER_LABEL,
    ReaderFigureText,
    audit_reader_display_labels,
)
from easyicu.research_agent.schema import ConceptDescriptor


def test_wrapped_timestamp_ticks_use_registered_names_without_hiding_codes(tmp_path):
    timestamp = "Time from ICU admission to in-hospital death"
    labels = {
        "death": "In-hospital mortality",
        "death_time_hours": timestamp,
        "age": "Age at admission",
        "charlson_mean": "Comorbidity index",
        "sofa2_liver_max": "Peak liver organ dysfunction score",
        "adm=med": "Medical admission",
    }
    context = SimpleNamespace(variables=[
        ConceptDescriptor(name="death", description="Recorded endpoint", dtype="int64", role="outcome"),
        ConceptDescriptor(
            name="death_time_hours", description=timestamp, source_concept="death", dtype="float64", role="time",
        ),
    ])
    store = EvidenceStore(tmp_path)
    image = store.register_text(kind="figure", text="Synthetic image", filename="audit.png", description="Image")
    svg = store.register_text(kind="figure", filename="audit.svg", description="Audit axes", text=(
        '<svg><g id="matplotlib.axis_2">'
        '<g id="ytick_1"><g id="text_1"><text>Time from ICU admission</text><text>to in-hospital death</text></g></g>'
        '<g id="ytick_2"><g id="text_2"><text>Time from ICU admission</text><text>to in-hospital death †</text></g></g>'
        '</g></svg>'
    ))
    figure = ManuscriptFigure(image.evidence_id, image.relative_path, "Audit", "supplementary", image.sha256,
                              panel_roles=("data_quality",))

    def audit(*texts):
        return audit_reader_display_labels("", labels, context=context, figure_labels=texts, language="en")

    for key, text in (
        ("charlson_mean", "charlson_mean"),
        ("sofa2_liver_max", "sofa2_liver_max"),
        ("adm=med", "adm=med"),
        ("death", ReaderFigureText("death", is_variable_axis=True)),
        ("death_time_hours", ReaderFigureText("death_time_hours", is_variable_axis=True)),
        ("age", ReaderFigureText("age: RCS instead of linear adjustment")),
    ):
        assert any(finding.key == key and finding.code == RAW_READER_LABEL and finding.blocking
                   for finding in audit(text)), key
    ordinary = replace(figure, panel_roles=("descriptive_result",))
    assert any(finding.key == "death" and finding.code == RAW_READER_LABEL
               for finding in audit(*reader_figure_text((ordinary,), (image, svg), tmp_path, labels)))
    ticks = reader_figure_text((figure,), (image, svg), tmp_path, labels)
    assert audit(*ticks) == ()
    assert [tick.text for tick in ticks] == [timestamp, f"{timestamp} †"]
