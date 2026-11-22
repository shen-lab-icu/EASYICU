"""Synthetic manuscript prose, display text, and grouped-table contracts."""

from types import SimpleNamespace

from easyicu.research_agent.contracts.manuscript_tables import GroupedSummaryLayout
from easyicu.research_agent.reporting import manuscript_labels, manuscript_tables


def test_grouped_summary_resolves_levels_only_inside_the_declared_scope():
    body = GroupedSummaryLayout.model_validate({
        "layout": "grouped_summary",
        "group_variable": "care_stream",
        "groups": [
            {"prefix": "left", "label": "1", "level": "1", "n": 20},
            {"prefix": "right", "label": "2", "level": "2", "n": 30},
        ],
    })
    labels = {
        "wrong_stream=1": "Second scope",
        "care_stream=1": "Ward pathway",
        "care_stream=2": "Direct pathway",
    }
    counts = []
    columns, _ = manuscript_tables._grouped_summary(labels, body, [], counts)
    assert columns[1:3] == ("Ward pathway (n = 20)", "Direct pathway (n = 30)")
    assert [column for _, column, _ in counts] == ["Ward pathway", "Direct pathway"]


def test_reader_scan_covers_prose_tables_captions_and_figure_labels():
    labels = {
        "care_stream": "Referral pathway",
        "care_stream=1": "Ward pathway",
        "care_stream=2": "Direct pathway",
        "care_stream=fastlane": "Rapid review",
        "facility_metric": "Facility score",
    }
    context = SimpleNamespace(variables=[
        SimpleNamespace(name="care_stream", observed_domain={"levels": [1, 2, 3, "fastlane"]}),
    ])
    findings = manuscript_labels.audit_reader_display_labels(
        "## Results\nThe facility_metric increased from 1 to 2. Group 1 was compared with 2.\n"
        "Referral pathway 3 was rare. See Figure 1.\n\n"
        "## Audit\nThe facility_metric is an audit-only key.",
        labels,
        context=context,
        group_scopes=("care_stream",),
        tables=(SimpleNamespace(
            caption="Counts by care_stream",
            columns=("Characteristic", "1 (n = 20)"),
            rows=(("fastlane", "2"),),
            notes=("Variance estimator cluster_robust.",),
            group_variable="care_stream",
        ),),
        figure_captions=("Estimates for fastlane.",),
        figure_labels=("care_stream", "cluster_robust", "fastlane", "1"),
    )
    observed = {(f.surface, f.key, f.blocking) for f in findings}
    assert observed >= {
        ("prose", "facility_metric", True),
        ("prose", "care_stream=1", True),
        ("prose", "care_stream=2", True),
        ("prose", "care_stream=3", False),
        ("table caption", "care_stream", True),
        ("table header", "care_stream=1", True),
        ("table cell", "care_stream=fastlane", True),
        ("table note", "cluster_robust", True),
        ("figure caption", "care_stream=fastlane", True),
        ("figure label", "care_stream", True),
        ("figure label", "cluster_robust", True),
        ("figure label", "care_stream=fastlane", True),
        ("figure label", "care_stream=1", True),
    }
    assert not any(f.surface == "table cell" and f.key == "care_stream=2" for f in findings)
    assert not manuscript_labels.audit_reader_display_labels(
        "## Results\nThe Facility score increased from 1 to 2. See Figure 1.\n"
        "## Audit\nThe facility_metric is an audit-only key.",
        labels,
        context=context,
        group_scopes=("care_stream",),
    )


def test_reader_delivery_blocks_registered_keys_and_surfaces_missing_names(tmp_path):
    import pytest

    from easyicu.research_agent.authority.evidence_store import EvidenceStore
    from easyicu.research_agent.reporting.manuscript_provenance import ManuscriptProvenanceError
    from easyicu.research_agent.reporting.manuscript_reader import build_manuscript_reader
    from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, ConceptDescriptor

    plan = AnalysisPlan(
        research_question="How does the synthesized transfer pathway vary?",
        steps=[AnalysisStep(step_id="summary", intent="Summarize invented aggregates",
                            expected_outputs=["table:summary"])],
        display_labels={"facility_metric": "Facility score", "care_stream": "Referral pathway"},
    )
    context = SimpleNamespace(variables=[
        ConceptDescriptor(
            name="care_stream", dtype="str", description="Referral pathway",
            observed_domain={"levels": ["fastlane"]},
        ),
    ])
    evidence = EvidenceStore(tmp_path)
    with pytest.raises(ManuscriptProvenanceError, match="registered display label"):
        build_manuscript_reader(
            manuscript="## Results\n\nThe facility_metric was described.",
            plan=plan, evidence=evidence, context=context,
        )
    payload = build_manuscript_reader(
        manuscript="## Results\n\nReferral pathway fastlane was described.",
        plan=plan, evidence=evidence, context=context,
    )
    assert [item["code"] for item in payload["reader_label_findings"]] == [
        "MANUSCRIPT_DISPLAY_LABEL_MISSING",
    ]


def test_delivery_audits_the_registered_svg_axis_using_its_variable_scope(tmp_path):
    import json

    import pytest

    from easyicu.research_agent.authority.evidence_store import EvidenceStore
    from easyicu.research_agent.reporting import manuscript_reader
    from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep

    evidence = EvidenceStore(tmp_path)

    def register(name, content, kind, *, inputs=(), **metadata):
        path = tmp_path / name
        path.write_bytes(content)
        return evidence.register_file(
            kind=kind, description="Invented reader exhibit", source_path=path,
            producer="runner", generation_mode="deterministic_standard",
            produced_by_step="render", metadata=metadata, inputs=list(inputs),
        )

    contract = register("out.figure_contract.json", json.dumps({
        "figure_id": "figure:out", "core_claim": "Invented summaries",
        "reader_caption": "Counts by referral pathway",
        "panels": [{"panel_id": "A", "title": "Results", "claim": "Invented summaries",
                    "role": "descriptive_result", "metadata": {"placement": "main"}}],
    }).encode(), "log")
    register("out.png", b"Invented image", "figure", inputs=(contract.evidence_id,),
             contract_evidence_id=contract.evidence_id)
    register("out.svg", b"""
      <svg xmlns="http://www.w3.org/2000/svg">
        <g id="matplotlib.axis_1">
          <g id="xtick_1"><text>1</text></g><g id="text_2"><text>Referral pathway</text></g>
        </g>
        <g id="matplotlib.axis_2">
          <g id="ytick_1"><text>2</text></g><g id="text_4"><text>Count</text></g>
        </g>
      </svg>
    """, "figure", inputs=(contract.evidence_id,), contract_evidence_id=contract.evidence_id)
    plan = AnalysisPlan(
        research_question="Which pathway was recorded?",
        steps=[AnalysisStep(step_id="render", intent="Render aggregate results", expected_outputs=["figure:out"])],
        display_labels={"care_stream": "Referral pathway", "care_stream=1": "Ward pathway",
                        "care_stream=2": "Direct pathway"},
    )
    with pytest.raises(manuscript_reader.ManuscriptRegisteredLabelLeak) as caught:
        manuscript_reader.build_manuscript_reader(
            manuscript="## Results\n\nRecorded group totals are displayed.",
            plan=plan, evidence=evidence,
        )
    assert caught.value.findings == (manuscript_labels.ReaderLabelFinding(
        "figure label", "care_stream=1", manuscript_labels.RAW_READER_LABEL,
    ),)
