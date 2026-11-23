"""Reader regressions for declarations, editorial items, and category definitions."""

from types import SimpleNamespace

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.replication.envelope import ReproEnvelope
from easyicu.research_agent.reporting import administrative_authority, manuscript_reader
from easyicu.research_agent.reporting.latex import scaffold_to_latex
from easyicu.research_agent.reporting.manuscript_draft_delivery import append_open_items_appendix
from easyicu.research_agent.reporting.manuscript_labels import (
    MISSING_CATEGORY_DEFINITION,
    audit_reader_display_labels,
    paper_display_text_projector,
)
from easyicu.research_agent.reporting.manuscript_provenance import build_manuscript_provenance
from easyicu.research_agent.reporting.manuscript_sections import disclose_executed_models
from easyicu.research_agent.reporting.manuscript_surface import render_reader_manuscript
from tools import replay_manuscript_gates


def test_host_model_disclosure_uses_administrative_section(tmp_path):
    manuscript = (
        "## Methods\n\nThe device was calibrated.\n\n"
        "## Funding\n\nFunding information is recorded.\n\n"
        "## Conflicts of interest\n\nDeclarations are recorded.\n\n"
        "## Supplementary artifact release\n\nThe release is recorded.\n"
    )
    envelope = ReproEnvelope(run_id="synthetic-run", env_snapshot={})
    for model, provenance in (("probe-3.7", {"display_name": "Probe Model 3.7"}), ("second-probe-4.1", None)):
        envelope.record(
            role="writer", client_name="synthetic-provider", model=model, actual_model=model,
            messages=[], response="", temperature=0, max_tokens=8, requested_seed=None,
            model_provenance=provenance,
        )
    models = getattr(envelope, "executed_model_display_names", envelope.executed_models)()
    place = getattr(administrative_authority, "place_executed_model_disclosure", disclose_executed_models)
    bound = place(manuscript, models)
    assert "## Use of AI tools\n\n" in bound
    assert bound.split("## Funding")[0] == manuscript.split("## Funding")[0]
    assert bound.index("## Conflicts of interest") < bound.index("## Use of AI tools")
    assert bound.index("## Use of AI tools") < bound.index("## Supplementary artifact release")
    text = render_reader_manuscript(bound)
    assert "Probe Model 3.7, second-probe-4.1." in text
    assert "`" not in text
    assert place(bound, models) == bound
    assert not audit_reader_display_labels(bound, {"second-probe-4.1": "Recorder"}, language="en")
    evidence = EvidenceStore(tmp_path, enforcement_mode="strict")
    saved, _, codes = replay_manuscript_gates._numeric_replay(
        bound, "bound", evidence=evidence, steps=[], literature=None,
    )
    assert saved == bound and codes == set()
    legacy = render_reader_manuscript(disclose_executed_models(manuscript, ["legacy-probe-3.7"]))
    assert "legacy-probe-3.7" in legacy.split("## Use of AI tools")[1]
    assert "legacy-probe-3.7" not in legacy.split("## Funding")[0]


def test_open_items_are_a_reader_appendix(tmp_path):
    item = {"code": "MANUSCRIPT_HOST_DEDUPLICATED_REPEATED_SENTENCE", "section": "Methods"}
    genuine_bullet = "- calibration_status (Device): The status was recorded."
    draft = append_open_items_appendix(f"## Methods\n\nThe device was calibrated.\n\n{genuine_bullet}", [item])
    entry = next(line for line in draft.splitlines() if item["code"] in line)
    draft = draft.replace("The device was calibrated.\n", f"The device was calibrated.\n\n{entry}\n", 1)
    draft += "\n## Audit\n\nThe host removed an unbindable sentence.\n"
    instruction = entry.split("): ", 1)[1]
    evidence = EvidenceStore(tmp_path, enforcement_mode="strict")

    blocks = build_manuscript_provenance(manuscript=draft, evidence=evidence)["article_blocks"]
    reader = render_reader_manuscript(draft)
    assert instruction not in reader.split("## Items for the researcher to complete")[0]
    assert instruction in reader.split("## Items for the researcher to complete")[1]
    assert genuine_bullet in reader
    assert not any(instruction in segment["text"] for block in blocks for segment in block.get("segments", []))
    appendix = next(block for block in blocks if block["kind"] == "editorial_appendix")
    assert appendix["items"] == [f"Methods. {instruction}"]
    tex = scaffold_to_latex(markdown=draft, title="Device study", reader_hygiene=True)
    assert instruction not in tex.split(r"\section*{Items for the researcher to complete}")[0]
    assert "The host removed an unbindable sentence" not in tex


def test_registered_label_preserves_existing_qualifier():
    project = paper_display_text_projector(
        None, {"probe_flag": "In-service failure"}, language="en", registered_codes=True,
    )
    assert project("Follow-up ended at in-service probe_flag.") == "Follow-up ended at in-service failure."
    assert project("The difference in probe_flag was measured.") == "The difference in in-service failure was measured."


def test_reader_collapses_immediately_repeated_qualifiers():
    text = (
        "## Methods\n\nIn service in service failures were counted. "
        "Early-onset early-onset faults were observed. "
        "The difference in in-service failures was recorded.\n\n"
        "At room temperature\nroom temperature, the device stabilized.\n\n"
        "```text\nin service in service\n```\n"
    )
    reader = render_reader_manuscript(text)
    assert "In service failures were counted." in reader
    assert "Early-onset faults were observed." in reader
    assert "difference in in-service failures" in reader
    assert "At room temperature, the device stabilized." in reader
    assert "```text\nin service in service\n```" in reader
    assert render_reader_manuscript(reader) == reader


def test_table_category_needs_definitions_even_with_a_variable_description(monkeypatch, tmp_path):
    variable = SimpleNamespace(
        name="arrival_route", description="Route recorded at intake",
        clinical_definition=None, observation_semantics=None, role="other",
        observed_domain={"levels": ["code-x"]},
    )
    context = SimpleNamespace(variables=[variable])
    plan = SimpleNamespace(display_labels={"arrival_route": "Arrival route"}, steps=(), subgroup_analysis_spec=None)
    table = SimpleNamespace(
        caption="Baseline characteristics", columns=("Characteristic", "Overall"),
        rows=(("Arrival route", "code-x"),), notes=(), group_variable=None,
        categorical_variables=("arrival_route",), unlabeled_levels=(("arrival_route", "code-x"),),
    )
    gallery = SimpleNamespace(figures=(), context_notes=())
    monkeypatch.setattr(manuscript_reader, "build_manuscript_tables", lambda **_: (table,))
    monkeypatch.setattr(manuscript_reader, "build_manuscript_figures", lambda **_: gallery)
    monkeypatch.setattr(manuscript_reader, "project_figure_reader_labels", lambda value, **_: value)
    _, _, findings = manuscript_reader.project_and_audit_reader_displays(
        "## Methods\n\nThe intake route was recorded.", plan=plan, context=context,
        records=(), run_dir=tmp_path, language="en",
    )
    assert any(finding.code == MISSING_CATEGORY_DEFINITION and not finding.blocking for finding in findings)
