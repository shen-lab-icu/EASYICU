from types import SimpleNamespace

import pytest

from easyicu import official_demo_sources
from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementMode, EvidenceStore
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.manuscript_finding_classes import (
    classify_finding,
    has_unbound_prose_numbers,
)
from easyicu.research_agent.reporting.manuscript_quality import audit_manuscript_quality
from easyicu.research_agent.reporting.manuscript_source_name import (
    ensure_registered_source_database_facts,
)
from easyicu.research_agent.schema import (
    CohortDescriptor,
    CritiqueReport,
    ResearchContext,
)


@pytest.fixture
def bound_source(monkeypatch):
    release = SimpleNamespace(
        id="example_demo_v3_2",
        title="Example Registry Demo",
        version="3.2",
        database="example",
        landing_page="https://archive.example/release/",
        archive_sha256="a" * 64,
    )
    monkeypatch.setattr(official_demo_sources, "SOURCE_BY_ID", {release.id: release})
    context = ResearchContext(
        research_question="How did the example signal vary within ICU stays?",
        variables=[],
        cohort=CohortDescriptor(
            cohort_name="Synthetic study",
            database=release.database,
            n_stays=120,
            provenance={"source_identity": {
                "database": release.database,
                "registration_id": "private_registration",
                "source_id": release.id,
                "version": release.version,
                "archive_sha256": release.archive_sha256,
            }},
        ),
    )
    return context, release


def _project(text, context, *, language="en"):
    return ensure_registered_source_database_facts(
        text, database=context.cohort.database, context=context, language=language,
    )[0]


def test_registered_demo_replaces_writer_source_statements(bound_source, tmp_path, monkeypatch):
    context, release = bound_source
    draft = (
        "# A descriptive study\n\n**Data source:** Invented archive\n\n"
        "## Abstract\n\n**Methods:** We described variation within stays.\n\n"
        "**Data source:** Invented archive\n\n**Results:** Measurements varied.\n\n"
        "## Methods\n\n### Study design and cohort\n\n"
        "Data source: Invented archive.\n\nWe included eligible admissions.\n"
        "\n### Data source\n\nAn Invented archive supplied the study export.\n"
    )
    rendered = _project(draft, context)
    title, abstract, methods = rendered.split("## ", maxsplit=2)
    for part in (title, abstract, methods):
        assert release.title in part
        assert release.id in part
        assert release.version in part
        assert "official" in part.lower()
        assert "archive.example" in part
        assert "ICU stay" in part
    assert "Invented archive" not in rendered
    assert "private_registration" not in rendered
    assert "We described variation within stays." in abstract
    assert "We included eligible admissions." in methods
    assert _project(rendered, context) == rendered
    assert not has_unbound_prose_numbers(rendered)

    mode = EvidenceEnforcementMode.STRICT
    evidence = EvidenceStore(tmp_path, enforcement_mode=mode)
    # Supply the synthetic runner record directly. The manuscript's evidence
    # and numeric binding still operate against the real registered store.
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer, "authoritative_writer_records",
        lambda self, records, **kwargs: records,
    )
    summary = {"cohort_n": context.cohort.n_stays}
    evidence.register_json(
        kind="statistic", description="Synthetic cohort summary", payload=summary,
        filename="signal_summary.json", evidence_id="signal_summary", produced_by_step="signal_audit",
    )
    evidence.register_step_summary_numerics(step_id="signal_audit", evidence_id="signal_summary", summary=summary)
    records = [{
        "step_id": "signal_audit", "status": "ok", "step_summary": summary,
        "step_summary_evidence_id": "signal_summary", "evidence_ids": ["signal_summary"],
    }]
    strict_draft = draft.replace(
        "Measurements varied.", f"The analysis included {context.cohort.n_stays} ICU stays {{evidence:signal_summary}}.",
    )
    binding = write_phase._bind_and_review_manuscript(
        SimpleNamespace(_evidence_enforcement_mode=mode),
        critic=SimpleNamespace(review_manuscript=lambda **_: CritiqueReport(status="pass", reviewer="synthetic")),
        evidence=evidence,
        findings=[],
        literature=None,
        per_step_records=records,
        current_evidence_names=["signal_summary"],
        scaffold=strict_draft,
        writer_error_message=None,
        writer_probe_mode=False,
        writer_probe_failed_steps=[],
        run_dir=tmp_path,
        reader_display_labels={},
        manuscript_language="en",
        context=context,
    )
    assert not binding.untraced_numerics
    assert binding.numeric_binding_map
    assert release.id in (tmp_path / "manuscript_reader.md").read_text(encoding="utf-8")
    assert "Invented archive" not in binding.bound


def test_demo_audit_requires_visible_registered_identifier_in_methods(bound_source):
    context, release = bound_source
    draft = (
        "# A descriptive study\n\n## Abstract\n\n**Methods:** We studied ICU stays.\n\n"
        "## Methods\n\nWe analyzed an export.\n\n"
        f"<!-- {release.id} -->\n"
    )
    code = "MANUSCRIPT_REGISTERED_DEMO_SOURCE_MISSING"
    before = audit_manuscript_quality(draft, context=context)
    assert any(finding.code == code and finding.section == "Methods" for finding in before.findings)
    assert classify_finding(code).finding_class == "editorial"
    after = audit_manuscript_quality(_project(draft, context), context=context)
    assert all(finding.code != code for finding in after.findings)


def test_unverified_official_identity_does_not_create_official_release(bound_source):
    context, release = bound_source
    context.cohort.provenance["source_identity"]["archive_sha256"] = "b" * 64
    draft = "# A descriptive study\n\n## Methods\n\nWe described variation within stays.\n"
    assert release.title not in _project(draft, context)
