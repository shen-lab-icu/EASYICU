"""Registered cohort prose survives strict repair and reader projection."""

from dataclasses import replace
from types import SimpleNamespace

from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementMode, EvidenceStore
from easyicu.research_agent.reporting import cohort_and_diagnostic_facts as cohort_facts
from easyicu.research_agent.reporting.descriptive_report_facts import (
    missing_primary_result_facts,
    render_descriptive_report_claims,
    take_question_fact_tokens,
)
from easyicu.research_agent.reporting.manuscript_audit_repair import (
    _required_refill_sections,
    adjudicate_registered_sentences,
)
from easyicu.research_agent.reporting.manuscript_host_convergence import refill_registered_result_sections
from easyicu.research_agent.reporting.manuscript_figures import ManuscriptFigure, reader_figure_text
from easyicu.research_agent.reporting.manuscript_labels import (
    RAW_READER_LABEL,
    audit_reader_display_labels,
    paper_display_text_projector,
)
from easyicu.research_agent.reporting.report_fact import DescriptiveReportFact
from easyicu.research_agent.schema import CohortDescriptor, ConceptDescriptor, ResearchContext


def _baseline_facts(monkeypatch, rows, *, labels=None, context=None):
    table = SimpleNamespace(evidence_id="baseline_table", sha256="digest")
    monkeypatch.setattr(cohort_facts, "_iter_verified_table_one_overall_rows", lambda *_: [
        ("baseline", table, list(enumerate(rows))),
    ])
    return cohort_facts.compile_baseline_distribution_report_facts([], None, labels, context=context)


def test_baseline_omits_unregistered_columns_and_dominant_levels(monkeypatch):
    rows = [
        {"variable": "local_metric", "median": "40", "q25": "30", "q75": "50"},
        {"variable": "local_ward", "category": "opaque_level", "count": "30", "percentage": "75"},
        {"variable": "local_ward", "category": "minority", "count": "10", "percentage": "25"},
        {"variable": "known_metric", "median": "80", "q25": "60", "q75": "90"},
    ]
    (fact,) = _baseline_facts(monkeypatch, rows, labels={
        "known_metric": "Functional score", "local_ward": "Ward category",
        "local_ward=minority": "Other ward",
    })
    assert fact.source_fields == tuple(f"table_one.rows[3].{field}" for field in ("median", "q25", "q75"))
    assert "functional score" in fact.text


def test_projected_baseline_fact_remains_visible_to_primary_coverage(monkeypatch):
    context = SimpleNamespace(variables=[
        ConceptDescriptor(name="admit", description="Admission pathway", dtype="str"),
        ConceptDescriptor(name="derived_metric", source_concept="age", dtype="float64"),
    ])
    rows = [
        {"variable": "admit", "category": "route_x", "count": "30", "percentage": "75"},
        {"variable": "derived_metric", "median": "40", "q25": "30", "q75": "50"},
    ]
    labels = {"admit=route_x": "Emergency referral"}
    facts = _baseline_facts(monkeypatch, rows, labels=labels, context=context)
    projected = render_descriptive_report_claims("## Results\n\n### Cohort characteristics\n", facts)
    bound = paper_display_text_projector(context, labels, language="en", registered_codes=True)(projected)
    assert missing_primary_result_facts(bound, facts) == {}
    assert "emergency referral" in bound and "admission pathway" in bound and "median age" in bound


def test_primary_result_coverage_requests_host_refill():
    error = "- MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE: Registered metric absent."
    assert _required_refill_sections({"abstract": (error,), "results": (error,)}) == ("abstract", "results")


def test_refill_places_every_registered_metric_when_the_writer_omits_abstract_results(monkeypatch):
    monkeypatch.setattr(
        "easyicu.research_agent.reporting.manuscript_host_convergence.prediction_performance_report_facts",
        lambda *args, **kwargs: (),
    )
    facts = tuple(DescriptiveReportFact(
        "Primary outcome", f"The observed outcome count was {count} in the {label} group", "primary_summary",
        "digest", (field,),
    ) for count, label, field in ((40, "comparison", "reference_count"), (60, "study", "study_count")))
    scaffold = "## Abstract\n\n**Background:** Cohort evaluation.\n\n## Results\n\n"
    repaired = refill_registered_result_sections(
        scaffold, sections=("abstract", "results"), primary_result_facts=facts,
        evidence=SimpleNamespace(authoritative_scientific_claims=lambda _: ()), records=(), plan=None, claim_labels={},
    )
    assert missing_primary_result_facts(repaired, facts) == {}
    assert all(repaired.count(fact.scaffold) == 2 for fact in facts)


def test_registered_baseline_callout_is_refilled_before_strict_claim_admission(tmp_path):
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    store.register_text(kind="table", text="variable,group\n", filename="table_one.csv", evidence_id="table_one",
                        description="Registered baseline display", produced_by_step="baseline")
    store.register_json(
        kind="statistic", filename="summary.json", evidence_id="baseline_summary", produced_by_step="baseline",
        description="Registered baseline summary", payload={
            "status": "ok", "analysis_family": "grouped_table_one", "output_files": {"table:table_one": "table_one.csv"},
        },
    )
    step = {"step_id": "baseline", "status": "ok", "evidence_ids": ["table_one", "baseline_summary"]}
    source = (
        "## Results\n\n### Cohort characteristics\n\n"
        "Baseline characteristics were summarized by study group for marker and ward {evidence:baseline_summary}.\n\n"
        "Baseline distributions are presented in Table 1 {evidence:table_one}.\n"
    )
    repaired, _ = adjudicate_registered_sentences(source, evidence=store, per_step_records=[step], run_dir=tmp_path)
    assert "See Table 1 {evidence:table_one}." in repaired
    assert "See Table 1 {evidence:baseline_summary} {evidence:table_one}." in repaired
    assert not store.enforce_evidence_bound_scaffold(repaired, per_step_records=[step])[1]

    summary_cited = source.replace("Table 1 {evidence:table_one}", "Table 1 {evidence:baseline_summary}")
    repaired, _ = adjudicate_registered_sentences(summary_cited, evidence=store, per_step_records=[step], run_dir=tmp_path)
    assert "Baseline distributions are presented" not in repaired

    store.register_text(kind="log", text="Unrelated registration.", filename="unrelated.txt", evidence_id="unrelated",
                        description="Unrelated registered material")
    wrong_kind = source.replace("Table 1 {evidence:table_one}", "Table 1 {evidence:unrelated}")
    repaired, _ = adjudicate_registered_sentences(wrong_kind, evidence=store, per_step_records=[step], run_dir=tmp_path)
    assert "Baseline distributions are presented in Table 1 {evidence:unrelated}." in repaired


def test_source_selection_sentence_routes_to_the_recorded_cohort_owner(tmp_path):
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    context = ResearchContext(
        research_question="How were the synthetic records selected?",
        cohort=CohortDescriptor(cohort_name="Synthetic cohort", database="synthetic", n_stays=80), variables=[],
    )
    store.register_text(
        kind="log", text=context.model_dump_json(), filename="research_context.json", evidence_id="research_context",
        description="Registered study context", producer="pipeline", generation_mode="system",
    )
    source = (
        "## Methods\n\n### Study design and cohort\n\n"
        "## Results\n\n### Cohort characteristics\n\n"
        "No exclusion steps were recorded between the source export and the analysis cohort {evidence:research_context}.\n"
    )
    repaired, _ = adjudicate_registered_sentences(source, evidence=store, per_step_records=[], run_dir=tmp_path)
    assert "### Study design and cohort\n\nThe source export's selection criteria were not documented " in repaired
    assert not store.enforce_evidence_bound_scaffold(repaired, per_step_records=[])[1]


def test_only_exact_host_cohort_facts_are_rehomed_before_strict_admission():
    fact = DescriptiveReportFact(
        "Cohort characteristics", "Applying the selection rule excluded 20 records, leaving 80 records",
        "cohort_flow", "digest", ("excluded", "remaining"), required_result_sections=("Results",),
    )
    wrong = fact.scaffold.replace("20 records", "30 records")
    scaffold = f"## Results\n\n### Cohort characteristics\n\n{fact.scaffold}\n\n{wrong}\n"
    writer, selected = take_question_fact_tokens(scaffold, (fact,))
    assert selected == (fact,)
    assert fact.scaffold not in writer and wrong in writer


def test_data_quality_timestamp_tick_is_distinct_from_the_registered_outcome_code(tmp_path):
    store = EvidenceStore(tmp_path)
    image = store.register_text(kind="figure", text="Synthetic display", filename="audit.png", description="Audit image")
    companion = store.register_text(kind="figure", filename="audit.svg", description="Audit axes", text=(
        '<svg><g id="matplotlib.axis_2"><g id="ytick_1"><text>Event time †</text></g></g></svg>'
    ))
    figure = ManuscriptFigure(image.evidence_id, image.relative_path, "Audit", "supplementary", image.sha256,
                              panel_roles=("data_quality",))
    context = SimpleNamespace(variables=[
        ConceptDescriptor(name="event", description="Recorded endpoint", dtype="int64"),
        ConceptDescriptor(name="event_time", description="Elapsed follow-up", source_concept="elapsed", dtype="float64",
                          role="time"),
    ])
    labels = {"event": "Recorded endpoint", "event_time": "Elapsed follow-up"}
    records = (image, companion)
    typed_ticks = reader_figure_text((figure,), records, tmp_path, labels)
    assert audit_reader_display_labels("", labels, context=context, figure_labels=typed_ticks, language="en") == ()
    ordinary_ticks = reader_figure_text((replace(figure, panel_roles=("descriptive_result",)),), records, tmp_path, labels)
    assert any(finding.code == RAW_READER_LABEL for finding in audit_reader_display_labels(
        "", labels, context=context, figure_labels=ordinary_ticks, language="en",
    ))
