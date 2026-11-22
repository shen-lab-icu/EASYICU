"""Failing-first tests for U22 recorded-definition host ownership, repair, and dictionary-absent draft delivery."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementError,
    EvidenceEnforcementMode,
    EvidenceStore,
)
from easyicu.research_agent.literature import (
    CitationRecord,
    LiteratureBundle,
    LiteratureScreeningDecision,
)
from easyicu.research_agent.reporting import manuscript_finding_classes as mfc
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.administrative_authority import (
    render_manuscript_administrative_sections,
)
from easyicu.research_agent.reporting.manuscript_audit_repair import (
    REPAIRABLE_MANUSCRIPT_CODES,
    run_manuscript_audit_repair,
)
from easyicu.research_agent.reporting.manuscript_draft_delivery import (
    OPEN_ITEMS_APPENDIX_HEADING,
    evaluate_editorial_draft_eligibility,
)
from easyicu.research_agent.reporting.manuscript_labels import (
    recorded_definition_section_errors,
)
from easyicu.research_agent.reporting.manuscript_method_facts import (
    project_source_method_facts,
)
from easyicu.research_agent.reporting.manuscript_sections import (
    quality_repair_section_errors,
)
from easyicu.research_agent.reporting.readiness import write_readiness_artifacts
from easyicu.research_agent.research_context.clinical_definition import (
    ClinicalDefinitionReference,
)
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ConceptDescriptor,
    CritiqueReport,
    ObservationSemantics,
    ResearchContext,
    ValidationFinding,
)

from tests.support.manuscript_delivery import draft_outcome, record_synthetic_draft_render


def _literature(question: str) -> LiteratureBundle:
    return LiteratureBundle(
        research_question=question,
        citations=[
            CitationRecord(
                key="synth_2025",
                title="Synthetic observational cohort reporting standards",
                authors=["Synthetic, A."],
                year="2025",
                venue="Journal of Synthetic Methods",
                doi="10.1000/synthetic.2025",
            )
        ],
        screening_decisions=[
            LiteratureScreeningDecision(
                citation_key="synth_2025",
                source="synthetic_search",
                disposition="include",
                evidence_role="related_context",
                rationale="Synthetic methodological reference.",
            )
        ],
    )


def _setup_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    context: ResearchContext,
    plan: AnalysisPlan,
    register_context: bool = True,
    register_plan: bool = True,
):
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    if register_context:
        store.register_json(
            kind="log",
            description="Frozen synthetic research context",
            payload=context.model_dump(mode="json"),
            filename="research_context.json",
            evidence_id="research_context",
            producer="pipeline",
            generation_mode="system",
        )
    if register_plan:
        store.register_json(
            kind="log",
            description="Registered synthetic analysis plan",
            payload=plan.model_dump(mode="json"),
            filename="analysis_plan.json",
            evidence_id="analysis_plan",
            producer="planner",
            generation_mode="system",
        )
    summary = {"cohort_n": 240, "events": 36, "auroc": 0.78}
    store.register_json(
        kind="statistic",
        description="Synthetic summary statistics",
        payload=summary,
        filename="metric_summary.json",
        evidence_id="metric_summary",
        produced_by_step="step_primary",
    )
    store.register_step_summary_numerics(
        step_id="step_primary",
        evidence_id="metric_summary",
        summary=summary,
    )
    records = [
        {
            "step_id": "step_primary",
            "status": "ok",
            "step_summary": summary,
            "step_summary_evidence_id": "metric_summary",
            "evidence_ids": ["metric_summary"],
        }
    ]
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer,
        "authoritative_writer_records",
        lambda self, recs, **kwargs: recs,
    )
    literature = _literature(context.research_question)
    findings: list[ValidationFinding] = []
    pipeline = SimpleNamespace(
        _evidence_enforcement_mode=EvidenceEnforcementMode.STRICT,
        _enable_causal_audit=False,
        _enable_reporting_checklist=False,
        _enable_reviewer_round=False,
        _reporting_checklist_names=(),
        _benchmark_task_kind=None,
    )
    critique_pass = CritiqueReport(reviewer="synthetic", status="pass")
    evidence_names = tuple(
        eid
        for eid, enabled in (
            ("metric_summary", True),
            ("research_context", register_context),
            ("analysis_plan", register_plan),
        )
        if enabled
    )

    def bind(item):
        return write_phase._bind_and_review_manuscript(
            pipeline,
            critic=SimpleNamespace(review_manuscript=lambda **_: critique_pass),
            evidence=store,
            findings=findings,
            literature=literature,
            per_step_records=records,
            current_evidence_names=item.current_evidence_names,
            scaffold=item.scaffold,
            writer_error_message=item.writer_error_message,
            writer_probe_mode=False,
            writer_probe_failed_steps=(),
            run_dir=tmp_path,
            reader_display_labels=dict(plan.display_labels or {}),
            manuscript_language="en",
            context=context,
            plan=plan,
            reader_tables=(),
        )

    def section_errors(_draft, binding):
        return quality_repair_section_errors(
            binding.bound,
            analysis_plan=plan,
            repairable_warning_codes=REPAIRABLE_MANUSCRIPT_CODES,
            expected_primary_result_facts=binding.primary_result_facts,
            expected_display_labels=(),
            reader_display_labels=dict(plan.display_labels or {}),
            expected_baseline_mentions={},
        )

    def make_draft(scaffold_text: str):
        projected, _ = project_source_method_facts(
            scaffold_text, evidence=store, per_step_records=records,
        )
        return write_phase._DraftStageResult(
            current_verified_evidence_records=store.current_verified_records(records),
            current_evidence_names=evidence_names,
            manuscript_packet=None,
            writer_error_message=None,
            scaffold=projected,
        )

    return store, records, findings, evidence_names, bind, section_errors, make_draft


def _base_scaffold(
    *,
    abstract_methods: str,
    intro_body: str,
    variables_body: str,
    discussion_body: str,
) -> str:
    body = f"""# Synthetic evaluation of clinical definitions in a retrospective ICU cohort

**Keywords:** synthetic study, clinical definition, cohort, evaluation, retrospective analysis

## Abstract

**Background:** Transparent concept definitions support reproducible ICU cohort studies [@synth_2025].

**Methods:** {abstract_methods}

**Results:** The cohort comprised 240 ICU stays and 36 outcome events {{evidence:metric_summary}}.

**Conclusions:** This study describes baseline characteristics. Independent validation is required.

## Introduction

{intro_body}

## Methods

### Study design and cohort
We conducted a retrospective analysis of adult ICU stays [@synth_2025] {{evidence:metric_summary}}.

### Variables
{variables_body}

### Statistical analysis
The adjustment set comprised baseline age and baseline sex {{evidence:metric_summary}}.

### Software and reproducibility
Analyses ran using versioned host scripts and registered evidence artifacts {{evidence:metric_summary}}.

## Results

### Cohort characteristics
The analysis cohort comprised 240 ICU stays {{evidence:metric_summary}}.

### Model performance
Overall model discrimination was AUROC 0.78 in the analysis cohort {{evidence:metric_summary}}.

### Secondary analyses
The observed outcome event count was 36 in the cohort {{evidence:metric_summary}}.

## Discussion

{discussion_body}

## Limitations

Independent external validation is required in separate cohorts [@synth_2025].

## Conclusion

The prespecified analysis was performed. Independent validation is required.
"""
    return body + "\n" + render_manuscript_administrative_sections(None)


def _plan(
    question: str,
    *,
    display_labels: dict[str, str] | None = None,
    inputs: list[str] | None = None,
) -> AnalysisPlan:
    return AnalysisPlan(
        research_question=question,
        analysis_type="prediction_model",
        display_labels=display_labels or {},
        steps=[
            AnalysisStep(
                step_id="step_primary",
                intent="Evaluate synthetic clinical score discrimination for synthetic ward transfer.",
                planned_analysis_role="primary",
                scientific_action_id="prediction.discrimination_calibration",
                expected_outputs=["table:prediction_scores", "table:model_performance"],
                inputs=inputs or ["cohort:analysis_cohort"],
            )
        ],
    )


def test_recorded_definition_paraphrase_is_repaired_by_host_and_repair_request_names_sentence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dictionary has definition with threshold/inequality/unit/window; writer paraphrases in Methods/Abstract/Discussion."""
    sealed_def = "Acute organ score >= 2.0 points within 24 hours of ICU admission"
    context = ResearchContext(
        research_question="Evaluate organ alert score and ward transfer in synthetic ICU stays.",
        cohort=CohortDescriptor(cohort_name="synthetic_ward", database="synthetic", n_stays=240),
        primary_exposure="organ_alert",
        target_outcome="ward_transfer",
        variables=[
            ConceptDescriptor(
                name="organ_alert",
                dtype="bool",
                description=sealed_def,
                unit="points",
                analysis_window="icu_admission[0,24]h",
            ),
            ConceptDescriptor(
                name="ward_transfer",
                dtype="bool",
                description="recorded ward transfer",
            ),
        ],
    )
    plan = _plan(
        context.research_question,
        display_labels={"organ_alert": sealed_def, "ward_transfer": "ward transfer"},
    )
    store, _records, findings, _evidence_names, bind, section_errors, make_draft = _setup_run(
        tmp_path, monkeypatch, context=context, plan=plan,
    )

    scaffold = _base_scaffold(
        abstract_methods=(
            "We evaluated organ alert, defined as an acute organ score of at least 2.0 points during the first day "
            "{evidence:research_context} {evidence:metric_summary}."
        ),
        intro_body="Transparent operationalization of acute clinical scores aids observational study interpretation [@synth_2025].",
        variables_body=(
            "Organ alert was defined as an acute organ score of 2.0 points or higher during the first day of ICU stay "
            "{evidence:research_context}. The outcome was recorded ward transfer {evidence:metric_summary}."
        ),
        discussion_body=(
            "Because organ alert was defined as an acute organ score of at least 2.0 points in the first 24 hours "
            "{evidence:research_context}, interpretation stays confined to this cohort [@synth_2025]."
        ),
    )

    requests: list[dict[str, tuple[str, ...]]] = []

    def draft(section_repair):
        if section_repair is not None:
            requests.append(dict(section_repair[1]))
        return make_draft(scaffold)

    repaired_draft, binding = run_manuscript_audit_repair(
        draft=draft,
        bind=bind,
        section_errors=section_errors,
        findings=findings,
        run_dir=tmp_path,
        evidence=store,
        context=context,
    )

    # (c) Repair request explicitly named the required host definition sentence / sealed wording.
    assert requests, "Expected bounded repair request before host replacement fallback"
    joined_requests = "\n".join(msg for req in requests for msgs in req.values() for msg in msgs)
    assert "MANUSCRIPT_DEFINITION_NOT_FROM_DICTIONARY" in joined_requests
    assert sealed_def in joined_requests
    assert "Required sentence:" in joined_requests

    # (a) Host inserted the verbatim recorded definition and the audit passed cleanly.
    plain_bound = re.sub(r"\[\^claim_\d+\]", "", binding.bound)
    assert sealed_def in plain_bound
    assert "at least 2.0 points during the first day" not in plain_bound
    assert recorded_definition_section_errors(binding.bound, context) == {}
    assert binding.untraced_numerics == ()
    assert binding.manuscript_critique.status == "pass"
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "pass"
    assert "host_fallback" in receipt
    assert sealed_def in repaired_draft.scaffold


def test_writer_adopting_required_sentence_from_repair_request_passes_without_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the writer receives the required sentence in repair feedback and adopts it, attempt 1 passes."""
    context = ResearchContext(
        research_question="Describe recorded Syndrome-X status and ward transfer in synthetic ICU stays.",
        cohort=CohortDescriptor(cohort_name="synthetic_ward", database="synthetic", n_stays=240),
        primary_exposure="syndrome_flag",
        target_outcome="ward_transfer",
        variables=[
            ConceptDescriptor(
                name="syndrome_flag",
                dtype="int64",
                description="Recorded syndrome definition",
                observed_domain={"is_binary": True, "levels": [0, 1]},
                observation_semantics=ObservationSemantics(
                    kind="positive_only_event",
                    event_count_column="syndrome_n",
                    measured_column="syndrome_measured",
                    representative_column="syndrome_flag",
                ),
                clinical_definition=ClinicalDefinitionReference(
                    contract_id="syndrome_x_v1",
                    definition="Syndrome-X",
                    version="1.0",
                    source_id="SYNTH:1",
                    status="source_bound_golden",
                    validation_status="automated_golden",
                    canonical_definition=True,
                ),
            ),
            ConceptDescriptor(name="ward_transfer", dtype="bool", description="recorded ward transfer"),
        ],
    )
    plan = _plan(context.research_question)
    store, _records, findings, _evidence_names, bind, section_errors, make_draft = _setup_run(
        tmp_path, monkeypatch, context=context, plan=plan,
    )

    bad_intro = "In this study, the exposure was represented as a diagnosis status observed in the first day [@synth_2025]."
    initial = _base_scaffold(
        abstract_methods="We performed a retrospective evaluation using registered artifacts {evidence:metric_summary}.",
        intro_body=bad_intro,
        variables_body="The outcome was recorded ward transfer {evidence:metric_summary}.",
        discussion_body="Interpretation is limited to the studied population and the documented observation setting [@synth_2025].",
    )
    requests: list[dict[str, tuple[str, ...]]] = []

    def draft(section_repair):
        if section_repair is None:
            text = initial
        else:
            requests.append(dict(section_repair[1]))
            joined = "\n".join(section_repair[1]["introduction"])
            match = re.search(r'Required sentence:\s*"([^"]+)"', joined)
            assert match is not None, f"Repair request did not name required sentence: {joined}"
            required = match.group(1)
            text = initial.replace(bad_intro, f"{required} [@synth_2025]")
        return make_draft(text)

    _draft, binding = run_manuscript_audit_repair(
        draft=draft,
        bind=bind,
        section_errors=section_errors,
        findings=findings,
        run_dir=tmp_path,
        evidence=store,
        context=context,
    )
    assert len(requests) == 1
    assert "Syndrome-X" in binding.bound
    assert recorded_definition_section_errors(binding.bound, context) == {}
    assert binding.manuscript_critique.status == "pass"
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "pass"


def test_contradicting_threshold_is_flagged_integrity_and_replaced_by_host_sentence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Supervisor addendum: contradicting threshold is an integrity code, and host replaces it with dictionary text."""
    sealed_def = "Serum marker >= 2.0 mg/dL within 24 hours"
    context = ResearchContext(
        research_question="Evaluate serum marker threshold and ward transfer in synthetic ICU stays.",
        cohort=CohortDescriptor(cohort_name="synthetic_ward", database="synthetic", n_stays=240),
        primary_exposure="serum_marker",
        target_outcome="ward_transfer",
        variables=[
            ConceptDescriptor(
                name="serum_marker",
                dtype="bool",
                description=sealed_def,
                unit="mg/dL",
                analysis_window="icu_admission[0,24]h",
            ),
            ConceptDescriptor(name="ward_transfer", dtype="bool", description="recorded ward transfer"),
        ],
    )
    plan = _plan(
        context.research_question,
        display_labels={"serum_marker": sealed_def, "ward_transfer": "ward transfer"},
    )
    store, _records, findings, _evidence_names, bind, section_errors, make_draft = _setup_run(
        tmp_path, monkeypatch, context=context, plan=plan,
    )

    contradicting = (
        "In this study, serum marker was defined as >= 5.0 mg/dL within 72 hours "
        "{evidence:research_context} [@synth_2025]."
    )
    scaffold = _base_scaffold(
        abstract_methods="We performed a retrospective evaluation using registered artifacts {evidence:metric_summary}.",
        intro_body="Transparent operationalization of serum markers aids observational cohort evaluation [@synth_2025].",
        variables_body="The outcome was recorded ward transfer {evidence:metric_summary}.",
        discussion_body=contradicting,
    )

    # Detector classifies the contradicting threshold under the typed integrity code.
    detected = recorded_definition_section_errors(scaffold, context)
    assert "discussion" in detected
    assert any("MANUSCRIPT_DEFINITION_NOT_FROM_DICTIONARY" in msg for msg in detected["discussion"])
    assert mfc.classify_finding("MANUSCRIPT_DEFINITION_NOT_FROM_DICTIONARY", {}).blocking is True

    # Repair loop sends required sentence; when writer fails to fix contradiction, host replaces it.
    def stubborn_draft(_section_repair):
        return make_draft(scaffold)

    _repaired, binding = run_manuscript_audit_repair(
        draft=stubborn_draft,
        bind=bind,
        section_errors=section_errors,
        findings=findings,
        run_dir=tmp_path,
        evidence=store,
        context=context,
    )
    plain_bound = re.sub(r"\[\^claim_\d+\]", "", binding.bound)
    assert "5.0 mg/dL" not in plain_bound
    assert "72 hours" not in plain_bound
    assert sealed_def in plain_bound
    assert recorded_definition_section_errors(binding.bound, context) == {}
    assert binding.untraced_numerics == ()
    assert binding.manuscript_critique.status == "pass"
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "pass"


def test_uncorrectable_contradicting_threshold_stays_integrity_failure_and_blocks_delivery(
    tmp_path: Path,
) -> None:
    """When a contradicting threshold cannot be corrected by writer or host, it stays a blocking integrity failure."""
    sealed_def = "Serum marker >= 2.0 mg/dL within 24 hours"
    context = ResearchContext(
        research_question="Evaluate serum marker threshold and ward transfer in synthetic ICU stays.",
        cohort=CohortDescriptor(cohort_name="synthetic_ward", database="synthetic", n_stays=240),
        primary_exposure="serum_marker",
        target_outcome="ward_transfer",
        variables=[
            ConceptDescriptor(
                name="serum_marker",
                dtype="bool",
                description=sealed_def,
                unit="mg/dL",
                analysis_window="icu_admission[0,24]h",
            ),
        ],
    )
    scaffold = _base_scaffold(
        abstract_methods="We performed a retrospective evaluation using registered artifacts [metric_summary](evidence/metric_summary.json).",
        intro_body="Transparent operationalization aids observational evaluation [@synth_2025].",
        variables_body="Serum marker was defined as >= 5.0 mg/dL within 72 hours [metric_summary](evidence/metric_summary.json).",
        discussion_body="Interpretation is limited to the studied cohort [@synth_2025].",
    )

    # Empty store (no verified evidence) and bind returns the uncorrected contradiction -> cannot be repaired or shipped.
    empty_store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    with pytest.raises(EvidenceEnforcementError, match="MANUSCRIPT_DEFINITION_NOT_FROM_DICTIONARY"):
        run_manuscript_audit_repair(
            draft=lambda _req: SimpleNamespace(
                scaffold=scaffold,
                writer_error_message=None,
                current_evidence_names=(),
                current_verified_evidence_records=(),
            ),
            bind=lambda _item: SimpleNamespace(bound=scaffold),
            section_errors=lambda *_: {},
            findings=[],
            run_dir=tmp_path,
            evidence=empty_store,
            context=context,
        )
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert "delivered_with_open_items" not in receipt
    assert "MANUSCRIPT_DEFINITION_NOT_FROM_DICTIONARY" in receipt["remaining_codes"]

    bound_contradicting = scaffold.replace(
        "{evidence:metric_summary}", "[metric_summary](evidence/metric_summary.json)",
    )
    eligibility = evaluate_editorial_draft_eligibility(
        binding=SimpleNamespace(bound=bound_contradicting, numeric_binding_map={"claim_1": {"value": "240"}}),
        prior_feedback=(),
        context=context,
    )
    assert eligibility.eligible is False
    assert eligibility.reason == "definition_not_from_dictionary"


def test_definition_absent_from_dictionary_removes_prose_inserts_placeholder_and_delivers_draft(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Supervisor addendum: missing dictionary definition removes unsupported prose, leaves placeholder, delivers editorial draft with manuscript_ready=False."""
    assert "MANUSCRIPT_DEFINITION_ABSENT_FROM_DICTIONARY" in mfc.EDITORIAL_FINDING_CODES
    assert mfc.classify_finding("MANUSCRIPT_DEFINITION_ABSENT_FROM_DICTIONARY", {}).finding_class == "editorial"
    instruction = mfc.editorial_open_item_instruction("MANUSCRIPT_DEFINITION_ABSENT_FROM_DICTIONARY")
    assert instruction and re.search(r"\d", instruction) is None

    context = ResearchContext(
        research_question="Evaluate mystery syndrome and ward transfer in synthetic ICU stays.",
        cohort=CohortDescriptor(cohort_name="synthetic_ward", database="synthetic", n_stays=240),
        primary_exposure="mystery_syndrome",
        target_outcome="ward_transfer",
        variables=[
            ConceptDescriptor(
                name="mystery_syndrome",
                dtype="bool",
                description=None,
                clinical_definition=None,
                concept_enrichment_degraded=True,
            ),
            ConceptDescriptor(
                name="ward_transfer",
                dtype="bool",
                description="recorded ward transfer",
            ),
        ],
    )
    plan = _plan(
        context.research_question,
        inputs=["mystery_syndrome", "ward_transfer", "cohort:analysis_cohort"],
    )
    store, records, findings, _evidence_names, bind, section_errors, make_draft = _setup_run(
        tmp_path, monkeypatch, context=context, plan=plan,
    )

    invented_prose = (
        "Mystery syndrome was defined as a composite score >= 4.0 points within 12 hours of ICU admission "
        "{evidence:metric_summary}."
    )
    scaffold = _base_scaffold(
        abstract_methods="We performed a retrospective evaluation using registered artifacts {evidence:metric_summary}.",
        intro_body="Transparent operationalization of clinical syndromes supports reproducible reporting [@synth_2025].",
        variables_body=(
            f"{invented_prose} The outcome was recorded ward transfer {{evidence:metric_summary}}."
        ),
        discussion_body="Interpretation is limited to the studied population and the documented observation setting [@synth_2025].",
    )

    draft_calls: list[object] = []

    def draft(section_repair):
        draft_calls.append(section_repair)
        return make_draft(scaffold)

    _repaired, binding = run_manuscript_audit_repair(
        draft=draft,
        bind=bind,
        section_errors=section_errors,
        findings=findings,
        run_dir=tmp_path,
        evidence=store,
        context=context,
    )

    # Must not end non_repairable; unsupported prose is removed and visible researcher placeholder inserted.
    assert "4.0 points" not in binding.bound
    assert "within 12 hours" not in binding.bound
    assert "[Researcher to complete:" in binding.bound
    assert "mystery syndrome" in binding.bound.lower()
    assert f"## {OPEN_ITEMS_APPENDIX_HEADING}" in binding.bound
    assert "MANUSCRIPT_DEFINITION_ABSENT_FROM_DICTIONARY" in binding.bound
    assert binding.untraced_numerics == ()
    assert binding.manuscript_critique.status == "needs_revision"

    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "delivered_with_open_items"
    delivered = receipt["delivered_with_open_items"]
    assert delivered["delivered"] is True
    assert delivered["manuscript_outcome"] == "draft_with_open_items"
    assert delivered["delivered_bound_sha256"] == hashlib.sha256(binding.bound.encode("utf-8")).hexdigest()
    assert any(item["code"] == "MANUSCRIPT_DEFINITION_ABSENT_FROM_DICTIONARY" for item in delivered["items"])

    # Readiness artifacts: draft delivered with open items, manuscript_ready stays False.
    record_synthetic_draft_render(tmp_path)
    gates, _ = write_readiness_artifacts(
        context=context,
        plan=plan,
        findings=findings,
        per_step_records=records,
        evidence=store,
        run_dir=tmp_path,
        manuscript_path=tmp_path / "manuscript_scaffold_bound.md",
        stop_after_analysis=False,
    )
    assert gates["manuscript_ready"] is False
    assert gates["publication_ready"] is False
    assert gates["numeric_verified"] is True
    assert gates["manuscript_draft_with_open_items"] is True
    assert gates["manuscript_outcome"] == draft_outcome(delivered["items"])
    assert not (tmp_path / "manuscript_ready.md").exists()


def test_positive_only_event_diagnosis_prose_is_repaired_by_host_without_non_repairable_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduces the E1 positive-only event diagnosis conflation synthetically; host replaces it and passes."""
    context = ResearchContext(
        research_question="Describe recorded Syndrome-X status and ward transfer in synthetic ICU stays.",
        cohort=CohortDescriptor(cohort_name="synthetic_ward", database="synthetic", n_stays=240),
        primary_exposure="syndrome_flag",
        target_outcome="ward_transfer",
        variables=[
            ConceptDescriptor(
                name="syndrome_flag",
                dtype="int64",
                description="Recorded syndrome definition",
                observed_domain={"is_binary": True, "levels": [0, 1]},
                observation_semantics=ObservationSemantics(
                    kind="positive_only_event",
                    event_count_column="syndrome_n",
                    measured_column="syndrome_measured",
                    representative_column="syndrome_flag",
                ),
                clinical_definition=ClinicalDefinitionReference(
                    contract_id="syndrome_x_v1",
                    definition="Syndrome-X",
                    version="1.0",
                    source_id="SYNTH:1",
                    status="source_bound_golden",
                    validation_status="automated_golden",
                    canonical_definition=True,
                ),
            ),
            ConceptDescriptor(name="ward_transfer", dtype="bool", description="recorded ward transfer"),
        ],
    )
    plan = _plan(context.research_question)
    store, _records, findings, _evidence_names, bind, section_errors, make_draft = _setup_run(
        tmp_path, monkeypatch, context=context, plan=plan,
    )

    scaffold = _base_scaffold(
        abstract_methods="We performed a retrospective evaluation using registered artifacts {evidence:metric_summary}.",
        intro_body="In this study, the exposure was represented as a diagnosis status observed in the first day [@synth_2025].",
        variables_body="The outcome was recorded ward transfer {evidence:metric_summary}.",
        discussion_body="The findings are anchored to that clinical definition [@synth_2025].",
    )

    requests: list[dict[str, tuple[str, ...]]] = []

    def stubborn_draft(section_repair):
        if section_repair is not None:
            requests.append(dict(section_repair[1]))
        return make_draft(scaffold)

    _draft, binding = run_manuscript_audit_repair(
        draft=stubborn_draft,
        bind=bind,
        section_errors=section_errors,
        findings=findings,
        run_dir=tmp_path,
        evidence=store,
        context=context,
    )

    assert requests
    assert "introduction" in requests[0] and "discussion" in requests[0]
    joined = "\n".join(msg for msgs in requests[0].values() for msg in msgs)
    assert "Required sentence:" in joined
    assert "Syndrome-X" in joined
    assert "Syndrome-X" in binding.bound
    assert recorded_definition_section_errors(binding.bound, context) == {}
    assert binding.manuscript_critique.status == "pass"
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "pass"
    assert "host_fallback" in receipt


@pytest.mark.parametrize(
    ("prose_sentence", "expected_kind", "expected_reason"),
    [
        (
            "Serum marker was defined as at least 2.0 mg/dL during the first day.",
            "paraphrase",
            "paraphrase_of_recorded_definition",
        ),
        (
            "Serum marker was defined as 2.0 mg/dL or higher in the first 24 hours.",
            "paraphrase",
            "paraphrase_of_recorded_definition",
        ),
        (
            "Serum marker was defined as >= 3.5 mg/dL within 24 hours.",
            "contradiction",
            "threshold_mismatch",
        ),
        (
            "Serum marker was defined as > 2.0 mg/dL within 24 hours.",
            "contradiction",
            "operator_mismatch",
        ),
        (
            "Serum marker was defined as >= 2.0 mmol/L within 24 hours.",
            "contradiction",
            "unit_mismatch",
        ),
        (
            "Serum marker was defined as >= 2.0 mg/dL within 48 hours.",
            "contradiction",
            "window_mismatch",
        ),
        (
            "Serum marker was operationalized as Serum marker >= 2.0 mg/dL within 24 hours.",
            None,
            None,
        ),
    ],
)
def test_contradicting_operator_unit_and_window_are_distinguished_from_paraphrases(
    prose_sentence: str,
    expected_kind: str | None,
    expected_reason: str | None,
) -> None:
    from easyicu.research_agent.reporting.manuscript_labels import audit_recorded_definitions

    context = ResearchContext(
        research_question="Evaluate serum marker threshold in synthetic ICU stays.",
        cohort=CohortDescriptor(cohort_name="synthetic_ward", database="synthetic", n_stays=240),
        primary_exposure="serum_marker",
        variables=[
            ConceptDescriptor(
                name="serum_marker",
                dtype="bool",
                description="Serum marker >= 2.0 mg/dL within 24 hours",
                unit="mg/dL",
                analysis_window="icu_admission[0,24]h",
            ),
        ],
    )
    text = f"## Discussion\n\n{prose_sentence}\n"
    found = audit_recorded_definitions(text, context, allowed_evidence_ids=("research_context",))
    if expected_kind is None:
        assert found == ()
    else:
        assert len(found) == 1
        assert found[0].kind == expected_kind
        assert found[0].reason == expected_reason
        assert found[0].code == "MANUSCRIPT_DEFINITION_NOT_FROM_DICTIONARY"


def test_numeric_dictionary_definition_without_plan_display_label_passes_strict_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When numeric definition lives only in variable dictionary (not plan.display_labels), host repair still passes STRICT binding."""
    sealed_def = "Serum marker >= 2.0 mg/dL within 24 hours"
    context = ResearchContext(
        research_question="Evaluate serum marker threshold and ward transfer in synthetic ICU stays.",
        cohort=CohortDescriptor(cohort_name="synthetic_ward", database="synthetic", n_stays=240),
        primary_exposure="serum_marker",
        target_outcome="ward_transfer",
        variables=[
            ConceptDescriptor(
                name="serum_marker",
                dtype="bool",
                description=sealed_def,
                unit="mg/dL",
                analysis_window="icu_admission[0,24]h",
            ),
            ConceptDescriptor(name="ward_transfer", dtype="bool", description="recorded ward transfer"),
        ],
    )
    # Intentionally omit sealed_def from plan.display_labels so Discussion cannot release 2.0 directly.
    plan = _plan(
        context.research_question,
        display_labels={"ward_transfer": "ward transfer"},
        inputs=["serum_marker", "ward_transfer", "cohort:analysis_cohort"],
    )
    store, _records, findings, _evidence_names, bind, section_errors, make_draft = _setup_run(
        tmp_path, monkeypatch, context=context, plan=plan,
    )
    scaffold = _base_scaffold(
        abstract_methods="We performed a retrospective evaluation using registered artifacts {evidence:metric_summary}.",
        intro_body="Transparent operationalization of serum markers aids observational cohort evaluation [@synth_2025].",
        variables_body="The outcome was recorded ward transfer {evidence:metric_summary}.",
        discussion_body=(
            "In this study, serum marker was defined as at least 2.0 mg/dL during the first day "
            "{evidence:research_context} [@synth_2025]."
        ),
    )

    _draft, binding = run_manuscript_audit_repair(
        draft=lambda _req: make_draft(scaffold),
        bind=bind,
        section_errors=section_errors,
        findings=findings,
        run_dir=tmp_path,
        evidence=store,
        context=context,
    )
    plain_bound = re.sub(r"\[\^claim_\d+\]", "", binding.bound)
    assert "at least 2.0 mg/dL during the first day" not in plain_bound
    assert "Serum marker &gt;= 2.0 mg/dL within 24 hours" in plain_bound or sealed_def in plain_bound
    assert binding.untraced_numerics == ()
    assert binding.manuscript_critique.status == "pass"
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "pass"


