"""Failing-first tests for U31 post-exhaustion deterministic host convergence.

Covers both real-run failure shapes (Run A descriptive/adjusted conflict + repeat +
unbindable + repair failure; Run B association unbindable + dependent removal +
empty Abstract/subsection + callout-only + caveat-only Conclusion + discarded-attempt
NON_REPAIRABLE), each convergence step (a)-(e), and fail-closed negative controls
(surviving unbound number, registered authority change).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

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
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.administrative_authority import (
    render_manuscript_administrative_sections,
)
from easyicu.research_agent.reporting.completion import completion_outcomes
from easyicu.research_agent.reporting.manuscript_audit_repair import (
    DEPENDENT_REMOVAL,
    run_manuscript_audit_repair,
)
from easyicu.research_agent.reporting.manuscript_draft_delivery import (
    EDITORIAL_DRAFT_OUTCOME_STATUS,
    EDITORIAL_DRAFT_RECEIPT_STATUS,
    OPEN_ITEMS_APPENDIX_HEADING,
    evaluate_editorial_draft_eligibility,
    is_delivered_with_open_items,
    readiness_editorial_draft_state,
)
from easyicu.research_agent.reporting.manuscript_finding_classes import (
    classify_finding,
    has_unbound_prose_numbers,
)
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CritiqueReport,
    ResearchContext,
    ValidationFinding,
)

from tests.support.manuscript_delivery import draft_outcome


def _base_scaffold(*, claim_placeholder: str | None = None) -> str:
    primary_line = (
        claim_placeholder
        if claim_placeholder
        else "The AUROC was 0.78 {evidence:metric_summary}."
    )
    body = f"""# Synthetic biomarker evaluation in an observational cohort

**Keywords:** synthetic cohort, biomarker score, observational study, mortality

## Abstract

**Background:** Biomarker score assessment supports transparent risk reporting in observational studies [@synth_2025].

**Methods:** We conducted a retrospective cohort evaluation using registered summaries {{evidence:metric_summary}}.

**Results:** The cohort comprised 240 stays {{evidence:metric_summary}}.

**Conclusions:** This study describes baseline characteristics.

## Introduction

Transparent reporting of synthetic biomarker measures informs retrospective study design [@synth_2025].

## Methods

### Study design and cohort
We conducted a retrospective analysis of eligible stays [@synth_2025] {{evidence:metric_summary}}.

### Variables
The predictor was the synthetic biomarker score and the outcome was synthetic event status {{evidence:metric_summary}}.

### Statistical analysis
The adjustment set comprised age and sex {{evidence:metric_summary}}.

### Software and reproducibility
Analyses ran using versioned host scripts and registered artifacts {{evidence:metric_summary}}.

## Results

### Cohort characteristics
The cohort comprised 240 stays {{evidence:metric_summary}}.

### Model performance
{primary_line}

### Secondary analyses
The event count was 36 {{evidence:metric_summary}}.

## Discussion

Interpretation is limited to the studied synthetic population [@synth_2025].

## Limitations

External validation requires an independent observational cohort.

## Conclusion

The prespecified analysis was performed.
"""
    return body + "\n" + render_manuscript_administrative_sections(None)


def _build_run_fixture(
    tmp_path: Path,
    *,
    covariates: tuple[str, ...] = ("age", "sex"),
    covariate_selection: str = "exact",
    with_adjusted_claim: bool = False,
):
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    summary: dict = {
        "cohort_n": 240,
        "events": 36,
        "auroc": 0.78,
    }
    if with_adjusted_claim:
        summary.update(
            {
                "interpretation_class": "adjusted_association",
                "effect_scale": "odds_ratio",
                "primary_estimate": 1.451,
                "odds_ratio": 1.451,
                "ci_lower": 1.123,
                "ci_upper": 1.887,
                "primary_estimate_interval": [1.123, 1.887],
                "analysis_role": "primary",
                "analysis_set": "complete_case",
                "exposure": "biomarker_score",
                "outcome": "synthetic_event",
                "adjustment_covariates": ["age", "sex"],
            }
        )
    store.register_json(
        kind="statistic",
        description="Synthetic summary table",
        payload=summary,
        filename="metric_summary.json",
        evidence_id="metric_summary",
        produced_by_step="step_primary",
        generation_mode="deterministic_standard",
    )
    store.register_step_summary_numerics(
        step_id="step_primary",
        evidence_id="metric_summary",
        summary=summary,
    )
    claim_placeholder: str | None = None
    if with_adjusted_claim:
        claims = store.register_step_summary_scientific_claims(
            step_id="step_primary",
            evidence_id="metric_summary",
            summary=summary,
        )
        assert claims
        claim_placeholder = claims[0].placeholder
    records = [
        {
            "step_id": "step_primary",
            "status": "ok",
            "generation_mode": "deterministic_standard",
            "step_summary": summary,
            "step_summary_evidence_id": "metric_summary",
            "evidence_ids": ["metric_summary"],
        }
    ]
    user_preferences: dict = {
        "covariate_selection": covariate_selection,
        "covariates": list(covariates),
    }
    if covariate_selection == "exact" and covariates:
        user_preferences["covariate_authority"] = "user"
    context = ResearchContext.model_validate(
        {
            "research_question": "Does the synthetic biomarker score predict the synthetic event?",
            "cohort": {
                "cohort_name": "synthetic_ward",
                "database": "synthetic",
                "n_stays": 240,
            },
            "primary_exposure": "biomarker_score",
            "target_outcome": "synthetic_event",
            "user_preferences": user_preferences,
            "variables": [
                {"name": "biomarker_score", "dtype": "float", "description": "synthetic biomarker score"},
                {"name": "synthetic_event", "dtype": "bool", "description": "synthetic event"},
                {"name": "age", "dtype": "float", "description": "age"},
                {"name": "sex", "dtype": "category", "description": "sex"},
                {"name": "albumin", "dtype": "float", "description": "serum albumin"},
            ],
        }
    )
    plan = AnalysisPlan(
        research_question=context.research_question,
        analysis_type="prediction_model",
        display_labels={
            "biomarker_score": "synthetic biomarker score",
            "synthetic_event": "synthetic event",
        },
        steps=[
            AnalysisStep(
                step_id="step_primary",
                intent="Evaluate synthetic biomarker score for the synthetic event.",
                planned_analysis_role="primary",
                scientific_action_id="prediction.discrimination_calibration",
                expected_outputs=["table:prediction_scores", "table:model_performance"],
                inputs=["biomarker_score", "synthetic_event", "cohort:analysis_cohort"],
            )
        ],
    )
    literature = LiteratureBundle(
        research_question=context.research_question,
        citations=[
            CitationRecord(
                key="synth_2025",
                title="Synthetic observational evaluation methods",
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
    return store, records, context, plan, literature, claim_placeholder


def _run_write_repair(
    tmp_path: Path,
    monkeypatch,
    *,
    initial_scaffold_builder,
    repair_handler,
    covariates: tuple[str, ...] = ("age", "sex"),
    covariate_selection: str = "exact",
    with_adjusted_claim: bool = False,
):
    from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer

    store, records, context, plan, literature, claim_placeholder = _build_run_fixture(
        tmp_path,
        covariates=covariates,
        covariate_selection=covariate_selection,
        with_adjusted_claim=with_adjusted_claim,
    )
    initial_scaffold = initial_scaffold_builder(claim_placeholder)
    monkeypatch.setattr(
        RegisteredOutputEnvelopeConsumer,
        "authoritative_writer_records",
        lambda self, recs, **kwargs: recs,
    )

    findings: list[ValidationFinding] = []
    pipeline = SimpleNamespace(
        _evidence_enforcement_mode=EvidenceEnforcementMode.STRICT,
        _enable_latex=True,
        _enable_pdf_render=False,
        _latex_draft_watermark=False,
        _latex_venue_template="generic",
        _enable_causal_audit=False,
        _enable_reporting_checklist=False,
        _enable_reviewer_round=False,
        _reporting_checklist_names=(),
    )
    attempt_counter = {"n": 0}

    def fake_draft(*_args, section_repair=None, **_kwargs):
        if section_repair is None:
            return write_phase._DraftStageResult((), ("metric_summary",), None, None, initial_scaffold)
        attempt_counter["n"] += 1
        out = repair_handler(attempt_counter["n"], section_repair[0], section_repair[1], initial_scaffold)
        if isinstance(out, tuple):
            scaffold_out, err_msg = out
        else:
            scaffold_out, err_msg = out, None
        return write_phase._DraftStageResult((), ("metric_summary",), None, err_msg, scaffold_out)

    monkeypatch.setattr(write_phase, "_draft_manuscript", fake_draft)
    critic = SimpleNamespace(
        review_manuscript=lambda **_: CritiqueReport(reviewer="synthetic", status="pass")
    )
    draft, binding = write_phase._draft_bind_and_repair_manuscript(
        pipeline,
        context=context,
        agent_context=context,
        evidence=store,
        findings=findings,
        literature=literature,
        per_step_records=records,
        plan_result=SimpleNamespace(resume_state={"per_step_records": records}),
        execute_result=SimpleNamespace(plan=plan),
        critic=critic,
        role_resolver=lambda _: None,
        prompt_version="test",
        runtime_state=SimpleNamespace(semantics=None),
        run_dir=tmp_path,
        run_id="synthetic_u31",
        run_language="en",
        writer_probe_mode=False,
        writer_probe_failed_steps=(),
        emit_progress=lambda *_a, **_kw: None,
    )
    return draft, binding, findings, store, plan, literature


def _readiness_outcome(tmp_path: Path, bound_text: str, findings: list[ValidationFinding], *, manuscript_ready: bool):
    editorial = readiness_editorial_draft_state(
        run_dir=tmp_path,
        manuscript_text=bound_text,
        active_findings=findings,
        execution_complete=True,
        analysis_validated=True,
        plan_truncated=False,
        manuscript_generated=True,
        numeric_verified=True,
        missing_evidence_count=0,
        manuscript_ready=manuscript_ready,
        stop_after_analysis=False,
        writer_probe_mode=False,
        force_diagnostic_only=False,
        evidence_complete=manuscript_ready,
    )
    axes = {
        "execution_complete": True,
        "analysis_validated": True,
        "evidence_complete": manuscript_ready,
        "numeric_verified": True,
        "manuscript_ready": manuscript_ready,
        "missing_evidence_count": 0,
        "evidence_error_count": 0 if manuscript_ready else 1,
        "manuscript_requested": True,
        **editorial,
    }
    return editorial, completion_outcomes(axes)


# ---------------------------------------------------------------------------
# Reproduction 1: Run A shape
# (MANUSCRIPT_ADJUSTMENT_SET_CONFLICT + MANUSCRIPT_UNBINDABLE_NUMERIC_SENTENCE
#  + MANUSCRIPT_REPEATED_SENTENCE + LLM MANUSCRIPT_AUDIT_REPAIR_FAILED)
# ---------------------------------------------------------------------------

def test_u31_run_a_shape_converges_after_exhaustion(tmp_path: Path, monkeypatch):
    repeated = (
        "The available hospital records capture retrospective ward stays within the "
        "participating network during the study window."
    )

    def build_initial(claim_placeholder):
        return (
            _base_scaffold(claim_placeholder=claim_placeholder)
            .replace(
                "The adjustment set comprised age and sex {evidence:metric_summary}.",
                "The adjustment set comprised age, sex, and albumin {evidence:metric_summary}.",
            )
            .replace(
                "The event count was 36 {evidence:metric_summary}.",
                "The outcome count was 991 {evidence:metric_summary}.",
            )
            .replace("## Discussion\n\n", f"## Discussion\n\n{repeated}\n\n")
            .replace("## Limitations\n\n", f"## Limitations\n\n{repeated}\n\n")
        )

    # All LLM repair attempts fail with a writer error -> MANUSCRIPT_AUDIT_REPAIR_FAILED.
    draft, binding, findings, _store, _plan, _lit = _run_write_repair(
        tmp_path,
        monkeypatch,
        initial_scaffold_builder=build_initial,
        repair_handler=lambda _n, scaffold, _errs, _init: (scaffold, "synthetic writer repair failed"),
        covariates=("age", "sex"),
        with_adjusted_claim=True,
    )

    assert "991" not in draft.scaffold
    assert "991" not in binding.bound
    assert "albumin" not in binding.bound
    assert binding.bound.count(repeated) == 1
    assert binding.untraced_numerics == ()
    assert not has_unbound_prose_numbers(
        binding.bound,
        numeric_binding_map=binding.numeric_binding_map,
        require_inline_markers=False,
    )
    assert is_delivered_with_open_items(tmp_path, binding.bound)
    assert "[to be completed by the researcher:" in binding.bound
    assert f"## {OPEN_ITEMS_APPENDIX_HEADING}" in binding.bound

    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == EDITORIAL_DRAFT_RECEIPT_STATUS
    assert receipt["delivered_with_open_items"]["manuscript_outcome"] == EDITORIAL_DRAFT_OUTCOME_STATUS

    editorial, outcomes = _readiness_outcome(tmp_path, binding.bound, findings, manuscript_ready=False)
    assert editorial["manuscript_draft_with_open_items"] is True
    assert outcomes["manuscript_outcome"] == draft_outcome(editorial["manuscript_open_editorial_items"])
    assert (tmp_path / "manuscript_scaffold_bound.md").read_text(encoding="utf-8") == binding.bound
    assert (tmp_path / "manuscript_reader.md").is_file()


# ---------------------------------------------------------------------------
# Reproduction 2: Run B shape
# (Abstract label unbindable + Results subsection unbindable w/ dependent
#  sentence + callout-only + caveat-only Conclusion + discarded LLM
#  MANUSCRIPT_AUDIT_NON_REPAIRABLE)
# ---------------------------------------------------------------------------

def test_u31_run_b_shape_converges_to_draft_with_open_items(tmp_path: Path, monkeypatch):
    def build_initial(_claim_placeholder):
        return (
            _base_scaffold()
            .replace(
                "**Background:** Biomarker score assessment supports transparent risk reporting in observational studies [@synth_2025].",
                "**Background:** Preliminary registry audits listed 8841 unverified records {evidence:metric_summary}.",
            )
            .replace(
                "**Methods:** We conducted a retrospective cohort evaluation using registered summaries {evidence:metric_summary}.",
                "**Methods:** The retrospective sample spanned 7712 unverified admissions {evidence:metric_summary}.",
            )
            .replace(
                "**Results:** The cohort comprised 240 stays {evidence:metric_summary}.",
                "**Results:** The cohort comprised 6619 stays {evidence:metric_summary}.",
            )
            .replace(
                "**Conclusions:** This study describes baseline characteristics.",
                "**Conclusions:** The outcome count was 5518 {evidence:metric_summary}.",
            )
            .replace(
                "The AUROC was 0.78 {evidence:metric_summary}.",
                "See Figure 1 {evidence:metric_summary}.",
            )
            .replace(
                "The event count was 36 {evidence:metric_summary}.",
                "The outcome count was 991 {evidence:metric_summary}. This study describes baseline characteristics.",
            )
            .replace(
                "The prespecified analysis was performed.",
                "Independent validation is required.",
            )
        )

    # Every LLM repair attempt injects another unbindable number -> rejected.
    def broken_llm(_n, scaffold, _errs, _init):
        return scaffold.replace(
            "### Secondary analyses",
            "### Secondary analyses\nThe outcome count was 991 {evidence:metric_summary}.",
        )

    draft, binding, findings, _store, _plan, _lit = _run_write_repair(
        tmp_path,
        monkeypatch,
        initial_scaffold_builder=build_initial,
        repair_handler=broken_llm,
    )

    for forbidden in ("8841", "7712", "6619", "5518", "991"):
        assert forbidden not in draft.scaffold
        assert forbidden not in binding.bound
    assert binding.untraced_numerics == ()
    assert not has_unbound_prose_numbers(
        binding.bound,
        numeric_binding_map=binding.numeric_binding_map,
        require_inline_markers=False,
    )
    assert is_delivered_with_open_items(tmp_path, binding.bound)
    assert "[to be completed by the researcher:" in binding.bound
    assert f"## {OPEN_ITEMS_APPENDIX_HEADING}" in binding.bound

    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == EDITORIAL_DRAFT_RECEIPT_STATUS
    open_codes = {item["code"] for item in receipt["delivered_with_open_items"]["items"]}
    assert "MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY" in open_codes
    assert "MANUSCRIPT_CONCLUSION_WITHOUT_INTERPRETATION" in open_codes

    editorial, outcomes = _readiness_outcome(tmp_path, binding.bound, findings, manuscript_ready=False)
    assert editorial["manuscript_draft_with_open_items"] is True
    assert outcomes["manuscript_outcome"] == draft_outcome(editorial["manuscript_open_editorial_items"])


# ---------------------------------------------------------------------------
# Step (a): Section whose ONLY sentences are unbindable numeric ones
# ---------------------------------------------------------------------------

def test_u31_step_a_non_results_section_only_unbindable_sentences_converges(tmp_path: Path, monkeypatch):
    def build_initial(_claim_placeholder):
        return _base_scaffold().replace(
            "Interpretation is limited to the studied synthetic population [@synth_2025].",
            "An external ward audit reported 4421 unverified cases {evidence:metric_summary}.",
        )

    # LLM repair keeps reinserting the unbindable sentence.
    draft, binding, findings, _store, _plan, _lit = _run_write_repair(
        tmp_path,
        monkeypatch,
        initial_scaffold_builder=build_initial,
        repair_handler=lambda _n, _scaffold, _errs, init: init,
    )

    assert "4421" not in draft.scaffold
    assert "4421" not in binding.bound
    assert "[to be completed by the researcher: Discussion]" in binding.bound
    assert is_delivered_with_open_items(tmp_path, binding.bound)
    editorial, outcomes = _readiness_outcome(tmp_path, binding.bound, findings, manuscript_ready=False)
    assert editorial["manuscript_draft_with_open_items"] is True
    assert outcomes["manuscript_outcome"] == draft_outcome(editorial["manuscript_open_editorial_items"])


# ---------------------------------------------------------------------------
# Step (b): Adjustment-set conflict replaced with registered set OR deleted
# ---------------------------------------------------------------------------

def test_u31_step_b_adjustment_set_conflict_replaced_with_registered_set(tmp_path: Path, monkeypatch):
    def build_initial(claim_placeholder):
        return _base_scaffold(claim_placeholder=claim_placeholder).replace(
            "The adjustment set comprised age and sex {evidence:metric_summary}.",
            "The adjustment set comprised age, sex, and albumin {evidence:metric_summary}.",
        )

    draft, binding, _findings, _store, _plan, _lit = _run_write_repair(
        tmp_path,
        monkeypatch,
        initial_scaffold_builder=build_initial,
        repair_handler=lambda _n, _scaffold, _errs, init: init,
        covariates=("age", "sex"),
        covariate_selection="exact",
        with_adjusted_claim=True,
    )

    assert "albumin" not in binding.bound
    assert "age and sex" in binding.bound.lower()
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] in {"pass", EDITORIAL_DRAFT_RECEIPT_STATUS}
    qa = json.loads((tmp_path / "manuscript_quality_audit.json").read_text(encoding="utf-8"))
    assert not any(row.get("code") == "MANUSCRIPT_ADJUSTMENT_SET_CONFLICT" for row in qa.get("findings", []))


def test_u31_step_b_adjustment_set_conflict_deleted_when_unadjusted(tmp_path: Path, monkeypatch):
    def build_initial(claim_placeholder):
        return _base_scaffold(claim_placeholder=claim_placeholder).replace(
            "The adjustment set comprised age and sex {evidence:metric_summary}.",
            "The adjustment set comprised age, sex, and albumin {evidence:metric_summary}.",
        )

    draft, binding, _findings, _store, _plan, _lit = _run_write_repair(
        tmp_path,
        monkeypatch,
        initial_scaffold_builder=build_initial,
        repair_handler=lambda _n, _scaffold, _errs, init: init,
        covariates=(),
        covariate_selection="planner_selectable",
        with_adjusted_claim=True,
    )

    assert "albumin" not in binding.bound
    qa = json.loads((tmp_path / "manuscript_quality_audit.json").read_text(encoding="utf-8"))
    assert not any(row.get("code") == "MANUSCRIPT_ADJUSTMENT_SET_CONFLICT" for row in qa.get("findings", []))


# ---------------------------------------------------------------------------
# Step (c): Repeated sentence introduced by repair is deduplicated
# ---------------------------------------------------------------------------

def test_u31_step_c_repeated_sentence_introduced_by_repair_is_deduplicated(tmp_path: Path, monkeypatch):
    repeated = (
        "The retrospective hospital cohort protocol applies strictly to the "
        "participating synthetic ward population."
    )

    def build_initial(_claim_placeholder):
        return (
            _base_scaffold()
            .replace("The event count was 36 {evidence:metric_summary}.", "")
            .replace("## Discussion\n\n", f"## Discussion\n\n{repeated}\n\n")
            .replace("## Limitations\n\n", f"## Limitations\n\n{repeated}\n\n")
        )

    draft, binding, findings, _store, _plan, _lit = _run_write_repair(
        tmp_path,
        monkeypatch,
        initial_scaffold_builder=build_initial,
        repair_handler=lambda _n, scaffold, _errs, _init: scaffold,
    )

    assert binding.bound.count(repeated) == 1
    assert is_delivered_with_open_items(tmp_path, binding.bound)
    qa = json.loads((tmp_path / "manuscript_quality_audit.json").read_text(encoding="utf-8"))
    assert not any(row.get("code") == "MANUSCRIPT_REPEATED_SENTENCE" for row in qa.get("findings", []))


def test_u31_step_c_repeated_sentence_regression_from_repair_still_converges(tmp_path: Path, monkeypatch):
    repeated = (
        "The retrospective hospital cohort protocol applies strictly to the "
        "participating synthetic ward population."
    )

    def build_initial(_claim_placeholder):
        return (
            _base_scaffold()
            .replace("The event count was 36 {evidence:metric_summary}.", "")
            .replace("## Discussion\n\n", f"## Discussion\n\n{repeated}\n\n")
            .replace(
                "External validation requires an independent observational cohort.",
                "External validation requires an independent observational cohort",
            )
        )

    # Initial draft has NO repeated sentence (only truncated Limitations + empty Secondary analyses);
    # repair fixes Limitations by copying Discussion's sentence verbatim, introducing
    # MANUSCRIPT_REPEATED_SENTENCE -> MANUSCRIPT_REPAIR_REGRESSION during the repair loop.
    def repair_introduces_repeat(_n, scaffold, _errs, _init):
        return scaffold.replace(
            "External validation requires an independent observational cohort",
            f"{repeated}\n\nExternal validation requires an independent observational cohort.",
        )

    draft, binding, findings, _store, _plan, _lit = _run_write_repair(
        tmp_path,
        monkeypatch,
        initial_scaffold_builder=build_initial,
        repair_handler=repair_introduces_repeat,
    )

    assert binding.bound.count(repeated) == 1
    assert is_delivered_with_open_items(tmp_path, binding.bound)
    editorial, outcomes = _readiness_outcome(tmp_path, binding.bound, findings, manuscript_ready=False)
    assert editorial["manuscript_draft_with_open_items"] is True
    assert outcomes["manuscript_outcome"] == draft_outcome(editorial["manuscript_open_editorial_items"])


# ---------------------------------------------------------------------------
# Step (d): Abstract whose ALL four label sentences are unbindable
# ---------------------------------------------------------------------------

def test_u31_step_d_abstract_all_labels_unbindable_filled_or_placeholdered(tmp_path: Path, monkeypatch):
    def build_initial(_claim_placeholder):
        return (
            _base_scaffold()
            .replace(
                "**Background:** Biomarker score assessment supports transparent risk reporting in observational studies [@synth_2025].",
                "**Background:** Unverified audit note 1111 {evidence:metric_summary}.",
            )
            .replace(
                "**Methods:** We conducted a retrospective cohort evaluation using registered summaries {evidence:metric_summary}.",
                "**Methods:** Unverified methods note 2222 {evidence:metric_summary}.",
            )
            .replace(
                "**Results:** The cohort comprised 240 stays {evidence:metric_summary}.",
                "**Results:** The cohort comprised 3333 stays {evidence:metric_summary}.",
            )
            .replace(
                "**Conclusions:** This study describes baseline characteristics.",
                "**Conclusions:** The outcome count was 4444 {evidence:metric_summary}.",
            )
            .replace(
                "The prespecified analysis was performed.",
                "Independent validation is required.",
            )
        )

    draft, binding, findings, _store, _plan, _lit = _run_write_repair(
        tmp_path,
        monkeypatch,
        initial_scaffold_builder=build_initial,
        repair_handler=lambda _n, _scaffold, _errs, init: init,
    )

    for forbidden in ("1111", "2222", "3333", "4444"):
        assert forbidden not in binding.bound
    # Bound Methods/Results fill those Abstract labels while caveat-only Conclusion
    # leaves Conclusions without an evidence-bound fill -> explicit researcher placeholder.
    assert "[to be completed by the researcher: Conclusions]" in binding.bound
    assert is_delivered_with_open_items(tmp_path, binding.bound)
    editorial, outcomes = _readiness_outcome(tmp_path, binding.bound, findings, manuscript_ready=False)
    assert editorial["manuscript_draft_with_open_items"] is True
    assert outcomes["manuscript_outcome"] == draft_outcome(editorial["manuscript_open_editorial_items"])


# ---------------------------------------------------------------------------
# Step (e) + history code semantics
# ---------------------------------------------------------------------------

def test_u31_filter_history_codes_non_blocking_only_when_cleaned():
    # Default classification stays integrity when text is NOT cleaned by host removal.
    for code in ("MANUSCRIPT_BINDING_FILTER_REPAIR_EXHAUSTED", DEPENDENT_REMOVAL):
        assert classify_finding(code, {}).blocking is True
        cleaned = classify_finding(code, {}, cleaned_by_host_removal=True)
        assert cleaned.blocking is False
        assert cleaned.finding_class == "editorial"

    # Active integrity codes stay blocking even when cleaned_by_host_removal=True.
    for code in (
        "MANUSCRIPT_ADJUSTMENT_SET_CONFLICT",
        "MANUSCRIPT_REPAIR_AUTHORITY_CHANGED",
        "MANUSCRIPT_DEFINITION_NOT_FROM_DICTIONARY",
    ):
        assert classify_finding(code, {}, cleaned_by_host_removal=True).blocking is True

    # Host Audit removal footer alone does not count as an unbound prose number.
    text_with_footer = (
        "# Title\n\n## Results\n\nSee Table 1 [metric_summary](evidence/metric_summary.json).\n\n"
        "## Audit\n\n3 sentence(s) were removed for unbindable values.\n"
    )
    assert has_unbound_prose_numbers(
        text_with_footer, numeric_binding_map={}, require_inline_markers=True
    ) is False


# ---------------------------------------------------------------------------
# Negative controls: surviving unbound number & authority change STILL BLOCK
# ---------------------------------------------------------------------------

def test_u31_unbound_number_surviving_removal_still_blocks_with_typed_reason(tmp_path: Path):
    store, _records, context, _plan, _lit, _claim = _build_run_fixture(tmp_path)
    bound_path = tmp_path / "manuscript_scaffold_bound.md"
    # Unbound number 99999 survives in bound text with no claim footnote and untraced_numerics set.
    bad_bound = (
        "# Synthetic title\n\n## Results\n\n"
        "The surviving unbound count was 99999 [metric_summary](evidence/metric_summary.json).\n"
    )
    bound_path.write_text(bad_bound, encoding="utf-8")

    def fake_draft(_req):
        return SimpleNamespace(
            scaffold=bad_bound,
            writer_error_message=None,
            current_evidence_names=("metric_summary",),
            current_verified_evidence_records=(),
        )

    def fake_bind(_draft):
        return SimpleNamespace(
            bound=bad_bound,
            bound_path=bound_path,
            untraced_numerics=("99999",),
            numeric_binding_map={},
            filter_feedback=(),
            filter_loss=(),
            primary_result_facts=(),
            question_coverage_findings=(),
            manuscript_critique=CritiqueReport(reviewer="synthetic", status="pass"),
        )

    findings: list[ValidationFinding] = []
    with pytest.raises(EvidenceEnforcementError) as exc_info:
        run_manuscript_audit_repair(
            draft=fake_draft,
            bind=fake_bind,
            section_errors=lambda *_: {"results": ("MANUSCRIPT_SUBSECTION_MISSING_OR_EMPTY: missing",)},
            findings=findings,
            run_dir=tmp_path,
            evidence=store,
            context=context,
        )

    assert "MANUSCRIPT_AUDIT_NON_REPAIRABLE" in str(exc_info.value)
    assert not is_delivered_with_open_items(tmp_path, bad_bound)

    # Also verify evaluate_editorial_draft_eligibility fails closed with typed reason + forward action.
    verdict = evaluate_editorial_draft_eligibility(
        binding=fake_bind(None),
        prior_feedback=(),
        findings=findings,
        run_dir=tmp_path,
        cleaned_by_host_removal=True,
    )
    assert verdict.eligible is False
    assert verdict.reason == "untraced_numerics_present"
    assert verdict.forward_action


def test_u31_unbound_prose_number_without_marker_still_blocks_delivery(tmp_path: Path):
    bound_path = tmp_path / "manuscript_scaffold_bound.md"
    bad_bound = (
        "# Synthetic title\n\n## Results\n\n"
        "An unlocated value of 42.7 survived binding [metric_summary](evidence/metric_summary.json).\n"
    )
    bound_path.write_text(bad_bound, encoding="utf-8")
    binding = SimpleNamespace(
        bound=bad_bound,
        bound_path=bound_path,
        untraced_numerics=(),
        numeric_binding_map={},
        filter_feedback=(),
        filter_loss=(),
        manuscript_critique=CritiqueReport(reviewer="synthetic", status="pass"),
    )
    verdict = evaluate_editorial_draft_eligibility(
        binding=binding,
        prior_feedback=(),
        findings=(),
        run_dir=tmp_path,
        cleaned_by_host_removal=True,
    )
    assert verdict.eligible is False
    assert verdict.reason == "unbound_number_in_bound_manuscript"
    assert verdict.forward_action


def test_u31_registered_authority_change_still_blocks_delivery(tmp_path: Path, monkeypatch):
    def build_initial(_claim_placeholder):
        return _base_scaffold().replace(
            "The AUROC was 0.78 {evidence:metric_summary}.",
            "See Figure 1 {evidence:metric_summary}.",
        )

    # LLM repair tries to mutate a bound cohort number (240 -> 36) -> MANUSCRIPT_REPAIR_AUTHORITY_CHANGED.
    # Under U40, a rejected LLM attempt is history (the delivered draft still has 240 intact),
    # whereas a changed registered authority in the delivered text still blocks delivery.
    def mutates_authority(_n, scaffold, _errs, _init):
        return scaffold.replace(
            "The cohort comprised 240 stays {evidence:metric_summary}.",
            "The cohort comprised 36 stays {evidence:metric_summary}.",
        )

    _draft, binding, _findings, _store, _context, _plan = _run_write_repair(
        tmp_path,
        monkeypatch,
        initial_scaffold_builder=build_initial,
        repair_handler=mutates_authority,
    )

    assert "240" in binding.bound
    assert "36 stays" not in binding.bound
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == EDITORIAL_DRAFT_RECEIPT_STATUS
    assert receipt["attempts"]
    assert all(row["status"] == "rejected" for row in receipt["attempts"])
    assert any(
        any(f.get("code") == "MANUSCRIPT_REPAIR_AUTHORITY_CHANGED" for f in row.get("findings", []))
        for row in receipt["attempts"]
    )
    verdict = evaluate_editorial_draft_eligibility(
        binding=binding,
        prior_feedback=(),
        findings=(),
        run_dir=tmp_path,
        delivered_authority_changed=True,
    )
    assert verdict.eligible is False
    assert verdict.reason == "repair_authority_changed"
    assert verdict.forward_action
