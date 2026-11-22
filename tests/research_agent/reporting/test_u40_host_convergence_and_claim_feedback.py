"""Failing-first synthetic tests for U40 post-exhaustion convergence and claim feedback.

Verifies:
1. A rejected LLM repair attempt (unsupported claim, numeric authority mutation,
   or section_tokens invariant stop) is history, not a defect of the delivered text.
2. Host convergence deletes unsupported scientific claims and unbindable numbers,
   replaces/removes non-dictionary definitions using U22 tools, deduplicates
   repeated prose and repeated standalone {claim:...} tokens, reruns the full
   unchanged audit, and delivers ``draft_with_open_items`` listing open items.
3. Repair feedback for unsupported claim sentences tells the Writer to delete
   rather than rewrite when no registered evidence or host claim token exists.
4. Surviving integrity findings (unbound number in a protected position, changed
   registered authority in the delivered text) still fail closed with a typed
   ``stop_reason`` and ``forward_action``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from easyicu.research_agent.audits.envelope_consumers import (
    RegisteredOutputEnvelopeConsumer,
)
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
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.administrative_authority import (
    render_manuscript_administrative_sections,
)
from easyicu.research_agent.reporting.completion import completion_outcomes
from easyicu.research_agent.reporting.manuscript_audit_repair import (
    LOSS_STOP,
    REPAIRABLE_MANUSCRIPT_CODES,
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
    has_unbound_prose_numbers,
)
from easyicu.research_agent.reporting.manuscript_labels import (
    DEFINITION_ABSENT_FROM_DICTIONARY,
    audit_recorded_definitions,
)
from easyicu.research_agent.reporting.manuscript_method_facts import (
    project_source_method_facts,
)
from easyicu.research_agent.reporting.manuscript_sections import (
    quality_repair_section_errors,
    repair_named_manuscript_sections,
)
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    ConceptDescriptor,
    CritiqueReport,
    ResearchContext,
    ValidationFinding,
)

from tests.support.manuscript_delivery import draft_outcome


def _synthetic_literature(question: str) -> LiteratureBundle:
    return LiteratureBundle(
        research_question=question,
        citations=[
            CitationRecord(
                key="synth_2025",
                title="Synthetic observational cohort reporting methods",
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


def _build_fixture(
    tmp_path: Path,
    *,
    with_adjusted_claim: bool = True,
    age_absent_from_dictionary: bool = False,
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
                "primary_estimate": 1.624,
                "odds_ratio": 1.624,
                "ci_lower": 1.241,
                "ci_upper": 2.126,
                "primary_estimate_interval": [1.241, 2.126],
                "analysis_role": "primary",
                "analysis_set": "complete_case",
                "exposure": "serum_marker",
                "outcome": "ward_transfer",
                "adjustment_covariates": ["age", "sex"],
            }
        )

    age_var = (
        ConceptDescriptor(
            name="age",
            dtype="float",
            description=None,
            clinical_definition=None,
            concept_enrichment_degraded=True,
        )
        if age_absent_from_dictionary
        else ConceptDescriptor(
            name="age",
            dtype="float",
            description="patient age",
            unit="years",
        )
    )
    context = ResearchContext.model_validate(
        {
            "research_question": "Does peak serum marker associate with ward transfer?",
            "cohort": {
                "cohort_name": "synthetic_ward",
                "database": "synthetic",
                "n_stays": 240,
            },
            "primary_exposure": "serum_marker",
            "target_outcome": "ward_transfer",
            "user_preferences": {
                "covariate_selection": "exact",
                "covariate_authority": "user",
                "covariates": ["age", "sex"],
            },
            "variables": [
                {"name": "serum_marker", "dtype": "float", "description": "serum marker"},
                {"name": "ward_transfer", "dtype": "bool", "description": "ward transfer"},
                age_var.model_dump(mode="json"),
                {"name": "sex", "dtype": "category", "description": "patient sex"},
            ],
        }
    )
    display_labels: dict[str, str] = {
        "serum_marker": "serum marker",
        "ward_transfer": "ward transfer",
        "sex": "patient sex",
    }
    if not age_absent_from_dictionary:
        display_labels["age"] = "patient age"
    plan_payload: dict = {
        "research_question": context.research_question,
        "analysis_type": "association_study" if with_adjusted_claim else "prediction_model",
        "display_labels": display_labels,
        "steps": [
            AnalysisStep(
                step_id="step_primary",
                intent="Evaluate serum marker association with ward transfer.",
                planned_analysis_role="primary",
                scientific_action_id=(
                    "association.adjusted_regression"
                    if with_adjusted_claim
                    else "prediction.discrimination_calibration"
                ),
                expected_outputs=["table:association_summary"],
                inputs=["serum_marker", "ward_transfer", "cohort:analysis_cohort"],
            ).model_dump(mode="json")
        ],
    }
    if not age_absent_from_dictionary:
        plan_payload["cohort"] = {
            "name": "synthetic_adult_cohort",
            "selection_mode": "predicate_filtered",
            "inclusion": [
                {
                    "concept_id": "age",
                    "op": ">=",
                    "value": 18.0,
                    "aggregation": "first",
                    "time_window": {
                        "anchor": "icu_admission",
                        "start_offset_hours": 0.0,
                        "end_offset_hours": "inf",
                    },
                }
            ],
            "exclusion": [],
        }
    plan = AnalysisPlan.model_validate(plan_payload)

    store.register_json(
        kind="log",
        description="Frozen synthetic research context",
        payload=context.model_dump(mode="json"),
        filename="research_context.json",
        evidence_id="research_context",
        producer="pipeline",
        generation_mode="system",
    )
    store.register_json(
        kind="log",
        description="Registered synthetic analysis plan",
        payload=plan.model_dump(mode="json"),
        filename="analysis_plan.json",
        evidence_id="analysis_plan",
        producer="planner",
        generation_mode="system",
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
    literature = _synthetic_literature(context.research_question)
    return store, records, context, plan, literature, claim_placeholder


def _base_scaffold(
    *,
    claim_placeholder: str | None = None,
    abstract_background: str = (
        "Serum marker assessment supports transparent risk reporting in observational studies [@synth_2025]."
    ),
    abstract_methods: str = (
        "We conducted a retrospective cohort evaluation using registered summaries {evidence:metric_summary}."
    ),
    methods_variables: str = (
        "The predictor was serum marker and the outcome was ward transfer {evidence:metric_summary}."
    ),
    results_primary: str | None = None,
    results_secondary: str = "The event count was 36 {evidence:metric_summary}.",
    discussion_body: str = "Interpretation is limited to the studied synthetic population [@synth_2025].",
    limitations_body: str = "External validation requires an independent observational cohort.",
    conclusion_body: str = "The prespecified analysis was performed.",
) -> str:
    primary_block = (
        results_primary
        if results_primary is not None
        else (claim_placeholder or "The AUROC was 0.78 {evidence:metric_summary}.")
    )
    if claim_placeholder:
        results_sections = f"""### Cohort characteristics
The cohort comprised 240 stays {{evidence:metric_summary}}.

### Primary outcome
The event count was 36 {{evidence:metric_summary}}.

### Primary association
{primary_block}

### Sensitivity and subgroup analyses
{results_secondary}"""
    else:
        results_sections = f"""### Cohort characteristics
The cohort comprised 240 stays {{evidence:metric_summary}}.

### Model performance
{primary_block}

### Secondary analyses
{results_secondary}"""

    abstract_results = (
        claim_placeholder
        if claim_placeholder
        else "The cohort comprised 240 stays {evidence:metric_summary}."
    )
    body = f"""# Synthetic serum marker evaluation in an observational ward cohort

**Keywords:** synthetic cohort, serum marker, ward transfer, observational study

## Abstract

**Background:** {abstract_background}

**Methods:** {abstract_methods}

**Results:**

{abstract_results}

**Conclusions:** This study describes baseline characteristics.

## Introduction

Transparent reporting of synthetic serum marker measures informs retrospective study design [@synth_2025].

## Methods

### Study design and cohort
We conducted a retrospective analysis of eligible stays [@synth_2025] {{evidence:metric_summary}}.

### Variables
{methods_variables}

### Statistical analysis
The adjustment set comprised patient age and patient sex {{evidence:metric_summary}}.

### Software and reproducibility
Analyses ran using versioned host scripts and registered artifacts {{evidence:metric_summary}}.

## Results

{results_sections}

## Discussion

{discussion_body}

## Limitations

{limitations_body}

## Conclusion

{conclusion_body}
"""
    return body + "\n" + render_manuscript_administrative_sections(None)


def _run_write_repair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    initial_scaffold_builder,
    repair_handler,
    with_adjusted_claim: bool = True,
    age_absent_from_dictionary: bool = False,
):
    store, records, context, plan, literature, claim_placeholder = _build_fixture(
        tmp_path,
        with_adjusted_claim=with_adjusted_claim,
        age_absent_from_dictionary=age_absent_from_dictionary,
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
    requests_seen: list[dict[str, tuple[str, ...]]] = []

    def fake_draft(*_args, section_repair=None, **_kwargs):
        if section_repair is None:
            projected, _ = project_source_method_facts(
                initial_scaffold, evidence=store, per_step_records=records
            )
            return write_phase._DraftStageResult(
                (),
                ("metric_summary", "research_context", "analysis_plan"),
                None,
                None,
                projected,
            )
        attempt_counter["n"] += 1
        requests_seen.append(dict(section_repair[1]))
        out = repair_handler(
            attempt_counter["n"], section_repair[0], section_repair[1], initial_scaffold
        )
        if isinstance(out, tuple):
            scaffold_out, err_msg = out
        else:
            scaffold_out, err_msg = out, None
        return write_phase._DraftStageResult(
            (),
            ("metric_summary", "research_context", "analysis_plan"),
            None,
            err_msg,
            scaffold_out,
        )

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
        run_id="synthetic_u40",
        run_language="en",
        writer_probe_mode=False,
        writer_probe_failed_steps=(),
        emit_progress=lambda *_a, **_kw: None,
    )
    return draft, binding, findings, store, context, plan, requests_seen


def _readiness_outcome(
    tmp_path: Path,
    bound_text: str,
    findings: list[ValidationFinding],
    *,
    manuscript_ready: bool,
):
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
# 1. Combined E2 shape: unsupported claim + unbound number + non-dictionary
#    age definition + repeated sentence, all LLM repair attempts rejected
# ---------------------------------------------------------------------------


def test_u40_combined_e2_shape_all_attempts_rejected_converges_to_draft_with_open_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unsupported_claim = (
        "Uncertainty remains regarding its association with ward transfer mortality "
        "across the analyzed population and observed serum marker range."
    )
    repeated_prose = (
        "The retrospective hospital cohort protocol applies strictly to eligible stays "
        "captured within the participating ward network [@synth_2025]."
    )

    def build_initial(claim_placeholder):
        return _base_scaffold(
            claim_placeholder=claim_placeholder,
            abstract_background=(
                "Serum marker assessment supports transparent risk reporting in observational studies [@synth_2025]. "
                f"{unsupported_claim}"
            ),
            abstract_methods=(
                "This retrospective study analyzed stays meeting the planned age criterion of at least 18 years "
                "{evidence:research_context}. "
                "An external screening audit logged 991 unverified encounters {evidence:metric_summary}. "
                "We conducted a retrospective cohort evaluation using registered summaries {evidence:metric_summary}."
            ),
            methods_variables=(
                "Patient age was defined as 21 years or older at ward admission {evidence:research_context}. "
                "The predictor was serum marker and the outcome was ward transfer {evidence:metric_summary}."
            ),
            results_primary=claim_placeholder,
            results_secondary=f"{claim_placeholder}\n\nThe event count was 36 {{evidence:metric_summary}}.",
            discussion_body=(
                f"{claim_placeholder}\n\n{repeated_prose} "
                "Interpretation is limited to the studied synthetic population [@synth_2025]."
            ),
            limitations_body=(
                f"{repeated_prose}\n\n"
                "External validation requires an independent observational cohort."
            ),
            conclusion_body=f"{claim_placeholder}\n\nIndependent validation is required.",
        )

    # Every LLM repair attempt is rejected:
    # - attempt 1: emits another unsupported claim sentence -> MANUSCRIPT_AUDIT_NON_REPAIRABLE
    # - attempt 2: tries to mutate bound cohort count (240 -> 36) -> MANUSCRIPT_REPAIR_AUTHORITY_CHANGED
    # - attempt 3: drops an evidence token -> section_tokens invariant_stop
    def always_rejected(attempt_n, scaffold, _errs, _init):
        if attempt_n == 1:
            return scaffold.replace(
                "Independent validation is required.",
                "Serum marker strongly predicts ward transfer across every clinical subgroup.",
            )
        if attempt_n == 2:
            return scaffold.replace(
                "The cohort comprised 240 stays {evidence:metric_summary}.",
                "The cohort comprised 36 stays {evidence:metric_summary}.",
            )
        # Attempt 3: drop an evidence token in Abstract to trigger section_tokens.
        return scaffold.replace("{evidence:metric_summary}", "", 1)

    draft, binding, findings, store, context, _plan, requests_seen = _run_write_repair(
        tmp_path,
        monkeypatch,
        initial_scaffold_builder=build_initial,
        repair_handler=always_rejected,
        with_adjusted_claim=True,
    )

    # All 4 defects are gone from both scaffold and bound output.
    assert unsupported_claim not in draft.scaffold
    assert unsupported_claim not in binding.bound
    assert "991" not in draft.scaffold
    assert "991" not in binding.bound
    assert "21 years or older" not in binding.bound
    assert "at least 18 years" not in binding.bound
    assert binding.bound.count(repeated_prose) == 1
    assert audit_recorded_definitions(binding.bound, context, evidence=store) == ()

    # Original bound authority is preserved intact; zero untraced or unbound numbers.
    assert "240" in binding.bound
    assert binding.untraced_numerics == ()
    assert not has_unbound_prose_numbers(
        binding.bound,
        numeric_binding_map=binding.numeric_binding_map,
        require_inline_markers=False,
    )

    # Delivered as draft_with_open_items with bounded appendix and zero digits in appendix.
    assert is_delivered_with_open_items(tmp_path, binding.bound)
    assert f"## {OPEN_ITEMS_APPENDIX_HEADING}" in binding.bound
    appendix_start = binding.bound.index(f"## {OPEN_ITEMS_APPENDIX_HEADING}")
    appendix_tail = binding.bound[appendix_start:]
    footnote_match = re.search(r"(?m)^\[\^claim_\d+\]:", appendix_tail)
    appendix_only = (
        appendix_tail[: footnote_match.start()].strip()
        if footnote_match
        else appendix_tail.strip()
    )
    assert re.search(r"\d", appendix_only) is None, f"Appendix must not contain digits:\n{appendix_only}"

    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == EDITORIAL_DRAFT_RECEIPT_STATUS
    assert receipt["delivered_with_open_items"]["manuscript_outcome"] == EDITORIAL_DRAFT_OUTCOME_STATUS
    assert receipt["delivered_with_open_items"]["delivered_bound_sha256"] == hashlib.sha256(
        binding.bound.encode("utf-8")
    ).hexdigest()
    # Rejected LLM attempts are preserved as history in receipt["attempts"].
    assert receipt["attempts"]
    assert all(row["status"] == "rejected" for row in receipt["attempts"])

    # Repeated sentence warnings are gone after host dedup.
    qa = json.loads((tmp_path / "manuscript_quality_audit.json").read_text(encoding="utf-8"))
    assert not any(
        row.get("code") == "MANUSCRIPT_REPEATED_SENTENCE" for row in qa.get("findings", [])
    )

    # Open items record the host removals/replacements/dedups.
    open_codes = {item["code"] for item in receipt["delivered_with_open_items"]["items"]}
    assert "MANUSCRIPT_HOST_REMOVED_UNSUPPORTED_CLAIM" in open_codes
    assert "MANUSCRIPT_HOST_REMOVED_UNBINDABLE_NUMERIC" in open_codes
    assert "MANUSCRIPT_HOST_DEDUPLICATED_REPEATED_SENTENCE" in open_codes

    editorial, outcomes = _readiness_outcome(tmp_path, binding.bound, findings, manuscript_ready=False)
    assert editorial["manuscript_draft_with_open_items"] is True
    assert outcomes["manuscript_outcome"] == draft_outcome(editorial["manuscript_open_editorial_items"])
    assert outcomes["analysis_outcome"] == {"status": "completed", "reason_code": None}

    # Repair feedback to the Writer instructed deletion rather than rewriting for the claim sentence.
    assert requests_seen
    first_req_text = "\n".join(msg for msgs in requests_seen[0].values() for msg in msgs).lower()
    assert "delete" in first_req_text


# ---------------------------------------------------------------------------
# 2. section_tokens rejection on an LLM attempt is history, not a delivered defect
# ---------------------------------------------------------------------------


def test_u40_section_tokens_rejected_attempt_is_history_not_delivered_defect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repeated = (
        "The retrospective hospital cohort protocol applies strictly to eligible stays "
        "captured within the participating ward network [@synth_2025]."
    )

    def build_initial(_claim_placeholder):
        return _base_scaffold(
            claim_placeholder=None,
            abstract_methods=(
                "This retrospective study analyzed stays meeting the planned age criterion of at least 18 years "
                "{evidence:research_context}. "
                "We conducted a retrospective cohort evaluation using registered summaries {evidence:metric_summary}."
            ),
            results_primary="See Figure 1 {evidence:metric_summary}.",
            discussion_body=f"{repeated} Interpretation is limited to the studied synthetic population [@synth_2025].",
            limitations_body=f"{repeated} External validation requires an independent observational cohort.",
            conclusion_body="The prespecified analysis was performed.",
        )

    # Attempt 1 immediately drops an evidence token in Results -> section_tokens invariant_stop.
    def drops_token(_n, scaffold, _errs, _init):
        return scaffold.replace(
            "The event count was 36 {evidence:metric_summary}.",
            "The event count was 36.",
            1,
        )

    _draft, binding, findings, store, context, _plan, _reqs = _run_write_repair(
        tmp_path,
        monkeypatch,
        initial_scaffold_builder=build_initial,
        repair_handler=drops_token,
        with_adjusted_claim=False,
    )

    assert "at least 18 years" not in binding.bound
    assert binding.bound.count(repeated) == 1
    assert audit_recorded_definitions(binding.bound, context, evidence=store) == ()
    assert is_delivered_with_open_items(tmp_path, binding.bound)

    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == EDITORIAL_DRAFT_RECEIPT_STATUS
    assert receipt["attempts"][0]["status"] == "rejected"
    assert receipt["attempts"][0].get("invariant_stop") is True
    assert receipt["attempts"][0]["authority_failure"]["check"] == "section_tokens"

    editorial, outcomes = _readiness_outcome(tmp_path, binding.bound, findings, manuscript_ready=False)
    assert editorial["manuscript_draft_with_open_items"] is True
    assert outcomes["manuscript_outcome"] == draft_outcome(editorial["manuscript_open_editorial_items"])


# ---------------------------------------------------------------------------
# 3. Dictionary-absent age definition + unsupported claim + unbound number + repeat
# ---------------------------------------------------------------------------


def test_u40_dictionary_absent_age_definition_removed_with_placeholder_after_rejected_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unsupported_claim = (
        "Uncertainty remains regarding its association with ward transfer mortality "
        "across the analyzed population."
    )
    repeated = (
        "The retrospective hospital cohort protocol applies strictly to eligible stays "
        "captured within the participating ward network [@synth_2025]."
    )

    def build_initial(_claim_placeholder):
        return _base_scaffold(
            claim_placeholder=None,
            abstract_background=(
                "Serum marker assessment supports transparent risk reporting [@synth_2025]. "
                f"{unsupported_claim}"
            ),
            abstract_methods=(
                "An external ward audit listed 884 unverified cases {evidence:metric_summary}. "
                "We conducted a retrospective cohort evaluation using registered summaries {evidence:metric_summary}."
            ),
            methods_variables=(
                "Age was defined as adult ward admission status above 18 years {evidence:metric_summary}. "
                "The predictor was serum marker and the outcome was ward transfer {evidence:metric_summary}."
            ),
            discussion_body=f"{repeated} Interpretation is limited to the studied synthetic population [@synth_2025].",
            limitations_body=f"{repeated} External validation requires an independent observational cohort.",
            conclusion_body="The prespecified analysis was performed.",
        )

    # Every repair attempt tries to mutate bound cohort count (240 -> 36).
    def mutates_number(_n, scaffold, _errs, _init):
        return scaffold.replace(
            "The cohort comprised 240 stays {evidence:metric_summary}.",
            "The cohort comprised 36 stays {evidence:metric_summary}.",
        )

    _draft, binding, findings, _store, _context, _plan, _reqs = _run_write_repair(
        tmp_path,
        monkeypatch,
        initial_scaffold_builder=build_initial,
        repair_handler=mutates_number,
        with_adjusted_claim=False,
        age_absent_from_dictionary=True,
    )

    assert unsupported_claim not in binding.bound
    assert "884" not in binding.bound
    assert "above 18 years" not in binding.bound
    assert "[Researcher to complete:" in binding.bound
    assert binding.bound.count(repeated) == 1
    assert "240" in binding.bound
    assert is_delivered_with_open_items(tmp_path, binding.bound)

    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] == EDITORIAL_DRAFT_RECEIPT_STATUS
    open_codes = {item["code"] for item in receipt["delivered_with_open_items"]["items"]}
    assert DEFINITION_ABSENT_FROM_DICTIONARY in open_codes
    assert "MANUSCRIPT_HOST_REMOVED_UNSUPPORTED_CLAIM" in open_codes
    assert "MANUSCRIPT_HOST_REMOVED_UNBINDABLE_NUMERIC" in open_codes
    assert "MANUSCRIPT_HOST_DEDUPLICATED_REPEATED_SENTENCE" in open_codes

    editorial, outcomes = _readiness_outcome(tmp_path, binding.bound, findings, manuscript_ready=False)
    assert editorial["manuscript_draft_with_open_items"] is True
    assert outcomes["manuscript_outcome"] == draft_outcome(editorial["manuscript_open_editorial_items"])


# ---------------------------------------------------------------------------
# 4. Repair feedback for claim sentences tells Writer to delete rather than rewrite
# ---------------------------------------------------------------------------


def test_u40_claim_sentence_repair_feedback_tells_writer_to_delete_not_rewrite(
    tmp_path: Path,
) -> None:
    store, records, context, plan, _lit, _claim = _build_fixture(
        tmp_path, with_adjusted_claim=False
    )
    bad = _base_scaffold(
        claim_placeholder=None,
        results_primary="See Figure 1 {evidence:metric_summary}.",
    )
    unsupported = (
        "Serum marker was strongly associated with reduced ward transfer risk across every "
        "unrecorded clinical subgroup."
    )
    candidate_with_claim = bad.replace(
        "See Figure 1 {evidence:metric_summary}.",
        f"The AUROC was 0.78 {{evidence:metric_summary}}.\n\n{unsupported}",
    )
    clean = _base_scaffold(claim_placeholder=None)
    requests_seen: list[dict[str, tuple[str, ...]]] = []

    def draft(section_repair):
        if section_repair is None:
            return SimpleNamespace(scaffold=bad, writer_error_message=None)
        _, req = section_repair
        requests_seen.append(dict(req))
        text = candidate_with_claim if len(requests_seen) == 1 else clean
        return SimpleNamespace(scaffold=text, writer_error_message=None)

    def bind(item):
        store.enforce_evidence_bound_scaffold(item.scaffold, per_step_records=records)
        bound = store.bind_manuscript(item.scaffold, per_step_records=records)
        return SimpleNamespace(bound=bound, numeric_binding_map={}, untraced_numerics=())

    run_manuscript_audit_repair(
        draft=draft,
        bind=bind,
        section_errors=lambda _d, b: quality_repair_section_errors(
            b.bound,
            analysis_plan=plan,
            repairable_warning_codes=REPAIRABLE_MANUSCRIPT_CODES,
        ),
        findings=[],
        run_dir=tmp_path,
        evidence=store,
    )

    assert len(requests_seen) == 2
    retry_feedback = "\n".join(requests_seen[1]["results"])
    assert "MANUSCRIPT_AUDIT_NON_REPAIRABLE" in retry_feedback
    assert "delete" in retry_feedback.lower()
    assert "rather than rewriting" in retry_feedback.lower()

    # Also verify repair_named_manuscript_sections embeds the delete-not-rewrite directive.
    prompts: list[str] = []

    def fake_call_section(*, repair_feedback: str = "", **_kwargs) -> str:
        prompts.append(repair_feedback)
        return "## Results\n\n### Cohort characteristics\nThe cohort comprised 240 stays {evidence:metric_summary}.\n\n### Model performance\nThe AUROC was 0.78 {evidence:metric_summary}.\n\n### Secondary analyses\nThe event count was 36 {evidence:metric_summary}."

    repair_named_manuscript_sections(
        bad,
        section_errors={"results": (retry_feedback,)},
        call_section=fake_call_section,
        common={"analysis_plan": plan, "context": context, "evidence_ids": ("metric_summary",)},
    )
    assert prompts
    assert "delete" in prompts[0].lower()
    assert "rather than rewriting" in prompts[0].lower()


# ---------------------------------------------------------------------------
# 5. Repeated standalone {claim:...} tokens deduped without false authority change
# ---------------------------------------------------------------------------


def test_u40_repeated_claim_tokens_deduped_without_false_authority_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def build_initial(claim_placeholder):
        return _base_scaffold(
            claim_placeholder=claim_placeholder,
            abstract_methods=(
                "An external screening audit listed 772 unverified cases {evidence:metric_summary}. "
                "We conducted a retrospective cohort evaluation using registered summaries {evidence:metric_summary}."
            ),
            results_primary=claim_placeholder,
            results_secondary=f"{claim_placeholder}\n\nThe event count was 36 {{evidence:metric_summary}}.",
            discussion_body=(
                f"{claim_placeholder}\n\n"
                "Interpretation is limited to the studied synthetic population [@synth_2025]."
            ),
            conclusion_body=f"{claim_placeholder}\n\nIndependent validation is required.",
        )

    # All LLM attempts drop an evidence token -> rejected via section_tokens.
    _draft, binding, findings, _store, _context, _plan, _reqs = _run_write_repair(
        tmp_path,
        monkeypatch,
        initial_scaffold_builder=build_initial,
        repair_handler=lambda _n, scaffold, _errs, _init: scaffold.replace(
            "{evidence:metric_summary}", "", 1
        ),
        with_adjusted_claim=True,
    )

    assert "772" not in binding.bound
    # Primary numeric claim appears once in Results (not duplicated in Sensitivity)
    # and qualitative claim appears once in Discussion (not duplicated in Conclusion).
    qa = json.loads((tmp_path / "manuscript_quality_audit.json").read_text(encoding="utf-8"))
    assert not any(
        row.get("code") == "MANUSCRIPT_REPEATED_SENTENCE" for row in qa.get("findings", [])
    )
    assert binding.untraced_numerics == ()
    assert is_delivered_with_open_items(tmp_path, binding.bound)
    editorial, outcomes = _readiness_outcome(tmp_path, binding.bound, findings, manuscript_ready=False)
    assert editorial["manuscript_draft_with_open_items"] is True
    assert outcomes["manuscript_outcome"] == draft_outcome(editorial["manuscript_open_editorial_items"])


# ---------------------------------------------------------------------------
# 6. Negative controls: unbound number in protected position STILL STOPS
#    with a typed stop_reason and forward_action
# ---------------------------------------------------------------------------


def test_u40_unbound_number_in_protected_headline_position_still_stops_with_typed_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Unbound number in a pre-declared headline primary result (protected position -> LOSS_STOP).
    store, records, context, plan, lit, _claim = _build_fixture(
        tmp_path, with_adjusted_claim=False
    )
    bad_scaffold = _base_scaffold(
        claim_placeholder=None,
        results_primary="The AUROC was 0.991 {evidence:metric_summary}.",
    )
    projected, _ = project_source_method_facts(
        bad_scaffold, evidence=store, per_step_records=records
    )
    bound_path = tmp_path / "manuscript_scaffold_bound.md"
    bound_path.write_text(projected, encoding="utf-8")

    from easyicu.research_agent.bounded_repair import RepairFeedback

    headline_loss = RepairFeedback(
        LOSS_STOP,
        "results",
        {
            "sentences_before": 3,
            "sentences_removed": 1,
            "more_than_half_removed": False,
            "headline_result_removed": True,
        },
    )
    num_removal = RepairFeedback(
        "MANUSCRIPT_UNBINDABLE_NUMERIC_SENTENCE",
        "results",
        {"number_ids": ["number_1"]},
    )

    with pytest.raises(EvidenceEnforcementError, match=LOSS_STOP):
        run_manuscript_audit_repair(
            draft=lambda _req: SimpleNamespace(
                scaffold=projected,
                writer_error_message=None,
                current_evidence_names=("metric_summary", "research_context"),
                current_verified_evidence_records=(),
            ),
            bind=lambda _item: SimpleNamespace(
                bound=projected.replace("The AUROC was 0.991 {evidence:metric_summary}.", ""),
                bound_path=bound_path,
                numeric_binding_map={},
                untraced_numerics=(),
                filter_feedback=(num_removal,),
                filter_loss=(headline_loss,),
                repair_scaffold=projected.replace(
                    "The AUROC was 0.991 {evidence:metric_summary}.", ""
                ),
                primary_result_facts=(),
                question_coverage_findings=(),
                manuscript_critique=CritiqueReport(reviewer="synthetic", status="blocked"),
            ),
            section_errors=lambda *_: {},
            findings=[],
            run_dir=tmp_path,
            evidence=store,
            context=context,
        )

    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] != EDITORIAL_DRAFT_RECEIPT_STATUS
    assert receipt.get("stop_reason") == "binding_filter_loss_stop"
    assert receipt.get("forward_action")


def test_u40_unbound_number_in_majority_of_results_still_stops_with_typed_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def build_initial(_claim_placeholder):
        return _base_scaffold(
            claim_placeholder=None,
            results_primary="The AUROC was 0.991 {evidence:metric_summary}.",
            results_secondary="The event count was 992 {evidence:metric_summary}.",
        ).replace(
            "### Cohort characteristics\nThe cohort comprised 240 stays {evidence:metric_summary}.",
            "### Cohort characteristics\nThe cohort comprised 993 stays {evidence:metric_summary}.",
        )

    with pytest.raises(EvidenceEnforcementError, match=LOSS_STOP):
        _run_write_repair(
            tmp_path,
            monkeypatch,
            initial_scaffold_builder=build_initial,
            repair_handler=lambda _n, scaffold, _errs, _init: scaffold,
            with_adjusted_claim=False,
        )

    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] != EDITORIAL_DRAFT_RECEIPT_STATUS
    assert receipt.get("stop_reason") == "binding_filter_loss_stop"
    assert receipt.get("forward_action")


# ---------------------------------------------------------------------------
# 7. Negative control: changed registered authority in the DELIVERED text
#    STILL STOPS with a typed stop_reason and forward_action
# ---------------------------------------------------------------------------


def test_u40_changed_registered_authority_in_delivered_text_still_stops_with_typed_reason(
    tmp_path: Path,
) -> None:
    store, _records, context, _plan, _lit, _claim = _build_fixture(
        tmp_path, with_adjusted_claim=False
    )
    bound_path = tmp_path / "manuscript_scaffold_bound.md"
    initial_bound = (
        "# Synthetic title\n\n## Results\n\n"
        "The cohort comprised 240[^claim_1] stays [metric_summary](evidence/metric_summary.json).\n\n"
        "See Figure 1 [metric_summary](evidence/metric_summary.json).\n"
    )
    mutated_bound = initial_bound.replace("240[^claim_1]", "36[^claim_1]")
    bound_path.write_text(initial_bound, encoding="utf-8")

    # Direct eligibility gate fails closed when delivered authority changed.
    verdict = evaluate_editorial_draft_eligibility(
        binding=SimpleNamespace(
            bound=initial_bound,
            bound_path=bound_path,
            numeric_binding_map={"claim_1": {"value": "240", "source_field": "cohort_n"}},
            untraced_numerics=(),
            filter_feedback=(),
            filter_loss=(),
            manuscript_critique=CritiqueReport(reviewer="synthetic", status="pass"),
        ),
        prior_feedback=(),
        findings=(),
        run_dir=tmp_path,
        context=context,
        delivered_authority_changed=True,
    )
    assert verdict.eligible is False
    assert verdict.reason == "repair_authority_changed"
    assert verdict.forward_action

    # End-to-end: when post-exhaustion rebind changes a registered bound number
    # in the delivered text (240 -> 36), convergence MUST reject and stop.
    bind_calls = {"n": 0}
    repeated = (
        "The retrospective hospital cohort protocol applies strictly to eligible stays "
        "captured within the participating ward network."
    )
    initial_scaffold = _base_scaffold(
        claim_placeholder=None,
        results_primary="See Figure 1 {evidence:metric_summary}.",
        discussion_body=f"{repeated} Interpretation is limited to the studied synthetic population [@synth_2025].",
        conclusion_body=f"{repeated} The prespecified analysis was performed.",
    )

    def fake_draft(_req):
        return SimpleNamespace(
            scaffold=initial_scaffold,
            writer_error_message=None,
            current_evidence_names=("metric_summary",),
            current_verified_evidence_records=(),
        )

    def mutating_bind(_item):
        bind_calls["n"] += 1
        if bind_calls["n"] == 1:
            bound_path.write_text(initial_bound, encoding="utf-8")
            return SimpleNamespace(
                bound=initial_bound,
                bound_path=bound_path,
                numeric_binding_map={"claim_1": {"value": "240", "source_field": "cohort_n"}},
                untraced_numerics=(),
                filter_feedback=(),
                filter_loss=(),
                primary_result_facts=(),
                question_coverage_findings=(),
                manuscript_critique=CritiqueReport(reviewer="synthetic", status="pass"),
            )
        # Every rebind (including host convergence) alters the bound authority 240 -> 36.
        bound_path.write_text(mutated_bound, encoding="utf-8")
        return SimpleNamespace(
            bound=mutated_bound,
            bound_path=bound_path,
            numeric_binding_map={"claim_1": {"value": "36", "source_field": "events"}},
            untraced_numerics=(),
            filter_feedback=(),
            filter_loss=(),
            primary_result_facts=(),
            question_coverage_findings=(),
            manuscript_critique=CritiqueReport(reviewer="synthetic", status="pass"),
        )

    with pytest.raises(EvidenceEnforcementError, match="MANUSCRIPT_REPAIR_AUTHORITY_CHANGED"):
        run_manuscript_audit_repair(
            draft=fake_draft,
            bind=mutating_bind,
            section_errors=lambda *_: {
                "results": ("MANUSCRIPT_RESULT_SUBSECTION_CALLOUT_ONLY: Model performance",),
                "conclusion": (f"MANUSCRIPT_REPEATED_SENTENCE: repeated. Offending text: {repeated}",),
            },
            findings=[],
            run_dir=tmp_path,
            evidence=store,
            context=context,
        )

    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_text(encoding="utf-8"))
    assert receipt["status"] != EDITORIAL_DRAFT_RECEIPT_STATUS
    assert receipt.get("stop_reason") == "repair_authority_changed"
    assert receipt.get("forward_action")
