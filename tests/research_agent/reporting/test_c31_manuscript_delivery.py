"""Regression coverage for synthetic Writer repair and delivery receipts."""

import json
import re
from dataclasses import replace
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementMode, EvidenceStore
from easyicu.research_agent.authority.manuscript_claim_policy import expand_scientific_claim_tokens
from easyicu.research_agent.authority.scientific_claims import ScientificClaim
from easyicu.research_agent.contracts.product_files import HOST_DELIVERY_RECEIPT, PlanDeliverables, host_delivery_owners
from easyicu.research_agent.reporting import manuscript_audit_repair, write_phase
from easyicu.research_agent.reporting.completion import apply_host_delivery_completion, completion_outcomes
from easyicu.research_agent.reporting.manuscript_draft_delivery import (
    evaluate_editorial_draft_eligibility,
    is_delivered_with_open_items,
    maybe_deliver_editorial_draft,
)
from easyicu.research_agent.reporting.manuscript_host_convergence import (
    deduplicate_repeated_sentences,
    refill_registered_result_sections,
)
from easyicu.research_agent.reporting import manuscript_labels
from easyicu.research_agent.reporting.manuscript_labels import audit_reader_display_labels
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.manuscript_quality import _abstract_blocks, _sections, audit_manuscript_quality
from easyicu.research_agent.reporting.manuscript_surface import render_reader_manuscript
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, CritiqueReport
from easyicu.webserver.agent_pipeline_runs import _check_host_manuscript_delivery, _gate_from_axes
from easyicu.webserver.stop_next_actions import project_stop_next_actions


def _claim():
    return ScientificClaim(
        step_id="estimate", evidence_id="aggregate_result", claim_id="primary_effect",
        claim_type="association", status="supported", analysis_role="primary", population="the study cohort",
        estimand="adjusted hazard ratio", direction="positive", exposure="sensor_reading",
        outcome="return_event", point_estimate=1.25, interval_lower=1.1, interval_upper=1.4,
    )


def _registered_association(tmp_path):
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    summary = {
        "interpretation_class": "adjusted_association", "effect_scale": "odds_ratio",
        "primary_estimate": 1.25, "odds_ratio": 1.25, "ci_lower": 1.1, "ci_upper": 1.4,
        "primary_estimate_interval": [1.1, 1.4], "analysis_role": "primary", "analysis_set": "complete_case",
        "exposure": "sensor_reading", "outcome": "return_event", "adjustment_covariates": ["triage_bin"],
    }
    store.register_json(
        kind="statistic", description="Synthetic association summary", payload=summary,
        filename="aggregate_result.json", evidence_id="aggregate_result", produced_by_step="estimate",
        generation_mode="deterministic_standard",
    )
    coordinates = {"step_id": "estimate", "evidence_id": "aggregate_result", "summary": summary}
    store.register_step_summary_numerics(**coordinates)
    (claim,) = store.register_step_summary_scientific_claims(**coordinates)
    return store, claim, ({
        "step_id": "estimate", "status": "ok", "generation_mode": "deterministic_standard",
        "step_summary": summary, "step_summary_evidence_id": "aggregate_result", "evidence_ids": ["aggregate_result"],
    },)


def test_claim_deduplication_retains_result_and_interpretation(tmp_path):
    claim = _claim()
    scaffold = (f"## Results\n\n{claim.placeholder}\n\n{claim.placeholder}\n\n"
                f"## Discussion\n\n{claim.placeholder}\n\nThe study used one facility.\n\n"
                f"## Conclusion\n\n{claim.placeholder}\n")
    candidate, _ = deduplicate_repeated_sentences(scaffold, ops=manuscript_audit_repair._SENTENCE_EDITING)
    path = tmp_path / "scaffold.md"
    path.write_text(candidate)
    bound = expand_scientific_claim_tokens(path.read_text(), resolve_claim=lambda _: claim).scaffold
    sections = _sections(bound)
    assert sections["Results"].count("{evidence:aggregate_result}") == 1
    assert sections["Discussion"] == "The study used one facility."
    assert "positively associated" in sections["Conclusion"]
    assert not re.search(r"\d", sections["Conclusion"])


@pytest.mark.parametrize("stub", ["", "See Results."])
def test_refill_projects_registered_abstract_and_conclusion(tmp_path, stub):
    evidence, claim, records = _registered_association(tmp_path)
    labels = {"sensor_reading": "sensor reading", "return_event": "repeat visit", "triage_bin": "triage band"}
    scaffold = (
        f"## Abstract\n\n**Results:** {stub}\n\n**Conclusions:** {stub}\n\n"
        f"## Results\n\n{claim.placeholder}\n\n## Conclusion\n\n{stub}\n"
    )
    candidate = refill_registered_result_sections(
        scaffold, sections=("abstract", "conclusion"), primary_result_facts=(), records=records,
        evidence=evidence,
        plan=None, claim_labels=labels,
    )
    path = evidence.root / "scaffold.md"
    path.write_text(candidate)
    bound = evidence.bind_manuscript(path.read_text(), per_step_records=records, reader_labels=labels)
    bound, bindings, untraced = bind_numeric_values(
        bound, evidence=evidence, per_step_records=records, enforcement_mode=EvidenceEnforcementMode.STRICT,
    )
    assert not untraced
    assert any(binding.evidence_id == claim.evidence_id for binding in bindings.values())
    sections = _sections(render_reader_manuscript(bound))
    blocks = _abstract_blocks(sections["Abstract"])
    assert claim.render_reader_text(labels=labels) in blocks["results"]
    for region in (blocks["conclusions"], sections["Conclusion"]):
        assert claim.render_reader_text(include_estimate=False, labels=labels) in region
        assert not re.search(r"\d", region)
    assert "[aggregate_result](evidence/" in _sections(bound)["Conclusion"]
    assert not any(
        f.code == "MANUSCRIPT_ABSTRACT_LABEL_MISSING_OR_EMPTY" and set(f.excerpts) & {"Results", "Conclusions"}
        for f in audit_manuscript_quality(bound, require_section_completeness=True).findings
    )


def test_bind_projects_registered_reader_names_and_still_blocks_an_unknown_code(tmp_path):
    evidence = EvidenceStore(tmp_path)
    labels = {"route_code": "Referral pathway"}
    context = SimpleNamespace(variables=(
        SimpleNamespace(name="unknown_code", observed_domain={}),
        SimpleNamespace(name="route_code", observed_domain={"levels": ["internal_level"]}),
    ))
    verified_line = "ROUTE_CODE source definition. {evidence:route_code}"
    project = manuscript_labels.paper_display_text_projector(
        None, labels, language="en", registered_codes=True, protected_lines=(verified_line,),
    )
    tokens = "{claim:route_code.estimate} {evidence:route_code} [@route_code] [Source](evidence/route_code.json)"
    bound = project(f"## Introduction\n\nROUTE_CODE and unknown_code were recorded.\n\n"
                    f"Referral pathway internal_level was known.\n\n{tokens}\n\n{verified_line}")
    path = evidence.root / "manuscript_scaffold_bound.md"
    path.write_text(bound)
    assert "Referral pathway and unknown_code" in path.read_text()
    assert tokens in path.read_text()
    assert verified_line in path.read_text()
    hits = audit_reader_display_labels(path.read_text().split("\n\n{claim:")[0], labels, context=context)
    assert {(hit.key, hit.blocking) for hit in hits} == {
        ("unknown_code", True), ("route_code=internal_level", True),
    }


def test_table_audit_accepts_source_bound_group_names(tmp_path):
    from easyicu.research_agent.reporting.manuscript_tables import ManuscriptTable

    table = ManuscriptTable(
        caption="Baseline characteristics", columns=("Characteristic", "Recorded event"),
        rows=(), notes=("Comparison: Recorded event.",), group_variable="event",
        registered_display_labels=("Recorded event",),
    )
    assert not audit_reader_display_labels("", {"event": "Facility outcome"}, tables=(table,))
    raw_table = replace(table, notes=("Comparison: event.",))
    assert [(f.surface, f.key) for f in audit_reader_display_labels(
        "", {"event": "Facility outcome"}, tables=(raw_table,),
    )] == [("table note", "event")]


def test_composite_figure_labels_cohort_coordinates_before_export():
    import pandas as pd

    from easyicu.research_agent.execution.runners.composite_descriptive_figure_executor import _cohort_flow_labels
    from easyicu.research_agent.reporting.manuscript_figures import ManuscriptFigures, project_figure_reader_labels

    flow = pd.DataFrame({"concept_id": ["route_code", "another_code"]})
    assert _cohort_flow_labels(flow, {"route_code": "Referral pathway"}) == [
        "Referral pathway", "another code",
    ]
    report = ManuscriptFigures((), (), (), ({"text": "Counts by route_code."},))
    projected = project_figure_reader_labels(
        report, context=None, plan=SimpleNamespace(display_labels={"route_code": "Referral pathway"}), language="en",
    )
    assert projected.context_notes == ({"text": "Counts by referral pathway."},)


@pytest.mark.parametrize(("reviewer", "concern"), [
    ("CriticAgent", "The reasoning needs clinical review."),
    ("PipelineCritiqueFailSafe", "Reader content exposes codes with a registered display label."),
])
def test_blocked_critique_projects_cause_and_regeneration(tmp_path, reviewer, concern):
    plan = AnalysisPlan(
        research_question="Summarize the synthetic observation.",
        steps=[AnalysisStep(step_id="preview", intent="Deliver the report", host_delivery_kind="article_preview")],
        deliverables=PlanDeliverables(requested=("article_preview",), confirmed=True, source="user_edit"),
    )
    evidence = EvidenceStore(tmp_path)
    write_phase._persist_manuscript_critique(
        critique=CritiqueReport(status="blocked", reviewer=reviewer, concerns=[concern]),
        run_dir=tmp_path, evidence=evidence, producer="pipeline",
    )
    gates = {"execution_complete": True, "analysis_validated": True, "manuscript_generated": True}
    plan_payload = plan.model_dump(mode="json")
    web_gate = _gate_from_axes(gates, pending=False)
    assert _check_host_manuscript_delivery(
        run_dir=tmp_path, plan=plan_payload, owners=host_delivery_owners(plan_payload), axes=gates, gate=web_gate,
        manuscript_text="", provenance={}, documents=[], pdf_receipt=None,
    ) == {"article_preview"}
    apply_host_delivery_completion(gates, plan=plan, run_dir=tmp_path)
    outcome = completion_outcomes(gates)["manuscript_outcome"]
    assert outcome["reason_code"] == "manuscript_critique_blocked"
    assert outcome["concern"] == concern
    assert "regenerate" in outcome["forward_action"].lower()
    assert web_gate["manuscript_outcome"] == outcome
    assert project_stop_next_actions(web_gate) == []
    receipt = json.loads((tmp_path / HOST_DELIVERY_RECEIPT).read_text())
    assert receipt["deliveries"] == {}
    assert receipt["failures"]["article_preview"]["concern"] == concern


def test_open_section_does_not_downgrade_a_genuine_critic_block(tmp_path):
    from easyicu.research_agent.bounded_repair import RepairFeedback

    path = tmp_path / "manuscript_scaffold_bound.md"
    bound = "## Results\n\nThe analysis is described [source](evidence/source.json).\n\n## Conclusion\n"
    path.write_text(bound)
    feedback = (RepairFeedback("MANUSCRIPT_REQUIRED_SECTION_INCOMPLETE", "conclusion", {}),)
    binding = write_phase._BindingStageResult(
        bound, path, CritiqueReport(status="blocked", reviewer="CriticAgent"), review_critique_blocked=True,
    )
    assert not evaluate_editorial_draft_eligibility(
        binding=binding, prior_feedback=feedback, run_dir=tmp_path,
    ).eligible
    binding = replace(binding, review_critique_blocked=False)
    verdict = evaluate_editorial_draft_eligibility(binding=binding, prior_feedback=feedback, run_dir=tmp_path)
    assert verdict.eligible
    assert [(item.code, item.section) for item in verdict.open_items] == [
        ("MANUSCRIPT_REQUIRED_SECTION_INCOMPLETE", "Conclusion"),
    ]
    for rejected in (replace(binding, untraced_numerics=("400",)), replace(binding, review_critique_blocked=True)):
        assert not evaluate_editorial_draft_eligibility(
            binding=rejected, prior_feedback=feedback, run_dir=tmp_path,
        ).eligible
    assert not evaluate_editorial_draft_eligibility(
        binding=binding, prior_feedback=feedback, run_dir=tmp_path, delivered_authority_changed=True,
    ).eligible
    delivered, updated = maybe_deliver_editorial_draft(
        current=SimpleNamespace(), binding=binding, prior_feedback=feedback, last_rejection=(), findings=[],
        start=0, run_dir=tmp_path, evidence=None, receipt={},
    )
    assert delivered and is_delivered_with_open_items(tmp_path, updated.bound)
    assert updated.manuscript_critique.status == "needs_revision"
    assert "Items for the researcher to complete" in updated.bound


def test_refill_reuses_registered_scope_without_repeating_an_estimate():
    claim = _claim().model_copy(update={"estimand": "adjusted hazard ratio over 30 days"})
    scaffold = f"## Results\n\n{claim.placeholder}\n\n## Conclusion\n"
    candidate = refill_registered_result_sections(
        scaffold, sections=("conclusion",), primary_result_facts=(), records=(),
        evidence=SimpleNamespace(authoritative_scientific_claims=lambda _: (claim,)), plan=None, claim_labels={},
    )
    bound = expand_scientific_claim_tokens(candidate, resolve_claim=lambda _: claim).scaffold
    conclusion = _sections(bound)["Conclusion"]
    assert "positively associated" in conclusion
    assert "over 30 days" in conclusion
    assert "1.25" not in conclusion
