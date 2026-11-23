"""Reader coverage is repaired from registered aggregate sources."""

import csv
import json
import re
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.reporting.manuscript_draft_delivery import evaluate_editorial_draft_eligibility
from easyicu.research_agent.reporting.report_fact import DescriptiveReportFact
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep


MANUSCRIPT = """# Scheduled follow-up

## Abstract

**Methods:** Follow-up was scheduled.

**Results:** Recovery was compared between the groups.

**Conclusions:** The study describes recorded follow-up.

## Methods

### Variables

The scheduled contact was the exposure.

## Results

### Primary results

Recovery was compared between the groups.

## Conclusion

The results apply to scheduled follow-up.
"""


def _question(root, plan, *, include_comparison=True):
    entries = [
        ("r1", "analysis", ["contact"], "Estimate the proportion with a scheduled contact."),
        ("r2", "estimand", ["contact", "recovery"], "Compare recovery between the contact groups."),
    ]
    stated = [
        dict(id=key, kind=kind, concepts=concepts, quote=quote, aim_role="primary", coverage="plan")
        for key, kind, concepts, quote in entries[:2 if include_comparison else 1]
    ]
    record = {
        "schema_version": "easyicu.question_requirements/1",
        "question": plan.research_question,
        "stated": stated,
        "denoted_columns": {},
        "judged": [
            dict(id=item["id"], owner_step_ids=["followup"], disposition="covered") for item in stated
        ],
    }
    (root / "question_requirements.json").write_text(json.dumps(record), encoding="utf-8")


def _sources(root, *, with_recovery=True, write_question=True):
    root.mkdir(parents=True, exist_ok=True)
    plan = AnalysisPlan(research_question="Describe follow-up and compare recovery.", steps=[
        AnalysisStep(step_id="followup", intent="Summarize follow-up.", planned_analysis_role="primary",
                     expected_outputs=["table:exposure_outcome_distribution"]),
        AnalysisStep(step_id="timing", intent="Audit timestamps."),
    ])
    context = SimpleNamespace(
        primary_exposure="contact", target_outcome="recovery", endpoint=None, variables=(),
    )
    store = EvidenceStore(root, enforcement_mode="strict")
    path = root / "summary.json"
    path.write_text('{"n": 420, "contact_n": 30, "recovery_n": 170, "other_n": 370}', encoding="utf-8")
    record = store.register_file(
        source_path=path, evidence_id="followup_summary", kind="statistic",
        description="Synthetic aggregates", produced_by_step="followup",
    )
    for field, value in (("n", 420), ("contact_n", 30), ("recovery_n", 170), ("other_n", 370)):
        store.register_numeric_claim(value=str(value), canonical=value, evidence_id=record.evidence_id,
                                     step_id="followup", source_field=field)
    common = dict(subsection="Primary results", evidence_id=record.evidence_id,
                  source_sha256=record.sha256, step_id="followup")
    occurrence = DescriptiveReportFact(
        text="Scheduled contact was recorded for 30 of 420 visits",
        source_fields=("contact_n", "n"), product_id="table:exposure_outcome_distribution",
        outcome="exposure_distribution", **common,
    )
    recovery = DescriptiveReportFact(
        text="Recovery was observed in 170 of 420 visits across the comparison groups",
        source_fields=("recovery_n", "n"), outcome="recovery", **common,
    )
    draft = MANUSCRIPT.replace("Recovery was compared between the groups.", recovery.scaffold)
    if write_question:
        _question(root, plan)
    return store, plan, context, [
        {"step_id": "followup", "status": "ok", "evidence_ids": [record.evidence_id]},
    ], (occurrence, recovery) if with_recovery else (occurrence,), draft


def _audit(store, records, *, before, missing, rule="", wide=False):
    path = store.root / ("measurement_source_audit.csv" if wide else "event_timing_audit.csv")
    row = {
        "concept": "recovery", "variable": "recovery", "value_column": "recovery_time",
        "indicator_semantics": "conditional_event_time", "event_present_n": 420,
        "qualifier_counts": f"before_origin_within_present={before}; missing_event_time_within_present={missing}",
        "handling_rule": rule,
    }
    if wide:
        del row["qualifier_counts"]
        row.update(before_origin_n=before, value_missing_n=missing)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    source = store.register_file(
        source_path=path, kind="table", description="Aggregate event timing audit",
        evidence_id="timing_table", producer="runner", produced_by_step="timing",
        generation_mode="deterministic_standard",
    )
    records.append({"step_id": "timing", "status": "ok", "evidence_ids": [source.evidence_id]})


def _project(inputs):
    from easyicu.research_agent.reporting import write_phase
    from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
    from easyicu.research_agent.reporting.manuscript_method_facts import method_fact_binding

    store, plan, context, records, facts, draft = inputs
    bound = store.bind_manuscript(draft, per_step_records=records)
    sources = method_fact_binding(store, records)
    if not hasattr(write_phase, "bind_with_reader_coverage"):
        return (*bind_numeric_values(bound, evidence=store, per_step_records=records, **sources), ())
    return write_phase.bind_with_reader_coverage(
        bound, evidence=store,
        per_step_records=records, enforcement_mode=store.enforcement_mode, literature=None,
        numeric_sources=sources, facts=facts, plan=plan,
        context=context, claim_labels={},
    )


def test_missing_aim_is_inserted_in_both_reader_sections(tmp_path):
    inputs = _sources(tmp_path)
    bound, _, _, feedback = _project(inputs)
    abstract, conclusion = bound.split("**Results:**", 1)[1].split("## Conclusion")
    assert "scheduled contact was recorded for 30" in abstract.casefold().split("**Conclusions:**")[0]
    assert "scheduled contact was recorded for 30" in conclusion.casefold()
    assert not feedback
    from tools.replay_manuscript_gates import _numeric_replay

    assert not _numeric_replay(bound, "bound", evidence=inputs[0], steps=inputs[3], literature=None)[2]


def test_missing_registered_result_remains_editorial(tmp_path):
    bound, numbers, _, feedback = _project(_sources(tmp_path, with_recovery=False))
    eligibility = evaluate_editorial_draft_eligibility(
        binding=SimpleNamespace(bound=bound, numeric_binding_map=numbers, editorial_feedback=feedback),
        prior_feedback=(), findings=(),
    )
    assert eligibility.eligible
    assert {item.section for item in eligibility.open_items} == {"Abstract", "Conclusion"}
    assert all(item.code == "MANUSCRIPT_PRIMARY_AIM_RESULT_UNAVAILABLE" for item in eligibility.open_items)


@pytest.mark.parametrize("wide", [False, True], ids=["timing_view", "wide_audit"])
def test_timing_flags_and_handling_form_one_bound_sentence(tmp_path, wide):
    inputs = _sources(tmp_path, write_question=False)
    _audit(inputs[0], inputs[3], before=20, missing=20,
           rule="Excluded both flagged classes from time based estimation", wide=wide)
    bound, numbers, _, feedback = _project(inputs)
    lines = [line for line in bound.splitlines() if "timing audit" in line]
    assert len(lines) == 1
    line = lines[0]
    assert "before the audit origin" in line and "missing timestamps" in line
    assert "Excluded both flagged classes from time based estimation" in line
    refs = re.findall(r"\[\^(claim_\d+)\]", line)
    fields = ["before_origin_n", "value_missing_n"] if wide else [
        "before_origin_within_present", "missing_event_time_within_present"]
    assert [numbers[ref].source_field.rsplit(".", 1)[-1] for ref in refs] == fields
    assert not feedback
    from easyicu.research_agent.reporting.manuscript_answer_coverage import timing_audit_facts
    from tools.replay_manuscript_gates import _numeric_replay

    store, plan, context, records, _, _ = inputs
    verified = {record.evidence_id: record for record in store.current_verified_records(records)}
    timing_facts = tuple(fact for fact, _ in timing_audit_facts(store, verified, plan=plan, context=context))
    assert not _numeric_replay(
        bound, "bound", evidence=store, steps=records, literature=None, timing_facts=timing_facts,
    )[2]


def test_no_flags_produce_no_sentence(tmp_path):
    inputs = _sources(tmp_path, write_question=False)
    _audit(inputs[0], inputs[3], before=0, missing=0)
    bound, _, _, feedback = _project(inputs)
    assert "timing audit" not in bound
    assert not feedback

    flagged = _sources(tmp_path / "flagged", write_question=False)
    _audit(flagged[0], flagged[3], before=20, missing=0)
    assert "timing audit" in _project(flagged)[0]


def test_unregistered_timing_handling_is_an_open_item(tmp_path):
    inputs = _sources(tmp_path, write_question=False)
    _audit(inputs[0], inputs[3], before=20, missing=0)
    bound, _, _, feedback = _project(inputs)
    assert "timing audit" in bound
    assert [item.code for item in feedback] == ["MANUSCRIPT_TIMING_HANDLING_UNRECORDED"]


def test_aim_sentence_cannot_borrow_a_number_from_another_source(tmp_path):
    from dataclasses import replace

    store, plan, context, records, (fact, recovery), draft = _sources(tmp_path)
    invalid = replace(fact, text=fact.text.replace("30", "370"))
    bound, _, _, feedback = _project((store, plan, context, records, (invalid, recovery), draft))
    assert "scheduled contact was recorded" not in bound.casefold()
    assert {item.path for item in feedback} == {"abstract", "conclusion"}
