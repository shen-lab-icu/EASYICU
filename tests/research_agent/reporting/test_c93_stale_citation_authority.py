"""The host reconciles stale citations without losing registered authority."""

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from easyicu.research_agent.audits.envelope_consumers import RegisteredOutputEnvelopeConsumer
from easyicu.research_agent.authority.evidence_store import (
    EvidenceEnforcementError,
    EvidenceEnforcementMode,
    EvidenceStore,
)
from easyicu.research_agent.literature import CitationRecord, LiteratureBundle, LiteratureScreeningDecision
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.reporting.administrative_authority import render_manuscript_administrative_sections
from easyicu.research_agent.reporting.manuscript_audit_repair import (
    EVIDENCE_REMOVAL,
    UnregisteredEvidence,
    enforce_after_evidence_removals,
    sentence_key,
    unregistered_evidence_feedback,
)
from easyicu.research_agent.reporting.manuscript_post import _remove_unregistered_evidence_placeholders
from easyicu.research_agent.schema import AnalysisPlan, CritiqueReport


OWNER = "statistic_step_summary_synthetic"
STALE = "retired_protocol"
SENTENCE = f"The analysis used the archived cohort summaries {{evidence:{OWNER}}} {{evidence:{STALE}}}."
SCAFFOLD = f"""# Analysis of a synthetic cohort

**Keywords:** synthetic, cohort, reporting

## Abstract

**Background:** Structured research reports make observational studies easier to interpret [@sample_protocol].

**Methods:** We analyzed a synthetic sample recorded in the study ledger.

**Results:** The cohort comprised 240 stays {{evidence:{OWNER}}}. The prespecified analysis was performed.

**Conclusions:** This study describes baseline characteristics. Independent validation is required.

## Introduction

Prior work documents cohort selection for observational studies [@sample_protocol].

## Methods

The protocol describes cohort selection and follow-up [@sample_protocol].

### Study design and cohort
{SENTENCE}

### Variables
The outcome was recorded for each eligible stay.

### Statistical analysis
Analysis used descriptive summaries.

### Software and reproducibility
Software artifacts were recorded in the study ledger.

## Results

This section explains the prespecified study design.

Context for the analysis is described here.

### Cohort characteristics
The cohort comprised 240 stays {{evidence:{OWNER}}}.

### Descriptive results
The outcome count was 30 {{evidence:{OWNER}}}.

## Discussion

The protocol informs interpretation of the records in the retrospective sample [@sample_protocol].

The protocol informs interpretation of the records in the retrospective sample [@sample_protocol].

## Limitations

Independent validation requires a separate sample.

## Conclusion

The prespecified analysis was performed.

Independent validation is required.
""" + "\n" + render_manuscript_administrative_sections(None)


@pytest.fixture
def strict_run(tmp_path, monkeypatch):
    monkeypatch.setattr(RegisteredOutputEnvelopeConsumer, "authoritative_writer_records",
                        lambda self, records, **kwargs: records)
    store = EvidenceStore(tmp_path, enforcement_mode=EvidenceEnforcementMode.STRICT)
    summary = {"cohort_n": 240, "events": 30}
    for eid in (OWNER, "other_summary"):
        store.register_json(
            kind="statistic", description="Synthetic summary", payload=summary,
            filename=f"{eid}.json", evidence_id=eid, produced_by_step="sample",
            generation_mode="deterministic_standard",
        )
    store.register_step_summary_numerics(step_id="sample", evidence_id=OWNER, summary=summary)
    records = [{"step_id": "sample", "status": "ok", "generation_mode": "deterministic_standard",
                "step_summary": summary, "step_summary_evidence_id": OWNER,
                "evidence_ids": [OWNER, "other_summary"]}]
    plan = AnalysisPlan(research_question="Describe a synthetic sample.", analysis_type="descriptive", steps=[])
    literature = LiteratureBundle(
        research_question=plan.research_question,
        citations=[CitationRecord(key="sample_protocol", title="Synthetic sampling protocol",
                                  authors=["Synthetic, A."], year="2025", venue="Synthetic Methods")],
        screening_decisions=[LiteratureScreeningDecision(
            citation_key="sample_protocol", source="synthetic_search", disposition="include",
            evidence_role="related_context", rationale="Synthetic methodological context.",
        )],
    )
    names = store.current_resolvable_names(records)
    locations = []
    scaffold, _ = _remove_unregistered_evidence_placeholders(
        SCAFFOLD, allowed_evidence_ids=names, on_remove=lambda *item: locations.append(item),
    )
    stale = unregistered_evidence_feedback(SCAFFOLD, locations)
    assert len(stale) == 1
    initial = write_phase._DraftStageResult((), names, None, None, scaffold, unregistered_evidence=stale)

    def draft(*args, section_repair=None, **kwargs):
        return initial if section_repair is None else replace(initial, writer_error_message="Scripted repair unavailable.")

    monkeypatch.setattr(write_phase, "_draft_manuscript", draft)
    critic = SimpleNamespace(review_manuscript=lambda **kwargs: CritiqueReport(status="pass", reviewer="synthetic"))

    def run():
        return write_phase._draft_bind_and_repair_manuscript(
            SimpleNamespace(_evidence_enforcement_mode=EvidenceEnforcementMode.STRICT),
            context=None, agent_context=None, evidence=store, findings=[], literature=literature,
            per_step_records=records, plan_result=SimpleNamespace(resume_state=None),
            execute_result=SimpleNamespace(plan=plan), critic=critic, role_resolver=lambda _: None,
            prompt_version="test", runtime_state=SimpleNamespace(semantics=None), run_dir=tmp_path,
            run_id="synthetic", run_language="en", writer_probe_mode=False, writer_probe_failed_steps=(),
            emit_progress=lambda *args, **kwargs: None,
        )

    return run


def test_host_reconciles_stale_citation_and_delivers_the_bound_body(tmp_path, strict_run):
    draft, binding = strict_run()
    assert binding.manuscript_critique.status in {"pass", "needs_revision"}
    assert not binding.filter_feedback
    assert STALE not in draft.scaffold and STALE not in binding.bound
    methods = draft.scaffold.split("## Methods", 1)[1].split("## Results", 1)[0]
    assert f"The analysis used the archived cohort summaries {{evidence:{OWNER}}}." in methods
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_bytes())
    assert receipt["host_convergence"]["status"] == "converged"
    assert receipt["status"] == "delivered_with_open_items"
    assert receipt["binding_filter_removals"] == [{
        "code": EVIDENCE_REMOVAL, "path": "methods",
        "facts": {"evidence_id": STALE, "sentence_removed": False},
    }]
    delivered = binding.bound_path.read_bytes()
    assert delivered == binding.bound.encode()
    provenance = json.loads((tmp_path / "manuscript_provenance.json").read_bytes())
    assert provenance["manuscript_sha256"] == hashlib.sha256(delivered).hexdigest()


@pytest.mark.parametrize("change", ["drop", "source"])
def test_reconciled_citation_never_excuses_changed_numeric_authority(
    strict_run, monkeypatch, change,
):
    bind = write_phase._bind_and_review_manuscript
    calls = 0

    def alter_rebind(*args, **kwargs):
        nonlocal calls
        result = bind(*args, **kwargs)
        calls += 1
        if calls == 1:
            return result
        if change == "drop":
            return replace(result, numeric_binding_map={})
        changed = {key: {**claim.to_dict(), "evidence_id": "other_summary"}
                   for key, claim in result.numeric_binding_map.items()}
        return replace(result, numeric_binding_map=changed)

    monkeypatch.setattr(write_phase, "_bind_and_review_manuscript", alter_rebind)
    with pytest.raises(EvidenceEnforcementError, match="MANUSCRIPT_REPAIR_AUTHORITY_CHANGED"):
        strict_run()


def test_stale_sentence_rejection_preserves_the_section_token_count():
    sentence = f"The alternate analysis was reported {{evidence:{OWNER}}}."
    other = f"The sample definition appears here {{evidence:{OWNER}}}."
    scaffold = f"## Methods\n\n{sentence} {other}\n"
    stale = (UnregisteredEvidence("methods", sentence_key(sentence), STALE),)

    def enforce(text):
        if sentence in text:
            raise EvidenceEnforcementError("STRICT rejection", detail={"removed_sentences": [sentence]})
        return text, []

    with pytest.raises(EvidenceEnforcementError, match="MANUSCRIPT_REPAIR_AUTHORITY_CHANGED") as stop:
        enforce_after_evidence_removals(scaffold, stale, enforce)
    assert stop.value.detail["check"] == "section_tokens"
