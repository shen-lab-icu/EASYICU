"""Unsupported results must be repaired or removed before publication."""

import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementError, EvidenceEnforcementMode, EvidenceStore
from easyicu.research_agent.authority.result_envelope_sidecar import publish_terminal_step_result_envelope_sidecar
from easyicu.research_agent.contracts.result_envelope import normalize_step_result_shadow
from easyicu.research_agent.literature import CitationRecord, LiteratureBundle, LiteratureScreeningDecision
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.schema import AnalysisPlan, ConceptDescriptor, CritiqueReport, ResearchContext

REJECTED = "The adjusted odds ratio was 7.891."
CRITIC_REJECTED = "A second interpretation was considered."
UNNAMED_READER_SENTENCE = "The discussion considers the unresolved_route classification."
REGISTERED_READER_SENTENCE = "The discussion considers referral pathway level 1."
SCAFFOLD = f"""# Synthetic monitoring study

**Keywords:** hypothetical study, monitoring

## Abstract

**Background:** Monitoring warrants study.

**Methods:** The study followed the registered procedure.

**Results:** This study describes baseline characteristics.

**Conclusions:** Independent validation is required.

## Introduction

The protocol described the context for monitoring [@synthetic_reference].

## Methods

### Study design and cohort

The protocol described eligible admissions [@synthetic_reference].

### Variables

Monitoring was described in the protocol. {{evidence:observation}}

### Statistical analysis

The protocol described the analysis.

### Software and reproducibility

The study used the registered workflow.

## Results

### Cohort characteristics

The prespecified analysis was performed.

### Primary association

{REJECTED}

The prespecified analysis was performed.

### Secondary analyses

The prespecified analysis was performed.

## Discussion

Independent validation may be useful [@synthetic_reference].

## Limitations

The observation was confined to the source setting.

## Conclusion

Independent validation is required.
"""


def _case(tmp_path, monkeypatch, action, *, resumed=False, critic_rejects=False, reader_sentence=None):
    evidence = EvidenceStore(tmp_path, enforcement_mode="strict")
    summary = {
        "interpretation_class": "adjusted_association", "effect_scale": "odds_ratio",
        "primary_estimate": 1.25, "odds_ratio": 1.25, "ci_lower": 1.1, "ci_upper": 1.4,
        "primary_estimate_interval": [1.1, 1.4], "analysis_role": "primary", "analysis_set": "complete_case",
        "exposure": "sensor reading", "outcome": "return event", "adjustment_covariates": ["setting"],
    }
    record = evidence.register_json(
        kind="statistic", description="Synthetic observations", payload=summary, filename="observation.json",
        evidence_id="observation", produced_by_step="observe", generation_mode="deterministic_standard",
    )
    authority = {"step_id": "observe", "evidence_id": record.evidence_id, "summary": summary}
    evidence.register_step_summary_numerics(**authority)
    (claim,) = evidence.register_step_summary_scientific_claims(**authority)
    envelope = normalize_step_result_shadow(step_id="observe", step_summary=summary, output_dir=tmp_path, status="ok")
    sidecar = publish_terminal_step_result_envelope_sidecar(
        snapshot_envelope=envelope, step_id="observe", attempt_id="synthetic_attempt",
        checkpoint_id="synthetic_checkpoint", script_evidence_id="synthetic_script",
        terminal_status="ok", evidence_store=evidence,
    )
    evidence.publish_success_aliases(sidecar.evidence_id, aliases=[sidecar.alias])
    steps = [{"step_id": "observe", "status": "ok", "step_summary": summary,
              "step_summary_evidence_id": record.evidence_id, "evidence_ids": [record.evidence_id, sidecar.evidence_id],
              "attempt_id": "synthetic_attempt", "checkpoint_id": "synthetic_checkpoint",
              "script_evidence_id": "synthetic_script"}]

    pipeline = SimpleNamespace(
        _evidence_enforcement_mode=EvidenceEnforcementMode.STRICT, _enable_latex=True,
        _enable_pdf_render=True, _latex_draft_watermark=False, _latex_venue_template="article",
        _enable_causal_audit=False, _enable_reporting_checklist=False, _enable_reviewer_round=False,
    )
    plan = AnalysisPlan(research_question="How was monitoring described?", steps=[])
    context = None
    if reader_sentence:
        plan = plan.model_copy(update={"display_labels": {
            "referral_pathway": "Referral pathway", "referral_pathway=1": "Direct referral",
        }})
        context = ResearchContext.model_validate({
            "research_question": plan.research_question,
            "cohort": {"cohort_name": "synthetic", "database": "synthetic", "n_stays": 100},
            "variables": [ConceptDescriptor(name="referral_pathway", dtype="object", observed_domain={
                "levels": [1, "unresolved_route"],
            })],
        })
    literature = LiteratureBundle(
        research_question=plan.research_question,
        citations=[CitationRecord(key="synthetic_reference", title="Synthetic study methods", authors=["Synthetic, A."],
                                  year="2025", venue="Synthetic Methods", doi="10.1000/synthetic")],
        screening_decisions=[LiteratureScreeningDecision(
            citation_key="synthetic_reference", source="synthetic_search", disposition="include",
            evidence_role="related_context", rationale="Synthetic reference for draft rendering.",
        )],
    )
    findings = []
    calls = []
    source = SCAFFOLD
    if critic_rejects:
        source = source.replace(REJECTED, "").replace("## Discussion", f"## Discussion\n\n{CRITIC_REJECTED}")
    if reader_sentence:
        source = source.replace(REJECTED, "").replace("## Discussion", f"## Discussion\n\n{reader_sentence}")

    def draft(*args, section_repair, **kwargs):
        return write_phase._DraftStageResult(
            (record,), ("observation",), None, "Unavailable" if section_repair is not None else None, source,
        )

    class Critic:
        def review_manuscript(self, *, scaffold, available_evidence_ids):
            if critic_rejects and CRITIC_REJECTED in scaffold:
                return CritiqueReport(
                    status="blocked", reviewer="Synthetic critic", unsupported_claims=[CRITIC_REJECTED],
                    concerns=["Some result-like sentences were filtered or remain unsupported."],
                )
            return CritiqueReport(status="pass", reviewer="Synthetic critic")

    def resolve(role):
        if action == "offline":
            raise RuntimeError("Provider unavailable")
        return object()

    def decide(llm, **kwargs):
        from easyicu.research_agent.reporting.writer_repair_decision import WriterRepairDecision

        calls.append(kwargs["missing_sentences"])
        if action == "invalid":
            raise ValueError("Invalid structured response")
        if action == "claim":
            assert "1.25" in kwargs["scientific_claims"][claim.claim_ref]
            assert kwargs["evidence_digest"] is None
            return [WriterRepairDecision(index=0, action="claim", claim_ref=claim.claim_ref)]
        if action == "rephrase":
            assert kwargs["label_repair_indexes"] == (0,)
            assert not kwargs["scientific_claims"]
            return [WriterRepairDecision(
                index=0, action="rephrase", replacement="The discussion considers referrals awaiting classification.",
            )]
        return [WriterRepairDecision(index=0, action=action)]

    monkeypatch.setattr(write_phase, "_draft_manuscript", draft)
    monkeypatch.setattr(write_phase, "decide_writer_evidence_repairs", decide)

    def run():
        return write_phase._draft_bind_and_repair_manuscript(
            pipeline, context=context, agent_context=None, evidence=evidence, findings=findings, literature=literature,
            per_step_records=steps, plan_result=SimpleNamespace(resume_state=None),
            execute_result=SimpleNamespace(plan=plan), critic=Critic(), role_resolver=resolve,
            prompt_version="synthetic", runtime_state=None, run_dir=tmp_path, run_id=tmp_path.name,
            run_language="en", writer_probe_mode=False, writer_probe_failed_steps=(),
            emit_progress=lambda *args, **kwargs: None,
        )

    draft_result, binding = run()
    if resumed:
        source = (tmp_path / "manuscript_scaffold.md").read_text()
        findings.clear()
        draft_result, binding = run()
    return pipeline, plan, evidence, findings, literature, steps, calls, draft_result, binding


def _publish(case, tmp_path):
    pipeline, plan, evidence, findings, literature, steps, _, _, binding = case
    write_phase._publish_and_audit_manuscript(
        pipeline, bound=binding.bound, bound_path=binding.bound_path, context=None, plan=plan,
        current_verified_evidence_records=(), evidence=evidence, findings=findings, literature=literature,
        manuscript_authors=None, manuscript_title="Synthetic study", per_step_records=steps,
        repro_envelope=None, run_dir=tmp_path, run_id=tmp_path.name, emit_progress=lambda *args, **kwargs: None,
    )


def test_writer_drops_only_the_rejected_sentence(tmp_path, monkeypatch):
    *_, calls, draft, binding = _case(tmp_path, monkeypatch, "drop")
    assert calls == [(REJECTED,)]
    assert REJECTED not in draft.scaffold
    assert "The prespecified analysis was performed." in binding.bound


def test_writer_selects_a_bound_result(tmp_path, monkeypatch):
    *_, calls, draft, binding = _case(tmp_path, monkeypatch, "claim")
    assert calls == [(REJECTED,)]
    assert REJECTED not in draft.scaffold
    primary = draft.scaffold.split("### Primary association", 1)[1].split("### Secondary analyses", 1)[0]
    assert "{claim:" in primary
    assert "1.250[^claim_" in binding.bound
    assert any(item.source_field in {"odds_ratio", "primary_estimate"}
               for item in binding.numeric_binding_map.values())


def test_critic_rejection_uses_the_targeted_repair(tmp_path, monkeypatch):
    *_, calls, _, binding = _case(tmp_path, monkeypatch, "drop", critic_rejects=True)
    assert calls == [(CRITIC_REJECTED,)]
    assert CRITIC_REJECTED not in binding.bound


def test_registered_reader_label_is_substituted_without_writer(tmp_path, monkeypatch):
    *_, calls, draft, binding = _case(
        tmp_path, monkeypatch, "offline", reader_sentence=REGISTERED_READER_SENTENCE,
    )
    assert not calls
    assert "Direct referral" in draft.scaffold
    assert REGISTERED_READER_SENTENCE not in binding.bound


def test_writer_rephrases_only_the_unregistered_reader_sentence(tmp_path, monkeypatch):
    *_, calls, draft, binding = _case(
        tmp_path, monkeypatch, "rephrase", reader_sentence=UNNAMED_READER_SENTENCE,
    )
    assert calls == [(UNNAMED_READER_SENTENCE,)]
    assert "referrals awaiting classification" in binding.bound
    assert "unresolved_route" not in draft.scaffold


def test_unregistered_reader_fallback_records_missing_label(tmp_path, monkeypatch):
    *_, calls, draft, binding = _case(
        tmp_path, monkeypatch, "offline", reader_sentence=UNNAMED_READER_SENTENCE,
    )
    assert not calls
    assert "unresolved_route" not in draft.scaffold
    assert "lacked a registered reader display label" in binding.bound
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_bytes())
    removed = next(
        item for item in receipt["delivered_with_open_items"]["items"] if item.get("claim_kind") == "reader terminology"
    )
    assert removed["reason_code"] == "MANUSCRIPT_UNREGISTERED_READER_CODE"


def test_resume_retains_the_verified_removal_record(tmp_path, monkeypatch):
    *_, calls, _, binding = _case(tmp_path, monkeypatch, "drop", resumed=True)
    assert calls == [(REJECTED,)]
    assert REJECTED not in binding.bound
    assert "A numeric result sentence was removed" in binding.bound


@pytest.mark.parametrize(("action", "expected_attempts"), [("invalid", 2), ("offline", 0)])
def test_fallback_delivers_watermarked_pdf(tmp_path, monkeypatch, action, expected_attempts):
    case = _case(tmp_path, monkeypatch, action)
    *_, calls, draft, binding = case
    assert REJECTED not in binding.bound
    assert "7.891" not in draft.scaffold
    assert len(calls) == expected_attempts
    receipt = json.loads((tmp_path / "manuscript_audit_repair.json").read_bytes())
    items = receipt["delivered_with_open_items"]["items"]
    removed = [item for item in items if "REMOVED_UNSUPPORTED_CLAIM" in item["code"]]
    assert len(removed) == 1
    assert removed[0]["section"] == "Results"
    assert "result" in removed[0]["instruction"]
    assert "registered" in removed[0]["instruction"]
    assert "7.891" not in json.dumps(receipt)
    _publish(case, tmp_path)
    pdf = tmp_path / "manuscript_scaffold.pdf"
    assert pdf.read_bytes().startswith(b"%PDF")
    if shutil.which("pdftotext"):
        rendered = subprocess.check_output(["pdftotext", str(pdf), "-"], text=True)
        assert "7.891" not in rendered
        assert "NOT FOR SUBMISSION" in rendered
    assert "7.891" not in (tmp_path / "manuscript_audit_appendix.md").read_text()


def test_render_blocks_numeric_injection_in_saved_tex(tmp_path, monkeypatch):
    case = _case(tmp_path, monkeypatch, "drop")
    write_text = type(tmp_path).write_text

    def alter_tex(path, content, **kwargs):
        if path.name == "manuscript_scaffold.tex":
            content = content.replace(r"\end{document}", "The adjusted odds ratio was 7.891.\n" + r"\end{document}")
        return write_text(path, content, **kwargs)

    monkeypatch.setattr(type(tmp_path), "write_text", alter_tex)
    with pytest.raises(EvidenceEnforcementError, match="MANUSCRIPT_REPAIR_AUTHORITY_CHANGED"):
        _publish(case, tmp_path)
    assert not (tmp_path / "manuscript_scaffold.pdf").exists()
