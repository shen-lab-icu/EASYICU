"""Synthetic checks for replay's live adjudication and offline repair boundary."""

import json

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementError, EvidenceStore
from easyicu.research_agent.authority.plan_lifecycle import ApprovedExecutablePlan, persist_approved_executable_plan
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.reporting.manuscript_audit_repair import adjudicate_registered_sentences
from easyicu.research_agent.reporting.manuscript_draft_delivery import stop_for_integrity_codes
from easyicu.research_agent.reporting.manuscript_finding_classes import (
    METHOD_RECORD_CONTRADICTION,
    NUMERIC_PROVENANCE_FAILED,
    UNVERIFIED_EVIDENCE,
)
from easyicu.research_agent.reporting.manuscript_host_convergence import _render_registered_adjustment_sentence
from easyicu.research_agent.reporting.write_phase import _manifest_caveat_finding
from easyicu.research_agent.schema import AnalysisPlan, ResearchContext, ValidationFinding
from tools import replay_manuscript_gates as replay
from tools import replay_manuscript_repair as repair


COVERAGE = "MANUSCRIPT_PRIMARY_RESULT_COVERAGE_INCOMPLETE"
REPEATED = "MANUSCRIPT_REPEATED_SENTENCE"


@pytest.mark.parametrize("invalid", [
    "initial trace, sensor channel, and station class",
    "initial trace and sensor axis",
    "initial trace, sensor axis, station class, and device group",
], ids=["wrong", "missing", "extra"])
def test_host_covariate_labels_preserve_the_registered_set(tmp_path, invalid):
    root = tmp_path / "archive"
    root.mkdir()
    evidence = EvidenceStore(root, enforcement_mode="strict")
    contexts = {"trace_key": "Patient initial trace", "axis_key": "Patient sensor axis"}
    plan = AnalysisPlan(
        research_question="How does the signal vary across records?", analysis_type="association_study",
        revision=2, steps=[], display_labels={"station_key": "Station class."},
        adjustment_proposal={
            "source_step_id": "probe", "source_requirement_id": "adjusted",
            "covariates": [*contexts, "station_key"],
        },
    )
    context = ResearchContext(
        research_question=plan.research_question,
        cohort={"cohort_name": "Synthetic observations", "database": "synthetic", "n_stays": 100},
        variables=[{"name": key, "dtype": "float", "description": value} for key, value in contexts.items()],
    )
    for name, payload, producer, mode in (
        ("analysis_plan_revision_2", plan, "planner", "llm"),
        ("research_context", context, "pipeline", "system"),
    ):
        evidence.register_json(
            kind="log", description="Synthetic registered input", payload=payload.model_dump(mode="json"),
            filename=f"{name}.json", evidence_id=name, producer=producer, generation_mode=mode,
        )
    payload = plan.model_dump(mode="json")
    payload["display_labels"] = {}
    approval = {
        "schema_version": "easyicu.approved_executable_plan/1",
        "plan_payload": payload, "plan_sha256": canonical_sha256(payload),
        "normalized_plan_authority_sha256": "a" * 64, "plan_review_authority_sha256": "b" * 64,
        "decision_set_sha256": "c" * 64,
    }
    approved = ApprovedExecutablePlan(**approval, authority_sha256=canonical_sha256(approval))
    persist_approved_executable_plan(run_dir=root, evidence=evidence, approved=approved)
    rendered = _render_registered_adjustment_sentence(
        tuple(reversed(plan.adjustment_proposal.covariates)), context=context,
        reader_display_labels=plan.display_labels, preserved_tokens=("{evidence:approved_executable_plan_revision_2}",),
    )
    assert rendered is not None
    for store in (evidence, replay._snapshot(root, tmp_path / "snapshot")):
        def audit(sentence):
            return adjudicate_registered_sentences(
                f"## Methods\n\n{sentence}\n", evidence=store, run_dir=store.root,
                per_step_records=[], audit_only=True,
            )

        audit(rendered)
        with pytest.raises(EvidenceEnforcementError) as stop:
            audit(f"The adjustment set was {invalid}. {{evidence:approved_executable_plan_revision_2}}")
        assert stop.value.detail["reason_codes"] == [METHOD_RECORD_CONTRADICTION]


def _receipt(root, *, targeted=True, evidence_checks="pending"):
    path = root / "manuscript_audit_repair.json"
    path.write_text(json.dumps({
        "stop_reason": "integrity_finding_present",
        "attempts": [{
            "audit_codes": [COVERAGE, REPEATED], "status": "rejected",
            "section_keys": ["results", "conclusion"] if targeted else ["methods"],
            "evidence_checks": evidence_checks, "input_excerpt": "PRIVATE",
        }],
    }), encoding="utf-8")


def _replay_repair(evidence, *, saved_reasons=()):
    explanation = {}
    result = {}
    plan = AnalysisPlan(research_question="How does the recorded signal vary?", steps=[])
    _, _, _, _, reasons = replay._try_host_repair(
        evidence.root, "# Synthetic draft\n", evidence, [], plan, None, None, "en", saved_reasons,
        result, proofs=None, explanation=explanation,
    )
    return result.get("outcome", "blocked"), {reason.code for reason in reasons}, explanation


@pytest.mark.parametrize("independent", [
    None, NUMERIC_PROVENANCE_FAILED, UNVERIFIED_EVIDENCE, "wrong_sections", "evidence_check_failed",
], ids=["model-only", "numeric", "named-evidence", "wrong-sections", "evidence-check-failed"])
def test_writer_limit_requires_a_matching_repair_without_independent_integrity(tmp_path, monkeypatch, independent):
    evidence = EvidenceStore(tmp_path, enforcement_mode="strict")

    def stopped(root, scaffold, *, roles, **kwargs):
        _receipt(
            root, targeted=independent != "wrong_sections",
            evidence_checks="fail" if independent == "evidence_check_failed" else "pending",
        )
        roles.requested.add("writer_repair")
        roles.writer_repair_sections = {frozenset({"results", "conclusion"})}
        codes = [COVERAGE, UNVERIFIED_EVIDENCE]
        if independent == NUMERIC_PROVENANCE_FAILED:
            codes.append(independent)
        detail = {"missing_evidence_ids": ["probe_absent"]} if independent == UNVERIFIED_EVIDENCE else {}
        raise stop_for_integrity_codes(codes, detail)

    monkeypatch.setattr(repair, "run_host_repair", stopped)
    outcome, reasons, explanation = _replay_repair(evidence)
    assert explanation["audit_repair"] == {
        "attempt_count": 1, "audit_codes": [[COVERAGE, REPEATED]],
        "requested_writer_roles": ["writer_repair"], "stop_reason": "integrity_finding_present",
    }
    assert "PRIVATE" not in str(explanation)
    if independent is None:
        assert explanation["requires_model_repair"] == [COVERAGE, REPEATED]
        assert outcome == "replay_llm_call_required"
        assert not reasons
    else:
        assert "requires_model_repair" not in explanation
        assert outcome == "blocked"
        assert (independent if independent == NUMERIC_PROVENANCE_FAILED else UNVERIFIED_EVIDENCE) in reasons


def test_empty_resolver_ids_explain_binding_findings_and_receipt_evidence_checks(tmp_path, monkeypatch):
    evidence = EvidenceStore(tmp_path, enforcement_mode="strict")
    record = evidence.register_json(
        kind="log", description="Synthetic source", payload={}, filename="data_provenance.json",
        evidence_id="probe_source", producer="pipeline", generation_mode="system",
    )
    evidence.update_record(record.evidence_id, finding_severity="warning")

    def stopped(pipeline, *, findings, run_dir, **kwargs):
        bound = evidence.bind_manuscript("The source was registered {evidence:probe_source}.", per_step_records=[])
        (run_dir / "manuscript_scaffold_bound.md").write_text(bound, encoding="utf-8")
        findings.extend([
            _manifest_caveat_finding(bound),
            ValidationFinding(validator="evidence_bound_writer", severity="warning", message="PRIVATE",
                              detail={"missing_evidence_ids": ["probe_demoted"]}),
        ])
        _receipt(run_dir, evidence_checks="filtered")
        raise stop_for_integrity_codes((UNVERIFIED_EVIDENCE,))

    monkeypatch.setattr(repair.write_phase, "_draft_bind_and_repair_manuscript", stopped)
    outcome, reasons, explanation = _replay_repair(evidence)
    assert outcome == "blocked"
    assert UNVERIFIED_EVIDENCE in reasons
    assert explanation["unverified_evidence"] == []
    assert explanation["unverified_evidence_sources"] == {
        "demoted_missing_ids": ["probe_demoted"],
        "caveat_finding": [{"evidence_id": record.evidence_id, "severity": "warning"}],
        "evidence_checks": ["filtered"],
    }
    assert "PRIVATE" not in str(explanation)
