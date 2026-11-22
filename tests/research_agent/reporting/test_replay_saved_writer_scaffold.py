"""Synthetic replay inputs at the production Writer-to-binder boundary."""

import json

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceStore
from easyicu.research_agent.authority.result_envelope_sidecar import publish_terminal_step_result_envelope_sidecar
from easyicu.research_agent.contracts.result_envelope import normalize_step_result_shadow
from easyicu.research_agent.reporting.manuscript_post import bind_numeric_values
from easyicu.research_agent.reporting.write_phase import _store_raw_scaffold
from easyicu.research_agent.schema import AnalysisPlan
from tools import replay_manuscript_gates as replay


@pytest.fixture
def saved_run(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    root.mkdir()
    evidence = EvidenceStore(root, enforcement_mode="strict")
    summary = {
        "interpretation_class": "adjusted_association", "effect_scale": "odds_ratio",
        "primary_estimate": 1.25, "odds_ratio": 1.25, "ci_lower": 1.1, "ci_upper": 1.4,
        "primary_estimate_interval": [1.1, 1.4], "analysis_role": "primary", "analysis_set": "complete_case",
        "exposure": "probe signal", "outcome": "return event", "adjustment_covariates": ["probe setting"],
    }
    record = evidence.register_json(
        kind="statistic", description="Synthetic aggregate", payload=summary, filename="step_summary.json",
        evidence_id="probe_summary", produced_by_step="probe", generation_mode="deterministic_standard",
    )
    coordinates = {"step_id": "probe", "evidence_id": record.evidence_id, "summary": summary}
    evidence.register_step_summary_numerics(**coordinates)
    (claim,) = evidence.register_step_summary_scientific_claims(**coordinates)
    envelope = normalize_step_result_shadow(step_id="probe", step_summary=summary, output_dir=root, status="ok")
    sidecar = publish_terminal_step_result_envelope_sidecar(
        snapshot_envelope=envelope, step_id="probe", attempt_id="synthetic_attempt",
        checkpoint_id="synthetic_checkpoint", script_evidence_id="synthetic_script",
        terminal_status="ok", evidence_store=evidence,
    )
    evidence.publish_success_aliases(sidecar.evidence_id, aliases=[sidecar.alias])
    steps = [{"step_id": "probe", "status": "ok", "evidence_ids": [record.evidence_id, sidecar.evidence_id],
              "step_summary": summary, "step_summary_evidence_id": record.evidence_id,
              "attempt_id": "synthetic_attempt", "checkpoint_id": "synthetic_checkpoint",
              "script_evidence_id": "synthetic_script"}]
    plan = AnalysisPlan(research_question="How is the probe signal associated with return events?",
                        analysis_type="association_study", steps=[])
    (root / "analysis_plan.json").write_text(plan.model_dump_json())
    evidence.register_json(kind="log", description="Synthetic plan", payload=plan.model_dump(mode="json"),
                           filename="analysis_plan.json", evidence_id="analysis_plan", producer="planner",
                           generation_mode="llm")
    (root / "manifest.json").write_text(json.dumps({"per_step_records": steps}))
    (root / "run_status.json").write_text(json.dumps({
        "gates": {"execution_complete": True, "analysis_validated": True},
        "manuscript_outcome": {"status": "passed"},
    }))
    scaffold = f"# Probe observations\n\n## Results\n\n{claim.placeholder}\n"
    bound, _, _ = bind_numeric_values(evidence.bind_manuscript(scaffold, per_step_records=steps),
                                       evidence=evidence, per_step_records=steps)
    (root / "manuscript_scaffold_bound.md").write_text(bound)

    # Request host repair even when the deliberately short saved draft is eligible
    # for an editorial appendix. Keep its evidence and numeric audits intact.
    audit = replay._audit_candidate

    def request_host_repair(*args, **kwargs):
        ready, numeric, complete, count = audit(*args, **kwargs)
        if args[2] == "bound":
            return False, numeric, complete, 0
        return ready, numeric, complete, count

    monkeypatch.setattr(replay, "_audit_candidate", request_host_repair)
    return evidence, scaffold


def _current(evidence, tmp_path):
    return replay.replay_run(evidence.root, scratch=tmp_path, repair=True, explain=True)


def _save(evidence, text):
    _store_raw_scaffold(evidence.root, text, evidence=evidence, prompt_version="synthetic")


def test_bound_only_results_report_a_replay_limit(saved_run, tmp_path):
    evidence, _ = saved_run
    result = _current(evidence, tmp_path)
    assert result["explanation"]["writer_input"] == "bound_fallback"
    assert result["outcome"] == "legacy_evidence_incompatible"
    assert result["blocking_reasons"] == [{
        "code": "replay_writer_scaffold_unavailable", "module": "write_phase", "class": "replay_limit",
    }]


def test_versioned_checkpoint_passes_strict_claim_authority(saved_run, tmp_path, monkeypatch):
    evidence, scaffold = saved_run
    _save(evidence, "# Earlier Writer checkpoint\n")
    _save(evidence, scaffold)
    enforced = []
    enforce = EvidenceStore.enforce_evidence_bound_scaffold

    def observe(self, text, **kwargs):
        result = enforce(self, text, **kwargs)
        if "{claim:" in text:
            enforced.append(result)
        return result

    monkeypatch.setattr(EvidenceStore, "enforce_evidence_bound_scaffold", observe)
    result = _current(evidence, tmp_path)
    assert result["explanation"]["writer_input"] == "registered_scaffold"
    assert enforced and all(not removed for _, removed in enforced)


def test_mismatched_checkpoint_is_never_admitted(saved_run, tmp_path):
    evidence, scaffold = saved_run
    _save(evidence, scaffold)
    path = evidence.root / "manuscript_scaffold.md"
    path.write_text(scaffold.replace("Probe observations", "Unsealed title"))
    target = tmp_path / "snapshot"
    replay._snapshot(evidence.root, target)
    assert not (target / path.name).exists()


def test_method_contradiction_explains_registered_field(saved_run, tmp_path):
    evidence, scaffold = saved_run
    sentence = "This study was a randomized trial."
    _save(evidence, scaffold.replace("## Results", f"## Methods\n\n{sentence}\n\n## Results"))
    result = _current(evidence, tmp_path)
    assert result["outcome"] == "blocked"
    assert "MANUSCRIPT_METHOD_RECORD_CONTRADICTION" in {r["code"] for r in result["blocking_reasons"]}
    assert result["explanation"]["method_record_contradictions"] == [{
        "section": "Methods", "source_fields": ["analysis_type"], "kind": "design", "sentence": sentence,
    }]


def test_unverified_evidence_explains_resolver_failure(saved_run, tmp_path):
    evidence, scaffold = saved_run
    _save(evidence, scaffold + "\n## Funding\n\nThe study received no funding {evidence:missing_receipt}.\n")
    result = _current(evidence, tmp_path)
    assert result["outcome"] == "blocked"
    assert "MANUSCRIPT_UNVERIFIED_EVIDENCE" in {r["code"] for r in result["blocking_reasons"]}
    assert result["explanation"]["unverified_evidence"] == [
        {"evidence_id": "missing_receipt", "reason_class": "not_in_snapshot"},
    ]
