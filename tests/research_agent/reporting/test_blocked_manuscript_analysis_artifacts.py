import json
from types import SimpleNamespace

import pytest

from easyicu.research_agent.authority.evidence_store import EvidenceEnforcementError, EvidenceStore
from easyicu.research_agent.reporting import write_phase
from easyicu.research_agent.schema import AnalysisPlan, AnalysisStep, CritiqueReport


@pytest.mark.parametrize("diagnostic_write_fails", [False, True], ids=["refresh", "write-error"])
def test_integrity_stop_refreshes_analysis_artifacts_without_using_rejected_prose(tmp_path, monkeypatch, diagnostic_write_fails):
    evidence = EvidenceStore(tmp_path)
    step = AnalysisStep(step_id="synthetic_model", intent="Estimate an association", expected_outputs=["table:effect"])
    plan = AnalysisPlan(research_question="Is the synthetic exposure associated with the outcome?", steps=[step])
    script = evidence.register_text(
        kind="code", description="Synthetic analysis code", filename="synthetic.py",
        text="estimate = None\n", produced_by_step=step.step_id,
    )
    effect = evidence.register_json(
        kind="table", description="Synthetic logistic odds ratio", filename="effect.json",
        payload={"estimand": "odds ratio"}, produced_by_step=step.step_id,
    )
    records = [{"step_id": step.step_id, "status": "ok", "evidence_ids": [script.evidence_id, effect.evidence_id]}]
    pipeline = SimpleNamespace(
        _enable_causal_audit=True, _enable_reporting_checklist=True,
        _reporting_checklist_names=["strobe"],
        _enable_latex=False, _enable_reviewer_round=False,
        _user_extension_activation=SimpleNamespace(receipt={"activation_sha256": "a" * 64, "skills": [], "mcp_servers": []}),
    )
    context = SimpleNamespace(research_question=plan.research_question, cohort=None, user_preferences=None)
    findings = []
    plan_result = SimpleNamespace(
        plan=plan, context=context, agent_context=context, evidence=evidence, findings=findings,
        role_resolver=lambda _: object(), prompt_version="test", repro_envelope=None,
    )
    execute_result = SimpleNamespace(plan=plan, runtime_state=object(), per_step_records=records)
    bound_path = tmp_path / "manuscript_scaffold_bound.md"
    bound = evidence.bind_manuscript(f"# Abstract\n\nSynthetic exposure caused the outcome {{evidence:{effect.evidence_id}}}.", per_step_records=records)
    bound_path.write_text(bound, encoding="utf-8")
    evidence.register_file(
        kind="log", description="Earlier bound scaffold", source_path=bound_path, evidence_id="manuscript_scaffold_bound",
    )
    write_phase._publish_and_audit_manuscript(
        pipeline, bound=bound, bound_path=bound_path, context=context, plan=plan,
        current_verified_evidence_records=evidence.current_verified_records(records), evidence=evidence,
        findings=findings, literature=None, manuscript_authors=None, manuscript_title=None,
        per_step_records=records, repro_envelope=None, run_dir=tmp_path, run_id="synthetic",
        emit_progress=lambda *args, **kwargs: None,
    )
    audit_path = tmp_path / "causal_audit_report.json"
    checklist_path = tmp_path / "reporting_checklist_strobe.json"
    assert json.loads(audit_path.read_text())["language_hits"]
    assert json.loads(checklist_path.read_text())["items"][0]["status"] == "partial"
    prior_audit = evidence.get("causal_audit_report")
    findings.clear()

    monkeypatch.setattr(write_phase, "_activate_publication_figure", lambda *args, **kwargs: None)
    monkeypatch.setattr(write_phase, "_activate_publication_inputs", lambda *args, **kwargs: None)
    monkeypatch.setattr(write_phase, "execution_gate_status", lambda **kwargs: {"execution_complete": True})
    monkeypatch.setattr(write_phase, "_draft_bind_and_repair_manuscript", lambda *args, **kwargs: (
        SimpleNamespace(), write_phase._BindingStageResult(
            bound, bound_path, CritiqueReport(status="pass", reviewer="test"),
            integrity_codes=("MANUSCRIPT_REGISTERED_LABEL_LEAK",),
        ),
    ))
    monkeypatch.setattr(write_phase, "_publish_and_audit_manuscript", lambda *args, **kwargs: pytest.fail("publication entered"))
    if diagnostic_write_fails:
        def fail_reproducibility_write(*args, **kwargs):
            raise OSError("synthetic write failure")

        monkeypatch.setattr(write_phase, "_write_reproducibility_artifacts", fail_reproducibility_write)

    with pytest.raises(EvidenceEnforcementError, match="MANUSCRIPT_REGISTERED_LABEL_LEAK"):
        write_phase.run_write_phase(
            pipeline, plan_result=plan_result, execute_result=execute_result, run_dir=tmp_path,
            run_id="synthetic", stop_after_analysis=False, manuscript_title=None, manuscript_authors=None,
            run_language="en", emit_progress=lambda *args, **kwargs: None,
        )

    audit = json.loads(audit_path.read_text())
    assert audit["language_hits"] == []
    assert [item["evidence_id"] for item in audit["effect_labels"]] == [effect.evidence_id]
    assert json.loads(checklist_path.read_text())["items"][0]["status"] == "open"
    if diagnostic_write_fails:
        assert findings[-1].validator == "analysis_artifacts"
        assert findings[-1].severity == "error"
        return
    assert json.loads((tmp_path / "run.ipynb").read_text())["nbformat"] == 4
    assert (tmp_path / "requirements.lock.txt").is_file()
    audit_id, = next(f.evidence_ids for f in findings if f.validator == "causal_audit")
    assert audit_id != prior_audit.evidence_id
    assert (tmp_path / evidence.get(audit_id).relative_path).read_bytes() == audit_path.read_bytes()
