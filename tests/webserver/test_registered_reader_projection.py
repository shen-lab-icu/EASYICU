"""Public projections for registered reader labels and manuscript stops."""

import json

from easyicu.concept import catalog
from easyicu.research_agent.reporting.completion import apply_host_delivery_completion, run_status_payload
from easyicu.research_agent.reporting.manuscript_labels import RAW_READER_LABEL
from easyicu.research_agent.reporting.manuscript_state import ManuscriptState, render_not_generated
from easyicu.webserver.agent_pipeline_runs import _gate_from_axes, _readiness_axes
from easyicu.webserver.pi_copilot.projections import project_transcript


def test_followup_chip_projects_dictionary_description_to_short_label(monkeypatch):
    description = "Ward alert: synthetic detection description"
    monkeypatch.setitem(catalog.CONCEPT_DICTIONARY, "ward_alert", ("Ward alert", "病房警报", "boolean"))
    monkeypatch.setitem(catalog.CONCEPT_DESCRIPTIONS, "ward_alert", (description, ""))
    body = f"The definition is {description}.\n\n**可以继续问：**\n- 「{description}」如何定义？"
    rows = [{"role": "assistant", "content": [{"type": "text", "text": body}]}]
    text = project_transcript(rows)[0]["content"][0]["text"]
    assert text.splitlines()[-1] == "- 「病房警报」如何定义？"
    assert text.splitlines()[0] == f"The definition is {description}."


def test_run_headline_uses_the_registered_manuscript_integrity_stop(tmp_path):
    reason = "strict_evidence_enforcement_failed"
    stop = {"reason_codes": [RAW_READER_LABEL], "forward_action": "Fix reader labels."}
    (tmp_path / "manuscript_scaffold_bound.md").write_text(
        render_not_generated(ManuscriptState.blocked(reason), "The draft failed the label audit."),
    )
    (tmp_path / "manuscript_audit_repair.json").write_text(json.dumps({"integrity_stop": stop}))
    gates = {
        "execution_complete": True, "analysis_validated": False, "manuscript_generated": False,
        "completion_status": "diagnostic_only",
    }
    apply_host_delivery_completion(gates, plan=None, run_dir=tmp_path)
    payload = run_status_payload(
        gates=gates, research_question="Describe the recorded alert.", code_version=None, stop_after_analysis=False,
        writer_probe_mode=False, writer_probe_failed_steps=(), force_diagnostic_only=False,
    )
    (tmp_path / "run_status.json").write_text(json.dumps(payload))
    gate = _gate_from_axes(_readiness_axes(tmp_path), pending=False)
    assert payload["manuscript_outcome"]["reason_code"] == reason
    assert gate["detail"] == {
        "reason_code": "manuscript_checks_not_passed", "cause_code": reason,
        "reason_codes": (RAW_READER_LABEL,),
    }
    assert gate["manuscript_detail"]["reason_codes"] == (RAW_READER_LABEL,)
    assert next(check["reason"] for check in gate["checks"] if check["id"] == "analysis_validated") == (
        "analysis_validated_not_satisfied"
    )
