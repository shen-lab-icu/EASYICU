"""Synthetic reviewer probes for the Pi browser event boundary."""

from __future__ import annotations

import json

import pytest

from easyicu.webserver.pi_copilot.projections import (
    project_browser_pi_event,
    project_pi_replay_event,
    project_transcript,
    submitted_pi_event_job,
)
from easyicu.webserver.pi_copilot.replay_store import PiConversationReplayStore

AT = "2026-11-30T00:00:00.000Z"
DIGEST = "a" * 64
JOB = "9b80fa4c2031"


def tool_end(**fields):
    return {"type": "tool_end", "at": AT, "tool_call_id": "call-1",
            "tool_name": "easyicu_inspect_plan", "status": "ok", **fields}


@pytest.mark.parametrize("unsafe", [
    "fixture/private.csv", "/fixture/private", "C:/fixture/private",
    "agent_plan.json", JOB, "https://off-list.example/synthetic",
    "work/private/fixture", DIGEST, "Bearer synthetic_token", "subject_id: 123456",
])
def test_completed_text_uses_terminal_policy(unsafe):
    text = f"Lactate cohort. {unsafe}\n| Outcome | n |\n|---|---:|\n| ICU-free days | 20 |"
    live = project_browser_pi_event({"type": "text_complete", "at": AT, "delta": text})
    terminal = project_transcript([
        {"role": "assistant", "content": [{"type": "text", "text": text}]}
    ])[0]["content"][0]["text"]
    assert live == {"type": "text_delta", "at": AT, "delta": terminal + "\n"}
    assert unsafe not in terminal
    if unsafe not in ("Bearer synthetic_token", "subject_id: 123456"):
        assert "Lactate cohort." in terminal and "| ICU-free days | 20 |" in terminal


@pytest.mark.parametrize("pieces", [("/fixture/pri", "vate.csv"), (DIGEST[:32], DIGEST[32:])])
def test_incomplete_text_never_becomes_a_browser_delta(pieces):
    for piece in pieces:
        assert project_browser_pi_event({"type": "text_delta", "delta": piece}) is None
    projected = project_browser_pi_event({"type": "text_complete", "delta": "".join(pieces)})
    assert projected["delta"].strip() == ""


def test_metadata_vocabulary_and_handoff():
    event = tool_end(code="ok", job_id=JOB, owner="fixture owner", is_error="false")
    event.update(at=DIGEST, tool_call_id=f"host-study-extraction-{JOB}", stop_reason="stop")
    projected = project_browser_pi_event(event)
    assert projected == {"type": "tool_end", "at": "", "tool_name": "easyicu_inspect_plan",
                         "status": "ok", "code": "ok"}
    assert submitted_pi_event_job(event) is None
    event.update(status="ok", code="easyicu_extraction_submitted", is_error=False)
    assert "job_id" not in project_browser_pi_event(event)
    event.update(tool_name="easyicu_start_extraction", tool_call_id="host-study-extraction-safe")
    assert project_browser_pi_event(event)["job_id"] == JOB
    assert project_browser_pi_event(event)["tool_call_id"] == "host-study-extraction-safe"
    assert submitted_pi_event_job(event) == JOB


def test_malformed_counts_and_idempotent_compaction():
    assert project_browser_pi_event({"type": "retry", "attempt": float("inf"),
                                     "max_attempts": True}) == {"type": "retry", "at": ""}
    event = project_browser_pi_event({"type": "compaction_end", "reason": "threshold",
                                      "aborted": False})
    assert event == {"type": "compaction_end", "at": "", "reason_code": "threshold",
                     "aborted": False}
    assert project_pi_replay_event(event) == event


def test_result_references_have_public_identities():
    artifact = {"kind": "research_artifact", "run_id": "run_demo", "artifact": "agent_plan.json"}
    assert project_browser_pi_event(tool_end(resource=artifact))["resource"]["artifact"] == "agent_plan.json"
    assert "resource" not in project_pi_replay_event(tool_end(resource=artifact))
    assert "resource" not in project_browser_pi_event(tool_end(resource={**artifact, "sha256": DIGEST + "tail"}))
    assert "resource" not in project_browser_pi_event(tool_end(resource={
        **artifact, "artifact": "unregistered_fixture.json", "sha256": DIGEST,
    }))
    source = {"kind": "literature_source", "url": "https://pubmed.ncbi.nlm.nih.gov/42/",
              "title": "Lactate and ICU-free days", "doi": "10.1000/example", "pmid": "42"}
    assert project_browser_pi_event(tool_end(resource=source))["resource"]["doi"] == source["doi"]
    for key in ("title", "venue", "label", "relevance", "retrieval_rationale", "doi", "pmid"):
        projected = project_browser_pi_event(tool_end(resource={**source, key: "https://off-list.example/42"}))
        assert "off-list" not in json.dumps(projected)


def test_file_references_require_a_workspace_result():
    file = {"kind": "file", "file": "fixture/private.csv", "sha256": DIGEST}
    start = {"type": "tool_start", "tool_name": "easyicu_read_project_file", "resource": file}
    assert "resource" not in project_browser_pi_event(start)
    assert "resource" not in project_browser_pi_event(tool_end(resource=file))
    reviewed = {**tool_end(resource=file), "tool_name": "easyicu_read_project_file"}
    assert project_browser_pi_event(reviewed)["resource"]["sha256"] == DIGEST
    checked = {**reviewed, "tool_name": "easyicu_check_project_file",
               "resource": {"kind": "file", "file": file["file"], "checked_sha256": DIGEST}}
    assert project_browser_pi_event(checked)["resource"]["checked_sha256"] == DIGEST
    assert project_pi_replay_event(checked)["resource"]["checked_sha256"] == DIGEST
    for bad in (None, "", DIGEST + "tail"):
        assert "resource" not in project_browser_pi_event({
            **reviewed, "resource": {**file, "sha256": bad},
        })


def test_receipt_and_child_binding_survive_rejected_fields(tmp_path):
    store = PiConversationReplayStore(tmp_path)
    scope = {"session_id": "pi-demo", "project_id": "project-demo"}
    turn = {**scope, "job_id": "message-demo"}
    store.start_turn(**turn, allowed_actions=["run"])
    event = {
        **tool_end(code="easyicu_full_run_submitted", job_id=JOB, is_error=False),
        "tool_name": "easyicu_request_replan",
        "receipt": {"study_family": "descriptive_epidemiology",
                    "question_evidence": ["/home/fixture/private.csv", "lactate cohort"]},
        "resources": [{"kind": "literature_source", "title": "字" * 500,
                       "url": "https://pubmed.ncbi.nlm.nih.gov/42/"}] * 80,
    }
    assert submitted_pi_event_job(event) == JOB
    store.append_event(**turn, event=event)
    store.archive_child_job(**scope, job={"job_id": JOB, "kind": "agent-run", "status": "done"})
    projected = store.snapshot(**scope)["turns"][0]["events"][0]
    assert projected["job_id"] == JOB and "resources" not in projected
    assert "lactate cohort" in projected["receipt"]["question_evidence"]
    assert "/home/fixture/" not in json.dumps(projected)


def test_legacy_replay_and_failed_diagnostics_are_sanitized_on_read(tmp_path):
    store = PiConversationReplayStore(tmp_path)
    scope = {"session_id": "pi-demo", "project_id": "project-demo"}
    for job_id in ("old-failure", "active"):
        store.start_turn(**scope, job_id=job_id, allowed_actions=[])
        store.finish_turn(**scope, job_id=job_id, status="failed")
    store.supersede_from_turn_index(**scope, turn_index=0)
    # Simulate a pre-upgrade file, bypassing the current write projection.
    path = next(tmp_path.glob("*.json"))
    saved = json.loads(path.read_text())
    saved["turns"][-1]["superseded"] = False
    legacy = {**tool_end(code="ok", job_id=JOB), "at": DIGEST, "tool_call_id": JOB}
    for turn in saved["turns"]:
        turn["events"] = [
            legacy, None, {"type": "text_delta", "delta": "fixture/private.csv"},
            {"type": "tool_start", "resource": {"kind": "file", "file": "fixture/private.csv"}},
        ]
    path.write_text(json.dumps(saved))
    for turn in (store.snapshot(**scope)["turns"][0], store.prior_failed_attempts(**scope)[0]):
        assert [event["type"] for event in turn["events"]] == ["tool_end", "tool_start"]
        assert all(value not in json.dumps(turn) for value in (DIGEST, JOB, "fixture/private.csv"))
