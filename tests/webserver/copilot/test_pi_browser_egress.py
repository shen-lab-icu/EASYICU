"""Synthetic reviewer probes for the Pi browser event boundary."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.support.node import run_node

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
    "fixture/private", "~/fixture/private", r"C:\fixture\private",
    ".fixture/private", "fixture/.private", "fixture/../private", "fixture//private",
    "fixture/@private", "fixture/+private", "fixture/%private", "fixture/$private",
    "fixture/", "@fixture/+", "fixture\\@private", "fixture/。private", "P/F@private",
])
def test_completed_text_uses_terminal_policy(unsafe):
    text = f"Lactate cohort. {unsafe}\n| Outcome | n |\n|---|---:|\n| ICU-free days | 20 |"
    live = project_browser_pi_event({"type": "text_complete", "at": AT, "delta": text})
    terminal = project_transcript([
        {"role": "assistant", "content": [{"type": "text", "text": text}]}
    ])[0]["content"][0]["text"]
    assert live == {"type": "text_delta", "at": AT, "delta": terminal}
    assert unsafe not in terminal
    if unsafe not in ("Bearer synthetic_token", "subject_id: 123456"):
        assert "Lactate cohort." in terminal and "| ICU-free days | 20 |" in terminal


@pytest.mark.parametrize("pieces", [("/fixture/pri", "vate.csv"), (DIGEST[:32], DIGEST[32:])])
def test_incomplete_text_never_becomes_a_browser_delta(pieces):
    for piece in pieces:
        assert project_browser_pi_event({"type": "text_delta", "delta": piece}) is None
    projected = project_browser_pi_event({"type": "text_complete", "delta": "".join(pieces)})
    assert projected["delta"].strip() == ""


def test_metadata_vocabulary_and_handoff(tmp_path):
    store = PiConversationReplayStore(tmp_path)
    turn = {"session_id": "pi-demo", "project_id": "project-demo", "job_id": "message-demo"}
    store.start_turn(**turn, allowed_actions=[])
    handle = store.event_handle(turn["session_id"])
    event = tool_end(code="ok", job_id=JOB, owner="fixture owner", is_error="false")
    event.update(at=DIGEST, tool_call_id=f"host-study-extraction-{JOB}", stop_reason="stop")
    store.append_event(**turn, event=event)
    projected = project_browser_pi_event(event, handle=handle)
    call = projected["tool_call_id"]
    assert call.startswith("call-") and JOB not in call
    assert projected == {"type": "tool_end", "at": "", "tool_name": "easyicu_inspect_plan",
                         "status": "ok", "code": "ok", "tool_call_id": call}
    assert submitted_pi_event_job(event) is None
    event.update(status="ok", code="easyicu_extraction_submitted", is_error=False)
    assert "job_id" not in project_browser_pi_event(event)
    event.update(tool_name="easyicu_start_extraction", tool_call_id=f"host_study_extraction_{JOB}")
    store.append_event(**turn, event=event)
    projected = project_browser_pi_event(event, handle=handle)
    assert projected["job_id"].startswith("job-") and JOB not in projected["job_id"]
    assert projected["tool_call_id"] != call and JOB not in projected["tool_call_id"]
    start = {**event, "type": "tool_start"}
    assert project_browser_pi_event(start, handle=handle)["tool_call_id"] == projected["tool_call_id"]
    other = {**turn, "session_id": "another-session"}
    store.start_turn(**other, allowed_actions=[])
    other_handle = store.event_handle(other["session_id"])
    assert "tool_call_id" not in project_browser_pi_event(start, handle=other_handle)
    store.append_event(**other, event=start)
    assert project_browser_pi_event(start, handle=other_handle)["tool_call_id"] == "call-1"
    assert projected["tool_call_id"] == "call-2"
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
    live = project_browser_pi_event(event, handle=store.event_handle(scope["session_id"]))
    assert {key: projected[key] for key in ("tool_call_id", "job_id")} == {
        key: live[key] for key in ("tool_call_id", "job_id")
    }
    assert projected["job_id"].startswith("job-") and JOB not in projected["job_id"]
    assert store.snapshot(**scope)["child_jobs"][0]["job_id"] == JOB
    assert "resources" not in projected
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
            {"type": "model_changed", "model": DIGEST, "previous_model": "deepseek-chat"},
        ]
    path.write_text(json.dumps(saved))
    for turn in (store.snapshot(**scope)["turns"][0], store.prior_failed_attempts(**scope)[0]):
        assert [event["type"] for event in turn["events"]] == ["tool_end", "tool_start", "model_changed"]
        assert all(value not in json.dumps(turn) for value in (DIGEST, JOB, "fixture/private.csv"))
    assert store.snapshot(**scope)["turns"][0]["events"][-1] == {
        "type": "model_changed", "role": "system", "model": "model", "previous_model": "deepseek-chat",
    }


def test_underscore_identifiers_do_not_cross_metadata():
    joined = f"host_study_extraction_{JOB}"
    event = tool_end(code=joined, owner=f"easyicu.{joined}", error_code=f"pi_model_{joined}")
    event.update(at=DIGEST, tool_call_id=joined, tool_name=f"easyicu_{DIGEST}")
    projected = project_browser_pi_event(event)
    assert projected["tool_name"] == "tool"
    assert all(value not in json.dumps(projected) for value in (joined, DIGEST, JOB))
    assert project_browser_pi_event({**event, "type": "message_end"}) == {"type": "message_end", "at": ""}


@pytest.mark.parametrize("bad", [None, "", {}, [], 12])
def test_malformed_and_blank_event_metadata(bad):
    projected = project_browser_pi_event({
        "type": "tool_progress", "tool_call_id": bad, "tool_name": bad, "at": bad,
    })
    assert projected == {"type": "tool_progress", "at": "", "tool_name": "tool"}
    assert project_pi_replay_event({"type": "model_changed", "model": bad}) == {
        "type": "model_changed", "role": "system", "previous_model": "model", "model": "model",
    }


@pytest.mark.parametrize(("blocks", "expected"), [
    (["Alpha ", "Beta"], ["Alpha ", "Beta"]),
    (["X" * 12001], ["X" * 12001]),
    (["  Markdown  \n", "\n\t  item  ,\n"], ["  Markdown  \n", "\n\t  item  ,\n"]),
    (["before fixture/pri", "vate after"], ["before ", " after"]),
    (["before " + DIGEST[:32], DIGEST[32:] + " after"], ["before ", " after"]),
    (["mg/kg/min, mL/kg/h, mcg/kg/min, mmol/L, PaO2/FiO2, SpO2/FiO2, P/F, S/F, cmH2O, mmHg, 24h/48h, and/or."], None),
    (["(P/F) **mmol/L** `and/or` S/F。"], None),
])
def test_assistant_blocks_preserve_safe_characters_and_boundaries(blocks, expected):
    expected = blocks if expected is None else expected
    terminal = project_transcript([{"role": "assistant", "content": [
        {"type": "text", "text": block} for block in blocks
    ]}])[0]["content"]
    live = project_browser_pi_event({"type": "message_end", "at": AT, "text_blocks": blocks})
    assert live["text_blocks"] == [block["text"] for block in terminal] == expected


def test_resource_mime_is_derived_in_python_and_node():
    off_list = "https://off-list.example/synthetic"
    resources = [
        {"kind": kind, "run_id": "run_demo", "artifact": name, "media_type": off_list, "sha256": DIGEST}
        for kind, name in (("research_artifact", "agent_plan.json"),
                           ("research_document", "manuscript_scaffold.pdf"),
                           ("research_document", "manuscript_scaffold.tex"))
    ]
    expected = ["application/json", "application/pdf", "application/octet-stream"]
    for project in (project_browser_pi_event, project_pi_replay_event):
        assert [ref["media_type"] for ref in project(tool_end(resources=resources))["resources"]] == expected
    module = Path("src/easyicu/webserver/pi_copilot/node_app/src/event-projection.mjs").resolve().as_uri()
    result = run_node("node", f"""
      (async () => {{
        const {{normalizePiEvent}} = await import({json.dumps(module)});
        const event = normalizePiEvent({{type: "tool_execution_end", toolName: "easyicu_inspect_plan",
          result: {{details: {{status: "ok", resources: {json.dumps(resources)}}}}}}});
        const reply = normalizePiEvent({{type: "message_end", message: {{role: "assistant", content: [
          {{type: "text", text: "Alpha "}}, {{type: "thinking"}}, {{type: "text", text: "Beta"}},
        ]}}}});
        console.log(JSON.stringify([event.resources.map(ref => ref.media_type), reply.text_blocks]));
      }})().catch(error => {{ console.error(error); process.exitCode = 1; }});
    """, check=True)
    assert json.loads(result.stdout) == [expected, ["Alpha ", "Beta"]]


def test_browser_consumes_all_projected_blocks_in_order():
    blocks = ["Alpha ", "Beta", "x" * 12001]
    event = project_browser_pi_event({"type": "message_end", "text_blocks": blocks})
    module = Path("src/easyicu/webserver/static/js/screens-guided-pi-live-stream.js").resolve()
    result = run_node("node", f"""
      const fs = require("node:fs"), vm = require("node:vm");
      let stream;
      const row = {{role: "assistant", text: "", complete: false}};
      const activity = {{steps: []}}, chunks = [];
      const state = {{messages: [row]}}, noop = () => {{}};
      global.window = {{EasyICU: {{guidedPi: {{declare: (_, value) => stream = value}}}}}};
      vm.runInThisContext(fs.readFileSync({json.dumps(str(module))}, "utf8"));
      stream.create({{
        state, timeMs: () => 0, ensureActivity: () => activity, assistantRow: () => row,
        upsertActivityStep: noop, render: noop, completeLatestAssistant: noop,
        activity: {{appendPublicDelta: (_, text) => chunks.push(text)}},
      }}).handlePiEvent({json.dumps(event)});
      console.log(JSON.stringify([row.text, chunks]));
    """, check=True)
    assert json.loads(result.stdout) == ["".join(blocks), blocks]
