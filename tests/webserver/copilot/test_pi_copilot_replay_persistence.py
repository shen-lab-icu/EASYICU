"""Focused persistence and pagination tests for long-lived Pi demonstrations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from easyicu.webserver import study_contexts
from easyicu.webserver.data_package_review import DataPackageReviewSnapshotStore
from easyicu.webserver.pi_copilot.contracts import AuthorityBinding, PiCopilotError, PiSessionRecord
from easyicu.webserver.pi_copilot import replay_store
from easyicu.webserver.pi_copilot.projections import project_browser_pi_event, project_job, project_pi_replay_event
from easyicu.webserver.pi_copilot.replay_store import PiConversationReplayStore
from easyicu.webserver.pi_copilot.service import PiCopilotService


class _Gateway:
    environ = {
        "EASYICU_PI_PROVIDER": "easyicu-local",
        "EASYICU_PI_API_KEY": "test-only",
    }
    declared_cwd: Path

    def __init__(self, root: Path) -> None:
        self.declared_cwd = root / "workspace"
        self.declared_cwd.mkdir()
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def request(self, method: str, params: dict[str, Any], **_kwargs: Any) -> dict:
        self.calls.append((method, dict(params)))
        return {
            "session_id": params.get("session_id"),
            "transcript": [],
            "transcript_page": {
                "items": [],
                "start": 0,
                "end": 0,
                "total": 0,
                "has_more": False,
                "next_cursor": None,
            },
        }

    def close(self) -> None:
        return None


def _turn(store: PiConversationReplayStore, index: int) -> None:
    job_id = f"message-{index:03d}"
    store.start_turn(
        session_id="pi-demo",
        project_id="project-demo",
        job_id=job_id,
        allowed_actions=["run"] if index % 2 else ["configure"],
    )
    store.append_event(
        session_id="pi-demo",
        project_id="project-demo",
        job_id=job_id,
        event={
            "type": "tool_end",
            "at": f"2026-08-13T00:{index % 60:02d}:00Z",
            "tool_call_id": f"call-{index}",
            "tool_name": "easyicu_inspect_plan",
            "status": "ok",
            "code": "easyicu_plan_projected",
        },
    )
    store.finish_turn(
        session_id="pi-demo",
        project_id="project-demo",
        job_id=job_id,
        status="done",
    )


def _review_snapshot(*, study_id: str, revision: int) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": "easyicu.data-package-review/1",
        "study_context_id": study_id,
        "study_context_revision": revision,
        "status": "ready_for_plan",
        "privacy": {"patient_rows_returned": False, "path_values_returned": False},
    }
    payload["review_sha256"] = hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    return payload


def test_call_ordinals_survive_reopen_and_replay_retention(tmp_path, monkeypatch):
    monkeypatch.setattr(replay_store, "MAX_TURNS", 2)
    monkeypatch.setattr(replay_store, "MAX_EVENTS_PER_TURN", 2)
    store = PiConversationReplayStore(tmp_path)
    scope = {"session_id": "pi-demo", "project_id": "project-demo"}
    handle = store.event_handle(scope["session_id"])
    with pytest.raises(PiCopilotError, match="was not initialized"):
        store.append_event(**scope, job_id="missing", event={"type": "tool_start", "tool_call_id": "missing-fixture"})
    assert handle("call", "missing-fixture") is None
    for index in range(3):
        turn = {**scope, "job_id": f"message-{index}"}
        store.start_turn(**turn, allowed_actions=[])
        raw = f"host_study_extraction_fixture_{index}"
        for event_type in ("tool_start", "tool_progress", "tool_end"):
            event = {"type": event_type, "tool_call_id": raw}
            store.append_event(**turn, event=event)
            assert project_browser_pi_event(event, handle=handle)["tool_call_id"] == f"call-{index + 1}"
        assert raw not in store._path(scope["session_id"]).read_text()

    reopened = PiConversationReplayStore(tmp_path)
    assert reopened.snapshot(**scope) == store.snapshot(**scope)
    page = reopened.snapshot(**scope, limit=1)["turn_page"]
    assert [event["tool_call_id"] for event in page["items"][0]["events"]] == ["call-3", "call-3"]
    older = reopened.snapshot(**scope, limit=1, cursor=page["next_cursor"])["turns"][0]
    assert [event["tool_call_id"] for event in older["events"]] == ["call-2", "call-2"]
    after_restart = reopened.event_handle(scope["session_id"])
    assert after_restart("call", raw) == "call-3"
    assert after_restart("call", "host_study_extraction_fixture_0") is None
    new = {"type": "tool_end", "tool_call_id": "fixture-next"}
    reopened.append_event(**turn, event=new)
    assert project_browser_pi_event(new, handle=after_restart)["tool_call_id"] == "call-4"


def test_call_lookup_rejects_wrong_scope_and_corrupt_replay(tmp_path):
    store = PiConversationReplayStore(tmp_path)
    scope = {"session_id": "pi-demo", "project_id": "project-demo"}
    store.start_turn(**scope, job_id="message-demo", allowed_actions=[])
    with pytest.raises(PiCopilotError, match="belongs to another"):
        store.event_handle(scope["session_id"], project_id="other-project")("call", "fixture")
    path = store._path(scope["session_id"])
    for invalid in (b"{", b"\xff"):
        path.write_bytes(invalid)
        with pytest.raises(PiCopilotError, match="invalid JSON"):
            store.event_handle(**scope)("call", "fixture")


def test_replay_store_pages_from_latest_without_dropping_earlier_turns(
    tmp_path: Path,
) -> None:
    store = PiConversationReplayStore(tmp_path / "replay")
    for index in range(120):
        _turn(store, index)

    latest = store.snapshot(
        session_id="pi-demo",
        project_id="project-demo",
        limit=10,
    )
    assert [row["job_id"] for row in latest["turns"]] == [
        f"message-{index:03d}" for index in range(110, 120)
    ]
    assert latest["turn_page"]["total"] == 120
    assert latest["turn_page"]["next_cursor"] == "110"

    previous = store.snapshot(
        session_id="pi-demo",
        project_id="project-demo",
        cursor=latest["turn_page"]["next_cursor"],
        limit=10,
    )
    assert [row["job_id"] for row in previous["turns"]] == [
        f"message-{index:03d}" for index in range(100, 110)
    ]


def test_host_action_persists_with_its_child_job_and_terminal_status(
    tmp_path: Path,
) -> None:
    store = PiConversationReplayStore(tmp_path / "replay")
    turn = store.record_host_action(
        session_id="pi-demo",
        project_id="project-demo",
        action_id="host-plan-1",
        action_code="generate_plan",
        action_key="study-demo:7",
        child_job_id="child-plan-1",
    )
    assert turn["kind"] == "host_action"
    store.finish_host_actions_for_child_job(
        session_id="pi-demo",
        project_id="project-demo",
        child_job_id="child-plan-1",
        status="done",
    )
    store.archive_child_job(
        session_id="pi-demo",
        project_id="project-demo",
        job={"job_id": "child-plan-1", "kind": "agent-run", "status": "done"},
    )

    public = store.snapshot(
        session_id="pi-demo",
        project_id="project-demo",
    )
    assert public["turns"][0]["status"] == "done"
    assert public["turns"][0]["action_code"] == "generate_plan"
    assert public["turns"][0]["action_key"] == "study-demo:7"
    assert public["child_jobs"] == [
        {"job_id": "child-plan-1", "kind": "agent-run", "status": "done"}
    ]


def test_running_host_action_can_be_terminalized_as_interrupted(
    tmp_path: Path,
) -> None:
    store = PiConversationReplayStore(tmp_path / "replay")
    store.record_host_action(
        session_id="pi-demo",
        project_id="project-demo",
        action_id="host-plan-1",
        action_code="generate_plan",
        action_key="study-demo:7",
        child_job_id="child-plan-1",
    )

    assert store.running_host_action_child_job_ids(
        session_id="pi-demo",
        project_id="project-demo",
    ) == ["child-plan-1"]
    store.finish_host_actions_for_child_job(
        session_id="pi-demo",
        project_id="project-demo",
        child_job_id="child-plan-1",
        status="interrupted",
    )

    public = store.snapshot(session_id="pi-demo", project_id="project-demo")
    assert public["turns"][0]["status"] == "interrupted"
    assert store.running_host_action_child_job_ids(
        session_id="pi-demo",
        project_id="project-demo",
    ) == []


def test_existing_host_action_backfills_its_stable_action_key(tmp_path: Path) -> None:
    store = PiConversationReplayStore(tmp_path / "replay")
    store.record_host_action(
        session_id="pi-demo",
        project_id="project-demo",
        action_id="host-review-1",
        action_code="review_figures",
        status="done",
    )

    updated = store.record_host_action(
        session_id="pi-demo",
        project_id="project-demo",
        action_id="host-review-1",
        action_code="review_figures",
        action_key="run_20260901T143019_25f13c:figure_gallery.json",
        status="done",
    )

    assert updated["action_key"] == (
        "run_20260901T143019_25f13c:figure_gallery.json"
    )
    assert store.snapshot(session_id="pi-demo", project_id="project-demo")[
        "turns"
    ][0]["action_key"] == updated["action_key"]


def test_replay_store_hides_superseded_branch_without_deleting_audit_rows(
    tmp_path: Path,
) -> None:
    store = PiConversationReplayStore(tmp_path / "replay")
    for index in range(4):
        _turn(store, index)
    for index in (0, 1):
        store.append_event(
            session_id="pi-demo",
            project_id="project-demo",
            job_id=f"message-{index:03d}",
            event={
                "type": "tool_end",
                "tool_call_id": f"call-child-{index}",
                "tool_name": "easyicu_run",
                "status": "ok",
                "code": "easyicu_full_run_submitted",
                "job_id": f"child-{index:03d}",
            },
        )
        store.archive_child_job(
            session_id="pi-demo",
            project_id="project-demo",
            job={
                "job_id": f"child-{index:03d}",
                "kind": "agent-run",
                "status": "done",
            },
        )

    store.supersede_from_turn_index(
        session_id="pi-demo",
        project_id="project-demo",
        turn_index=1,
    )
    _turn(store, 9)

    current = store.snapshot(
        session_id="pi-demo",
        project_id="project-demo",
        limit=10,
    )
    assert [row["job_id"] for row in current["turns"]] == [
        "message-000",
        "message-009",
    ]
    assert [row["job_id"] for row in current["child_jobs"]] == ["child-000"]
    persisted = json.loads(store._path("pi-demo").read_text(encoding="utf-8"))
    assert [row["job_id"] for row in persisted["turns"]] == [
        "message-000",
        "message-001",
        "message-002",
        "message-003",
        "message-009",
    ]
    assert all(row.get("superseded") for row in persisted["turns"][1:4])
    assert [row["job_id"] for row in persisted["child_jobs"]] == [
        "child-000",
        "child-001",
    ]
    with pytest.raises(PiCopilotError, match="cursor") as invalid:
        store.snapshot(
            session_id="pi-demo",
            project_id="project-demo",
            cursor="121",
        )
    assert invalid.value.code == "pi_replay_cursor_invalid"


def test_replay_event_keeps_only_reopenable_resource_identity_and_digest() -> None:
    digest = "a" * 64
    projected = project_pi_replay_event(
        {
            "type": "tool_end",
            "at": "2026-08-13T00:00:00Z",
            "tool_call_id": "call-1",
            "tool_name": "easyicu_inspect_plan",
            "status": "ok",
            "code": "easyicu_plan_projected",
            "resource": {
                "kind": "research_artifact",
                "run_id": "run_demo",
                "artifact": "agent_plan.json",
                "label": "Plan",
                "media_type": "application/json",
                "sha256": digest,
                "path": "/private/must-not-persist",
            },
        }
    )
    assert projected is not None
    assert projected["resource"] == {
        "kind": "research_artifact",
        "run_id": "run_demo",
        "artifact": "agent_plan.json",
        "label": "Plan",
        "media_type": "application/json",
        "sha256": digest,
    }
    assert "/private" not in json.dumps(projected)


def test_replay_event_keeps_bounded_idea_mining_preview() -> None:
    projected = project_pi_replay_event(
        {
            "type": "tool_end",
            "at": "2026-08-31T00:00:00Z",
            "tool_call_id": "idea-1",
            "tool_name": "easyicu_mine_ideas",
            "status": "ok",
            "code": "easyicu_idea_mined",
            "idea_mining": {
                "run_id": "idea_123",
                "selected_idea_id": "idea_candidate",
                "idea": {
                    "idea_title": "Fluid balance and ventilator liberation",
                    "population": "Adult ventilated ICU patients",
                    "outcome": None,
                    "go_no_go": "hold",
                    "mapped_concepts": [
                        {"concept_id": "fluid_balance_cumulative", "module": "renal"}
                    ],
                },
                "feasibility": {"status": "design_incomplete", "reportable": False},
                "private_path": "/must/not/leak",
            },
        }
    )

    assert projected is not None
    assert projected["idea_mining"]["idea"]["go_no_go"] == "hold"
    assert projected["idea_mining"]["idea"]["mapped_concepts"] == [
        {"concept_id": "fluid_balance_cumulative", "module": "renal"}
    ]
    assert "private_path" not in json.dumps(projected)


def test_replay_keeps_system_validation_document_as_a_distinct_authority_kind() -> None:
    digest = "c" * 64
    projected = project_pi_replay_event(
        {
            "type": "tool_end",
            "at": "2026-08-15T00:00:00Z",
            "tool_call_id": "call-system-validation",
            "tool_name": "easyicu_inspect_run",
            "status": "ok",
            "code": "easyicu_run_projected",
            "resource": {
                "kind": "system_validation_document",
                "run_id": "run_demo",
                "artifact": "system_validation_report.html",
                "label": "System validation dossier",
                "media_type": "text/html",
                "sha256": digest,
                "path": "/private/must-not-persist",
            },
        }
    )

    assert projected is not None
    assert projected["resource"] == {
        "kind": "system_validation_document",
        "run_id": "run_demo",
        "artifact": "system_validation_report.html",
        "label": "System validation dossier",
        "media_type": "text/html",
        "sha256": digest,
    }


def test_replay_drops_research_documents_without_a_digest() -> None:
    projected = project_pi_replay_event(
        {
            "type": "tool_end",
            "at": "2026-08-15T00:00:00Z",
            "tool_call_id": "call-unbound-document",
            "tool_name": "easyicu_inspect_run",
            "status": "ok",
            "code": "easyicu_run_projected",
            "resource": {
                "kind": "system_validation_document",
                "run_id": "run_demo",
                "artifact": "system_validation_report.html",
                "label": "Unbound dossier",
                "media_type": "text/html",
            },
        }
    )

    assert projected is not None
    assert "resource" not in projected


def test_replay_webpage_resource_keeps_checked_digest() -> None:
    digest = "b" * 64
    projected = project_pi_replay_event(
        {
            "type": "tool_end",
            "at": "2026-08-15T00:00:00Z",
            "tool_call_id": "call-preview",
            "tool_name": "easyicu_preview_project_file",
            "status": "ok",
            "code": "pi_workspace_preview_ready",
            "resource": {
                "kind": "webpage",
                "file": "prototype/index.html",
                "label": "Prototype",
                "media_type": "text/html",
                "checked_sha256": digest,
                "path": "/private/must-not-persist",
            },
        }
    )

    assert projected is not None
    assert projected["resource"] == {
        "kind": "webpage",
        "file": "prototype/index.html",
        "label": "Prototype",
        "media_type": "text/html",
        "checked_sha256": digest,
    }
    assert "/private" not in json.dumps(projected)


@pytest.mark.parametrize("checked_sha256", [None, "", "not-a-digest"])
def test_replay_webpage_resource_without_checked_digest_is_not_reopenable(
    checked_sha256: str | None,
) -> None:
    projected = project_pi_replay_event(
        {
            "type": "tool_end",
            "at": "2026-08-15T00:00:00Z",
            "tool_call_id": "call-preview",
            "tool_name": "easyicu_preview_project_file",
            "status": "ok",
            "code": "pi_workspace_preview_ready",
            "resource": {
                "kind": "webpage",
                "file": "prototype/index.html",
                "label": "Prototype",
                "media_type": "text/html",
                "checked_sha256": checked_sha256,
            },
        }
    )

    assert projected is not None
    assert "resource" not in projected


def test_replay_store_itself_drops_text_deltas_and_private_event_fields(
    tmp_path: Path,
) -> None:
    store = PiConversationReplayStore(tmp_path / "replay")
    store.start_turn(
        session_id="pi-demo",
        project_id="project-demo",
        job_id="message-safe",
        allowed_actions=["run"],
    )
    store.append_event(
        session_id="pi-demo",
        project_id="project-demo",
        job_id="message-safe",
        event={
            "type": "text_delta",
            "at": "2026-08-13T00:00:00Z",
            "delta": "private chain-of-thought",
        },
    )
    store.append_event(
        session_id="pi-demo",
        project_id="project-demo",
        job_id="message-safe",
        event={
            "type": "tool_end",
            "at": "2026-08-13T00:00:01Z",
            "tool_call_id": "call-safe",
            "tool_name": "easyicu_inspect_plan",
            "status": "ok",
            "code": "easyicu_plan_projected",
            "summary": "must not persist free-form output",
            "path": "/private/must-not-persist",
        },
    )

    replay = store.snapshot(session_id="pi-demo", project_id="project-demo")

    call = replay["turns"][0]["events"][0]["tool_call_id"]
    assert call.startswith("call-") and call != "call-safe"
    assert replay["turns"][0]["events"] == [
        {
            "type": "tool_end",
            "at": "2026-08-13T00:00:01Z",
            "tool_call_id": call,
            "tool_name": "easyicu_inspect_plan",
            "status": "ok",
            "code": "easyicu_plan_projected",
        }
    ]
    assert "private" not in json.dumps(replay)


def test_archived_child_job_carries_artifact_refs_not_private_result(tmp_path: Path) -> None:
    digest = "b" * 64
    projected = project_job(
        {
            "id": "child-job",
            "kind": "research-agent-pipeline",
            "status": "done",
            "events": [],
            "result": {
                "run_id": "run_demo",
                "project_dir": "/private/run",
                "artifacts": [
                    {
                        "name": "quality_gate.json",
                        "sha256": digest,
                        "size": 42,
                        "path": "/private/run/quality_gate.json",
                    }
                ],
                "gate": {"status": "analysis_only", "reportable": False},
            },
        }
    )
    assert projected["run_id"] == "run_demo"
    assert projected["artifact_refs"][0]["sha256"] == digest
    assert "result" not in projected
    assert "/private" not in json.dumps(projected)


def test_blocked_job_projects_diagnostics_not_empty_analysis_artifacts() -> None:
    digest = "c" * 64
    projected = project_job(
        {
            "id": "child-blocked",
            "kind": "agent-run",
            "status": "done",
            "events": [
                {"seq": 1, "type": "progress", "step": "data_foundation"},
                {"seq": 2, "type": "end", "status": "done"},
            ],
            "result": {
                "run_id": "run_blocked",
                "human_review_pending": False,
                "gate": {
                    "status": "blocked",
                    "reason": "data_foundation_blocked",
                    "reportable": False,
                },
                "artifacts": [
                    {"name": name, "sha256": digest, "size": 2}
                    for name in (
                        "run_context.json",
                        "quality_gate.json",
                        "agent_plan.json",
                        "literature_evidence.json",
                        "figure_gallery.json",
                        "source_run_manifest.json",
                        "evidence_ledger.json",
                    )
                ],
            },
        }
    )

    assert [row["step"] for row in projected["progress"]] == ["data_foundation"]
    assert projected["gate_reason_code"] == "data_foundation_blocked"
    assert {row["artifact"] for row in projected["artifact_refs"]} == {
        "run_context.json",
        "quality_gate.json",
        "source_run_manifest.json",
        "evidence_ledger.json",
    }


def test_service_forwards_transcript_cursor_and_pages_replay(tmp_path: Path) -> None:
    gateway = _Gateway(tmp_path)
    service = PiCopilotService(
        store_path=tmp_path / "sessions.json",
        gateway=gateway,
    )
    record = PiSessionRecord(
        session_id="pi-demo",
        project_id="project-demo",
    )
    for index in range(3):
        _turn(service.replay_store, index)

    state = service._ensure_open(
        record,
        transcript_cursor="40",
        transcript_limit=25,
    )
    assert state["transcript_page"]["total"] == 0
    assert gateway.calls[-1] == (
        "session.state",
        {
            "session_id": "pi-demo",
            "transcript_limit": 25,
            "transcript_cursor": "40",
        },
    )
    public = service._public_session(
        record,
        gateway_state=state,
        replay_cursor="2",
        replay_limit=1,
    )
    assert [row["job_id"] for row in public["conversation_replay"]["turns"]] == [
        "message-001"
    ]
    assert public["conversation_replay"]["turn_page"]["next_cursor"] == "1"


@pytest.mark.parametrize("include_replay", [True, False])
def test_public_session_uses_replay_handles_in_transcript_and_page(tmp_path, include_replay):
    gateway = _Gateway(tmp_path)
    store = PiConversationReplayStore(tmp_path / "replay")
    record = PiSessionRecord(session_id="pi-demo", project_id="project-demo")
    scope = {"session_id": record.session_id, "project_id": str(record.project_id)}
    turn = {**scope, "job_id": "message-demo"}
    raw = "host_study_extraction_9b80fa4c2031"
    store.start_turn(**turn, allowed_actions=[])
    store.append_event(**turn, event={"type": "tool_end", "tool_call_id": raw})
    call = {"type": "tool_call", "tool_call_id": raw}
    receipt = {"type": "tool_result", "tool_call_id": raw, "status": "ok"}
    rows = [
        {"role": "assistant", "content": [call]},
        {"role": "tool", "content": [
            receipt, *[{**receipt, "tool_call_id": value} for value in ("unrecorded-fixture", " ", None, [])],
        ]},
    ]
    service = PiCopilotService(store_path=tmp_path / "sessions.json", gateway=gateway,
                               replay_store=PiConversationReplayStore(store.root))
    public = service._public_session(record, include_replay=include_replay, gateway_state={
        "transcript": rows, "transcript_page": {"items": rows, "total": 2},
    })
    transcript = public["transcript"]
    assert public["transcript_page"] == {"items": transcript, "total": 2}
    assert transcript[0]["content"] == [{**call, "tool_call_id": "call-1"}]
    assert transcript[1]["content"] == [{**receipt, "tool_call_id": "call-1"}] + [
        {"type": "tool_result", "status": "ok"},
    ] * 4
    assert raw not in json.dumps(public) and "unrecorded-fixture" not in json.dumps(public)
    if include_replay:
        assert public["conversation_replay"]["turns"][0]["events"][0]["tool_call_id"] == "call-1"


@pytest.mark.parametrize("include_replay", [True, False])
def test_public_session_allowlists_transcript_and_page(tmp_path, include_replay):
    service = PiCopilotService(store_path=tmp_path / "sessions.json", gateway=_Gateway(tmp_path))
    record = PiSessionRecord(session_id="pi-demo", project_id="project-demo")
    raw = "opaque_synthetic_call_fixture"
    omitted = {"type": "text", "text": "[Content unavailable]"}
    notice = {"role": "system-notice", "content": [omitted]}
    prose = {"type": "text", "text": "The cohort mean was 2.5 mmol/L."}
    entry = {"entry_id": "1a2b3c4d", "timestamp": "2026-01-01T00:00:00.000Z"}
    terminal = {"stop_reason": "error", "error_code": "pi_model_provider_error"}
    result = {
        "type": "tool_result", "tool_name": "easyicu_update_study_context",
        "status": "ok", "code": "study_context_updated", "is_error": False,
        "receipt": {"study_family": "descriptive_epidemiology", "question_evidence": ["Cohort mean"]},
    }
    rows = [
        {"role": "tool", "tool_call_id": raw, "content": []},
        {"role": "assistant", "content": [{"type": "other", "tool_call_id": raw}]},
        {"role": "unknown", "content": [{**prose, "text": raw}]},
        {"role": "assistant", "content": {"tool_call_id": raw}},
        {"role": "assistant", "content": raw},
        {"role": "assistant", "tool_call_id": raw},
        {"role": [raw], "content": []},
        {"role": "", "content": []},
        None,
        {"role": "assistant", "content": [{"type": ["text"]}, {"type": "text", "text": [raw]}, raw, None]},
        {"role": "user", **entry, "content": [{**prose, "tool_call_id": raw}]},
        {"role": "assistant", **entry, **terminal, "content": [
            {**prose, "tool_call_id": raw}, {"type": "thinking", "text": raw},
            {"type": "tool_call", "tool_name": "easyicu_inspect_plan", "arguments": {"extra": raw}},
        ]},
        {"role": "tool", "content": [{
            **result, "tool_call_id": raw, "debug": {"extra": raw},
            "receipt": {**result["receipt"], "tool_call_id": raw},
        }]},
        {"role": "system-notice", "content": [{**prose, "extra": raw}]},
    ]
    public = service._public_session(record, include_replay=include_replay, gateway_state={
        "transcript": rows, "transcript_page": {"items": rows, "total": len(rows)},
    })
    expected = [
        {"role": "tool", "content": []},
        {"role": "assistant", "content": [omitted]},
        *([notice] * 7),
        {"role": "assistant", "content": [omitted] * 4},
        {"role": "user", **entry, "content": [prose]},
        {"role": "assistant", **entry, **terminal, "content": [
            prose, {"type": "thinking"}, {"type": "tool_call", "tool_name": "easyicu_inspect_plan"},
        ]},
        {"role": "tool", "content": [result]},
        {"role": "system-notice", "content": [prose]},
    ]
    assert public["transcript"] == expected
    assert public["transcript_page"] == {"items": expected, "total": len(rows)}
    assert raw not in json.dumps(public)


def test_public_transcript_entry_ids_follow_pi_session_manager_format(tmp_path):
    service = PiCopilotService(store_path=tmp_path / "sessions.json", gateway=_Gateway(tmp_path))
    record = PiSessionRecord(session_id="pi-demo", project_id="project-demo")
    valid = ("1a2b3c4d", "c73e3e47-b533-477d-ae45-3d74e2054f84")
    malformed = (
        "a" * 64, "opaque_synthetic_call_fixture", "", " ", "deadbee", "deadbeef\n",
        "c73e3e47-b533-777d-ae45-3d74e2054f84", "c73e3e47-b533-477d-0e45-3d74e2054f84",
        None, [], 12345678,
    )
    row = {"role": "assistant", "content": [{"type": "text", "text": "A synthetic reply."}]}
    rows = [dict(row, entry_id=value) for value in (*valid, *malformed)]
    public = service._public_session(record, gateway_state={
        "transcript": rows, "transcript_page": {"items": rows, "total": len(rows)},
    })
    expected = [dict(row, entry_id=value) for value in valid] + [row] * len(malformed)
    assert public["transcript"] == expected
    assert public["transcript_page"] == {"items": expected, "total": len(rows)}


def test_failed_job_display_overlay_is_project_bound_and_does_not_change_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from easyicu.webserver import run_step_trace
    from easyicu.webserver.pi_copilot import service as service_module
    from easyicu.webserver.run_record import RunDirectory

    service = PiCopilotService(store_path=tmp_path / "sessions.json", gateway=_Gateway(tmp_path))
    record = PiSessionRecord(
        session_id="pi-demo", project_id="project-demo",
        binding=AuthorityBinding(study_context_id="study1"),
    )
    monkeypatch.setattr(service.project_store, "resolve", lambda project: "study1")
    monkeypatch.setattr(service_module, "research_pipeline_workspace", lambda: SimpleNamespace(
        existing_project_root=lambda study: tmp_path / study,
    ))
    monkeypatch.setattr(RunDirectory, "create", lambda root, study, job: SimpleNamespace(
        path=root / study / f"run_{job}",
    ))
    calls = []
    def projected(wrapper, **kwargs):
        calls.append((wrapper, kwargs))
        return {"literature_record_registered": True, "record_count": 3, "query_count": 2}
    monkeypatch.setattr(run_step_trace, "failed_replay_literature_facts", projected)
    replay = {"replay_sha256": "a" * 64, "child_jobs": [{
        "job_id": "job1", "kind": "agent-run", "status": "failed", "progress": [{
            "action": "literature_build", "run_id": "run_inner", "timestamp": "2026-01-01T00:00:03+00:00",
        }],
    }, {"job_id": "overnight_assay_export", "kind": "extract", "status": "cancelled"}]}
    original = json.loads(json.dumps(replay))
    output = service._replay_jobs_with_literature(record, replay)
    assert replay == original
    assert output[0]["progress"][0]["literature_record_registered"] is True
    assert [choice["kind"] for choice in output[1]["next_actions"]] == ["reexport_data"]
    assert calls[0][0] == tmp_path / "study1/study1/run_job1"
    assert calls[0][1]["pipeline_run_id"] == "run_inner"
    assert calls[0][1]["wrapper_run_id"] == "run_job1"
    monkeypatch.setattr(service.project_store, "resolve", lambda project: "study_other")
    calls.clear()
    assert "literature_record_registered" not in service._replay_jobs_with_literature(record, replay)[0]["progress"][0]
    assert calls == []


def test_historical_data_package_link_reads_exact_snapshot_after_study_advances(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshots = DataPackageReviewSnapshotStore(tmp_path / "reviews")
    historical = _review_snapshot(study_id="study-demo", revision=5)
    snapshots.persist(historical)
    service = PiCopilotService(
        store_path=tmp_path / "sessions.json",
        gateway=_Gateway(tmp_path),
        review_snapshot_store=snapshots,
    )
    monkeypatch.setattr(
        service,
        "_assert_project_initialized",
        lambda project_id: str(project_id),
    )
    monkeypatch.setattr(service.project_store, "resolve", lambda _project_id: "study-demo")
    monkeypatch.setattr(
        study_contexts,
        "get_context",
        lambda _study_id: {"id": "study-demo", "revision": 9},
    )

    opened = service.get_data_package_review(
        project_id="project-demo",
        study_revision=5,
        review_sha256=historical["review_sha256"],
    )

    assert opened["payload"]["study_context_revision"] == 5
    assert opened["payload"]["review_sha256"] == historical["review_sha256"]


def test_historical_data_package_link_never_rebuilds_against_new_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = PiCopilotService(
        store_path=tmp_path / "sessions.json",
        gateway=_Gateway(tmp_path),
        review_snapshot_store=DataPackageReviewSnapshotStore(tmp_path / "reviews"),
    )
    monkeypatch.setattr(
        service,
        "_assert_project_initialized",
        lambda project_id: str(project_id),
    )
    monkeypatch.setattr(service.project_store, "resolve", lambda _project_id: "study-demo")
    monkeypatch.setattr(
        study_contexts,
        "get_context",
        lambda _study_id: {"id": "study-demo", "revision": 9},
    )

    with pytest.raises(PiCopilotError) as missing:
        service.get_data_package_review(
            project_id="project-demo",
            study_revision=5,
            review_sha256="c" * 64,
        )

    assert missing.value.code == "pi_data_package_review_snapshot_missing"
    assert missing.value.status_code == 404


def test_node_and_browser_owners_use_cursor_pages_without_a_last_100_slice() -> None:
    root = Path(__file__).resolve().parents[3]
    node = (
        root
        / "src/easyicu/webserver/pi_copilot/node_app/src/main.mjs"
    ).read_text(encoding="utf-8")
    replay = (
        root / "src/easyicu/webserver/static/js/screens-guided-pi-replay.js"
    ).read_text(encoding="utf-8")
    index = (root / "src/easyicu/webserver/static/index.html").read_text(
        encoding="utf-8"
    )
    assert "function transcriptPage(messages, cursor, limit = 100, manager)" in node
    assert "session.messages.slice(-100)" not in node
    assert 'new Set(["session_id", "transcript_cursor", "transcript_limit"])' in node
    assert "next_cursor" in replay
    assert "loadPiCopilotSession(sessionId, project" in replay
    assert "screens-guided-pi-replay.js" in index
    # The background-job watch moved to its own owner when the Copilot shell
    # was split; the projection this test locks travels with it.
    childjob = (
        root / "src/easyicu/webserver/static/js/screens-guided-pi-childjob.js"
    ).read_text(encoding="utf-8")
    assert "resources: Array.isArray(job.artifact_refs) ? job.artifact_refs : []" in childjob
    assert "screens-guided-pi-childjob.js" in index
