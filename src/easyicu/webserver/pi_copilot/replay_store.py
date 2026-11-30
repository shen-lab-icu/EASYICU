"""Persist browser-safe Pi lifecycle replay without owning scientific results."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Mapping, Optional
from easyicu.extensions.skill_attachments import attachment_payload
from easyicu.webserver.mention_objects import resolved_payload

from .contracts import PiCopilotError, utc_now
from .projections import _new_handle, project_pi_replay_event, submitted_pi_event_job

from easyicu.webserver import state_paths
from easyicu.webserver.attention_store import AttentionStore, AttentionUnavailable

SCHEMA_VERSION = "easyicu.pi-conversation-replay/1"
MAX_REPLAY_BYTES = 8 * 1024 * 1024
MAX_TURNS = 256
MAX_EVENTS_PER_TURN = 500
MAX_CHILD_JOBS = 64
DEFAULT_TURN_PAGE_SIZE = 48
MAX_TURN_PAGE_SIZE = 100
_NON_USER_TURN_KINDS = frozenset({"host_action", "reply_continuation", "workspace_retry"})
_CALL_EVENTS = ("tool_start", "tool_progress", "tool_end")


def _call_key(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="surrogatepass")).hexdigest()


class PiConversationReplayStore:
    """Own only the safe UX/audit projection of one Pi conversation.

    Pi's private JSONL remains the transcript owner. Research Agent, extraction,
    and idea-mining remain the scientific artifact owners. This store keeps the
    small lifecycle and job projections needed to reopen a truthful Web replay.
    """

    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = (
            Path(root)
            if root is not None
            else state_paths.state_root() / "pi-copilot-replay"
        )
        self._lock = threading.RLock()
        self._event_handles: dict[tuple[str, str, str], str] = {}
        self._live_calls: dict[str, tuple[str, int]] = {}
        self.attention = AttentionStore(self.root.with_name(f"{self.root.name}.attention.sqlite3"))

    def _path(self, session_id: str) -> Path:
        identity = hashlib.sha256(str(session_id).encode("utf-8")).hexdigest()
        return self.root / f"{identity}.json"

    @staticmethod
    def _empty(session_id: str, project_id: str) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "session_id": str(session_id),
            "project_id": str(project_id),
            "updated_at": utc_now(),
            "turns": [],
            "child_jobs": [],
        }

    def _read(self, session_id: str, project_id: Optional[str]) -> Dict[str, Any]:
        path = self._path(session_id)
        try:
            if path.stat().st_size > MAX_REPLAY_BYTES:
                raise PiCopilotError(
                    "pi_replay_store_too_large",
                    "The Copilot conversation replay exceeds its bounded contract.",
                    status_code=500,
                )
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return self._empty(session_id, project_id or "")
        except json.JSONDecodeError as exc:
            raise PiCopilotError(
                "pi_replay_store_invalid",
                "The Copilot conversation replay is invalid JSON.",
                status_code=500,
            ) from exc
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != SCHEMA_VERSION
        ):
            raise PiCopilotError(
                "pi_replay_store_invalid",
                "The Copilot conversation replay has an invalid schema.",
                status_code=500,
            )
        if (
            payload.get("session_id") != session_id
            or (project_id is not None and payload.get("project_id") != project_id)
        ):
            raise PiCopilotError(
                "pi_replay_scope_mismatch",
                "The Copilot conversation replay belongs to another project or session.",
                status_code=409,
            )
        if not isinstance(payload.get("turns"), list) or not isinstance(
            payload.get("child_jobs"), list
        ):
            raise PiCopilotError(
                "pi_replay_store_invalid",
                "The Copilot conversation replay has an invalid shape.",
                status_code=500,
            )
        return payload

    def _write(self, payload: Dict[str, Any]) -> None:
        if "call_count" not in payload:
            self._index_calls(payload)
        payload["updated_at"] = utc_now()
        payload["turns"] = list(payload.get("turns") or [])[-MAX_TURNS:]
        payload["child_jobs"] = list(payload.get("child_jobs") or [])[-MAX_CHILD_JOBS:]
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ).encode("utf-8")
        if len(encoded) > MAX_REPLAY_BYTES:
            raise PiCopilotError(
                "pi_replay_store_too_large",
                "The Copilot conversation replay exceeds its bounded contract.",
                status_code=500,
            )
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        handle = tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(self.root),
            prefix=".pi-replay-",
            suffix=".tmp",
            delete=False,
        )
        tmp = Path(handle.name)
        try:
            with handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            tmp.chmod(0o600)
            tmp.replace(self._path(str(payload["session_id"])))
            self._live_calls.pop(payload["session_id"], None)
            try:
                self.attention.observe_replay(payload)
            except AttentionUnavailable:
                # The source receipt already committed. GET reconciles it if
                # attention delivery was interrupted; never fail the study.
                logging.getLogger(__name__).error("attention_store_unavailable")
        finally:
            tmp.unlink(missing_ok=True)

    def start_turn(
        self,
        *,
        session_id: str,
        project_id: str,
        job_id: str,
        allowed_actions: list[str],
        user_message: str = "",
        message_origin: str = "unknown",
        attached_skills: object = (),
        mentioned_objects: object = (),
        source_job_id: Optional[str] = None,
        source_error_entry_id: Optional[str] = None,
        recovery_kind: Optional[str] = None,
    ) -> None:
        with self._lock:
            payload = self._read(session_id, project_id)
            turns = [
                row
                for row in payload["turns"]
                if isinstance(row, dict) and row.get("job_id") != job_id
            ]
            turns.append(
                {
                    "job_id": job_id,
                    "status": "running",
                    "started_at": utc_now(),
                    "ended_at": None,
                    "allowed_actions": sorted(set(allowed_actions))[:16],
                    "user_message": str(user_message)[:12_000],
                    "message_origin": str(message_origin or "unknown"),
                    "attached_skills": attachment_payload(attached_skills),
                    "mentioned_objects": resolved_payload(mentioned_objects),
                    "events": [],
                    **({"kind": "workspace_retry" if recovery_kind == "retry_unstarted" else "reply_continuation",
                        "source_job_id": str(source_job_id or "")[:160],
                        "source_error_entry_id": str(source_error_entry_id)[:160]}
                       if source_error_entry_id else {}),
                }
            )
            payload["turns"] = turns
            self._write(payload)

    def attachments_for_turn(self, *, session_id: str, project_id: str, turn_index: int) -> list[dict]:
        """Recover exact identities when regenerating an existing branch turn."""
        with self._lock:
            turns = [row for row in self._read(session_id, project_id)["turns"]
                     if not row.get("superseded") and row.get("kind") not in _NON_USER_TURN_KINDS]
            return attachment_payload(turns[turn_index].get("attached_skills", [])) if 0 <= turn_index < len(turns) else []

    def mentions_for_turn(self, *, session_id: str, project_id: str, turn_index: int) -> list[dict]:
        with self._lock:
            turns = [row for row in self._read(session_id, project_id)["turns"]
                     if not row.get("superseded") and row.get("kind") not in _NON_USER_TURN_KINDS]
            rows = resolved_payload(turns[turn_index].get("mentioned_objects", [])) if 0 <= turn_index < len(turns) else []
            return [row["reference"] for row in rows]

    def record_host_action(
        self,
        *,
        session_id: str,
        project_id: str,
        action_id: str,
        action_code: str,
        action_key: Optional[str] = None,
        child_job_id: Optional[str] = None,
        status: str = "running",
    ) -> Dict[str, Any]:
        """Persist one typed host action in the same chronological replay.

        These actions are explicit button clicks owned by the EasyICU host, not
        model-authored transcript entries.  Keeping the enum and child-job
        coordinate here lets the browser reopen the interaction without
        inventing a user prompt or an assistant answer.
        """

        if status not in {"running", "done", "failed", "cancelled"}:
            raise ValueError(f"invalid host action status: {status}")
        child = str(child_job_id or "").strip()
        with self._lock:
            payload = self._read(session_id, project_id)
            rows = [row for row in payload["turns"] if isinstance(row, dict)]
            # The same click recorded again (a backfill, a repeat while its job
            # runs) is the row that names its job.  The same decision asked
            # again after its job ended starts another job: that attempt gets
            # its own row, or the new job would belong to no conversation and
            # its end could be neither archived nor shown.
            existing = next(
                (
                    row
                    for row in rows
                    if (child and row.get("kind") == "host_action"
                        and row.get("child_job_id") == child)
                    or (row.get("job_id") == action_id
                        and (not child or not row.get("child_job_id")))
                ),
                None,
            )
            if existing is not None:
                normalized_key = str(action_key or "").strip()
                if normalized_key and not existing.get("action_key"):
                    existing["action_key"] = normalized_key
                    self._write(payload)
                return dict(existing)
            turn_id = (
                f"{action_id}_{child}"
                if any(row.get("job_id") == action_id for row in rows)
                else action_id
            )
            now = utc_now()
            turn = {
                "job_id": turn_id,
                "kind": "host_action",
                "action_code": str(action_code),
                "action_key": str(action_key or "").strip() or None,
                "child_job_id": str(child_job_id or "") or None,
                "status": status,
                "started_at": now,
                "ended_at": None if status == "running" else now,
                "allowed_actions": [],
                "events": [],
            }
            payload["turns"].append(turn)
            self._write(payload)
            return dict(turn)

    def finish_host_actions_for_child_job(
        self,
        *,
        session_id: str,
        project_id: str,
        child_job_id: str,
        status: str,
    ) -> None:
        if status not in {"done", "failed", "cancelled", "interrupted"}:
            raise ValueError(f"invalid child job status: {status}")
        with self._lock:
            payload = self._read(session_id, project_id)
            changed = False
            for turn in payload["turns"]:
                if (
                    isinstance(turn, dict)
                    and turn.get("kind") == "host_action"
                    and turn.get("child_job_id") == child_job_id
                ):
                    turn["status"] = status
                    turn["ended_at"] = utc_now()
                    changed = True
            if changed:
                self._write(payload)

    def host_action_turns(
        self,
        *,
        session_id: str,
        project_id: str,
    ) -> list[Dict[str, Any]]:
        """Return the active branch's host-action rows, oldest first."""

        with self._lock:
            payload = self._read(session_id, project_id)
        return [
            dict(turn)
            for turn in payload["turns"]
            if isinstance(turn, dict)
            and not turn.get("superseded")
            and turn.get("kind") == "host_action"
        ]

    def running_host_action_child_job_ids(
        self,
        *,
        session_id: str,
        project_id: str,
    ) -> list[str]:
        """Return active-branch child jobs still presented as running."""

        with self._lock:
            payload = self._read(session_id, project_id)
        return list(
            dict.fromkeys(
                str(turn.get("child_job_id") or "").strip()
                for turn in payload["turns"]
                if isinstance(turn, dict)
                and not turn.get("superseded")
                and turn.get("kind") == "host_action"
                and turn.get("status") == "running"
                and str(turn.get("child_job_id") or "").strip()
            )
        )

    def append_event(
        self,
        *,
        session_id: str,
        project_id: str,
        job_id: str,
        event: Mapping[str, Any],
    ) -> None:
        projected = project_pi_replay_event(event, private=True, handle=lambda _, value: _call_key(value))
        if projected is None:
            return
        with self._lock:
            payload = self._read(session_id, project_id)
            turn = next(
                (
                    row
                    for row in reversed(payload["turns"])
                    if isinstance(row, dict) and row.get("job_id") == job_id
                ),
                None,
            )
            if turn is None:
                raise PiCopilotError(
                    "pi_replay_turn_missing",
                    "The Pi replay turn was not initialized.",
                    status_code=409,
                )
            key = projected.get("tool_call_id")
            if key:
                calls = self._index_calls(payload)
                if key not in calls:
                    payload["call_count"] += 1
                ordinal = projected["call_ordinal"] = calls.get(key, payload["call_count"])
            turn["events"] = (list(turn.get("events") or []) + [projected])[
                -MAX_EVENTS_PER_TURN:
            ]
            self._write(payload)
            if key:
                self._live_calls[session_id] = key, ordinal

    def finish_turn(
        self,
        *,
        session_id: str,
        project_id: str,
        job_id: str,
        status: str,
        assistant_reply: Optional[str] = None,
        assistant_entry_id: Optional[str] = None,
    ) -> None:
        if status not in {"done", "failed", "cancelled", "interrupted"}:
            raise ValueError(f"invalid Pi replay status: {status}")
        with self._lock:
            payload = self._read(session_id, project_id)
            for turn in reversed(payload["turns"]):
                if isinstance(turn, dict) and turn.get("job_id") == job_id:
                    turn["status"] = status
                    turn["ended_at"] = utc_now()
                    if assistant_reply is not None:
                        turn["assistant_reply"] = str(assistant_reply)[:8192]
                    if assistant_entry_id:
                        turn["assistant_entry_id"] = str(assistant_entry_id)[:160]
                    self._write(payload)
                    return

    def supersede_from_turn_index(
        self,
        *,
        session_id: str,
        project_id: str,
        turn_index: int,
    ) -> None:
        """Hide an abandoned conversation branch without deleting its audit rows."""
        if turn_index < 0:
            raise ValueError("turn_index must be non-negative")
        with self._lock:
            payload = self._read(session_id, project_id)
            active = [
                row
                for row in payload["turns"]
                if isinstance(row, dict) and not row.get("superseded")
            ]
            model_turns = [
                row for row in active if row.get("kind") not in _NON_USER_TURN_KINDS
            ]
            if turn_index > len(model_turns):
                raise PiCopilotError(
                    "pi_replay_branch_invalid",
                    "The Copilot replay branch is inconsistent with the transcript.",
                    status_code=409,
                )
            cutoff = len(active)
            if turn_index < len(model_turns):
                cutoff = active.index(model_turns[turn_index])
            for row in active[cutoff:]:
                row["superseded"] = True
                row["superseded_at"] = utc_now()
            self._write(payload)

    def question_wording_context(self, *, session_id: str, project_id: str) -> Dict[str, Any]:
        """Private active-branch text; the public replay never returns it."""
        with self._lock:
            payload = self._read(session_id, project_id)
        active = [row for row in payload["turns"] if isinstance(row, dict) and not row.get("superseded")]
        return {
            "user_turns": [
                {"text": str(row.get("user_message") or ""),
                 "message_origin": row.get("message_origin") or "unknown"}
                for row in active if row.get("kind") not in _NON_USER_TURN_KINDS
            ],
            "previous_reply": str(active[-1].get("assistant_reply") or "") if active else "",
        }

    def archive_child_job(
        self,
        *,
        session_id: str,
        project_id: str,
        job: Mapping[str, Any],
    ) -> Dict[str, Any]:
        job_id = str(job.get("job_id") or "").strip()
        if not job_id:
            raise PiCopilotError(
                "pi_replay_child_job_invalid",
                "The projected child job is missing its identifier.",
                status_code=409,
            )
        with self._lock:
            payload = self._read(session_id, project_id)
            referenced = any(
                str(turn.get("child_job_id") or "") == job_id
                or any(
                    str(event.get("job_id") or "") == job_id
                    for event in (turn.get("events") or [])
                    if isinstance(event, dict)
                )
                for turn in payload["turns"]
                if isinstance(turn, dict)
            )
            already_archived = any(
                isinstance(row, dict) and row.get("job_id") == job_id
                for row in payload["child_jobs"]
            )
            if not referenced and not already_archived:
                raise PiCopilotError(
                    "pi_replay_child_job_unbound",
                    "This child job was not submitted by the bound Copilot conversation.",
                    status_code=409,
                )
            if job.get("recovered") is True and job.get("result_omitted") is True:
                previous = next((row for row in payload["child_jobs"]
                                 if isinstance(row, dict) and row.get("job_id") == job_id), None)
                if previous is not None:
                    # A lifecycle receipt has no scientific result. It cannot
                    # erase an already archived result, evidence link or trace.
                    if previous.get("status") in {"done", "failed", "cancelled"}:
                        return dict(previous)
                    job = {
                        **previous,
                        **{key: job[key] for key in (
                            "status", "finished_at_epoch", "cancel_requested", "error_code",
                            "recovered", "interrupted", "result_omitted", "persistence_error_code",
                        ) if key in job},
                    }
            payload["child_jobs"] = [
                row
                for row in payload["child_jobs"]
                if isinstance(row, dict) and row.get("job_id") != job_id
            ] + [dict(job)]
            self._write(payload)
            return dict(job)

    def record_multi_database_batch(
        self, *, session_id: str, project_id: str, reference: Mapping[str, Any],
    ) -> None:
        """Keep the full batch coordinate beside this conversation's job references.

        References survive turn pagination, compaction and regeneration: those
        operations cannot erase a pending approval or cancel an admitted batch.
        The existing replay byte limit bounds storage without silently dropping
        a batch. No plan, approval, source path or scientific result is copied.
        """
        from easyicu.webserver.research_multi_contracts import MultiDatabaseReference

        row = MultiDatabaseReference.model_validate(reference).model_dump(mode="json")
        with self._lock:
            payload = self._read(session_id, project_id)
            references = payload.setdefault("multi_database_batches", [])
            if not any(item["batch_id"] == row["batch_id"] for item in references):
                references.append(row)
                self._write(payload)

    @staticmethod
    def _turn_page(
        turns: list[Any],
        *,
        cursor: Optional[str] = None,
        limit: int = DEFAULT_TURN_PAGE_SIZE,
    ) -> Dict[str, Any]:
        """Return one reverse-cursor page while preserving chronological order."""

        total = len(turns)
        page_size = max(1, min(MAX_TURN_PAGE_SIZE, int(limit)))
        if cursor is None or str(cursor).strip() == "":
            end = total
        else:
            raw = str(cursor).strip()
            if not raw.isdigit() or int(raw) > total:
                raise PiCopilotError(
                    "pi_replay_cursor_invalid",
                    "The Copilot conversation replay cursor is invalid.",
                    status_code=400,
                )
            end = int(raw)
        start = max(0, end - page_size)
        return {
            "items": list(turns[start:end]),
            "start": start,
            "end": end,
            "total": total,
            "has_more": start > 0,
            "next_cursor": str(start) if start > 0 else None,
        }

    @staticmethod
    def _index_calls(payload: dict) -> dict[str, int]:
        """Index event-local digests and preserve ordinals through replay retention."""
        count = payload.get("call_count", 0)
        count = count if type(count) is int and count >= 0 else 0
        calls: dict[str, int] = {}
        for turn in payload["turns"]:
            events = turn.get("events") if isinstance(turn, dict) else None
            for event in events if isinstance(events, list) else ():
                if not isinstance(event, dict) or event.get("type") not in _CALL_EVENTS:
                    continue
                key, ordinal = event.get("tool_call_id"), event.get("call_ordinal")
                if not isinstance(key, str) or not key.strip():
                    continue
                if type(ordinal) is not int or not 0 < ordinal <= count:
                    key = _call_key(key)
                    if key not in calls:
                        count += 1
                    ordinal = calls.get(key, count)
                    event.update(tool_call_id=key, call_ordinal=ordinal)
                calls[key] = ordinal
        payload["call_count"] = count
        return calls

    def event_handle(self, session_id: str, *, project_id: Optional[str] = None):
        calls = None

        def handle(kind: str, value: str) -> Optional[str]:
            nonlocal calls
            if kind != "call":
                return self._event_handle(session_id, kind, value)
            key = _call_key(value)
            with self._lock:
                if project_id is None:
                    live_key, ordinal = self._live_calls.get(session_id, ("", 0))
                    if live_key == key:
                        return f"call-{ordinal}"
                    numbers = self._index_calls(self._read(session_id, None))
                else:
                    if calls is None:
                        calls = self._index_calls(self._read(session_id, project_id))
                    numbers = calls
            ordinal = numbers.get(key)
            return f"call-{ordinal}" if ordinal is not None else None

        return handle

    def _event_handle(self, session_id: str, kind: str, value: str) -> str:
        with self._lock:
            handle = self._event_handles.setdefault((session_id, kind, value), _new_handle(kind, value))
            self._event_handles[session_id, kind, handle] = handle
            return handle

    def _public_events(self, session_id: str, turn: Mapping[str, Any], calls: dict[str, int]):
        events = turn.get("events")

        def handle(kind: str, value: str) -> Optional[str]:
            if kind == "call":
                ordinal = calls.get(value)
                return f"call-{ordinal}" if ordinal is not None else None
            return self._event_handle(session_id, kind, value)

        return [
            projected for raw in (events if isinstance(events, list) else [])[-MAX_EVENTS_PER_TURN:]
            if (projected := project_pi_replay_event(raw, handle=handle)) is not None
        ]

    def prior_failed_attempts(self, *, session_id: str, project_id: str) -> list[Dict[str, Any]]:
        """Read replaced attempt diagnostics without reviving branch authority."""
        with self._lock:
            payload = self._read(session_id, project_id)
        calls = self._index_calls(payload)
        event_keys = {"type", "at", "tool_call_id", "tool_name", "status", "code", "error_code", "message_id", "stop_reason", "aborted"}
        return [
            {
                "job_id": str(turn.get("job_id") or ""),
                "status": str(turn["status"]),
                "started_at": turn.get("started_at"),
                "ended_at": turn.get("ended_at"),
                "events": [
                    {key: value for key, value in event.items() if key in event_keys}
                    for event in self._public_events(session_id, turn, calls)
                ],
            }
            for turn in payload["turns"]
            if isinstance(turn, dict) and turn.get("superseded") and turn.get("kind") != "host_action"
            and turn.get("status") in {"failed", "cancelled", "interrupted"}
        ][-20:]

    def snapshot(
        self,
        *,
        session_id: str,
        project_id: str,
        cursor: Optional[str] = None,
        limit: int = DEFAULT_TURN_PAGE_SIZE,
    ) -> Dict[str, Any]:
        with self._lock:
            payload = self._read(session_id, project_id)
        calls = self._index_calls(payload)
        active_turns = [
            {key: value for key, value in row.items()
             if key not in {"user_message", "message_origin", "assistant_reply"}}
            | {"events": self._public_events(session_id, row, calls)}
            for row in payload["turns"]
            if isinstance(row, dict) and not row.get("superseded")
        ]
        active_child_job_ids = {
            job_id
            for turn in payload["turns"] if isinstance(turn, Mapping) and not turn.get("superseded")
            for event in (turn["events"] if isinstance(turn.get("events"), list) else ())
            if isinstance(event, Mapping) and (job_id := submitted_pi_event_job(event))
        }
        active_child_job_ids.update(
            str(turn.get("child_job_id") or "").strip()
            for turn in active_turns
            if str(turn.get("child_job_id") or "").strip()
        )
        active_child_jobs = [
            row
            for row in payload["child_jobs"]
            if isinstance(row, dict)
            and str(row.get("job_id") or "").strip() in active_child_job_ids
        ]
        turn_page = self._turn_page(
            active_turns,
            cursor=cursor,
            limit=limit,
        )
        digest_payload = {
            "schema_version": payload["schema_version"],
            "updated_at": payload.get("updated_at"),
            "turns": active_turns,
            # Child jobs are a projection of the active conversation branch,
            # not a second independent history. Superseded branches remain in
            # the private audit file but must not reappear in the Web dialogue.
            "child_jobs": active_child_jobs,
            "multi_database_batches": list(payload.get("multi_database_batches") or []),
        }
        public = {
            **digest_payload,
            "turns": list(turn_page["items"]),
            "turn_page": turn_page,
        }
        normalized = json.dumps(
            digest_payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        public["replay_sha256"] = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        return public

    def retire(self, session_id: str) -> None:
        with self._lock:
            self._path(session_id).unlink(missing_ok=True)
            self._live_calls.pop(session_id, None)
