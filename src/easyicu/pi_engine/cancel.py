"""Process-group tracking and whole-tree cancel for engine=pi runs."""
from __future__ import annotations
import json
import os
import signal
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .workspace import run_record_root

PIDS_FILE = "run_pids.jsonl"
DEFAULT_GRACE_SECONDS = 1.5
MAX_GRACE_SECONDS = 5.0
_LOCK = threading.Lock()
_CANCELLED: set[Path] = set()
_GROUPS: dict[Path, dict[int, dict[str, Any]]] = {}

def pids_file(workspace: Path) -> Path:
    return run_record_root(workspace.resolve()) / PIDS_FILE

def is_cancelled(workspace: Path) -> bool:
    with _LOCK:
        return run_record_root(workspace.resolve()) in _CANCELLED

def _read_entries(ws: Path) -> dict[int, dict[str, Any]]:
    with _LOCK:
        merged = {pid: dict(info) for pid, info in _GROUPS.get(ws, {}).items()}
    path = ws / PIDS_FILE
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                item = json.loads(line)
                pid = int(item["pid"])
                merged[pid] = {"pid": pid, "pgid": int(item.get("pgid") or pid), "kind": str(item.get("kind") or "child")}
            except (ValueError, KeyError, TypeError):
                continue
    return merged

def recorded_processes(workspace: Path) -> list[dict[str, Any]]:
    return list(_read_entries(run_record_root(workspace.resolve())).values())

def _signal_group(pgid: int, sig: int) -> bool:
    if pgid <= 0 or pgid == os.getpgrp():
        return False
    try:
        os.killpg(pgid, sig)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True

def record_process(workspace: Path, pid: int, pgid: int | None = None, *, kind: str = "child") -> bool:
    ws = run_record_root(workspace.resolve())
    try:
        group = int(pgid) if pgid is not None else os.getpgid(pid)
    except OSError:
        group = int(pid)
    entry = {"pid": int(pid), "pgid": group, "kind": kind}
    with _LOCK:
        _GROUPS.setdefault(ws, {})[entry["pid"]] = entry
        cancelled = ws in _CANCELLED
    try:
        with (ws / PIDS_FILE).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
    except OSError:
        pass
    if not cancelled:
        return True
    _signal_group(group, signal.SIGTERM)
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline and _signal_group(group, 0):
        time.sleep(0.05)
    _signal_group(group, signal.SIGKILL)
    return False

def cancel_run(
    workspace: Path,
    *,
    grace_seconds: float = DEFAULT_GRACE_SECONDS,
    on_abort: Callable[[], None] | None = None,
) -> list[int]:
    ws = run_record_root(workspace.resolve())
    grace = max(0.05, min(float(grace_seconds), MAX_GRACE_SECONDS))
    termed = set()
    with _LOCK:
        _CANCELLED.add(ws)

    def _term_new() -> set[int]:
        pgids = {int(e["pgid"]) for e in _read_entries(ws).values()}
        for g in pgids - termed:
            _signal_group(g, signal.SIGTERM)
            termed.add(g)
        return pgids
    _term_new()
    abort_t = threading.Thread(target=on_abort, name=f"pi-abort-{ws.name[:16]}", daemon=True) if on_abort else None
    if abort_t:
        abort_t.start()
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline and (any(_signal_group(g, 0) for g in _term_new()) or (abort_t is not None and abort_t.is_alive())):
        time.sleep(0.05)
    for g in _term_new():
        _signal_group(g, signal.SIGKILL)
    if abort_t:
        abort_t.join(timeout=min(3.0, grace + 1.0))
        for g in _term_new():
            _signal_group(g, signal.SIGKILL)
    return sorted(_read_entries(ws))

def clear_run(workspace: Path) -> None:
    ws = run_record_root(workspace.resolve())
    with _LOCK:
        _CANCELLED.discard(ws)
        _GROUPS.pop(ws, None)
