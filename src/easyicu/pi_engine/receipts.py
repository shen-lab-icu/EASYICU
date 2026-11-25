"""Persist aggregate-safe run bookkeeping independently of the model transcript."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

from easyicu.research_agent.canonical_json import sha256_file

from .contracts import ToolContext
from .workspace import atomic_write, public_file

RECEIPT_FILE = "receipts/run_receipt.json"
_FINDING_FIELDS = ("severity", "code", "message", "fix_hint", "location")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_receipt(run: Path) -> dict[str, Any] | None:
    path = public_file(run, RECEIPT_FILE)
    return json.loads(path.read_bytes()) if path else None


class RunReceipt:
    """Record calls and public deliverables without storing arguments or data."""

    def __init__(
        self, run: ToolContext, model: Mapping[str, str], allowed_tools: Collection[str],
        validator_tools: Collection[str] = (),
    ) -> None:
        self.run = run
        self.allowed_tools = frozenset(allowed_tools)
        self._validators = frozenset(validator_tools)
        self._path = run.workspace / RECEIPT_FILE
        self._lock = Lock()
        self._tools: list[dict[str, str]] = []
        self._deliverables: dict[str, dict[str, Any]] = {}
        self._findings: dict[str, list[dict[str, str]]] = {}
        self._last_tool_failed = False
        self._receipt: dict[str, Any] = {
            "run_id": run.run_id,
            "job_id": run.run_id,
            "engine_config": run.config.model_dump(mode="json"),
            "model": {key: model[key] for key in ("provider", "id") if model.get(key)},
            "started": _utc_now(),
            "ended": None,
            "status": "running",
            "tools_called": self._tools,
        }
        self._write()

    def _write(self) -> None:
        self._receipt["deliverables"] = list(self._deliverables.values())
        self._receipt["validator_findings"] = [item for rows in self._findings.values() for item in rows]
        atomic_write(self._path, json.dumps(self._receipt, indent=2) + "\n")

    def record_tool(self, name: str, result: Mapping[str, Any]) -> None:
        with self._lock:
            guard = result.get("guard")
            guard = guard if guard in ("passed", "redacted", "blocked") else "blocked"
            self._last_tool_failed = guard == "blocked" or result.get("status") != "ok"
            self._tools.append({
                "tool": name if name in self.allowed_tools else "unknown_tool",
                "ts": _utc_now(),
                "guard_status": guard,
            })
            if not self._last_tool_failed:
                for name_on_disk in result.get("files", []):
                    path = public_file(self.run.workspace, name_on_disk)
                    if path and name_on_disk != RECEIPT_FILE:
                        self._deliverables[name_on_disk] = {
                            "path": name_on_disk, "sha256": sha256_file(path), "bytes": path.stat().st_size,
                        }
            if guard != "blocked" and name in self._validators:
                findings = result.get("data", {}).get("findings")
                self._findings[name] = [
                    {key: item[key] for key in _FINDING_FIELDS if isinstance(item.get(key), str)}
                    for item in findings
                    if isinstance(item, dict)
                ] if isinstance(findings, list) else []
            self._write()

    def finish(self, status: str) -> None:
        with self._lock:
            if status == "done" and self._last_tool_failed:
                status = "failed"
            self._receipt.update(ended=_utc_now(), status=status)
            self._write()
