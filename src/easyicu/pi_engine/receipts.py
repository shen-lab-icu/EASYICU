"""Per-run receipt writer and reader for pi_engine."""
from __future__ import annotations
import json
from collections.abc import Collection, Mapping
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, get_args
from easyicu.concept.export_metadata import AbsenceSemantics
from easyicu.research_agent.canonical_json import sha256_file
from .contracts import ToolContext
from .workspace import atomic_write, public_file

RECEIPT_FILE = "receipts/run_receipt.json"
_FINDING_FIELDS = ("severity", "code", "message", "fix_hint", "location")
_ABSENCE_TYPES = get_args(AbsenceSemantics)

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()

def read_receipt(run: Path) -> dict[str, Any] | None:
    path = public_file(run, RECEIPT_FILE)
    return json.loads(path.read_bytes()) if path else None

class RunReceipt:
    def __init__(self, run: ToolContext, model: Mapping[str, str], allowed_tools: Collection[str], validator_tools: Collection[str] = ()) -> None:
        self.run, self.allowed_tools, self._validators = run, frozenset(allowed_tools), frozenset(validator_tools)
        self._path, self._lock, self._last_tool_failed = run.workspace / RECEIPT_FILE, Lock(), False
        self._tools: list[dict[str, Any]] = []
        self._deliverables: dict[str, dict[str, Any]] = {}
        self._findings: dict[str, list[dict[str, str]]] = {}
        self._receipt: dict[str, Any] = {
            "run_id": run.run_id, "job_id": run.run_id, "engine_config": run.config.model_dump(mode="json"),
            "model": {k: model[k] for k in ("provider", "id") if model.get(k)},
            "started": _utc_now(), "ended": None, "status": "running", "tools_called": self._tools,
        }
        self._write()
    def _write(self) -> None:
        self._receipt["deliverables"] = list(self._deliverables.values())
        self._receipt["validator_findings"] = [item for rows in self._findings.values() for item in rows]
        atomic_write(self._path, json.dumps(self._receipt, indent=2) + "\n")
    def record_tool(self, name: str, result: Mapping[str, Any]) -> None:
        with self._lock:
            guard = result.get("guard") if result.get("guard") in ("passed", "redacted", "blocked") else "blocked"
            self._last_tool_failed = guard == "blocked" or result.get("status") != "ok"
            call = {"tool": name if name in self.allowed_tools else "unknown_tool", "ts": _utc_now(), "guard_status": guard}
            self._tools.append(call)
            if not self._last_tool_failed:
                if call["tool"] == "pe_data_build_table":
                    semantics = result.get("data", {}).get("absence_semantics")
                    if isinstance(semantics, dict):
                        call["absence_semantics"] = {
                            key: kind for key, kind in semantics.items()
                            if isinstance(key, str) and kind in _ABSENCE_TYPES
                        }
                for rel in result.get("files", []):
                    path = public_file(self.run.workspace, rel)
                    if path and rel != RECEIPT_FILE:
                        self._deliverables[rel] = {"path": rel, "sha256": sha256_file(path), "bytes": path.stat().st_size}
            if guard != "blocked" and name in self._validators:
                findings = result.get("data", {}).get("findings")
                self._findings[name] = [{k: item[k] for k in _FINDING_FIELDS if isinstance(item.get(k), str)} for item in findings if isinstance(item, dict)] if isinstance(findings, list) else []
            self._write()
    def finish(self, status: str) -> None:
        with self._lock:
            self._receipt.update(ended=_utc_now(), status="failed" if status == "done" and self._last_tool_failed else status)
            self._write()
