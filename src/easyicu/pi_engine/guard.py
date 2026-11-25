"""Model-visible output guard. STUB until M5 lands: fail closed (only the summary passes)."""

from __future__ import annotations

import json
import time
from typing import Any

from .contracts import GuardStatus, ToolContext


def guard_output(payload: dict[str, Any], ctx: ToolContext) -> tuple[dict[str, Any], GuardStatus]:
    summary = str(payload.get("summary", ""))[:500]
    return {"status": payload.get("status", "error"), "summary": summary, "data": {}, "files": []}, "blocked"


def log_guard(ctx: ToolContext, tool: str, status: GuardStatus, detail: Any = None) -> None:
    ctx.guard_log.parent.mkdir(parents=True, exist_ok=True)
    with ctx.guard_log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"ts": time.time(), "run_id": ctx.run_id, "tool": tool, "status": status, "reasons": detail}) + "\n")
