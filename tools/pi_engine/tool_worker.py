"""Sandboxed tool dispatch worker invoked inside the compute bwrap namespace.

Reads one JSON request from stdin:
  {"name": str, "arguments": dict, "ctx": {"session_id", "run_id", "workspace", "source", "config", "guard_log"}}
Calls registry_bridge.dispatch(...) and prints the guarded JSON response on stdout.
Never prints tracebacks or unguarded payloads.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
import registry_bridge


def main() -> int:
    try:
        raw = sys.stdin.read()
        req = json.loads(raw)
        if not isinstance(req, dict):
            raise ValueError("request must be a JSON object")
        name = req.get("name")
        arguments = req.get("arguments", {})
        ctx_data = req.get("ctx", {})
        if not isinstance(ctx_data, dict):
            raise ValueError("ctx must be a JSON object")
        config = EngineConfig.model_validate(ctx_data.get("config", {"engine": "pi"}))
        ctx = ToolContext(
            session_id=str(ctx_data.get("session_id", "pi-session")),
            run_id=str(ctx_data.get("run_id", "pi-run")),
            workspace=Path(str(ctx_data.get("workspace", "/case/work"))),
            source=dict(ctx_data.get("source", {})),
            config=config,
            guard_log=Path(str(ctx_data.get("guard_log", "/case/work/guard_log.jsonl"))),
        )
        result = registry_bridge.dispatch(name, arguments, ctx)
        sys.stdout.write(json.dumps(result, ensure_ascii=True))
        sys.stdout.flush()
        return 0
    except Exception as exc:  # noqa: BLE001 — never emit tracebacks or raw values
        err = {
            "status": "error",
            "error_code": type(exc).__name__,
            "summary": f"Tool worker failed ({type(exc).__name__}).",
            "data": {},
            "files": [],
            "guard": "blocked",
        }
        sys.stdout.write(json.dumps(err, ensure_ascii=True))
        sys.stdout.flush()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
