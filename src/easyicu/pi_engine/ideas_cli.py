from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

from .contracts import EngineConfig, ToolContext
from .registry import dispatch
from .workspace import atomic_write


def main(argv: Sequence[str] | None = None, *, source_overrides: Mapping[str, Any] | None = None) -> int:
    p = argparse.ArgumentParser(description="Headless PI engine ideas export CLI.")
    p.add_argument("--request", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--arm", choices=("full", "topic_only"), default=None)
    p.add_argument("--databases", default=None)
    p.add_argument("--workspace", type=Path, default=None)
    p.add_argument("--config-json", default=None)
    ns = p.parse_args(argv)
    req = json.loads(ns.request.read_text(encoding="utf-8"))
    arm = ns.arm or (str(req["arm"]).strip() if req.get("arm") else ("topic_only" if ns.request.name.startswith("topic-only") else "full"))
    rid = (str(req["request_id"]).strip() if req.get("request_id") else (ns.request.name[:-13] if ns.request.name.endswith(".request.json") else ns.request.stem)) or "request"
    dbs = [d.strip() for d in ns.databases.split(",") if d.strip()] if ns.databases else req.get("databases")
    cfg = EngineConfig.model_validate_json(ns.config_json) if ns.config_json else EngineConfig(engine="pi")
    args: dict[str, Any] = {"topic": req["topic"], "seed": int(req["seed"]), "arm": arm, "request_id": rid}
    if dbs is not None:
        args["databases"] = list(dbs)
    tmp = tempfile.TemporaryDirectory(prefix="pi_ideas_cli_") if ns.workspace is None else None
    try:
        ws = ns.workspace if ns.workspace is not None else Path(tmp.name)
        (ws / "results").mkdir(parents=True, exist_ok=True)
        ctx = ToolContext("ideas-cli", rid, ws, dict(source_overrides or {}), cfg, ws / "guard_log.jsonl")
        res = dispatch("pe_ideas_generate", args, ctx)
        if res.get("status") != "ok":
            print(json.dumps({"status": res.get("status"), "error_code": res.get("error_code"), "summary": res.get("summary")}), file=sys.stderr)
            return 1
        atomic_write(ns.out, (ws / res["data"]["evidence_path"]).read_text(encoding="utf-8"))
        return 0
    finally:
        if tmp is not None:
            tmp.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
