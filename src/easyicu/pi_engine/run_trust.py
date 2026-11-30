"""Read-only live trust state (sandbox, spec digest, meter) for a pi run."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import sys
from collections.abc import Mapping
from pathlib import Path

from . import sandbox as pi_sandbox
from .guard import safe_file_part

_MAX = 4 << 20
_HEX = re.compile(r"^[0-9a-f]{64}$")
_HELD = {"number_unbound", "replication_evidence_missing", "evidence_missing"}
_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
_JERR = (AttributeError, UnicodeDecodeError, ValueError, TypeError, RecursionError)
_KEYS = ("local_compute", "network_off_during_analysis", "read_only_data")


def _read(ws: Path, rel: str) -> bytes | None:
    cur = ws
    try:
        for p in rel.split("/"):
            if not p or p in {".", ".."} or "\\" in p or (cur := cur / p).is_symlink():
                return None
        with os.fdopen(os.open(cur, _FLAGS), "rb") as fh:
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > _MAX:
                return None
            data = fh.read(_MAX + 1)
        return data if len(data) <= _MAX else None
    except OSError:
        return None


def _num(val, integer: bool = False):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if integer:
        return val if type(val) is int and val >= 0 else None
    n = float(val)
    return round(n, 8) if math.isfinite(n) and n >= 0 else None


def _sandbox(ws: Path | None, rec: Mapping) -> dict:
    out = dict.fromkeys(_KEYS)
    cfg = rec.get("engine_config")
    cfg = cfg if isinstance(cfg, Mapping) else rec.get("config")
    if ws is None or not isinstance(cfg, Mapping) or cfg.get("engine", "pi") != "pi":
        return out
    off = rec.get("local_compute") is False or rec.get("remote_compute") is True
    out["local_compute"] = not off and Path(sys.executable).is_file()
    g, t = cfg.get("disabled_tool_groups") or (), cfg.get("disabled_tools") or ()
    if not isinstance(g, (list, tuple)) or not isinstance(t, (list, tuple)):
        return out
    if "sandbox" in g or "pe_sandbox_run_python" in t:
        return {**out, "network_off_during_analysis": False, "read_only_data": False}
    tables = ws / "tables"
    argv = pi_sandbox._command(ws, tables, None, ws / "code/.probe", ws / "code/a.py")
    if not argv or not os.access(str(argv[0]), os.X_OK):
        return out
    ro = {argv[i + 2] for i in range(len(argv) - 2) if argv[i] == "--ro-bind"}
    rw = {argv[i + 2] for i in range(len(argv) - 2) if argv[i] == "--bind"}
    net = "--unshare-all" in argv and "--share-net" not in argv
    t_ok = tables.is_dir() and not tables.is_symlink()
    out["network_off_during_analysis"] = net
    out["read_only_data"] = str(tables) in ro and str(tables) not in rw and t_ok
    return out


def read_run_trust(run_dir: Path | None, receipt: Mapping | None = None) -> dict:
    try:
        ok = isinstance(run_dir, Path) and not run_dir.is_symlink() and run_dir.is_dir()
        ws = run_dir.resolve() if ok else None
    except (OSError, ValueError):
        ws = None
    rec = receipt if isinstance(receipt, Mapping) else {}
    sha = None
    if ws and os.path.lexists(ws / "receipts/discovery.jsonl"):
        try:
            lines = _read(ws, "receipts/discovery.jsonl").decode().splitlines()
            fs = [json.loads(s) for s in lines if s.strip()]
            fs = [r for r in fs if isinstance(r, dict) and r.get("event") == "freeze"]
            cand = fs[-1].get("sha256") if fs else None
            if isinstance(cand, str) and _HEX.fullmatch(cand):
                sha, idea = cand, fs[-1].get("idea_id")
                rel = f"results/specs/{idea}.json"
                if isinstance(idea, str) and safe_file_part(idea):
                    if os.path.lexists(ws / rel):
                        raw = _read(ws, rel)
                        if raw is None or hashlib.sha256(raw).hexdigest() != sha:
                            sha = None
        except _JERR:
            sha = None
    elif isinstance(s := rec.get("spec_sha256"), str) and _HEX.fullmatch(s):
        sha = s
    doc = None
    for rel in ("receipts/meter.json", "meter.json", "receipts/provider_budget.json"):
        if ws and os.path.lexists(ws / rel):
            try:
                doc = json.loads(_read(ws, rel).decode())
            except _JERR:
                doc = False
            doc = doc if isinstance(doc, dict) else False
            break
    if doc is None:
        doc = rec.get("meter")
        doc = doc if isinstance(doc, Mapping) else rec.get("usage")
    usage = None
    if isinstance(doc, Mapping):
        u = doc.get("usage") if isinstance(doc.get("usage"), Mapping) else {}
        c = _num(doc["calls"] if "calls" in doc else u.get("calls"), True)
        t = _num(u["total_tokens"] if "total_tokens" in u else doc.get("tokens"), True)
        if t is None:
            a, b = _num(u.get("input_tokens"), True), _num(u.get("output_tokens"), True)
            t = int(a) + int(b) if a is not None and b is not None else None
        cost = _num(doc.get("estimated_cost_usd"))
        for v in (doc.get("cost_usd"), u.get("estimated_cost_usd"), u.get("cost_usd")):
            cost = _num(v) if cost is None else cost
        if c is not None or t is not None or cost is not None:
            usage = {"calls": c, "tokens": t, "cost_usd": cost}
    fs = rec.get("validator_findings")
    held = len(rec["withheld"]) if isinstance(rec.get("withheld"), list) else 0
    if isinstance(fs, list):
        held += sum(1 for x in fs if isinstance(x, Mapping) and x.get("code") in _HELD)
    chips = {**_sandbox(ws, rec), "spec_sha256": sha}
    return {"chips": chips, "usage": usage, "held_back_count": held}


def attach_run_trust(run_dir: Path, receipt: Mapping) -> dict:
    return {**receipt, "trust": read_run_trust(run_dir, receipt)}
