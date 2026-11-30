"""Advisory analysis-code leakage screen (never blocks)."""

import os
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path

from .leakage_scan import scan_analysis_code
from .tools_results import _open_artifact

_PHRASE = "advisory screen; does not guarantee absence of leakage"


def leakage_advisory_message(ctx, doc=None, journal=None):
    try:
        if not (ws := os.fsdecode(ctx.workspace)).strip():
            return None
        root, codes, seen = Path(ws), set(), 0
        if (code_dir := root / "code").is_symlink() or not code_dir.is_dir():
            return None
        j, defs, outs = journal if isinstance(journal, Mapping) else {}, [], []
        for d in getattr(doc, "definitions", ()) or ():
            if isinstance(k := getattr(d, "key", None), str) and hasattr(d, "role"):
                defs.append(dict(role=d.role, key=k, column=k.removeprefix("custom:")))
        for b in j.get("builder_definitions") or ():
            defs.extend(b.get("definitions") or () if isinstance(b, Mapping) else ())
        for c in (x for x in j.get("analyses") or () if isinstance(x, Mapping)):
            a = c.get("effective_arguments") or c.get("arguments")
            if isinstance(a, Mapping) and isinstance(m := a.get("model"), Mapping):
                outs.extend((m.get("outcome"), m.get("event")))
        spec, scan = {"definitions": defs, "outcomes": outs}, scan_analysis_code
        for folder, dirs, files in os.walk(code_dir, followlinks=False):
            dirs[:] = [d for d in sorted(dirs) if d[0] != "."]
            for name in sorted(f for f in files if f[0] != "." and f.endswith(".py")):
                rel = Path(folder, name).relative_to(root).as_posix()
                if seen >= 64 or rel == "code/pe_tool_replay.py":
                    continue
                with suppress(Exception):
                    with _open_artifact(root, rel) as fh:
                        buf = fh.read(262_145)
                    if len(buf) <= 262_144:
                        seen += 1
                        codes |= {f.code for f in scan(buf.decode(), spec=spec)}
        msg = f"Potential leakage ({' / '.join(sorted(codes))}) - {_PHRASE}."
        return msg if codes else None
    except Exception:
        return None
