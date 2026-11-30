"""Summarize leakage findings from a run's analysis scripts."""

import re
from contextlib import suppress
from itertools import islice

from .leakage_scan import scan_analysis_code

_MAX_SCRIPT_BYTES = 256 * 1024
_DISCLOSURE = "advisory screen; does not guarantee absence of leakage"


def _analysis_paths(code_dir, calls):
    if code_dir.is_symlink() or not code_dir.is_dir():
        return
    yield "code/analysis.py"
    if any(call.get("tool") == "pe_sandbox_run_python" for call in calls):
        for entry in code_dir.iterdir():
            if re.fullmatch(r"sandbox-[0-9a-f]{32}", entry.name):
                yield f"code/{entry.name}/analysis.py"


def leakage_advisory_message(ctx, document, journal, open_artifact) -> str | None:
    try:
        calls = (journal or {}).get("analyses") or ()
        outcomes = [
            definition.key.removeprefix("custom:")
            for definition in getattr(document, "definitions", ())
            if definition.role == "outcome"
        ]
        codes = set()
        paths = _analysis_paths(ctx.workspace / "code", calls)
        for path in islice(paths, 64):
            with suppress(Exception):
                with open_artifact(ctx.workspace, path) as handle:
                    source = handle.read(_MAX_SCRIPT_BYTES + 1)
                if len(source) <= _MAX_SCRIPT_BYTES:
                    text = source.decode()
                    findings = scan_analysis_code(text, outcome_columns=outcomes)
                    codes.update(finding.code for finding in findings)
        labels = " / ".join(sorted(codes))
        return f"Potential leakage ({labels}) - {_DISCLOSURE}." if labels else None
    except Exception:
        return None
