"""Summarize leakage findings from a run's analysis scripts."""

import ast
import re

from .leakage_scan import scan_analysis_code

_MAX_SCRIPT_BYTES = 256 * 1024
_DISCLOSURE = "advisory screen; does not guarantee absence of leakage"
_SCRIPT = re.compile(r"code/sandbox-[0-9a-f]{32}/analysis\.py")


def _analysis_paths(calls):
    for call in calls:
        if isinstance(call, dict) and call.get("tool") == "pe_sandbox_run_python":
            path = call.get("sandbox_script")
            yield path if isinstance(path, str) and _SCRIPT.fullmatch(path) else None


def leakage_advisory_message(ctx, document, journal, open_artifact) -> str | None:
    try:
        calls = (journal or {}).get("analyses") or ()
        outcomes = [
            definition.key.removeprefix("custom:")
            for definition in getattr(document, "definitions", ())
            if definition.role == "outcome"
        ]
        codes = set()
        paths = list(_analysis_paths(calls))
        scanned, skipped = 0, ["unattributed"] * paths.count(None)
        for path in dict.fromkeys(filter(None, paths)):
            try:
                with open_artifact(ctx.workspace, path) as handle:
                    source = handle.read(_MAX_SCRIPT_BYTES + 1)
                if len(source) <= _MAX_SCRIPT_BYTES:
                    text = source.decode()
                    ast.parse(text)
                    findings = scan_analysis_code(text, outcome_columns=outcomes)
                    codes.update(finding.code for finding in findings)
                    scanned += 1
                else:
                    skipped.append("oversized")
            except UnicodeDecodeError:
                skipped.append("invalid_utf8")
            except SyntaxError:
                skipped.append("syntax_error")
            except Exception:
                skipped.append("artifact_unavailable")
        if not scanned and not skipped:
            return None
        labels = " / ".join(sorted(codes))
        findings = f"Potential leakage ({labels}) - " if labels else "Leakage screen - "
        reason = (
            f" (unscannable: {' / '.join(sorted(set(skipped)))})" if skipped else ""
        )
        return f"{findings}{_DISCLOSURE}. scanned {scanned} / skipped {len(skipped)}{reason}."
    except Exception:
        return None
