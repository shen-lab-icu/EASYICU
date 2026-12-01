"""Project readiness from the guarded tool receipts of a single Pi run."""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from easyicu.runtime.platform_compat import secure_directory_tree

from . import tools_results as tools
from .contracts import ToolContext
from .discovery_export import REFUSALS as _DISCOVERY_REFUSALS
from .guard import _unique_pairs
from .review_checkpoint import plan_authority_available

READINESS_FILE = "receipts/readiness.json"
_ANALYSIS = "pe_results_record"
_DEFINITIONS = "definition_integrity"
_MANUSCRIPT = "pe_results_write_manuscript"
_EXPORT = "pe_export_package"
_FREEZE = "pe_spec_freeze"
_WRITE_FAILED = "pe_readiness_receipt_failed"
_GATES = {
    _ANALYSIS: "analysis",
    "pe_validators_flow": "scientific_block",
    "pe_validators_definitions": _DEFINITIONS,
    "pe_numeric_audit_manuscript": "evidence_checks",
    _MANUSCRIPT: "manuscript",
    "pe_validators_privacy": "artifact_privacy",
    _EXPORT: "export_scan",
}
_EMPTY = dict.fromkeys(_GATES.values(), "pending")
_STATES = {"pending", "passed", "blocked", "refused"}
_MANUSCRIPT_GATES = ("scientific_block", "evidence_checks", "manuscript")
_AFTER_RENDER = ("manuscript", "evidence_checks", "artifact_privacy", "export_scan")
_ANALYSIS_WRITES = (
    _ANALYSIS,
    "pe_data_build_table",
    _FREEZE,
    "pe_sandbox_run_python",
)


def _matrix(observations: dict[str, str]) -> dict:
    gates = {
        key: "blocked" if value == "refused" else value
        for key, value in observations.items()
        if key != _DEFINITIONS
    }
    if observations[_DEFINITIONS] == "blocked" or "refused" in observations.values():
        gates["scientific_block"] = "blocked"
    blocking = next((key for key in _EMPTY if gates.get(key) == "blocked"), None)
    if blocking:
        status = "blocked"
    elif gates["analysis"] != "passed":
        status = "not_ready"
    elif any(gates[key] != "passed" for key in _MANUSCRIPT_GATES):
        status = "analysis_only"
    elif "pending" in gates.values():
        status = "manuscript_ready"
    else:
        status = "publication_ready"
    return {"status": status, "blocking_gate": blocking, "gates": gates}


def _load(root: Path) -> dict[str, str]:
    try:
        with tools._open_artifact(root, READINESS_FILE) as handle:
            raw = handle.read(4097)
        if len(raw) > 4096:
            return _EMPTY.copy()
        saved = json.loads(raw, object_pairs_hook=_unique_pairs)
        legacy = saved["gates"] | {_DEFINITIONS: "pending"}
        gates = saved.get("observations", legacy)
        if (
            isinstance(gates, dict)
            and gates.keys() == _EMPTY.keys()
            and set(gates.values()) <= _STATES
        ):
            return gates
    except (*tools._IO_ERRORS, ValueError, KeyError, TypeError, RecursionError):
        pass
    return _EMPTY.copy()


def is_public_readiness(raw: bytes | None) -> bool:
    """Accept only a complete matrix of fixed readiness states for download."""
    if raw is None or len(raw) > 4096:
        return False
    try:
        saved = json.loads(raw, object_pairs_hook=_unique_pairs)
        observations = saved["observations"]
        return (
            isinstance(observations, dict)
            and observations.keys() == _EMPTY.keys()
            and set(observations.values()) <= _STATES
            and saved == _matrix(observations) | {"observations": observations}
        )
    except (ValueError, KeyError, TypeError, RecursionError):
        return False


def _audit(data: dict, guard: str) -> str:
    findings = data.get("findings")
    if not isinstance(findings, list):
        return "pending"
    severities = [
        item.get("severity") if isinstance(item, dict) else None for item in findings
    ]
    if "error" in severities:
        return "blocked"
    if (
        guard == "passed"
        and not any(value != "warning" for value in severities)
        and data.get("more_findings") is False
        and "not_applicable" not in data
    ):
        return "passed"
    return "pending"


def _observed(name: str, result: dict, ctx: ToolContext) -> str:
    guard, data = result.get("guard"), result.get("data")
    code = result.get("error_code")
    if code == "pe_invalid_arguments":
        return "pending"
    if code in {"scientific_review_blocked", "scientific_review_unavailable"}:
        return "refused"
    if (
        guard == "blocked"
        or name == _EXPORT and code in _DISCOVERY_REFUSALS
        or code in ("disclosure_incomplete", "pdf_render_failed", "manuscript_render_failed")
    ):
        return "blocked"
    if result.get("status") != "ok" or not isinstance(data, dict):
        return "pending"
    if guard not in ("passed", "redacted"):
        return "pending"
    if name not in (_ANALYSIS, _MANUSCRIPT, _EXPORT):
        return _audit(data, guard)
    if name == _ANALYSIS:
        try:
            calls = tools.read_analysis(ctx).get("analyses", [])
            if not isinstance(calls, list) or any(
                not isinstance(call, dict) for call in calls
            ):
                raise ValueError("Invalid analysis-call journal.")
            coverage = tools._analysis_status(tools._read_results(ctx), ctx)
        except Exception:
            # Readiness projection must preserve the completed producer result.
            coverage = {"reason": "endpoint_records_unreadable"}
        if coverage.get("reason") == "endpoint_records_unreadable":
            data["readiness_note"] = coverage["reason"]
        if coverage.get("analysis_status") in {"completed", "completed_not_estimable"}:
            return "passed"
        return "pending"
    if name == _MANUSCRIPT and data.get("missing_primary_endpoints"):
        return "blocked"
    if name == _EXPORT and data.get("project_error_code") == "project_privacy_blocked":
        return "blocked"
    endpoints = data.get("endpoints")
    delivered = endpoints.get("delivered") if isinstance(endpoints, dict) else None
    complete = (
        data.get("analysis_status") == "completed"
        and isinstance(delivered, list)
        and bool(delivered)
        and all(isinstance(label, str) and label.strip() for label in delivered)
    )
    if name == _EXPORT and (guard != "passed" or "reason" in data or data.get("discovery")):
        return "pending"
    return "passed" if complete else "pending"


def record_readiness(
    name: str, ctx: ToolContext, dispatch: Callable[[], dict[str, Any]]
) -> dict[str, Any]:
    """Keep checks with the output they evaluated, including across retries."""
    gate = _GATES.get(name)
    changes_analysis = name in _ANALYSIS_WRITES or name.startswith("pe_methods_")
    if ctx.config.engine != "pi" or not (gate or changes_analysis):
        return dispatch()
    if name == _FREEZE and not plan_authority_available(ctx):
        return dispatch()

    with ExitStack() as stack:
        try:
            folder = stack.enter_context(
                secure_directory_tree(ctx.workspace, ("receipts",), create=True)
            )
            stack.enter_context(tools._workspace_lock(folder.path))
        except OSError:
            return tools._error(
                "pe_tool_failed", "The workspace receipt directory is unavailable."
            ).model_dump() | {"guard": "blocked"}
        prior = _load(ctx.workspace)
        reset = (
            _EMPTY if changes_analysis else _AFTER_RENDER if name == _MANUSCRIPT else ()
        )
        gates = prior | dict.fromkeys(reset, "pending")
        if prior != gates:
            try:
                _save(ctx.workspace, gates)
            except tools._IO_ERRORS:
                return tools._error(
                    _WRITE_FAILED, "Readiness could not be reset before dispatch."
                ).model_dump() | {
                    "guard": "blocked",
                    "data": {
                        "readiness_error": {
                            "code": _WRITE_FAILED,
                            "dispatch_ran": False,
                        }
                    },
                }
        result = dispatch()
        if gate:
            observed = _observed(name, result, ctx)
            if (
                observed != "pending"
                or gates[gate] not in {"blocked", "refused"}
                or name == _EXPORT
                and result.get("status") == "ok"
                and result.get("guard") == "passed"
                and result["data"].get("discovery")
            ):
                gates[gate] = observed
            try:
                _save(ctx.workspace, gates)
            except tools._IO_ERRORS:
                return result | {
                    "data": result["data"]
                    | {"readiness_error": {"code": _WRITE_FAILED, "dispatch_ran": True}}
                }
        if gate or prior != gates:
            result = result | {"files": [*result["files"], READINESS_FILE]}
        return result


def _save(root: Path, gates: dict[str, str]) -> None:
    matrix = _matrix(gates) | {"observations": gates}
    tools._write_artifact(root, READINESS_FILE, (json.dumps(matrix) + "\n").encode())
