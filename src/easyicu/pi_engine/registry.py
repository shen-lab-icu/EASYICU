"""Discover PI research tools and guard every model-facing dispatch result."""

from __future__ import annotations

import json
from collections.abc import Mapping
from importlib import import_module
from typing import Any

from pydantic import ValidationError

from . import guard
from .config import validate_privacy
from .contracts import ENGINE_TOOL_PREFIX, EngineConfig, ToolContext, ToolResult, ToolSpec

_TOOL_MODULES = ("tools_data", "tools_methods", "tools_results", "validators", "sandbox")
# W2 extends the ResultsDocument validator provider and reuses its readers.
_TOOL_EXTENSIONS = {"pe_validators_flow": "validators_w2"}


def all_tools(config: EngineConfig) -> list[ToolSpec]:
    disabled_groups = set(config.disabled_tool_groups)
    if config.raw_tables_mode:
        disabled_groups.add("concepts")
    tools = {}
    modules = list(_TOOL_MODULES)
    for module_name in modules:
        qualified = f"{__package__}.{module_name}"
        try:
            module = import_module(qualified)
        except ModuleNotFoundError as exc:
            if exc.name != qualified:
                raise
            continue
        for spec in module.TOOLS:
            if not spec.name.startswith(ENGINE_TOOL_PREFIX) or spec.name in tools:
                raise ValueError("Invalid or duplicate PI engine tool registration.")
            tools[spec.name] = spec
            if (extension := _TOOL_EXTENSIONS.get(spec.name)) and extension not in disabled_groups:
                modules.append(extension)
    return [
        spec for spec in tools.values()
        if spec.group not in disabled_groups and spec.name not in config.disabled_tools
    ]


def catalog(config: EngineConfig) -> list[dict[str, Any]]:
    return [
        {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.params.model_json_schema(),
            "mutating": spec.mutating,
        }
        for spec in all_tools(config)
    ]


def _error(code: str, summary: str) -> ToolResult:
    return ToolResult(status="error", error_code=code, summary=summary)


def _run(spec: ToolSpec, args: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
    try:
        params = spec.params.model_validate(args)
    except ValidationError:
        return _error("pe_invalid_arguments", "Tool arguments did not match the parameter schema.")
    return spec.run(params, ctx)


def _guard_result(public: dict[str, Any], ctx: ToolContext, *, advisory: bool) -> tuple[dict[str, Any], str]:
    findings = public["data"].get("findings") if advisory and public["status"] == "ok" else None
    if not isinstance(findings, list) or not all(
        isinstance(item, dict) and item.keys() == {"severity", "code", "message", "fix_hint", "location"}
        and all(isinstance(value, str) for value in item.values())
        for item in findings
    ):
        return guard.guard_output(public, ctx)
    # Findings describe artifact locations. Guard their fields as metadata,
    # since a list of records without denominators is otherwise withheld.
    data = public["data"] | {"findings": {f"item_{i}": item for i, item in enumerate(findings)}}
    guarded, status = guard.guard_output(public | {"data": data}, ctx)
    if status in {"passed", "redacted"}:
        guarded["data"]["findings"] = list(guarded["data"]["findings"].values())
    return guarded, status


def dispatch(name: str, args: Mapping[str, Any], ctx: ToolContext) -> dict[str, Any]:
    """Run one available tool. Return only guarded, audited JSON."""
    tool = "unknown_tool"
    advisory = False
    try:
        validate_privacy(ctx.config)
        spec = next((item for item in all_tools(ctx.config) if item.name == name), None)
        if spec is None or ctx.config.engine != "pi":
            result = _error("pe_tool_unavailable", "This PI engine tool is unavailable.")
        else:
            tool = spec.name
            advisory = spec.group == "validators"
            result = _run(spec, args, ctx)
        public = result.model_dump(mode="json", exclude_none=True)
    except Exception:
        result = _error("pe_tool_failed", "The PI engine tool could not complete.")
        public = result.model_dump(mode="json")

    try:
        guarded, status = _guard_result(public, ctx, advisory=advisory)
        if status == "blocked":
            guarded = _error("pe_output_blocked", "The PI engine guard withheld this tool result.").model_dump()
        elif status not in ("passed", "redacted"):
            raise ValueError("Invalid PI engine guard status.")
        elif result.status == "error":
            guarded["status"] = "error"
        guarded["guard"] = status
        json.dumps(guarded, allow_nan=False)
    except Exception:
        status = "blocked"
        guarded = _error("pe_guard_failed", "The PI engine guard could not verify this output.").model_dump()
        guarded["guard"] = status

    try:
        guard.log_guard(ctx, tool, status, None)
    except Exception:
        return {
            **_error("pe_guard_log_failed", "The PI engine could not record the guard decision.").model_dump(),
            "guard": "blocked",
        }
    return guarded
