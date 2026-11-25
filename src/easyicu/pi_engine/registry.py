"""Tool registry and single-point guarded dispatch for pi_engine."""
from __future__ import annotations
import json
from collections.abc import Mapping
from importlib import import_module
from typing import Any
from pydantic import ValidationError
from . import guard
from .contracts import ENGINE_TOOL_PREFIX, EngineConfig, ToolContext, ToolResult, ToolSpec

_TOOL_MODULES = ("tools_data", "tools_methods", "tools_results", "validators", "sandbox")

def all_tools(config: EngineConfig) -> list[ToolSpec]:
    disabled = set(config.disabled_tool_groups) | ({"concepts"} if config.raw_tables_mode else set())
    tools: dict[str, ToolSpec] = {}
    for module_name in _TOOL_MODULES:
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
    return [s for s in tools.values() if s.group not in disabled and s.name not in config.disabled_tools]

def catalog(config: EngineConfig) -> list[dict[str, Any]]:
    return [{"name": s.name, "description": s.description, "parameters": s.params.model_json_schema(), "mutating": s.mutating} for s in all_tools(config)]

def _err(code: str, summary: str) -> dict[str, Any]:
    return ToolResult(status="error", error_code=code, summary=summary).model_dump(mode="json")

def dispatch(name: str, args: Mapping[str, Any], ctx: ToolContext) -> dict[str, Any]:
    tool, is_err = "unknown_tool", True
    try:
        spec = next((s for s in all_tools(ctx.config) if s.name == name), None)
        if spec is None or ctx.config.engine != "pi":
            public = _err("pe_tool_unavailable", "This PI engine tool is unavailable.")
        else:
            tool = spec.name
            try:
                res = spec.run(spec.params.model_validate(args), ctx)
                is_err, public = res.status == "error", res.model_dump(mode="json", exclude_none=True)
            except ValidationError:
                public = _err("pe_invalid_arguments", "Tool arguments did not match the parameter schema.")
    except Exception:
        public = _err("pe_tool_failed", "The PI engine tool could not complete.")
    try:
        guarded, status = guard.guard_output(public, ctx)
        if status == "blocked":
            guarded = _err("pe_output_blocked", "The PI engine guard withheld this tool result.")
        elif status not in ("passed", "redacted"):
            raise ValueError("Invalid PI engine guard status.")
        elif is_err:
            guarded["status"] = "error"
        guarded["guard"] = status
        json.dumps(guarded, allow_nan=False)
    except Exception:
        status, guarded = "blocked", {**_err("pe_guard_failed", "The PI engine guard could not verify this output."), "guard": "blocked"}
    try:
        guard.log_guard(ctx, tool, status, None)
    except Exception:
        return {**_err("pe_guard_log_failed", "The PI engine could not record the guard decision."), "guard": "blocked"}
    return guarded
