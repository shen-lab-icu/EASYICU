"""Tool registry and single-point guarded dispatch for pi_engine."""
from __future__ import annotations
import json
import re
from collections.abc import Mapping
from importlib import import_module
from typing import Any
from pydantic import ValidationError
from . import guard
from .contracts import ENGINE_TOOL_PREFIX, EngineConfig, ToolContext, ToolResult, ToolSpec

_TOOL_MODULES = ("tools_data", "tools_methods", "tools_results", "validators", "sandbox", "tools_methods_w6", "tools_methods_w6_extended", "tools_w6_validation", "tools_w6_trial", "tools_replication", "ideas_signals", "tools_ideas", "discovery_safeguards")
_TOOL_EXTENSIONS = {
    "pe_validators_flow": ("validators_w2", "validators_w2b"),  # W2/W2b extend the validator provider
}

def all_tools(config: EngineConfig) -> list[ToolSpec]:
    disabled = set(config.disabled_tool_groups) | ({"concepts"} if config.raw_tables_mode else set())
    tools: dict[str, ToolSpec] = {}
    modules = list(_TOOL_MODULES)
    for module_name in modules:
        if module_name == "discovery_safeguards" and "pe_data_build_table" not in tools:
            continue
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
            modules.extend(extension for extension in _TOOL_EXTENSIONS.get(spec.name, ()) if extension not in disabled)
    return [s for s in tools.values() if s.group not in disabled and s.name not in config.disabled_tools]

def catalog(config: EngineConfig) -> list[dict[str, Any]]:
    rows = []
    for spec in all_tools(config):
        parameters = spec.params.model_json_schema()
        properties = parameters.get("properties", {})
        if spec.group == "methods" and "table_path" in properties and "safeguards" not in config.disabled_tool_groups:
            properties.update(idea_id={"type": "string", "description": "Discovery idea name."},
                              spec_hash={"type": "string", "description": "SHA-256 returned by pe_spec_freeze."})
        rows.append({"name": spec.name, "description": spec.description, "parameters": parameters, "mutating": spec.mutating})
    return rows

def _err(code: str, summary: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
    return ToolResult(status="error", error_code=code, summary=summary, data=data or {}).model_dump(mode="json")

def _invalid_fields(exc: ValidationError) -> list[str]:
    # Paths and the schema's own messages tell the model what is valid; input values are never echoed.
    return [
        ".".join("[]" if isinstance(part, int) else str(part) for part in e["loc"]).replace(".[]", "[]") + ": " + e["msg"][:160]
        for e in exc.errors(include_url=False, include_input=False, include_context=False)[:8]
    ]

def _guard_result(public: dict[str, Any], ctx: ToolContext, *, advisory: bool) -> tuple[dict[str, Any], str]:
    findings = public.get("data", {}).get("findings") if advisory and public.get("status") == "ok" else None
    if not isinstance(findings, list) or not all(
        isinstance(item, dict) and item.keys() == {"severity", "code", "message", "fix_hint", "location"}
        and all(isinstance(value, str) for value in item.values()) for item in findings
    ):
        return guard.guard_output(public, ctx)
    # Findings describe artifact locations: guard their fields as metadata, since a list of
    # records without denominators is otherwise withheld.
    data = public["data"] | {"findings": {f"item_{i}": item for i, item in enumerate(findings)}}
    guarded, status = guard.guard_output(public | {"data": data}, ctx)
    if status in {"passed", "redacted"}:
        guarded["data"]["findings"] = list(guarded["data"]["findings"].values())
    return guarded, status

def dispatch(name: str, args: Mapping[str, Any], ctx: ToolContext) -> dict[str, Any]:
    if not isinstance(args, Mapping):
        return _dispatch(name, args, ctx)
    model = args.get("model")
    tests_outcome = isinstance(model, Mapping) and any(role in model for role in ("outcome", "event", "event_time"))
    tracks_method = (name.startswith("pe_methods_") and "methods" not in ctx.config.disabled_tool_groups
                     and ("idea_id" in args or "spec_hash" in args or tests_outcome))
    tracks_build = name == "pe_data_build_table" and "data" not in ctx.config.disabled_tool_groups
    if ctx.config.engine == "pi" and "safeguards" not in ctx.config.disabled_tool_groups and (tracks_build or tracks_method):
        observer = import_module(f"{__package__}.discovery_safeguards").observe
        invoked = False

        def run(*args, **kwargs):
            nonlocal invoked
            invoked = True
            return _dispatch(*args, **kwargs)

        try:
            return observer(name, args, ctx, run)
        except (OSError, ValueError, KeyError):
            if not invoked:
                _dispatch(name, {key: value for key, value in args.items() if key not in {"idea_id", "spec_hash"}}, ctx)
            return {**_err("discovery_audit_failed", "Could not record the discovery audit."), "guard": "blocked"}
    return _dispatch(name, args, ctx)

def _dispatch(name: str, args: Mapping[str, Any], ctx: ToolContext, *, project=None) -> dict[str, Any]:
    tool, is_err, advisory = "unknown_tool", True, False
    try:
        spec = next((s for s in all_tools(ctx.config) if s.name == name), None)
        if spec is None or ctx.config.engine != "pi":
            public = _err("pe_tool_unavailable", "This PI engine tool is unavailable.")
        else:
            tool, advisory = spec.name, spec.group == "validators" or name == "pe_validators_discovery"
            try:
                res = spec.run(spec.params.model_validate(args), ctx)
                is_err, public = res.status == "error", res.model_dump(mode="json", exclude_none=True)
            except ValidationError as exc:
                public = _err("pe_invalid_arguments", "Tool arguments did not match the parameter schema; see invalid_fields.",
                              {"invalid_fields": _invalid_fields(exc)})
    except Exception:
        public = _err("pe_tool_failed", "The PI engine tool could not complete.")
    try:
        if project is not None:
            public = project(public)
        digest = None
        if tool == "pe_spec_freeze" and public.get("status") == "ok":
            # A host-generated spec digest is provenance metadata. Pass the remainder through the regular guard.
            digest = public["data"].pop("sha256")
            if not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError("Invalid discovery spec digest.")
        guarded, status = _guard_result(public, ctx, advisory=advisory)
        if status == "blocked":
            code = guarded.get("error_code")
            if code != "sandbox_output_rejected":
                code = "pe_output_blocked" if code in guard._SANDBOX_BLOCKS else "privacy_blocked"
                guarded = _err(code, "The PI engine guard withheld this tool result.")
        elif status not in ("passed", "redacted"):
            raise ValueError("Invalid PI engine guard status.")
        elif is_err:
            guarded["status"] = "error"
        elif digest is not None:
            guarded["data"]["sha256"] = digest
        guarded["guard"] = status
        json.dumps(guarded, allow_nan=False)
    except Exception:
        status, guarded = "blocked", {**_err("pe_guard_failed", "The PI engine guard could not verify this output."), "guard": "blocked"}
    try:
        guard.log_guard(ctx, tool, status, None)
    except Exception:
        return {**_err("pe_guard_log_failed", "The PI engine could not record the guard decision."), "guard": "blocked"}
    return guarded
