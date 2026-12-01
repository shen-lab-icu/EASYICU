"""Tool registry and single-point guarded dispatch for pi_engine."""

from __future__ import annotations

import json
import logging
import re
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from contextvars import ContextVar
from fnmatch import fnmatchcase
from functools import lru_cache
from importlib import import_module
from threading import Lock
from typing import Any, Literal

from easyicu.runtime.platform_compat import SecureDirectory

import yaml
from pydantic import ValidationError
from pydantic.json_schema import GenerateJsonSchema

from . import config, guard
from .builder_definitions import _rule_family
from .contracts import (
    ENDPOINT_LABELS,
    ENGINE_TOOL_PREFIX,
    EngineConfig,
    ToolContext,
    ToolResult,
    ToolSpec,
)
from .errors import _VALIDATION_TYPES

_TOOL_MODULES = ("tools_data", "tools_methods", "tools_results", "validators", "sandbox", "tools_methods_w6", "tools_methods_w6_extended", "tools_w6_validation", "tools_w6_trial", "tools_replication", "ideas_signals", "tools_ideas", "discovery_safeguards", "methods_ext")
_TOOL_EXTENSIONS = {
    "pe_validators_flow": ("validators_w2", "validators_w2b"),  # W2/W2b extend the validator provider
}
PLAN_LOCK_FORWARD_ACTION = "restore_frozen_plan"

_MANUSCRIPT_ONLY = {
    "pe_numeric_audit_manuscript": True, "pe_validators_causal_language": True,
    "pe_validators_replication": True, "pe_validators_method_definitions": False,
    "pe_validators_calibration_direction": False, "pe_validators_sensitivity_counts": False,
    "pe_validators_manuscript_completeness": False, "pe_validators_reporting_checklist": False,
    "pe_validators_replication_claims": False,
}


def _manuscript_state(ctx: ToolContext, pdf: bool) -> Literal["present", "no_manuscript", "unreadable"]:
    try:
        with SecureDirectory(ctx.workspace) as workspace:
            try:
                workspace.stat("manuscript")
            except FileNotFoundError:
                workspace.assert_still_selected()
                return "no_manuscript"
            with SecureDirectory(ctx.workspace / "manuscript") as directory:
                for path in (("manuscript.md", "manuscript.pdf") if pdf else ("manuscript.md",)):
                    try:
                        directory.stat(path)
                    except FileNotFoundError:
                        continue
                    return "present"
                directory.assert_still_selected()
                workspace.assert_still_selected()
                return "no_manuscript"
    except OSError:
        return "unreadable"


_SCHEMA_BUDGET = 6_000
_SHALLOW_FIELD_HINT = "Engine checks; invalid_fields has error path."

# Tool modules skipped because a third-party dependency is missing: name -> module.
DISABLED_TOOL_MODULES: dict[str, str] = {}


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
            missing = exc.name or ""
            if missing != qualified and (not missing or missing.split(".")[0] == "easyicu"):
                raise
            if missing != qualified:
                # A third-party dependency of this tool module is absent: disable
                # these tools instead of failing the whole engine catalog.
                DISABLED_TOOL_MODULES[module_name] = missing
                logging.getLogger(__name__).warning(
                    "pi engine tools %s disabled: missing dependency %s", module_name, missing
                )
            continue
        for spec in module.TOOLS:
            if not spec.name.startswith(ENGINE_TOOL_PREFIX) or spec.name in tools:
                raise ValueError("Invalid or duplicate PI engine tool registration.")
            tools[spec.name] = spec
            modules.extend(extension for extension in _TOOL_EXTENSIONS.get(spec.name, ()) if extension not in disabled)
    return [s for s in tools.values() if s.group not in disabled and s.name not in config.disabled_tools]

def _schema_at(schema: dict, defs: dict, path: tuple = ()) -> Iterator[dict]:
    """Resolve Pydantic definitions and union branches at an argument path."""
    if ref := schema.get("$ref"):
        if (target := defs.get(ref.removeprefix("#/$defs/"))) is not None:
            yield from _schema_at(target, defs, path)
    elif choices := schema.get("anyOf") or schema.get("oneOf"):
        for choice in choices:
            # Pydantic sometimes adds a model name to a union error location.
            label = choice.get("$ref", "").removeprefix("#/$defs/")
            yield from _schema_at(
                choice, defs, path[1:] if label and path and path[0] == label else path
            )
    elif not path:
        yield schema
    else:
        part, *rest = path
        if isinstance(part, int):
            prefix = schema.get("prefixItems", ())
            child = prefix[part] if 0 <= part < len(prefix) else schema.get("items")
        else:
            child = schema.get("properties", {}).get(part)
        if isinstance(child, dict):
            yield from _schema_at(child, defs, tuple(rest))


class _CatalogSchema(GenerateJsonSchema):
    def field_title_should_be_set(self, schema) -> bool:
        return False


def _outline(schema: dict, defs: dict, depth: int = 0) -> dict | None:
    opts = list(_schema_at(schema, defs))
    live = [s for s in opts if s.get("type") != "null"]
    if len(live) != 1:
        return None
    leaf, null = live[0], len(live) < len(opts)
    out = None
    if leaf.get("type") == "object" and (req := leaf.get("required")):
        if depth or len(json.dumps(leaf)) <= 1_650:
            out = {"type": "object", "required": req}
            for k in req if depth < 2 else ():
                p = _outline(leaf["properties"][k], defs, depth + 1)
                if p and (len(p) > 1 or p.get("type") != "string"):
                    out.setdefault("properties", {})[k] = p
    elif not depth and isinstance(leaf.get("items"), dict):
        item = _outline(leaf["items"], defs, 1)
        out = {"type": "array", "items": item} if item and "required" in item else None
    elif depth and "enum" in leaf:
        return {"enum": [*leaf["enum"], None] if null else leaf["enum"]}
    elif depth:
        out = {k: leaf[k] for k in ("const", "pattern", "type") if k in leaf}
    if not out or (not depth and len(json.dumps(out)) > 550):
        return None
    if null and isinstance(out.get("type"), str):
        out["type"] = [out["type"], "null"]
    if not depth and (desc := schema.get("description")):
        out["description"] = desc
    return out


def _published_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    if (defs := parameters.get("$defs")) and len(json.dumps(parameters, separators=(",", ":"))) > _SCHEMA_BUDGET:
        for name, field in parameters.get("properties", {}).items():
            if '"$ref":' in json.dumps(field, separators=(",", ":")):
                if out := _outline(field, defs):
                    parameters["properties"][name] = out
                    continue
                types = list(dict.fromkeys(s.get("type") for s in _schema_at(field, defs)))
                descriptions = (field.get("description"), _SHALLOW_FIELD_HINT)
                shallow = {"description": "\n".join(filter(None, descriptions))}
                if types and None not in types:
                    shallow["type"] = types[0] if len(types) == 1 else types
                parameters["properties"][name] = shallow
        del parameters["$defs"]
    for schema in (parameters, *parameters.get("$defs", {}).values()):
        schema.pop("title", None)
    return parameters


def catalog(config: EngineConfig) -> list[dict[str, Any]]:
    rows = []
    for spec in all_tools(config):
        parameters = spec.params.model_json_schema(schema_generator=_CatalogSchema)
        properties = parameters.get("properties", {})
        if spec.name.startswith("pe_methods_") and spec.name != "pe_methods_ext":
            properties.update(dict.fromkeys(ENDPOINT_LABELS, {"type": "string"}))
        if spec.group == "methods" and "table_path" in properties and "safeguards" not in config.disabled_tool_groups:
            properties.update(idea_id={"type": "string", "description": "Idea name."},
                              spec_hash={"type": "string", "description": "pe_spec_freeze SHA-256."})
        published = _published_parameters(parameters)
        if spec.name == "pe_validators_manuscript_completeness":
            published["properties"]["plan"].pop("description", None)
        rows.append({"name": spec.name, "description": spec.description, "parameters": published, "mutating": spec.mutating})
    return rows

def _err(code: str, summary: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
    return ToolResult(status="error", error_code=code, summary=summary, data=data or {}).model_dump(mode="json")

def _plan_lock_error(exc: ValueError) -> dict[str, Any]:
    summary = f"{exc} Restore the original frozen plan or start a new run."
    return {**_err("plan_lock_mismatch", summary, {"forward_action": PLAN_LOCK_FORWARD_ACTION}), "guard": "blocked"}

def _invalid_fields(exc: ValidationError, schema: dict, *, indexed=False) -> list[str]:
    fields = []
    for error in exc.errors(include_url=False, include_input=False, include_context=False)[:10]:
        loc = error["loc"]
        while loc and not list(_schema_at(schema, schema.get("$defs", {}), loc)):
            loc = loc[:-1]
        path = ".".join(
            f"[{part if indexed else ''}]" if isinstance(part, int) else str(part)
            for part in loc
        ).replace(".[", "[")
        kind = error["type"]
        message = kind if kind in _VALIDATION_TYPES else "validation_error"
        if loc and loc[-1] == "id":
            fields.append(f"{path} ({message})")
            continue
        expected = []
        for option in _schema_at(schema, schema.get("$defs", {}), loc):
            types = option.get("type", "any value")
            expected.extend(types if isinstance(types, list) else [types])
        # Expectations come from the model schema, never from the rejected value.
        hint = " or ".join(dict.fromkeys(expected))[:130]
        if hint:
            message = f"Expected {hint}. {message}"
        fields.append(f"{path[:160] or 'arguments'}: {message}"[:300])
    return fields


def _guard_result(
    public: dict[str, Any],
    ctx: ToolContext,
    *,
    advisory: bool,
    tool_name: str | None = None,
    **options: Any,
) -> tuple[dict[str, Any], str]:
    data = public.get("data", {})
    status, key = public.get("status"), "findings"
    findings = data.get(key) if advisory and status == "ok" else None
    if not advisory and tool_name == "pe_export_package" and isinstance(data, dict):
        if status == "error" and public.get("error_code") == "disclosure_incomplete":
            findings = data.get(key) or None
        elif status == "ok" and "analysis_status" in data:
            key = "disclosure_findings"
            findings = data.get(key) or None
    keys = set("severity code message fix_hint location finding_class".split())
    if not isinstance(findings, list) or not all(
        isinstance(item, dict) and item.keys() == keys
        and (advisory or isinstance(item["finding_class"], str))
        and item["finding_class"] in {"integrity", "editorial"}
        and all(isinstance(value, str) for value in item.values())
        and (advisory or item["severity"] in ("error", "warning"))
        for item in findings
    ):
        return guard.guard_output(public, ctx, **options)
    data = public["data"] | {key: {f"item_{i}": item for i, item in enumerate(findings)}}
    guarded, status = guard.guard_output(public | {"data": data}, ctx, **options)
    if status in {"passed", "redacted"} and (advisory or key in guarded["data"]):
        rows = list(guarded["data"][key].values())
        guarded["data"][key] = rows
        if advisory and rows:
            guarded["data"]["finding_summary"] = {k: sum(i["finding_class"] == k for i in rows) for k in ("integrity", "editorial")}
    return guarded, status


_RUNNING_TOOL = ContextVar("running_tool", default=False)
_SKILL_LOCK = Lock()
_SKILL_USES = OrderedDict()


def _section_text(body):
    blocks = re.finditer(
        r"(?m)^ {0,3}(?P<fence>(?P<mark>[`~])(?P=mark){2,})[^\n]*\n"
        r"(?s:.*?)(?:^ {0,3}(?P=fence)(?P=mark)*[ \t]*$|\Z)"
        r"|^ {0,3}#{1,6}[ \t]+(?P<heading>.+)$",
        body,
    )
    headings = [match for match in blocks if match["heading"]]
    ends = [match.start() for match in headings[1:]] + [len(body)]
    return {
        match["heading"].strip(): body[match.end() : end].strip()
        for match, end in zip(headings, ends)
    }


@lru_cache
def _skill_metadata(paths):
    skills = []
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8-sig")
            match = re.match(r"(?ms)\A---[ \t]*\n(.*?)^---[ \t]*\n(.*)", text)
            front, body = match.groups()
            meta = yaml.safe_load(front)
            triggers = meta["triggers"]
            methods = triggers["methods"]
            for values in (triggers["tools"], triggers["families"], *methods.values()):
                if not isinstance(values, list) or set(map(type, values)) - {str}:
                    raise TypeError
            headings = _section_text(body)
            sections = {
                key: (title, headings[title] or title)
                for key, title in meta["sections"].items()
            }
            skills.append((path, triggers, sections))
        except Exception:
            logging.getLogger(__name__).warning("Skipping malformed skill %s", path.name)
    return skills


def _excerpt(text: str) -> str:
    prefix = text[:600]
    if len(text) <= 600 or text[600].isspace() or prefix[-1].isspace():
        return prefix.rstrip()
    return prefix.rsplit(maxsplit=1)[0]


def _skill_pointers(name: str, params: Any, ctx: ToolContext):
    columns = []
    if name == "pe_data_build_table":
        columns = params.concepts + params.outcome_columns()
    families = {_rule_family(column.key, for_skill=True) for column in columns}
    default = "windowed_default" if any(c.window is not None for c in columns) else None
    ranked, window = [], None
    disabled = ctx.config.disabled_skills
    method_name = name.removeprefix("pe_methods_")
    paths = config.skill_files(ctx.skills_dir, recursive=ctx.skills_dir is not None)
    for path, triggers, sections in _skill_metadata(tuple(paths)):
        if path.stem in disabled or path.name in disabled:
            continue
        globs = [pattern for pattern in triggers["tools"] if fnmatchcase(name, pattern)]
        prefixes = (re.split(r"[*?\[]", pattern, maxsplit=1)[0] for pattern in globs)
        specificity = max(map(len, prefixes), default=-1) + (name in globs)
        matched = families.intersection(triggers["families"])
        methods = triggers["methods"]
        method = next((key for key in methods if method_name in methods[key]), None)
        family_keys = (f"family_{family}" for family in sorted(matched))
        anchors = (name, *family_keys, method)
        anchor = next((key for key in anchors if key in sections), None)
        has_window = default is not None and default in sections
        if has_window:
            window = (path.stem, default, sections)
        if (globs or matched or method) and (anchor or not has_window):
            rank = (not (has_window and matched), -specificity, not matched, anchor is None)
            ranked.append((rank, path.stem, anchor, sections))
    selected = [entry[1:] for entry in sorted(ranked)[:2]]
    if window:
        selected = [*selected[:1], window]
    if not selected:
        return {}
    run = (ctx.workspace, ctx.run_id)
    uses = _SKILL_USES.setdefault(run, set())
    _SKILL_USES.move_to_end(run)
    if len(_SKILL_USES) > 64:
        _SKILL_USES.popitem(last=False)
    pointers = []
    for skill, anchor, sections in selected:
        pointer = {"skill": skill}
        if anchor:
            pointer["section"] = anchor
            heading, text = sections[anchor]
            use = (skill, heading)
            if use not in uses:
                pointer["excerpt"] = _excerpt(text)
                uses.add(use)
        pointers.append(pointer)
    return {"skills": pointers}


def dispatch(name: str, args: Mapping[str, Any], ctx: ToolContext) -> dict[str, Any]:
    from .review_checkpoint import active

    if _RUNNING_TOOL.get() and active.get() is not None:
        token = active.set(None)
        try:
            return dispatch(name, args, ctx)
        finally:
            active.reset(token)
    if not isinstance(args, Mapping):
        return _dispatch(name, args, ctx)
    method_tool = name.startswith("pe_methods_") and name != "pe_methods_ext"
    if method_tool and args.keys() & set(ENDPOINT_LABELS):
        from .receipts import endpoint_labels

        try:
            endpoint_labels(args)
        except ValidationError:
            names = {spec.name for spec in all_tools(ctx.config)}
            guard.log_guard(ctx, name if name in names else "unknown_tool", "blocked")
            return dict(_err("pe_invalid_arguments", "Invalid endpoint or variant label."), guard="blocked")
        args = {key: value for key, value in args.items() if key not in ENDPOINT_LABELS}
    model = args.get("model")
    tests_outcome = isinstance(model, Mapping) and any(role in model for role in ("outcome", "event", "event_time", "death_hours"))
    tracks_method = (method_tool and "methods" not in ctx.config.disabled_tool_groups
                     and ("idea_id" in args or "spec_hash" in args or tests_outcome))
    tracks_build = name == "pe_data_build_table" and "data" not in ctx.config.disabled_tool_groups
    if ctx.config.engine == "pi" and "safeguards" not in ctx.config.disabled_tool_groups and (tracks_build or tracks_method):
        safeguards = import_module(f"{__package__}.discovery_safeguards")
        try:
            return safeguards.observe(name, args, ctx, _dispatch)
        except safeguards.PlanLockIntegrityError as exc:
            return _plan_lock_error(exc)
        except (OSError, ValueError, KeyError):
            return {**_err("discovery_audit_failed", "Could not record the discovery audit."), "guard": "blocked"}
    return _dispatch(name, args, ctx)

def _dispatch(name: str, args: Mapping[str, Any], ctx: ToolContext, *, project=None) -> dict[str, Any]:
    from .review_checkpoint import PlanLockIntegrityError

    tool, is_err, advisory = "unknown_tool", True, False
    try:
        spec = next((s for s in all_tools(ctx.config) if s.name == name), None)
        if spec is None or ctx.config.engine != "pi":
            public = _err("pe_tool_unavailable", "This PI engine tool is unavailable.")
        else:
            tool, advisory = spec.name, spec.group in {"validators", "numeric_audit"} or name == "pe_validators_discovery"
            if spec.group == "methods":
                from .discovery_safeguards import assert_plan_lock_byte_identity
                from .restricted_clearance import method_clearance

                assert_plan_lock_byte_identity(ctx)
                if isinstance(args, Mapping) and "model" in args:
                    if (denied := method_clearance(ctx, args)) is not None:
                        public, verdict = guard.guard_output(denied.model_dump(mode="json"), ctx)
                        return public | {"guard": verdict}
            try:
                params = spec.params.model_validate(args, context={"min_cell": ctx.config.min_cell})
                pdf = _MANUSCRIPT_ONLY.get(name)
                absent = pdf is not None and _manuscript_state(ctx, pdf) == "no_manuscript"
                token = _RUNNING_TOOL.set(True)
                try:
                    res = spec.run(params, ctx)
                    if res.status == "ok" and name.startswith("pe_concepts_"):
                        mod = import_module(f"{__package__}.concept_projection")
                        res = mod.project_concept_result(name, params, ctx, res)
                except ValidationError:
                    res = ToolResult(
                        status="error", error_code="pe_invalid_arguments",
                        summary="Tool validation failed while processing the request.",
                        data={"error_class": "ValidationError"},
                    )
                finally:
                    _RUNNING_TOOL.reset(token)
                findings = res.data.get("findings")
                if (absent and _manuscript_state(ctx, pdf) == "no_manuscript" and res.status == "ok"
                    and isinstance(findings, list) and all(f.get("code") == "manuscript_missing" for f in findings)
                    and not res.data.get("more_findings") and set(res.data) <= {"findings", "more_findings"}):
                    res.summary = "Manuscript check not applicable."
                    res.data = {"not_applicable": "no_manuscript", "findings": [], "more_findings": False}
                    advisory = True
                is_err, public = res.status == "error", res.model_dump(mode="json", exclude_none=True)
            except ValidationError as exc:
                public = _err("pe_invalid_arguments", "Tool arguments did not match the parameter schema; see invalid_fields.",
                              {"invalid_fields": _invalid_fields(exc, spec.params.model_json_schema())})
    except PlanLockIntegrityError as exc:
        return _plan_lock_error(exc)
    except Exception:
        public = _err("pe_tool_failed", "The PI engine tool could not complete.")
    try:
        if public.get("error_code") == "plan_lock_authority_unavailable":
            return public | {"guard": "blocked"}
        grid = not is_err and res.data.get("cif", False)
        if project is not None:
            public = project(public)
        digest = None
        if tool == "pe_spec_freeze" and public.get("status") == "ok":
            # A host-generated spec digest is provenance metadata. Pass the remainder through the regular guard.
            digest = public["data"].pop("sha256")
            if not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError("Invalid discovery spec digest.")
        public |= {b"pi": ":"} if re.match("pe_(concepts_|data_outcomes)", tool) else {}
        options = {"cif_grid": grid} if tool == "pe_methods_competing_risks" else {}
        if tool == "pe_methods_ext" and not is_err and params.introspection:
            public["data"] = json.loads(json.dumps(res.metadata))
            public[b"pi"] = b"extension_catalog"
        guarded, status = _guard_result(
            public, ctx, advisory=advisory, tool_name=name, **options
        )
        if status == "blocked":
            code = guarded.get("error_code")
            if code == "sandbox_output_rejected":
                guarded["files"] = public.get("files", [])
            else:
                sandbox_block = code in guard._SANDBOX_BLOCKS
                files = guarded["files"] if sandbox_block else []
                code = code if sandbox_block else "privacy_blocked"
                guarded = _err(
                    code,
                    "The PI engine guard withheld this tool result.",
                    guarded["data"] if code == "sandbox_artifact_blocked" else None,
                )
                if code == "sandbox_artifact_blocked":
                    guarded["forward_action"] = "Use a supported format. Omit metadata."
                if files:
                    guarded["files"] = files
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
    if not (advisory or _RUNNING_TOOL.get()) and guarded.get("status") == "ok":
        try:
            with _SKILL_LOCK:
                guarded.update(_skill_pointers(name, params, ctx))
        except Exception:
            logging.getLogger(__name__).warning("Could not resolve skill pointers")
    return guarded
