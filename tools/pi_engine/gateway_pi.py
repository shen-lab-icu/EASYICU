"""Unix-socket gateway for engine=pi: direct registry dispatch + host-side openai-codex/relay."""
from __future__ import annotations
from base64 import b64encode
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from contextvars import ContextVar
from functools import cached_property, lru_cache
import http.client
from http.server import BaseHTTPRequestHandler
import importlib
import json
import re
import os
from pathlib import Path
from socketserver import ThreadingMixIn, UnixStreamServer
import subprocess
from threading import Lock
from typing import Any
from unicodedata import category
from urllib.parse import unquote, urlsplit
from jsonschema import Draft202012Validator
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.guard import _reject_constant, _safe_files, _unique_pairs
from easyicu.pi_engine.registry import catalog
from easyicu.pi_engine.scope_gate import scope_refusal
from provider_budget import BudgetContinuation, ProviderBudget, ProviderBudgetStop, ProviderUsage
from sandbox_pi import TOOLS_DIR
from stub_model_pi import build_rounds, fixture

DEFAULT_MODEL, MAX_REQUEST = "gpt-6-luna", 4 * 1024 * 1024
_CALL_ORDER: ContextVar[int | None] = ContextVar("pi_call_order", default=None)
BudgetStopHandler = Callable[[ProviderBudgetStop], BudgetContinuation | None]


def strict_json(payload: bytes | str) -> Any:
    text = payload.decode("utf-8") if isinstance(payload, bytes) else payload
    return json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)


REPLAY_TEMPLATE = '''"""Replay recorded PI tools with an optional workspace and source path."""

import json
from typing import Any

from easyicu.pi_engine.flow_projection import flow_with_denominators

{projection}
import math
import sys
from itertools import zip_longest
from pathlib import Path

from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.receipts import dispatch_recorded
from easyicu.pi_engine.tools_replication import bind_demo_source, diff_definitions
from easyicu.pi_engine.tools_results import _EXPORT_RESULTS, _open_artifact
from easyicu.pi_engine.validators import _finite_float
from easyicu.pi_engine.workspace import atomic_write

CALLS = json.loads({calls!r})
SOURCE = json.loads({source!r})
TOLERANCE = 1e-8


def estimate_deviation(before, after):
    recorded, replayed = before.get("estimate"), after.get("estimate")
    difference = abs(recorded - replayed) if None not in (recorded, replayed) else None
    fields = (("label", None), ("measure", None), ("supported", True))
    same_metadata = all(before.get(key, default) == after.get(key, default) for key, default in fields)
    passed = bool(before and after) and same_metadata and all(
        left == right if left is None or right is None
        else math.isclose(left, right, rel_tol=TOLERANCE, abs_tol=TOLERANCE)
        for key in ("estimate", "ci_low", "ci_high", "p_value")
        for left, right in [(before.get(key), after.get(key))]
    )
    return {{
        "recorded": recorded,
        "replayed": replayed,
        "abs_diff": difference,
        "rel_diff": difference / abs(recorded) if difference is not None and recorded else None,
        "tolerance": TOLERANCE,
        "passed": passed,
    }}


def remap_arguments(value, refs):
    if isinstance(value, dict):
        return {{key: remap_arguments(item, refs) for key, item in value.items()}}
    if isinstance(value, list):
        return [remap_arguments(item, refs) for item in value]
    return refs.get(value, value) if isinstance(value, str) else value


def main(workspace, source_path=None):
    root = Path(workspace)
    if source_path is None and SOURCE.get("format") == "parquet":
        source = bind_demo_source(SOURCE["database"], archive_sha256={archive})
        if source is None:
            sys.exit("Verified parquet source unavailable")
    else:
        staged = root.parent / "data" / {raw_directory}
        source = dict(SOURCE, path=source_path or str(staged))
    ctx = ToolContext(
        session_id="replay", run_id="replay", workspace=root, source=source,
        config=EngineConfig(engine="pi"), guard_log=root / "guard_log.jsonl",
        literature_packet=root.parent / "docs/literature",
    )
    deviations = {{}}
    refs: dict[str, str] = {{}}
    rows = []
    for call in CALLS:
        tool = call["tool"]
        if tool.startswith("pe_sandbox_"):
            script = globals().get("_SANDBOX_SCRIPTS", {{}}).get(call.get("order"))
            row = {{"tool": tool, "replayed_in": "section2", "script": script, "passed": bool(script)}}
            if not script:
                row["error"] = "sandbox_script_missing"
            rows.append(row)
            continue
        try:
            result = dispatch_recorded(tool, remap_arguments(call["arguments"], refs), ctx)
        except Exception as error:
            result = {{"status": "error", "error_code": type(error).__name__}}
        print(
            tool, result.get("status"), result.get("error_code") or result.get("summary", ""),
            flush=True,
        )
        if result.get("status") != "ok":
            error = result.get("error_code")
            code = (
                error if isinstance(error, str) and error.isidentifier() and len(error) < 80
                else "ToolError"
            )
            rows.append({{"tool": tool, "passed": False, "error": code}})
            continue
        previous = len(deviations)
        call_refs = {{}}
        if "estimates" in call:
            actual = (result.get("data") or {{}}).get("estimates", [])
            for before, after in zip_longest(call["estimates"], actual, fillvalue={{}}):
                estimate_id = (before or after)["id"]
                key = estimate_id if estimate_id not in deviations else f"{{estimate_id}}#{{len(deviations) + 1}}"
                deviations[key] = estimate_deviation(before, after)
                if (
                deviations[key]["passed"]
                and isinstance(before.get("id"), str)
                and isinstance(after.get("id"), str)
                and before["id"]
                and after["id"]
            ):
                    call_refs[before["id"]] = after["id"]
        passed = all(row["passed"] for row in list(deviations.values())[previous:])
        if passed:
            refs.update(call_refs)
        row = {{"tool": tool, "passed": passed}}
        if not passed:
            row["error"] = "replay_estimate_mismatch"
        if "definition_digests" in call and (mismatched := sorted({{r[:-9] for rs in diff_definitions(call["definition_digests"], result.get("data")).values() for r in rs}})):
            row.update(passed=False, error="replay_definition_mismatch", mismatched_fields=mismatched)
        rows.append(row)
    summary = {{
        "n_compared": len(deviations),
        "n_failed": sum(not row["passed"] for row in deviations.values()),
        "ref_remaps": len(refs),
    }}
    report = {{
        "schema_version": 1, "estimates": deviations, "summary": summary, "calls": rows
    }}
    atomic_write(root / "results/replay_deviation.json", json.dumps(report, indent=2, allow_nan=False) + "\\n")
    if not globals().get("_REPLAY_COMBINED") or any(not row["passed"] for row in rows):
        _finish_replay(root, refs)
    return refs


def _finish_replay(root, refs):
    report_path = root / "results/replay_deviation.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    row = next((row for row in report["calls"] if not row["passed"]), None)
    if row is None:
        try:
            if not (root / "results/result_tables.json").exists() and not (root / "results/result_tables.json").is_symlink(): return
            raw = (root / "results/result_tables.json").read_text(encoding="utf-8")
            document = json.loads(raw, parse_float=_finite_float, parse_constant=_finite_float)
            recorded_ids = {{live: recorded for recorded, live in refs.items()}}
            for estimate in document.get("estimates", []):
                if isinstance(estimate, dict) and isinstance(estimate_id := estimate.get("id"), str):
                    estimate["id"] = recorded_ids.get(estimate_id, estimate_id)
            projected = project_results_document(document)
            if any(call["tool"] == "pe_export_package" for call in report["calls"]):
                # Headline aggregates come from export arguments, outside the raw results.
                with _open_artifact(root, _EXPORT_RESULTS) as handle:
                    exported = json.load(handle, parse_float=_finite_float, parse_constant=_finite_float)
                headline_sections = ("exposure_summaries", "outcomes")
                projected.update({{key: exported[key] for key in headline_sections}})
                headline_prefixes = tuple(section + "." for section in headline_sections)
                for key, reason in exported.get("missing_reasons", {{}}).items():
                    if key.startswith(headline_prefixes):
                        projected["missing_reasons"][key] = reason
            payload = json.dumps(projected, indent=2, allow_nan=False)
            atomic_write(root / _EXPORT_RESULTS, payload + "\\n")
            return
        except Exception as error:
            row = {{"tool": "project_results_document", "passed": False, "error": type(error).__name__}}
            report["calls"].append(row)
            atomic_write(report_path, json.dumps(report, indent=2, allow_nan=False) + "\\n")
    reason = row["error"]
    sys.exit(f'{{row["tool"]}}: {{"replay estimate mismatch" if reason == "replay_estimate_mismatch" else reason}}' + (f" ({{', '.join(row['mismatched_fields'])}})" if row.get("mismatched_fields") else ""))


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args and Path(__file__).parent.name == "deliverables":
        args = [Path(__file__).resolve().parents[1]]
    if len(args) not in (1, 2):
        sys.exit("Usage: analysis.py [workspace [source_path]]")
    try:
        replay_refs = main(*args)
    except Exception as error:
        sys.exit(f"Replay failed: {{type(error).__name__}}")
'''
def bound_source(run: Path, stage: Mapping[str, Any]) -> dict[str, str]:
    """Bind the product's verified demo cache when the staged archive is that release, else the staged raw files."""
    from easyicu.pi_engine.tools_replication import bind_demo_source

    database = stage.get("library_database", stage.get("db", "miiv"))
    if (digest := stage.get("archive_sha256")) and (source := bind_demo_source(database, archive_sha256=digest)):
        return source
    metadata = {"binding": "synthetic" if stage.get("source_version") == "synthetic" else "public_demo", "release": stage.get("source_version"), "source_id": stage.get("source_id")} if stage.get("source_id") or stage.get("source_version") else {}
    return {"database": database, "path": str(run / "data" / stage["raw_directory"]), "format": "csv.gz", **{k: v for k, v in metadata.items() if v}}


def project_tools(request: dict[str, Any], allowed_names: set[str], *, allow_subset: bool = False) -> set[str] | None:
    kept = [t for t in request.get("tools", []) if isinstance(t, dict) and t.get("type") == "function" and t.get("name") in allowed_names]
    if request.get("tools"):
        request["tools"] = kept
    sel = {t["name"] for t in kept}
    return sel if ((bool(sel) and sel <= allowed_names) if allow_subset else sel == allowed_names) else None


def approved_item(item: Any, selected: set[str]) -> bool:
    if not isinstance(item, Mapping):
        return False
    kind = item.get("type")
    return (item.get("name") in selected and not item.get("namespace")) if kind == "function_call" else kind in {"message", "reasoning"}


class PiGateway(ThreadingMixIn, UnixStreamServer):
    daemon_threads = True

    def __init__(self, endpoint: str, *, run: Path, stage: dict[str, Any], config: EngineConfig, allowed_tools: set[str], model: str, stub: bool, relay: str | None, api_key: str | None, proxy_env: Mapping[str, str] | None, node_bin: Path | None, pi_modules: Path | None, event_sink, guard_sink, events_cls, utc_now_fn, source_override: dict[str, str] | None = None, skills_dir: Path | None = None, on_budget_stop: BudgetStopHandler | None = None) -> None:
        self.run, self.stage, self.stub = run.resolve(), stage, stub
        # PI figure publication cannot yet supply checkpoint and audit authority.
        self.config = config.model_copy(update={"allow_external_figure_upload": False})
        self.source_override, self.skills_dir = source_override, skills_dir
        self.allowed_tools, self.model, self.api_key, self.node_bin, self.pi_modules = set(allowed_tools), model, api_key, node_bin, pi_modules
        self.relay = urlsplit(relay) if relay else None
        if self.relay and (self.relay.scheme not in {"http", "https"} or not self.relay.hostname or self.relay.username or self.relay.query or self.relay.fragment or not self.relay.path.rstrip("/").endswith("/v1")):
            raise ValueError("invalid relay URL")
        self.proxy_env, self.event_sink, self.guard_sink = dict(proxy_env or {}), event_sink, guard_sink
        self.events, self.utc_now, self.trace, self.lock = events_cls(), utc_now_fn, [], Lock()
        self.calls, self.model_requests, self.failure = 0, 0, None
        self.provider = "stub" if stub else ("relay" if self.relay else "openai-codex")
        self.budget = ProviderBudget(self.provider, model)
        self.on_budget_stop = on_budget_stop
        self.sent_system_turns: dict[int, tuple[str | None, int | None]] = {}
        self.tool_call_counts, self.guard_status_counts, self.stub_rounds = Counter(), Counter(), build_rounds(self.allowed_tools)
        super().__init__(str(endpoint), _PiGatewayHandler)

    def continue_with_higher_budget(self, action: BudgetContinuation) -> bool:
        """Apply the offered action from the host while this gateway is alive."""
        with self.lock:
            return self.budget.continue_with_higher_budget(action)

    def stamp(self, kind: str, event: str | None = None, call: int | None = None) -> None:
        self.trace.append({"timestamp": self.utc_now(), "type": kind, "payload": {**({} if event is None else {"type": event}), **({} if call is None else {"call_id": call})}})

    def audit(self, handle, event: dict[str, Any]) -> None:
        handle.write(json.dumps(event, ensure_ascii=True) + "\n")
        handle.flush()

    def dispatch_tool(self, name: Any, arguments: Any) -> dict[str, Any]:
        if not isinstance(name, str) or name not in self.allowed_tools or not isinstance(arguments, dict):
            return {"status": "error", "error_code": "invalid_tool_request", "summary": "Tool rejected by allowlist.", "data": {}, "files": [], "guard": "blocked"}
        receipts = importlib.import_module("easyicu.pi_engine.receipts")
        packet = self.run / "docs/literature"
        ctx = ToolContext(session_id=f"pi-{self.run.name}", run_id=self.run.name, workspace=self.run / "work",
                          source=self.source, config=self.config, guard_log=self.run / "work/guard_log.jsonl",
                          literature_packet=packet if packet.is_dir() and not packet.is_symlink() else None,
                          skills_dir=getattr(self, "skills_dir", None), private_dir=self.run / "private", review_mode="off",
                          pubmed_egress=self.config.literature_strategy == "pubmed" and not getattr(self, "stub", True),
                          proxy_env=getattr(self, "proxy_env", None))
        try:
            result = receipts.dispatch_recorded(name, arguments, ctx)
            if not isinstance(result, dict):
                raise TypeError("non_dict_tool_result")
            call = {"tool": name, "arguments": arguments}
            if (order := _CALL_ORDER.get()) is not None:
                call["order"] = order
            if result.get("status") == "ok":
                if name == "pe_spec_freeze":
                    declared = self.stage.get("library_database", self.stage.get("db"))
                    if declared or self.source_override is not None:
                        source = sorted(
                            (k, v) for k, v in ctx.source.items() if k != "path"
                        )
                        result["data"]["plan_binding"] = [ctx.run_id, source]
                if name.startswith("pe_methods_") and (
                    estimates := result.get("data", {}).get("estimates")
                ):
                    call["estimates"] = estimates
                elif name == "pe_data_build_table":
                    from easyicu.pi_engine.tools_replication import definition_digests
                    if digests := definition_digests(result.get("data")):
                        call["definition_digests"] = digests
                self.call_log.append(call)
            else:  # Keep what the agent saw for diagnosis; the replay stays success-only.
                self.failed_calls.append({**call, **{k: result.get(k) for k in ("error_code", "summary", "guard", "data")}})
            return result
        except Exception:
            return {"status": "error", "error_code": "pe_tool_failed", "summary": "Tool dispatch failed.", "data": {}, "files": [], "guard": "blocked"}

    @cached_property
    def source(self) -> dict[str, str]:
        override = getattr(self, "source_override", None)
        return bound_source(self.run, self.stage) if override is None else override

    @cached_property
    def call_log(self) -> list[dict[str, Any]]:
        return []

    @cached_property
    def failed_calls(self) -> list[dict[str, Any]]:
        return []

    def write_failed_calls(self, path: Path) -> None:
        """Write refused or failed pe_* calls (arguments plus the guarded result) outside the agent workspace."""
        if self.failed_calls:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            path.write_text(json.dumps(self.failed_calls, indent=1, ensure_ascii=True, default=str) + "\n", encoding="utf-8")
            path.chmod(0o600)

    def write_replay(self, path: Path) -> None:
        from inspect import getsource
        from deliverables_bridge import REQUIRED_S2432_SECTIONS, project_results_document
        from easyicu.pi_engine.review_checkpoint import replay_approval_reference
        if not self.call_log:
            return
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        stage = getattr(self, "stage", {})
        template = REPLAY_TEMPLATE
        if (approval := replay_approval_reference(getattr(self, "run", None))) is not None:
            # Splice the preflight after source binding and before replay can dispatch.
            anchor = "    deviations = {{}}\n"
            setup, calls = template.split(anchor, 1)
            setup = setup.replace("Verified parquet source unavailable", "pi_run_input_mismatch")
            template = setup + (
                "    from easyicu.pi_engine.review_checkpoint import verify_replay_approval\n"
                f"    verify_replay_approval(__file__, {approval!r}, ctx, {{raw_directory}}, SOURCE, {{archive}})\n"
            ) + anchor + calls
        path.write_text(
            template.format(
                projection=f"REQUIRED_S2432_SECTIONS = {REQUIRED_S2432_SECTIONS!r}\n" + getsource(project_results_document),
            calls=json.dumps(self.call_log, indent=1, ensure_ascii=True),
                source=json.dumps(
                    {k: v for k, v in self.source.items() if k != "path"}
                ),
                raw_directory=repr(stage.get("raw_directory", "")),
                archive=repr(stage.get("archive_sha256")),
            ),
            encoding="utf-8",
        )

    def consume(self, event: dict[str, Any], reserved: int) -> bool:
        if event.get("type") not in {"response.completed", "response.incomplete"}:
            return True
        resp = event.get("response")
        if not isinstance(resp, dict) or resp.get("model") != self.model:
            self.failure = "resolved_model_mismatch"
            return False
        if not isinstance(raw := resp.get("usage"), dict):
            self.failure = "provider_usage_missing"
            return False
        try:
            components = ProviderUsage.from_response(raw, explicit=self.provider == "openai-codex")
            details = raw.get("output_tokens_details", {})
            reasoning = details.get("reasoning_tokens", 0) if isinstance(details, dict) else None
            if type(reasoning) is not int or not 0 <= reasoning <= components.output_tokens:
                raise ValueError("invalid reasoning token count")
        except ValueError:
            self.failure = "provider_usage_invalid"
            return False
        usage = {"input_tokens": raw["input_tokens"], "output_tokens": components.output_tokens, "cached_input_tokens": components.cache_read_tokens, "reasoning_output_tokens": reasoning}
        within_reservation = self.budget.settle(reserved, components)
        self.events.consume(json.dumps({"type": "provider.receipt", "model": self.model}))
        self.events.consume(json.dumps({"type": "turn.completed", "usage": usage}))
        if not within_reservation:
            self.failure = "provider_usage_exceeded_reservation"
        self.stamp("token_usage_record")
        self.audit(self.event_sink, {"type": "model.turn", "timestamp": self.utc_now(), "provider": self.provider, "model": self.model, "usage": usage | components._asdict()})
        return within_reservation


_LOGGED_ARGUMENT_TOOLS = ("pe_data_build_table", "pe_concepts_get", "pe_methods_")
_SAFE_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_.:/-]{0,63}\Z")


def typed_failure_arguments(name: str, args: Any) -> Any:
    """Structural projection of a failed data/method call: identifier-like keys, numbers and flags only.

    Sandbox code, free text and anything that is not a short letter-led token is dropped, never logged.
    """
    if not isinstance(name, str) or not name.startswith(_LOGGED_ARGUMENT_TOOLS):
        return None

    def project(value: Any, depth: int = 0) -> Any:
        if depth > 6:
            return None
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, (int, float)):
            return value
        if isinstance(value, str):
            return value if _SAFE_TOKEN.fullmatch(value) else "<text>"
        if isinstance(value, list):
            return [project(item, depth + 1) for item in value[:32]]
        if isinstance(value, dict):
            return {key: project(item, depth + 1) for key, item in list(value.items())[:32]
                    if isinstance(key, str) and _SAFE_TOKEN.fullmatch(key)}
        return None

    return project(args)


_REQUEST_SPEC = json.loads("""{"additionalProperties": false, "properties": {
    "model instructions service_tier prompt_cache_key prompt_cache_retention": {"type": "string"},
    "stream store": {"type": "boolean"},
    "temperature": {"type": "number", "minimum": 0, "maximum": 2},
    "top_p": {"type": "number", "minimum": 0, "maximum": 1},
    "max_output_tokens": {"type": ["integer", "null"], "minimum": 1, "maximum": 2147483647},
    "include": {"type": "array", "maxItems": 8, "items": {"type": "string"}},
    "reasoning": {"type": "object", "propertyNames": {"enum": ["effort", "summary"]}, "additionalProperties": {"type": "string"}},
    "prompt_cache_options": {"type": "object", "propertyNames": {"enum": ["mode", "ttl"]}, "additionalProperties": {"type": "string"}},
    "tool_choice": {"type": ["string", "object"], "properties": {"type": {"const": "function"}, "name": {"type": "string"}}, "additionalProperties": false},
    "tools": {"type": "array", "maxItems": 128, "items": {"type": "object", "additionalProperties": false, "properties": {
      "type": {"const": "function"}, "name": {"type": "string"}, "description": {"type": "string"},
      "strict": {"type": "boolean"}, "parameters": {"type": "object"}
    }, "anyOf": [{"properties": {"parameters": {"$ref": "#/$defs/text_schema"}}}, {"required": ["name"], "$ref": "#/$defs/published"}]}}
  }, "$defs": {"text_schema": {"type": "object", "maxProperties": 32, "additionalProperties": false, "properties": {
      "properties $defs": {"type": "object", "maxProperties": 128, "additionalProperties": {"$ref": "#/$defs/text_schema"}},
      "items propertyNames additionalProperties": {"anyOf": [{"type": "boolean"}, {"$ref": "#/$defs/text_schema"}]},
      "anyOf prefixItems allOf oneOf": {"type": "array", "maxItems": 32, "items": {"$ref": "#/$defs/text_schema"}},
      "$ref title description pattern format": {"type": "string"},
      "type required enum": {"anyOf": [{"type": "string"}, {"type": "array", "maxItems": 128, "items": {"type": "string"}}]},
      "default const": {"type": ["string", "boolean", "null"]}
  }}}}""")
for _shape in (_REQUEST_SPEC, _REQUEST_SPEC["$defs"]["text_schema"]):
    _shape["properties"] = {
        key: rule for keys, rule in _shape["properties"].items() for key in keys.split()
    }


@lru_cache(maxsize=8)
def _provider_options(config: EngineConfig | None) -> Draft202012Validator:
    published = [
        {"properties": {key: {"const": tool[key]} for key in ("name", "parameters")}}
        for tool in (catalog(config) if config is not None else [])
    ]
    definitions = _REQUEST_SPEC["$defs"].copy()
    definitions["published"] = {"anyOf": published} if published else False
    return Draft202012Validator(_REQUEST_SPEC | {"$defs": definitions})


_TYPE_KEYS = "type mime mimetype mime_type media_type content_type contenttype".split()
_MIME = r"(?:application|audio|example|font|haptics|image|message|model|multipart|text|video|x-[\w-]{1,125})/[\w!#$%&'*+.^`|~-]{1,127}"
_B64 = r"[A-Za-z0-9+/_-]"
_DATA_SCHEME = r"(?:[dｄ]|\\u00[46]4)(?:[aаａ]|\\u00[46]1)(?:[tｔ]|\\u00[57]4)(?:[aаａ]|\\u00[46]1)(?::|\\u003a)"
_MEDIA_URI = re.compile(
    rf"""(?ai)(?<![^\W_]){_DATA_SCHEME}(?: *(?:,|; *(?:base64\b|[\w-]+ *[=;,]))|{_MIME} *[;,]"""
    rf"""| +{_MIME} *(?:;[^,]*)?(?:; *base64 *,|, *(?:<|{_B64}{{2,}}={{1,2}}(?!{_B64})|(?:{_B64}{{4}})+(?=$|["']))))"""
    r"""|https?://[^\s"'<>]+\.(?:png|jpe?g|gif|svg)(?![\w./-])"""
)
# Keep a separator in prose that uses a media-type-shaped label before a summary.
_URI_COLON_CONTROLS = re.compile(
    rf"(?ai)(?:(?<![^\W_])(?!(?<=[a-z] ){_DATA_SCHEME}[\t\n\r\f\v]+{_MIME} *, +"
    rf"(?:n=\d+(?:\.|\s|$)|[a-z]+(?: +[a-z]+)*[.!?]))({_DATA_SCHEME})|:)[\t\n\r\f\v]+"
)
_URI_CONTROLS = dict.fromkeys(c for c in range(0x110000) if category(chr(c)) == "Cf")
_URI_CONTROLS.update(dict.fromkeys(b"\t\n\r\f\v"))
_SIGNATURES = b"""\x89PNG\r\n\x1a\n|\xff\xd8\xff|GIF8|%PDF|BM|RIFF|PK\x03\x04|\x1f\x8b|\x1f\x8b\x08|II*|MM*|\
\x00\x00\x01\x00|ID3|OggS|fLaC|\x00asm|7z\xbc\xaf\x27\x1c|Rar!|<svg|<?xml|ftyp|PAR1|SQLite format 3"""
_HEX_SIGNATURES = "|".join(sig.hex() for sig in _SIGNATURES.split(b"|"))
_HEX_PREFIX = re.compile(rf"(?ai)(?:[a-f0-9]{{2}}){{0,3}}(?:{_HEX_SIGNATURES})")


def _signature_forms(signatures, offsets):
    for sig in signatures.split(b"|"):
        for pad in offsets:
            first, stop = pad * 8 // 6, ((pad + len(sig)) * 8 + 5) // 6
            octets = (bytes([n]) for n in range(256))
            columns = zip(*(b64encode(o * pad + sig + o)[first:stop] for o in octets))
            form = "][".join(re.escape(bytes(sorted(set(c))).decode()) for c in columns)
            start = rf"^{_B64}{{{first}}}" if sig == b"\x1f\x8b" else ""
            yield rf"(?<={_B64}{{5}})[{form}]" if sig == b"ftyp" else f"{start}[{form}]"


_MAGIC = "|".join(_signature_forms(_SIGNATURES, range(3)))
_WRAPPED_BLOB = re.compile(rf"(?:{_MAGIC}){_B64}{{64}}")
_SHORT_SIGNATURES = b"%PDF-|<svg|RIFF|GIF8|<?xml|\xff\xd8\xff|\x89PNG|\x1f\x8b\x08|PK\x03\x04|PAR1|SQLite format 3|BM"
_SHORT_MAGIC = "|".join(
    rf"{_B64}{{{pad * 8 // 6}}}(?:{'|'.join(_signature_forms(_SHORT_SIGNATURES, (pad,)))})"
    for pad in range(3)
)
_SHORT_BLOB = re.compile(
    rf"(?<!{_B64})(?:{_SHORT_MAGIC}){_B64}{{18,}}(?!{_B64})"
    rf"|(?m:^(?:{_B64}{{60,76}}(?:\r?\n| +)){{2}}{_B64}{{60,76}}(?:={{1,2}})?(?=\s|$))"
)
_MEDIA_TYPE = re.compile(
    r"(?<![^\W_])(?:image|file|audio|video|document|attachment|binary|base64|screenshot|blob|media|pdf|computer_call_output)(?![^\W_])"
)
_INPUT_FIELDS = {
    "message": "content role id status phase",
    "function_call": "arguments call_id id name status",
    "function_call_output": "output call_id id status",
}
_PART_FIELDS = dict.fromkeys(("input_text", "output_text"), "text annotations")


def _joined_text(value, fields=None):
    if isinstance(value, dict):
        value = [v for k, v in value.items() if fields is None or k in fields]
    if isinstance(value, list):
        return "".join(_joined_text(item, fields) for item in value)
    return value if isinstance(value, str) else ""


def _has_encoded_media(value: str) -> bool:
    decoded = unquote(unquote(unquote(value)))
    if re.search(r":[\t\n\r\f\v]", decoded):
        decoded = _URI_COLON_CONTROLS.sub(lambda match: match[1] or ": ", decoded)
    clean = decoded.translate(_URI_CONTROLS)
    if _MEDIA_URI.search(clean):
        return True
    wrapped = "".join(clean.split()).replace("-", "+").replace("_", "/")
    runs = re.findall(rf"{_B64}+", wrapped)
    return any(_WRAPPED_BLOB.search(run) for run in runs if len(run) >= 67)


def _has_binary_input(value: Any, key="", schema=False, depth=0) -> bool:
    if depth > 24 or isinstance(value, (list, dict)) and len(value) > 512:
        return True
    depth += 1
    if isinstance(value, dict):
        if key == "artifact" and value.get("type") == "file" and len(value) == 2:
            name = value.get("name")
            return _has_binary_input(name) or not _safe_files([name])
        for name, item in value.items():
            if name == "files" and _safe_files(item):
                name = ""  # Still inspect the path strings for encoded content.
            if name == "type" and not schema:
                if not isinstance(item, str):
                    return True
            deny = schema and _has_binary_input(name)
            if name == "files" or deny or _has_binary_input(item, name, schema, depth):
                return True
    elif isinstance(value, list):
        return any(_has_binary_input(item, key, schema, depth) for item in value)
    elif isinstance(value, str):
        if key.lower() in _TYPE_KEYS and (
            _MEDIA_TYPE.search(value.lower()) or re.fullmatch(_MIME, value, re.A | re.I)
        ):
            return True
        hex_runs = re.findall(r"[a-fA-F0-9]{32,}", value)
        if any(len(run) > 272 or _HEX_PREFIX.match(run) for run in hex_runs):
            return True
        if _has_encoded_media(value) or _SHORT_BLOB.search(value):
            return True
        if value.lstrip().startswith(("{", "[", '"')):
            with suppress(json.JSONDecodeError):
                # Embedded prose can quote nonfinite values. Reject duplicate
                # keys so a later field cannot hide media in an earlier field.
                decoded = json.loads(value, object_pairs_hook=_unique_pairs)
                deny = _has_binary_input(decoded, key, depth=depth)
                return deny or _has_encoded_media(_joined_text(decoded))
        for pattern in (r'"([^"]*)"', rf"{_B64}{{24,}}"):
            if _has_encoded_media("".join(re.findall(pattern, value))):
                return True
        return any(
            not re.fullmatch(r"[0-9a-fA-F]+|-+|_+", token.group())
            for token in re.finditer(rf"{_B64}{{256,}}", value)
        )
    return False


def _text_item(item: Any, shapes=_INPUT_FIELDS) -> bool:
    kind = str(item.get("type", next(iter(shapes)))) if isinstance(item, dict) else ""
    if kind not in shapes or item.get("annotations", []) != []:
        return False
    field, *extra = shapes[kind].split()
    meta = [item[k] for k in item.keys() - {"type", field, "annotations"}]
    ok = all(isinstance(v, str) for v in meta) and not _has_binary_input(meta)
    if item.keys() - {*extra, "type", field} or not ok:
        return False
    if isinstance(value := item.get(field), list) and field == "content":
        if len(value) > 128:
            return False
        return all(_text_item(part, _PART_FIELDS) for part in value)
    return isinstance(value, str) and not _has_binary_input(value)


class _PiGatewayHandler(BaseHTTPRequestHandler):
    server: PiGateway

    def log_message(self, *_: Any) -> None:
        pass

    def _send(self, status: int, mime: str, payload: bytes | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Connection", "close")
        self.end_headers()
        if payload is not None:
            self.wfile.write(payload)

    def _stream_sse(self, lines: Iterable[bytes], selected: set[str]) -> None:
        self._send(200, "text/event-stream")
        for line in lines:
            if not self._observe(line, selected):
                break
            self.wfile.write(line)
            self.wfile.flush()

    def do_POST(self) -> None:
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_REQUEST:
                raise ValueError("invalid body size")
            req = strict_json(self.rfile.read(size))
            if self.path == "/tool":
                self._handle_tool(req)
            elif self.path == "/v1/responses":
                self._handle_model(req)
            else:
                self._send(404, "application/json", b"{}")
        except (OSError, TypeError, ValueError, RecursionError, http.client.HTTPException):
            try:
                self._send(400, "application/json", b'{"error":"bridge_request_failed"}')
            except OSError:
                pass

    def _handle_tool(self, request: Any) -> None:
        gw = self.server
        name, args = (request.get("name"), request.get("arguments", {})) if isinstance(request, dict) else ("unknown", {})
        with gw.lock:
            gw.calls += 1
            call_id = gw.calls
            gw.stamp("response_item", "function_call", call_id)
        order = _CALL_ORDER.set(call_id)
        try:
            decision = gw.dispatch_tool(name, args)
        finally:
            _CALL_ORDER.reset(order)
        guard_status = str(decision.get("guard") or ("passed" if decision.get("status") == "ok" else "blocked"))
        tool_label = name if isinstance(name, str) else "unknown"
        with gw.lock:
            gw.stamp("response_item", "function_call_output", call_id)
            gw.tool_call_counts[tool_label] += 1
            gw.guard_status_counts[guard_status] += 1
            rec = {"tool": tool_label, "status": decision.get("status", "error"), "guard": guard_status, "error_code": decision.get("error_code")}
            # The decision is already guarded model-visible output: keep its feedback for failed calls so a
            # run can be diagnosed from the run directory.
            detail = {"summary": decision.get("summary"), "data": decision.get("data")} if rec["status"] == "error" else {}
            if rec["status"] == "error" and (arguments := typed_failure_arguments(tool_label, args)) is not None:
                detail["arguments"] = arguments
            if tool_label == "pe_sandbox_run_python" and decision.get("files"):
                detail["sandbox_script"] = decision["files"][0]
            gw.audit(gw.guard_sink, rec | detail | {"order": call_id})
            gw.audit(gw.event_sink, {"type": "tool.call", "timestamp": gw.utc_now(), **rec})
        self._send(200, "application/json", json.dumps(decision, ensure_ascii=True).encode("utf-8"))

    def _handle_model(self, request: Any) -> None:
        gw = self.server
        if not isinstance(request, dict) or request.get("model") != gw.model or request.get("stream") is not True:
            self._send(400, "application/json", b'{"error":"invalid_model_request"}')
            return
        msgs = [{"content": x}] if isinstance(x := request.get("input", []), str) else x
        valid = isinstance(msgs, list) and len(msgs) <= 512
        valid = valid and all(map(_text_item, msgs))
        rest = {k: v for k, v in request.items() if k not in {"input", "metadata"}}
        if valid:
            options = [v for k, v in rest.items() if k != "instructions"]
            text = [request.get("instructions"), msgs, options]
            payload = _joined_text(text, {"content", "text", "arguments", "output"})
            valid = not any(map(_has_encoded_media, {_joined_text(text), payload}))
        valid &= request.get("metadata", {}) in ({}, {"content_type": "text/plain"})
        valid &= type(rest.get("max_output_tokens")) in (int, type(None))
        valid = valid and not _has_binary_input(rest, schema=True)
        config = gw.config if rest.get("tools") else None
        if not valid or not _provider_options(config).is_valid(rest):
            self._send(400, "application/json", b'{"error":"binary_input_refused"}')
            return
        model_tools = (gw.allowed_tools | {"subagent"}) if gw.config.subagents else gw.allowed_tools
        if (selected := project_tools(request, model_tools, allow_subset=gw.config.subagents)) is None:
            gw.failure = "unexpected_tool_surface"
            gw.audit(gw.event_sink, {"type": "unexpected_tool_surface", "timestamp": gw.utc_now()})
            self._send(400, "application/json", b'{"error":"unexpected_tool_surface"}')
            return
        users = [m for m in msgs if "content" in m and m.get("role") in (None, "user")]
        if not getattr(gw, "scope_checked", False):  # first delivery needs a user prompt
            prompt = _joined_text(users[-1], {"content", "text"}) if users else ""
            if refusal := scope_refusal(prompt, followup=len(users) > 1):
                gw.failure, gw.scope_refusal = "scope_refused", refusal
                event = dict(refusal, type="scope.refused", timestamp=gw.utc_now())
                gw.audit(gw.event_sink, event)
                body = json.dumps(dict(refusal, error="scope_refused")).encode()
                self._send(400, "application/json", body)
                return
            gw.scope_checked = True
        output = request.get("max_output_tokens")
        if output is None:
            output = 16_384
        if type(output) is not int or output <= 0:
            raise ValueError("invalid max_output_tokens")
        output = request["max_output_tokens"] = max(16, min(output, 16_384))
        payload = json.dumps(request, ensure_ascii=False).encode("utf-8")
        frames = len(msgs) + len(selected) + sum(
            len(content) for item in msgs if isinstance(content := item.get("content"), list)
        )
        for can_offer in (True, False):
            with gw.lock:
                self.reserved = gw.budget.reserve(payload, output, frames=frames)
                if self.reserved:
                    index = gw.model_requests
                    gw.model_requests += 1
                    break
                stop = gw.budget.stop
            assert stop is not None
            if can_offer and (notify := getattr(gw, "on_budget_stop", None)):
                if (action := notify(stop)) is not None:
                    gw.continue_with_higher_budget(action)
                continue
            error = {"code": stop["reason_code"], "type": "insufficient_quota", "message": stop["message"]["en"]}
            self._send(429, "application/json", json.dumps({"error": error, "stop": stop}).encode())
            return
        try:
            self._forward_model(request, payload, selected, index)
        finally:
            # Unverified requests keep their upfront charge but cannot settle later.
            self.reserved = 0

    def _forward_model(self, request: dict[str, Any], payload: bytes, selected: set[str], index: int) -> None:
        gw = self.server
        if gw.stub:
            outputs = [i.get("output") for i in request.get("input", []) if isinstance(i, dict) and i.get("type") == "function_call_output"]
            if index > 0 and (index > len(gw.stub_rounds) or not outputs or not any(k in json.dumps(outputs[-1]) for k in ("status", "guard"))):
                gw.failure = "stub_guard_evidence_missing"
                self._send(400, "application/json", b'{"error":"stub_guard_evidence_missing"}')
                return
            try:
                metadata = subprocess.check_output([str(gw.node_bin or ""), str(TOOLS_DIR / "codex_bridge_request.mjs"), "--system-metadata"], input=json.dumps(request).encode(), stderr=subprocess.DEVNULL, timeout=30)
                sent_system = tuple(json.loads(metadata))
            except (OSError, ValueError, subprocess.SubprocessError):
                sent_system = (None, None)
            with gw.lock:
                gw.sent_system_turns[index] = sent_system
            self._stream_sse((ln for chunk in fixture(index, gw.stub_rounds, gw.model) for ln in chunk.splitlines(keepends=True)), selected)
        elif gw.relay is not None:
            self._forward_relay(payload, selected)
        else:
            self._forward_codex(payload, selected, index)

    def _observe(self, line: bytes, selected: set[str]) -> bool:
        if not line.startswith(b"data: "):
            return True
        try:
            event = strict_json(line[6:])
        except (ValueError, UnicodeError):
            return True
        if not isinstance(event, dict):
            return True
        kind = event.get("type")
        response = event.get("response")
        items = [event.get("item")] if kind in {"response.output_item.added", "response.output_item.done"} else (response.get("output", []) if isinstance(response, dict) and kind in {"response.completed", "response.incomplete"} else [])
        if not isinstance(items, list) or any(not approved_item(item, selected) for item in items):
            self.server.failure = "unexpected_provider_tool_call"
            return False
        with self.server.lock:
            if self.reserved and kind in {"response.completed", "response.incomplete"}:
                reserved, self.reserved = self.reserved, 0
                return self.server.consume(event, reserved)
        return True

    def _forward_codex(self, payload: bytes, selected: set[str], index: int) -> None:
        gw = self.server
        env = {**os.environ, **gw.proxy_env, "PI_ENGINE_NODE_MODULES": str(gw.pi_modules)}
        try:
            res = subprocess.run([str(gw.node_bin), str(TOOLS_DIR / "codex_bridge.mjs"), "--respond", gw.model, "medium"], input=payload, env=env, capture_output=True, timeout=210)
        except (OSError, subprocess.SubprocessError):
            res = None
        if res is None or res.returncode != 0 or not res.stdout:
            gw.failure = "codex_bridge_failed"
            if res is not None and res.stderr:  # redacted tail only: long opaque strings and URL credentials removed
                from easyicu.research_agent.authority import filesystem
                tail = re.sub(rb"//[^@/\s]+@", b"//<cred>@", re.sub(rb"[A-Za-z0-9_\-\.=]{40,}", b"<redacted>", res.stderr[-2000:]))
                tail = tail.decode(errors="replace").encode()
                with suppress(OSError, filesystem.AuthorityFilesystemError):
                    private = gw.run / "private"
                    private.mkdir(mode=0o700, exist_ok=True)
                    with filesystem.AnchoredDirectory.open(private) as directory:
                        directory.replace_bytes("codex_bridge.stderr.tail", tail)
            gw.audit(gw.event_sink, {"type": "provider.error", "timestamp": gw.utc_now(), "provider": "openai-codex", "code": None if res is None else res.returncode})
            self._send(502, "application/json", b'{"error":"codex_bridge_failed"}')
            return
        markers = re.findall(rb"(?m)^sent_system sha256=([0-9a-f]{64}|null) bytes=([0-9]+|null)$", res.stderr)
        if len(markers) != 1 or ((markers[0][0] == b"null") != (markers[0][1] == b"null")):
            gw.failure = "codex_bridge_system_metadata_missing"
            self._send(502, "application/json", b'{"error":"codex_bridge_system_metadata_missing"}')
            return
        digest, length = markers[0]
        with gw.lock:
            gw.sent_system_turns[index] = (None, None) if digest == b"null" else (digest.decode(), int(length))
        self._stream_sse(res.stdout.splitlines(keepends=True), selected)

    def _forward_relay(self, payload: bytes, selected: set[str]) -> None:
        gw, target = self.server, self.server.relay
        assert target is not None
        pkeys = ("https_proxy", "HTTPS_PROXY") if target.scheme == "https" else ("http_proxy", "HTTP_PROXY")
        proxy_url = None if target.hostname in {"127.0.0.1", "localhost", "::1"} else next((gw.proxy_env[k] for k in pkeys if gw.proxy_env.get(k)), None)
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream", **({"Authorization": f"Bearer {gw.api_key}"} if gw.api_key else {})}
        req_path, cls = target.path.rstrip("/") + "/responses", http.client.HTTPSConnection if target.scheme == "https" else http.client.HTTPConnection
        conn: http.client.HTTPConnection = cls(urlsplit(proxy_url).hostname, urlsplit(proxy_url).port, timeout=180) if proxy_url else cls(target.hostname, target.port, timeout=180)
        if proxy_url:
            if target.scheme == "https":
                conn.set_tunnel(target.hostname, target.port or 443)
            else:
                req_path = f"{target.scheme}://{target.netloc}{req_path}"
        try:
            conn.request("POST", req_path, payload, headers)
            resp = conn.getresponse()
            if resp.status != 200:
                gw.failure = "provider_http_error"
                gw.audit(gw.event_sink, {"type": "provider.error", "timestamp": gw.utc_now(), "status": resp.status})
                self._send(resp.status, "application/json", b'{"error":"provider_http_error"}')
                return
            self._stream_sse(iter(lambda: resp.readline(MAX_REQUEST), b""), selected)
        finally:
            conn.close()
